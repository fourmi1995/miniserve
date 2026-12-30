"""Paged KV Cache：物理存储池 + 每条序列的块表视图。

分两层，是为了 Phase 3 的 continuous batching 做准备：

    PagedKVCache      —— 全局唯一，持有预分配的物理张量与 BlockAllocator
      └─ SequenceKVCache —— 每条请求一个，只有 block_table + seq_len 两个小字段

物理布局（一次预分配，运行期不再 realloc）：

    keys   [num_layers, num_blocks, block_size, n_kv_head, head_dim]
    values [num_layers, num_blocks, block_size, n_kv_head, head_dim]

int8 模式（`dtype=torch.int8`）：keys/values 存量化后的 int8，另配 fp16 的
per-(block, slot, head) scale：

    k_scales / v_scales  [num_layers, num_blocks, block_size, n_kv_head]

ops 层的 kernel 期望去掉 layer 维的 [num_blocks, block_size, n_kv_head]，
调用方传 `pool.k_scales[layer_idx]` 即可。所有写入必须走 `write_kv()`，
它内部判断 dtype 决定是否量化（CUDA Graph 静态路径里全是张量操作，可捕获）。

prefix cache（块共享）：池上维护 `_prefix_index`（token 前缀元组 → 物理块号），
引擎在每个 step 前向之后调用 `register_prefix` 把「写满的完整块」注册进去。
`match_prefix` 命中时：块若仍被别的 seq 持有就 retain（引用 +1），若已回空闲池
（内容仍在）就 revive（从 free list 取出、引用置 1）；`allocate_sequence(
shared_blocks=...)` 把块表预填上、seq_len 跳到共享 token 数。
生命周期：
- 引用归零 → 块回 free list，但前缀条目**保留**（缓存的意义在于跨请求复用，
  不能在最后一个请求结束时就把缓存清掉）；
- 块被 `allocate()` 真正拿走重写前，allocator 回调 `on_allocate` 通知池把指向
  它的前缀条目删掉 —— 这样 index 里永远不会指向已被覆写的「脏」块。

与 Phase 1 的 SimpleKVCache 相比：
- **不再 `torch.cat`**：每个 token 写进所在块的固定槽位，O(1)；
- **不再随序列增长 realloc**：启动时一次分配，之后只改 allocator 的 free list；
- **块表**把「逻辑位置」映射到「物理块」，attention 读 cache 时按块表 gather。

`SequenceKVCache` 实现了 `KVCacheProtocol`（`update` / `get_seq_length`），
所以 `qwen2.py` 的模型前向一行都不用改。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from ..config import ModelConfig
from .block_allocator import BlockAllocator, BlockTable, blocks_for


@dataclass
class SwappedKV:
    """O9-b：一条 seq 被 swap 到 CPU 的 KV 快照（按块平铺，含 int8 的 scale）。

    `keys/values` 形状 [layers, n_blocks, block_size, n_kv_head, head_dim]（CPU）；
    `k_scales/v_scales` 仅 int8 池有（[layers, n_blocks, block_size, n_kv_head]）。
    """

    seq_len: int
    n_blocks: int
    keys: Optional[torch.Tensor]
    values: Optional[torch.Tensor]
    k_scales: Optional[torch.Tensor] = None
    v_scales: Optional[torch.Tensor] = None
    is_int8: bool = False
    registered: int = 0

    def nbytes(self) -> int:
        total = 0
        for t in (self.keys, self.values, self.k_scales, self.v_scales):
            if t is not None:
                total += t.numel() * t.element_size()
        return total


class SequenceKVCache:
    """一条 sequence 的块表视图。轻量：只有块表和已写长度，不含任何张量。"""

    def __init__(self, pool: "PagedKVCache", block_table: BlockTable):
        self.pool = pool
        self.block_table = block_table
        self.seq_len = 0
        # prefix cache 的注册游标：前这么多个块已经登记过前缀条目
        # （命中共享前缀起步时初值为共享块数，不用重复登记）。
        self.prefix_registered_blocks = 0

    # ---- 写入 ----
    def update(self, key: torch.Tensor, value: torch.Tensor, layer_idx: int):
        """写入本 step 的 KV，返回该序列到目前为止的全部 KV（连续视角）。

        key/value 形状：[1, n_kv_head, q_len, head_dim]（与 Phase 1 一致）。
        """
        pool = self.pool
        block_size = pool.block_size
        q_len = key.shape[-2]
        seq_start = self.seq_len
        seq_end = seq_start + q_len

        # 需要新块时按需申请（allocator 满会抛 RuntimeError，Phase 3 靠它触发抢占）
        need = blocks_for(seq_end, block_size)
        while len(self.block_table) < need:
            self.block_table.append(pool.allocator.allocate())

        # 逐 token 写进 (块, 槽位)
        for offset in range(q_len):
            pos = seq_start + offset
            block_id = self.block_table[pos // block_size]
            slot = pos % block_size
            # key[0, :, offset:offset+1] 是 [n_kv, 1, hd]，write_kv 要求 [T, n_kv, hd]
            pool.write_kv(
                layer_idx,
                torch.tensor([block_id], dtype=torch.long, device=key.device),
                torch.tensor([slot], dtype=torch.long, device=key.device),
                key[0, :, offset:offset + 1].transpose(0, 1),
                value[0, :, offset:offset + 1].transpose(0, 1),
            )

        # 只在最后一层推进 seq_len（与 Phase 1 的 cache 同一约定）
        if layer_idx == pool.num_layers - 1:
            self.seq_len = seq_end

        return self.materialize(layer_idx, length=seq_end)

    # ---- 只写入、不读回（Phase 4 decode 走 flash-decoding 时用）----
    def write(self, key: torch.Tensor, value: torch.Tensor, layer_idx: int) -> None:
        """把本 step 的 KV 写进块表对应的槽位，不 materialize。

        key/value: [1, n_kv_head, q_len, head_dim]。返回后 seq_len 只在最后一层推进。

        q_len == 1（decode）是热路径：一次索引拷贝即可，不要按 token 循环。
        多个 token（prefill chunk）时才按 (块, 槽位) 分批处理。
        """
        pool = self.pool
        block_size = pool.block_size
        q_len = key.shape[-2]
        seq_start = self.seq_len
        seq_end = seq_start + q_len

        need = blocks_for(seq_end, block_size)
        while len(self.block_table) < need:
            self.block_table.append(pool.allocator.allocate())

        if q_len == 1:
            pos = seq_start
            block_id = self.block_table[pos // block_size]
            slot = pos % block_size
            # key: [1, n_kv, 1, hd] -> write_kv 要求 [T, n_kv, hd]
            pool.write_kv(
                layer_idx,
                torch.tensor([block_id], dtype=torch.long, device=key.device),
                torch.tensor([slot], dtype=torch.long, device=key.device),
                key[0, :, 0:1].transpose(0, 1),
                value[0, :, 0:1].transpose(0, 1),
            )
        elif seq_start % block_size == 0:
            # 对齐写入：整段写进连续的块，可以一次索引完成
            n_blocks = q_len // block_size
            if n_blocks > 0:
                blocks = self.block_table[seq_start // block_size: seq_start // block_size + n_blocks]
                idx = torch.tensor(blocks, dtype=torch.long, device=key.device)
                # key[0]: [n_kv, q_len, hd] -> [n_kv, n_blocks*bs, hd]
                # 展平成「每 token 一个 (block, slot)」交给 write_kv 统一量化
                kk = key[0, :, : n_blocks * block_size].transpose(0, 1)   # [T, n_kv, hd]
                vv = value[0, :, : n_blocks * block_size].transpose(0, 1)
                wb = torch.repeat_interleave(idx, block_size)
                ws = torch.arange(block_size, device=key.device).repeat(n_blocks)
                pool.write_kv(layer_idx, wb, ws, kk.contiguous(), vv.contiguous())
            # 剩下的不足一个块的部分，仍按 token 写
            for offset in range(n_blocks * block_size, q_len):
                pos = seq_start + offset
                block_id = self.block_table[pos // block_size]
                slot = pos % block_size
                pool.write_kv(
                    layer_idx,
                    torch.tensor([block_id], dtype=torch.long, device=key.device),
                    torch.tensor([slot], dtype=torch.long, device=key.device),
                    key[0, :, offset:offset + 1].transpose(0, 1),
                    value[0, :, offset:offset + 1].transpose(0, 1),
                )
        else:
            for offset in range(q_len):
                pos = seq_start + offset
                block_id = self.block_table[pos // block_size]
                slot = pos % block_size
                pool.write_kv(
                    layer_idx,
                    torch.tensor([block_id], dtype=torch.long, device=key.device),
                    torch.tensor([slot], dtype=torch.long, device=key.device),
                    key[0, :, offset:offset + 1].transpose(0, 1),
                    value[0, :, offset:offset + 1].transpose(0, 1),
                )

        if layer_idx == pool.num_layers - 1:
            self.seq_len = seq_end

    # ---- 读取 ----
    def materialize(self, layer_idx: int, length: int | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """按逻辑顺序把已有 KV 拼成连续张量 [1, n_kv_head, seq_len, head_dim]。

        `length` 默认取 `self.seq_len`；`update()` 里因为 seq_len 只在最后一层推进，
        会显式传本 step 写入后的长度。
        int8 池时读出后乘 scale 反量化回 fp16，保持与 float16 池相同的返回语义。
        """
        pool = self.pool
        n = self.seq_len if length is None else length
        if n == 0:
            raise ValueError("materialize: seq_len == 0，还没有任何 KV")
        blocks: List[int] = self.block_table.as_list()
        bs = pool.block_size
        n_kv = pool.config.num_key_value_heads
        hd = pool.config.head_dim

        k = pool.keys[layer_idx, blocks]      # [nb, block_size, n_kv_head, head_dim]
        v = pool.values[layer_idx, blocks]
        if pool.is_int8:
            # int8: 逐 (token, head) 乘回 scale（scale 布局与 KV 一致的 [nb, bs, n_kv]）
            ks = pool.k_scales[layer_idx, blocks]
            vs = pool.v_scales[layer_idx, blocks]
            k = (k.float() * ks[..., None]).to(torch.float16)
            v = (v.float() * vs[..., None]).to(torch.float16)
        # 块内本来就是连续 token 的顺序，直接展平维度 (nb, bs) 即可，不需要转置
        k = k.reshape(len(blocks) * bs, n_kv, hd)
        v = v.reshape(len(blocks) * bs, n_kv, hd)
        # 裁掉最后一块尾部尚未写入的槽位
        k = k[:n].transpose(0, 1).unsqueeze(0).contiguous()
        v = v[:n].transpose(0, 1).unsqueeze(0).contiguous()
        return k, v

    def get_seq_length(self) -> int:
        return self.seq_len

    # ---- O9-b：swap（抢占时把 KV 挪到 CPU，回来时挪回）----
    def swap_out(self):
        """把本序列的全部 KV 拷到 CPU，释放物理块；返回 swap 数据对象。

        语义：KV 数据完整保留在 CPU（`SwappedKV`），`seq_len` 记在里面；物理块
        **全部归还**（allocator.release），这样别的 seq 可以继续跑。调用方负责把
        返回对象挂到 seq 上（`Sequence.swapped_kv`），回来时调 `swap_in(data)`。
        块表在 swap_out 之后为空（free 已 clear）。
        """
        pool = self.pool
        blocks = self.block_table.as_list()
        n = self.seq_len
        if n <= 0:
            return None
        data = SwappedKV(
            seq_len=n,
            n_blocks=len(blocks),
            keys=pool.keys[:, blocks].to("cpu", copy=True) if blocks else None,
            values=pool.values[:, blocks].to("cpu", copy=True) if blocks else None,
            k_scales=pool.k_scales[:, blocks].to("cpu", copy=True) if (pool.is_int8 and blocks) else None,
            v_scales=pool.v_scales[:, blocks].to("cpu", copy=True) if (pool.is_int8 and blocks) else None,
            is_int8=pool.is_int8,
            registered=min(self.prefix_registered_blocks, len(blocks)),
        )
        # 释放物理块（引用计数 release；共享块的引用计数会正确地减 1）
        self.free()
        return data

    def swap_in(self, data: "SwappedKV") -> None:
        """把 `swap_out` 存到 CPU 的 KV 拷回本序列（重新申请块）。"""
        pool = self.pool
        bs = pool.block_size
        need = blocks_for(data.seq_len, bs)
        # 块表此时应为空（被 free 清过）；按需申请 need 个块
        assert len(self.block_table) == 0, "swap_in 前块表应为空（swap_out 已释放）"
        for _ in range(need):
            self.block_table.append(pool.allocator.allocate())
        blocks = self.block_table.as_list()
        # 拷贝时只搬 need 个块：data 里存的是 swap_out 时刻的 n_blocks 个块
        # （n_blocks 一般 == need；如果 seq 已被截断则只搬前 need 个）
        m = min(need, data.n_blocks)
        if m > 0:
            src_blocks = slice(0, m)
            dst_blocks = blocks[:m]
            pool.keys[:, dst_blocks] = data.keys[:, src_blocks].to(pool.device)
            pool.values[:, dst_blocks] = data.values[:, src_blocks].to(pool.device)
            if data.is_int8:
                pool.k_scales[:, dst_blocks] = data.k_scales[:, src_blocks].to(pool.device)
                pool.v_scales[:, dst_blocks] = data.v_scales[:, src_blocks].to(pool.device)
        self.seq_len = data.seq_len
        # 重新登记前缀的游标（swap 前已登记的块数，可能被其他 seq 共享）
        self.prefix_registered_blocks = min(data.registered, need)

    # ---- 回滚（投机解码的 draft KV 用）----
    def truncate(self, new_len: int) -> None:
        """把序列截断到 new_len 个 token：多余块 release、seq_len 回退。

        投机解码里 draft 引擎逐 token 生成 k 个候选后，target 验证只接受前缀
        a 个 —— draft 的 KV 必须回滚到「确认序列」的长度。物理块里的旧数据
        不清零（下次写入会覆盖），这里只做两件事：
        1. block_table 截到容纳 new_len 所需的块数，多余的块还给 allocator；
        2. seq_len = new_len。
        """
        if new_len < 0:
            raise ValueError(f"truncate: new_len {new_len} 不能为负")
        pool = self.pool
        need = blocks_for(new_len, pool.block_size)
        if need < len(self.block_table):
            # 从尾部弹出多余的块并归还（走 release：共享块只减引用不直接回池）
            released = []
            while len(self.block_table) > need:
                released.append(self.block_table.pop())
            for block_id in released:
                pool.allocator.release(block_id)
        self.seq_len = new_len
        # 被截掉的块不能再算作「已登记」，后续写满时重新登记
        self.prefix_registered_blocks = min(self.prefix_registered_blocks, need)

    # ---- 释放 ----
    def free(self) -> None:
        """把本序列占的块全部还给 allocator（release 引用计数，归零才回池）。

        共享块在多条 seq 里各自 retain 过一次，每条 seq free 一次即可；
        `seen` 防止同一块在块表里重复出现时被重复 release。
        """
        pool = self.pool
        seen: set[int] = set()
        for block_id in self.block_table.clear():
            if block_id not in seen:
                seen.add(block_id)
                pool.allocator.release(block_id)
        # 注意：块回空闲池后**不**删前缀条目 —— 内容还在，下一个同前缀请求可以
        # 直接 revive 复用（prefix cache 的收益就在这里）。条目会在块被
        # allocate() 拿去覆写前由 on_allocate 回调删掉，不会读到脏缓存。
        self.seq_len = 0
        self.prefix_registered_blocks = 0


class PagedKVCache:
    """全局 KV 存储池：预分配 tensor + 块分配器（+ prefix registry + 可选 int8）。"""

    def __init__(
        self,
        num_layers: int,
        config: ModelConfig,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
        kv_dtype: str = "float16",
        enable_prefix_cache: bool = False,
        prefix_cache_max_entries: int = 0,
    ):
        self.config = config
        self.num_layers = num_layers
        self.block_size = block_size
        self.num_blocks = num_blocks
        # pool 的存储 dtype：float16（或 float32 等）直接存；"int8" 时 keys/values
        # 是 int8，另配 fp16 的 per-(block, slot, head) scale。
        self.kv_dtype = kv_dtype
        self.is_int8 = kv_dtype == "int8"
        self.dtype = torch.int8 if self.is_int8 else dtype
        self.device = device
        # KV 的计算精度（反量化后的目标精度）：int8 池反量化回 fp16，
        # 非 int8 池保持原 dtype 语义。
        self._compute_dtype = torch.float16 if self.is_int8 else dtype
        self.enable_prefix_cache = enable_prefix_cache
        self.allocator = BlockAllocator(num_blocks, block_size)
        # 块被 allocate() 真正拿去重写前，让池清掉指向它的前缀条目（防脏缓存）
        self.allocator.set_on_allocate(self._evict_prefix_on_allocate)

        shape = (num_blocks, block_size, config.num_key_value_heads, config.head_dim)
        self.keys = torch.zeros((num_layers,) + shape, dtype=self.dtype, device=device)
        self.values = torch.zeros((num_layers,) + shape, dtype=self.dtype, device=device)
        if self.is_int8:
            # scale 布局 [layers, blocks, block_size, n_kv]，fp16 存储、fp32 参与 attention
            sshape = (num_layers, num_blocks, block_size, config.num_key_value_heads)
            self.k_scales = torch.ones(sshape, dtype=torch.float16, device=device)
            self.v_scales = torch.ones(sshape, dtype=torch.float16, device=device)

        # ---- prefix registry ----
        # 前缀元组（完整块的 token id 序列）→ 物理块号。注册时机：该块被写满之后。
        self._prefix_index: dict[Tuple[int, ...], int] = {}
        # 反查：物理块号 → 它作为「最后一个完整块」的前缀元组，release 归零回池时
        # 用它清理 _prefix_index（否则复用块会读到被覆写的脏缓存）。
        self._block_to_prefix: dict[int, Tuple[int, ...]] = {}
        # O6 驱逐策略：prefix 索引条目上限（0 = 不限制）+ LRU 顺序表（dict 保序：
        # 最近命中的放末尾，超限时从头部 pop 最久未用的条目）。
        self.prefix_max_entries = int(prefix_cache_max_entries or 0)
        self._prefix_lru: dict[Tuple[int, ...], None] = {}
        self.prefix_evictions = 0

    # ---- int8 量化 / 写入 ----
    def quantize_kv(self, k: torch.Tensor, v: torch.Tensor):
        """把 [T, n_kv, head_dim] 的 KV 量化成 (int8, scale)。

        scale 是 per-(token, head) 的 amax：clamp 最小 1e-8 避免除零。
        全是张量操作（amax / round / clamp），CUDA Graph 静态路径可捕获。
        """
        k32 = k.float()
        v32 = v.float()
        k_scale = k32.abs().amax(dim=-1).clamp(min=1e-8).to(torch.float16)   # [T, n_kv]
        v_scale = v32.abs().amax(dim=-1).clamp(min=1e-8).to(torch.float16)
        kq = torch.round(k32 / k_scale.float()[:, :, None]).clamp(-127, 127).to(torch.int8)
        vq = torch.round(v32 / v_scale.float()[:, :, None]).clamp(-127, 127).to(torch.int8)
        return kq, vq, k_scale, v_scale

    def write_kv(
        self,
        layer_idx: int,
        write_block: torch.Tensor,   # [T] long，每个 token 的物理块号
        write_slot: torch.Tensor,    # [T] long，每个 token 的块内槽位
        k: torch.Tensor,             # [T, n_kv, head_dim]（fp16/fp32 计算精度）
        v: torch.Tensor,
    ) -> None:
        """统一的 KV 写入口：内部判断 dtype 决定是否量化。

        设计理由：qwen2.forward_packed 的两条快路径原来直接
        `pool.keys[layer, wb, ws] = k` 直写 fp16；int8 模式下这个写入点必须量化，
        封装成一个方法让两条路径（decode 的 [N,...] 与 varlen 的 [T,...]）共用，
        且全为张量级高级索引赋值 —— CUDA Graph 静态路径可捕获，无需任何 .item()。
        """
        if self.is_int8:
            kq, vq, ks, vs = self.quantize_kv(k, v)
            self.keys[layer_idx, write_block, write_slot] = kq
            self.values[layer_idx, write_block, write_slot] = vq
            # scale 池形状 [layers, blocks, bs, n_kv]，与 KV 的高级索引方式一致
            self.k_scales[layer_idx, write_block, write_slot] = ks
            self.v_scales[layer_idx, write_block, write_slot] = vs
        else:
            self.keys[layer_idx, write_block, write_slot] = k.to(self.dtype)
            self.values[layer_idx, write_block, write_slot] = v.to(self.dtype)

    # ---- 显存账本 ----
    def kv_bytes(self) -> int:
        """物理 KV 张量的总字节数（四栏记账里的「KV」那一栏）。

        int8 模式要把 scales 也算进去：scales 每元素 fp16 的 2 字节 × 每 (block,
        slot, head) 各一份（K、V），摊到每 token 上是 head_dim 分之一的量级，
        不影响「int8 约为 fp16 一半」的结论。
        """
        total = (self.keys.numel() + self.values.numel()) * self.keys.element_size()
        if self.is_int8:
            total += (self.k_scales.numel() + self.v_scales.numel()) * self.k_scales.element_size()
        return total

    @staticmethod
    def bytes_per_block(num_layers: int, config: ModelConfig, block_size: int,
                        dtype: torch.dtype, kv_dtype: str = "float16") -> int:
        """一个块多少字节：2(K,V) × layers × block_size × n_kv_head × head_dim × dtype。

        kv_dtype="int8" 时：KV 部分按 1 字节算，另加每 (token, head) 各一份
        fp16 的 K/V scale（2(K,V) × 2 字节 × 每 token × n_kv_head）。
        """
        n_kv = config.num_key_value_heads
        head_dim = config.head_dim
        base = 2 * num_layers * block_size * n_kv * head_dim * dtype.itemsize
        if kv_dtype == "int8":
            # dtype 参数是模型 dtype；int8 KV 每 token 只占 1 字节，这里按元素重算
            base = 2 * num_layers * block_size * n_kv * head_dim * 1
            base += 2 * num_layers * block_size * n_kv * 2  # fp16 scales（K+V）
        return base

    # ---- prefix registry ----
    def register_prefix(self, token_ids: List[int], seq: SequenceKVCache) -> int:
        """把 seq 里「已写满且尚未登记过」的完整块注册进 prefix index。

        token_ids 是这条 seq 的完整 token 视图（prompt + 已生成），由 engine 在
        每步前向之后传进来 —— cache 层不持有 token 序列，所以必须由调用方给。
        返回本次新注册的块数。

        注册游标 `seq.prefix_registered_blocks` 保证每块只登记一次：chunked
        prefill 多步喂完一条 prompt 时，中间步只写满前几块，后面补齐后继续登记。
        """
        bs = self.block_size
        # 以「已写进 KV 的长度」为准：chunked prefill 时 token_ids 比 kv 长，
        # 没算过的块不能注册（否则别的请求会读到空 KV）。
        n_full = min(seq.seq_len // bs, len(token_ids) // bs, len(seq.block_table))
        first = seq.prefix_registered_blocks
        if n_full <= first:
            return 0
        for bi in range(first, n_full):
            prefix = tuple(token_ids[: (bi + 1) * bs])
            block_id = seq.block_table[bi]
            # 同一前缀已注册过时保留旧条目（旧块可能被更多 seq 共享着）；
            # 但这条 seq 的块也应该登记到反查表，便于它被覆写时清理。
            old = self._prefix_index.get(prefix)
            if old is None:
                self._prefix_index[prefix] = block_id
                self._block_to_prefix[block_id] = prefix
                self._prefix_lru[prefix] = None
                self._evict_prefix_if_needed()
            elif old == block_id:
                self._block_to_prefix[block_id] = prefix
                self._prefix_lru.pop(prefix, None)
                self._prefix_lru[prefix] = None
        seq.prefix_registered_blocks = n_full
        return n_full - first

    def _evict_prefix_if_needed(self) -> int:
        """O6：prefix 索引超出容量上限时按 LRU 淘汰最久未命中的条目。

        只删索引条目（`_prefix_index` / `_prefix_lru`）；物理块本身的 KV 不动，
        只是以后 `match_prefix` 找不到它（等于放弃缓存复用）。返回淘汰条数。
        """
        if self.prefix_max_entries <= 0:
            return 0
        n = 0
        while len(self._prefix_index) > self.prefix_max_entries and self._prefix_lru:
            # dict 保序：第一个 key 就是最久未命中的条目（LRU）
            old_prefix = next(iter(self._prefix_lru))
            self._prefix_lru.pop(old_prefix, None)
            blk = self._prefix_index.pop(old_prefix, None)
            if blk is not None and self._block_to_prefix.get(blk) == old_prefix:
                self._block_to_prefix.pop(blk, None)
            self.prefix_evictions += 1
            n += 1
        return n

    def match_prefix(self, prompt_ids: List[int]) -> Tuple[List[int], int]:
        """在 prefix index 里找 prompt 的最长可共享完整块前缀。

        返回（共享物理块列表, 共享 token 数）。从头逐块找，第一个未命中就停：
        共享前缀必须从第 0 块开始连续，否则后面的块即使命中也会 KV 断档。
        只有完整块可共享，prompt 尾部不足一块的部分永远不共享。

        命中的块可能仍被别的 seq 持有（retain），也可能已回空闲池但内容还在
        （revive：把它从 free list 摘出来重新标成已分配，KV 原样可用）。
        """
        bs = self.block_size
        n_full = len(prompt_ids) // bs
        blocks: List[int] = []
        for bi in range(n_full):
            prefix = tuple(prompt_ids[: (bi + 1) * bs])
            block_id = self._prefix_index.get(prefix)
            if block_id is None:
                break
            if block_id in self.allocator.refcounts:
                self.allocator.retain(block_id)
            else:
                self.allocator.revive(block_id)
            # 命中的前缀最近被用过 → 挪到 LRU 末尾（O6）
            if prefix in self._prefix_lru:
                self._prefix_lru.pop(prefix, None)
                self._prefix_lru[prefix] = None
            blocks.append(block_id)
        return blocks, len(blocks) * bs

    def _evict_prefix_on_allocate(self, block_id: int) -> None:
        """块被 allocate() 拿去重写前，把指向它的前缀条目删掉（防脏缓存）。

        这是 `_block_to_prefix` 反查表存在的全部意义：块回池时内容还在（条目保留，
        为了跨请求复用），只有真被 allocate 重写时才需要让旧条目失效。
        """
        prefix = self._block_to_prefix.pop(block_id, None)
        if prefix is not None and self._prefix_index.get(prefix) == block_id:
            del self._prefix_index[prefix]
            self._prefix_lru.pop(prefix, None)

    # ---- 序列管理 ----
    def allocate_sequence(
        self,
        shared_blocks: Optional[List[int]] = None,
        shared_tokens: int = 0,
    ) -> SequenceKVCache:
        """新建一条序列，可选从共享块起步（prefix cache 命中）。

        shared_blocks：match_prefix 返回的物理块列表（调用方已逐块 retain/revive 过）；
        这里直接预填进块表、seq_len = shared_tokens，后续写入接着共享块的尾部继续。
        """
        seq = SequenceKVCache(self, BlockTable(self.block_size))
        if shared_blocks:
            for block_id in shared_blocks:
                seq.block_table.append(block_id)
            seq.seq_len = shared_tokens
            seq.prefix_registered_blocks = len(shared_blocks)
        return seq

    def free_all(self) -> None:
        """用于测试/重跑：把所有块收回，并清空 prefix registry。"""
        self.allocator = BlockAllocator(self.num_blocks, self.block_size)
        self.allocator.set_on_allocate(self._evict_prefix_on_allocate)
        self._prefix_index.clear()
        self._block_to_prefix.clear()
        self._prefix_lru.clear()
        self.prefix_evictions = 0

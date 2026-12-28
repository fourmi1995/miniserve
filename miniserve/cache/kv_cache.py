"""Paged KV Cache：物理存储池 + 每条序列的块表视图。

分两层，是为了 Phase 3 的 continuous batching 做准备：

    PagedKVCache      —— 全局唯一，持有预分配的物理张量与 BlockAllocator
      └─ SequenceKVCache —— 每条请求一个，只有 block_table + seq_len 两个小字段

物理布局（一次预分配，运行期不再 realloc）：

    keys   [num_layers, num_blocks, block_size, n_kv_head, head_dim]
    values [num_layers, num_blocks, block_size, n_kv_head, head_dim]

与 Phase 1 的 SimpleKVCache 相比：
- **不再 `torch.cat`**：每个 token 写进所在块的固定槽位，O(1)；
- **不再随序列增长 realloc**：启动时一次分配，之后只改 allocator 的 free list；
- **块表**把「逻辑位置」映射到「物理块」，attention 读 cache 时按块表 gather。

`SequenceKVCache` 实现了 `KVCacheProtocol`（`update` / `get_seq_length`），
所以 `qwen2.py` 的模型前向一行都不用改。
"""

from __future__ import annotations

from typing import List, Tuple

import torch

from ..config import ModelConfig
from .block_allocator import BlockAllocator, BlockTable, blocks_for


class SequenceKVCache:
    """一条 sequence 的块表视图。轻量：只有块表和已写长度，不含任何张量。"""

    def __init__(self, pool: "PagedKVCache", block_table: BlockTable):
        self.pool = pool
        self.block_table = block_table
        self.seq_len = 0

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
            pool.keys[layer_idx, block_id, slot].copy_(key[0, :, offset])
            pool.values[layer_idx, block_id, slot].copy_(value[0, :, offset])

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
            # key: [1, n_kv, 1, hd] -> 直接写到 pool 的 (block, slot, n_kv, hd)
            pool.keys[layer_idx, block_id, slot].copy_(key[0, :, 0])
            pool.values[layer_idx, block_id, slot].copy_(value[0, :, 0])
        elif seq_start % block_size == 0:
            # 对齐写入：整段写进连续的块，可以一次索引完成
            n_blocks = q_len // block_size
            if n_blocks > 0:
                blocks = self.block_table[seq_start // block_size: seq_start // block_size + n_blocks]
                idx = torch.tensor(blocks, dtype=torch.long, device=key.device)
                # key[0]: [n_kv, q_len, hd] -> [n_kv, n_blocks, bs, hd] -> [n_blocks, bs, n_kv, hd]
                kk = key[0, :, : n_blocks * block_size].view(
                    key.shape[1], n_blocks, block_size, key.shape[-1]
                ).permute(1, 2, 0, 3)
                vv = value[0, :, : n_blocks * block_size].view(
                    value.shape[1], n_blocks, block_size, value.shape[-1]
                ).permute(1, 2, 0, 3)
                pool.keys[layer_idx, idx] = kk
                pool.values[layer_idx, idx] = vv
            # 剩下的不足一个块的部分，仍按 token 写
            for offset in range(n_blocks * block_size, q_len):
                pos = seq_start + offset
                block_id = self.block_table[pos // block_size]
                slot = pos % block_size
                pool.keys[layer_idx, block_id, slot].copy_(key[0, :, offset])
                pool.values[layer_idx, block_id, slot].copy_(value[0, :, offset])
        else:
            for offset in range(q_len):
                pos = seq_start + offset
                block_id = self.block_table[pos // block_size]
                slot = pos % block_size
                pool.keys[layer_idx, block_id, slot].copy_(key[0, :, offset])
                pool.values[layer_idx, block_id, slot].copy_(value[0, :, offset])

        if layer_idx == pool.num_layers - 1:
            self.seq_len = seq_end

    # ---- 读取 ----
    def materialize(self, layer_idx: int, length: int | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """按逻辑顺序把已有 KV 拼成连续张量 [1, n_kv_head, seq_len, head_dim]。

        `length` 默认取 `self.seq_len`；`update()` 里因为 seq_len 只在最后一层推进，
        会显式传本 step 写入后的长度。
        Phase 2 的朴素做法（有一次 gather 拷贝）。Phase 4 的 flash-decoding kernel
        会直接在 kernel 里按 block_table 读，不再 materialize。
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
        # 块内本来就是连续 token 的顺序，直接展平维度 (nb, bs) 即可，不需要转置
        k = k.reshape(len(blocks) * bs, n_kv, hd)
        v = v.reshape(len(blocks) * bs, n_kv, hd)
        # 裁掉最后一块尾部尚未写入的槽位
        k = k[:n].transpose(0, 1).unsqueeze(0).contiguous()
        v = v[:n].transpose(0, 1).unsqueeze(0).contiguous()
        return k, v

    def get_seq_length(self) -> int:
        return self.seq_len

    # ---- 释放 ----
    def free(self) -> None:
        """把本序列占的块全部还给 allocator。"""
        self.pool.allocator.free(self.block_table.clear())
        self.seq_len = 0


class PagedKVCache:
    """全局 KV 存储池：预分配 tensor + 块分配器。"""

    def __init__(
        self,
        num_layers: int,
        config: ModelConfig,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        self.config = config
        self.num_layers = num_layers
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.dtype = dtype
        self.device = device
        self.allocator = BlockAllocator(num_blocks, block_size)

        shape = (num_blocks, block_size, config.num_key_value_heads, config.head_dim)
        self.keys = torch.zeros((num_layers,) + shape, dtype=dtype, device=device)
        self.values = torch.zeros((num_layers,) + shape, dtype=dtype, device=device)

    # ---- 显存账本 ----
    def kv_bytes(self) -> int:
        """物理 KV 张量的总字节数（四栏记账里的「KV」那一栏）。"""
        return (self.keys.numel() + self.values.numel()) * self.keys.element_size()

    @staticmethod
    def bytes_per_block(num_layers: int, config: ModelConfig, block_size: int,
                        dtype: torch.dtype) -> int:
        """一个块多少字节：2(K,V) × layers × block_size × n_kv_head × head_dim × dtype。"""
        return (2 * num_layers * block_size * config.num_key_value_heads
                * config.head_dim * dtype.itemsize)

    # ---- 序列管理 ----
    def allocate_sequence(self) -> SequenceKVCache:
        """新建一条空序列（0 块、0 token），块按需在 update 时申请。"""
        return SequenceKVCache(self, BlockTable(self.block_size))

    def free_all(self) -> None:
        """用于测试/重跑：把所有块收回。"""
        self.allocator = BlockAllocator(self.num_blocks, self.block_size)

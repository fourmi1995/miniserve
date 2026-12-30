"""CUDA Graph runner（Phase 8）：消掉 decode step 的 CPU 侧开销。

为什么是 CUDA Graph
-------------------
decode step 每条 sequence 只算 1 个 token，GPU 侧是「权重读一遍（~3.3GB / 912GB/s
≈ 3.6ms 下限）」的带宽瓶颈；但 eager 下每个 step 还要从 Python 里构建 28 层 × 十几个
算子（RMSNorm / linear / RoPE / KV 写入 / flash-decode / SwiGLU …）的 launch，
CPU 侧要 30ms+ —— GPU 反而在等 CPU。CUDA Graph 把整段前向录成一张图，
replay 时只有一次 `cudaGraphLaunch`，Python 侧不再逐个算子跑。

难点与做法
----------
1. **动态形状**：图里的 grid / 内存地址在捕获时固定。这里的做法是
   - **按 batch 分桶捕获：1, 3, 7, 15, …, max_batch**（2^k−1，decode 的 batch 是
     running 里 decode 序列的条数）；replay 时对任意 N 选最小够用的桶，不足桶大小的
     行用第 0 条 seq 的 cache 占位（同地址写覆盖无害），返回结果只取前 N 行；
   - 所有「随数据变化」的量（input_ids、positions、block_tables、seq_lens、
     write_block、write_slot）都放在**静态输入 buffer** 里，replay 前用
     `copy_` 写入；图里的算子只引用这些 buffer 的地址，不新建张量。
2. **host 同步**：`ops.paged_flash_decode` 默认用 `seq_lens.max().item()` 求
   split 数 —— 捕获时不能有 `.item()`，所以传静态 `max_blocks`（= max_model_len /
   block_size），split 数固定、由 kernel 内部按每条 seq 的真实 seq_len 截断。
3. **host 侧状态（seq_len 推进、块申请）**：CUDA Graph replay 不会重跑 Python，
   所以 replay 前由 runner 在 host 侧推进 `c.seq_len`；块申请也在 replay 前做完，
   replay 时只把块号 copy 进静态 block_tables。
4. **memory pool 复用**：多张图共享一个 `torch.cuda.graph_pool_handle()` 的 pool
   与同一条捕获流，避免每张图各占一份中间 buffer。静态输出只有**一份**
   `logits [max_batch, vocab]`，图内最后一步 `copy_` 进去，然后中间张量全部释放
   回 pool 供下一张图/下一步复用。
5. **输入拷贝不能同步**：默认 `copy_(cpu_tensor)` 会同步 stream（6 个小张量就是 6 次
   同步，图省下的时间全还回去）。所以每张图配一份 **pinned host buffer**，replay 前
   用 `copy_(..., non_blocking=True)` 把 6 个输入异步排进当前 stream，紧接着 replay，
   顺序由 stream 保证。

接口
----
    runner = CudaGraphRunner(model, kv_pool, max_batch=32, max_blocks=256)
    logits = runner.replay(input_ids, positions, caches)   # 返回静态 logits 的前 N 行

`replay` 的约束：
- 每条 sequence 本 step 正好 1 个 token（decode）；
- `caches` 按 batch 顺序给出；调用前 `c.seq_len` 是本 step 前的长度（KV 已写到的位置）；
- 返回的是**静态输出张量的视图**，下一次 replay 会覆写它 —— 调用方要立刻取走结果。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

from ..model.qwen2 import Qwen2ForCausalLM


def graph_buckets(max_batch: int) -> List[int]:
    """decode 图的 batch 分桶：1, 3, 7, 15, …, max_batch（2^k−1，最后一个截到 max_batch）。

    纯 Python，便于单测（不依赖 CUDA）。
    """
    if max_batch < 1:
        raise ValueError("max_batch 必须 >= 1")
    out = []
    n = 1
    while n < max_batch:
        out.append(n)
        n = n * 2 + 1
    out.append(max_batch)
    return sorted(set(out))


class _BatchGraph:
    """一个 batch size 的图 + 它的静态（device / pinned host）输入 buffer。"""

    def __init__(self, batch: int, max_blocks: int, device: torch.device):
        self.batch = batch
        # device 侧输入：图里只引用它们的地址，replay 前由 pinned buffer 异步拷入
        self.input_ids = torch.zeros(batch, dtype=torch.long, device=device)
        self.positions = torch.zeros(batch, dtype=torch.long, device=device)
        self.block_tables = torch.zeros((batch, max_blocks), dtype=torch.int32, device=device)
        self.seq_lens = torch.zeros(batch, dtype=torch.int32, device=device)
        self.write_block = torch.zeros(batch, dtype=torch.long, device=device)
        self.write_slot = torch.zeros(batch, dtype=torch.long, device=device)
        # host 侧 pinned buffer（异步 H2D 的源；不 pinned 的话 copy_ 会退化成同步）
        self.input_ids_h = torch.zeros(batch, dtype=torch.long, pin_memory=True)
        self.positions_h = torch.zeros(batch, dtype=torch.long, pin_memory=True)
        self.block_tables_h = torch.zeros((batch, max_blocks), dtype=torch.int32, pin_memory=True)
        self.seq_lens_h = torch.zeros(batch, dtype=torch.int32, pin_memory=True)
        self.write_block_h = torch.zeros(batch, dtype=torch.long, pin_memory=True)
        self.write_slot_h = torch.zeros(batch, dtype=torch.long, pin_memory=True)
        self.graph: Optional[torch.cuda.CUDAGraph] = None

    def static_dict(self, max_blocks: int) -> dict:
        return {
            "block_tables": self.block_tables,
            "seq_lens": self.seq_lens,
            "write_block": self.write_block,
            "write_slot": self.write_slot,
            "max_blocks": max_blocks,
        }

    def copy_inputs_async(self) -> None:
        """把 pinned host buffer 异步拷到 device（同一条 stream 上排在 replay 之前）。"""
        self.input_ids.copy_(self.input_ids_h, non_blocking=True)
        self.positions.copy_(self.positions_h, non_blocking=True)
        self.block_tables.copy_(self.block_tables_h, non_blocking=True)
        self.seq_lens.copy_(self.seq_lens_h, non_blocking=True)
        self.write_block.copy_(self.write_block_h, non_blocking=True)
        self.write_slot.copy_(self.write_slot_h, non_blocking=True)


class CudaGraphRunner:
    """按 batch 分桶捕获 decode graph（桶 = 1, 3, 7, 15, …, max_batch），replay 时填静态 buffer。

    `replay` 接收任意 1..max_batch 个 sequence：按最小够用的桶选图，多出来的行
    用第 0 条 seq 的占位（这些行的 logits 被丢弃，不该被读到）。
    """

    def __init__(
        self,
        model: Qwen2ForCausalLM,
        kv_pool,
        *,
        max_batch: int,
        max_blocks: int,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("CudaGraphRunner 需要 CUDA")
        self.model = model
        self.kv_pool = kv_pool
        self.max_batch = int(max_batch)
        self.max_blocks = int(max_blocks)
        self.block_size = kv_pool.block_size
        self.max_tokens = self.max_blocks * self.block_size
        self.device = kv_pool.device
        self.graphs: Dict[int, _BatchGraph] = {}
        self.num_failures = 0
        # 所有图共享的静态输出（模型 dtype）。每张图在末尾把自己的 [N, vocab] 结果
        # copy 进前 N 行；分桶后只占一份 [max_batch, vocab] 的显存（fp16 ~10MB）。
        self.logits = torch.zeros(
            (self.max_batch, model.config.vocab_size), dtype=model.dtype, device=self.device
        )
        # 共享 memory pool + 同一条捕获流（torch 文档：共享 pool 必须用同一条 stream）
        self._pool = torch.cuda.graph_pool_handle()
        self._capture_stream = torch.cuda.Stream()
        self._capture()

    # ------------------------------------------------------------------
    # 捕获
    # ------------------------------------------------------------------
    def _capture(self) -> None:
        # 按 2^k−1 分桶捕获（1, 3, 7, 15, …, max_batch）：n 的图同时承接
        # (n 的前一桶, n] 的 batch（pad 到 n，多余行的 cache 复用第 0 条 seq 的占位 ——
        # 写进去也无害，replay 返回时只取前 n_real 行）。比 1..max_batch 线性捕获少
        # 一半以上张数，启动时间与静态 buffer 显存都随之下降。
        for n in self.buckets:
            g = _BatchGraph(n, self.max_blocks, self.device)
            try:
                self._capture_one(n, g)
                self.graphs[n] = g
            except Exception as exc:  # noqa: BLE001
                # 捕获失败不能把整个引擎拖死：这个桶的 batch 退回 eager 路径
                self.num_failures += 1
                print(f"[cuda_graph] bucket={n} 捕获失败，退回 eager: {exc!r}")

    @property
    def buckets(self) -> List[int]:
        return graph_buckets(self.max_batch)

    def _pick_bucket(self, n: int) -> Optional[int]:
        """选最小可用的桶 >= n；桶没捕获成功（捕获失败）返回 None。"""
        for b in sorted(self.graphs):
            if b >= n:
                return b
        return None

    def _capture_one(self, n: int, g: _BatchGraph) -> None:
        """标准捕获配方：side stream 预热 → 同步 → 捕获。"""
        # 捕获用的 dummy caches 必须属于真实 kv_pool：图里的 KV 写入算子
        # `pool.keys[layer, write_block, write_slot] = k` 会把 key 指针地址写死。
        # 捕获时 write_block / write_slot 都是 0 → 只写物理块 0 的第 0 槽；
        # 真实请求第一次写块 0 的第 0 槽时会覆写它，所以不会污染后续结果。
        # static_decode 路径不读 block_table（块表来自静态 buffer），dummy 块表留空即可。
        dummy = [self.kv_pool.allocate_sequence() for _ in range(n)]

        stream = self._capture_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):                      # 预热两遍：cuBLAS / Triton / allocator
                with torch.no_grad():
                    self.model.forward_packed(
                        g.input_ids, g.positions, list(range(n + 1)), dummy, list(range(n)),
                        static_decode=g.static_dict(self.max_blocks),
                    )
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, pool=self._pool, stream=stream):
            with torch.no_grad():
                out = self.model.forward_packed(
                    g.input_ids, g.positions, list(range(n + 1)), dummy, list(range(n)),
                    static_decode=g.static_dict(self.max_blocks),
                )
            # out 是图内中间张量：copy 进共享静态输出后引用即丢弃，pool 可把它复用给
            # 下一张图的捕获 / replay。
            self.logits[:n].copy_(out)
        g.graph = gr

    # ------------------------------------------------------------------
    # replay
    # ------------------------------------------------------------------
    def can_run(self, n: int) -> bool:
        return self._pick_bucket(n) is not None

    def replay(
        self,
        input_ids: List[int],
        positions: List[int],
        caches: List,                      # SequenceKVCache，按 batch 顺序（len(caches)=N）
    ) -> torch.Tensor:
        """decode 步（每条 seq 1 个 token）的 replay。

        填静态 buffer → replay → 推进 caches.seq_len → 返回静态 logits 的前 N 行。
        N 可以是 1..max_batch 任意值：按最小够用的桶选图，多出来的行（桶大小 - N）
        用第 0 条 seq 的 cache 占位（静态写入会重复写同一槽位，无害；其 logits 行
        不会被消费）。
        """
        n = len(caches)
        bucket = self._pick_bucket(n)
        if bucket is None:
            raise KeyError(f"没有能承接 batch={n} 的 CUDA Graph（已捕获的桶: {sorted(self.graphs)}）")
        if len(input_ids) != n or len(positions) != n:
            raise ValueError(f"input_ids/positions 长度应为 {n}")
        g = self.graphs[bucket]

        # 1) host 侧状态：按需申请块、算 write_block / write_slot / 新的 seq_len
        bs = self.block_size
        bt_rows: List[List[int]] = []
        seq_ends: List[int] = []
        wblocks: List[int] = []
        wslots: List[int] = []
        for c in caches:
            pre = c.seq_len
            end = pre + 1
            if end > self.max_tokens:
                raise ValueError(f"seq_len {end} 超过 CUDA Graph 块表上限 {self.max_tokens}")
            need = (end + bs - 1) // bs
            while len(c.block_table) < need:
                c.block_table.append(self.kv_pool.allocator.allocate())
            blocks = c.block_table.as_list()
            # 块表宽度固定为 max_blocks，尾部补 0：kernel 按 seq_len 算出的 n_blocks 截断，
            # 不会读到尾部；真实请求的一步最多新增 1 个块，所以不会超宽。
            bt_rows.append(blocks[: self.max_blocks] +
                           [0] * max(0, self.max_blocks - len(blocks)))
            wblocks.append(c.block_table[pre // bs])
            wslots.append(pre % bs)
            seq_ends.append(end)

        # 1b) 补齐到桶大小：多出来的行复用第 0 条 seq 的 cache（同地址写入，覆盖无害）
        pads = bucket - n
        if pads > 0:
            bt_rows.extend([bt_rows[0]] * pads)
            seq_ends.extend([seq_ends[0]] * pads)
            wblocks.extend([wblocks[0]] * pads)
            wslots.extend([wslots[0]] * pads)

        # 2) 写 pinned host buffer（纯 host memcpy，不碰 GPU）
        #    input_ids/positions 只有 n 个真实值（bucket 行由下面 pad 补），其余数组
        #    上面已经 pad 到 bucket 长度
        g.input_ids_h[:n].copy_(torch.tensor(input_ids, dtype=torch.long))
        g.positions_h[:n].copy_(torch.tensor(positions, dtype=torch.long))
        g.block_tables_h.copy_(torch.tensor(bt_rows, dtype=torch.int32))
        g.seq_lens_h.copy_(torch.tensor(seq_ends, dtype=torch.int32))
        g.write_block_h.copy_(torch.tensor(wblocks, dtype=torch.long))
        g.write_slot_h.copy_(torch.tensor(wslots, dtype=torch.long))
        if pads > 0:
            # 占位行的 input_ids/positions 取第 0 条 seq 的值（任意合法 token 都行）
            g.input_ids_h[n:] = g.input_ids_h[0]
            g.positions_h[n:] = g.positions_h[0]

        # 3) 异步 H2D（同 stream，排在 replay 之前）+ 整张图一次 launch
        g.copy_inputs_async()
        g.graph.replay()

        # 4) 推进 host 侧 seq_len（图里不会重跑 Python，所以必须在这里做）
        for c, end in zip(caches, seq_ends):
            c.seq_len = end
        return self.logits[:n]


class VerifyGraphRunner:
    """投机解码「验证步」的 CUDA Graph：1 条 seq 一次喂 L 个 token（L = γ）。

    为什么单独一个类：`CudaGraphRunner` 是 decode（每条 seq 1 token）的图；
    验证步是「1 条 seq、q_len=L、带 causal mask」的 varlen 路（`paged_varlen_attn`），
    形状在捕获时固定（L 固定、块表宽度固定），所以可以按 L 各捕一张图。

    单 token 解码那步仍走 `CudaGraphRunner`（batch=1）；这里只补「一次算 L 个」
    那一张图 —— 否则验证步仍是 eager，28 层逐层 launch 淹掉所有投机收益
    （实测：只开 draft+单 token 图时加速比 vs graph 基线只有 0.37）。

    与 CudaGraphRunner 的静态 buffer 区别：
      - 写 KV 是 L 个位置（write_block[L] / write_slot[L]），不是 1 个；
      - 需要 positions[L] / cu_seqlens[2] / 每条 seq 的 seq_len（= past+L）；
      - logits 输出 L 行（每个位置都要，逐位比对用）而非 1 行。
    """

    def __init__(self, model: Qwen2ForCausalLM, kv_pool, *, q_len: int, max_blocks: int):
        if not torch.cuda.is_available():
            raise RuntimeError("VerifyGraphRunner 需要 CUDA")
        self.model = model
        self.kv_pool = kv_pool
        self.q_len = int(q_len)
        self.max_blocks = int(max_blocks)
        self.block_size = kv_pool.block_size
        self.device = kv_pool.device
        self.logits = torch.zeros(
            (self.q_len, model.config.vocab_size), dtype=model.dtype, device=self.device
        )
        # 静态输入（device + pinned host 各一份，和 CudaGraphRunner 同套路）
        self.input_ids = torch.zeros(self.q_len, dtype=torch.long, device=self.device)
        self.positions = torch.zeros(self.q_len, dtype=torch.long, device=self.device)
        self.block_tables = torch.zeros((1, self.max_blocks), dtype=torch.int32, device=self.device)
        self.seq_lens = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.write_block = torch.zeros(self.q_len, dtype=torch.long, device=self.device)
        self.write_slot = torch.zeros(self.q_len, dtype=torch.long, device=self.device)
        # 静态 varlen 路需要 po_t（每个 token 的绝对位置）与 cu_seqlens（单条 seq）
        self.pos_t = torch.zeros(self.q_len, dtype=torch.int32, device=self.device)
        self.cu_seqlens = torch.tensor([0, self.q_len], dtype=torch.int32, device=self.device)
        self.input_ids_h = torch.zeros(self.q_len, dtype=torch.long, pin_memory=True)
        self.positions_h = torch.zeros(self.q_len, dtype=torch.long, pin_memory=True)
        self.block_tables_h = torch.zeros((1, self.max_blocks), dtype=torch.int32, pin_memory=True)
        self.seq_lens_h = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.write_block_h = torch.zeros(self.q_len, dtype=torch.long, pin_memory=True)
        self.write_slot_h = torch.zeros(self.q_len, dtype=torch.long, pin_memory=True)
        self.pos_t_h = torch.zeros(self.q_len, dtype=torch.int32, pin_memory=True)

        self._pool = torch.cuda.graph_pool_handle()
        self._stream = torch.cuda.Stream()
        self._capture()

    def _capture(self) -> None:
        # 捕获用的 dummy seq 属于真实 kv_pool（图里 KV 写入的地址要写死）；
        # 块表留空 —— varlen 路从静态 buffer 读块表，不读 cache。
        dummy = self.kv_pool.allocate_sequence()
        stream = self._stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                with torch.no_grad():
                    self._fwd(dummy)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, pool=self._pool, stream=stream):
            with torch.no_grad():
                out = self._fwd(dummy)
            self.logits.copy_(out)
        self.graph = gr

    def _fwd(self, dummy) -> torch.Tensor:
        """静态调用 forward_packed 的 varlen 路（不读 c.seq_len，全部来自静态 buffer）。"""
        T = self.q_len
        return self.model.forward_packed(
            self.input_ids,
            self.positions,
            [0, T],
            [dummy],
            list(range(T)),
            static_varlen={
                "block_tables": self.block_tables,
                "seq_lens": self.seq_lens,
                "write_block": self.write_block,
                "write_slot": self.write_slot,
                "pos_t": self.pos_t,
                "cu_seqlens": self.cu_seqlens,
            },
        )

    def replay(self, tokens: List[int], pos0: int, cache) -> torch.Tensor:
        """对一条 seq 的 L 个连续 token 做一次前向（验证步），返回 [L, vocab]。

        `cache.seq_len` 必须等于 `pos0`（这 L 个 token 写到 pos0..pos0+L-1）。
        返回静态输出 buffer 的视图 —— 调用方要立刻取走或 clone。
        """
        if len(tokens) != self.q_len:
            raise ValueError(f"tokens 长度应为 {self.q_len}，得到 {len(tokens)}")
        bs = self.block_size
        end = pos0 + self.q_len
        if end > self.max_blocks * bs:
            raise ValueError(f"seq_len {end} 超过块表上限 {self.max_blocks * bs}")
        need = (end + bs - 1) // bs
        while len(cache.block_table) < need:
            cache.block_table.append(self.kv_pool.allocator.allocate())
        blocks = cache.block_table.as_list()
        self.input_ids_h.copy_(torch.tensor(tokens, dtype=torch.long))
        self.positions_h.copy_(torch.arange(pos0, end, dtype=torch.long))
        self.block_tables_h.copy_(
            torch.tensor([blocks[: self.max_blocks] + [0] * max(0, self.max_blocks - len(blocks))],
                         dtype=torch.int32)
        )
        self.seq_lens_h.fill_(end)
        wb, ws = [], []
        for p in range(pos0, end):
            wb.append(blocks[p // bs])
            ws.append(p % bs)
        self.write_block_h.copy_(torch.tensor(wb, dtype=torch.long))
        self.write_slot_h.copy_(torch.tensor(ws, dtype=torch.long))
        self.pos_t_h.copy_(torch.arange(pos0, end, dtype=torch.int32))

        self.input_ids.copy_(self.input_ids_h, non_blocking=True)
        self.positions.copy_(self.positions_h, non_blocking=True)
        self.block_tables.copy_(self.block_tables_h, non_blocking=True)
        self.seq_lens.copy_(self.seq_lens_h, non_blocking=True)
        self.write_block.copy_(self.write_block_h, non_blocking=True)
        self.write_slot.copy_(self.write_slot_h, non_blocking=True)
        self.pos_t.copy_(self.pos_t_h, non_blocking=True)
        self.graph.replay()
        cache.seq_len = end
        return self.logits

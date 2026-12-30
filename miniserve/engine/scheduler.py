"""Continuous batching 调度器（Phase 3）。

核心职责：每个 step 决定「这一轮把哪些 sequence 的哪些 token 喂进模型」。

三条约束：

1. **token budget**（`max_num_batched_tokens`）：一轮里所有 sequence 的 token 总数
   不能超过这个值。decode 每条只花 1 个 token，剩下的预算给 prefill。
2. **chunked prefill**：长 prompt 不一次喂完，而是切成 `prefill_chunk_size` 的块跨 step 喂。
   好处：一个 2000 token 的 prefill 不会把同批里正在 decode 的请求全部堵死。
   代价：实现上要维护 `num_computed_tokens`（喂到哪了）。
3. **抢占（recompute）**：块池不够时，从 running 队列里挑一条踢掉，
   释放它的块、把 `num_computed_tokens` 归零、退回 waiting 重新 prefill。

顺序：先跑 running（decode / 未喂完的 prefill），再收 waiting 的新请求。
同一个 step 里混着 decode 和 prefill 是 continuous batching 的关键 ——
prefill 的长计算被摊到很多个 decode step 上，TPOT 不会被一个大 prefill 打到几十毫秒。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Tuple

from ..cache.block_allocator import blocks_for
from ..config import SchedulerConfig
from .sequence import Sequence


@dataclass
class ScheduledStep:
    """一个 step 的调度结果。

    `seqs[i]` 要喂 `num_new_tokens[i]` 个 token，起点是 `seqs[i].num_computed_tokens`。
    """

    seqs: List[Sequence] = field(default_factory=list)
    num_new_tokens: List[int] = field(default_factory=list)
    preempted: List[Sequence] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(self.num_new_tokens)

    def __len__(self) -> int:
        return len(self.seqs)


class Scheduler:
    def __init__(self, config: SchedulerConfig, kv_pool):
        self.config = config
        self.kv_pool = kv_pool
        self.waiting: Deque[Sequence] = deque()
        self.running: List[Sequence] = []
        self.finished: List[Sequence] = []
        self.num_preemptions = 0
        self.num_steps = 0

    # ---- 队列操作 ----
    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting) or bool(self.running)

    def finish(self, seq: Sequence) -> None:
        """标记完成并移出 running；调用方负责释放 KV 块。"""
        if seq in self.running:
            self.running.remove(seq)
        self.finished.append(seq)

    @property
    def num_free_blocks(self) -> int:
        return self.kv_pool.allocator.num_free

    # ---- 每条 sequence 这一步要喂几个 token ----
    def next_tokens_for(self, seq: Sequence) -> int:
        """prompt 还没算完 → 剩余量（受 chunk 上限约束）；已算完 → 1（decode）。"""
        pending = seq.num_pending_tokens
        if pending <= 0:
            return 0
        if seq.is_prefill:
            if not self.config.enable_chunked_prefill:
                return pending
            return min(pending, self.config.prefill_chunk_size)
        return 1

    def _fits(self, seq: Sequence, num_tokens_after: int) -> bool:
        """这一 step 之后该 seq 总共需要多少块 ≤ 已有块 + 空闲块。"""
        need = blocks_for(num_tokens_after, self.kv_pool.block_size)
        extra = max(0, need - len(seq.kv.block_table))
        return extra <= self.num_free_blocks

    # ---- 抢占 ----
    def _can_swap(self, seq: Sequence) -> bool:
        """O9-b：这条 seq 能否用 swap 式抢占（配置开启 + kv 实现了 swap_out）。"""
        return (
            bool(getattr(self.config, "enable_swap", False))
            and seq.kv is not None
            and hasattr(seq.kv, "swap_out")
            and getattr(seq.kv, "seq_len", 0) > 0
        )

    def _preempt(self, seq: Sequence, out: List[Sequence]) -> None:
        """抢占：优先 swap（KV 挪 CPU、进度保留），否则 recompute（丢 KV 重算）。"""
        if seq in self.running:
            self.running.remove(seq)
        if self._can_swap(seq):
            data = seq.kv.swap_out()
            if data is not None:
                seq.reset_for_swap(data)
                self.waiting.appendleft(seq)
                self.num_preemptions += 1
                out.append(seq)
                return
        if seq.kv is not None:
            seq.kv.free()
        seq.reset_for_recompute()
        self.waiting.appendleft(seq)
        self.num_preemptions += 1
        out.append(seq)

    # ---- 调度 ----
    def schedule(self) -> ScheduledStep:
        cfg = self.config
        step = ScheduledStep()
        budget = cfg.max_num_batched_tokens
        self.num_steps += 1

        # ---- 1) running：块不够时抢占（从队尾开始踢）----
        while True:
            blocked = None
            for seq in reversed(self.running):
                n = self.next_tokens_for(seq)
                if n > 0 and not self._fits(seq, seq.num_computed_tokens + n):
                    blocked = seq
                    break
            if blocked is None:
                break
            self._preempt(blocked, step.preempted)

        # ---- 2) running：decode 或 续 chunked prefill ----
        for seq in list(self.running):
            if budget <= 0:
                break
            n = self.next_tokens_for(seq)
            if n <= 0:
                continue
            n = min(n, budget)
            if not self._fits(seq, seq.num_computed_tokens + n):
                break
            step.seqs.append(seq)
            step.num_new_tokens.append(n)
            budget -= n

        # ---- 3) waiting：按 chunk 收新请求（预算/并发上限用完就停）----
        # 本 step 刚被抢占的 seq 不再立刻收回来（否则会无限抢占抖动）
        preempted_now = {id(s) for s in step.preempted}
        while self.waiting and budget > 0 and len(self.running) < cfg.max_num_sequences:
            seq = self.waiting[0]
            if id(seq) in preempted_now:
                break
            n = self.next_tokens_for(seq)
            if n <= 0:
                self.waiting.popleft()
                continue
            n = min(n, budget)
            if not self._fits(seq, seq.num_computed_tokens + n):
                break
            # O9-b：swapped seq 回来时先 swap_in（申请块、从 CPU 拷回 KV），
            # 它保留着被抢占前的 num_computed_tokens，直接接着算
            if seq.swapped_kv is not None:
                if len(seq.kv.block_table) > 0:
                    # 理论上不应发生（swap_out 已释放）；保护性清掉避免重复占块
                    seq.kv.free()
                seq.kv.swap_in(seq.swapped_kv)
                seq.swapped_kv = None
                # swap_in 之后块数可能变了（按 seq_len 重新申请），
                # 重新检查一次是否真的放得下（swap_in 已分配完，直接继续）
            self.waiting.popleft()
            self.running.append(seq)
            step.seqs.append(seq)
            step.num_new_tokens.append(n)
            budget -= n

        return step

    def snapshot(self) -> Tuple[int, int, int]:
        return (len(self.waiting), len(self.running), len(self.finished))

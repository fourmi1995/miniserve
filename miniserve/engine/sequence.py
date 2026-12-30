"""一条请求在引擎里的状态（Phase 3）。

状态机：

    WAITING ──admit──▶ RUNNING ──eos / max_new──▶ FINISHED
                          │
                          └─被抢占─▶ WAITING（recompute：释放 KV，重新 prefill）

统一视图（与 vLLM 的 `seq.get_token_ids()` 同语义）：

    token_ids = prompt_ids + output_ids

`num_computed_tokens` 是「这段 token_ids 里已经算进 KV 的前缀长度」：
- `num_computed_tokens < len(prompt_ids)` → 还在 prefill（chunked 时跨 step 推进）；
- 之后进入 decode，每步算 1 个 token。

抢占时 `num_computed_tokens` 归零、**`output_ids` 保留** —— 重新 prefill 会把
「原始 prompt + 已生成的 token」整段再算一遍，所以结果与不抢占完全一致。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from ..sampling import SamplingParams


class SequenceStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Sequence:
    seq_id: int
    prompt_ids: List[int]
    max_new_tokens: int = 64
    sampling: SamplingParams = field(default_factory=SamplingParams)
    eos_token_id: Optional[int] = None

    output_ids: List[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    num_computed_tokens: int = 0
    kv: object = None            # SequenceKVCache（paged 模式），由 engine 挂上
    finish_reason: str = ""

    # O9-b：swap-on-preempt。被抢占时 KV 不丢弃而是挪到 CPU（`swapped_kv` 非 None
    # 表示「KV 在 CPU 上、物理块已归还」）；下次被调度回来时先 swap_in 拷回。
    # 为 None 时是普通状态（或无 swap 支持，走 recompute）。
    swapped_kv: object = None

    # O7：logprobs（仅当请求要时才由 engine 填；默认关闭不影响性能）
    return_logprobs: bool = False
    top_logprobs: int = 0
    output_logprobs: List[dict] = field(default_factory=list)

    # 计时（wall clock 秒）
    arrival_time: float = 0.0
    first_token_time: Optional[float] = None
    last_token_time: Optional[float] = None

    def __post_init__(self) -> None:
        if self.arrival_time == 0.0:
            self.arrival_time = time.perf_counter()

    # ---- 长度 ----
    @property
    def token_ids(self) -> List[int]:
        """prompt + 已生成（统一视图）。"""
        return self.prompt_ids + self.output_ids

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_ids)

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def is_prefill(self) -> bool:
        """prompt 还没算完 → 下一步走 prefill（可能是一个 chunk）。"""
        return self.num_computed_tokens < len(self.prompt_ids)

    @property
    def num_pending_tokens(self) -> int:
        """token_ids 里还没算进 KV 的数量。"""
        return self.num_tokens - self.num_computed_tokens

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    # ---- 状态推进 ----
    def append_output(self, token_id: int, now: Optional[float] = None) -> None:
        now = time.perf_counter() if now is None else now
        self.output_ids.append(token_id)
        if self.first_token_time is None:
            self.first_token_time = now
        self.last_token_time = now

    def mark_finished(self, reason: str) -> None:
        self.status = SequenceStatus.FINISHED
        self.finish_reason = reason

    def reset_for_recompute(self) -> None:
        """被抢占后重新 prefill：只把 KV 进度清零，prompt/output 都不动。

        因为 `token_ids = prompt_ids + output_ids`，重新 prefill 会把已生成的
        token 一起再算一遍 —— 这就是 recompute 抢占的语义。
        """
        self.num_computed_tokens = 0
        self.first_token_time = None
        self.last_token_time = None
        self.status = SequenceStatus.WAITING

    def reset_for_swap(self, swapped) -> None:
        """O9-b：swap 式抢占。`num_computed_tokens` 保留（KV 在 CPU 没丢），
        只是把 KV 挪走（`swapped_kv` 记账）并回到 waiting。"""
        self.swapped_kv = swapped
        self.first_token_time = None
        self.last_token_time = None
        self.status = SequenceStatus.WAITING

    # ---- 计时 ----
    @property
    def ttft_ms(self) -> float:
        if self.first_token_time is None:
            return 0.0
        return (self.first_token_time - self.arrival_time) * 1000

    @property
    def tpot_ms(self) -> float:
        """首 token 之后每个 token 的平均耗时。"""
        n = self.num_output_tokens
        if n <= 1 or self.first_token_time is None or self.last_token_time is None:
            return 0.0
        return (self.last_token_time - self.first_token_time) * 1000 / (n - 1)

    @property
    def e2e_ms(self) -> float:
        if self.last_token_time is None:
            return 0.0
        return (self.last_token_time - self.arrival_time) * 1000

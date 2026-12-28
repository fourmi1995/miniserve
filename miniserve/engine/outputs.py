"""引擎的输出类型与 step 统计（引擎各版本共用）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class GenerationOutput:
    """单个请求的生成结果。"""

    token_ids: List[int]
    finish_reason: str = "stop"
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0


@dataclass
class StepResult:
    """一次 step 的统计，用于 benchmark 与调试。"""

    num_seqs: int = 0
    num_tokens: int = 0
    num_prefill_seqs: int = 0
    num_decode_seqs: int = 0
    num_preempted: int = 0
    num_finished: int = 0
    step_ms: float = 0.0

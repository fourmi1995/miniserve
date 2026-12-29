"""MiniServe 引擎。

两个版本：

- `engine.LLMEngine`      —— Phase 3 continuous batching（当前主引擎）
- `serial.LLMEngine`      —— Phase 1/2 串行基线（保留用于 benchmark 对照）

`outputs` 里是两者共用的输出类型。
"""

from .engine import LLMEngine
from .outputs import GenerationOutput, StepResult
from .scheduler import Scheduler, ScheduledStep
from .sequence import Sequence, SequenceStatus
from .serial import LLMEngine as SerialLLMEngine
from .speculative import SpeculativeDecoder, SpeculativeStats

__all__ = [
    "LLMEngine",
    "SerialLLMEngine",
    "GenerationOutput",
    "StepResult",
    "Scheduler",
    "ScheduledStep",
    "Sequence",
    "SequenceStatus",
    "SpeculativeDecoder",
    "SpeculativeStats",
]

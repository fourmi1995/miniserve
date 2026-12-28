"""Phase 6：Serving 层（FastAPI + SSE）。

- `runner.EngineRunner`  独立线程持有 `LLMEngine`，把每个 step 的新 token 推给异步调用方
- `api.create_app`       组装 FastAPI 应用（`/v1/chat/completions`、`/health`、`/v1/models`）
- `api.main`             CLI：`python -m miniserve.server.api --model <dir> --port 8000`

只暴露最小可用的 OpenAI 兼容子集：chat completions 的 `stream=true/false`。
"""

from .api import ChatTokenizer, create_app
from .runner import EngineRunner, RequestHandle, StreamEvent

__all__ = [
    "ChatTokenizer",
    "EngineRunner",
    "RequestHandle",
    "StreamEvent",
    "create_app",
]

"""Phase 6：Serving 层（FastAPI + SSE）。

- `runner.EngineRunner`  独立线程持有 `LLMEngine`，把每个 step 的新 token 推给异步调用方
- `api.create_app`       组装 FastAPI 应用（`/v1/chat/completions`、`/health`、`/v1/models`）
- `api.main`             CLI：`python -m miniserve.server.api --model <dir> --port 8000`

只暴露最小可用的 OpenAI 兼容子集：chat completions 的 `stream=true/false`。

`create_app` / `ChatTokenizer` 用模块级 `__getattr__` 延迟导入：
`python -m miniserve.server.api` 会先 import 本包，若这里顶层 import `.api`
会触发 `runpy` 的 RuntimeWarning。
"""

from .runner import EngineRunner, RequestHandle, StreamEvent

__all__ = [
    "ChatTokenizer",
    "EngineRunner",
    "RequestHandle",
    "StreamEvent",
    "create_app",
]


def __getattr__(name):
    if name in ("ChatTokenizer", "create_app"):
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

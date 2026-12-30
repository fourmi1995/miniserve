"""FastAPI + SSE 的 OpenAI 兼容子集（Phase 6）。

只实现 `/v1/chat/completions` 的 `stream=true / false`，加 `/health` 与 `/v1/models`。
目的不是做「完整 OpenAI 面」，而是给 continuous batching 一个真实的并发入口：
`benchmarks/bench_http.py` 用 httpx 并发打这个接口，测出「并发 → 吞吐 / TTFT / TPOT」曲线。

请求流程：

    POST /v1/chat/completions
      → tokenizer 套 chat template → prompt_ids
      → runner.submit()（进引擎队列，不阻塞事件循环）
      → stream=true: 逐 token 产出 SSE `data: {...}`，最后 `data: [DONE]`
      → stream=false: 等 finish 事件，一次性返回完整 JSON

注意：tokenizer 只在 HTTP 层用；引擎内部只认 token id，所以「不复现 tokenizer」的
Non-goal 依然成立（这里直接用 HF tokenizer 的 chat template）。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..engine import LLMEngine
from ..sampling import SamplingParams
from .runner import EngineRunner, QueueFull, RequestHandle, StreamEvent


class _StopMatcher:
    """stop 序列过滤：流式时保留最多 max_len-1 个尾部字符（可能是 stop 的前缀），
    非流式时一次性截断。命中 stop 后置 `stopped=True`（调用方把 finish_reason 改 stop）。
    """

    def __init__(self, stops: List[str]):
        self.stops = [s for s in stops if s]
        self.max_len = max((len(s) for s in self.stops), default=0)
        self.text = ""        # 收到的全部文本
        self.emitted = 0      # 已发给客户端的字符数
        self.stopped = False

    def feed(self, delta: str) -> str:
        if self.stopped or not delta:
            return ""
        self.text += delta
        return self._drain(final=False)

    def flush(self) -> str:
        if self.stopped:
            return ""
        return self._drain(final=True)

    def _drain(self, final: bool) -> str:
        if not self.stops:
            out = self.text[self.emitted:]
            self.emitted = len(self.text)
            return out
        idx = -1
        for s in self.stops:
            j = self.text.find(s, self.emitted)
            if j != -1 and (idx == -1 or j < idx):
                idx = j
        if idx != -1:
            self.stopped = True
            out = self.text[self.emitted:idx]
            self.emitted = idx
            return out
        if final:
            out = self.text[self.emitted:]
            self.emitted = len(self.text)
            return out
        safe_end = max(self.emitted, len(self.text) - (self.max_len - 1))
        out = self.text[self.emitted:safe_end]
        self.emitted = safe_end
        return out


def _parse_stops(body: Dict[str, Any]) -> List[str]:
    s = body.get("stop")
    if s is None:
        return []
    if isinstance(s, str):
        return [s] if s else []
    if isinstance(s, list):
        return [str(x) for x in s if x]
    return []


def _truncate_at_stop(text: str, stops: List[str]) -> tuple[str, bool]:
    idx = -1
    for s in stops:
        j = text.find(s)
        if j != -1 and (idx == -1 or j < idx):
            idx = j
    if idx == -1:
        return text, False
    return text[:idx], True


# ---------------------------------------------------------------------------
# tokenizer 封装：chat template + 增量 detokenize
# ---------------------------------------------------------------------------
class ChatTokenizer:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.eos_token_id = tokenizer.eos_token_id

    def encode_chat(self, messages: List[Dict[str, str]]) -> List[int]:
        """套 Qwen 的 chat template，返回 prompt token ids。"""
        if getattr(self.tok, "chat_template", None):
            text = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            return list(self.tok.encode(text, add_special_tokens=False))
        # 退路：没有 chat_template 时拼一个朴素格式
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        parts.append("assistant:")
        return list(self.tok.encode("\n".join(parts), add_special_tokens=True))

    def decode(self, token_ids: List[int]) -> str:
        return self.tok.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def encode_text(self, text: str) -> List[int]:
        """纯文本 prompt 编码（`/v1/completions` 用，不套 chat template）。"""
        try:
            return list(self.tok.encode(text, add_special_tokens=False))
        except TypeError:
            return list(self.tok.encode(text))


class _IncrementalDecoder:
    """把逐 token 的 ids 变成增量文本（处理 BPE 多字节字符被切开的情况）。"""

    def __init__(self, tokenizer: ChatTokenizer):
        self.tokenizer = tokenizer
        self.ids: List[int] = []
        self.sent = ""

    def add(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tokenizer.decode(self.ids)
        if text.startswith(self.sent):
            delta = text[len(self.sent):]
        else:
            # 极少数情况下 decode 会重排前缀（如合并字符）：退化为找最长公共前缀
            common = 0
            for a, b in zip(self.sent, text):
                if a != b:
                    break
                common += 1
            delta = text[common:]
        self.sent = text
        return delta

    def flush(self) -> str:
        """结束时补发可能残留的字符。"""
        return ""


# ---------------------------------------------------------------------------
# 应用
# ---------------------------------------------------------------------------
def create_app(engine: LLMEngine, tokenizer, *, eos_token_id: Optional[int] = None,
               max_pending: int = 256) -> FastAPI:
    chat_tok = ChatTokenizer(tokenizer)
    eos = chat_tok.eos_token_id if eos_token_id is None else eos_token_id
    runner = EngineRunner(engine, eos_token_id=eos, max_pending=max_pending)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runner.start()
        try:
            yield
        finally:
            runner.stop()

    app = FastAPI(title="MiniServe", version="0.1.0", lifespan=lifespan)
    app.state.runner = runner
    app.state.chat_tokenizer = chat_tok
    app.state.model_name = "miniserve"

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "steps": runner.steps,
            "waiting": len(engine.scheduler.waiting),
            "running": len(engine.scheduler.running),
            "finished": len(engine.scheduler.finished),
        }

    @app.get("/v1/models")
    async def models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": app.state.model_name, "object": "model", "owned_by": "miniserve"}],
        }

    @app.get("/metrics")
    async def metrics() -> Any:
        """最小 Prometheus 文本格式指标（无额外依赖）。"""
        sched = engine.scheduler
        lines = [
            ("miniserve_steps_total", runner.steps),
            ("miniserve_waiting_requests", len(sched.waiting)),
            ("miniserve_running_requests", len(sched.running)),
            ("miniserve_finished_requests", len(sched.finished)),
            ("miniserve_preemptions_total", sched.num_preemptions),
            ("miniserve_pending_requests", runner.num_pending),
        ]
        body = "".join(f"{name} {value}\n" for name, value in lines)
        return Response(content=body, media_type="text/plain; version=0.0.4")

    def _build_sampling(body: Dict[str, Any]) -> SamplingParams:
        temperature = float(body.get("temperature", 0.0) or 0.0)
        return SamplingParams(
            temperature=temperature,
            top_k=int(body.get("top_k", 0) or 0),
            top_p=float(body.get("top_p", 1.0) or 1.0),
        )

    def _reject_unsupported(body: Dict[str, Any]) -> None:
        # 还没实现的可选字段：明确 400，不要静默忽略让调用方以为生效了
        if body.get("logprobs") not in (None, False):
            raise HTTPException(status_code=400, detail="logprobs 暂不支持")
        if body.get("tools") or body.get("tool_choice"):
            raise HTTPException(status_code=400, detail="tools / tool_choice 暂不支持")

    def _submit(prompt_ids: List[int], max_tokens: int, body: Dict[str, Any]) -> RequestHandle:
        try:
            return runner.submit(prompt_ids, max_tokens, _build_sampling(body))
        except QueueFull as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        body = await request.json()
        messages = body.get("messages")
        if not messages or not isinstance(messages, list):
            raise HTTPException(status_code=400, detail="messages 必须是非空数组")
        max_tokens = int(body.get("max_tokens", 64) or 64)
        if max_tokens <= 0:
            raise HTTPException(status_code=400, detail="max_tokens 必须 > 0")
        stream = bool(body.get("stream", False))
        _reject_unsupported(body)
        stops = _parse_stops(body)
        prompt_ids = chat_tok.encode_chat(messages)
        if not prompt_ids:
            raise HTTPException(status_code=400, detail="prompt 编码后为空")
        handle = _submit(prompt_ids, max_tokens, body)
        model_name = body.get("model") or app.state.model_name
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if stream:
            async def event_stream() -> AsyncIterator[str]:
                try:
                    yield _sse(
                        _chunk(completion_id, created, model_name, delta={"role": "assistant", "content": ""})
                    )
                    decoder = _IncrementalDecoder(chat_tok)
                    stopm = _StopMatcher(stops)
                    while True:
                        event: StreamEvent = await handle.queue.get()
                        if event.kind == "token":
                            delta = decoder.add(event.token_id)
                            out = stopm.feed(delta)
                            if out:
                                yield _sse(
                                    _chunk(completion_id, created, model_name, delta={"content": out})
                                )
                        elif event.kind == "finish":
                            tail = stopm.feed(decoder.flush()) + stopm.flush()
                            if tail:
                                yield _sse(
                                    _chunk(completion_id, created, model_name, delta={"content": tail})
                                )
                            finish_reason = "stop" if stopm.stopped else event.finish_reason
                            yield _sse(
                                _chunk(
                                    completion_id, created, model_name,
                                    delta={}, finish_reason=finish_reason,
                                    usage={
                                        "prompt_tokens": len(prompt_ids),
                                        "completion_tokens": event.num_output_tokens,
                                        "total_tokens": len(prompt_ids) + event.num_output_tokens,
                                    },
                                )
                            )
                            yield "data: [DONE]\n\n"
                            break
                        elif event.kind == "error":
                            yield _sse({"error": {"message": event.error, "type": "engine_error"}})
                            yield "data: [DONE]\n\n"
                            break
                except asyncio.CancelledError:
                    handle.cancelled = True
                    raise
                finally:
                    if handle.seq is not None and not handle.seq.is_finished:
                        handle.cancelled = True

            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        # 非流式：收集所有 token 直到 finish
        decoder = _IncrementalDecoder(chat_tok)
        finish_reason = "stop"
        error: Optional[str] = None
        while True:
            event = await handle.queue.get()
            if event.kind == "token":
                decoder.add(event.token_id)
            elif event.kind == "finish":
                finish_reason = event.finish_reason or "stop"
                break
            elif event.kind == "error":
                error = event.error
                break
        if error is not None:
            return JSONResponse(status_code=500, content={"error": {"message": error}})
        content = decoder.sent + decoder.flush()
        content, hit = _truncate_at_stop(content, stops)
        if hit:
            finish_reason = "stop"
        usage = {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": handle.num_sent,
            "total_tokens": len(prompt_ids) + handle.num_sent,
        }
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage,
        }

    @app.post("/v1/completions")
    async def completions(request: Request) -> Any:
        """OpenAI 风格 `/v1/completions`：prompt 是裸文本（不套 chat template）。

        prompt 支持字符串或字符串数组；数组时逐条提交、按 index 返回（非流式）。
        流式只支持单条 prompt（与 OpenAI 一致：stream 下 prompt 必须是字符串）。
        """
        body = await request.json()
        prompt = body.get("prompt")
        if isinstance(prompt, str):
            prompts = [prompt]
        elif isinstance(prompt, list) and prompt and all(isinstance(p, str) for p in prompt):
            prompts = list(prompt)
        else:
            raise HTTPException(status_code=400, detail="prompt 必须是字符串或字符串数组")
        max_tokens = int(body.get("max_tokens", 16) or 16)
        if max_tokens <= 0:
            raise HTTPException(status_code=400, detail="max_tokens 必须 > 0")
        stream = bool(body.get("stream", False))
        _reject_unsupported(body)
        stops = _parse_stops(body)
        model_name = body.get("model") or app.state.model_name
        completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if stream:
            if len(prompts) != 1:
                raise HTTPException(status_code=400, detail="stream 模式下 prompt 必须是字符串")
            prompt_ids = chat_tok.encode_text(prompts[0])
            if not prompt_ids:
                raise HTTPException(status_code=400, detail="prompt 编码后为空")
            handle = _submit(prompt_ids, max_tokens, body)

            async def event_stream() -> AsyncIterator[str]:
                try:
                    decoder = _IncrementalDecoder(chat_tok)
                    stopm = _StopMatcher(stops)
                    while True:
                        event: StreamEvent = await handle.queue.get()
                        if event.kind == "token":
                            delta = stopm.feed(decoder.add(event.token_id))
                            if delta:
                                yield _sse(_complete_chunk(completion_id, created, model_name, delta))
                        elif event.kind == "finish":
                            tail = stopm.feed(decoder.flush()) + stopm.flush()
                            if tail:
                                yield _sse(_complete_chunk(completion_id, created, model_name, tail))
                            finish_reason = "stop" if stopm.stopped else event.finish_reason
                            yield _sse(_complete_chunk(
                                completion_id, created, model_name, "",
                                finish_reason=finish_reason,
                                usage={
                                    "prompt_tokens": len(prompt_ids),
                                    "completion_tokens": event.num_output_tokens,
                                    "total_tokens": len(prompt_ids) + event.num_output_tokens,
                                },
                            ))
                            yield "data: [DONE]\n\n"
                            break
                        elif event.kind == "error":
                            yield _sse({"error": {"message": event.error, "type": "engine_error"}})
                            yield "data: [DONE]\n\n"
                            break
                except asyncio.CancelledError:
                    handle.cancelled = True
                    raise
                finally:
                    if handle.seq is not None and not handle.seq.is_finished:
                        handle.cancelled = True

            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        choices: List[Dict[str, Any]] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        for idx, text in enumerate(prompts):
            prompt_ids = chat_tok.encode_text(text)
            if not prompt_ids:
                choices.append({"index": idx, "text": "", "finish_reason": "stop"})
                continue
            total_prompt_tokens += len(prompt_ids)
            handle = _submit(prompt_ids, max_tokens, body)
            decoder = _IncrementalDecoder(chat_tok)
            finish_reason = "stop"
            error: Optional[str] = None
            while True:
                event = await handle.queue.get()
                if event.kind == "token":
                    decoder.add(event.token_id)
                elif event.kind == "finish":
                    finish_reason = event.finish_reason or "stop"
                    break
                elif event.kind == "error":
                    error = event.error
                    break
            if error is not None:
                return JSONResponse(status_code=500, content={"error": {"message": error}})
            content, hit = _truncate_at_stop(decoder.sent + decoder.flush(), stops)
            if hit:
                finish_reason = "stop"
            total_completion_tokens += handle.num_sent
            choices.append({"index": idx, "text": content, "finish_reason": finish_reason})

        return {
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": choices,
            "usage": {
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
            },
        }

    return app


def _complete_chunk(completion_id: str, created: int, model: str, text: str, *,
                    finish_reason: Optional[str] = None,
                    usage: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def _sse(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _chunk(completion_id: str, created: int, model: str, *, delta: Dict[str, str],
           finish_reason: Optional[str] = None,
           usage: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


# ---------------------------------------------------------------------------
# CLI 入口：python -m miniserve.server.api --model <dir> --port 8000
# ---------------------------------------------------------------------------
def build_engine(model_dir: str, *, dtype: str = "float16", device: str = "cuda",
                 num_gpu_blocks: int = 0, block_size: int = 16,
                 max_num_sequences: int = 32, max_num_batched_tokens: int = 2048,
                 prefill_chunk_size: int = 512,
                 use_cuda_graph: bool = True,
                 kv_dtype: str = "float16",
                 prefix_cache: bool = False) -> LLMEngine:
    from ..config import EngineConfig, ModelConfig, SchedulerConfig
    from ..model.quant_loader import load_model_dir

    model_cfg = ModelConfig.from_pretrained(model_dir)
    weights, quantized, group_size = load_model_dir(model_dir)
    cfg = EngineConfig(
        model=model_cfg,
        scheduler=SchedulerConfig(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_sequences=max_num_sequences,
            prefill_chunk_size=prefill_chunk_size,
        ),
        dtype=dtype,
        device=device,
        use_cuda_graph=use_cuda_graph,
    )
    cfg.cache.block_size = block_size
    cfg.cache.num_gpu_blocks = num_gpu_blocks
    cfg.cache.kv_dtype = kv_dtype
    cfg.cache.enable_prefix_cache = prefix_cache
    return LLMEngine.from_weights(cfg, weights, quantized=quantized, quant_group_size=group_size)


def main() -> None:
    import uvicorn
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="fp16 模型目录或 w4a16 量化目录")
    ap.add_argument("--tokenizer", default=None, help="tokenizer 目录（量化目录默认用同目录）")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-gpu-blocks", type=int, default=0)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-num-sequences", type=int, default=32)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--prefill-chunk-size", type=int, default=512)
    ap.add_argument("--no-cuda-graph", action="store_true",
                    help="关闭 decode 阶段的 CUDA Graph（消融对照用）")
    ap.add_argument("--kv-dtype", choices=["float16", "int8"], default="float16",
                    help="KV cache 存储精度")
    ap.add_argument("--prefix-cache", action="store_true",
                    help="开启 prefix cache（相同前缀请求复用 KV 块）")
    args = ap.parse_args()

    engine = build_engine(
        args.model, dtype=args.dtype, device=args.device,
        num_gpu_blocks=args.num_gpu_blocks, block_size=args.block_size,
        max_num_sequences=args.max_num_sequences,
        max_num_batched_tokens=args.max_num_batched_tokens,
        prefill_chunk_size=args.prefill_chunk_size,
        use_cuda_graph=not args.no_cuda_graph,
        kv_dtype=args.kv_dtype,
        prefix_cache=args.prefix_cache,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    app = create_app(engine, tokenizer)
    app.state.model_name = args.model
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

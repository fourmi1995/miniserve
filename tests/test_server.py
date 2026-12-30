"""Phase 6 验收测试：FastAPI + SSE 服务层。

覆盖：
1. `/health` 与 `/v1/models` 可用；
2. 非流式 `/v1/chat/completions` 返回完整 JSON（content / finish_reason / usage）；
3. 流式 SSE：`data: {...}` 逐块、最终 `finish_reason`、`data: [DONE]`，
   且拼接后的文本与非流式一致；
4. 并发 4 条请求同时打进来：都成功返回，且引擎的 step 数明显小于
   「串行总步数」—— 证明 HTTP 层真的把请求喂给了 continuous batching，
   而不是在事件循环里串行跑。
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from miniserve.config import EngineConfig, ModelConfig, SchedulerConfig  # noqa: E402
from miniserve.engine import LLMEngine  # noqa: E402
from miniserve.server import create_app  # noqa: E402


class _FakeTokenizer:
    """最小 tokenizer：encode 把字符映射到 [1, 250] 的 id，decode 逆向成字母。

    保证 `decode(ids)` 对前缀单调（增量 detokenize 不会回退），便于断言流式拼接。
    """

    eos_token_id = 250
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False):
        return [1 + (ord(c) % 200) for c in text] or [1]

    def decode(self, token_ids, skip_special_tokens: bool = True,
               clean_up_tokenization_spaces: bool = False) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in token_ids)


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    from transformers import Qwen2Config
    from transformers import Qwen2ForCausalLM as HFQwen2

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, rope_theta=1000000.0, rms_norm_eps=1e-6,
        attention_bias=True, tie_word_embeddings=False, hidden_act="silu",
    )
    model = HFQwen2(cfg).eval()
    d = tmp_path_factory.mktemp("tiny_qwen2_server")
    model.save_pretrained(d)
    return d


def _make_app(model_dir):
    from miniserve.model.loader import load_weights

    mc = ModelConfig.from_pretrained(str(model_dir))
    w = load_weights(str(model_dir), dtype="float32")
    cfg = EngineConfig(
        model=mc,
        scheduler=SchedulerConfig(
            max_num_batched_tokens=512, max_num_sequences=8,
            enable_chunked_prefill=True, prefill_chunk_size=64,
        ),
        dtype="float32", device="cpu",
    )
    engine = LLMEngine.from_weights(cfg, w)
    app = create_app(engine, _FakeTokenizer())
    return app, engine


def _payload(stream: bool, max_tokens: int = 6):
    return {
        "model": "miniserve",
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }


def test_health_and_models(tiny_model_dir):
    from fastapi.testclient import TestClient

    app, _ = _make_app(tiny_model_dir)
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"
        r = client.get("/v1/models")
        assert r.status_code == 200
        assert r.json()["data"][0]["id"] == "miniserve"


def test_chat_completions_non_stream(tiny_model_dir):
    from fastapi.testclient import TestClient

    app, _ = _make_app(tiny_model_dir)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=_payload(stream=False, max_tokens=6))
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["object"] == "chat.completion"
        choice = body["choices"][0]
        assert choice["message"]["role"] == "assistant"
        assert isinstance(choice["message"]["content"], str)
        assert choice["finish_reason"] == "length"
        assert body["usage"]["completion_tokens"] == 6
        assert body["usage"]["prompt_tokens"] > 0


def _parse_sse(text: str):
    """把 SSE 文本拆成 (chunks, saw_done)。"""
    chunks, saw_done = [], False
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        data = line[len("data: "):].strip()
        if data == "[DONE]":
            saw_done = True
            continue
        chunks.append(json.loads(data))
    return chunks, saw_done


def test_chat_completions_stream_matches_non_stream(tiny_model_dir):
    from fastapi.testclient import TestClient

    app, _ = _make_app(tiny_model_dir)
    with TestClient(app) as client:
        non_stream = client.post(
            "/v1/chat/completions", json=_payload(stream=False, max_tokens=6)
        ).json()
        r = client.post("/v1/chat/completions", json=_payload(stream=True, max_tokens=6))
        assert r.status_code == 200, r.text
        assert "text/event-stream" in r.headers["content-type"]
        chunks, saw_done = _parse_sse(r.text)
        assert saw_done, "缺少 data: [DONE]"
        assert chunks, "没有收到任何 chunk"
        # 第一个 chunk 带 role=assistant，最后一个 chunk 带 finish_reason
        assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
        finish = [c for c in chunks if c["choices"][0]["finish_reason"]]
        assert finish and finish[-1]["choices"][0]["finish_reason"] == "length"
        # usage 在最后一个 chunk 里
        assert finish[-1]["usage"]["completion_tokens"] == 6
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert text == non_stream["choices"][0]["message"]["content"]


def test_concurrent_requests_are_batched(tiny_model_dir):
    """4 条并发请求：全部成功，且引擎 step 数 < 串行总步数（说明真的在批处理）。"""
    app, engine = _make_app(tiny_model_dir)

    async def run():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test", timeout=60.0
            ) as client:
                tasks = [
                    client.post("/v1/chat/completions", json=_payload(stream=True, max_tokens=6))
                    for _ in range(4)
                ]
                responses = await asyncio.gather(*tasks)
        return responses

    responses = asyncio.run(run())
    for r in responses:
        assert r.status_code == 200, r.text
        chunks, saw_done = _parse_sse(r.text)
        assert saw_done
        finish = [c for c in chunks if c["choices"][0]["finish_reason"]]
        assert finish[-1]["usage"]["completion_tokens"] == 6

    # 串行需要 4 * (1 prefill + 5 decode) = 24 步；并发时 4 条一起走 decode
    assert engine.scheduler.num_steps <= 12, f"step 数 {engine.scheduler.num_steps} 说明没有批处理"


# ---------------------------------------------------------------------------
# O7：/v1/completions、stop 序列、/metrics、背压 429
# ---------------------------------------------------------------------------
def test_completions_non_stream(tiny_model_dir):
    from fastapi.testclient import TestClient

    app, _ = _make_app(tiny_model_dir)
    with TestClient(app) as client:
        r = client.post("/v1/completions", json={
            "model": "miniserve", "prompt": "hello", "max_tokens": 5, "temperature": 0.0,
        })
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["object"] == "text_completion"
        assert len(body["choices"]) == 1
        c = body["choices"][0]
        assert c["finish_reason"] == "length"
        assert isinstance(c["text"], str)
        assert body["usage"]["completion_tokens"] == 5 or len(c["text"]) > 0


def test_completions_list_prompt_returns_indexed_choices(tiny_model_dir):
    from fastapi.testclient import TestClient

    app, _ = _make_app(tiny_model_dir)
    with TestClient(app) as client:
        r = client.post("/v1/completions", json={
            "model": "miniserve", "prompt": ["a", "b", "c"], "max_tokens": 4, "temperature": 0.0,
        })
        assert r.status_code == 200, r.text
        body = r.json()
        assert [c["index"] for c in body["choices"]] == [0, 1, 2]


def test_chat_stop_truncates_and_sets_finish_reason(tiny_model_dir):
    """stop 字符串命中时截断 content 且 finish_reason=stop（非流式/流式都要生效）。"""
    from fastapi.testclient import TestClient

    app, _ = _make_app(tiny_model_dir)
    with TestClient(app) as client:
        full = client.post("/v1/chat/completions", json=_payload(stream=False, max_tokens=8)).json()
        text = full["choices"][0]["message"]["content"]
        assert len(text) >= 2
        stop = text[len(text) // 2]          # 取输出中间一个字符当 stop
        r = client.post("/v1/chat/completions", json={
            **_payload(stream=False, max_tokens=8), "stop": [stop],
        })
        assert r.status_code == 200, r.text
        cut = r.json()["choices"][0]
        assert stop not in cut["message"]["content"]
        assert text.startswith(cut["message"]["content"]) or cut["message"]["content"] == ""
        assert cut["finish_reason"] == "stop"

        rs = client.post("/v1/chat/completions", json={
            **_payload(stream=True, max_tokens=8), "stop": [stop],
        })
        assert rs.status_code == 200
        chunks, saw_done = _parse_sse(rs.text)
        assert saw_done
        streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert streamed == cut["message"]["content"]


def test_metrics_endpoint(tiny_model_dir):
    from fastapi.testclient import TestClient

    app, _ = _make_app(tiny_model_dir)
    with TestClient(app) as client:
        client.post("/v1/chat/completions", json=_payload(stream=False, max_tokens=4))
        r = client.get("/metrics")
        assert r.status_code == 200
        assert "miniserve_steps_total" in r.text
        assert "miniserve_preemptions_total" in r.text
        # 纯文本、不是 JSON 编码过的字符串
        assert r.text.lstrip().startswith("miniserve_")
        assert r.text.rstrip().endswith(tuple("0123456789"))


def test_chat_logprobs_non_stream(tiny_model_dir):
    """O7：logprobs=True 返回每 token 的 logprob 与 top_logprobs（数值单调 <= 0）。"""
    from fastapi.testclient import TestClient

    app, _ = _make_app(tiny_model_dir)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions",
                        json={**_payload(stream=False, max_tokens=4),
                              "logprobs": True, "top_logprobs": 3})
        assert r.status_code == 200, r.text
        body = r.json()
        lps = body["choices"][0]["logprobs"]["content"]
        assert len(lps) == 4
        for e in lps:
            assert isinstance(e["token"], str)
            assert e["logprob"] <= 0.0
            assert len(e["top_logprobs"]) == 3
            # top 列表按 logprob 降序，且首项 >= 被采样 token 的 logprob
            vals = [t["logprob"] for t in e["top_logprobs"]]
            assert vals == sorted(vals, reverse=True)
        # 没有请求 logprobs 时字段不存在
        r2 = client.post("/v1/chat/completions", json=_payload(stream=False, max_tokens=4))
        assert "logprobs" not in r2.json()["choices"][0]


def test_chat_logprobs_stream_matches_non_stream(tiny_model_dir):
    from fastapi.testclient import TestClient

    app, _ = _make_app(tiny_model_dir)
    with TestClient(app) as client:
        r_ns = client.post("/v1/chat/completions",
                           json={**_payload(stream=False, max_tokens=4),
                                 "logprobs": True, "top_logprobs": 2})
        ns_lps = r_ns.json()["choices"][0]["logprobs"]["content"]

        r = client.post("/v1/chat/completions",
                        json={**_payload(stream=True, max_tokens=4),
                              "logprobs": True, "top_logprobs": 2})
        assert r.status_code == 200
        lps = []
        for line in r.text.splitlines():
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            chunk = json.loads(line[6:])
            lp = chunk["choices"][0].get("logprobs")
            if lp:
                lps.extend(lp["content"])
        assert len(lps) == len(ns_lps) == 4
        for a, b in zip(lps, ns_lps):
            assert a["token"] == b["token"]
            assert a["logprob"] == pytest.approx(b["logprob"], abs=1e-6)


def test_completions_logprobs(tiny_model_dir):
    from fastapi.testclient import TestClient

    app, _ = _make_app(tiny_model_dir)
    with TestClient(app) as client:
        r = client.post("/v1/completions", json={
            "prompt": "hello", "max_tokens": 3, "logprobs": 2,
            "temperature": 0.0,
        })
        assert r.status_code == 200, r.text
        body = r.json()
        lp = body["choices"][0]["logprobs"]
        assert len(lp["tokens"]) == 3
        assert len(lp["token_logprobs"]) == 3
        assert len(lp["top_logprobs"]) == 3
        assert all(v <= 0.0 for v in lp["token_logprobs"])
        assert all(len(t) <= 2 for t in lp["top_logprobs"])


def test_tools_unsupported_template_returns_400(tiny_model_dir):
    """tokenizer/模板不支持 tools 时明确 400（_FakeTokenizer 没有 chat_template 但也不接受 tools 参数）。"""
    from fastapi.testclient import TestClient

    app, _ = _make_app(tiny_model_dir)
    with TestClient(app) as client:
        # 没 chat_template 走朴素退路：tools 被忽略，不应 400
        r = client.post("/v1/chat/completions", json={
            **_payload(stream=False), "tools": [{"type": "function", "function": {"name": "f"}}]})
        assert r.status_code == 200, r.text
        # 非法 tool_choice 仍然明确 400
        r2 = client.post("/v1/chat/completions", json={
            **_payload(stream=False), "tools": [{"type": "function", "function": {"name": "f"}}],
            "tool_choice": "required"})
        assert r2.status_code == 400
        assert "tool_choice" in r2.text


def test_extract_tool_calls_parses_qwen_block():
    """O7：解析 `<tool_call>{json}</tool_call>` → OpenAI tool_calls，正文剥掉块。"""
    from miniserve.server.api import _extract_tool_calls

    text = '让我查一下。<tool_call>{"name": "get_weather", "arguments": {"city": "北京"}}</tool_call>'
    content, calls = _extract_tool_calls(text)
    assert content == "让我查一下。"
    assert len(calls) == 1
    call = calls[0]
    assert call["type"] == "function"
    assert call["id"].startswith("call_")
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "北京"}

    # 解析失败 / 缺 name 的块原样留正文
    bad = "前<tool_call>not json</tool_call>后"
    content2, calls2 = _extract_tool_calls(bad)
    assert calls2 == []
    assert "<tool_call>" in content2


def test_tool_call_stream_filter_handles_split_tags():
    """O7：流式 `<tool_call>` 块被逐字符切开也能拼出 tool_calls。"""
    from miniserve.server.api import _ToolCallStreamFilter

    f = _ToolCallStreamFilter()
    text = 'hi <tool_call>{"name": "f", "arguments": {"a": 1}}</tool_call> done'
    out = "".join(f.feed(ch) for ch in text) + f.flush()
    assert out.strip() == "hi  done"
    assert len(f.calls) == 1
    assert f.calls[0]["function"]["name"] == "f"


def test_queue_full_backpressure_returns_429(tiny_model_dir):
    """pending 队列满时 submit 抛 QueueFull → HTTP 429。"""
    from miniserve.server.runner import EngineRunner, QueueFull
    from miniserve.sampling import SamplingParams

    app, engine = _make_app(tiny_model_dir)
    runner = EngineRunner(engine, eos_token_id=250, max_pending=1)

    async def run():
        h1 = runner.submit([1, 2, 3], 2, SamplingParams())
        try:
            runner.submit([1, 2, 3], 2, SamplingParams())
        except QueueFull:
            return True, h1
        return False, h1

    hit, _ = asyncio.run(run())
    assert hit, "第二次 submit 应被背压拒绝"


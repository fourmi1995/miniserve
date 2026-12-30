"""HTTP 压测（Phase 6）：并发数 → 吞吐 / TTFT / TPOT 曲线。

需要先起服务：

    python -m miniserve.server.api --model /root/models/Qwen2.5-1.5B-Instruct --port 8000
    python benchmarks/bench_http.py --url http://127.0.0.1:8000 --concurrency 1,4,8,16,32

口径与 `bench_engine.py` 对齐：

- **TTFT**：发请求 → 收到第一个带 content 的 SSE chunk（含网络与排队时间）
- **TPOT**：第一个 content chunk → 最后一个 content chunk，除以 (token 数 - 1)
- **e2e**：发请求 → `[DONE]`
- **吞吐**：总 completion token / 总墙钟时间（这一档并发跑完所有请求的时间）
- **p50/p99**：单请求 TTFT / e2e 的分位数

为什么用流式：只有流式才能把 TTFT 与 decode 阶段分开；非流式只能测到 e2e。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx

WORKLOAD_DIR = Path(__file__).resolve().parent
ROOT_DIR = WORKLOAD_DIR.parent
sys.path.insert(0, str(WORKLOAD_DIR))
sys.path.insert(0, str(ROOT_DIR))

from workload import build_prompts  # noqa: E402


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round((p / 100) * (len(values) - 1)))))
    return values[idx]


async def _one_request(client, url: str, model: str, prompt: str, max_tokens: int,
                       semaphore: asyncio.Semaphore) -> Dict[str, float]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        # 让 vLLM 在最后一个 chunk 里带 usage（MiniServe 忽略该字段，自己算）
        "stream_options": {"include_usage": True},
    }
    async with semaphore:
        t0 = time.perf_counter()
        first_t: Optional[float] = None
        last_t: Optional[float] = None
        n_chunks = 0
        completion_tokens = 0
        finish_reason = ""
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                choices = obj.get("choices") or []
                if obj.get("usage"):
                    completion_tokens = int(obj["usage"].get("completion_tokens", 0) or 0)
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta", {})
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                if delta.get("content"):
                    now = time.perf_counter()
                    if first_t is None:
                        first_t = now
                    last_t = now
                    n_chunks += 1
        e2e = (time.perf_counter() - t0) * 1000
    if first_t is None:
        return {"error": 1, "ttft_ms": 0.0, "tpot_ms": 0.0, "e2e_ms": e2e, "tokens": 0}
    tokens = completion_tokens or n_chunks
    ttft = (first_t - t0) * 1000
    tpot = (last_t - first_t) * 1000 / (tokens - 1) if tokens > 1 and last_t else 0.0
    return {
        "error": 0,
        "ttft_ms": ttft,
        "tpot_ms": tpot,
        "e2e_ms": e2e,
        "tokens": tokens,
        "finish_reason": finish_reason,
    }


async def _run_level(url: str, model: str, prompts: List[str], max_tokens: int,
                     concurrency: int) -> Dict[str, float]:
    semaphore = asyncio.Semaphore(concurrency)
    limits = httpx_limits(concurrency)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *[
                _one_request(client, url, model, p, max_tokens, semaphore)
                for p in prompts
            ]
        )
        wall = time.perf_counter() - t0
    ok = [r for r in results if r["error"] == 0]
    total_tokens = sum(r["tokens"] for r in ok)
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok]
    e2es = [r["e2e_ms"] for r in ok]
    return {
        "concurrency": concurrency,
        "num_requests": len(prompts),
        "num_ok": len(ok),
        "num_error": len(results) - len(ok),
        "ttft_ms_p50": round(statistics.median(ttfts), 2) if ttfts else 0.0,
        "ttft_ms_p99": round(_percentile(ttfts, 99), 2),
        "tpot_ms_p50": round(statistics.median(tpots), 2) if tpots else 0.0,
        "tpot_ms_p99": round(_percentile(tpots, 99), 2),
        "e2e_ms_p50": round(statistics.median(e2es), 2) if e2es else 0.0,
        "e2e_ms_p99": round(_percentile(e2es, 99), 2),
        "throughput_tok_s": round(total_tokens / wall, 2) if wall > 0 else 0.0,
        "wall_s": round(wall, 3),
    }


def httpx_limits(concurrency: int):
    return httpx.Limits(
        max_connections=concurrency + 4,
        max_keepalive_connections=concurrency + 4,
    )


async def main_async(args) -> Dict:
    prompts = [p.text for p in build_prompts(n=args.num_requests, seed=0)]
    if getattr(args, "shared_prefix", None):
        # O6：共享前缀压测 —— 每条 prompt 前面拼同一段长 system prompt（前缀相等，
        # 只有后缀不同），用 prefix cache 时除第一条外都能命中共享块。
        shared = Path(args.shared_prefix).read_text(encoding="utf-8").strip()
        prompts = [shared + "\n\n" + p for p in prompts]
    levels = [int(x) for x in args.concurrency.split(",")]
    rows: List[Dict[str, float]] = []
    url = args.url.rstrip("/")
    if not url.endswith("/v1/chat/completions"):
        url = url + "/v1/chat/completions"
    for c in levels:
        # warmup：同并发跑一遍小批，让 GPU 频率与连接池就绪
        if args.warmup > 0:
            await _run_level(url, args.model, prompts[: min(len(prompts), c)],
                             args.max_tokens, c)
        best: Optional[Dict[str, float]] = None
        for _ in range(args.repeats):
            row = await _run_level(url, args.model, prompts, args.max_tokens, c)
            if best is None or row["wall_s"] < best["wall_s"]:
                best = row
        assert best is not None
        rows.append(best)
        print(
            f"concurrency={c:>2}  ttft_p50={best['ttft_ms_p50']:>8.1f}ms  "
            f"tpot_p50={best['tpot_ms_p50']:>6.1f}ms  "
            f"e2e_p50={best['e2e_ms_p50']:>8.1f}ms  "
            f"thr={best['throughput_tok_s']:>7.1f} tok/s",
            flush=True,
        )
    return {
        "url": args.url,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "num_requests": args.num_requests,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="miniserve")
    ap.add_argument("--concurrency", default="1,4,8,16,32")
    ap.add_argument("--num-requests", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=str(WORKLOAD_DIR / "results" / "http.json"))
    ap.add_argument("--shared-prefix", default=None,
                    help="（O6）共享前缀文本文件：每条请求前置同一段长前缀，压 prefix cache")
    args = ap.parse_args()

    payload = asyncio.run(main_async(args))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()

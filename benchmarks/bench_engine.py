"""统一计分板：所有后端都产出同构的 JSON 指标。

用法：
  python benchmarks/bench_engine.py --backend hf --model /path/to/Qwen2.5-1.5B-Instruct --batch 4
  python benchmarks/bench_engine.py --backend miniserve --model ... --batch 1

指标定义（与后续所有引擎一致）：
- ttft_ms        提交请求到拿到首 token 的耗时（单请求串行时为 prefill 耗时）
- tpot_ms        首 token 之后，平均每个输出 token 的耗时
- throughput    总输出 token / 总墙钟时间（含 prefill）
- p50/p99        单请求端到端延迟的分位数
- max_mem_mb     torch.cuda.max_memory_allocated 峰值
- reserved_mb    torch.cuda.memory_reserved 峰值（含缓存池）
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch

WORKLOAD_DIR = Path(__file__).resolve().parent
ROOT_DIR = WORKLOAD_DIR.parent
sys.path.insert(0, str(WORKLOAD_DIR))
sys.path.insert(0, str(ROOT_DIR))

from workload import build_prompts  # noqa: E402


@dataclass
class RequestResult:
    prompt_len: int
    output_len: int
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float


@dataclass
class BenchResult:
    backend: str
    model: str
    batch_size: int
    max_new_tokens: int
    num_prompts: int
    dtype: str
    device: str
    ttft_ms_median: float
    tpot_ms_median: float
    e2e_ms_p50: float
    e2e_ms_p99: float
    throughput_tok_s: float
    max_mem_mb: float
    reserved_mb: float
    wall_s: float
    kv_pool_mb: float = 0.0   # paged 模式下 KV 块池占的显存（hf / simple 后端为 0）


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round((p / 100) * (len(values) - 1)))))
    return values[idx]


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_mem(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _mem_mb(device: str) -> tuple[float, float]:
    if device.startswith("cuda") and torch.cuda.is_available():
        return (
            torch.cuda.max_memory_allocated() / 1024**2,
            torch.cuda.memory_reserved() / 1024**2,
        )
    return 0.0, 0.0


# ---------------------------------------------------------------------------
# 后端：HF Transformers
# ---------------------------------------------------------------------------
def make_hf_backend(model_path: str, dtype: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch_dtype, device_map=None
    ).to(device).eval()
    eos = tokenizer.eos_token_id

    @torch.no_grad()
    def run(prompt_ids: List[List[int]], max_new_tokens: int, _sampling) -> List[RequestResult]:
        # 不用 generate()：手动 prefill + 逐步 decode，才能分别拿到 TTFT 与 TPOT。
        # 这里刻意是「纯 argmax」，不应用 repetition_penalty —— 因为 Qwen 的
        # generation_config.json 自带 repetition_penalty=1.1，generate() 会自动套上，
        # 那样基线就变成了「带惩罚的解码」而非「模型本身」。两边都用纯前向才是公平对照。
        from transformers.cache_utils import DynamicCache

        out: List[RequestResult] = []
        for ids in prompt_ids:
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            cache = DynamicCache()

            _sync(device)
            t0 = time.perf_counter()
            logits = model(
                input_ids=input_ids, past_key_values=cache, use_cache=True
            ).logits[:, -1, :]
            next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            _sync(device)
            ttft_ms = (time.perf_counter() - t0) * 1000

            out_ids = [int(next_tok.item())]
            decode_s = 0.0
            while len(out_ids) < max_new_tokens and not (eos is not None and out_ids[-1] == eos):
                ts = time.perf_counter()
                logits = model(
                    input_ids=next_tok, past_key_values=cache, use_cache=True
                ).logits[:, -1, :]
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                _sync(device)
                decode_s += time.perf_counter() - ts
                out_ids.append(int(next_tok.item()))

            n_decode = max(0, len(out_ids) - 1)
            tpot_ms = decode_s * 1000 / n_decode if n_decode > 0 else 0.0
            e2e_ms = ttft_ms + decode_s * 1000
            out.append(
                RequestResult(
                    prompt_len=len(ids),
                    output_len=len(out_ids),
                    ttft_ms=ttft_ms,
                    tpot_ms=tpot_ms,
                    e2e_ms=e2e_ms,
                )
            )
        return out

    return run, tokenizer, None


# ---------------------------------------------------------------------------
# 后端：MiniServe
# ---------------------------------------------------------------------------
def make_miniserve_backend(model_path: str, dtype: str, device: str,
                           paged: bool = False, num_gpu_blocks: int = 0,
                           block_size: int = 16):
    from miniserve.config import EngineConfig, ModelConfig
    from miniserve.model.loader import load_weights
    from miniserve.engine.serial import LLMEngine

    model_cfg = ModelConfig.from_pretrained(model_path)
    weights = load_weights(model_path, dtype=dtype)
    cfg = EngineConfig(model=model_cfg, dtype=dtype, device=device)
    # block_size / num_gpu_blocks 显式指定，保证不同次测量用的是同一个块池
    cfg.cache.block_size = block_size
    cfg.cache.num_gpu_blocks = num_gpu_blocks
    engine = LLMEngine.from_weights(cfg, weights, paged=paged)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    eos = tokenizer.eos_token_id

    @torch.no_grad()
    def run(prompt_ids: List[List[int]], max_new_tokens: int, sampling) -> List[RequestResult]:
        out: List[RequestResult] = []
        for ids in prompt_ids:
            _sync(device)
            t0 = time.perf_counter()
            res = engine.generate([ids], max_new_tokens=max_new_tokens, sampling=sampling, eos_token_id=eos)[0]
            _sync(device)
            e2e_ms = (time.perf_counter() - t0) * 1000
            out.append(
                RequestResult(
                    prompt_len=len(ids),
                    output_len=len(res.token_ids),
                    ttft_ms=res.ttft_ms,
                    tpot_ms=res.tpot_ms,
                    e2e_ms=e2e_ms,
                )
            )
        return out

    return run, tokenizer, engine


# ---------------------------------------------------------------------------
# 后端：MiniServe continuous batching（Phase 3）
# ---------------------------------------------------------------------------
def make_miniserve_cb_backend(model_path: str, dtype: str, device: str,
                              num_gpu_blocks: int = 0, block_size: int = 16,
                              max_num_batched_tokens: int = 2048,
                              max_num_sequences: int = 32,
                              prefill_chunk_size: int = 512,
                              enable_chunked_prefill: bool = True,
                              use_cuda_graph: bool = True,
                              kv_dtype: str = "float16",
                              prefix_cache: bool = False,
                              cuda_graph_mixed: bool = True):
    from miniserve.config import EngineConfig, ModelConfig, SchedulerConfig
    from miniserve.model.loader import load_weights
    from miniserve.engine import LLMEngine

    model_cfg = ModelConfig.from_pretrained(model_path)
    weights = load_weights(model_path, dtype=dtype)
    cfg = EngineConfig(
        model=model_cfg,
        scheduler=SchedulerConfig(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_sequences=max_num_sequences,
            prefill_chunk_size=prefill_chunk_size,
            enable_chunked_prefill=enable_chunked_prefill,
        ),
        dtype=dtype,
        device=device,
        use_cuda_graph=use_cuda_graph,
    )
    cfg.cuda_graph_mixed = 1 if cuda_graph_mixed else 0
    cfg.cache.block_size = block_size
    cfg.cache.num_gpu_blocks = num_gpu_blocks
    cfg.cache.kv_dtype = kv_dtype
    cfg.cache.enable_prefix_cache = prefix_cache
    engine = LLMEngine.from_weights(cfg, weights)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    eos = tokenizer.eos_token_id

    @torch.no_grad()
    def run(prompt_ids: List[List[int]], max_new_tokens: int, sampling) -> List[RequestResult]:
        # 这一批（batch_size 条）同时提交给引擎，由 scheduler 并发调度
        seqs = [engine.add_request(ids, max_new_tokens, sampling, eos) for ids in prompt_ids]
        _sync(device)
        engine.run()
        _sync(device)
        return [
            RequestResult(
                prompt_len=len(ids),
                output_len=len(s.output_ids),
                ttft_ms=s.ttft_ms,
                tpot_ms=s.tpot_ms,
                e2e_ms=s.e2e_ms,
            )
            for ids, s in zip(prompt_ids, seqs)
        ]

    return run, tokenizer, engine


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def encode_prompts(tokenizer, prompts) -> List[List[int]]:
    out = []
    for p in prompts:
        ids = tokenizer.encode(p.text, add_special_tokens=True)
        out.append(ids)
    return out


def benchmark(
    backend: str,
    model_path: str,
    batch_size: int = 1,
    max_new_tokens: int = 32,
    num_prompts: int = 20,
    dtype: str = "float16",
    device: str = "cuda",
    warmup: int = 2,
    repeats: int = 3,
    paged: bool = False,
    num_gpu_blocks: int = 0,
    block_size: int = 16,
    max_num_batched_tokens: int = 2048,
    max_num_sequences: int = 32,
    prefill_chunk_size: int = 512,
    enable_chunked_prefill: bool = True,
    use_cuda_graph: bool = True,
    kv_dtype: str = "float16",
    prefix_cache: bool = False,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    cuda_graph_mixed: bool = True,
) -> BenchResult:
    if backend == "hf":
        run, tokenizer, engine = make_hf_backend(model_path, dtype, device)
    elif backend == "miniserve":
        run, tokenizer, engine = make_miniserve_backend(
            model_path, dtype, device, paged=paged,
            num_gpu_blocks=num_gpu_blocks, block_size=block_size,
        )
    elif backend == "miniserve-cb":
        run, tokenizer, engine = make_miniserve_cb_backend(
            model_path, dtype, device, num_gpu_blocks=num_gpu_blocks,
            block_size=block_size, max_num_batched_tokens=max_num_batched_tokens,
            max_num_sequences=max_num_sequences, prefill_chunk_size=prefill_chunk_size,
            enable_chunked_prefill=enable_chunked_prefill,
            use_cuda_graph=use_cuda_graph,
            kv_dtype=kv_dtype, prefix_cache=prefix_cache,
            cuda_graph_mixed=cuda_graph_mixed,
        )
    else:
        raise ValueError(f"未知 backend: {backend}")
    kv_pool_mb = 0.0
    if engine is not None and getattr(engine, "kv_pool", None) is not None:
        kv_pool_mb = engine.kv_pool.kv_bytes() / 1024**2

    prompts = build_prompts(n=num_prompts, seed=0)
    prompt_ids = encode_prompts(tokenizer, prompts)

    from miniserve.sampling import SamplingParams

    sampling = SamplingParams(temperature=temperature, top_k=top_k, top_p=top_p)

    def one_pass() -> List[RequestResult]:
        results: List[RequestResult] = []
        for i in range(0, len(prompt_ids), batch_size):
            chunk = prompt_ids[i:i + batch_size]
            results.extend(run(chunk, max_new_tokens, sampling))
        return results

    # warmup
    for _ in range(warmup):
        one_pass()

    _reset_mem(device)
    per_repeat_results: List[List[RequestResult]] = []
    wall_list: List[float] = []
    for _ in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        per_repeat_results.append(one_pass())
        _sync(device)
        wall_list.append(time.perf_counter() - t0)

    # 取 repeats 中位数那一轮作为代表
    idx = sorted(range(len(wall_list)), key=lambda i: wall_list[i])[len(wall_list) // 2]
    results = per_repeat_results[idx]
    wall = wall_list[idx]

    total_out = sum(r.output_len for r in results)
    ttft_med = statistics.median(r.ttft_ms for r in results)
    tpot_med = statistics.median(r.tpot_ms for r in results)
    e2e = [r.e2e_ms for r in results]
    mem, reserved = _mem_mb(device)

    return BenchResult(
        backend=backend,
        model=model_path,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        num_prompts=num_prompts,
        dtype=dtype,
        device=device,
        ttft_ms_median=round(ttft_med, 3),
        tpot_ms_median=round(tpot_med, 3),
        e2e_ms_p50=round(_percentile(e2e, 50), 3),
        e2e_ms_p99=round(_percentile(e2e, 99), 3),
        throughput_tok_s=round(total_out / wall, 2) if wall > 0 else 0.0,
        max_mem_mb=round(mem, 2),
        reserved_mb=round(reserved, 2),
        wall_s=round(wall, 3),
        kv_pool_mb=round(kv_pool_mb, 2),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hf", "miniserve", "miniserve-cb"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--num-prompts", type=int, default=20)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--paged", action="store_true",
                    help="miniserve 后端使用 Phase 2 的 PagedKVCache（否则用 SimpleKVCache）")
    ap.add_argument("--num-gpu-blocks", type=int, default=0,
                    help="paged 模式下块池大小（0=按显存自动估算）")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--max-num-sequences", type=int, default=32)
    ap.add_argument("--prefill-chunk-size", type=int, default=512)
    ap.add_argument("--no-chunked-prefill", action="store_true")
    ap.add_argument("--no-cuda-graph-mixed", action="store_true",
                    help="关闭 O4 混合 step 图化（只图化纯 decode step）")
    ap.add_argument("--no-cuda-graph", action="store_true",
                    help="关闭 decode 阶段的 CUDA Graph（消融对照用）")
    ap.add_argument("--kv-dtype", choices=["float16", "int8"], default="float16",
                    help="KV cache 存储精度（int8 走 per-(token,head) scale 量化）")
    ap.add_argument("--prefix-cache", action="store_true",
                    help="开启 prefix cache（相同前缀的请求复用已算好的 KV 块）")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="采样温度（0=greedy；>0 走批量采样路径，O5 数据用）")
    ap.add_argument("--top-k", type=int, default=0, help="top-k 采样（0=关）")
    ap.add_argument("--top-p", type=float, default=1.0, help="top-p 采样（1.0=关）")
    args = ap.parse_args()

    res = benchmark(
        backend=args.backend,
        model_path=args.model,
        batch_size=args.batch,
        max_new_tokens=args.max_new_tokens,
        num_prompts=args.num_prompts,
        dtype=args.dtype,
        device=args.device,
        warmup=args.warmup,
        repeats=args.repeats,
        paged=args.paged,
        num_gpu_blocks=args.num_gpu_blocks,
        block_size=args.block_size,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_sequences=args.max_num_sequences,
        prefill_chunk_size=args.prefill_chunk_size,
        enable_chunked_prefill=not args.no_chunked_prefill,
        use_cuda_graph=not args.no_cuda_graph,
        cuda_graph_mixed=not args.no_cuda_graph_mixed,
        kv_dtype=args.kv_dtype,
        prefix_cache=args.prefix_cache,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    print(json.dumps(asdict(res), ensure_ascii=False, indent=2))
    suffix = "_paged" if (args.backend == "miniserve" and args.paged) else ""
    out_path = args.out or str(
        WORKLOAD_DIR / "results" / f"baseline_{args.backend}{suffix}_b{args.batch}.json"
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(asdict(res), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

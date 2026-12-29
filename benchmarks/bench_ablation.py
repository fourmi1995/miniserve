"""Phase 4 消融实验：单变量对比每个 Triton 优化的收益。

做法：同一模型、同一 workload、同一 batch，唯一变化是「开/关某一个优化」。
结果写 `benchmarks/results/ablation.json`。

用法：
  python benchmarks/bench_ablation.py --model /root/models/Qwen2.5-1.5B-Instruct --batch 8
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

WORKLOAD_DIR = Path(__file__).resolve().parent
ROOT_DIR = WORKLOAD_DIR.parent
sys.path.insert(0, str(WORKLOAD_DIR))
sys.path.insert(0, str(ROOT_DIR))

from workload import build_prompts  # noqa: E402


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _measure(engine, prompt_ids, max_new_tokens, warmup=1, repeats=3):
    """跑 repeats 轮，返回中位轮的 (ttft_med, tpot_med, throughput, e2e_p50)。"""
    times = []
    ttfts = []
    tpots = []
    e2es = []
    for r in range(repeats + warmup):
        seqs = [engine.add_request(ids, max_new_tokens, None, None) for ids in prompt_ids]
        _sync()
        t0 = time.perf_counter()
        engine.run()
        _sync()
        wall = time.perf_counter() - t0
        if r < warmup:
            continue
        times.append(wall)
        ttfts.append(statistics.median(s.ttft_ms for s in seqs))
        tpots.append(statistics.median(s.tpot_ms for s in seqs))
        e2es.append(statistics.median(s.e2e_ms for s in seqs))
    mid = sorted(range(len(times)), key=lambda i: times[i])[len(times) // 2]
    total_out = sum(s.num_output_tokens for s in seqs)
    return {
        "ttft_ms": round(ttfts[mid], 2),
        "tpot_ms": round(tpots[mid], 2),
        "e2e_ms": round(e2es[mid], 2),
        "throughput_tok_s": round(total_out / times[mid], 2) if times[mid] > 0 else 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--num-prompts", type=int, default=20)
    ap.add_argument("--num-gpu-blocks", type=int, default=512)
    ap.add_argument("--out", default=str(WORKLOAD_DIR / "results" / "ablation.json"))
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from miniserve.config import EngineConfig, ModelConfig, SchedulerConfig
    from miniserve.model.loader import load_weights
    from miniserve.engine import LLMEngine
    from miniserve.model import ops

    tok = AutoTokenizer.from_pretrained(args.model)
    prompt_ids = [tok.encode(p.text, add_special_tokens=True) for p in build_prompts(n=args.num_prompts, seed=0)]
    mc = ModelConfig.from_pretrained(args.model)
    weights = {k: v.cuda() for k, v in load_weights(args.model, dtype="float16").items()}

    def make_engine(use_cuda_graph: bool = True):
        cfg = EngineConfig(
            model=mc,
            scheduler=SchedulerConfig(max_num_batched_tokens=2048, max_num_sequences=32),
            dtype="float16", device="cuda",
            use_cuda_graph=use_cuda_graph,
        )
        cfg.cache.block_size = 16
        cfg.cache.num_gpu_blocks = args.num_gpu_blocks
        return LLMEngine.from_weights(cfg, weights)

    rows = []

    def run_case(name, enabled_fn, note="", use_cuda_graph: bool = True):
        enabled_fn()
        eng = make_engine(use_cuda_graph=use_cuda_graph)
        # 只测前 `batch` 条（一次并发）
        res = _measure(eng, prompt_ids[: args.batch], args.max_new_tokens)
        row = {"config": name, "enabled": note or name, **res}
        rows.append(row)
        print(f"{name:28s} ttft={res['ttft_ms']:8.2f} tpot={res['tpot_ms']:7.2f} "
              f"thr={res['throughput_tok_s']:8.2f}", flush=True)

    # baseline：全部算子走 torch（CUDA Graph 也关掉 —— torch 回退里拿不到图，本来就不会捕）
    run_case("all_torch", lambda: ops.set_triton(False), "baseline (torch fallback)",
             use_cuda_graph=False)

    # 全开 Triton，但分两行：eager vs CUDA Graph —— Phase 8 的单变量消融
    run_case("all_triton_eager", lambda: ops.set_triton(True),
             "all Triton kernels on, CUDA Graph off", use_cuda_graph=False)
    run_case("all_triton_graph", lambda: ops.set_triton(True),
             "all Triton + decode CUDA Graph", use_cuda_graph=True)

    ops.set_triton(True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model, "batch": args.batch, "max_new_tokens": args.max_new_tokens,
        "num_prompts": args.num_prompts, "rows": rows,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    for r in rows[1:]:
        base = rows[0]
        if r["tpot_ms"] and base["tpot_ms"]:
            print(f"{r['config']:20s} vs {base['config']}: TPOT {base['tpot_ms']/r['tpot_ms']:.2f}x, "
                  f"tok/s {r['throughput_tok_s']/base['throughput_tok_s']:.2f}x")


if __name__ == "__main__":
    main()

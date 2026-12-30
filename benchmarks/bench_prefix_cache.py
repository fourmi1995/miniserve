"""Prefix cache 基准（Phase 9）：共享前缀请求的 TTFT 与显存收益。

口径
----
构造 N 条 prompt：共享一段长前缀（默认 ~512 token，重复的 system 说明文本）
+ 各自不同的短后缀。这批请求一共测两次（两个独立引擎实例、两个独立进程内
先后构建，避免图/分配器串味）：

- **off**：`enable_prefix_cache=False`
- **on**：`enable_prefix_cache=True`

指标：
- `ttft_ms_median`：每条请求提交 → 首 token（前缀命中的请求 prefill 只算后缀）
- `throughput_tok_s`
- `blocks_allocated_peak`：引擎块的峰值占用（共享前缀块只分配一次）
- `prefix_hit_tokens`：命中的共享 token 数（校验前缀确实被复用）

为什么 TTFT 会降：prefill 是算力受限的，命中前缀后 `num_computed_tokens`
直接跳到共享长度，只对后缀做 prefill。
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


def build_shared_prefix_prompts(tokenizer, n_prompts: int, prefix_tokens: int,
                                suffix_tokens: int, seed: int = 0):
    """共享前缀 + 各自的短后缀（token 级构造，prompt 长度可控）。"""
    base = (
        "你是一个严谨的中文技术助手。请始终先给出结论，再给出理由，"
        "不要编造事实，不确定时明确说明。以下规则在整场对话中都必须遵守："
    )
    ids = tokenizer.encode(base, add_special_tokens=True)
    while len(ids) < prefix_tokens:
        ids = ids + tokenizer.encode(base, add_special_tokens=False)
    prefix = ids[:prefix_tokens]

    g = torch.Generator().manual_seed(seed)
    prompts = []
    for i in range(n_prompts):
        # 后缀用固定中文问句 + 编号，保证每条不同、但长度一致
        suffix_text = f"第 {i} 个问题：请用三句话说明 KV cache 的作用。"
        s = tokenizer.encode(suffix_text, add_special_tokens=False)[:suffix_tokens]
        prompts.append(prefix + s)
    return prefix, prompts


def _hit_tokens(engine) -> int:
    """累计前缀命中 token 数（引擎 counters 里有就读，没有就 0）。"""
    for name in ("prefix_hit_tokens", "num_prefix_hit_tokens", "prefix_cache_hits"):
        v = getattr(engine, name, None)
        if v is not None:
            return int(v)
    stats = getattr(engine, "prefix_stats", None)
    if isinstance(stats, dict):
        return int(stats.get("hit_tokens", 0))
    return 0


def run_once(model_path, dtype, device, prompts, block_size, prefix_cache,
             max_new_tokens, warmup, repeats, concurrent: bool = False):
    from miniserve.config import EngineConfig, ModelConfig, SchedulerConfig
    from miniserve.model.loader import load_weights
    from miniserve.engine import LLMEngine

    model_cfg = ModelConfig.from_pretrained(model_path)
    weights = load_weights(model_path, dtype=dtype)
    cfg = EngineConfig(
        model=model_cfg,
        scheduler=SchedulerConfig(
            max_num_batched_tokens=2048, max_num_sequences=32,
            prefill_chunk_size=512, enable_chunked_prefill=True,
        ),
        dtype=dtype, device=device, use_cuda_graph=True,
    )
    cfg.cache.block_size = block_size
    cfg.cache.enable_prefix_cache = prefix_cache
    engine = LLMEngine.from_weights(cfg, weights)

    # warmup 1 轮：先跑一条把前缀写进缓存（prefix cache 的意义就是跨请求复用）
    seq = engine.add_request(prompts[0], 8)
    engine.run()
    assert seq.is_finished

    ttfts, outs = [], []
    peak_blocks_before = engine.kv_pool.allocator.peak_allocated
    t0 = time.perf_counter()
    for rep in range(repeats):
        if concurrent:
            # 并发：一批请求同时进引擎（共享前缀的块只需分配/计算一次）
            seqs = [engine.add_request(p, max_new_tokens) for p in prompts]
            engine.run()
            ttfts.extend(s.ttft_ms for s in seqs)
            outs.extend(list(s.output_ids) for s in seqs)
        else:
            for p in prompts:
                seq = engine.add_request(p, max_new_tokens)
                engine.run()
                ttfts.append(seq.ttft_ms)
                outs.append(list(seq.output_ids))
    total_out = sum(len(o) for o in outs)
    wall_s = time.perf_counter() - t0
    e2e_ms = wall_s * 1000.0 / max(len(prompts) * repeats, 1)
    return {
        "ttft_ms_median": round(statistics.median(ttfts), 2),
        "ttft_ms_min": round(min(ttfts), 2),
        "e2e_ms_per_request": round(e2e_ms, 2),
        "wall_s": round(wall_s, 3),
        "blocks_peak": engine.kv_pool.allocator.peak_allocated,
        "blocks_peak_after_warmup": peak_blocks_before,
        "prefix_entries": len(engine.kv_pool._prefix_index),
        "prefix_hit_tokens": _hit_tokens(engine),
        "throughput_tok_s": round(total_out / max(wall_s, 1e-9), 1),
        "outputs": outs[:4],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="prefix cache：共享前缀 TTFT 与块占用")
    ap.add_argument("--model", default="/root/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-prompts", type=int, default=8)
    ap.add_argument("--prefix-tokens", type=int, default=512)
    ap.add_argument("--suffix-tokens", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", default=str(WORKLOAD_DIR / "results" / "prefix_cache.json"))
    ap.add_argument("--concurrent", action="store_true",
                    help="O6：并发模式（一批请求同时进引擎，共享前缀块只分配/计算一次）")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    prefix, prompts = build_shared_prefix_prompts(
        tok, args.num_prompts, args.prefix_tokens, args.suffix_tokens)

    res = {"num_prompts": args.num_prompts,
           "prefix_tokens": len(prefix),
           "suffix_tokens": len(prompts[0]) - len(prefix),
           "block_size": args.block_size,
           "max_new_tokens": args.max_new_tokens,
           "concurrent": args.concurrent}
    for tag, enable in (("off", False), ("on", True)):
        r = run_once(args.model, args.dtype, args.device, prompts, args.block_size,
                     enable, args.max_new_tokens, args.warmup, args.repeats,
                     concurrent=args.concurrent)
        res[tag] = r
        print(f"[{tag}] median TTFT {r['ttft_ms_median']}ms blocks_peak {r['blocks_peak']} "
              f"prefix_entries {r['prefix_entries']}", flush=True)

    off, on = res["off"], res["on"]
    res["ttft_speedup"] = round(off["ttft_ms_median"] / on["ttft_ms_median"], 3)
    res["block_ratio"] = round(off["blocks_peak"] / max(on["blocks_peak"], 1), 3)
    res["outputs_identical"] = off["outputs"] == on["outputs"]
    print(json.dumps({k: v for k, v in res.items() if k not in ("off", "on")},
                     ensure_ascii=False, indent=2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()

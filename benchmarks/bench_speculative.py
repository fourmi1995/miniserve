"""投机解码基准（Phase 9）：接受率 α 与端到端加速比。

用法（GPU，需要 draft 小模型目录 + target 大模型目录，两者 vocab_size 一致）：
  python benchmarks/bench_speculative.py \
      --target /root/models/Qwen2.5-1.5B-Instruct \
      --draft  /root/models/Qwen2.5-0.5B-Instruct \
      --gamma 4 --num-prompts 8 --max-new-tokens 32 \
      --out benchmarks/results/speculative.json

口径
----
- **基线**：target 单独贪心解码（CPU 侧同一套 PagedKVCache，走 `LLMEngine` 的
  单请求路径 —— 用 `model.forward` 逐 token，不开 CUDA Graph，保证与投机解码同口径）
- **投机**：`SpeculativeDecoder`，draft 猜 γ 个 → target 一次验证
- 两个指标：**接受率 α**（被接受候选 / 候选总数）与**端到端加速比**（基线墙钟 / 投机墙钟）
- 校验：对每条 prompt，投机输出的 token 序列必须与基线**逐 token 一致**（贪心不改变输出）

注意：本脚本的基线没开 CUDA Graph、draft 也没开图，所以这里的加速比是
「纯算法收益」；开图后两端都会变快，加速比要另测（记在 results 里）。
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


@torch.no_grad()
def _greedy_baseline(model, pool, prompt_ids, max_new_tokens):
    """target 单请求逐 token 贪心（与投机解码同口径：paged cache + 同 dtype）。"""
    cache = pool.allocate_sequence()
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    logits = model.forward(ids, cache=cache, is_prefill=True, past_len=0)[0, -1]
    out = []
    past = len(prompt_ids)
    try:
        for _ in range(max_new_tokens):
            tok = int(logits.argmax())
            out.append(tok)
            nxt = torch.tensor([[tok]], dtype=torch.long, device=model.device)
            logits = model.forward(nxt, cache=cache, is_prefill=False, past_len=past)[0, -1]
            past += 1
    finally:
        cache.free()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="投机解码：接受率与端到端加速比")
    ap.add_argument("--target", required=True, help="target 模型目录")
    ap.add_argument("--draft", required=True, help="draft 模型目录（vocab 必须一致）")
    ap.add_argument("--gamma", type=int, default=4, help="每轮 draft 猜几个 token")
    ap.add_argument("--num-prompts", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", default=str(WORKLOAD_DIR / "results" / "speculative.json"))
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from miniserve.cache import PagedKVCache
    from miniserve.config import ModelConfig
    from miniserve.engine.speculative import SpeculativeDecoder
    from miniserve.model.loader import load_weights
    from miniserve.model.quant_loader import load_model_dir
    from miniserve.model.qwen2 import Qwen2ForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load(path):
        mc = ModelConfig.from_pretrained(path)
        weights, quant, gs = load_model_dir(path)
        weights = {k: v.to(device) for k, v in weights.items()}
        if quant is not None:
            quant = {k: (a.to(device), b.to(device)) for k, (a, b) in quant.items()}
        model = Qwen2ForCausalLM(mc, weights, device=device, quantized=quant, quant_group_size=gs)
        pool = PagedKVCache(mc.num_hidden_layers, mc, num_blocks=128, block_size=16,
                            dtype=model.dtype, device=device)
        return mc, model, pool

    tok = AutoTokenizer.from_pretrained(args.target)
    t_mc, target, t_pool = load(args.target)
    d_mc, draft, d_pool = load(args.draft)
    assert t_mc.vocab_size == d_mc.vocab_size, "draft 与 target 的 vocab_size 必须一致"

    prompt_ids = [tok.encode(p.text, add_special_tokens=True)
                  for p in build_prompts(n=args.num_prompts, seed=0)]

    dec = SpeculativeDecoder(target, draft, t_pool, d_pool,
                             num_speculative_tokens=args.gamma)
    eos = tok.eos_token_id

    # warmup：两种路径各跑一小段（GPU 频率爬升 + kernel 编译）
    for _ in range(args.warmup):
        _greedy_baseline(target, t_pool, prompt_ids[0][:16], 4)
        dec.generate(prompt_ids[0][:16], max_new_tokens=4, eos_token_id=eos)

    base_times, spec_times = [], []
    all_stats = []
    mismatches = 0
    for ids in prompt_ids:
        torch.cuda.synchronize() if device.type == "cuda" else None
        t0 = time.perf_counter()
        ref = _greedy_baseline(target, t_pool, ids, args.max_new_tokens)
        torch.cuda.synchronize() if device.type == "cuda" else None
        base_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        got = dec.generate(ids, max_new_tokens=args.max_new_tokens, eos_token_id=eos)
        torch.cuda.synchronize() if device.type == "cuda" else None
        spec_times.append(time.perf_counter() - t0)

        if got.token_ids != ref:
            mismatches += 1
        all_stats.append(got.stats)

    base_med = statistics.median(base_times)
    spec_med = statistics.median(spec_times)
    total_draft = sum(s.num_draft_tokens for s in all_stats)
    total_acc = sum(s.num_accepted for s in all_stats)
    total_bonus = sum(s.num_bonus_tokens for s in all_stats)
    total_tfwd = sum(s.num_target_forwards for s in all_stats)

    payload = {
        "target": args.target,
        "draft": args.draft,
        "gamma": args.gamma,
        "num_prompts": args.num_prompts,
        "max_new_tokens": args.max_new_tokens,
        "device": str(device),
        "baseline_s_median": round(base_med, 4),
        "speculative_s_median": round(spec_med, 4),
        "speedup": round(base_med / spec_med, 3) if spec_med > 0 else 0.0,
        "acceptance_rate": round(total_acc / total_draft, 4) if total_draft else 0.0,
        "draft_tokens": total_draft,
        "accepted_tokens": total_acc,
        "bonus_tokens": total_bonus,
        "target_forwards": total_tfwd,
        "tokens_per_target_forward": round((total_acc + total_bonus) / total_tfwd, 3) if total_tfwd else 0.0,
        "exact_match_vs_baseline": f"{len(prompt_ids) - mismatches}/{len(prompt_ids)}",
        "mismatches": mismatches,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()

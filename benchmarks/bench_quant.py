"""量化精度实验（Phase 5）：perplexity 变化 + 32-token 贪心一致率。

用法：
  python benchmarks/bench_quant.py \
      --model /root/models/Qwen2.5-1.5B-Instruct \
      --quant-dir /root/models/Qwen2.5-1.5B-W4A16 \
      --out benchmarks/results/quant.json

输出三张表：
1. 显存：fp16 / W4A16（权重 + 峰值）
2. 速度：TTFT / TPOT / 吞吐（同 batch 同 prompt 集）
3. 精度：perplexity 相对变化 + 32-token 贪心一致率
"""

from __future__ import annotations

import argparse
import json
import math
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

# 一段固定的中文评测文本：用「相对变化」而不是绝对值作为判据
# （绝对 perplexity 依赖 tokenizer / 文本域，没有可比性）。
EVAL_TEXT = (
    "大语言模型推理分为两个阶段。预填充阶段处理整段输入提示，"
    "计算量集中在矩阵乘法上，属于计算受限。解码阶段每步只生成一个词元，"
    "需要把全部权重从显存读一遍，属于显存带宽受限。"
    "为了提升解码阶段的吞吐，常见做法是分页 KV 缓存、连续批处理、"
    "分块预填充，以及把权重从 16 位压到 4 位。"
    "量化会带来精度损失，需要用困惑度指标来衡量损失是否可接受。"
)


def ppl(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """logits: [n, vocab]，labels: [n]；返回 exp(平均负对数似然)。"""
    loss = torch.nn.functional.cross_entropy(logits.float(), labels.long(), reduction="mean")
    return math.exp(loss.item())


@torch.no_grad()
def compute_ppl(model, ids: torch.Tensor) -> float:
    """对整段文本做一次前向，按 token 计算平均 perplexity。

    模型 forward 返回 [1, q_len, vocab]，用错位一个位置的标签算 NLL。
    """
    logits = model.forward(ids, is_prefill=True)[0]           # [q_len, vocab]
    return ppl(logits[:-1], ids[0, 1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--quant-dir", default="/root/models/Qwen2.5-1.5B-W4A16")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--out", default=str(WORKLOAD_DIR / "results" / "quant.json"))
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from miniserve.config import EngineConfig, ModelConfig, SchedulerConfig
    from miniserve.model.quant_loader import load_model_dir
    from miniserve.model.qwen2 import Qwen2ForCausalLM
    from miniserve.engine import LLMEngine
    from miniserve.model import ops

    tok = AutoTokenizer.from_pretrained(args.model)
    mc = ModelConfig.from_pretrained(args.model)
    prompt_ids = [tok.encode(p.text, add_special_tokens=True) for p in build_prompts(n=20, seed=0)]
    eval_ids = torch.tensor([tok.encode(EVAL_TEXT, add_special_tokens=False)], device="cuda")

    ops.set_triton(torch.cuda.is_available())

    def load(mdir):
        weights, quant, gs = load_model_dir(mdir)
        weights = {k: v.cuda() for k, v in weights.items()}
        if quant is not None:
            quant = {k: (a.cuda(), b.cuda()) for k, (a, b) in quant.items()}
        return weights, quant, gs

    def build(mdir):
        w, q, gs = load(mdir)
        model = Qwen2ForCausalLM(mc, w, device=torch.device("cuda"), quantized=q, quant_group_size=gs)
        cfg = EngineConfig(model=mc,
                           scheduler=SchedulerConfig(max_num_batched_tokens=2048, max_num_sequences=32),
                           dtype="float16", device="cuda")
        cfg.cache.block_size = 16
        cfg.cache.num_gpu_blocks = 512
        eng = LLMEngine(cfg, model)
        return model, eng

    results = {}
    for tag, mdir in (("fp16", args.model), ("w4a16", args.quant_dir)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model, eng = build(mdir)
        load_s = time.perf_counter() - t0

        # ---- perplexity ----
        p = compute_ppl(model, eval_ids)

        # ---- 生成一致率 ----
        with torch.no_grad():
            base_model = None
            outs = [o.token_ids for o in eng.generate(prompt_ids[:8], max_new_tokens=args.max_new_tokens)]
        if tag == "fp16":
            ref_outs = outs

        # ---- 速度（batch=8 并发）----
        seqs = [eng.add_request(ids, args.max_new_tokens, None, None) for ids in prompt_ids[:8]]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        eng.run()
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        total_out = sum(s.num_output_tokens for s in seqs)
        peak = torch.cuda.max_memory_allocated() / 1024**2

        results[tag] = {
            "load_s": round(load_s, 2),
            "ppl": round(p, 4),
            "ppl_float": p,
            "ttft_ms": round(statistics.median(s.ttft_ms for s in seqs), 2),
            "tpot_ms": round(statistics.median(s.tpot_ms for s in seqs), 2),
            "throughput_tok_s": round(total_out / wall, 2),
            "peak_mb": round(peak, 1),
            "match32": None,      # 填在下面
            "outputs": outs,
        }
        print(f"[{tag}] ppl={p:.4f} load={load_s:.1f}s thr={total_out/wall:.1f} "
              f"tpot={results[tag]['tpot_ms']:.1f}ms peak={peak:.0f}MB", flush=True)

    # 一致率
    n_match = sum(1 for a, b in zip(results["fp16"]["outputs"], results["w4a16"]["outputs"]) if a == b)
    tok_match = 0
    tok_total = 0
    for a, b in zip(results["fp16"]["outputs"], results["w4a16"]["outputs"]):
        for x, y in zip(a, b):
            tok_total += 1
            if x == y:
                tok_match += 1
    results["w4a16"]["match32"] = f"{n_match}/8"
    results["w4a16"]["token_match"] = f"{tok_match}/{tok_total}"
    ppl_delta = (results["w4a16"]["ppl"] - results["fp16"]["ppl"]) / results["fp16"]["ppl"] * 100

    payload = {
        "model": args.model,
        "quant_dir": args.quant_dir,
        "max_new_tokens": args.max_new_tokens,
        "ppl_eval_text_chars": len(EVAL_TEXT),
        "ppl_delta_pct": round(ppl_delta, 2),
        "seq_match_8x32": f"{n_match}/8",
        "token_match": f"{tok_match}/{tok_total}",
        "fp16": {k: v for k, v in results["fp16"].items() if k != "outputs"},
        "w4a16": {k: v for k, v in results["w4a16"].items() if k != "outputs"},
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

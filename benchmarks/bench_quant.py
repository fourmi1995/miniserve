"""量化精度实验（Phase 5）：perplexity 变化 + 32-token 贪心一致率。

⚠️ **必须分两个进程跑**（`--tag fp16` 与 `--tag w4a16`）：
    python benchmarks/bench_quant.py --tag fp16  --out benchmarks/results/quant_fp16.json
    python benchmarks/bench_quant.py --tag w4a16 --out benchmarks/results/quant_w4a16.json
    python benchmarks/bench_quant.py --compare           # 合并两个 json 出表

Phase 8：默认开 decode CUDA Graph；`--no-cuda-graph` 可关图做四格对照
（quant_fp16{,_no_graph}.json / quant_w4a16{,_no_graph}.json）。

原因：同一个进程里先后加载 fp16 与量化模型，PyTorch 的缓存分配器会把上一轮的
块留在显存里，`max_memory_allocated` 的峰值就不准（实测 w4a16 会虚报到 5.4GB）。
分进程才能拿到干净的峰值。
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
    ap.add_argument("--tag", choices=["fp16", "w4a16"], default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-cuda-graph", action="store_true",
                    help="关闭 decode 阶段的 CUDA Graph（消融对照用）")
    ap.add_argument("--kv-dtype", choices=["float16", "int8"], default="float16",
                    help="KV cache 存储精度（int8 测 KV 量化后的 ppl / 显存 / TPOT）")
    ap.add_argument("--compare", action="store_true",
                    help="合并 quant_fp16.json 与 quant_w4a16.json 出对比表")
    args = ap.parse_args()

    res_dir = WORKLOAD_DIR / "results"
    if args.compare:
        fp16 = json.loads((res_dir / "quant_fp16.json").read_text(encoding="utf-8"))
        w4 = json.loads((res_dir / "quant_w4a16.json").read_text(encoding="utf-8"))
        n_match = sum(1 for a, b in zip(fp16["outputs"], w4["outputs"]) if a == b)
        tok_match = sum(1 for a, b in zip(fp16["outputs"], w4["outputs"]) for x, y in zip(a, b) if x == y)
        tok_total = sum(len(a) for a in fp16["outputs"])
        ppl_delta = (w4["ppl"] - fp16["ppl"]) / fp16["ppl"] * 100
        payload = {
            "ppl_delta_pct": round(ppl_delta, 2),
            "seq_match_8x32": f"{n_match}/8",
            "token_match": f"{tok_match}/{tok_total}",
            "fp16": {k: v for k, v in fp16.items() if k != "outputs"},
            "w4a16": {k: v for k, v in w4.items() if k != "outputs"},
        }
        # 关掉 CUDA Graph 的同口径对照（Phase 8 消融）：顺手核一遍 graph 开关不改输出
        for name in ("quant_fp16_no_graph.json", "quant_w4a16_no_graph.json"):
            p = res_dir / name
            if not p.exists():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            payload[f"{d['tag']}_no_graph"] = {k: v for k, v in d.items() if k != "outputs"}
            base = fp16 if d["tag"] == "fp16" else w4
            same = sum(1 for a, b in zip(d["outputs"], base["outputs"]) if a == b)
            payload[f"{d['tag']}_graph_off_keeps_outputs"] = f"{same}/{len(base['outputs'])}"
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        (res_dir / "quant.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", res_dir / "quant.json")
        return

    from transformers import AutoTokenizer
    from miniserve.config import EngineConfig, ModelConfig, SchedulerConfig
    from miniserve.model.quant_loader import load_model_dir
    from miniserve.model.qwen2 import Qwen2ForCausalLM
    from miniserve.engine import LLMEngine
    from miniserve.model import ops

    tag = args.tag
    if tag is None:
        raise SystemExit("必须指定 --tag fp16|w4a16（或 --compare）；分进程跑才能拿到干净的显存峰值")
    mdir = args.model if tag == "fp16" else args.quant_dir
    # Phase 8：量化模型也走 decode CUDA Graph（w4a16_linear 的 Triton kernel 是
    # 按 x 形状算 grid，但捕获时形状固定为 [N, K] —— N 就是该 batch 的 decode 大小，
    # 图按 batch size 分别捕获，所以形状天然静态）。--no-cuda-graph 可关图做消融。
    use_graph = not args.no_cuda_graph

    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(args.model)
    mc = ModelConfig.from_pretrained(args.model)
    prompt_ids = [tok.encode(p.text, add_special_tokens=True) for p in build_prompts(n=20, seed=0)]
    eval_ids = torch.tensor([tok.encode(EVAL_TEXT, add_special_tokens=False)], device="cuda")
    ops.set_triton(torch.cuda.is_available())

    t0 = time.perf_counter()
    weights, quant, gs = load_model_dir(mdir)
    weights = {k: v.cuda() for k, v in weights.items()}
    if quant is not None:
        quant = {k: (a.cuda(), b.cuda()) for k, (a, b) in quant.items()}
    model = Qwen2ForCausalLM(mc, weights, device=torch.device("cuda"), quantized=quant, quant_group_size=gs)
    cfg = EngineConfig(model=mc,
                       scheduler=SchedulerConfig(max_num_batched_tokens=2048, max_num_sequences=32),
                       dtype="float16", device="cuda", use_cuda_graph=use_graph)
    cfg.cache.block_size = 16
    cfg.cache.num_gpu_blocks = 512
    cfg.cache.kv_dtype = args.kv_dtype
    eng = LLMEngine(cfg, model)
    load_s = time.perf_counter() - t0

    p = compute_ppl(model, eval_ids)
    with torch.no_grad():
        outs = [o.token_ids for o in eng.generate(prompt_ids[:8], max_new_tokens=args.max_new_tokens)]

    seqs = [eng.add_request(ids, args.max_new_tokens, None, None) for ids in prompt_ids[:8]]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    eng.run()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    total_out = sum(s.num_output_tokens for s in seqs)
    peak = torch.cuda.max_memory_allocated() / 1024**2

    payload = {
        "tag": tag,
        "use_cuda_graph": use_graph,
        "kv_dtype": args.kv_dtype,
        "load_s": round(load_s, 2),
        "ppl": round(p, 4),
        "ttft_ms": round(statistics.median(s.ttft_ms for s in seqs), 2),
        "tpot_ms": round(statistics.median(s.tpot_ms for s in seqs), 2),
        "throughput_tok_s": round(total_out / wall, 2),
        "peak_mb": round(peak, 1),
        "kv_pool_mb": round(eng.kv_pool.kv_bytes() / 1024**2, 1),
        "outputs": outs,
    }
    print(f"[{tag}] graph={use_graph} kv={args.kv_dtype} ppl={p:.4f} load={load_s:.1f}s "
          f"thr={total_out/wall:.1f} tpot={payload['tpot_ms']:.1f}ms peak={peak:.0f}MB", flush=True)
    out = Path(args.out or res_dir / f"quant_{tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()

"""GPTQ 校准量化脚本：对 fp16 模型做基于校准集的逐层 GPTQ 量化。

用法：
  python scripts/gptq_calibrate.py \
      --model /root/models/Qwen2.5-1.5B-Instruct \
      --out /root/models/Qwen2.5-1.5B-Instruct-w4a16-gptq \
      --group-size 128 --damp 0.01 --calib-size 512 --device cpu

产出目录格式与 `scripts/quantize_w4a16.py`（RTN）完全一致：
  config.json / tokenizer*            从源目录复制
  w4a16.safetensors                   qweight + scales + 未量化层的 fp16
  w4a16_meta.json                     额外记 "method": "gptq" / damp / calib_size
因此 `miniserve.model.quant_loader.load_model_dir` 无需改动即可加载。

Hessian 采集方式：MiniServe 的 Qwen2ForCausalLM 不是 nn.Module（权重来自字典、
线性层走 `_linear(name=...)`），所以这里不注册 forward hook，而是临时包一层
`_linear`：捕获目标层的输入 x 后调用原实现，对每个 token 输入累加
H += 2·x·xᵀ（fp32，按层名分桶）。校准前向直接用 `model.forward`（无 KV）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from miniserve.config import ModelConfig  # noqa: E402
from miniserve.model.loader import load_weights  # noqa: E402
from miniserve.model.qwen2 import Qwen2ForCausalLM  # noqa: E402
from miniserve.quant.gptq import gptq_quantize  # noqa: E402

# 参与量化的层（与 RTN 脚本保持一致）
QUANT_SUFFIXES = (
    "self_attn.qkv",
    "self_attn.o_proj",
    "mlp.gate_up",
    "mlp.down_proj",
)

# 固定中文校准文本（风格与 benchmarks/bench_quant.py 的 EVAL_TEXT 一致，
# 自备几段，覆盖推理系统相关话题）。
CALIB_TEXTS = [
    (
        "大语言模型推理分为两个阶段。预填充阶段处理整段输入提示，"
        "计算量集中在矩阵乘法上，属于计算受限。解码阶段每步只生成一个词元，"
        "需要把全部权重从显存读一遍，属于显存带宽受限。"
        "为了提升解码阶段的吞吐，常见做法是分页 KV 缓存、连续批处理、"
        "分块预填充，以及把权重从 16 位压到 4 位。"
    ),
    (
        "投机解码用一个小模型先猜出若干候选词元，再由大模型一次前向验证。"
        "被接受的候选越多，单步推进的词元数就越多，解码延迟越低。"
        "接受率取决于两个模型的输出分布是否接近，"
        "贪心解码下投机解码不改变输出分布，只改变每步生成的词元数。"
    ),
    (
        "量化把权重从浮点压到低位宽，可以显著减少显存占用与带宽压力。"
        "对称量化固定零点，每组权重一个缩放系数；"
        "GPTQ 在量化每一列之后，把量化误差按 Hessian 逆信息补偿到后续列，"
        "使得整层的输出误差比直接取整更小。"
    ),
    (
        "注意力机制的核心是把查询与键做点积后归一化，再对值加权求和。"
        "分组查询注意力让多个查询头共享同一组键值头，"
        "在几乎不损失质量的前提下减少 KV 缓存的显存占用。"
        "位置编码使用旋转位置编码，把相对位置信息融入注意力分数。"
    ),
]


def collect_hessians(
    model: Qwen2ForCausalLM,
    token_sequences: list[torch.Tensor],
    calib_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """对校准序列做前向，按层名累加 Hessian H = Σ 2·x·xᵀ（fp32）。

    token_sequences: 每条 [1, n] 的 long 张量。返回 {层名: [in, in] fp32}。
    通过临时包装 `_linear` 捕获目标层的输入（模型不是 nn.Module，无法用
    forward hook；包装是最小侵入的做法，结束后原样还原）。
    """
    targets = tuple(QUANT_SUFFIXES)   # endswith 需要 tuple，不能是 set
    hessians: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}

    orig_linear = model._linear

    def capturing_linear(x, bias=None, name=None):
        if name is not None and name.startswith("layers.") and name.endswith(targets):
            key = name
            h = hessians.get(key)
            x2 = x.detach().reshape(-1, x.shape[-1]).float()       # [N, in]
            if h is None:
                # Hessian 常驻 CPU：112 层 × in² × 4B 在 down_proj（in=8960）上
                # 单层就 321MB，全放 GPU 会直接 OOM（12GB 装不下）。
                hessians[key] = torch.zeros(x2.shape[-1], x2.shape[-1])
                counts[key] = 0
            # 每次前向的 fp32 外积临时张量仍留在 GPU（算完即拷回 CPU 累加）
            hessians[key] += (2.0 * (x2.T @ x2)).to("cpu")
            counts[key] += x2.shape[0]
        return orig_linear(x, bias, name=name)

    model._linear = capturing_linear  # type: ignore[method-assign]
    try:
        seen = 0
        for ids in token_sequences:
            if seen >= calib_size:
                break
            with torch.no_grad():
                model.forward(ids.to(device), is_prefill=True)
            seen += ids.shape[1]
        print(f"calibration forward over {seen} tokens", flush=True)
    finally:
        model._linear = orig_linear  # type: ignore[method-assign]

    for k, c in counts.items():
        print(f"  hessian[{k}] tokens={c}")
    return hessians


def main() -> None:
    ap = argparse.ArgumentParser(description="GPTQ 校准量化（产出与 RTN 脚本同格式的目录）")
    ap.add_argument("--model", required=True, help="fp16 源模型目录")
    ap.add_argument("--out", required=True, help="量化权重输出目录")
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--calib-size", type=int, default=512, help="最多用多少个校准 token")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--lm-head-int8", action="store_true",
                    help="lm_head 走 int8 per-row（与 quantize_w4a16.py 同口径）")
    ap.add_argument("--embed-int8", action="store_true",
                    help="embed_tokens 走 int8 per-row 查表（O2 剩余，与 quantize_w4a16.py 同口径）")
    ap.add_argument("--calib-file", default=None,
                    help="（O3）额外的校准语料：纯文本文件，按行/段落切（每行一段）；"
                         "与内置 CALIB_TEXTS + workload prompts 合并后按 --calib-size 截断")
    args = ap.parse_args()

    from safetensors.torch import save_file
    from transformers import AutoTokenizer
    from workload import build_prompts

    device = torch.device(args.device)
    t0 = time.perf_counter()

    # ---- 校准集：workload prompts + 固定文本 (+ 外部 --calib-file)，HF tokenizer 编码 ----
    tok = AutoTokenizer.from_pretrained(args.model)
    texts = [p.text for p in build_prompts(n=8, seed=0)] + CALIB_TEXTS
    if args.calib_file:
        # O3：长语料（wikitext 等），一行一段，去掉空行
        raw = Path(args.calib_file).read_text(encoding="utf-8", errors="ignore")
        extra = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        texts = extra + texts
        print(f"calib-file {args.calib_file}: {len(extra)} lines", flush=True)
    seqs = []
    total = 0
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False)
        if not ids:
            continue
        seqs.append(torch.tensor([ids], dtype=torch.long))
        total += len(ids)
        if total >= args.calib_size:
            break
    print(f"calibration set: {len(seqs)} sequences, {total} tokens", flush=True)

    # ---- 加载 fp16 权重并构建模型（校准前向用）----
    mc = ModelConfig.from_pretrained(args.model)
    weights = load_weights(args.model, dtype="float32" if args.device == "cpu" else "float16")
    model = Qwen2ForCausalLM(mc, weights, device=device)

    # ---- 采集 Hessian（fp32，按层名分桶）----
    hessians = collect_hessians(model, seqs, args.calib_size, device)

    # ---- 逐层 GPTQ 量化 + 落盘 ----
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    quant_tensors: dict[str, torch.Tensor] = {}
    fp16_tensors: dict[str, torch.Tensor] = {}
    quantized_layers: list[str] = []

    for name, t in weights.items():
        is_linear = name.startswith("layers.") and any(name.endswith(s) for s in QUANT_SUFFIXES)
        if args.lm_head_int8 and name == "lm_head":
            wf = t.detach().float()
            s = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
            w8 = torch.clamp(torch.round(wf / s.unsqueeze(1)), -127, 127).to(torch.int8)
            quant_tensors["w4a16.lm_head_int8.w8"] = w8.cpu()
            quant_tensors["w4a16.lm_head_int8.scales"] = s.to(torch.float16).cpu()
            continue
        if args.embed_int8 and name == "embed_tokens":
            wf = t.detach().float()
            s = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
            w8 = torch.clamp(torch.round(wf / s.unsqueeze(1)), -127, 127).to(torch.int8)
            quant_tensors["w4a16.embed_tokens_int8.w8"] = w8.cpu()
            quant_tensors["w4a16.embed_tokens_int8.scales"] = s.to(torch.float16).cpu()
            continue
        if is_linear and t.ndim == 2 and t.shape[1] % args.group_size == 0 and name in hessians:
            # Hessian 常驻 CPU 省显存，量化这一层时再搬到权重所在设备
            qw, sc = gptq_quantize(
                t, hessians[name].to(t.device),
                group_size=args.group_size, damp=args.damp,
            )
            quant_tensors[f"w4a16.{name}.qweight"] = qw.cpu()
            quant_tensors[f"w4a16.{name}.scales"] = sc.cpu()
            quantized_layers.append(name)
            print(f"  quantized {name} ({t.shape[0]}x{t.shape[1]}) "
                  f"[{len(quantized_layers)}/{len(hessians)}] "
                  f"t={time.perf_counter()-t0:.1f}s", flush=True)
            del hessians[name]          # 用完即弃：8960² 的层单份就 321MB
        else:
            fp16_tensors[name] = t.detach().cpu().to(torch.float16)

    # safetensors 不允许共享内存的两个 key（embed_tokens 与 lm_head 可能绑定）
    seen_ptrs: set[int] = set()
    for name, t in list(fp16_tensors.items()):
        ptr = t.untyped_storage().data_ptr()
        if ptr in seen_ptrs:
            fp16_tensors[name] = t.clone()
        else:
            seen_ptrs.add(ptr)

    save_file({**quant_tensors, **fp16_tensors}, str(out_dir / "w4a16.safetensors"))

    meta = {
        "source_model": args.model,
        "method": "gptq",
        "group_size": args.group_size,
        "damp": args.damp,
        "calib_size": min(total, args.calib_size),
        "quantized_layers": quantized_layers,
        "n_quantized": len(quantized_layers),
        "fp16_tensors": sorted(fp16_tensors.keys()),
        "quantized_linear_suffixes": list(QUANT_SUFFIXES),
        "bits": 4,
        "symmetric": True,
        "format": "int4 packed into int32, 8 per int32 along K",
        "lm_head_int8": bool(args.lm_head_int8),
        "embed_tokens_int8": bool(args.embed_int8),
    }
    (out_dir / "w4a16_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 复制 config / tokenizer（与 RTN 脚本同一套规则）
    for f in Path(args.model).iterdir():
        if f.is_file() and (f.suffix == ".json" and ("config" in f.name or "tokenizer" in f.name
                                                     or f.name == "vocab.json" or f.suffix == ".txt"
                                                     or f.name == "merges.txt")):
            shutil.copy2(f, out_dir / f.name)
        elif f.is_file() and (f.name == "tokenizer.model" or f.name.endswith(".json")):
            if not (out_dir / f.name).exists():
                shutil.copy2(f, out_dir / f.name)

    n_q = sum(t.numel() * t.element_size() for t in quant_tensors.values())
    n_f = sum(t.numel() * t.element_size() for t in fp16_tensors.values())
    print(f"GPTQ quantized {len(quantized_layers)} layers in {time.perf_counter()-t0:.1f}s, "
          f"{n_q/1024**2:.1f}MB qweight+scales, {n_f/1024**2:.1f}MB fp16")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()

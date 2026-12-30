"""离线把 Qwen2 的权重做 W4A16 group-wise 量化（Phase 5）。

用法：
  python scripts/quantize_w4a16.py \
      --model /root/models/Qwen2.5-1.5B-Instruct \
      --out /root/models/Qwen2.5-1.5B-Instruct-w4a16 \
      --group-size 128

产出目录结构（与 HF 目录兼容，可以直接给 `load_quantized_weights` 用）：
  config.json / tokenizer*            从源目录复制（保证 tokenizer 可用）
  w4a16.safetensors                   量化后的 qweight + scales
  w4a16_meta.json                     group_size / 量化层清单 / 原始层映射
  （embed_tokens / norm / lm_head 仍然以 fp16 存在 w4a16.safetensors 里，不量化）

为什么要落盘：量化只在加载时做一次，之后每次 benchmark / 服务启动直接读量化权重，
避免反复花几十秒量化（也便于用同一份量化权重做对照实验）。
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

from miniserve.model.loader import load_weights  # noqa: E402
from miniserve.quant.w4a16 import quantize_w4a16  # noqa: E402

# 参与量化的层（略去 embed_tokens / norm / lm_head / *layernorm / qkv_bias）
QUANT_SUFFIXES = (
    "self_attn.qkv",
    "self_attn.o_proj",
    "mlp.gate_up",
    "mlp.down_proj",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="fp16 源模型目录")
    ap.add_argument("--out", required=True, help="量化权重输出目录")
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--keep-fp16", default="", help="用逗号分隔的层名后缀，这些层不量化")
    ap.add_argument("--lm-head-int8", action="store_true",
                    help="lm_head 走 int8 per-row（额外省 ~半份 lm_head 显存，见 roadmap O2）")
    ap.add_argument("--embed-int8", action="store_true",
                    help="embed_tokens 走 int8 per-row 查表（O2 剩余：再省 ~0.23 GB）")
    args = ap.parse_args()

    from safetensors.torch import save_file

    t0 = time.perf_counter()
    weights = load_weights(args.model, dtype="float16")
    print(f"loaded {len(weights)} tensors in {time.perf_counter()-t0:.1f}s", flush=True)

    keep_fp16 = set(x.strip() for x in args.keep_fp16.split(",") if x.strip())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    quant_tensors: dict[str, torch.Tensor] = {}
    fp16_tensors: dict[str, torch.Tensor] = {}
    quantized_layers: list[str] = []

    for name, t in weights.items():
        is_linear = name.startswith("layers.") and any(name.endswith(suf) for suf in QUANT_SUFFIXES)
        skip = any(name.endswith(s) for s in keep_fp16)
        if args.lm_head_int8 and name == "lm_head":
            # int8 per-row：w8 = round(w / (rowmax/127))，scale = rowmax/127
            wf = t.detach().float()
            s = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
            w8 = torch.clamp(torch.round(wf / s.unsqueeze(1)), -127, 127).to(torch.int8)
            quant_tensors["w4a16.lm_head_int8.w8"] = w8.cpu()
            quant_tensors["w4a16.lm_head_int8.scales"] = s.to(torch.float16).cpu()
            continue
        if args.embed_int8 and name == "embed_tokens":
            # 与 lm_head 同口径：int8 per-row（行 = 词表条目）
            wf = t.detach().float()
            s = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
            w8 = torch.clamp(torch.round(wf / s.unsqueeze(1)), -127, 127).to(torch.int8)
            quant_tensors["w4a16.embed_tokens_int8.w8"] = w8.cpu()
            quant_tensors["w4a16.embed_tokens_int8.scales"] = s.to(torch.float16).cpu()
            continue
        if is_linear and not skip and t.ndim == 2 and t.shape[1] % args.group_size == 0:
            qw, sc = quantize_w4a16(t, group_size=args.group_size)
            quant_tensors[f"w4a16.{name}.qweight"] = qw.cpu()
            quant_tensors[f"w4a16.{name}.scales"] = sc.cpu()
            quantized_layers.append(name)
        else:
            fp16_tensors[name] = t.cpu()

    # safetensors 不允许两个 key 共享同一块内存（Qwen2.5 的 embed_tokens 与 lm_head
    # 权重是绑定的），这里给共享的张量做一份 clone。
    seen_ptrs: set[int] = set()
    for name, t in list(fp16_tensors.items()):
        ptr = t.untyped_storage().data_ptr()
        if ptr in seen_ptrs:
            fp16_tensors[name] = t.clone()
        else:
            seen_ptrs.add(ptr)

    all_tensors = {**quant_tensors, **fp16_tensors}
    save_file(all_tensors, str(out_dir / "w4a16.safetensors"))

    meta = {
        "source_model": args.model,
        "group_size": args.group_size,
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

    # 复制 config / tokenizer，让目录可直接当模型目录用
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
    print(f"quantized {len(quantized_layers)} layers, {n_q/1024**2:.1f}MB qweight+scales, "
          f"{n_f/1024**2:.1f}MB fp16, total {(n_q+n_f)/1024**2:.1f}MB")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()

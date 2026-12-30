"""加载 W4A16 量化权重（Phase 5）。

与 `model/loader.py::load_weights` 的分工：
- `load_weights`        读 fp16 的 HF 目录 → 返回内部命名的 fp16 权重字典
- `load_quantized_weights` 读 `quantize_w4a16.py` 产出的目录 → 返回
    (fp16 权重字典, quantized 字典)
  其中 quantized 是 {内部层名: (qweight, scales)}，直接传给
  `Qwen2ForCausalLM(..., quantized=...)`。

命名对齐：量化文件里的 key 是 `w4a16.layers.3.self_attn.qkv.qweight`，
内部层名是 `layers.3.self_attn.qkv` —— 前缀 `w4a16.` 去掉即可。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import torch


def load_quantized_weights(model_dir: str | Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, Tuple[torch.Tensor, torch.Tensor]], int]:
    """返回 (fp16 weights, quantized layers, group_size)。

    目录必须由 `scripts/quantize_w4a16.py` 生成（有 w4a16.safetensors + w4a16_meta.json）。
    """
    from safetensors.torch import load_file

    model_dir = Path(model_dir)
    meta_path = model_dir / "w4a16_meta.json"
    sf_path = model_dir / "w4a16.safetensors"
    if not meta_path.exists() or not sf_path.exists():
        raise FileNotFoundError(
            f"{model_dir} 不是量化目录（缺 w4a16.safetensors / w4a16_meta.json）；"
            "先用 scripts/quantize_w4a16.py 生成"
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    raw = load_file(str(sf_path), device="cpu")

    fp16: Dict[str, torch.Tensor] = {}
    quantized: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for k, v in raw.items():
        if k == "w4a16.lm_head_int8.w8":
            quantized.setdefault("lm_head_int8", (None, None))  # type: ignore[assignment]
            quantized["lm_head_int8"] = (v, quantized["lm_head_int8"][1])
        elif k == "w4a16.lm_head_int8.scales":
            quantized.setdefault("lm_head_int8", (None, None))  # type: ignore[assignment]
            quantized["lm_head_int8"] = (quantized["lm_head_int8"][0], v)
        elif k == "w4a16.embed_tokens_int8.w8":
            quantized.setdefault("embed_tokens_int8", (None, None))  # type: ignore[assignment]
            quantized["embed_tokens_int8"] = (v, quantized["embed_tokens_int8"][1])
        elif k == "w4a16.embed_tokens_int8.scales":
            quantized.setdefault("embed_tokens_int8", (None, None))  # type: ignore[assignment]
            quantized["embed_tokens_int8"] = (quantized["embed_tokens_int8"][0], v)
        elif k.startswith("w4a16."):
            rest = k[len("w4a16."):]
            # rest 形如 `layers.3.self_attn.qkv.qweight` 或 `....scales`
            if rest.endswith(".qweight"):
                name = rest[: -len(".qweight")]
                quantized.setdefault(name, (None, None))  # type: ignore[assignment]
                quantized[name] = (v, quantized[name][1])
            elif rest.endswith(".scales"):
                name = rest[: -len(".scales")]
                quantized.setdefault(name, (None, None))  # type: ignore[assignment]
                quantized[name] = (quantized[name][0], v)
        else:
            fp16[k] = v

    for name, (qw, sc) in list(quantized.items()):
        if qw is None or sc is None:
            raise KeyError(f"量化层 {name} 缺 qweight 或 scales")

    return fp16, quantized, int(meta["group_size"])


def load_model_dir(model_dir: str | Path, *, dtype: str = "float16"):
    """统一入口：自动判断是 fp16 目录还是 W4A16 量化目录。

    返回 (weights, quantized, group_size)；fp16 目录时后两者为 None / 128。
    """
    model_dir = Path(model_dir)
    if (model_dir / "w4a16.safetensors").exists():
        return load_quantized_weights(model_dir)
    from .loader import load_weights

    return load_weights(str(model_dir), dtype=dtype), None, 128

"""权重加载：从 HF 目录读取 safetensors 并重排成引擎内部布局。

内部布局（与 HF 命名不同之处）：
- q/k/v 三个投影融合为一块 `layers.{i}.self_attn.qkv`
- gate/up 两个投影融合为一块 `layers.{i}.mlp.gate_up`
- 其余保持逐层独立

这样做的目的：减少 decode 阶段的 kernel launch 次数与 Python 侧循环，
后面 Phase 4 的融合 kernel 也依赖「一个张量一次读」的连续布局。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import torch


def _find_shards(model_path: Path) -> list[Path]:
    """返回该目录下所有 safetensors 权重文件（支持分片）。"""
    index = model_path / "model.safetensors.index.json"
    if index.exists():
        raw = json.loads(index.read_text(encoding="utf-8"))
        weight_map: Dict[str, str] = raw["weight_map"]
        files = sorted(set(weight_map.values()))
        return [model_path / f for f in files]
    single = model_path / "model.safetensors"
    if single.exists():
        return [single]
    raise FileNotFoundError(
        f"{model_path} 下既没有 model.safetensors 也没有 index.json；"
        "如果只有 pytorch_model.bin，请先用 transformers 转换或直接传 state_dict。"
    )


def load_weights(
    model_path: str | Path,
    *,
    dtype: str = "float16",
    num_layers: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """加载 HF Qwen2 目录，返回内部命名的权重字典。

    num_layers 给定时只保留前 N 层（用于小模型快速实验）。
    """
    try:
        from safetensors.torch import load_file
    except ImportError as exc:  # pragma: no cover
        raise ImportError("需要 safetensors：pip install safetensors") from exc

    model_path = Path(model_path)
    torch_dtype = getattr(torch, dtype)

    raw: Dict[str, torch.Tensor] = {}
    for shard in _find_shards(model_path):
        raw.update(load_file(str(shard), device="cpu"))

    return from_state_dict(raw, dtype=torch_dtype, num_layers=num_layers)


def from_state_dict(
    raw: Dict[str, torch.Tensor],
    *,
    dtype: torch.dtype = torch.float16,
    num_layers: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """把 HF 的 state_dict 命名空间转换成内部命名。"""
    out: Dict[str, torch.Tensor] = {}

    def take(name: str) -> Optional[torch.Tensor]:
        t = raw.get(name)
        if t is None:
            return None
        return t.to(dtype).contiguous()

    out["embed_tokens"] = take("model.embed_tokens.weight")
    out["norm"] = take("model.norm.weight")
    lm_head = take("lm_head.weight")
    out["lm_head"] = lm_head if lm_head is not None else out["embed_tokens"]

    layer_ids = sorted(
        {
            int(k.split(".")[2])
            for k in raw
            if k.startswith("model.layers.") and k.count(".") >= 3
        }
    )
    if num_layers is not None:
        layer_ids = layer_ids[:num_layers]

    for i in layer_ids:
        p = f"model.layers.{i}."
        q = take(p + "self_attn.q_proj.weight")
        k = take(p + "self_attn.k_proj.weight")
        v = take(p + "self_attn.v_proj.weight")
        if q is None or k is None or v is None:
            raise KeyError(f"layers.{i} 缺少 q/k/v 权重")
        out[f"layers.{i}.self_attn.qkv"] = torch.cat([q, k, v], dim=0)

        q_b = take(p + "self_attn.q_proj.bias")
        if q_b is not None:
            out[f"layers.{i}.self_attn.qkv_bias"] = torch.cat(
                [q_b, take(p + "self_attn.k_proj.bias"), take(p + "self_attn.v_proj.bias")],
                dim=0,
            )

        out[f"layers.{i}.self_attn.o_proj"] = take(p + "self_attn.o_proj.weight")
        out[f"layers.{i}.mlp.gate_up"] = torch.cat(
            [take(p + "mlp.gate_proj.weight"), take(p + "mlp.up_proj.weight")], dim=0
        )
        out[f"layers.{i}.mlp.down_proj"] = take(p + "mlp.down_proj.weight")
        out[f"layers.{i}.input_layernorm"] = take(p + "input_layernorm.weight")
        out[f"layers.{i}.post_attention_layernorm"] = take(
            p + "post_attention_layernorm.weight"
        )

    expected = {"embed_tokens", "norm", "lm_head"}
    missing = [k for k in expected if k not in out or out[k] is None]
    if missing:
        raise KeyError(f"缺少必要权重: {missing}")
    return out

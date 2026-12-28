"""W4A16 group-wise 权重量化（Phase 5）。

格式（对称量化，zero-point 固定 0）
------------------------------------
权重矩阵 [out_features, in_features]，沿 **in_features（K 维）** 按
`group_size` 分组，每组一个 fp16 scale：

    scale[g] = max(|w[:, g*gs : (g+1)*gs]|) / 7
    q        = clamp(round(w / scale), -8, 7)          # int4，范围 [-8, 7]
    打包：每 8 个 int4 沿 K 维连续塞进 1 个 int32

张量布局
--------
    qweight  [out_features, in_features // 8]   int32
    scales   [out_features, in_features // gs]  fp16
    （qzeros 恒为 0，不存 —— 这是对称量化相对 GPTQ/AWQ 半对称格式省掉的一栏）

反量化在 GEMM 的 K 维里做（见 w4a16_linear），**不能**先把权重还原成 fp16 再
`tl.dot` —— 那样权重又被放大 4 倍写回显存，显存带宽收益全丢。
"""

from __future__ import annotations

import torch


def quantize_w4a16(weight: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """把 fp16 权重 [out, in] 量化成 (qweight int32, scales fp16)。

    要求 in_features 能被 8（打包）和 group_size 整除。
    """
    out_features, in_features = weight.shape
    assert in_features % 8 == 0, f"in_features {in_features} 必须能被 8 整除（int4 打包）"
    assert in_features % group_size == 0, (
        f"in_features {in_features} 必须能被 group_size {group_size} 整除"
    )

    n_groups = in_features // group_size
    w = weight.detach().float().view(out_features, n_groups, group_size)

    # 每组一个 scale：max(|w|) / 7（对称量化到 [-8, 7]）
    scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.clamp(torch.round(w / scale), -8, 7).to(torch.int8).view(out_features, in_features)

    # 打包：沿 K 维连续 8 个 int4 -> 1 个 int32（低 4 位存第一个）
    q_i32 = q.to(torch.int32) & 0xF                       # 负数用补码低 4 位表示（-1 -> 0xF）
    q_i32 = q_i32.view(out_features, in_features // 8, 8)
    packed = torch.zeros(out_features, in_features // 8, dtype=torch.int32, device=weight.device)
    for j in range(8):
        packed |= q_i32[:, :, j] << (4 * j)

    return packed.contiguous(), scale.squeeze(-1).to(torch.float16).contiguous()


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """把 int32 里的 int4 解包回 [-8, 7] 的 int（与 quantize_w4a16 的打包顺序一致）。"""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=packed.device)
    # [out, n_packed, 8]
    vals = (packed.unsqueeze(-1) >> shifts) & 0xF
    # 符号扩展：4 位有符号数，>= 8 表示负数
    vals = torch.where(vals >= 8, vals - 16, vals)
    out_features = packed.shape[0]
    return vals.reshape(out_features, -1).to(torch.int8)


def dequantize_w4a16(packed: torch.Tensor, scale: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """反量化回 fp16（**仅用于测试与精度评估**；推理必须走 w4a16_linear）。"""
    q = unpack_int4(packed).float()                                # [out, in]
    out_features, in_features = q.shape
    n_groups = in_features // group_size
    s = scale.float().view(out_features, n_groups, 1)
    return (q.view(out_features, n_groups, group_size) * s).view(out_features, in_features).to(torch.float16)

"""GPTQ 逐列误差补偿量化（Frantar et al., ICLR 2023）。

与 `w4a16.quantize_w4a16`（naive RTN）的区别
------------------------------------------
RTN 对每列独立取整，误差在列间互不相干；GPTQ 利用二阶信息（Hessian
H = 2 Σ x xᵀ）在量化第 j 列后，把该列的量化误差按 Hessian 逆补偿到**尚未
量化的后续列**上，使得整层的加权输出误差（而非权重本身误差）最小。

核心公式（论文 Algorithm 1，按 blocksize 分块、逐列推进）：
    q_j   = clamp(round(w_j / s_j), -8, 7)         # s_j：j 所在 group 的 scale
    err_j = (w_j - q_j * s_j) / Hinv_chol[j, j]
    W[:, j+1:] -= err_j · Hinv_chol[j, j+1:]ᵀ
其中 Hinv_chol 是 H⁻¹ 的 Cholesky 上三角因子（论文里的 H⁻¹/2 上三角）。

group 语义：scale 按「列 j 属于哪个 group」取，但补偿可以跨 group 边界推进
（列的更新写的是权重本身，与 scale 无关）——这是标准 GPTQ 实现的行为。

输出格式与 `quantize_w4a16` 完全一致（qweight int32 低 4 位是第 1 个
nibble、scales fp16），所以现有 `w4a16_linear` / `quant_loader` 无需改动。
"""

from __future__ import annotations

import torch

def _pack_int4(q: torch.Tensor) -> torch.Tensor:
    """把 [-8, 7] 的 int 矩阵 [out, in] 打包成 int32 [out, in//8]（低 4 位是第 1 个）。

    与 `w4a16.quantize_w4a16` 内的打包逻辑一致，抽出独立函数供 GPTQ 复用。
    """
    out_features, in_features = q.shape
    q_i32 = q.to(torch.int32) & 0xF               # 负数取补码低 4 位（-1 -> 0xF）
    q_i32 = q_i32.view(out_features, in_features // 8, 8)
    packed = torch.zeros(out_features, in_features // 8, dtype=torch.int32, device=q.device)
    for j in range(8):
        packed |= q_i32[:, :, j] << (4 * j)
    return packed.contiguous()


def _hinv_chol_upper(hessian: torch.Tensor, damp: float) -> torch.Tensor:
    """Hessian → H⁻¹ 的 Cholesky 上三角因子。

    步骤：dampening（H += mean(diag(H))·damp·I）→ Cholesky 分解 H = L Lᵀ →
    求 H⁻¹（通过三角求解）→ 再对 H⁻¹ 做 Cholesky 得上三角 U（H⁻¹ = Uᵀ U）。
    返回 U，GPTQ 更新用的是它的行：err · U[j, j+1:]ᵀ。

    精度：优先 fp32（GPU 上快一个数量级）；Cholesky 报非正定（病态 Hessian）时
    退到 fp64 重试。注意 3080Ti 的 fp64 吞吐只有 fp32 的 1/64，所以只在必要时用。
    """
    def _factor(dtype: torch.dtype) -> torch.Tensor:
        h = hessian.to(dtype)
        d = torch.diagonal(h).mean().clamp(min=1e-8)
        h = h + d * damp * torch.eye(h.shape[0], dtype=dtype, device=h.device)
        # 对称化，防数值误差让 Cholesky 失败
        h = (h + h.T) / 2
        # H = L Lᵀ → H⁻¹ = L⁻ᵀ L⁻¹，先解 L X = I 得 X = L⁻¹
        L = torch.linalg.cholesky(h)
        eye = torch.eye(h.shape[0], dtype=dtype, device=h.device)
        L_inv = torch.linalg.solve_triangular(L, eye, upper=False, left=True)
        hinv = L_inv.T @ L_inv
        hinv = (hinv + hinv.T) / 2
        # H⁻¹ = Uᵀ U（U 上三角）；torch.linalg.cholesky 返回下三角，转置即得
        return torch.linalg.cholesky(hinv).T.contiguous()

    try:
        return _factor(torch.float32).float()
    except RuntimeError:
        return _factor(torch.float64).float()


@torch.no_grad()
def gptq_quantize(
    weight_fp32: torch.Tensor,
    hessian_fp32: torch.Tensor,
    group_size: int = 128,
    damp: float = 0.01,
    blocksize: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPTQ 量化一个线性层。

    参数
    ----
    weight_fp32: [out, in] fp32 权重
    hessian_fp32: [in, in] fp32 Hessian（= Σ 2·x·xᵀ 的累加，见校准脚本）
    group_size: 沿 in 维分组，每组一个 scale（同 RTN：max|w|/7）
    damp: Hessian dampening 系数（论文默认 1%）
    blocksize: 逐块推进的块大小（论文 Algorithm 1 的 blocksize），
        影响误差补偿的即时性；补偿公式保证与 blocksize=1 数学等价。

    返回
    ----
    (qweight int32 [out, in//8], scales fp16 [out, in//group_size])，
    格式与 `quantize_w4a16` 完全一致。
    """
    out_features, in_features = weight_fp32.shape
    assert in_features % 8 == 0, f"in_features {in_features} 必须能被 8 整除"
    assert in_features % group_size == 0, f"in_features {in_features} 必须被 group_size {group_size} 整除"
    assert hessian_fp32.shape == (in_features, in_features)

    w = weight_fp32.detach().float().clone()
    device = w.device
    n_groups = in_features // group_size

    # 每组的 scale 一次性算好（与 RTN 同口径：max|w|/7），量化时按列所在 group 取
    w_groups = weight_fp32.detach().float().view(out_features, n_groups, group_size)
    scales = (w_groups.abs().amax(dim=-1) / 7.0).clamp(min=1e-8)   # [out, n_groups]
    scales_flat = scales.repeat_interleave(group_size, dim=1)      # [out, in]，列 → scale

    U = _hinv_chol_upper(hessian_fp32, damp)                       # [in, in] 上三角

    q_all = torch.zeros(out_features, in_features, dtype=torch.int8, device=device)

    # 论文 Algorithm 1 的分块推进：
    #   块内逐列 → 量化后把误差按 U[j, :] 摊到「同块剩余列」（rank-1 精确更新）
    #   块结束 → 用一次 GEMM 把整块的累积误差摊到「块外所有剩余列」
    # 两种写法的数学结果完全等价（逐列全量更新只是把块外那部分也逐列做了），
    # 但块外更新合并成矩阵乘后 GPU 上快两个数量级（8960 次小 kernel → 70 次 GEMM）。
    for b0 in range(0, in_features, blocksize):
        b1 = min(b0 + blocksize, in_features)
        errs = torch.zeros(out_features, b1 - b0, dtype=w.dtype, device=device)
        for j in range(b0, b1):
            s = scales_flat[:, j]                                  # [out]
            q = torch.clamp(torch.round(w[:, j] / s), -8, 7)
            q_all[:, j] = q.to(torch.int8)
            err = (w[:, j] - q * s) / U[j, j]                      # [out]
            errs[:, j - b0] = err
            if j + 1 < b1:
                w[:, j + 1:b1] -= err[:, None] * U[j, j + 1:b1][None, :]
        if b1 < in_features:
            # 块内所有列的误差一次性补偿到块外（含跨 group 边界）
            w[:, b1:] -= errs @ U[b0:b1, b1:]

    packed = _pack_int4(q_all)
    return packed, scales.to(torch.float16).contiguous()

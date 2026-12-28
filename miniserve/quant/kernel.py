"""W4A16 反量化 GEMM（Phase 5）：把 int4 解包融进 GEMM 的 K 维。

关键设计
--------
- **不预先反量化成 fp16 权重**：那样等于把权重放大 4 倍写回显存，
  「权重从 2B 降到 0.5B」的显存带宽收益全丢。正确做法是 kernel 内边读 int32 边解包。
- Triton 的 `tl.dot` 要求输入 fp16/bf16，所以流程是：
      int32 → 解包 int4 → 乘 scale(fp32) → 转 fp16 → tl.dot
  省的是 **显存带宽**（HBM→SM 的搬运量），不是 SM 内的计算精度。
- `BLOCK_K` 必须是 `group_size` 的整数倍，否则跨组会取错 scale。
- 解包符号扩展：`v = (w >> (4*i)) & 0xF;  v = where(v >= 8, v - 16, v)`。

调用方式
--------
`w4a16_linear(x, qweight, scales, group_size)` 自动选择 Triton 或 torch 回退。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .w4a16 import dequantize_w4a16

TRITON_AVAILABLE = False
try:  # pragma: no cover
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # noqa: BLE001
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


_TRITON_ON = True


def set_triton(enabled: bool) -> None:
    global _TRITON_ON
    _TRITON_ON = bool(enabled)


if TRITON_AVAILABLE:

    @triton.jit
    def _w4a16_gemm_kernel(
        X, QW, SCALES, OUT,
        M, N, K,
        stride_xm, stride_xk,
        stride_qwn, stride_qwk,
        stride_sn, stride_sg,
        stride_om, stride_on,
        group_size,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            k = k0 + rk
            k_mask = k < K
            # X 是 fp16：[M, K]
            x = tl.load(X + rm[:, None] * stride_xm + k[None, :] * stride_xk,
                        mask=(rm[:, None] < M) & k_mask[None, :], other=0.0).to(tl.float16)

            # QW 是 int32：[N, K//8]，一个 int32 装 8 个 int4
            # 取 k 对应的 int32 索引 = k // 8，组内偏移 = k % 8
            k32 = k // 8
            shift = ((k % 8) * 4).to(tl.int32)
            # 每个 (n, k) 组合读一个 int32，再右移取出那 4 位
            qw = tl.load(QW + rn[:, None] * stride_qwn + k32[None, :] * stride_qwk,
                         mask=(rn[:, None] < N) & k_mask[None, :], other=0)
            v = (qw >> shift[None, :]) & 0xF
            v = tl.where(v >= 8, v - 16, v).to(tl.float32)

            # scale 按 group 索引：[N, K//GROUP_SIZE]
            g = k // GROUP_SIZE
            s = tl.load(SCALES + rn[:, None] * stride_sn + g[None, :] * stride_sg,
                        mask=(rn[:, None] < N) & k_mask[None, :], other=0.0).to(tl.float32)
            w = (v * s).to(tl.float16)

            acc += tl.dot(x, tl.trans(w))

        out_mask = (rm[:, None] < M) & (rn[None, :] < N)
        tl.store(OUT + rm[:, None] * stride_om + rn[None, :] * stride_on,
                 acc.to(OUT.dtype.element_ty), mask=out_mask)


def w4a16_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    *,
    bias: torch.Tensor | None = None,
    use_triton: bool | None = None,
) -> torch.Tensor:
    """y = x @ dequant(qweight, scales)^T。x: [*, K]；qweight: [N, K//8] int32。"""
    orig_shape = x.shape
    k = orig_shape[-1]
    x2 = x.reshape(-1, k).contiguous()
    m = x2.shape[0]
    n = qweight.shape[0]

    use = TRITON_AVAILABLE and x.is_cuda and (_TRITON_ON if use_triton is None else use_triton)
    if use and k % 8 == 0 and (k % group_size == 0):
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        BLOCK_M, BLOCK_N, BLOCK_K = 16, 16, 32
        grid = (triton.cdiv(m, BLOCK_M), triton.cdiv(n, BLOCK_N))
        _w4a16_gemm_kernel[grid](
            x2, qweight, scales, out,
            m, n, k,
            x2.stride(0), x2.stride(1),
            qweight.stride(0), qweight.stride(1),
            scales.stride(0), scales.stride(1),
            out.stride(0), out.stride(1),
            group_size,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            GROUP_SIZE=group_size,
        )
        y = out
    else:
        # torch 回退：先反量化再普通 GEMM
        w = dequantize_w4a16(qweight, scales, group_size)
        y = F.linear(x2.to(w.dtype), w)
    if bias is not None:
        y = y + bias
    return y.reshape(*orig_shape[:-1], n)

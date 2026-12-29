"""W4A16 反量化 GEMM（Phase 5 / Phase 8.5）：把 int4 解包融进 GEMM 的 K 维。

关键设计
--------
- **不预先反量化成 fp16 权重**：那样等于把权重放大 4 倍写回显存，
  「权重从 2B 降到 0.5B」的显存带宽收益全丢。正确做法是 kernel 内边读 int32 边解包。
- Triton 的 `tl.dot` 要求输入 fp16/bf16，所以流程是：
      int32 → 解包 int4 → 乘 scale(fp32) → 转 fp16 → tl.dot
  省的是 **显存带宽**（HBM→SM 的搬运量），不是 SM 内的计算精度。
- `BLOCK_K` 必须是 `group_size` 的约数，保证每个 k-tile 落在一个 scale group 内
  （这样 scale 只需按 N 取一个向量，而不是每个 (n, k) 元素各取一个）。
- 解包符号扩展：`v = (w >> (4*i)) & 0xF;  v = where(v >= 8, v - 16, v)`。

Kernel v2（Phase 8.5）相对 v1 的三处改动
----------------------------------------
v1 是「按 k 元素取 int32」（每个 int32 被重复读 8 次、每次还要带 mask 的 gather）
+ 按元素 gather scale + 固定 16×16×32 tile。v2：
1. **按 int32 读取 + `tl.interleave` 树解包**：`qw` tile 形状 [BLOCK_N, BLOCK_K//8]，
   每个 int32 只读一次；然后对 8 个 nibble 用 `((qw << s) >> 28)` 做算术右移符号扩展
   （`int32 >>` 是算术移位，负数自动补 1），再 3 层 `tl.interleave` 把
   「8 个 [BN, BK/8] 交错」拼成 [BN, BK]。**不要用 3D reshape**：实测 reshape 版
   （`qw[:, :, None] >> shift`）比 interleave 慢 2.4×（gate_up M=8：98µs vs 41µs），
   因为 3D 张量会打散 tl.dot 期望的连续布局。
2. **按 group 取 scale**：`BLOCK_K` 整除 `GROUP_SIZE` 时一个 k-tile 只属于一个 group，
   scale 退化成 `[BLOCK_N]` 的一维向量（每步一次小 load），不再逐元素查表。
3. **tile 按 M 选型 + 融 bias**：`bias` 直接融进 epilogue（省每个 qkv 层一次加法 kernel）。
   tile 选型来自 3080Ti 上的实测 sweep（gate_up 17920×1536）：
     M≤32  → (16, 128, 128) 或 (16, 64, 128)
     M=64  → (64, 64, 64)
     M≥128 → (64, 64, 64)
   实测（v2 interleave，gate_up 形状）：M=1 35µs vs fp16 cuBLAS 70µs（2.0×）；
   M=8 37µs vs 84µs（2.3×）；M=32 50µs vs 104µs（2.1×）；M≥128 时两者接近
   （prefill 是 compute-bound，fp16 的 tensor core 效率略胜）。

调用方式
--------
`w4a16_linear(x, qweight, scales, group_size)` 自动选择 Triton 或 torch 回退。
"""

from __future__ import annotations

from typing import Optional, Tuple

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

# 微基准/调优用：设置 (BLOCK_M, BLOCK_N, BLOCK_K[, num_warps[, num_stages]]) 覆盖自动选型
_TILE_OVERRIDE: Optional[Tuple[int, ...]] = None


def set_triton(enabled: bool) -> None:
    global _TRITON_ON
    _TRITON_ON = bool(enabled)


if TRITON_AVAILABLE:

    @triton.jit
    def _w4a16_gemm_kernel(
        X, QW, SCALES, BIAS, OUT,
        M, N, K,
        stride_xm, stride_xk,
        stride_qwn, stride_qwk,
        stride_sn, stride_sg,
        stride_om, stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        rk8 = tl.arange(0, BLOCK_K // 8)          # 每个 int32 覆盖 8 个 int4

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        # BLOCK_K 整除 GROUP_SIZE（调用方保证）→ 每个 k-tile 只在一个 group 内
        for k0 in range(0, K, BLOCK_K):
            # ---- X tile：fp16 [BLOCK_M, BLOCK_K] ----
            x = tl.load(
                X + rm[:, None] * stride_xm + (k0 + rk)[None, :] * stride_xk,
                mask=rm[:, None] < M, other=0.0,
            ).to(tl.float16)

            # ---- 权重：按 int32 读 [BLOCK_N, BLOCK_K//8]，每个 int32 只读一次 ----
            qw = tl.load(
                QW + rn[:, None] * stride_qwn + (k0 // 8 + rk8)[None, :] * stride_qwk,
                mask=rn[:, None] < N, other=0,
            )                                              # int32 [BN, BK/8]
            # 8 个 nibble 各自算术右移做符号扩展（int32 >> 是算术移位：负数高位补 1）。
            # 左移 s 位把目标 nibble 移到最高位，再 >> 28 落到 [-8, 7]。
            v0 = ((qw << 28) >> 28).to(tl.float16)
            v1 = ((qw << 24) >> 28).to(tl.float16)
            v2 = ((qw << 20) >> 28).to(tl.float16)
            v3 = ((qw << 16) >> 28).to(tl.float16)
            v4 = ((qw << 12) >> 28).to(tl.float16)
            v5 = ((qw << 8) >> 28).to(tl.float16)
            v6 = ((qw << 4) >> 28).to(tl.float16)
            v7 = (qw >> 28).to(tl.float16)
            # 3 层 interleave 把 8 个 [BN, BK/8] 交错成 [BN, BK]（nibble 顺序 0..7）
            a = tl.interleave(tl.interleave(v0, v4), tl.interleave(v2, v6))
            b = tl.interleave(tl.interleave(v1, v5), tl.interleave(v3, v7))
            v = tl.interleave(a, b)                        # fp16 [BN, BK]

            # ---- scale：同 group → 只需一维 [BLOCK_N] ----
            s = tl.load(
                SCALES + rn * stride_sn + (k0 // GROUP_SIZE) * stride_sg,
                mask=rn < N, other=0.0,
            ).to(tl.float16)
            w = v * s[:, None]

            acc += tl.dot(x, tl.trans(w))

        if HAS_BIAS:
            b = tl.load(BIAS + rn, mask=rn < N, other=0.0).to(tl.float32)
            acc += b[None, :]

        out_mask = (rm[:, None] < M) & (rn[None, :] < N)
        tl.store(
            OUT + rm[:, None] * stride_om + rn[None, :] * stride_on,
            acc.to(OUT.dtype.element_ty), mask=out_mask,
        )


def _pick_tile(m: int, k: int, group_size: int) -> Optional[Tuple[int, int, int, int, int]]:
    """选 (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)。

    数值来自 3080Ti 上的实测 sweep（gate_up / qkv / o_proj / down_proj × M=1..512）：
    - BLOCK_K 必须同时整除 K 与 group_size（scale 才能按 group 取向量）；
      K=1536 与 8960 都能被 128 整除，group_size=128 时优先 128。
    - BLOCK_N 按 N 是否够大切：小 N 时 N 方向 tile 数太少，用窄一点的 BLOCK_N
      保证 grid 铺满 SM（例如 down_proj 的 N=1536）。
    """
    if _TILE_OVERRIDE is not None:
        t = tuple(_TILE_OVERRIDE)
        if len(t) == 3:
            return (t[0], t[1], t[2], 4, 2)
        return (t[0], t[1], t[2], t[3], t[4] if len(t) > 4 else 2)

    if k % 128 == 0 and group_size % 128 == 0:
        bk = 128
    elif k % 64 == 0 and group_size % 64 == 0:
        bk = 64
    elif k % 32 == 0 and group_size % 32 == 0:
        bk = 32
    else:
        return None                                   # 不满足整除 → 走 torch 回退
    if m <= 16:
        return (16, 64, bk, 4, 2)
    if m <= 32:
        return (32, 64, bk, 4, 2)
    return (64, 64, 64 if bk == 128 else bk, 4, 2)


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
    tile = _pick_tile(m, k, group_size) if use else None
    if tile is not None:
        BM, BN, BK, num_warps, num_stages = tile
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        has_bias = bias is not None
        bias_arg = bias if has_bias else scales            # 占位指针（HAS_BIAS=False 时不读）
        grid = (triton.cdiv(m, BM), triton.cdiv(n, BN))
        _w4a16_gemm_kernel[grid](
            x2, qweight, scales, bias_arg, out,
            m, n, k,
            x2.stride(0), x2.stride(1),
            qweight.stride(0), qweight.stride(1),
            scales.stride(0), scales.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            GROUP_SIZE=group_size, HAS_BIAS=has_bias,
            num_warps=num_warps, num_stages=num_stages,
        )
        return out.reshape(*orig_shape[:-1], n)

    # torch 回退：先反量化再普通 GEMM
    w = dequantize_w4a16(qweight, scales, group_size)
    y = F.linear(x2.to(w.dtype), w)
    if bias is not None:
        y = y + bias
    return y.reshape(*orig_shape[:-1], n)

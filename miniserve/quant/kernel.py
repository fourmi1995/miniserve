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
- 解包符号扩展（v2 的写法）：`((qw << s) >> 28)` —— int32 的 `>>` 是算术移位，
  负数高位自动补 1，一次移位就落到 `[-8, 7]`，不需要 `where(v >= 8, v - 16, v)`。

Kernel v2/v3（Phase 8.5）相对 v1 的改动
--------------------------------------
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
   tile 选型来自 3080Ti 上 **用 CUDA Graph 捕获计时**的 sweep（4 个真实层形状 × M=1..512）；
   关键结论是 **BLOCK_N 要窄（32）**：decode 时 grid 的 N 方向 tile 数是唯一能把 80 个 SM
   铺满的维度，BLOCK_N=128 时 o_proj/down_proj 只有 12 个 CTA，带宽跑不到一半。
     M≤16   → (16, 32, 128, warps=4, stages=3)
     16<M≤128 → (32, 32, 128, 4, 3)
     M>128  → (32, 32, 128, 4, 2)
4. **v3：scale 乘在累加器侧**（`acc += dot(x, v^T) * s`），比「先把 [BN,BK] 权重乘 scale
   再 dot」每步少 4K 次 fp16 乘：down_proj（K=8960，70 个 k-step）快 12~31%，
   gate_up/qkv/o_proj 基本不变。

实测（纯 GPU 时间，CUDA Graph 计时，含 fp16 cuBLAS 对照）：
   gate_up M=1 32µs vs 68µs（**2.10×**）、M=8 32 vs 82（**2.58×**）、M=32 46 vs 97（2.09×）
   qkv     M=1 9.5µs vs 20µs（**2.11×**）；o_proj M=8 0.98×、down_proj M=8 1.29×
   即「N 大的层（gate_up）w4a16 稳赢 2.1~2.6×，N 小的层基本打平」，M≥128 的 prefill 是
   compute-bound，fp16 tensor core 略胜（0.88~0.95×）。

**探针结论（瓶颈不在解包）**：同一 tiling 下只读权重 18.3µs（774 GB/s，峰值 912 的 85%），
加 8 次移位 + 3 层 interleave 只多 1.8µs，而完整 GEMM 要 31.9µs —— 多出来的 12µs 花在
`tl.trans` + mma 的 shared-memory 重排上。想再往上贴带宽要换 int4 tensor core
（`mma.sync...s4`）或 cutlass，Triton 的 `tl.dot` 只支持到 int8，做不到。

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

            # ---- scale：同 group → 只需一维 [BLOCK_N]；乘在**累加器侧** ----
            # 实测（gate_up/down_proj）：「先把 [BN, BK] 权重乘 scale 再 dot」比
            # 「dot 完再给 [BM, BN] 累加器乘 scale」慢 10~30%（down_proj K=8960 时最明显，
            # 每步少 4K 次 fp16 乘）。数学等价，只差浮点结合顺序。
            s = tl.load(
                SCALES + rn * stride_sn + (k0 // GROUP_SIZE) * stride_sg,
                mask=rn < N, other=0.0,
            ).to(tl.float32)

            acc += tl.dot(x, tl.trans(v)) * s[None, :]

        if HAS_BIAS:
            b = tl.load(BIAS + rn, mask=rn < N, other=0.0).to(tl.float32)
            acc += b[None, :]

        out_mask = (rm[:, None] < M) & (rn[None, :] < N)
        tl.store(
            OUT + rm[:, None] * stride_om + rn[None, :] * stride_on,
            acc.to(OUT.dtype.element_ty), mask=out_mask,
        )

    @triton.jit
    def _w8a16_gemm_kernel(
        X, W8, SCALES, BIAS, OUT,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_sn,
        stride_om, stride_on,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """int8 per-row 量化 GEMM：y = x @ (W8 * s_col)^T（s 按输出行 = 列方向）。

        `lm_head` 用：weight [vocab, hidden] int8（per-row scale），decode 时 M=1 是 GEMV。
        与 w4a16 不同，这里不按 group 切 scale —— per-row 的 int8（7 bit 幅度）
        对 lm_head 的 ppl 影响足够小（见 docs/roadmap.md O2 的口径），且 K 维一次读完。
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            x = tl.load(
                X + rm[:, None] * stride_xm + (k0 + rk)[None, :] * stride_xk,
                mask=rm[:, None] < M, other=0.0,
            ).to(tl.float32)
            w = tl.load(
                W8 + rn[:, None] * stride_wn + (k0 + rk)[None, :] * stride_wk,
                mask=rn[:, None] < N, other=0,
            ).to(tl.float32)
            acc += tl.dot(x.to(tl.float16), tl.trans(w.to(tl.float16)), out_dtype=tl.float32)
        s = tl.load(SCALES + rn, mask=rn < N, other=0.0).to(tl.float32)
        acc *= s[None, :]
        if HAS_BIAS:
            b = tl.load(BIAS + rn, mask=rn < N, other=0.0).to(tl.float32)
            acc += b[None, :]
        out_mask = (rm[:, None] < M) & (rn[None, :] < N)
        tl.store(
            OUT + rm[:, None] * stride_om + rn[None, :] * stride_on,
            acc.to(OUT.dtype.element_ty), mask=out_mask,
        )


def w8a16_linear(
    x: torch.Tensor,
    w8: torch.Tensor,
    scales: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    use_triton: bool | None = None,
) -> torch.Tensor:
    """y = x @ (w8 * scale)^T。x: [*, K]；w8: [N, K] int8 per-row scale。"""
    orig_shape = x.shape
    k = orig_shape[-1]
    x2 = x.reshape(-1, k).contiguous()
    m = x2.shape[0]
    n = w8.shape[0]

    use = TRITON_AVAILABLE and x.is_cuda and (_TRITON_ON if use_triton is None else use_triton)
    if use and k % 128 == 0:
        # 形状与 3080Ti 微基准对齐：lm_head decode（m=1, n=152064, k=1536）
        # 实测 BN=64/128、BK=128、num_stages=3/4 比 BN=32/BK=32/stages=2 快 ~1.5×
        # （原 32/32/2 是 0.87ms，fp16 cuBLAS 是 0.55ms）。tk 的 `w8` 是 int8，
        # 相同字节带宽下 int8 应比 fp16 更快，所以 tile 要铺满 SM + 大 BK。
        BM = 16 if m <= 16 else 32
        BN, BK = 64, 128
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        has_bias = bias is not None
        bias_arg = bias if has_bias else scales
        grid = (triton.cdiv(m, BM), triton.cdiv(n, BN))
        _w8a16_gemm_kernel[grid](
            x2, w8, scales, bias_arg, out,
            m, n, k,
            x2.stride(0), x2.stride(1),
            w8.stride(0), w8.stride(1),
            scales.stride(0),
            out.stride(0), out.stride(1),
            HAS_BIAS=has_bias,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            num_warps=4, num_stages=3,
        )
        return out.reshape(*orig_shape[:-1], n)

    w = w8.to(x.dtype) * scales.to(x.dtype).unsqueeze(1)
    y = F.linear(x2, w)
    if bias is not None:
        y = y + bias
    return y.reshape(*orig_shape[:-1], n)


def _pick_tile(m: int, k: int, group_size: int) -> Optional[Tuple[int, int, int, int, int]]:
    """选 (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)。

    数值来自 3080Ti 上的实测 sweep（CUDA Graph 捕获计时，4 个真实层形状 × M=1..512）：
    - BLOCK_K 必须同时整除 K 与 group_size（scale 才能按 group 取向量）；
      K=1536 与 8960 都能被 128 整除，group_size=128 时优先 128。
    - **BLOCK_N 固定 32**：decode 时只有 N 方向能提供足够的并行 tile 铺满 80 个 SM
      （o_proj/down_proj 的 N=1536，BN=128 只有 12 个 CTA，BN=32 有 48 个）。
      gate_up（N=17920）试过 BN=64（CTA 数 280），端到端反而比 BN=32 慢 ~10%
      （`bench_w4a16_kernel.py`：M=8 时 1.88× vs 2.53× fp16），因此统一 32。
    - num_stages=3 在 M≤128 全面最优；M>128 时 2 略好（更大的 M 已经能用 BM 方向
      填满 SM，不需要靠多级流水线掩盖延迟）。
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
        return (16, 32, bk, 4, 3)
    if m <= 128:
        return (32, 32, bk, 4, 3)
    return (32, 32, bk, 4, 2)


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

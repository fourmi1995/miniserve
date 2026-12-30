"""Triton 算子层（Phase 4）：RMSNorm / 融合 SwiGLU / 融合 RoPE / split-KV Flash-Decoding。

设计原则
--------
1. **每个算子都有 torch 回退实现**。没有 Triton（macOS、CPU）时自动走回退，
   这样同一套代码既能在本地跑单测，也能在 3080Ti 上跑真 kernel。
2. 回退实现与 kernel 实现**数值定义完全一致**，单测直接对着回退比。
3. 全局开关 `set_triton(True/False)` 用于**单变量消融**：关掉时全部走 torch。

数值注意（Phase 1 踩过的坑，kernel 里必须遵守）
------------------------------------------------
- Qwen2.5-1.5B 在 fp16 下 q/k 的 absmax 可达 100/300，qk^T 原始分数到 2e4，
  fp16 会溢出成 inf → 整段 NaN。所以 attention 的分数、softmax 的
  累加、以及 Flash-Decoding 的 online softmax 全部在 **fp32** 里做。
- RMSNorm 的方差也必须在 fp32 里累加。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

TRITON_AVAILABLE = False
try:  # pragma: no cover - 取决于运行环境
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # noqa: BLE001
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


_TRITON_ENABLED = True


def set_triton(enabled: bool) -> None:
    """全局开关：False 时所有算子走 torch 回退（消融用）。"""
    global _TRITON_ENABLED
    _TRITON_ENABLED = bool(enabled)


def triton_enabled() -> bool:
    return _TRITON_ENABLED and TRITON_AVAILABLE


def _use(flag: Optional[bool]) -> bool:
    return triton_enabled() if flag is None else (flag and TRITON_AVAILABLE)


def _is_pow2(n: int) -> bool:
    """`tl.arange` 要求长度是 2 的幂；不满足时调用方走 torch 回退。"""
    return n > 0 and (n & (n - 1)) == 0


# ===========================================================================
# RMSNorm（含残差融合）
# ===========================================================================
if TRITON_AVAILABLE:

    @triton.jit
    def _rms_norm_kernel(
        X, R, W, Y, OUT_R,
        eps,
        stride_xr, stride_xc,
        N,
        HAS_R: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N

        x = tl.load(X + row * stride_xr + cols * stride_xc, mask=mask, other=0.0).to(tl.float32)
        if HAS_R:
            r = tl.load(R + row * stride_xr + cols * stride_xc, mask=mask, other=0.0).to(tl.float32)
            x = x + r
            tl.store(OUT_R + row * stride_xr + cols * stride_xc, x.to(Y.dtype.element_ty), mask=mask)

        var = tl.sum(x * x, axis=0) / N
        rrms = tl.rsqrt(var + eps)
        w = tl.load(W + cols * stride_xc, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + row * stride_xr + cols * stride_xc, (x * rrms * w).to(Y.dtype.element_ty), mask=mask)

    def _rms_norm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float,
                         residual: Optional[torch.Tensor] = None):
        n = x.shape[-1]
        # kernel 假设行是连续的（行内 stride == 1）：把任意维输入压成 2D 后按 numel//n 计行数
        shape = x.shape
        x2 = x.contiguous().view(-1, n)
        y2 = torch.empty_like(x2)
        w = weight.contiguous()
        block = triton.next_power_of_2(n)
        if residual is not None:
            r2 = residual.contiguous().view(-1, n)
            out_r2 = torch.empty_like(x2)
            _rms_norm_kernel[(x2.shape[0],)](
                x2, r2, w, y2, out_r2,
                eps,
                x2.stride(0), x2.stride(1),
                n,
                True,
                BLOCK_N=block,
            )
            return y2.view(shape), out_r2.view(shape)
        _rms_norm_kernel[(x2.shape[0],)](
            x2, x2, w, y2, x2,
            eps,
            x2.stride(0), x2.stride(1),
            n,
            False,
            BLOCK_N=block,
        )
        return y2.view(shape)


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: Optional[torch.Tensor] = None,
    use_triton: Optional[bool] = None,
):
    """RMSNorm，可选把残差相加一起融进来。

    residual 不为 None 时返回 (normed, hidden)，其中 hidden = x + residual，
    这样调用方可以省掉一次单独的加法 kernel 与一次显存往返。
    """
    if x.is_cuda and _use(use_triton):
        return _rms_norm_triton(x, weight, eps, residual)

    # ---- torch 回退 ----
    if residual is not None:
        x = x + residual
        hidden = x
    else:
        hidden = None
    dtype = x.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(-1, keepdim=True)
    normed = (weight * (xf * torch.rsqrt(var + eps)).to(dtype))
    return (normed, hidden) if residual is not None else normed


# ===========================================================================
# 融合 SwiGLU：silu(gate) * up
# ===========================================================================
if TRITON_AVAILABLE:

    @triton.jit
    def _silu_mul_kernel(G, U, OUT, n_elem, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U + offs, mask=mask, other=0.0).to(tl.float32)
        y = (g * tl.sigmoid(g)) * u
        tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=mask)

    def _silu_mul_triton(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        # chunk(2, dim=-1) 出来的切片是非连续的（行 stride 是 2 倍），
        # kernel 按连续一维寻址，必须先 contiguous 再算。
        shape = gate.shape
        g = gate.contiguous()
        u = up.contiguous()
        out = torch.empty_like(g)
        n = g.numel()
        block = 1024
        _silu_mul_kernel[(triton.cdiv(n, block),)](g, u, out, n, BLOCK=block)
        return out.view(shape)


def silu_mul(gate: torch.Tensor, up: torch.Tensor, use_triton: Optional[bool] = None) -> torch.Tensor:
    """silu(gate) * up，一个 kernel 完成（省一次中间张量与一次读写）。"""
    if gate.is_cuda and _use(use_triton):
        return _silu_mul_triton(gate, up)
    return F.silu(gate) * up


# ===========================================================================
# 融合 RoPE
# ===========================================================================
if TRITON_AVAILABLE:

    @triton.jit
    def _rope_kernel(
        X, OUT, COS, SIN,
        n_head,
        stride_tok, stride_head, stride_cos,
        HALF: tl.constexpr,
    ):
        # row = token * n_head + head
        row = tl.program_id(0)
        tok = row // n_head
        head = row % n_head
        offs = tl.arange(0, HALF)

        base = tok * stride_tok + head * stride_head
        cbase = tok * stride_cos
        x1 = tl.load(X + base + offs).to(tl.float32)
        x2 = tl.load(X + base + HALF + offs).to(tl.float32)
        c1 = tl.load(COS + cbase + offs).to(tl.float32)
        c2 = tl.load(COS + cbase + HALF + offs).to(tl.float32)
        s1 = tl.load(SIN + cbase + offs).to(tl.float32)
        s2 = tl.load(SIN + cbase + HALF + offs).to(tl.float32)

        # 对应 rotate_half 的 (-x2, x1) 形式：
        #   out[0:half]  = x1 * cos - x2 * sin
        #   out[half:]   = x2 * cos + x1 * sin
        # （RoPE 里 cos[:half] == cos[half:]，这里仍分开取，保持表达式通用）
        o1 = x1 * c1 - x2 * s1
        o2 = x2 * c2 + x1 * s2
        tl.store(OUT + base + offs, o1.to(OUT.dtype.element_ty))
        tl.store(OUT + base + HALF + offs, o2.to(OUT.dtype.element_ty))

    def _rope_triton(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [T, h, hd]；cos/sin: [T, hd] 或 [T, 1, hd]
        # 要求 x 连续：kernel 里按 row = tok*h + head、行内 stride = hd 寻址
        t, h, hd = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        cos2 = cos.reshape(t, hd).contiguous()
        sin2 = sin.reshape(t, hd).contiguous()
        _rope_kernel[(t * h,)](
            x, out, cos2, sin2,
            h,
            x.stride(0),                     # token 维 stride（= h*hd）
            x.stride(1),                     # head 维 stride（= hd）
            cos2.stride(0),
            HALF=hd // 2,
        )
        return out


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    use_triton: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RoPE，作用在 [T, n_head, head_dim] 布局上（forward_packed 用）。

    cos/sin 形状 [T, 1, head_dim] 或 [T, head_dim]；half 旋转公式：
        out[:half] = x1 * cos - x2 * sin
        out[half:] = x2 * cos + x1 * sin
    """
    if q.is_cuda and _use(use_triton):
        return _rope_triton(q, cos, sin), _rope_triton(k, cos, sin)

    def _ref(x):
        d = x.shape[-1] // 2
        x1, x2 = x[..., :d], x[..., d:]
        c1, c2 = cos[..., :d], cos[..., d:]
        s1, s2 = sin[..., :d], sin[..., d:]
        return torch.cat((x1 * c1 - x2 * s1, x2 * c2 + x1 * s2), dim=-1)

    return _ref(q), _ref(k)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


# ===========================================================================
# split-KV Flash-Decoding（decode 阶段最重要的一个 kernel）
# ===========================================================================
if TRITON_AVAILABLE:

    @triton.jit
    def _flash_decode_split_kernel(
        Q, K, V, BT, SL,
        KS, VS,
        PART_ACC, PART_M, PART_L,
        stride_qn, stride_qh,
        stride_kb, stride_ks, stride_kh,
        stride_vb, stride_vs, stride_vh,
        stride_btn, stride_btb,
        stride_pn, stride_ph, stride_ps,
        stride_mn, stride_mh, stride_ms,
        stride_sb, stride_ss, stride_sh,
        n_rep,
        sm_scale,
        blocks_per_split,
        IS_INT8: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        seq = tl.program_id(0)
        head = tl.program_id(1)
        split = tl.program_id(2)

        kv_head = head // n_rep
        seq_len = tl.load(SL + seq)
        n_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE

        start_b = split * blocks_per_split
        end_b = tl.minimum(start_b + blocks_per_split, n_blocks)

        offs_d = tl.arange(0, BLOCK_D)
        offs_t = tl.arange(0, BLOCK_SIZE)

        q = tl.load(Q + seq * stride_qn + head * stride_qh + offs_d).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for bi in range(start_b, end_b):
            blk = tl.load(BT + seq * stride_btn + bi * stride_btb)
            k_base = blk.to(tl.int64) * stride_kb + kv_head * stride_kh
            k = tl.load(
                K + k_base + offs_t[:, None] * stride_ks + offs_d[None, :]
            ).to(tl.float32)
            if IS_INT8:
                # scale 布局 [num_blocks, block_size, n_kv]，与 KV 的 stride 不同
                ks = tl.load(
                    KS + blk.to(tl.int64) * stride_sb + offs_t * stride_ss + kv_head * stride_sh
                ).to(tl.float32)
                k = k * ks[:, None]

            qk = tl.sum(q[None, :] * k, axis=1) * sm_scale

            # 该 block 内超出一个 seq_len 的位置要屏蔽
            valid = (bi * BLOCK_SIZE + offs_t) < seq_len
            qk = tl.where(valid, qk, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            p = tl.exp(qk - m_new)
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)

            v_base = blk.to(tl.int64) * stride_vb + kv_head * stride_vh
            v = tl.load(
                V + v_base + offs_t[:, None] * stride_vs + offs_d[None, :]
            ).to(tl.float32)
            if IS_INT8:
                vs = tl.load(VS + blk.to(tl.int64) * stride_sb + kv_head * stride_sh + offs_t * stride_ss).to(tl.float32)
                v = v * vs[:, None]

            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        # acc 的步长（4 维：N,H,S,D）与 m/l 的步长（3 维：N,H,S）不同，必须分开传
        acc_off = seq * stride_pn + head * stride_ph + split * stride_ps
        ml_off = seq * stride_mn + head * stride_mh + split * stride_ms
        tl.store(PART_M + ml_off, m_i)
        tl.store(PART_L + ml_off, l_i)
        tl.store(PART_ACC + acc_off + offs_d, acc)


def paged_flash_decode(
    q: torch.Tensor,                    # [N, n_head, head_dim]（decode：每条 sequence 一个 token）
    k_cache: torch.Tensor,              # [num_blocks, block_size, n_kv_head, head_dim]
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,         # [N, max_blocks] int32，-1 或越界部分不会读到
    seq_lens: torch.Tensor,             # [N] int32
    *,
    n_rep: int,
    block_size: int,
    sm_scale: float,
    k_scales: Optional[torch.Tensor] = None,   # int8 KV 时 [num_blocks, block_size, n_kv_head]
    v_scales: Optional[torch.Tensor] = None,
    use_triton: Optional[bool] = None,
    max_splits: int = 8,
    split_blocks: int = 4,
    max_blocks: Optional[int] = None,
) -> torch.Tensor:
    """分页 KV 上的 split-KV flash decoding。

    返回 [N, n_head, head_dim]。torch 回退路径走「gather KV + 普通 attention」，
    用于 CPU 单测与无 Triton 环境。

    `max_blocks`：显式指定块表宽度（即 split 数按它算）。CUDA Graph 捕获时必须传：
    默认路径用 `seq_lens.max().item()` 求当前 batch 的最大块数，这是一次 host↔device
    同步，且结果随数据变化，捕获出来的图在 replay 时 grid / blocks_per_split 就固定错了。
    传入后不再读 seq_lens，kernel 内部依然按每条 seq 真实的 seq_len 算 n_blocks 截断。
    """
    n_seq, n_head, head_dim = q.shape
    if n_seq == 0:
        return q

    if q.is_cuda and _use(use_triton):
        if max_blocks is None:
            max_blocks = int(seq_lens.max().item() + block_size - 1) // block_size
        max_blocks = max(1, max_blocks)
        num_splits = max(1, min(max_splits, math.ceil(max_blocks / split_blocks)))
        blocks_per_split = max(1, math.ceil(max_blocks / num_splits))
        num_splits = max(1, math.ceil(max_blocks / blocks_per_split))

        part_acc = torch.zeros(
            (n_seq, n_head, num_splits, head_dim), dtype=torch.float32, device=q.device
        )
        part_m = torch.full(
            (n_seq, n_head, num_splits), float("-inf"), dtype=torch.float32, device=q.device
        )
        part_l = torch.zeros((n_seq, n_head, num_splits), dtype=torch.float32, device=q.device)

        # 注意：part_acc / part_m / part_l 虽然 kernel 会整块覆盖写，但合并阶段的
        # torch 算子读的也是这份新张量。CUDA Graph 捕获时显存池会把「生命周期结束
        # 的临时张量」地址复用给后续算子，replay 时后续算子也会把同一地址覆写 ——
        # 所以不能在 replay 里复用任何捕获前持久化的中间量；part_* 每步新分配，
        # 由 graph 的 memory pool 自动处理。
        is_int8 = k_scales is not None
        ks = k_scales if is_int8 else k_cache
        vs = v_scales if is_int8 else v_cache
        if is_int8:
            # scale 布局 [num_blocks, block_size, n_kv_head]，与 KV 的 stride 不同，必须单独传
            assert k_scales.shape[0] == k_cache.shape[0] and k_scales.shape[1] == k_cache.shape[1] \
                and k_scales.shape[2] == k_cache.shape[2], \
                "k_scales 形状应为 [num_blocks, block_size, n_kv_head]"
            s_sb, s_ss, s_sh = k_scales.stride(0), k_scales.stride(1), k_scales.stride(2)
        else:
            s_sb = s_ss = s_sh = 0
        # 已经是 int32 + 连续时 no-op（CUDA Graph 里的静态 buffer 就是这种）；
        # 非连续才真的拷一份，避免每层重复转换
        bt = block_tables if (block_tables.dtype == torch.int32 and block_tables.is_contiguous()) \
            else block_tables.to(torch.int32).contiguous()
        sl = seq_lens if (seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()) \
            else seq_lens.to(torch.int32).contiguous()

        _flash_decode_split_kernel[(n_seq, n_head, num_splits)](
            q.contiguous(), k_cache, v_cache, bt, sl,
            ks, vs,
            part_acc, part_m, part_l,
            q.stride(0), q.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            bt.stride(0), bt.stride(1),
            part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
            part_m.stride(0), part_m.stride(1), part_m.stride(2),
            s_sb, s_ss, s_sh,
            n_rep,
            sm_scale,
            blocks_per_split,
            IS_INT8=is_int8,
            BLOCK_SIZE=block_size,
            BLOCK_D=head_dim,
        )

        # 第二段：合并各 split（online softmax 的第二次归约）
        m_max = part_m.max(dim=-1, keepdim=True).values              # [N, H, 1]
        finite = torch.isfinite(m_max)
        w = torch.exp(part_m - m_max)
        w = torch.where(finite, w, torch.zeros_like(w))              # 全空的安全处理
        acc = (part_acc * w[..., None]).sum(dim=-2)
        denom = (part_l * w).sum(dim=-1, keepdim=True).clamp(min=1e-20)
        return (acc / denom).to(q.dtype)

    # ---- torch 回退：gather 出每条 sequence 的 KV，再走普通 attention ----
    outs = []
    for i in range(n_seq):
        bt_i = block_tables[i].tolist()
        n_blocks = (int(seq_lens[i]) + block_size - 1) // block_size
        blocks = bt_i[:n_blocks]
        k_i = k_cache[blocks].reshape(-1, k_cache.shape[2], k_cache.shape[3])
        v_i = v_cache[blocks].reshape(-1, v_cache.shape[2], v_cache.shape[3])
        k_i = k_i[: int(seq_lens[i])]
        v_i = v_i[: int(seq_lens[i])]
        if k_scales is not None:
            ks_i = k_scales[blocks].reshape(-1, k_scales.shape[2])[: int(seq_lens[i])]
            vs_i = v_scales[blocks].reshape(-1, v_scales.shape[2])[: int(seq_lens[i])]
            k_i = (k_i.float() * ks_i[:, :, None]).to(q.dtype)
            v_i = (v_i.float() * vs_i[:, :, None]).to(q.dtype)
        # [seq, n_kv, d] -> [n_head, seq, d]
        k_i = k_i.transpose(0, 1)
        v_i = v_i.transpose(0, 1)
        if n_rep > 1:
            k_i = k_i[:, None].expand(-1, n_rep, -1, -1).reshape(-1, k_i.shape[-2], k_i.shape[-1])
            v_i = v_i[:, None].expand(-1, n_rep, -1, -1).reshape(-1, v_i.shape[-2], v_i.shape[-1])
        # 与 kernel 语义对齐：分数、softmax、累加全在 fp32（kernel 内也是 fp32）
        q_i = q[i].float().unsqueeze(1)                       # [n_head, 1, hd]
        scores = torch.matmul(q_i, k_i.float().transpose(1, 2)) * sm_scale   # [n_head, 1, seq]
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(probs, v_i.float()).squeeze(1).to(q.dtype))  # [n_head, hd]
    return torch.stack(outs, dim=0)


# ===========================================================================
# 变长（varlen）分页 attention：prefill / chunked-prefill 用
# ===========================================================================
# 与 paged_flash_decode 的分工：
#   - decode（每条 seq 本 step 只有 1 个 token）→ paged_flash_decode，
#     它的并行维度是 KV block（split-KV），因为只有 1 个 query，算力必须靠切 KV 才能用满。
#   - prefill（每条 seq 本 step 有多个 token）→ 本 kernel，
#     并行维度是 query token（天然足够多），每个 program 负责 (1 个 token, 1 个 head)，
#     沿 causal 范围内自己的 KV block 走 online softmax。
#
# 为什么需要它：原来的 prefill attention 是「按 sequence 的 Python 循环」——
#   N 条 seq × 28 层 → N*28 次 materialize(gather 拷贝) + N*28 次 torch matmul，
#   launch 次数与显存往返都随并发线性涨，这是 HTTP 32 并发 TTFT 2766ms 的主因。
#   本 kernel 把整个 packed batch 的 attention 压成 28 次 launch，且不再 materialize。
if TRITON_AVAILABLE:

    @triton.jit
    def _varlen_attn_kernel(
        Q, K, V, BT, SL, POS, SIDX, OUT,
        KS, VS,
        stride_qt, stride_qh,
        stride_kb, stride_ks, stride_kh,
        stride_vb, stride_vs, stride_vh,
        stride_btn, stride_btb,
        stride_on, stride_oh,
        stride_sb, stride_ss, stride_sh,
        n_rep,
        sm_scale,
        IS_INT8: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        t = tl.program_id(0)          # packed 里的第 t 个 query token
        head = tl.program_id(1)

        seq = tl.load(SIDX + t)       # 该 token 属于第几条 sequence
        seq_len = tl.load(SL + seq)   # 该 sequence 本 step 写入后的总长（= seq_end）
        q_pos = tl.load(POS + t)      # 该 token 在 sequence 内的绝对位置
        kv_head = head // n_rep       # GQA：多个 q head 共享一个 kv head

        offs_d = tl.arange(0, BLOCK_D)
        offs_t = tl.arange(0, BLOCK_SIZE)

        q = tl.load(Q + t * stride_qt + head * stride_qh + offs_d).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        # 因果：block 索引 > q_pos // BLOCK_SIZE 的块整块都被屏蔽，不用读
        n_blocks = (q_pos + BLOCK_SIZE) // BLOCK_SIZE

        for bi in range(0, n_blocks):
            blk = tl.load(BT + seq * stride_btn + bi * stride_btb)
            k_base = blk.to(tl.int64) * stride_kb + kv_head * stride_kh
            k = tl.load(
                K + k_base + offs_t[:, None] * stride_ks + offs_d[None, :]
            ).to(tl.float32)
            if IS_INT8:
                # 与 _flash_decode_split_kernel 相同：scale 布局
                # [num_blocks, block_size, n_kv]，stride 与 KV 不同，单独传
                ks = tl.load(
                    KS + blk.to(tl.int64) * stride_sb + offs_t * stride_ss + kv_head * stride_sh
                ).to(tl.float32)
                k = k * ks[:, None]
            qk = tl.sum(q[None, :] * k, axis=1) * sm_scale

            # 两个 mask 缺一不可：
            #   key_pos < seq_len —— 本 step 之后的位置还没写进池（含 chunked prefill 的尾块）
            #   key_pos <= q_pos —— causal
            key_pos = bi * BLOCK_SIZE + offs_t
            valid = (key_pos < seq_len) & (key_pos <= q_pos)
            qk = tl.where(valid, qk, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            p = tl.exp(qk - m_new)
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)

            v_base = blk.to(tl.int64) * stride_vb + kv_head * stride_vh
            v = tl.load(
                V + v_base + offs_t[:, None] * stride_vs + offs_d[None, :]
            ).to(tl.float32)
            if IS_INT8:
                vs = tl.load(
                    VS + blk.to(tl.int64) * stride_sb + offs_t * stride_ss + kv_head * stride_sh
                ).to(tl.float32)
                v = v * vs[:, None]
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        tl.store(
            OUT + t * stride_on + head * stride_oh + offs_d,
            (acc / l_i).to(OUT.dtype.element_ty),
        )


def paged_varlen_attn(
    q: torch.Tensor,                    # [T, n_head, head_dim]（所有 sequence 的 token 拼在一起）
    k_cache: torch.Tensor,              # [num_blocks, block_size, n_kv_head, head_dim]
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,         # [N, max_blocks] int32
    seq_lens: torch.Tensor,             # [N] int32，每条 sequence 写入后的总长（= seq_end）
    cu_seqlens: torch.Tensor,           # [N+1] int32，packed 的分段边界
    positions: torch.Tensor,            # [T] int32，每个 token 在所属 sequence 内的绝对位置
    *,
    n_rep: int,
    block_size: int,
    sm_scale: float,
    k_scales: Optional[torch.Tensor] = None,   # int8 KV 时 [num_blocks, block_size, n_kv_head]
    v_scales: Optional[torch.Tensor] = None,
    use_triton: Optional[bool] = None,
    sidx: Optional[torch.Tensor] = None,       # [T] int32，调用方预建的 seq 归属索引（CUDA Graph 用）
) -> torch.Tensor:
    """变长批的 causal 分页 attention，返回 [T, n_head, head_dim]。

    KV 已经在调用前写进分页池（经 `pool.write_kv`），这里只读不写，
    所以不需要 materialize —— 这是相对「逐 sequence gather + matmul」的主要收益。

    int8 KV：传 k_scales/v_scales（布局 [num_blocks, block_size, n_kv_head]，fp16），
    kernel 内与 torch 回退里都先 `k.to(fp32) * scale` 反量化再算 attention，
    与 paged_flash_decode 的 IS_INT8 做法一致。

    torch 回退路径语义与 kernel 完全一致（fp32 分数 / softmax / 累加、causal、GQA），
    用于 CPU 单测与无 Triton 环境。
    """
    n_tok, n_head, head_dim = q.shape
    if n_tok == 0:
        return q

    cu = cu_seqlens.to(torch.int64)
    n_seq = cu.shape[0] - 1

    if q.is_cuda and _use(use_triton) and _is_pow2(block_size) and _is_pow2(head_dim):
        # 每个 token 属于第几条 sequence（全向量化，避免 T 次 Python 循环）
        if sidx is not None:
            # 调用方预建（混合 step 静态图：不能 repeat_interleave —— 它要把
            # repeats 求和求输出长度，会触发 host 同步，CUDA Graph 捕获不住）
            sidx = sidx.to(torch.int32).contiguous()
        elif n_seq == 1:
            # 单条 seq（投机解码验证步的静态图路径）全是 0
            sidx = torch.zeros(n_tok, dtype=torch.int32, device=q.device)
        else:
            seq_indices = torch.repeat_interleave(
                torch.arange(n_seq, device=q.device), cu[1:] - cu[:-1]
            )
            sidx = seq_indices.to(torch.int32).contiguous()
        bt = block_tables.to(torch.int32).contiguous()
        sl = seq_lens.to(torch.int32).contiguous()
        pos = positions.to(torch.int32).contiguous()
        qc = q.contiguous()
        out = torch.empty_like(qc)
        is_int8 = k_scales is not None
        if is_int8:
            s_sb, s_ss, s_sh = k_scales.stride(0), k_scales.stride(1), k_scales.stride(2)
        else:
            s_sb = s_ss = s_sh = 0
        _varlen_attn_kernel[(n_tok, n_head)](
            qc, k_cache, v_cache, bt, sl, pos, sidx, out,
            k_scales if is_int8 else k_cache,
            v_scales if is_int8 else v_cache,
            qc.stride(0), qc.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            bt.stride(0), bt.stride(1),
            out.stride(0), out.stride(1),
            s_sb, s_ss, s_sh,
            n_rep,
            sm_scale,
            IS_INT8=is_int8,
            BLOCK_SIZE=block_size,
            BLOCK_D=head_dim,
        )
        return out

    # ---- torch 回退：按 sequence 各自 gather KV，再做带 causal mask 的 attention ----
    n_kv = k_cache.shape[2]
    outs = []
    for i in range(n_seq):
        s, e = int(cu[i]), int(cu[i + 1])
        if e <= s:
            continue
        seq_len = int(seq_lens[i])
        n_blk = (seq_len + block_size - 1) // block_size
        blocks = block_tables[i][:n_blk].tolist()
        k_i = k_cache[blocks].reshape(-1, n_kv, head_dim)[:seq_len]     # [seq, n_kv, hd]
        v_i = v_cache[blocks].reshape(-1, n_kv, head_dim)[:seq_len]
        if k_scales is not None:
            # int8 KV：gather 后乘回 scale 反量化（与 paged_flash_decode 回退一致）
            ks_i = k_scales[blocks].reshape(-1, k_scales.shape[2])[:seq_len]
            vs_i = v_scales[blocks].reshape(-1, v_scales.shape[2])[:seq_len]
            k_i = (k_i.float() * ks_i[:, :, None])
            v_i = (v_i.float() * vs_i[:, :, None])
        k_i = k_i.transpose(0, 1)                                       # [n_kv, seq, hd]
        v_i = v_i.transpose(0, 1)
        if n_rep > 1:
            k_i = k_i[:, None].expand(-1, n_rep, -1, -1).reshape(-1, seq_len, head_dim)
            v_i = v_i[:, None].expand(-1, n_rep, -1, -1).reshape(-1, seq_len, head_dim)

        q_i = q[s:e].float().transpose(0, 1)                            # [n_head, q_len, hd]
        scores = torch.matmul(q_i, k_i.float().transpose(1, 2)) * sm_scale
        key_pos = torch.arange(seq_len, device=q.device)
        q_pos = positions[s:e].to(torch.long)
        mask = key_pos[None, :] <= q_pos[:, None]                        # [q_len, seq]
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(probs, v_i.float()).transpose(0, 1).to(q.dtype))
    if not outs:
        return torch.zeros_like(q)
    return torch.cat(outs, dim=0)

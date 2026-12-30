"""Triton 算子单测（Phase 4）。

判据统一是「与 torch 回退实现数值一致」。没有 Triton / 没有 CUDA 的环境整份跳过，
所以本地 macOS 上不会误报，GPU 上 `pytest tests/test_ops.py -q` 才有意义。
"""

from __future__ import annotations

import math

import pytest
import torch

from miniserve.model import ops

pytestmark = pytest.mark.skipif(
    not (ops.TRITON_AVAILABLE and torch.cuda.is_available()),
    reason="需要 Triton + CUDA 才能验证 kernel",
)


DEV = "cuda"


def _rand(*shape, dtype=torch.float16, scale=1.0):
    return (torch.randn(*shape, device=DEV, dtype=torch.float32) * scale).to(dtype)


def test_rms_norm_matches_torch():
    x = _rand(64, 1536, scale=3.0)
    w = _rand(1536, scale=1.0)
    eps = 1e-6
    got = ops.rms_norm(x, w, eps, use_triton=True)
    ref = ops.rms_norm(x, w, eps, use_triton=False)
    assert got.shape == ref.shape
    assert torch.allclose(got.float(), ref.float(), atol=2e-3, rtol=2e-3)


def test_rms_norm_with_residual_matches_torch():
    x = _rand(32, 1536, scale=2.0)
    r = _rand(32, 1536, scale=2.0)
    w = _rand(1536)
    eps = 1e-6
    got_normed, got_hidden = ops.rms_norm(x, w, eps, residual=r, use_triton=True)
    ref_normed, ref_hidden = ops.rms_norm(x, w, eps, residual=r, use_triton=False)
    assert torch.allclose(got_hidden.float(), ref_hidden.float(), atol=2e-3, rtol=2e-3)
    assert torch.allclose(got_normed.float(), ref_normed.float(), atol=2e-3, rtol=2e-3)


def test_silu_mul_matches_torch():
    gate = _rand(128, 8960, scale=2.0)
    up = _rand(128, 8960, scale=2.0)
    got = ops.silu_mul(gate, up, use_triton=True)
    ref = ops.silu_mul(gate, up, use_triton=False)
    assert torch.allclose(got.float(), ref.float(), atol=2e-3, rtol=2e-3)


def test_apply_rope_matches_torch():
    t, n_head, n_kv, hd = 37, 12, 2, 128
    q = _rand(t, n_head, hd, scale=2.0)
    k = _rand(t, n_kv, hd, scale=2.0)
    pos = torch.arange(t, device=DEV, dtype=torch.float32)
    half = hd // 2
    inv = 1.0 / (1e6 ** (torch.arange(0, hd, 2, device=DEV, dtype=torch.float32) / hd))
    freqs = pos[:, None] * inv[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(torch.float16).unsqueeze(1)          # [T, 1, hd]
    sin = emb.sin().to(torch.float16).unsqueeze(1)

    got_q, got_k = ops.apply_rope(q, k, cos, sin, use_triton=True)
    ref_q, ref_k = ops.apply_rope(q, k, cos, sin, use_triton=False)
    assert torch.allclose(got_q.float(), ref_q.float(), atol=2e-3, rtol=2e-3)
    assert torch.allclose(got_k.float(), ref_k.float(), atol=2e-3, rtol=2e-3)


def test_paged_flash_decode_matches_torch():
    torch.manual_seed(0)
    n_kv, n_rep, hd, bs = 2, 3, 64, 16
    n_head = n_kv * n_rep
    seq_lens = [1, 17, 33, 64, 100]
    n_seq = len(seq_lens)
    max_blocks = max(math.ceil(l / bs) for l in seq_lens)
    num_blocks = sum(math.ceil(l / bs) for l in seq_lens)

    k_cache = _rand(num_blocks, bs, n_kv, hd, scale=1.0)
    v_cache = _rand(num_blocks, bs, n_kv, hd, scale=1.0)

    block_tables = torch.zeros((n_seq, max_blocks), dtype=torch.int32, device=DEV)
    nxt = 0
    for i, l in enumerate(seq_lens):
        nb = math.ceil(l / bs)
        for j in range(nb):
            block_tables[i, j] = nxt
            nxt += 1

    q = _rand(n_seq, n_head, hd, scale=1.0)
    sl = torch.tensor(seq_lens, dtype=torch.int32, device=DEV)
    scale = 1.0 / math.sqrt(hd)

    got = ops.paged_flash_decode(
        q, k_cache, v_cache, block_tables, sl,
        n_rep=n_rep, block_size=bs, sm_scale=scale, use_triton=True,
    )
    ref = ops.paged_flash_decode(
        q, k_cache, v_cache, block_tables, sl,
        n_rep=n_rep, block_size=bs, sm_scale=scale, use_triton=False,
    )
    assert got.shape == ref.shape
    assert torch.allclose(got.float(), ref.float(), atol=3e-3, rtol=3e-3)


def test_paged_flash_decode_int8_kv_matches_torch():
    torch.manual_seed(1)
    n_kv, n_rep, hd, bs = 2, 2, 32, 16
    n_head = n_kv * n_rep
    seq_lens = [5, 16, 40]
    n_seq = len(seq_lens)
    max_blocks = max(math.ceil(l / bs) for l in seq_lens)
    num_blocks = sum(math.ceil(l / bs) for l in seq_lens)

    k_fp = _rand(num_blocks, bs, n_kv, hd, scale=2.0)
    v_fp = _rand(num_blocks, bs, n_kv, hd, scale=2.0)
    k_scale = k_fp.abs().amax(dim=-1, keepdim=True) / 127.0
    v_scale = v_fp.abs().amax(dim=-1, keepdim=True) / 127.0
    k_q = torch.round(k_fp / k_scale.clamp(min=1e-8)).clamp(-127, 127).to(torch.int8)
    v_q = torch.round(v_fp / v_scale.clamp(min=1e-8)).clamp(-127, 127).to(torch.int8)

    block_tables = torch.zeros((n_seq, max_blocks), dtype=torch.int32, device=DEV)
    nxt = 0
    for i, l in enumerate(seq_lens):
        nb = math.ceil(l / bs)
        for j in range(nb):
            block_tables[i, j] = nxt
            nxt += 1

    q = _rand(n_seq, n_head, hd, scale=1.0)
    sl = torch.tensor(seq_lens, dtype=torch.int32, device=DEV)
    scale = 1.0 / math.sqrt(hd)

    got = ops.paged_flash_decode(
        q, k_q, v_q, block_tables, sl,
        n_rep=n_rep, block_size=bs, sm_scale=scale,
        k_scales=k_scale, v_scales=v_scale, use_triton=True,
    )
    ref = ops.paged_flash_decode(
        q, k_q, v_q, block_tables, sl,
        n_rep=n_rep, block_size=bs, sm_scale=scale,
        k_scales=k_scale, v_scales=v_scale, use_triton=False,
    )
    assert torch.allclose(got.float(), ref.float(), atol=3e-3, rtol=3e-3)


def test_paged_varlen_attn_matches_torch():
    """变长 prefill attention：混合 prefill / decode、跨块、GQA、causal。

    三条 sequence 覆盖三种情形：
      - seq0：已有 3 个 token 的前缀，本 step 再来 5 个（chunked prefill 的中段）
      - seq1：从空 cache 开始只来 1 个 token（长度 1 的 prefill）
      - seq2：已有 20 个 token，本 step 再来 12 个（跨块，块表不连续）
    """
    torch.manual_seed(2)
    n_kv, n_rep, hd, bs = 2, 3, 64, 16
    n_head = n_kv * n_rep
    scale = 1.0 / math.sqrt(hd)

    pre_lens = [3, 0, 20]
    q_lens = [5, 1, 12]
    seq_ends = [p + n for p, n in zip(pre_lens, q_lens)]
    n_seq = len(seq_ends)
    total_tok = sum(q_lens)

    max_blocks = max(math.ceil(l / bs) for l in seq_ends)
    num_blocks = sum(math.ceil(l / bs) for l in seq_ends)

    k_cache = torch.zeros(num_blocks, bs, n_kv, hd, dtype=torch.float16, device=DEV)
    v_cache = torch.zeros(num_blocks, bs, n_kv, hd, dtype=torch.float16, device=DEV)

    block_tables = torch.zeros((n_seq, max_blocks), dtype=torch.int32, device=DEV)
    nxt = 0
    for i, l in enumerate(seq_ends):
        nb = math.ceil(l / bs)
        for j in range(nb):
            block_tables[i, j] = nxt
            nxt += 1

    # 把每条 seq 的 KV 全量写进池里（前缀 + 本 step 新写的，与 forward_packed 的写入等价）
    for i, l in enumerate(seq_ends):
        pos = torch.arange(l, device=DEV)
        wb = block_tables[i][(pos // bs).long()].long()
        ws = (pos % bs).long()
        k_cache[wb, ws] = _rand(l, n_kv, hd, scale=1.0)
        v_cache[wb, ws] = _rand(l, n_kv, hd, scale=1.0)

    positions = []
    for p, n in zip(pre_lens, q_lens):
        positions.extend(range(p, p + n))
    pos_t = torch.tensor(positions, dtype=torch.int32, device=DEV)

    cu_list = [0]
    for n in q_lens:
        cu_list.append(cu_list[-1] + n)
    cu = torch.tensor(cu_list, dtype=torch.int32, device=DEV)
    sl = torch.tensor(seq_ends, dtype=torch.int32, device=DEV)

    q = _rand(total_tok, n_head, hd, scale=1.0)

    got = ops.paged_varlen_attn(
        q, k_cache, v_cache, block_tables, sl, cu, pos_t,
        n_rep=n_rep, block_size=bs, sm_scale=scale, use_triton=True,
    )
    ref = ops.paged_varlen_attn(
        q, k_cache, v_cache, block_tables, sl, cu, pos_t,
        n_rep=n_rep, block_size=bs, sm_scale=scale, use_triton=False,
    )
    assert got.shape == ref.shape == (total_tok, n_head, hd)
    assert torch.allclose(got.float(), ref.float(), atol=3e-3, rtol=3e-3)


def _make_varlen_case(pre_lens, q_lens, n_kv, n_rep, hd, bs, seed=0):
    """构造一组 packed varlen 测试数据（KV 全量写进分页池、块表不连续）。"""
    torch.manual_seed(seed)
    seq_ends = [p + n for p, n in zip(pre_lens, q_lens)]
    n_seq = len(seq_ends)
    total_tok = sum(q_lens)
    max_blocks = max(math.ceil(l / bs) for l in seq_ends)
    num_blocks = sum(math.ceil(l / bs) for l in seq_ends)
    k_cache = torch.zeros(num_blocks, bs, n_kv, hd, dtype=torch.float16, device=DEV)
    v_cache = torch.zeros(num_blocks, bs, n_kv, hd, dtype=torch.float16, device=DEV)
    block_tables = torch.zeros((n_seq, max_blocks), dtype=torch.int32, device=DEV)
    nxt = 0
    for i, l in enumerate(seq_ends):
        for j in range(math.ceil(l / bs)):
            block_tables[i, j] = nxt
            nxt += 1
    for i, l in enumerate(seq_ends):
        pos = torch.arange(l, device=DEV)
        wb = block_tables[i][(pos // bs).long()].long()
        ws = (pos % bs).long()
        k_cache[wb, ws] = _rand(l, n_kv, hd, scale=1.0)
        v_cache[wb, ws] = _rand(l, n_kv, hd, scale=1.0)
    positions = []
    for p, n in zip(pre_lens, q_lens):
        positions.extend(range(p, p + n))
    pos_t = torch.tensor(positions, dtype=torch.int32, device=DEV)
    cu_list = [0]
    for n in q_lens:
        cu_list.append(cu_list[-1] + n)
    cu = torch.tensor(cu_list, dtype=torch.int32, device=DEV)
    sl = torch.tensor(seq_ends, dtype=torch.int32, device=DEV)
    q = _rand(total_tok, n_kv * n_rep, hd, scale=1.0)
    return q, k_cache, v_cache, block_tables, sl, cu, pos_t


def test_paged_varlen_attn_tiled_matches_torch():
    """O8：tile 版（BLOCK_M=64 / tl.dot）与 torch 回退一致。

    覆盖：q_len 跨多个 tile（200 = 64+64+64+8）、短 q_len 单 tile（q_len=5）、
    单 token（q_len=1）、带前缀的 chunked prefill（pre=100 再喂 130）、GQA、
    跨多个 KV 块（block_size=16）、tile 尾部不满 BLOCK_M 的 mask。
    """
    n_kv, n_rep, hd, bs = 2, 3, 64, 16
    scale = 1.0 / math.sqrt(hd)
    pre_lens = [0, 100, 0, 7]
    q_lens = [200, 130, 5, 1]
    q, k_cache, v_cache, block_tables, sl, cu, pos_t = _make_varlen_case(
        pre_lens, q_lens, n_kv, n_rep, hd, bs, seed=3
    )
    got = ops.paged_varlen_attn(
        q, k_cache, v_cache, block_tables, sl, cu, pos_t,
        n_rep=n_rep, block_size=bs, sm_scale=scale, use_triton=True,
        block_q=64,
    )
    ref = ops.paged_varlen_attn(
        q, k_cache, v_cache, block_tables, sl, cu, pos_t,
        n_rep=n_rep, block_size=bs, sm_scale=scale, use_triton=False,
    )
    assert got.shape == ref.shape == (sum(q_lens), n_kv * n_rep, hd)
    assert torch.allclose(got.float(), ref.float(), atol=3e-3, rtol=3e-3)


def test_paged_varlen_attn_tiled_auto_selects_long():
    """O8：不显式给 block_q 时，长 q_len（>=64）自动走 tiled，短 prompt 走逐 token。"""
    n_kv, n_rep, hd, bs = 2, 2, 64, 16
    scale = 1.0 / math.sqrt(hd)
    q, k_cache, v_cache, block_tables, sl, cu, pos_t = _make_varlen_case(
        [0, 0], [150, 1], n_kv, n_rep, hd, bs, seed=4
    )
    got = ops.paged_varlen_attn(
        q, k_cache, v_cache, block_tables, sl, cu, pos_t,
        n_rep=n_rep, block_size=bs, sm_scale=scale, use_triton=True,
    )
    ref = ops.paged_varlen_attn(
        q, k_cache, v_cache, block_tables, sl, cu, pos_t,
        n_rep=n_rep, block_size=bs, sm_scale=scale, use_triton=False,
    )
    assert torch.allclose(got.float(), ref.float(), atol=3e-3, rtol=3e-3)


def test_paged_varlen_attn_tiled_int8_kv_matches_torch():
    """O8：tiled kernel 的 int8 KV 分支（kernel 内反量化后 fp16 dot）。"""
    n_kv, n_rep, hd, bs = 2, 2, 64, 16
    scale = 1.0 / math.sqrt(hd)
    pre_lens = [0, 50]
    q_lens = [150, 80]
    q, k_cache, v_cache, block_tables, sl, cu, pos_t = _make_varlen_case(
        pre_lens, q_lens, n_kv, n_rep, hd, bs, seed=5
    )
    # 量化 KV（per-token per-head symmetric int8），与 paged_flash_decode 单测同口径
    kf = k_cache.float()
    vf = v_cache.float()
    k_scale = kf.abs().amax(dim=-1, keepdim=True) / 127.0
    v_scale = vf.abs().amax(dim=-1, keepdim=True) / 127.0
    k_q = torch.round(kf / k_scale.clamp(min=1e-8)).clamp(-127, 127).to(torch.int8)
    v_q = torch.round(vf / v_scale.clamp(min=1e-8)).clamp(-127, 127).to(torch.int8)
    k_s = k_scale.squeeze(-1).to(torch.float16)
    v_s = v_scale.squeeze(-1).to(torch.float16)

    got = ops.paged_varlen_attn(
        q, k_q, v_q, block_tables, sl, cu, pos_t,
        n_rep=n_rep, block_size=bs, sm_scale=scale,
        k_scales=k_s, v_scales=v_s, use_triton=True, block_q=64,
    )
    ref = ops.paged_varlen_attn(
        q, k_q, v_q, block_tables, sl, cu, pos_t,
        n_rep=n_rep, block_size=bs, sm_scale=scale,
        k_scales=k_s, v_scales=v_s, use_triton=False,
    )
    # int8 量化本身引入 1/127 误差，容差放宽到 5e-3（fp16 反量化路径对精度影响小）
    assert torch.allclose(got.float(), ref.float(), atol=5e-3, rtol=5e-3)


def test_build_varlen_tiles_layout():
    """O8：tile 表布局（纯 CPU，不依赖 Triton）。"""
    cu = [0, 5, 5, 204, 205]           # q_lens = 5, 0, 199, 1
    seq, start, qlen = ops.build_varlen_tiles(cu, 205, 64)
    assert seq.tolist() == [0, 2, 2, 2, 2, 3]
    assert start.tolist() == [0, 5, 69, 133, 197, 204]
    assert qlen.tolist() == [5, 64, 64, 64, 7, 1]
    # 定长版本：空槽 qlen=0，其余同上
    seq2, start2, qlen2 = ops.build_varlen_tiles(cu, 205, 64, capacity=8)
    assert qlen2.tolist() == [5, 64, 64, 64, 7, 1, 0, 0]
    assert seq2.tolist() == [0, 2, 2, 2, 2, 3, 0, 0]
    assert ops.varlen_tile_capacity(4, 205, 64) == 4 + (205 + 63) // 64


# ---------------------------------------------------------------------------
# O9：block_size / head_dim 不是 2 的幂也要走 Triton（补到 2 次幂 + mask）
# ---------------------------------------------------------------------------


def test_next_pow2_helper():
    assert ops._next_pow2(1) == 1
    assert ops._next_pow2(16) == 16
    assert ops._next_pow2(17) == 32
    assert ops._next_pow2(48) == 64
    assert ops._next_pow2(80) == 128


def test_paged_flash_decode_non_pow2_matches_torch():
    """O9：head_dim / block_size 非 2 次幂（80 / 12）时 decode kernel 与回退一致。"""
    torch.manual_seed(11)
    n_kv, n_rep, hd, bs = 2, 3, 80, 12
    n_head = n_kv * n_rep
    seq_lens = [1, 7, 12, 13, 40, 77]
    n_seq = len(seq_lens)
    max_blocks = max(math.ceil(l / bs) for l in seq_lens)
    num_blocks = sum(math.ceil(l / bs) for l in seq_lens)

    k_cache = _rand(num_blocks, bs, n_kv, hd, scale=1.0)
    v_cache = _rand(num_blocks, bs, n_kv, hd, scale=1.0)
    block_tables = torch.zeros((n_seq, max_blocks), dtype=torch.int32, device=DEV)
    nxt = 0
    for i, l in enumerate(seq_lens):
        for j in range(math.ceil(l / bs)):
            block_tables[i, j] = nxt
            nxt += 1
    q = _rand(n_seq, n_head, hd, scale=1.0)
    sl = torch.tensor(seq_lens, dtype=torch.int32, device=DEV)
    scale = 1.0 / math.sqrt(hd)

    got = ops.paged_flash_decode(
        q, k_cache, v_cache, block_tables, sl,
        n_rep=n_rep, block_size=bs, sm_scale=scale, use_triton=True,
    )
    ref = ops.paged_flash_decode(
        q, k_cache, v_cache, block_tables, sl,
        n_rep=n_rep, block_size=bs, sm_scale=scale, use_triton=False,
    )
    assert torch.allclose(got.float(), ref.float(), atol=3e-3, rtol=3e-3)


def test_paged_flash_decode_non_pow2_int8_matches_torch():
    """O9：非 2 次幂 + int8 KV（scale 的 mask 也要对）。"""
    torch.manual_seed(12)
    n_kv, n_rep, hd, bs = 2, 2, 48, 20
    n_head = n_kv * n_rep
    seq_lens = [3, 20, 41]
    n_seq = len(seq_lens)
    max_blocks = max(math.ceil(l / bs) for l in seq_lens)
    num_blocks = sum(math.ceil(l / bs) for l in seq_lens)

    k_fp = _rand(num_blocks, bs, n_kv, hd, scale=2.0)
    v_fp = _rand(num_blocks, bs, n_kv, hd, scale=2.0)
    k_scale = k_fp.abs().amax(dim=-1, keepdim=True) / 127.0
    v_scale = v_fp.abs().amax(dim=-1, keepdim=True) / 127.0
    k_q = torch.round(k_fp / k_scale.clamp(min=1e-8)).clamp(-127, 127).to(torch.int8)
    v_q = torch.round(v_fp / v_scale.clamp(min=1e-8)).clamp(-127, 127).to(torch.int8)
    k_s = k_scale.squeeze(-1).to(torch.float16)
    v_s = v_scale.squeeze(-1).to(torch.float16)

    block_tables = torch.zeros((n_seq, max_blocks), dtype=torch.int32, device=DEV)
    nxt = 0
    for i, l in enumerate(seq_lens):
        for j in range(math.ceil(l / bs)):
            block_tables[i, j] = nxt
            nxt += 1
    q = _rand(n_seq, n_head, hd, scale=1.0)
    sl = torch.tensor(seq_lens, dtype=torch.int32, device=DEV)
    scale = 1.0 / math.sqrt(hd)

    got = ops.paged_flash_decode(
        q, k_q, v_q, block_tables, sl,
        n_rep=n_rep, block_size=bs, sm_scale=scale,
        k_scales=k_s, v_scales=v_s, use_triton=True,
    )
    ref = ops.paged_flash_decode(
        q, k_q, v_q, block_tables, sl,
        n_rep=n_rep, block_size=bs, sm_scale=scale,
        k_scales=k_s, v_scales=v_s, use_triton=False,
    )
    assert torch.allclose(got.float(), ref.float(), atol=5e-3, rtol=5e-3)


def test_paged_varlen_attn_non_pow2_matches_torch():
    """O9：varlen（逐 token 与 tiled 两条）在 head_dim=80 / block_size=12 下与回退一致。"""
    torch.manual_seed(13)
    n_kv, n_rep, hd, bs = 2, 3, 80, 12
    scale = 1.0 / math.sqrt(hd)
    pre_lens = [0, 30]
    q_lens = [130, 10]
    q, k_cache, v_cache, block_tables, sl, cu, pos_t = _make_varlen_case(
        pre_lens, q_lens, n_kv, n_rep, hd, bs, seed=14
    )
    ref = ops.paged_varlen_attn(
        q, k_cache, v_cache, block_tables, sl, cu, pos_t,
        n_rep=n_rep, block_size=bs, sm_scale=scale, use_triton=False,
    )
    for bq in (1, 64):
        got = ops.paged_varlen_attn(
            q, k_cache, v_cache, block_tables, sl, cu, pos_t,
            n_rep=n_rep, block_size=bs, sm_scale=scale, use_triton=True, block_q=bq,
        )
        assert torch.allclose(got.float(), ref.float(), atol=3e-3, rtol=3e-3), f"block_q={bq}"


def test_apply_rope_non_pow2_head_dim_matches_torch():
    """O9：head_dim 非 2 次幂（80）时 RoPE kernel 与回退一致。"""
    t, n_head, n_kv, hd = 23, 4, 2, 80
    q = _rand(t, n_head, hd, scale=2.0)
    k = _rand(t, n_kv, hd, scale=2.0)
    pos = torch.arange(t, device=DEV, dtype=torch.float32)
    inv = 1.0 / (1e6 ** (torch.arange(0, hd, 2, device=DEV, dtype=torch.float32) / hd))
    freqs = pos[:, None] * inv[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(torch.float16).unsqueeze(1)
    sin = emb.sin().to(torch.float16).unsqueeze(1)
    got_q, got_k = ops.apply_rope(q, k, cos, sin, use_triton=True)
    ref_q, ref_k = ops.apply_rope(q, k, cos, sin, use_triton=False)
    assert torch.allclose(got_q.float(), ref_q.float(), atol=2e-3, rtol=2e-3)
    assert torch.allclose(got_k.float(), ref_k.float(), atol=2e-3, rtol=2e-3)

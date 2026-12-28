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

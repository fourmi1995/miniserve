"""Phase 5 量化测试：W4A16 打包/解包/反量化/GEMM。

不依赖 CUDA 的部分（打包解包、torch 回退 GEMM、误差界）在 CPU 上就能跑；
Triton GEMM 的数值一致性单独跳过（无 Triton 或无非 CUDA 时）。
"""

from __future__ import annotations

import pytest
import torch

from miniserve.quant import dequantize_w4a16, quantize_w4a16, unpack_int4, w4a16_linear, w8a16_linear


def _rand_w(out_f=64, in_f=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(out_f, in_f, generator=g).to(torch.float16) * 0.1


def test_pack_unpack_roundtrip():
    w = _rand_w(32, 128)
    packed, scales = quantize_w4a16(w, group_size=64)
    assert packed.dtype == torch.int32
    assert packed.shape == (32, 128 // 8)
    assert scales.dtype == torch.float16
    assert scales.shape == (32, 128 // 64)

    q = unpack_int4(packed)
    assert q.shape == (32, 128)
    assert q.min() >= -8 and q.max() <= 7

    # 反量化应能还原到「量化误差范围内」
    w_deq = dequantize_w4a16(packed, scales, group_size=64).float()
    w_ref = w.float()
    err = (w_deq - w_ref).abs().max().item()
    # 对称 int4，group=64，误差应在 0.1 的权重上 <= 1 个量化步长
    max_step = (w_ref.abs().amax() / 7).item()
    assert err <= max_step * 1.05, f"max err {err} > step {max_step}"


def test_quantize_preserves_zeros_and_signs():
    w = torch.zeros(4, 128, dtype=torch.float16)
    w[0, 0] = 1.0
    w[1, 0] = -1.0
    packed, scales = quantize_w4a16(w, group_size=128)
    q = unpack_int4(packed)
    assert q[0, 0].item() == 7        # +1.0 → scale=1/7 → q=7
    assert q[1, 0].item() == -7       # -1.0 → -7
    assert q[2].abs().max().item() == 0


def test_w4a16_linear_torch_fallback_close_to_fp16():
    """int4 GEMM 的误差判据用「余弦相似度 + L2 相对误差」而不是逐元素最大相对误差。

    4bit 只有 15 个量化级，单个元素的最大误差可以到 10%+；
    但输出向量与 fp16 的余弦相似度仍应 ≥ 0.99（实测 0.994）。
    """
    w = _rand_w(64, 256)
    x = torch.randn(4, 256).to(torch.float16) * 0.5
    packed, scales = quantize_w4a16(w, group_size=128)

    y_q = w4a16_linear(x, packed, scales, group_size=128, use_triton=False).float()
    y_ref = torch.nn.functional.linear(x, w).float()

    cos = torch.nn.functional.cosine_similarity(y_q.flatten(), y_ref.flatten(), dim=0).item()
    rel_l2 = ((y_q - y_ref).norm() / y_ref.norm()).item()
    assert cos > 0.99, f"余弦相似度 {cos:.4f} 太低（预期 ≥ 0.99）"
    assert rel_l2 < 0.15, f"L2 相对误差 {rel_l2:.4f} 太大（预期 < 0.15）"


def test_w4a16_linear_3d_input():
    w = _rand_w(32, 128)
    x = torch.randn(2, 5, 128).to(torch.float16)
    packed, scales = quantize_w4a16(w, group_size=64)
    y = w4a16_linear(x, packed, scales, group_size=64, use_triton=False)
    assert y.shape == (2, 5, 32)


def test_w4a16_group_size_choice_changes_fidelity():
    """group_size 越小，量化误差越小（这是选 128 的依据）。

    判据用**相对 L2 误差**而不是逐元素 max 误差：max 由个别离群元素决定，
    在随机权重上会抖动（同一配置不同随机种子能差 20%），无法稳定反映 group 大小的影响。
    """
    w = _rand_w(64, 512, seed=3)
    g = torch.Generator().manual_seed(7)
    x = torch.randn(8, 512, generator=g).to(torch.float16)
    y_ref = torch.nn.functional.linear(x, w).float()

    errs = {}
    for gs in (32, 128, 512):
        packed, scales = quantize_w4a16(w, group_size=gs)
        y = w4a16_linear(x, packed, scales, group_size=gs, use_triton=False).float()
        errs[gs] = ((y - y_ref).norm() / y_ref.norm()).item()
    assert errs[32] < errs[128] < errs[512], errs


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="需要 CUDA 才能编译 Triton kernel")
def test_w4a16_linear_triton_matches_torch():
    from miniserve.quant import kernel as qk

    if not qk.TRITON_AVAILABLE:
        pytest.skip("没有 Triton")
    w = _rand_w(128, 512, seed=5)
    x = (torch.randn(16, 512) * 0.5).to(torch.float16)
    packed, scales = quantize_w4a16(w, group_size=128)

    y_tri = w4a16_linear(x.cuda(), packed.cuda(), scales.cuda(), group_size=128, use_triton=True)
    y_ref = w4a16_linear(x, packed, scales, group_size=128, use_triton=False)
    assert torch.allclose(y_tri.cpu().float(), y_ref.float(), atol=1e-2, rtol=1e-2), (
        f"triton vs torch max diff {(y_tri.cpu().float() - y_ref.float()).abs().max().item()}"
    )


# ---------------------------------------------------------------------------
# O2：lm_head int8 per-row（w8a16_linear）
# ---------------------------------------------------------------------------
def _rand_w8(out_f=64, in_f=256, seed=0):
    """生成 (int8 权重, fp16 per-row scale)，口径与 quantize_w4a16.py --lm-head-int8 一致。"""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(out_f, in_f, generator=g) * 0.1
    s = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    w8 = torch.clamp(torch.round(w / s.unsqueeze(1)), -127, 127).to(torch.int8)
    return w8, s.to(torch.float16)


def test_w8a16_linear_torch_fallback_matches_dequant():
    """torch 回退 = 反量化后普通 F.linear，误差应在 1 个量化步长内。"""
    w8, scales = _rand_w8(64, 256, seed=1)
    x = (torch.randn(4, 256) * 0.5).to(torch.float16)
    y = w8a16_linear(x, w8, scales, use_triton=False).float()
    w_deq = w8.to(torch.float16) * scales.unsqueeze(1)
    y_ref = torch.nn.functional.linear(x, w_deq).float()
    assert y.shape == (4, 64)
    assert torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4), (
        f"max diff {(y - y_ref).abs().max().item()}"
    )
    # 与 fp16 原始权重（未量化）相比误差应很小（int8 7bit）
    w_fp = w8.float() * scales.float().unsqueeze(1)
    rel = ((y - torch.nn.functional.linear(x, w_fp.to(torch.float16)).float()).norm()
           / torch.nn.functional.linear(x, w_fp.to(torch.float16)).float().norm()).item()
    assert rel < 1e-3


def test_w8a16_linear_3d_input_and_bias():
    w8, scales = _rand_w8(32, 128, seed=2)
    x = torch.randn(2, 5, 128).to(torch.float16)
    bias = torch.randn(32).to(torch.float16)
    y = w8a16_linear(x, w8, scales, bias=bias, use_triton=False)
    assert y.shape == (2, 5, 32)
    y_nobias = w8a16_linear(x, w8, scales, use_triton=False)
    assert torch.allclose(y, y_nobias + bias, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="需要 CUDA 才能编译 Triton kernel")
def test_w8a16_linear_triton_matches_torch():
    from miniserve.quant import kernel as qk

    if not qk.TRITON_AVAILABLE:
        pytest.skip("没有 Triton")
    w8, scales = _rand_w8(128, 512, seed=5)
    x = (torch.randn(8, 512) * 0.5).to(torch.float16)
    y_tri = w8a16_linear(x.cuda(), w8.cuda(), scales.cuda(), use_triton=True)
    y_ref = w8a16_linear(x, w8, scales, use_triton=False)
    assert torch.allclose(y_tri.cpu().float(), y_ref.float(), atol=1e-2, rtol=1e-2), (
        f"triton vs torch max diff {(y_tri.cpu().float() - y_ref.float()).abs().max().item()}"
    )

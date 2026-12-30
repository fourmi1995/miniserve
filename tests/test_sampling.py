"""O5 / O4 的 CPU 单测：批量采样与 CUDA Graph 分桶。

- `batch_sampling_probs` 与逐条 `apply_sampling` 的语义逐行等价（同样的
  temperature → top-k → top-p → multinomial 顺序；greedy 行是 one-hot）；
- `batch_sample` 在固定 generator 下可复现，且 greedy 行必选 argmax；
- `graph_buckets` 是纯 Python 的 2^k−1 分桶（不依赖 CUDA）。
"""

from __future__ import annotations

import torch

from miniserve.sampling import (
    SamplingParams,
    apply_sampling,
    batch_sample,
    batch_sampling_probs,
)


def _row_reference(logits: torch.Tensor, p: SamplingParams) -> torch.Tensor:
    """逐条参考：与 apply_sampling 相同的 mask 流程，返回概率分布。"""
    if p.temperature <= 0:
        out = torch.zeros_like(logits)
        out[int(logits.argmax())] = 1.0
        return out
    row = logits / p.temperature
    if p.top_k and p.top_k > 0:
        k = min(p.top_k, row.shape[-1])
        kth = torch.topk(row, k).values[-1]
        row = row.masked_fill(row < kth, float("-inf"))
    if p.top_p < 1.0:
        sl, si = torch.sort(row, descending=True)
        pr = torch.softmax(sl, dim=-1)
        remove = torch.cumsum(pr, dim=-1) - pr > p.top_p
        row = torch.full_like(row, float("-inf"))
        row[si[~remove]] = sl[~remove]
    return torch.softmax(row, dim=-1)


def _params():
    return [
        SamplingParams(temperature=0.0),                      # greedy
        SamplingParams(temperature=0.7),                      # 纯 temperature
        SamplingParams(temperature=1.0, top_k=20),            # top-k
        SamplingParams(temperature=0.8, top_p=0.9),           # top-p
        SamplingParams(temperature=0.5, top_k=10, top_p=0.8), # 组合
        SamplingParams(temperature=0.0),                      # 混一条 greedy
    ]


def test_batch_sampling_probs_matches_per_row_reference():
    torch.manual_seed(0)
    logits = torch.randn(6, 500)
    params = _params()
    probs = batch_sampling_probs(logits, params)
    assert probs.shape == logits.shape
    assert torch.allclose(probs.sum(dim=-1), torch.ones(6), atol=1e-5)
    for i, p in enumerate(params):
        ref = _row_reference(logits[i], p)
        diff = (probs[i] - ref).abs().max().item()
        assert diff < 1e-5, f"row {i} ({p}) max prob diff {diff}"
        if p.temperature <= 0:
            # greedy 行必须是严格 one-hot，且与 apply_sampling 的 argmax 一致
            assert probs[i].max().item() > 0.999
            assert int(probs[i].argmax()) == int(apply_sampling(logits[i:i + 1], p)[0])


def test_batch_sample_greedy_rows_pick_argmax():
    torch.manual_seed(1)
    logits = torch.randn(4, 300)
    params = [SamplingParams(temperature=0.0) for _ in range(4)]
    toks = batch_sample(logits, params)
    assert toks.shape == (4,)
    assert toks.tolist() == logits.argmax(dim=-1).tolist()


def test_batch_sample_is_reproducible_with_generator():
    torch.manual_seed(2)
    logits = torch.randn(3, 200)
    params = [SamplingParams(temperature=1.0) for _ in range(3)]
    g1, g2 = torch.Generator().manual_seed(42), torch.Generator().manual_seed(42)
    a = batch_sample(logits, params, generator=g1)
    b = batch_sample(logits, params, generator=g2)
    assert a.tolist() == b.tolist()
    # 不同 seed 不应完全相同（极低概率全等）
    c = batch_sample(logits, params, generator=torch.Generator().manual_seed(43))
    assert a.tolist() != c.tolist()


def test_batch_sample_mixed_greedy_and_random():
    """greedy 与非 greedy 混批：greedy 行必选 argmax，随机行结果在合法范围内。"""
    torch.manual_seed(3)
    logits = torch.randn(4, 128)
    params = [
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=0.9),
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=1.2, top_k=5),
    ]
    toks = batch_sample(logits, params)
    assert toks[0].item() == int(logits[0].argmax())
    assert toks[2].item() == int(logits[2].argmax())
    top5 = set(torch.topk(logits[3], 5).indices.tolist())
    assert int(toks[3]) in top5


def test_batch_sampling_rejects_length_mismatch():
    logits = torch.randn(2, 10)
    try:
        batch_sampling_probs(logits, [SamplingParams()])
    except ValueError:
        return
    raise AssertionError("应抛 ValueError")


def test_graph_buckets_are_pow2_minus_one():
    from miniserve.engine.cuda_graph import graph_buckets

    assert graph_buckets(1) == [1]
    assert graph_buckets(2) == [1, 2]
    assert graph_buckets(4) == [1, 3, 4]
    assert graph_buckets(8) == [1, 3, 7, 8]
    assert graph_buckets(32) == [1, 3, 7, 15, 31, 32]
    # 任意 n ∈ [1, max_batch] 都能被最小桶承接
    for max_batch in (1, 2, 5, 8, 16, 32):
        buckets = graph_buckets(max_batch)
        assert buckets[-1] == max_batch
        for n in range(1, max_batch + 1):
            assert any(b >= n for b in buckets)

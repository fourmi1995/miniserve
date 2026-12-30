"""采样：greedy / temperature / top-k / top-p。

顺序与 HF 的 LogitsProcessorList 一致：
  temperature -> top-k -> top-p -> multinomial
HF 的 TopKLogitsProcessor 把 k 个之外的 logits 置 -inf；TopPLogitsProcessor
按概率累计到 p 后截断（至少保留 1 个）。这里用等价的 mask 实现。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SamplingParams:
    temperature: float = 0.0  # 0 表示 greedy
    top_k: int = 0
    top_p: float = 1.0
    seed: int | None = None


def apply_sampling(logits: torch.Tensor, params: SamplingParams, generator: torch.Generator | None = None) -> torch.Tensor:
    """logits: [batch, vocab] 或 [vocab] -> 采样得到 token id。"""
    squeeze = logits.dim() == 1
    if squeeze:
        logits = logits.unsqueeze(0)

    if params.temperature <= 0:
        return logits.argmax(dim=-1) if not squeeze else logits.argmax(dim=-1)[0]

    logits = logits / params.temperature

    if params.top_k and params.top_k > 0:
        k = min(params.top_k, logits.shape[-1])
        kth = torch.topk(logits, k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if params.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        # 保留累计概率首次达到 top_p 的位置，之后全部 mask 掉（至少保留 1 个）
        remove = cumulative - probs > params.top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scores = torch.full_like(logits, float("-inf"))
        scores.scatter_(-1, sorted_idx, sorted_logits)
        logits = scores

    probs = torch.softmax(logits, dim=-1)
    out = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
    return out if not squeeze else out[0]


def batch_sampling_probs(logits: torch.Tensor, sampling_params) -> torch.Tensor:
    """批量采样（非 greedy）：logits [N, vocab] → 每条 seq 的采样概率 [N, vocab]。

    与逐条 `apply_sampling` 逐行等价（相同的 temperature → top-k → top-p →
    multinomial 顺序），一次算完 N 条 seq，不再逐条 .item() 同步 GPU→CPU。
    任意一条 sampling.temperature <= 0 表示该条 greedy：概率集中在其 argmax 的
    one-hot 上（multinomial 必选它），因此「greedy 与非 greedy 混合」也能一次采完。
    """
    n = logits.shape[0]
    if n != len(sampling_params):
        raise ValueError("logits 行数与 sampling_params 长度不一致")
    if n == 0:
        return logits

    temps = torch.tensor(
        [p.temperature if p.temperature > 0 else 1.0 for p in sampling_params],
        dtype=torch.float32, device=logits.device,
    ).unsqueeze(-1)
    rows = logits.float() / temps

    # top-k / top-p：逐条 mask（top_p 需要排序，本身不好整批向量化；但没有同步）
    for i, p in enumerate(sampling_params):
        if p.temperature <= 0:
            continue
        row = rows[i]
        if p.top_k and p.top_k > 0:
            k = min(p.top_k, row.shape[-1])
            kth = torch.topk(row, k, dim=-1).values[-1]
            row = row.masked_fill(row < kth, float("-inf"))
        if p.top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(row, descending=True, dim=-1)
            probs = torch.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(probs, dim=-1)
            # 与 apply_sampling 一致：累计概率首次达到 top_p 的位置之后全 mask
            remove = cumulative - probs > p.top_p
            row = torch.full_like(row, float("-inf"))
            row[sorted_idx[~remove]] = sorted_logits[~remove]
        rows[i] = row

    probs = torch.softmax(rows, dim=-1)

    # greedy 行：压成 argmax 的 one-hot（multinomial 必选它；非 greedy 行不动）
    greedy = torch.tensor(
        [p.temperature <= 0 for p in sampling_params], dtype=torch.bool, device=logits.device
    )
    if bool(greedy.any()):
        best = probs.argmax(dim=-1, keepdim=True)
        greedy_logits = torch.full_like(rows, float("-inf"))
        greedy_logits.scatter_(1, best, 0.0)
        rows = torch.where(greedy.unsqueeze(-1), greedy_logits, rows)
        probs = torch.softmax(rows, dim=-1)
    return probs


def batch_sample(logits: torch.Tensor, sampling_params, generator: torch.Generator | None = None) -> torch.Tensor:
    """批量采样：logits [N, vocab] → 采样后的 token id [N]（保持 device 张量）。"""
    probs = batch_sampling_probs(logits, sampling_params)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)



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

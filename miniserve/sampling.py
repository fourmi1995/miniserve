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

    实现要点（O5 的 GPU 实测：逐行 sort 3.1ms/step → 整批一次 sort 0.9ms/step）：
    有任意一行需要 top-k/top-p 时，对 [N, vocab] **整批 sort 一次**，top-k 的阈值
    与 top-p 的 cumsum mask 都用排序后的位置算（向量化），最后 scatter 回原序。
    """
    n = logits.shape[0]
    if n != len(sampling_params):
        raise ValueError("logits 行数与 sampling_params 长度不一致")
    if n == 0:
        return logits

    device = logits.device
    temps = torch.tensor(
        [p.temperature if p.temperature > 0 else 1.0 for p in sampling_params],
        dtype=torch.float32, device=device,
    ).unsqueeze(-1)
    rows = logits.float() / temps

    greedy = [p.temperature <= 0 for p in sampling_params]
    need_topk = [g is False and bool(p.top_k and p.top_k > 0)
                 for g, p in zip(greedy, sampling_params)]
    need_topp = [g is False and p.top_p < 1.0 and p.top_p > 0.0
                 for g, p in zip(greedy, sampling_params)]

    if any(need_topk) or any(need_topp):
        # 一次整批排序（[N, vocab]），后面的 top-k / top-p 都是向量化 mask
        sorted_logits, sorted_idx = torch.sort(rows, dim=-1, descending=True)
        pos = torch.arange(sorted_logits.shape[-1], device=device).unsqueeze(0)

        if any(need_topk):
            k_keep = torch.tensor(
                [min(p.top_k, sorted_logits.shape[-1]) if need else sorted_logits.shape[-1]
                 for p, need in zip(sampling_params, need_topk)],
                dtype=torch.long, device=device,
            ).unsqueeze(-1)
            # top-k：位置 >= k 的置 -inf（k 之外不参与 top-p 的 cumsum）
            sorted_logits = sorted_logits.masked_fill(pos >= k_keep, float("-inf"))

        if any(need_topp):
            probs = torch.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(probs, dim=-1)
            # 与 apply_sampling 一致：累计概率首次达到 top_p 的位置之后全 mask
            # top_p >= 1 的行（need=False）用 2.0 让 remove 恒为 False
            top_p = torch.tensor(
                [p.top_p if need else 2.0 for p, need in zip(sampling_params, need_topp)],
                dtype=torch.float32, device=device,
            ).unsqueeze(-1)
            remove = (cumulative - probs) > top_p
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))

        rows = torch.empty_like(rows)
        rows.scatter_(-1, sorted_idx, sorted_logits)

    probs = torch.softmax(rows, dim=-1)

    # greedy 行：压成 argmax 的 one-hot（multinomial 必选它；非 greedy 行不动）
    if any(greedy):
        greedy_t = torch.tensor(greedy, dtype=torch.bool, device=device)
        best = probs.argmax(dim=-1, keepdim=True)
        greedy_logits = torch.full_like(rows, float("-inf"))
        greedy_logits.scatter_(1, best, 0.0)
        rows = torch.where(greedy_t.unsqueeze(-1), greedy_logits, rows)
        probs = torch.softmax(rows, dim=-1)
    return probs


def batch_sample(logits: torch.Tensor, sampling_params, generator: torch.Generator | None = None) -> torch.Tensor:
    """批量采样：logits [N, vocab] → 采样后的 token id [N]（保持 device 张量）。"""
    probs = batch_sampling_probs(logits, sampling_params)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)

def token_logprobs(logits: torch.Tensor, token_ids, top_k: int = 0):
    """返回每行「被采样 token 的 logprob」及可选的 top-k logprob 列表（O7）。

    logits: [N, vocab]（与 token_ids 一一对应）。返回 list[dict]：
    {"logprob": float, "top": [(token_id, logprob), ...]}。
    只做一次 log_softmax +（可选）一次 topk，最后一次性 .tolist() 取回 CPU。
    """
    import torch as _t

    lp = _t.log_softmax(logits.float(), dim=-1)
    ids = _t.tensor(list(token_ids), dtype=_t.long, device=logits.device)
    chosen = lp.gather(1, ids.unsqueeze(1)).squeeze(1)
    if top_k and top_k > 0:
        k = min(int(top_k), lp.shape[-1])
        vals, idx = _t.topk(lp, k, dim=-1)
        chosen_l = chosen.tolist()
        vals_l = vals.tolist()
        idx_l = idx.tolist()
        return [
            {"logprob": float(chosen_l[i]),
             "top": [(int(idx_l[i][j]), float(vals_l[i][j])) for j in range(k)]}
            for i in range(lp.shape[0])
        ]
    chosen_l = chosen.tolist()
    return [{"logprob": float(x), "top": []} for x in chosen_l]

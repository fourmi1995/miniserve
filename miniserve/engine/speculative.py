"""投机解码（speculative decoding）：draft 小模型先猜，target 大模型一次验证。

算法（贪心版，Leviathan et al. 2023）
------------------------------------
1. draft 模型用 KV cache 自回归猜 γ 个候选 token（γ-1 次前向）；
2. target 模型一次前向处理这 γ 个候选，拿到每个位置的真实分布；
3. 从第 1 个候选开始逐个比对：argmax(target) == 候选就接受，遇到第一个
   不一致就停下 —— 该位置用 target 的 argmax 替换（「纠正 token」）；
   若 γ 个全接受，再从 target 最后一个分布里多采 1 个（「奖励 token」）；
4. 两边 KV cache 截断回「确认前缀」的长度，进入下一轮。

贪心解码下投机解码**不改变输出分布**：被接受的候选都等于 target 自己的
argmax，被拒绝的位置用 target 的 argmax 修正 —— 因此最终 token 序列与
target 单独逐 token 贪心解码逐位一致（`tests/test_speculative.py` 守这条）。

成本模型（为什么能加速）
------------------------
decode 是 memory-bound：一次前向读一遍权重，读 1 个 token 与读 γ 个 token
的耗时接近（权重占大头）。所以「draft 猜 γ 个 + target 一次验证」的墙钟
约等于 1 次 target 前向 + γ 次 draft 前向 —— 只要接受率够高、draft 足够小，
就能用 1 次 target 前向产出多个 token。

这里有三种前向各自走 CUDA Graph（都在 γ、batch=1 的单请求前提下形状固定）：
- draft 的逐 token 猜 / target 的纠正·奖励单 token 前向 → `CudaGraphRunner`（batch=1）；
- target 的「一次验证 γ 个候选」→ `VerifyGraphRunner`（1 条 seq、q_len=γ，
  走 `paged_varlen_attn` 的静态路径）。验证步是 q_len=γ 的 28 层 eager launch，
  不图化的话它会把投机收益全吃掉（实测加速比 vs 开图基线只有 0.37）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch

from ..model.qwen2 import Qwen2ForCausalLM


@dataclass
class SpeculativeStats:
    """一轮投机解码的统计（验收指标：接受率 α 与端到端加速比）。"""

    num_draft_tokens: int = 0      # draft 一共猜了多少个候选
    num_accepted: int = 0          # 其中被 target 接受了多少个
    num_iterations: int = 0        # 验证轮数
    num_target_forwards: int = 0   # target 前向次数（含 prefill）
    num_draft_forwards: int = 0    # draft 前向次数（含 prefill）
    num_bonus_tokens: int = 0      # 全接受时 target 额外采的奖励 token 数

    @property
    def acceptance_rate(self) -> float:
        """接受率 α = 被接受的候选数 / 候选总数。"""
        if self.num_draft_tokens == 0:
            return 0.0
        return self.num_accepted / self.num_draft_tokens

    @property
    def tokens_per_target_forward(self) -> float:
        """每 1 次 target 前向平均产出多少 token（>1 才可能比逐 token 快）。"""
        out = self.num_accepted + self.num_bonus_tokens
        return out / self.num_target_forwards if self.num_target_forwards else 0.0


@dataclass
class SpeculativeOutput:
    token_ids: List[int]
    finish_reason: str = "length"
    stats: Optional[SpeculativeStats] = None


class SpeculativeDecoder:
    """用 draft 模型加速 target 模型的贪心解码（单请求）。"""

    def __init__(
        self,
        target_model: Qwen2ForCausalLM,
        draft_model: Qwen2ForCausalLM,
        target_pool,
        draft_pool,
        num_speculative_tokens: int = 4,
        use_cuda_graph: bool = True,
    ):
        if target_model.config.vocab_size != draft_model.config.vocab_size:
            raise ValueError("draft 与 target 的 vocab_size 必须一致")
        self.target = target_model
        self.draft = draft_model
        self.target_pool = target_pool
        self.draft_pool = draft_pool
        self.gamma = int(num_speculative_tokens)
        self.device = target_model.device
        self.dtype = target_model.dtype

        # 单 token 前向走 CUDA Graph：一轮投机里 draft 要猜 γ 次（第一版里每次
        # eager 逐层 launch，开销比省下的 target 前向还贵，加速比只有 0.56）；
        # target 在纠正/奖励 token 那一步也要跑单 token 前向（一个 16 token 输出
        # 约 8 次）。两边都只有 batch=1，各捕一张图就够（CudaGraphRunner 按
        # batch size 建 1..N 各一张，这里 N=1）。
        self.draft_runner = None
        self.target_runner = None
        # 验证步（target 一次算 γ 个候选）的图：q_len 在捕获时必须固定，
        # 所以按长度各捕一张（1..γ；tail 的 min(γ, remaining) 都落在表里）。
        self.verify_runners = {}
        if use_cuda_graph and torch.cuda.is_available() and self.device.type == "cuda":
            from ..model import ops

            if ops.triton_enabled():
                from .cuda_graph import CudaGraphRunner, VerifyGraphRunner

                for attr, model, pool in (("draft_runner", draft_model, draft_pool),
                                          ("target_runner", target_model, target_pool)):
                    max_blocks = min(getattr(pool, "num_blocks", 256), 256)
                    try:
                        setattr(self, attr, CudaGraphRunner(
                            model, pool, max_batch=1, max_blocks=max_blocks
                        ))
                    except Exception as exc:  # noqa: BLE001
                        print(f"[speculative] {attr} 初始化失败，退回 eager: {exc!r}")

                max_blocks = min(getattr(target_pool, "num_blocks", 256), 256)
                for q_len in range(1, self.gamma + 1):
                    try:
                        self.verify_runners[q_len] = VerifyGraphRunner(
                            target_model, target_pool, q_len=q_len, max_blocks=max_blocks
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"[speculative] verify 图 q_len={q_len} 初始化失败，退回 eager: {exc!r}")

    def _tok(self, ids: List[int]) -> torch.Tensor:
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def _draft_step(self, tok: int, pos: int, cache) -> torch.Tensor:
        """draft 对单个 token 做一次前向，返回 [vocab] 的 next-token logits。"""
        return self._single_step(self.draft, self.draft_runner, tok, pos, cache)

    @staticmethod
    def _single_step(model, runner, tok: int, pos: int, cache) -> torch.Tensor:
        """单个 token 前向（有图走图、没图 eager），返回 [vocab] logits。

        两条路径都要求 `cache.seq_len == pos`（这个 token 会被写到第 pos 槽位）。
        """
        if runner is not None:
            # replay 返回的是静态输出 buffer 的视图，下一次 replay 会覆写它 ——
            # 这里 clone 一份（vocab 0.3MB，拷贝 ~2µs）免得调用方拿着悬空引用。
            return runner.replay([tok], [pos], [cache])[0].clone()
        device = model.device
        ids = torch.tensor([[tok]], dtype=torch.long, device=device)
        return model.forward(ids, cache=cache, is_prefill=False, past_len=pos)[0, -1]

    @torch.no_grad()
    def generate(self, prompt_ids: List[int], max_new_tokens: int = 64,
                 eos_token_id: Optional[int] = None) -> SpeculativeOutput:
        stats = SpeculativeStats()
        t_cache = self.target_pool.allocate_sequence()
        d_cache = self.draft_pool.allocate_sequence()
        prompt = self._tok(list(prompt_ids))

        # prefill：两边都算一遍 prompt，拿到「预测第 1 个 token」的 logits
        t_logits = self.target.forward(prompt, cache=t_cache, is_prefill=True, past_len=0)[0, -1]
        d_logits = self.draft.forward(prompt, cache=d_cache, is_prefill=True, past_len=0)[0, -1]
        stats.num_target_forwards += 1
        stats.num_draft_forwards += 1

        # 不变式：两边 cache 都持有 cached 个 token 的 KV，logits 用于预测第 cached 个
        cached = len(prompt_ids)
        outputs: List[int] = []
        pending: Optional[int] = None

        try:
            while len(outputs) < max_new_tokens:
                remaining = max_new_tokens - len(outputs)
                gamma = min(self.gamma, remaining)
                if gamma <= 0:
                    break

                # ---- 1) draft 猜 γ 个候选（γ-1 次前向；有图则走图）----
                proposals: List[int] = []
                dl = d_logits
                for i in range(gamma):
                    tok = int(dl.argmax())
                    proposals.append(tok)
                    if i < gamma - 1:
                        dl = self._draft_step(tok, cached + i, d_cache)
                        stats.num_draft_forwards += 1

                # ---- 2) target 一次前向验证 γ 个候选 ----
                verify_runner = self.verify_runners.get(gamma)
                if verify_runner is not None:
                    # replay 返回静态输出 buffer 视图：clone 一份（[γ, vocab] 很小），
                    # 免得被下一次 replay 覆写
                    t_all = verify_runner.replay(proposals, cached, t_cache).clone()
                else:
                    # is_prefill=True：需要 causal 掩码（q_len > 1 且带 cache）
                    t_all = self.target.forward(
                        self._tok(proposals), cache=t_cache, is_prefill=True, past_len=cached
                    )[0]
                stats.num_target_forwards += 1
                stats.num_iterations += 1
                stats.num_draft_tokens += gamma

                # ---- 3) 逐位比对 ----
                accepted = 0
                pred = t_logits                       # 预测位置 cached+0 的分布
                for i in range(gamma):
                    if int(pred.argmax()) == proposals[i]:
                        accepted += 1
                        pred = t_all[i]               # 预测位置 cached+i+1 的分布
                    else:
                        break
                stats.num_accepted += accepted

                new_tokens = proposals[:accepted]
                if accepted < gamma:
                    # 第一个不一致的位置：用 target 的 argmax 纠正
                    new_tokens.append(int(pred.argmax()))
                elif remaining > gamma:
                    # 全接受：再从 target 的最后一个分布多采 1 个奖励 token
                    new_tokens.append(int(pred.argmax()))
                    stats.num_bonus_tokens += 1
                new_tokens = new_tokens[:remaining]
                outputs.extend(new_tokens)

                # ---- 4) KV cache 截断回确认前缀 + 推进 pending token ----
                confirmed = cached + accepted
                if t_cache.seq_len > confirmed:
                    t_cache.truncate(confirmed)
                if d_cache.seq_len > confirmed:
                    d_cache.truncate(confirmed)
                # draft 可能比 target 少算 1 个（全接受时它没算最后一个候选）
                for pos in range(d_cache.seq_len, confirmed):
                    d_logits = self._draft_step(proposals[pos - cached], pos, d_cache)
                    stats.num_draft_forwards += 1

                pending = new_tokens[accepted] if len(new_tokens) > accepted else None
                if pending is not None:
                    # 纠正/奖励 token 还没进任何一方的 cache：各补一次单 token 前向
                    t_logits = self._single_step(
                        self.target, self.target_runner, pending, confirmed, t_cache
                    )
                    d_logits = self._draft_step(pending, confirmed, d_cache)
                    stats.num_target_forwards += 1
                    stats.num_draft_forwards += 1
                    cached = confirmed + 1
                else:
                    cached = confirmed

                if eos_token_id is not None and eos_token_id in new_tokens:
                    return SpeculativeOutput(
                        token_ids=outputs, finish_reason="stop", stats=stats
                    )
        finally:
            t_cache.free()
            d_cache.free()

        return SpeculativeOutput(token_ids=outputs, finish_reason="length", stats=stats)

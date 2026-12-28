"""MiniServe 引擎的最简版本（Phase 1）。

只支持「一次一个请求，先 prefill 再 decode」，目的是把模型正确性
（greedy 与 HF 逐 token 对齐）先立住。Phase 2/3 再演进成
Paged KV + continuous batching。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import torch

from ..config import EngineConfig
from ..model.qwen2 import Qwen2ForCausalLM, SimpleKVCache
from ..sampling import SamplingParams, apply_sampling


@dataclass
class GenerationOutput:
    token_ids: List[int]
    finish_reason: str = "stop"
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


class LLMEngine:
    def __init__(self, config: EngineConfig, model: Qwen2ForCausalLM):
        self.config = config
        self.model = model
        self.device = model.device
        self.dtype = model.dtype

    @classmethod
    def from_weights(cls, config: EngineConfig, weights: dict) -> "LLMEngine":
        model = Qwen2ForCausalLM(config.model, weights, device=torch.device(config.device))
        return cls(config, model)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: List[List[int]],
        max_new_tokens: int = 64,
        sampling: Optional[SamplingParams] = None,
        eos_token_id: Optional[int] = None,
    ) -> List[GenerationOutput]:
        """最简实现：逐个 prompt 串行生成。"""
        sampling = sampling or SamplingParams()
        results: List[GenerationOutput] = []
        for ids in prompt_ids:
            results.append(self._generate_one(ids, max_new_tokens, sampling, eos_token_id))
        return results

    @torch.no_grad()
    def _generate_one(
        self,
        prompt_ids: List[int],
        max_new_tokens: int,
        sampling: SamplingParams,
        eos_token_id: Optional[int],
    ) -> GenerationOutput:
        device = self.device
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        cache = SimpleKVCache(
            self.config.model.num_hidden_layers,
            batch_size=1,
            config=self.config.model,
            dtype=self.dtype,
            device=device,
        )
        _sync(device)
        t0 = time.perf_counter()
        logits = self.model.forward(input_ids, cache=cache, is_prefill=True, past_len=0)
        next_logits = logits[:, -1, :]
        _sync(device)
        ttft_ms = (time.perf_counter() - t0) * 1000

        out_ids: List[int] = []
        decode_s = 0.0
        for step in range(max_new_tokens):
            tok = apply_sampling(next_logits, sampling)
            tok_id = int(tok.reshape(-1)[0].item())
            out_ids.append(tok_id)
            if eos_token_id is not None and tok_id == eos_token_id:
                break
            if step + 1 >= max_new_tokens:
                break
            step_ids = torch.tensor([[tok_id]], dtype=torch.long, device=device)
            past_len = cache.get_seq_length()
            ts = time.perf_counter()
            logits = self.model.forward(
                step_ids, cache=cache, is_prefill=False, past_len=past_len
            )
            next_logits = logits[:, -1, :]
            _sync(device)
            decode_s += time.perf_counter() - ts

        finish_reason = (
            "stop" if eos_token_id is not None and out_ids and out_ids[-1] == eos_token_id else "length"
        )
        n_decode = max(0, len(out_ids) - 1)
        tpot_ms = (decode_s * 1000 / n_decode) if n_decode > 0 else 0.0
        return GenerationOutput(out_ids, finish_reason, ttft_ms=ttft_ms, tpot_ms=tpot_ms)

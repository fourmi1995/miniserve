"""MiniServe 引擎（Phase 1 + Phase 2）。

Phase 1 的串行引擎（`SimpleKVCache`），Phase 2 增加 `paged=True` 走
`PagedKVCache`（预分配 + 块表），两者的 greedy 输出必须逐 token 一致。

Phase 2 仍然是一次一个请求（continuous batching 留给 Phase 3），
但 KV 的物理布局已经改成按块分配 —— 这是 Phase 3 能复用同一套 cache 的前提。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import torch

from ..cache import PagedKVCache
from ..config import EngineConfig
from ..model.qwen2 import KVCacheProtocol, Qwen2ForCausalLM, SimpleKVCache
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
    def __init__(self, config: EngineConfig, model: Qwen2ForCausalLM, paged: bool = False):
        self.config = config
        self.model = model
        self.device = model.device
        self.dtype = model.dtype
        self.paged = paged
        self.kv_pool: Optional[PagedKVCache] = None

        if paged:
            num_blocks = config.cache.num_gpu_blocks or self._estimate_num_blocks()
            self.kv_pool = PagedKVCache(
                num_layers=config.model.num_hidden_layers,
                config=config.model,
                num_blocks=num_blocks,
                block_size=config.cache.block_size,
                dtype=self.dtype,
                device=self.device,
            )

    @classmethod
    def from_weights(cls, config: EngineConfig, weights: dict, paged: bool = False) -> "LLMEngine":
        model = Qwen2ForCausalLM(config.model, weights, device=torch.device(config.device))
        return cls(config, model, paged=paged)

    # ---- 显存预算 ----
    def _estimate_num_blocks(self) -> int:
        """按剩余显存估算可分配的块数（num_gpu_blocks=0 时用）。"""
        if self.device.type == "cuda":
            free_bytes, _total = torch.cuda.mem_get_info(self.device)
        else:
            free_bytes = 512 * 1024**2  # CPU：给个保守默认值，够小模型测试用
        bytes_per_block = PagedKVCache.bytes_per_block(
            self.config.model.num_hidden_layers,
            self.config.model,
            self.config.cache.block_size,
            self.dtype,
        )
        # 留 20% 余量给激活与临时 buffer（Phase 4 会把它做成真正的四栏账本）
        budget = int(free_bytes * 0.8)
        return max(16, budget // bytes_per_block)

    # ---- 生成 ----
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
        return [
            self._generate_one(ids, max_new_tokens, sampling, eos_token_id)
            for ids in prompt_ids
        ]

    def _new_cache(self):
        """按 paged 开关创建 KV cache。"""
        if self.paged:
            assert self.kv_pool is not None
            return self.kv_pool.allocate_sequence()
        return SimpleKVCache(
            self.config.model.num_hidden_layers,
            batch_size=1,
            config=self.config.model,
            dtype=self.dtype,
            device=self.device,
        )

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
        cache: KVCacheProtocol = self._new_cache()

        _sync(device)
        t0 = time.perf_counter()
        logits = self.model.forward(input_ids, cache=cache, is_prefill=True, past_len=0)
        next_logits = logits[:, -1, :]
        _sync(device)
        ttft_ms = (time.perf_counter() - t0) * 1000

        out_ids: List[int] = []
        decode_s = 0.0
        try:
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
        finally:
            # 归还块，否则 paged 模式下块池会被占满
            cache.free()

        finish_reason = (
            "stop" if eos_token_id is not None and out_ids and out_ids[-1] == eos_token_id else "length"
        )
        n_decode = max(0, len(out_ids) - 1)
        tpot_ms = (decode_s * 1000 / n_decode) if n_decode > 0 else 0.0
        return GenerationOutput(out_ids, finish_reason, ttft_ms=ttft_ms, tpot_ms=tpot_ms)

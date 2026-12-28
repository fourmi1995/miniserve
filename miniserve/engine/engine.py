"""Continuous batching 引擎（Phase 3）。

与 Phase 1/2 的区别：不再是「一个 prompt 从头跑到尾」，
而是**每个 step 处理一批**：scheduler 决定这一轮有哪些 sequence、各喂多少 token，
`forward_packed` 把所有 token 拼成一条 1D 序列做前向，采样后再推进状态。

对外接口：
- `add_request(prompt_ids, max_new_tokens, sampling, eos_token_id) -> Sequence`
- `step() -> StepResult`（一次调度 + 一次前向）
- `run(max_steps)` 把队列跑空
- `generate(prompts, ...)` 兼容 Phase 1/2 的接口，内部走连续批处理
"""

from __future__ import annotations

import time
from typing import List, Optional

import torch

from ..cache import PagedKVCache
from ..config import EngineConfig
from ..model.qwen2 import KVCacheProtocol, Qwen2ForCausalLM
from ..sampling import SamplingParams, apply_sampling
from .outputs import GenerationOutput, StepResult
from .scheduler import Scheduler, ScheduledStep
from .sequence import Sequence, SequenceStatus


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


class LLMEngine:
    """连续批处理引擎。"""

    def __init__(self, config: EngineConfig, model: Qwen2ForCausalLM):
        self.config = config
        self.model = model
        self.device = model.device
        self.dtype = model.dtype
        self.num_blocks = config.cache.num_gpu_blocks or self._estimate_num_blocks()
        self.kv_pool = PagedKVCache(
            num_layers=config.model.num_hidden_layers,
            config=config.model,
            num_blocks=self.num_blocks,
            block_size=config.cache.block_size,
            dtype=self.dtype,
            device=self.device,
        )
        self.scheduler = Scheduler(config.scheduler, self.kv_pool)
        self._next_seq_id = 0

    @classmethod
    def from_weights(cls, config: EngineConfig, weights: dict,
                     quantized: Optional[dict] = None,
                     quant_group_size: int = 128) -> "LLMEngine":
        model = Qwen2ForCausalLM(config.model, weights, device=torch.device(config.device),
                                 quantized=quantized, quant_group_size=quant_group_size)
        return cls(config, model)

    @classmethod
    def from_pretrained_dir(cls, config: EngineConfig, model_dir: str) -> "LLMEngine":
        """从目录加载：自动识别 fp16 或 W4A16 量化目录。"""
        from ..model.quant_loader import load_model_dir

        weights, quantized, group_size = load_model_dir(model_dir)
        return cls.from_weights(config, weights, quantized=quantized, quant_group_size=group_size)

    def _estimate_num_blocks(self) -> int:
        if self.device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
        else:
            free_bytes = 512 * 1024**2
        bytes_per_block = PagedKVCache.bytes_per_block(
            self.config.model.num_hidden_layers, self.config.model,
            self.config.cache.block_size, self.dtype,
        )
        budget = int(free_bytes * 0.8)
        return max(16, budget // bytes_per_block)

    # ------------------------------------------------------------------
    # 请求管理
    # ------------------------------------------------------------------
    def add_request(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 64,
        sampling: Optional[SamplingParams] = None,
        eos_token_id: Optional[int] = None,
    ) -> Sequence:
        seq = Sequence(
            seq_id=self._next_seq_id,
            prompt_ids=list(prompt_ids),
            max_new_tokens=max_new_tokens,
            sampling=sampling or SamplingParams(),
            eos_token_id=eos_token_id,
        )
        self._next_seq_id += 1
        seq.kv = self.kv_pool.allocate_sequence()
        self.scheduler.add(seq)
        return seq

    # ------------------------------------------------------------------
    # 一个 step
    # ------------------------------------------------------------------
    @torch.no_grad()
    def step(self) -> StepResult:
        t0 = time.perf_counter()
        step: ScheduledStep = self.scheduler.schedule()
        if not step.seqs:
            return StepResult(step_ms=(time.perf_counter() - t0) * 1000)

        # 1) 拼 packed 输入：每个 seq 取 [num_computed_tokens, +n) 的 token
        input_ids: List[int] = []
        positions: List[int] = []
        cu_seqlens = [0]
        last_indices: List[int] = []
        caches: List[KVCacheProtocol] = []
        for seq, n in zip(step.seqs, step.num_new_tokens):
            start = seq.num_computed_tokens
            # 统一视图：token_ids = prompt_ids + output_ids，取 [start, start+n)
            sel = seq.token_ids[start:start + n]
            if len(sel) != n:
                n = len(sel)
            input_ids.extend(sel)
            positions.extend(range(start, start + n))
            cu_seqlens.append(cu_seqlens[-1] + n)
            last_indices.append(cu_seqlens[-1] - 1)
            caches.append(seq.kv)
        step.num_new_tokens = [cu_seqlens[i + 1] - cu_seqlens[i] for i in range(len(step.seqs))]

        ids = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        pos = torch.tensor(positions, dtype=torch.long, device=self.device)

        # 2) 一次变长前向
        logits = self.model.forward_packed(ids, pos, cu_seqlens, caches, last_indices)

        # 3) 采样 + 状态推进
        now = time.perf_counter()
        r = StepResult(
            num_seqs=len(step.seqs), num_tokens=int(ids.numel()), num_preempted=len(step.preempted)
        )
        for i, (seq, n) in enumerate(zip(step.seqs, step.num_new_tokens)):
            was_prefill = seq.is_prefill
            seq.num_computed_tokens += n
            if seq.is_prefill:
                # chunk 还没喂完 / 还在 prompt 内：本 step 不采样
                r.num_prefill_seqs += 1
                continue

            tok = int(apply_sampling(logits[i:i + 1], seq.sampling).reshape(-1)[0].item())
            seq.append_output(tok, now)
            if seq.eos_token_id is not None and tok == seq.eos_token_id:
                seq.mark_finished("stop")
            elif seq.num_output_tokens >= seq.max_new_tokens:
                seq.mark_finished("length")

            if was_prefill:
                r.num_prefill_seqs += 1
            else:
                r.num_decode_seqs += 1

            if seq.is_finished:
                r.num_finished += 1

        # 4) 完成：移出 running、归还块
        for seq in list(self.scheduler.running):
            if seq.is_finished:
                if seq.kv is not None:
                    seq.kv.free()
                self.scheduler.finish(seq)
                seq.kv = None

        r.step_ms = (time.perf_counter() - t0) * 1000
        return r

    # ------------------------------------------------------------------
    # 跑到队列空 / 达到步数上限
    # ------------------------------------------------------------------
    def run(self, max_steps: int = 100000) -> List[Sequence]:
        steps = 0
        while self.scheduler.has_unfinished() and steps < max_steps:
            self.step()
            steps += 1
        return list(self.scheduler.finished)

    # ------------------------------------------------------------------
    # 兼容 Phase 1/2 的 generate 接口（内部走连续批处理）
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        prompt_ids: List[List[int]],
        max_new_tokens: int = 64,
        sampling: Optional[SamplingParams] = None,
        eos_token_id: Optional[int] = None,
    ) -> List[GenerationOutput]:
        sampling = sampling or SamplingParams()
        seqs = [self.add_request(ids, max_new_tokens, sampling, eos_token_id) for ids in prompt_ids]
        self.run()
        return [
            GenerationOutput(
                token_ids=list(s.output_ids),
                finish_reason=s.finish_reason or "length",
                ttft_ms=s.ttft_ms,
                tpot_ms=s.tpot_ms,
            )
            for s in seqs
        ]

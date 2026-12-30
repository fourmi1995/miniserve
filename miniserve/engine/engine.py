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
from ..sampling import SamplingParams, token_logprobs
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
            kv_dtype=config.cache.kv_dtype,
            enable_prefix_cache=config.cache.enable_prefix_cache,
            prefix_cache_max_entries=getattr(config.cache, "prefix_cache_max_entries", 0),
        )
        self.scheduler = Scheduler(config.scheduler, self.kv_pool)
        self._next_seq_id = 0
        # Phase 8：decode step 的 CUDA Graph。仅在 CUDA + 开 Triton 时启用
        #（paged_flash_decode 需要 Triton kernel；图里不能有 .item() 同步）。
        self.graph_runner = None
        if config.use_cuda_graph and self.device.type == "cuda":
            from ..model import ops
            from .cuda_graph import CudaGraphRunner

            if ops.triton_enabled():
                max_batch = config.cuda_graph_max_batch or config.scheduler.max_num_sequences
                # 静态块表宽度：显式配置优先；否则按 max_model_len/block_size 算，
                # 但不超过池里实际的块数（max_blocks 只是图里的索引上限，不是池分配）。
                max_blocks = config.cuda_graph_max_blocks or max(
                    1, config.scheduler.max_model_len // config.cache.block_size
                )
                max_blocks = min(max_blocks, max(1, self.num_blocks))
                try:
                    self.graph_runner = CudaGraphRunner(
                        model, self.kv_pool, max_batch=max_batch, max_blocks=max_blocks,
                        enable_mixed=bool(getattr(config, "cuda_graph_mixed", 1)),
                        mixed_chunk=config.scheduler.prefill_chunk_size,
                    )
                except Exception as exc:  # noqa: BLE001
                    # 捕获失败（例如显存不够）不能让引擎起不来：直接退回 eager
                    print(f"[engine] CUDA Graph 初始化失败，退回 eager: {exc!r}")
                    self.graph_runner = None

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
            kv_dtype=self.config.cache.kv_dtype,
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
        return_logprobs: bool = False,
        top_logprobs: int = 0,
    ) -> Sequence:
        seq = Sequence(
            seq_id=self._next_seq_id,
            prompt_ids=list(prompt_ids),
            max_new_tokens=max_new_tokens,
            sampling=sampling or SamplingParams(),
            eos_token_id=eos_token_id,
            return_logprobs=bool(return_logprobs),
            top_logprobs=int(top_logprobs or 0),
        )
        self._next_seq_id += 1
        # prefix cache：开启且池支持时，先查可共享的完整块前缀。命中的块已被
        # match_prefix 逐块 retain，allocate_sequence 直接预填块表；
        # num_computed_tokens 置为共享 token 数，调度器/前向会自动跳过这段
        # prefill（KV 已在池里，位置对得上）。命中 0 时与未开启行为完全一致。
        if self.config.cache.enable_prefix_cache and isinstance(self.kv_pool, PagedKVCache):
            blocks, n_shared = self.kv_pool.match_prefix(list(prompt_ids))
            seq.kv = self.kv_pool.allocate_sequence(
                shared_blocks=blocks, shared_tokens=n_shared
            )
            seq.num_computed_tokens = n_shared
        else:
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

        # 2) 前向：纯 decode（每条 1 token）且 batch 已捕获 → CUDA Graph replay，
        #    否则走原来的 eager packed 前向（含 prefill / chunked / 超出捕获上限）。
        n_seqs = len(step.seqs)
        n_tokens = cu_seqlens[-1]
        use_graph = (
            self.graph_runner is not None
            and n_tokens == n_seqs                          # 每条 seq 正好 1 token
            and self.graph_runner.can_run(n_seqs)           # 该 batch size 已捕获
        )
        # O4：含 prefill 的混合 step → mixed 图（按总 token 数 T 选桶）
        use_mixed = (
            not use_graph
            and self.graph_runner is not None
            and n_tokens > n_seqs                          # 至少一条 seq 多于 1 token
            and n_seqs <= self.graph_runner.max_batch
            # 输出张量 self.logits 是 [max_batch, vocab]：to_sample 少于 n_seqs
            # （部分 prefill 还没完）时 index_select 可能取到 ≥ max_batch 的行 →
            # 这种情况退回 eager（只要求所有行都要采样时走 mixed 图）
            and all(not seq.is_prefill or seq.num_computed_tokens + n == len(seq.prompt_ids)
                    for seq, n in zip(step.seqs, step.num_new_tokens))
            and self.graph_runner.can_run_mixed(n_seqs, cu_seqlens, last_indices)
        )
        if use_graph:
            # graph 的静态 buffer 按 input_ids/positions/caches 的顺序（= step.seqs 顺序）填
            logits = self.graph_runner.replay(input_ids, positions, caches)
            ids_numel = n_tokens
        elif use_mixed:
            logits = self.graph_runner.replay_mixed(
                input_ids, positions, cu_seqlens, caches, last_indices
            )
            ids_numel = n_tokens
        else:
            ids = torch.tensor(input_ids, dtype=torch.long, device=self.device)
            pos = torch.tensor(positions, dtype=torch.long, device=self.device)
            logits = self.model.forward_packed(ids, pos, cu_seqlens, caches, last_indices)
            ids_numel = int(ids.numel())

        # 3) 采样 + 状态推进。
        #    先统一推进 num_computed_tokens 并挑出「本 step 要采样」的 seq；
        #    采样一次算完（argmax 或整批 multinomial），最后一次 .tolist() 取回所有
        #    token —— 原来每条 seq 一次 apply_sampling().item() 是 N 次 GPU→CPU 同步，
        #    CUDA Graph 省下来的 CPU 时间会被这里再吃掉（32 并发就是 32 次同步）。
        now = time.perf_counter()
        r = StepResult(num_seqs=n_seqs, num_tokens=ids_numel, num_preempted=len(step.preempted))
        to_sample: List[int] = []
        was_prefill = [False] * n_seqs
        for i, (seq, n) in enumerate(zip(step.seqs, step.num_new_tokens)):
            was_prefill[i] = seq.is_prefill
            seq.num_computed_tokens += n
            if seq.is_prefill:
                # chunk 还没喂完 / 还在 prompt 内：本 step 不采样
                r.num_prefill_seqs += 1
                continue
            # 跑完 prefill 的这一步要采样，但计数仍记 prefill（与 Phase 3 语义一致）
            to_sample.append(i)
        toks: List[int] = []
        if to_sample:
            # 只挑出行（全 batch 采样时零拷贝），一次采样 + 一次同步取回
            rows = logits.index_select(
                0, torch.tensor(to_sample, dtype=torch.long, device=logits.device)
            ) if len(to_sample) != n_seqs else logits
            if all(step.seqs[i].sampling.temperature <= 0 for i in to_sample):
                toks = rows.argmax(dim=-1).tolist()      # 全 greedy
            else:
                # 含非 greedy（greedy 与非 greedy 混合也可以整批采，见 batch_sampling_probs）
                from ..sampling import batch_sample

                toks = batch_sample(rows, [step.seqs[i].sampling for i in to_sample]).tolist()
            # O7：只有请求了 logprobs 的 seq 才算（不拖慢默认路径）
            lp_pos = [p for p, i in enumerate(to_sample) if step.seqs[i].return_logprobs]
            lp_map: dict = {}
            if lp_pos:
                lp_vals = token_logprobs(
                    rows.index_select(0, torch.tensor(lp_pos, dtype=torch.long,
                                                       device=rows.device)),
                    [toks[p] for p in lp_pos],
                    top_k=max(step.seqs[to_sample[p]].top_logprobs for p in lp_pos),
                )
                lp_map = {to_sample[p]: v for p, v in zip(lp_pos, lp_vals)}
        for i, tok in zip(to_sample, toks):
            seq = step.seqs[i]
            if i in lp_map:
                v = lp_map[i]
                seq.output_logprobs.append({
                    "logprob": float(v["logprob"]),
                    "token_id": int(tok),
                    "top": [(int(tid), float(lg)) for tid, lg in v["top"][:seq.top_logprobs]],
                })
            seq.append_output(tok, now)
            if seq.eos_token_id is not None and tok == seq.eos_token_id:
                seq.mark_finished("stop")
            elif seq.num_output_tokens >= seq.max_new_tokens:
                seq.mark_finished("length")
            if was_prefill[i]:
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

        # 5) prefix cache：把本 step 写满的完整块登记进池的 prefix index
        #    （必须在 KV 写完、seq_len 推进之后做；token_ids 此时已含本 step 的 token）
        if self.config.cache.enable_prefix_cache and isinstance(self.kv_pool, PagedKVCache):
            for seq in step.seqs:
                if seq.kv is not None:
                    self.kv_pool.register_prefix(seq.token_ids, seq.kv)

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

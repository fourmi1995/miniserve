"""Phase 3 验收测试：continuous batching 调度器 + packed 前向。

覆盖：

1. Sequence 状态机（prefill → decode → finished，recompute 复位）；
2. Scheduler：token budget、chunked prefill 切块、`max_num_sequences`、抢占（recompute）
   真的释放块并退回 waiting；
3. `forward_packed` 与逐条串行 `forward` 的 logits 逐位一致（这条最关键 —— 一旦
   打包的偏移/causal mask 错了，并发下的输出就会和单请求不同）；
4. **并发下每个请求的 greedy 输出仍与 HF 单请求完全一致**（Phase 3 硬验收）；
5. chunked prefill 不改变结果；
6. 抢占发生后结果仍与 HF 一致（recompute 路径正确）；
7. 吞吐：并发跑 8 条 vs 串行跑 8 条，给出倍数。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from miniserve.config import EngineConfig, ModelConfig, SchedulerConfig  # noqa: E402
from miniserve.engine import LLMEngine, Scheduler, Sequence, SequenceStatus  # noqa: E402
from miniserve.engine import SerialLLMEngine  # noqa: E402
from miniserve.engine.scheduler import ScheduledStep  # noqa: E402
from miniserve.model.loader import load_weights  # noqa: E402
from miniserve.model.qwen2 import Qwen2ForCausalLM  # noqa: E402
from miniserve.sampling import SamplingParams  # noqa: E402


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    from transformers import Qwen2Config
    from transformers import Qwen2ForCausalLM as HFQwen2

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, rope_theta=1000000.0, rms_norm_eps=1e-6,
        attention_bias=True, tie_word_embeddings=False, hidden_act="silu",
    )
    model = HFQwen2(cfg).eval()
    d = tmp_path_factory.mktemp("tiny_qwen2_cb")
    model.save_pretrained(d)
    return d


def _cfg(model_dir, **sched_kwargs) -> EngineConfig:
    mc = ModelConfig.from_pretrained(str(model_dir))
    sc = SchedulerConfig(**sched_kwargs)
    return EngineConfig(model=mc, scheduler=sc, dtype="float32", device="cpu")


def _weights(model_dir):
    return load_weights(str(model_dir), dtype="float32")


# ---------------------------------------------------------------------------
# 1. Sequence 状态机
# ---------------------------------------------------------------------------
def test_sequence_prefill_then_decode():
    s = Sequence(seq_id=0, prompt_ids=[1, 2, 3, 4], max_new_tokens=3)
    assert s.is_prefill and s.num_computed_tokens == 0
    assert not s.is_finished
    # chunked prefill：先喂 2 个
    s.num_computed_tokens = 2
    assert s.is_prefill
    s.num_computed_tokens = 4
    assert not s.is_prefill       # prompt 喂完了 → 进入 decode
    s.append_output(9)
    s.append_output(8)
    assert s.num_output_tokens == 2 and s.num_tokens == 6


def test_sequence_finish_and_recompute():
    s = Sequence(seq_id=0, prompt_ids=[1, 2, 3], max_new_tokens=5)
    s.append_output(10)
    s.append_output(11)
    s.mark_finished("length")
    assert s.is_finished and s.finish_reason == "length"

    # recompute：只把进度清零，prompt / output 保持不变（统一视图 token_ids 不变）
    s2 = Sequence(seq_id=1, prompt_ids=[1, 2], max_new_tokens=5)
    s2.num_computed_tokens = 4
    s2.append_output(7)
    assert s2.token_ids == [1, 2, 7]
    s2.reset_for_recompute()
    assert s2.status == SequenceStatus.WAITING
    assert s2.prompt_ids == [1, 2] and s2.output_ids == [7]
    assert s2.token_ids == [1, 2, 7]        # 重算会把 prompt+output 整段再喂一遍
    assert s2.num_computed_tokens == 0
    assert s2.is_prefill


def test_sequence_timing_fields():
    s = Sequence(seq_id=0, prompt_ids=[1, 2], max_new_tokens=5)
    t = time.perf_counter()
    s.arrival_time = t
    s.append_output(1, t + 0.1)
    s.append_output(2, t + 0.15)
    assert s.ttft_ms == pytest.approx(100.0, abs=1.0)
    assert s.tpot_ms == pytest.approx(50.0, abs=1.0)
    assert s.e2e_ms == pytest.approx(150.0, abs=1.0)


# ---------------------------------------------------------------------------
# 2. Scheduler
# ---------------------------------------------------------------------------
class _FakeKV:
    """只用块数的假 cache，测 scheduler 时不需要真张量。"""

    class _BT:
        def __init__(self):
            self._b = []
        def __len__(self):
            return len(self._b)
        def append(self, x):
            self._b.append(x)
        def clear(self):
            b, self._b = self._b, []
            return b

    def __init__(self, pool):
        self.pool = pool
        self.block_table = self._BT()

    def free(self):
        self.pool.allocator.free(self.block_table.clear())


class _FakePool:
    def __init__(self, num_blocks=8, block_size=4):
        from miniserve.cache import BlockAllocator

        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks, block_size)


def _mk_seq(sid, prompt_len, max_new=4, kv=None):
    s = Sequence(seq_id=sid, prompt_ids=[1] * prompt_len, max_new_tokens=max_new)
    if kv is not None:
        s.kv = kv
    return s


def test_scheduler_chunked_prefill_splits_long_prompt():
    pool = _FakePool()
    cfg = SchedulerConfig(
        max_num_batched_tokens=64, max_num_sequences=8,
        enable_chunked_prefill=True, prefill_chunk_size=4,
    )
    sch = Scheduler(cfg, pool)
    seq = _mk_seq(0, prompt_len=10, kv=_FakeKV(pool))
    sch.add(seq)

    step1 = sch.schedule()
    assert step1.num_new_tokens == [4]     # 只喂 4 个（chunk 上限）
    seq.num_computed_tokens = 4
    step2 = sch.schedule()
    assert step2.num_new_tokens == [4]
    seq.num_computed_tokens = 8
    step3 = sch.schedule()
    assert step3.num_new_tokens == [2]     # 最后剩 2 个


def test_scheduler_respects_token_budget():
    pool = _FakePool(num_blocks=64, block_size=4)
    cfg = SchedulerConfig(
        max_num_batched_tokens=16, max_num_sequences=8,
        enable_chunked_prefill=False,
    )
    sch = Scheduler(cfg, pool)
    for i in range(4):
        sch.add(_mk_seq(i, prompt_len=8, kv=_FakeKV(pool)))

    step = sch.schedule()
    assert step.total_tokens <= 16
    # budget 16 / 每条 8 → 最多收 2 条
    assert len(step.seqs) == 2


def test_scheduler_max_num_sequences():
    pool = _FakePool(num_blocks=64, block_size=4)
    cfg = SchedulerConfig(
        max_num_batched_tokens=1024, max_num_sequences=2,
        enable_chunked_prefill=False,
    )
    sch = Scheduler(cfg, pool)
    for i in range(5):
        sch.add(_mk_seq(i, prompt_len=4, kv=_FakeKV(pool)))

    step = sch.schedule()
    assert len(step.seqs) == 2
    assert len(sch.running) == 2


def test_scheduler_preempts_when_blocks_exhausted():
    """块池只够 2 条 seq，第 3 条进来时必须抢占（recompute）。"""
    pool = _FakePool(num_blocks=4, block_size=4)   # 共 16 token
    cfg = SchedulerConfig(
        max_num_batched_tokens=1024, max_num_sequences=8,
        enable_chunked_prefill=False,
    )
    sch = Scheduler(cfg, pool)

    # 两条各 4 token（1 块/条），先 prefill
    s0 = _mk_seq(0, prompt_len=4, max_new=6, kv=_FakeKV(pool))
    s1 = _mk_seq(1, prompt_len=4, max_new=6, kv=_FakeKV(pool))
    for s in (s0, s1):
        sch.add(s)
        sch.waiting.remove(s)
        sch.running.append(s)
        s.kv.block_table.append(pool.allocator.allocate())
        s.num_computed_tokens = 4
        s.append_output(5)

    # 现在 2 块被占，2 块空闲。每步 decode 要新 token → 第 2 块用完后会触发抢占
    preempted_seen = False
    for _ in range(8):
        step = sch.schedule()
        if step.preempted:
            preempted_seen = True
            assert step.preempted[0].status == SequenceStatus.WAITING
            assert step.preempted[0].num_computed_tokens == 0   # recompute
            break
        for s, n in zip(step.seqs, step.num_new_tokens):
            if s in sch.running:
                s.num_computed_tokens += n
                # 模拟 SequenceKVCache.update：写 KV 时按需申请新块
                need = (s.num_computed_tokens + 3) // 4
                while len(s.kv.block_table) < need:
                    s.kv.block_table.append(pool.allocator.allocate())
                if s.num_computed_tokens >= s.num_tokens:
                    s.append_output(5)
    assert preempted_seen, "块池耗尽时没有触发抢占"
    assert sch.num_preemptions >= 1


def test_scheduler_decode_before_prefill():
    """同一 step 里：running 的 decode 排在等待的 prefill 前面。"""
    pool = _FakePool(num_blocks=64, block_size=4)
    cfg = SchedulerConfig(max_num_batched_tokens=64, max_num_sequences=8,
                          enable_chunked_prefill=False)
    sch = Scheduler(cfg, pool)

    running = _mk_seq(0, prompt_len=4, kv=_FakeKV(pool))
    running.kv.block_table.append(pool.allocator.allocate())
    running.num_computed_tokens = 4
    running.append_output(3)
    sch.running.append(running)

    waiting = _mk_seq(1, prompt_len=4, kv=_FakeKV(pool))
    sch.waiting.append(waiting)

    step = sch.schedule()
    assert [s.seq_id for s in step.seqs] == [0, 1]
    assert step.num_new_tokens == [1, 4]     # decode 1 个 + prefill 4 个


# ---------------------------------------------------------------------------
# 3. forward_packed 与逐条前向一致
# ---------------------------------------------------------------------------
def test_forward_packed_matches_serial_per_sequence(tiny_model_dir):
    """打包前向（3 条不同长度）的结果 == 逐条单独前向的结果。"""
    mc = ModelConfig.from_pretrained(str(tiny_model_dir))
    w = _weights(tiny_model_dir)
    ms = Qwen2ForCausalLM(mc, w, device=torch.device("cpu"))

    from miniserve.cache import BlockTable  # noqa: F401
    from miniserve.cache import PagedKVCache

    pool = PagedKVCache(mc.num_hidden_layers, mc, num_blocks=32, block_size=4,
                        dtype=torch.float32, device=torch.device("cpu"))
    torch.manual_seed(21)
    seq_lens = [5, 9, 3]
    prompts = [torch.randint(1, 256, (1, n), dtype=torch.long) for n in seq_lens]

    # 打包路径
    caches = [pool.allocate_sequence() for _ in seq_lens]
    flat = torch.cat([p[0] for p in prompts])
    cu = [0]
    for p in prompts:
        cu.append(cu[-1] + p.shape[1])
    last = [cu[i + 1] - 1 for i in range(len(seq_lens))]
    pos = torch.cat([torch.arange(n) for n in seq_lens])
    with torch.no_grad():
        packed_logits = ms.forward_packed(flat, pos, cu, caches, last)

    # 串行路径
    serial_logits = []
    pool2 = PagedKVCache(mc.num_hidden_layers, mc, num_blocks=32, block_size=4,
                         dtype=torch.float32, device=torch.device("cpu"))
    with torch.no_grad():
        for p in prompts:
            seq = pool2.allocate_sequence()
            out = ms.forward(p, cache=seq, is_prefill=True)[:, -1]
            serial_logits.append(out)
    serial_logits = torch.cat(serial_logits, dim=0)

    diff = (packed_logits - serial_logits).abs().max().item()
    assert diff < 1e-5, f"packed vs serial logits 最大差异 {diff}"


def test_forward_packed_decode_step(tiny_model_dir):
    """prefill 后再走一步 packed decode（每 seq 1 token）也要一致。"""
    mc = ModelConfig.from_pretrained(str(tiny_model_dir))
    w = _weights(tiny_model_dir)
    ms = Qwen2ForCausalLM(mc, w, device=torch.device("cpu"))
    from miniserve.cache import PagedKVCache

    pool = PagedKVCache(mc.num_hidden_layers, mc, num_blocks=32, block_size=4,
                        dtype=torch.float32, device=torch.device("cpu"))
    torch.manual_seed(22)
    prompts = [torch.randint(1, 256, (1, n), dtype=torch.long) for n in (5, 7)]

    caches = [pool.allocate_sequence() for _ in prompts]
    flat = torch.cat([p[0] for p in prompts])
    cu = [0, 5, 12]
    last = [4, 11]
    pos = torch.cat([torch.arange(n) for n in (5, 7)])
    with torch.no_grad():
        _ = ms.forward_packed(flat, pos, cu, caches, last)
        # decode step：每条喂 1 个 token
        dec_ids = torch.tensor([100, 200], dtype=torch.long)
        dec_pos = torch.tensor([5, 7], dtype=torch.long)
        packed = ms.forward_packed(dec_ids, dec_pos, [0, 1, 2], caches, [0, 1])

    # 串行对照
    pool2 = PagedKVCache(mc.num_hidden_layers, mc, num_blocks=32, block_size=4,
                         dtype=torch.float32, device=torch.device("cpu"))
    serial = []
    with torch.no_grad():
        for i, p in enumerate(prompts):
            seq = pool2.allocate_sequence()
            ms.forward(p, cache=seq, is_prefill=True)
            tok = torch.tensor([[100 if i == 0 else 200]], dtype=torch.long)
            out = ms.forward(tok, cache=seq, is_prefill=False, past_len=seq.get_seq_length())
            serial.append(out[:, -1])
    serial = torch.cat(serial, dim=0)
    assert (packed - serial).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 4. 并发下 greedy 与 HF 单请求一致（Phase 3 硬验收）
# ---------------------------------------------------------------------------
def test_concurrent_greedy_matches_hf(tiny_model_dir):
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir)).eval()
    cfg = _cfg(tiny_model_dir, max_num_batched_tokens=256, max_num_sequences=8,
               enable_chunked_prefill=False)
    engine = LLMEngine.from_weights(cfg, _weights(tiny_model_dir))

    torch.manual_seed(31)
    prompts = [torch.randint(1, 256, (1, n), dtype=torch.long)[0].tolist()
               for n in (6, 10, 4, 8, 7)]

    refs = []
    with torch.no_grad():
        for p in prompts:
            ids = torch.tensor([p])
            refs.append(hf.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids),
                max_new_tokens=12, do_sample=False, use_cache=True,
                repetition_penalty=1.0, pad_token_id=0,
            )[0, len(p):].tolist())

    # 一次把所有请求扔进去，让它们并发跑
    outs = [engine.generate([p], max_new_tokens=12)[0].token_ids for p in prompts]

    for i, (got, ref) in enumerate(zip(outs, refs)):
        assert got == ref, f"第 {i} 条并发输出与 HF 不一致:\n got={got}\n ref={ref}"

    # 一次全部并发（真正混批）也要一致
    engine2 = LLMEngine.from_weights(cfg, _weights(tiny_model_dir))
    outs2 = [o.token_ids for o in engine2.generate(prompts, max_new_tokens=12)]
    assert outs2 == refs


def test_chunked_prefill_does_not_change_output(tiny_model_dir):
    """把 chunk 切到 3 个 token 一块，输出必须与不切一致。"""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir)).eval()
    torch.manual_seed(32)
    p = torch.randint(1, 256, (1, 11), dtype=torch.long)[0].tolist()
    with torch.no_grad():
        ids = torch.tensor([p])
        ref = hf.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                          max_new_tokens=10, do_sample=False, use_cache=True,
                          repetition_penalty=1.0, pad_token_id=0)[0, len(p):].tolist()

    cfg = _cfg(tiny_model_dir, max_num_batched_tokens=64, max_num_sequences=4,
               enable_chunked_prefill=True, prefill_chunk_size=3)
    engine = LLMEngine.from_weights(cfg, _weights(tiny_model_dir))
    got = engine.generate([p], max_new_tokens=10)[0].token_ids
    assert got == ref, f"chunked prefill 改变了输出:\n got={got}\n ref={ref}"


def test_preemption_keeps_correctness(tiny_model_dir):
    """把块池压到极小强制触发抢占，结果仍与 HF 一致。"""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir)).eval()
    mc = ModelConfig.from_pretrained(str(tiny_model_dir))
    torch.manual_seed(33)
    prompts = [torch.randint(1, 256, (1, n), dtype=torch.long)[0].tolist() for n in (5, 6, 4)]

    refs = []
    with torch.no_grad():
        for p in prompts:
            ids = torch.tensor([p])
            refs.append(hf.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                    max_new_tokens=8, do_sample=False, use_cache=True,
                                    repetition_penalty=1.0, pad_token_id=0)[0, len(p):].tolist())

    cfg = _cfg(tiny_model_dir, max_num_batched_tokens=256, max_num_sequences=8,
               enable_chunked_prefill=False)
    cfg.cache.block_size = 4
    cfg.cache.num_gpu_blocks = 8      # 24 token 的块池，3 条并发要抢
    engine = LLMEngine.from_weights(cfg, _weights(tiny_model_dir))
    outs = [o.token_ids for o in engine.generate(prompts, max_new_tokens=8)]
    assert engine.scheduler.num_preemptions >= 1, "这个测试应该触发抢占"
    assert outs == refs


def test_swap_preemption_keeps_correctness(tiny_model_dir):
    """O9-b：enable_swap=True 时抢占走 swap（KV 挪 CPU、进度保留），结果仍与 HF 一致。"""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir)).eval()
    torch.manual_seed(33)
    prompts = [torch.randint(1, 256, (1, n), dtype=torch.long)[0].tolist() for n in (5, 6, 4)]

    refs = []
    with torch.no_grad():
        for p in prompts:
            ids = torch.tensor([p])
            refs.append(hf.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                    max_new_tokens=8, do_sample=False, use_cache=True,
                                    repetition_penalty=1.0, pad_token_id=0)[0, len(p):].tolist())

    cfg = _cfg(tiny_model_dir, max_num_batched_tokens=256, max_num_sequences=8,
               enable_chunked_prefill=False)
    cfg.cache.block_size = 4
    cfg.cache.num_gpu_blocks = 8
    cfg.scheduler.enable_swap = True
    engine = LLMEngine.from_weights(cfg, _weights(tiny_model_dir))
    outs = [o.token_ids for o in engine.generate(prompts, max_new_tokens=8)]
    assert engine.scheduler.num_preemptions >= 1, "这个测试应该触发抢占"
    assert outs == refs


def test_swap_out_swap_in_roundtrip(tiny_model_dir):
    """O9-b：SequenceKVCache.swap_out → swap_in 后 KV 与不 swap 的原副本逐位一致。

    直接对池做：prefill 一段 → 拷贝 logits 参考 → swap_out（块归还）→ swap_in（重新申请块）
    → 再 decode 一个 token 的 logits 必须与不 swap 的路径一致。
    """
    from miniserve.cache import PagedKVCache
    from miniserve.cache.kv_cache import SwappedKV

    mc = ModelConfig.from_pretrained(str(tiny_model_dir))
    ms = Qwen2ForCausalLM(mc, _weights(tiny_model_dir), device=torch.device("cpu"))
    torch.manual_seed(41)
    ids = torch.randint(1, 256, (1, 13), dtype=torch.long)
    tok = torch.randint(1, 256, (1, 1), dtype=torch.long)

    pool = PagedKVCache(mc.num_hidden_layers, mc, num_blocks=32, block_size=4,
                        dtype=torch.float32, device=torch.device("cpu"))
    s_ref = pool.allocate_sequence()
    s_swap = pool.allocate_sequence()
    with torch.no_grad():
        ms.forward(ids, cache=s_ref, is_prefill=True)
        ms.forward(ids, cache=s_swap, is_prefill=True)
        ref_logits = ms.forward(tok, cache=s_ref, is_prefill=False, past_len=13)[:, -1].clone()

        # 两次 allocate 占的块不同，但 swap 只是数据搬运，不代表块号变化
        data = s_swap.swap_out()
        assert isinstance(data, SwappedKV)
        assert len(s_swap.block_table) == 0, "swap_out 应释放物理块"
        assert data.seq_len == 13 and data.n_blocks == 4
        assert data.nbytes() > 0
        # 中间可能有别的 seq 把这些块拿走（这里模拟：别的 seq 占块并写脏数据）
        other = pool.allocate_sequence()
        with torch.no_grad():
            ms.forward(torch.randint(1, 256, (1, 4), dtype=torch.long),
                       cache=other, is_prefill=True)
        # 现在 swap_in：重新申请块并拷回
        s_swap.swap_in(data)
        assert s_swap.get_seq_length() == 13
        got_logits = ms.forward(tok, cache=s_swap, is_prefill=False, past_len=13)[:, -1]

    assert torch.allclose(ref_logits, got_logits, atol=1e-5), \
        f"swap_in 后 logits 不一致 max_diff={(ref_logits - got_logits).abs().max().item()}"
    s_ref.free()
    s_swap.free()
    other.free()


def test_scheduler_swap_preempt_keeps_progress():
    """O9-b：enable_swap 时抢占走 swap 路径 —— num_computed_tokens 保留、swapped_kv 非 None。"""
    from miniserve.cache import PagedKVCache

    mc = ModelConfig(num_hidden_layers=1, hidden_size=32, intermediate_size=64,
                     num_attention_heads=2, num_key_value_heads=2, vocab_size=64,
                     max_position_embeddings=128)
    pool = PagedKVCache(1, mc, num_blocks=4, block_size=4,
                        dtype=torch.float32, device=torch.device("cpu"))

    cfg = SchedulerConfig(max_num_batched_tokens=1024, max_num_sequences=8,
                          enable_chunked_prefill=False, enable_swap=True)
    sch = Scheduler(cfg, pool)

    # 两条 seq，各 1 块；块池只有 4 块。每条要 decode 到第 2 块时必然触发抢占。
    seqs = []
    for sid in range(2):
        s = Sequence(seq_id=sid, prompt_ids=[1, 2, 3, 4], max_new_tokens=16)
        s.kv = pool.allocate_sequence()
        s.kv.block_table.append(pool.allocator.allocate())
        s.kv.seq_len = 4
        s.num_computed_tokens = 4
        s.append_output(5)
        sch.running.append(s)
        seqs.append(s)

    swapped = False
    for _ in range(20):
        step = sch.schedule()
        for s, n in zip(step.seqs, step.num_new_tokens):
            s.num_computed_tokens += n
            # 模拟 SequenceKVCache.write 按需申请块
            need = (s.num_computed_tokens + 3) // 4
            while len(s.kv.block_table) < need:
                s.kv.block_table.append(pool.allocator.allocate())
            s.kv.seq_len = s.num_computed_tokens
            if s.num_computed_tokens >= s.num_tokens:
                s.append_output(5)
        for p in step.preempted:
            if p.swapped_kv is not None:
                swapped = True
                assert p.num_computed_tokens > 0, "swap 抢占应保留进度"
                assert len(p.kv.block_table) == 0
        if swapped:
            break
    assert swapped, "enable_swap=True 时抢占应走 swap 路径"
    assert sch.num_preemptions >= 1

    # 再跑一轮：swapped seq 若被重新收进 running，kv 应已 swap_in（块表非空、
    # num_computed_tokens 保留）；若仍在 waiting，则不应占着块。
    sch.schedule()
    for s in sch.running:
        if s.kv is not None:
            assert len(s.kv.block_table) > 0 or s.kv.seq_len == 0
    for p in sch.waiting:
        assert p.swapped_kv is None or len(p.kv.block_table) == 0


# ---------------------------------------------------------------------------
# 5. 吞吐：并发 vs 串行
# ---------------------------------------------------------------------------
def test_concurrent_throughput_beats_serial(tiny_model_dir):
    """8 条请求并发跑，wall time 应明显小于串行 8 条（CPU 小模型，倍数不会很大）。"""
    cfg_cb = _cfg(tiny_model_dir, max_num_batched_tokens=256, max_num_sequences=16,
                  enable_chunked_prefill=False)
    cfg_cb.cache.num_gpu_blocks = 64

    torch.manual_seed(34)
    prompts = [torch.randint(1, 256, (1, 8), dtype=torch.long)[0].tolist() for _ in range(8)]

    eng_cb = LLMEngine.from_weights(cfg_cb, _weights(tiny_model_dir))
    eng_serial = SerialLLMEngine.from_weights(cfg_cb, _weights(tiny_model_dir), paged=False)

    t0 = time.perf_counter()
    eng_cb.generate(prompts, max_new_tokens=8)
    t_cb = time.perf_counter() - t0

    t0 = time.perf_counter()
    eng_serial.generate(prompts, max_new_tokens=8)
    t_serial = time.perf_counter() - t0

    print(f"\n[吞吐] 并发 {t_cb:.3f}s vs 串行 {t_serial:.3f}s  →  {t_serial/t_cb:.2f}x")
    assert t_cb < t_serial, f"并发没有比串行快: cb={t_cb:.4f}s serial={t_serial:.4f}s"

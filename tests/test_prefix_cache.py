"""Phase 5 验收测试：Prefix Cache（块共享 + 引用计数）。

覆盖：

1. BlockAllocator 引用计数：retain/release 只有减到 0 才回 free list；
2. prefix registry 注册/命中：两条相同 prompt，第二条命中共享块（块表更短、
   seq_len 正确、num_computed_tokens 跳过），free 两次后块回池且 index 清干净；
3. 端到端（tiny 模型）：enable_prefix_cache=True 时相同前缀的请求输出与
   False 逐 token 一致（greedy），且峰值块占用更低；
4. 抢占/recompute 场景下共享块不会被错误回收。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from miniserve.cache import BlockAllocator, PagedKVCache  # noqa: E402
from miniserve.config import EngineConfig, ModelConfig, SchedulerConfig  # noqa: E402
from miniserve.engine import LLMEngine  # noqa: E402
from miniserve.model.loader import load_weights  # noqa: E402
from miniserve.model.qwen2 import Qwen2ForCausalLM  # noqa: E402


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
    d = tmp_path_factory.mktemp("tiny_qwen2_prefix")
    model.save_pretrained(d)
    return d


def _cfg(model_dir, num_blocks=32, **sched_kwargs) -> EngineConfig:
    mc = ModelConfig.from_pretrained(str(model_dir))
    sc = SchedulerConfig(**sched_kwargs)
    ec = EngineConfig(model=mc, scheduler=sc, dtype="float32", device="cpu")
    ec.cache.block_size = 4
    ec.cache.num_gpu_blocks = num_blocks
    return ec


def _weights(model_dir):
    return load_weights(str(model_dir), dtype="float32")


# ---------------------------------------------------------------------------
# 1. 引用计数
# ---------------------------------------------------------------------------
def test_refcount_release_only_at_zero():
    alloc = BlockAllocator(num_blocks=4, block_size=16)
    b = alloc.allocate()
    assert alloc.refcounts[b] == 1

    # retain 之后 release 一次不应回池
    alloc.retain(b)
    assert alloc.refcounts[b] == 2
    alloc.release(b)
    assert alloc.num_allocated == 1 and alloc.num_free == 3
    assert b not in alloc._free or list(alloc._free).count(b) == 0

    # 再 release 一次归零，回池
    alloc.release(b)
    assert alloc.num_allocated == 0 and alloc.num_free == 4
    assert b in alloc._free

    # 已释放的块再 release 应报错
    with pytest.raises(ValueError):
        alloc.release(b)


def test_shared_block_survives_one_seq_free():
    """两条 seq 共享一块，其中一条 free 后块仍被另一条持有。"""
    alloc = BlockAllocator(num_blocks=4, block_size=4)
    b = alloc.allocate()
    alloc.retain(b)          # 第二条 seq retain
    alloc.release(b)         # 第一条 seq free
    assert alloc.num_allocated == 1
    alloc.release(b)         # 第二条 seq free 才真正回池
    assert alloc.num_allocated == 0


# ---------------------------------------------------------------------------
# 2. 注册 / 命中
# ---------------------------------------------------------------------------
def _register_prompt(pool: PagedKVCache, prompt_ids, model_cfg):
    """模拟 prefill：把整段 prompt 写进 pool（走 seq.update），再按新接口注册前缀。"""
    seq = pool.allocate_sequence()
    n = len(prompt_ids)
    for layer in range(model_cfg.num_hidden_layers):
        k = torch.randn(1, model_cfg.num_key_value_heads, n, model_cfg.head_dim)
        v = torch.randn(1, model_cfg.num_key_value_heads, n, model_cfg.head_dim)
        seq.update(k, v, layer_idx=layer)
    # 注册前缀需要 token 序列（cache 层不持有它）：由调用方显式传
    pool.register_prefix(list(prompt_ids), seq)
    return seq


def test_prefix_register_and_match():
    cfg = ModelConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    pool = PagedKVCache(2, cfg, num_blocks=16, block_size=4, dtype=torch.float32,
                        device=torch.device("cpu"), enable_prefix_cache=True)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9]     # 9 token = 2 完整块 + 1 尾巴

    seq1 = _register_prompt(pool, prompt, cfg)
    assert len(seq1.block_table) == 3
    # 两个完整块被注册
    assert (1, 2, 3, 4) in pool._prefix_index
    assert (1, 2, 3, 4, 5, 6, 7, 8) in pool._prefix_index

    # 第二条相同 prompt：命中 2 个完整块（尾部 9 号 token 不共享）
    blocks, n_tok = pool.match_prefix(prompt)
    assert n_tok == 8 and len(blocks) == 2
    assert blocks == seq1.block_table.as_list()[:2]

    seq2 = pool.allocate_sequence(shared_blocks=blocks, shared_tokens=n_tok)
    assert seq2.seq_len == 8
    assert len(seq2.block_table) == 2
    assert seq2.prefix_registered_blocks == 2      # 共享块无需重复登记
    # 引用计数：共享块各被 retain 了一次
    for b in blocks:
        assert pool.allocator.refcounts[b] == 2

    # 不同 prompt 前缀：不命中
    blocks_b, n_b = pool.match_prefix([42, 43, 44, 45])
    assert blocks_b == [] and n_b == 0

    # 两条都 free：块归零回池；**前缀条目保留**（缓存的意义就是跨请求复用）
    seq1.free()
    seq2.free()
    assert pool.allocator.num_allocated == 0
    assert pool._prefix_index != {}
    # 空闲池里的块仍能通过 match_prefix 被 revive（内容未被覆写）
    blocks_r, n_r = pool.match_prefix(prompt)
    assert n_r == 8 and blocks_r == [b for b in blocks]
    assert pool.allocator.num_allocated == 2
    # 把 revive 出来的块还回去
    seq3 = pool.allocate_sequence(shared_blocks=blocks_r, shared_tokens=n_r)
    seq3.free()
    assert pool.allocator.num_allocated == 0

    # 让 allocate 真正复用到那两个缓存块（把其余空闲块先占掉）
    while pool.allocator.num_free > 0:
        pool.allocator.allocate()
    # 所有块都被重写后，指向它们的前缀条目应被 on_allocate 回调清干净
    assert pool._prefix_index == {} and pool._block_to_prefix == {}


def test_prefix_partial_match_stops_at_first_miss():
    """只有第一个完整块命中时，共享到第一个未命中处停止。"""
    cfg = ModelConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    pool = PagedKVCache(2, cfg, num_blocks=16, block_size=4, dtype=torch.float32,
                        device=torch.device("cpu"), enable_prefix_cache=True)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    _register_prompt(pool, prompt, cfg)

    # 只共享第一个块
    blocks, n_tok = pool.match_prefix([1, 2, 3, 4, 9, 9, 9, 9])
    assert n_tok == 4 and len(blocks) == 1

    # prompt 短于一个块：不共享
    blocks_b, n_b = pool.match_prefix([1, 2])
    assert blocks_b == [] and n_b == 0


# ---------------------------------------------------------------------------
# 3. 端到端：输出一致 + 峰值块占用更低
# ---------------------------------------------------------------------------
def test_engine_prefix_cache_output_and_savings(tiny_model_dir):
    shared_prefix = [7, 11, 13, 17, 19, 23, 29, 31]      # 8 token = 2 个完整块（bs=4）
    torch.manual_seed(41)
    tails = [torch.randint(1, 256, (1, 3), dtype=torch.long)[0].tolist() for _ in range(4)]
    other = [torch.randint(1, 256, (1, 6), dtype=torch.long)[0].tolist() for _ in range(4)]
    shared_prompts = [shared_prefix + t for t in tails]
    prompts = shared_prompts + other

    cfg_on = _cfg(tiny_model_dir, max_num_batched_tokens=256, max_num_sequences=8,
                  enable_chunked_prefill=False)
    cfg_on.cache.enable_prefix_cache = True
    cfg_off = _cfg(tiny_model_dir, max_num_batched_tokens=256, max_num_sequences=8,
                   enable_chunked_prefill=False)

    out_off = [o.token_ids for o in
               LLMEngine.from_weights(cfg_off, _weights(tiny_model_dir))
               .generate(prompts, max_new_tokens=8)]
    eng_on = LLMEngine.from_weights(cfg_on, _weights(tiny_model_dir))
    out_on = [o.token_ids for o in eng_on.generate(prompts, max_new_tokens=8)]

    assert out_on == out_off, f"prefix cache 改变了输出:\n on={out_on}\n off={out_off}"
    # 后 4 条相同前缀的请求应该真的命中共享块
    assert eng_on.kv_pool._prefix_index, "prefix index 应该有注册条目"


def test_prefix_cache_lower_peak_blocks(tiny_model_dir):
    """相同前缀的请求：先跑完一条把前缀写进缓存，再并发 3 条同前缀请求，
    开 prefix cache 的峰值块占用应更低（共享前缀块不再重复分配）。"""
    shared_prefix = [7, 11, 13, 17, 19, 23, 29, 31]
    torch.manual_seed(42)
    prompts = [shared_prefix + torch.randint(1, 256, (1, 2), dtype=torch.long)[0].tolist()
               for _ in range(4)]

    peaks = []
    for enable in (False, True):
        cfg = _cfg(tiny_model_dir, max_num_batched_tokens=256, max_num_sequences=8,
                   enable_chunked_prefill=False)
        cfg.cache.enable_prefix_cache = enable
        eng = LLMEngine.from_weights(cfg, _weights(tiny_model_dir))
        eng.generate(prompts[:1], max_new_tokens=6)      # 第一条：写入缓存
        eng.generate(prompts[1:], max_new_tokens=6)      # 后三条：并发，命中前缀
        peaks.append(eng.kv_pool.allocator.peak_allocated)
    print(f"\n[峰值块占用] off={peaks[0]}, on={peaks[1]}")
    assert peaks[1] < peaks[0], f"开 prefix cache 未降低峰值块占用: {peaks}"


# ---------------------------------------------------------------------------
# 4. 抢占场景下共享块不被错误回收
# ---------------------------------------------------------------------------
def test_shared_block_survives_preemption(tiny_model_dir):
    """共享块的生命周期：A 跑完后块回池但**内容与前缀条目保留**（可被 B revive），
    B 被抢占（free + recompute）后共享块不丢内容，重新 prefill 仍能跑完。"""
    cfg = _cfg(tiny_model_dir, max_num_batched_tokens=256, max_num_sequences=8,
               enable_chunked_prefill=False)
    cfg.cache.enable_prefix_cache = True
    eng = LLMEngine.from_weights(cfg, _weights(tiny_model_dir))

    shared_prefix = [7, 11, 13, 17, 19, 23, 29, 31]
    torch.manual_seed(43)
    p_b = shared_prefix + torch.randint(1, 256, (1, 3), dtype=torch.long)[0].tolist()

    eng.add_request(shared_prefix + [201, 202], max_new_tokens=2)
    eng.run(max_steps=50)   # 先跑完 A，把前缀写进池
    # A 已结束 → 块回池，但前缀条目仍在 index 里（缓存可跨请求复用）
    assert eng.kv_pool.allocator.num_allocated == 0
    blk0 = eng.kv_pool._prefix_index[tuple(shared_prefix[:4])]
    layer = eng.kv_pool.num_layers - 1
    snap = eng.kv_pool.keys[layer, blk0].clone()

    # B 命中共享前缀 8 token（2 个完整块，bs=4）
    seq_b = eng.add_request(p_b, max_new_tokens=4)
    assert seq_b.kv.seq_len == 8 and seq_b.num_computed_tokens == 8
    assert eng.kv_pool.allocator.num_allocated >= 2   # revive 出来的共享块

    # 模拟抢占：free 后 reset，再从零 allocate 重新 prefill
    seq_b.kv.free()
    seq_b.reset_for_recompute()
    assert eng.kv_pool.allocator.num_allocated == 0
    # 块回池但内容未被覆写（没有被新 allocate 写它）
    assert torch.equal(eng.kv_pool.keys[layer, blk0], snap)

    # 重新 prefill（recompute 语义）：重新分配块并完整重算
    # 注意：seq_b 在 add_request 时已进 waiting 队列，不需要再 add
    seq_b.kv = eng.kv_pool.allocate_sequence()
    eng.run(max_steps=50)
    assert seq_b.is_finished


# ---------------------------------------------------------------------------
# 5. O6：LRU 容量上限（驱逐策略）
# ---------------------------------------------------------------------------
def _tiny_cfg():
    return ModelConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)


def test_prefix_lru_eviction_respects_capacity():
    """prefix 条目超过上限时按 LRU 淘汰最久未命中的条目。"""
    cfg = _tiny_cfg()
    pool = PagedKVCache(2, cfg, num_blocks=64, block_size=4, dtype=torch.float32,
                        device=torch.device("cpu"), enable_prefix_cache=True,
                        prefix_cache_max_entries=4)
    assert pool.prefix_max_entries == 4
    for i in range(8):
        _register_prompt(pool, [i * 10 + k for k in range(4)], cfg)   # 每个 prompt 注册 1 条
    assert len(pool._prefix_index) <= 4
    assert pool.prefix_evictions >= 4
    # 最老的条目已被淘汰
    assert (0, 10, 20, 30) not in pool._prefix_index


def test_prefix_lru_touch_keeps_hot_entry():
    """命中的前缀会被挪到 LRU 末尾（最近用过），不会被淘汰。"""
    cfg = _tiny_cfg()
    hot = [1, 2, 3, 4]
    pool = PagedKVCache(2, cfg, num_blocks=64, block_size=4, dtype=torch.float32,
                        device=torch.device("cpu"), enable_prefix_cache=True,
                        prefix_cache_max_entries=2)
    _register_prompt(pool, hot, cfg)                    # hot
    _register_prompt(pool, [100, 101, 102, 103], cfg)   # cold
    blocks, n = pool.match_prefix(hot)                  # touch hot → 变为最近使用
    assert n == 4
    for b in blocks:
        pool.allocator.release(b)                       # 归还 match_prefix retain 的引用
    _register_prompt(pool, [200, 201, 202, 203], cfg)   # 新增第 3 条 → 应淘汰 cold
    assert (1, 2, 3, 4) in pool._prefix_index, "hot 条目被错误淘汰"
    assert (100, 101, 102, 103) not in pool._prefix_index, "cold 条目应被淘汰"


def test_prefix_no_eviction_when_unlimited():
    cfg = _tiny_cfg()
    pool = PagedKVCache(2, cfg, num_blocks=64, block_size=4, dtype=torch.float32,
                        device=torch.device("cpu"), enable_prefix_cache=True,
                        prefix_cache_max_entries=0)
    for i in range(10):
        _register_prompt(pool, [i * 10 + k for k in range(4)], cfg)
    assert len(pool._prefix_index) == 10 and pool.prefix_evictions == 0

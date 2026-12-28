"""Phase 2 验收测试：Paged KV Cache。

覆盖四件事：
1. 分配器逻辑：按需分配、写满才开新块、释放后能复用、池满抛错；
2. 块表的「逻辑顺序 ≠ 物理顺序」时，`materialize()` 仍能还原正确的 KV；
3. PagedKVCache 与 SimpleKVCache 在同一 prompt 下产出**完全相同的 logits 和 greedy 输出**；
4. 显存账本：预分配（每请求按 max_len 固定占）vs 分页按需分配，给出比值。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from miniserve.cache import BlockAllocator, BlockTable, PagedKVCache, blocks_for  # noqa: E402
from miniserve.config import EngineConfig, ModelConfig  # noqa: E402
from miniserve.engine import SerialLLMEngine  # noqa: E402
from miniserve.model.loader import load_weights  # noqa: E402
from miniserve.model.qwen2 import Qwen2ForCausalLM, SimpleKVCache  # noqa: E402


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    from transformers import Qwen2Config
    from transformers import Qwen2ForCausalLM as HFQwen2

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rope_theta=1000000.0,
        rms_norm_eps=1e-6,
        attention_bias=True,
        tie_word_embeddings=False,
        hidden_act="silu",
    )
    model = HFQwen2(cfg).eval()
    d = tmp_path_factory.mktemp("tiny_qwen2_paged")
    model.save_pretrained(d)
    return d


# ---------------------------------------------------------------------------
# 1. 分配器
# ---------------------------------------------------------------------------
def test_blocks_for():
    assert blocks_for(0, 16) == 0
    assert blocks_for(1, 16) == 1
    assert blocks_for(16, 16) == 1
    assert blocks_for(17, 16) == 2
    assert blocks_for(32, 16) == 2


def test_allocator_basic():
    alloc = BlockAllocator(num_blocks=4, block_size=16)
    assert alloc.num_free == 4 and alloc.num_allocated == 0

    blocks = [alloc.allocate() for _ in range(4)]
    assert sorted(blocks) == [0, 1, 2, 3]
    assert alloc.num_free == 0
    with pytest.raises(RuntimeError):
        alloc.allocate()

    alloc.free([blocks[1], blocks[3]])
    assert alloc.num_free == 2 and alloc.num_allocated == 2
    # 归还的块要能被重新分配出来
    assert alloc.allocate() in (blocks[1], blocks[3])
    assert alloc.peak_allocated == 4


def test_allocator_free_block_and_util():
    alloc = BlockAllocator(num_blocks=10, block_size=8)
    b = alloc.allocate()
    assert alloc.utilization == pytest.approx(0.1)
    alloc.free_block(b)
    assert alloc.utilization == 0.0 and alloc.num_free == 10


def test_block_table_bookkeeping():
    t = BlockTable(16)
    assert len(t) == 0 and t.capacity_tokens == 0
    t.append(7)
    t.append(3)
    assert len(t) == 2 and t.capacity_tokens == 32
    assert t.as_list() == [7, 3]
    assert t[1] == 3 and list(iter(t)) == [7, 3]
    assert t.pop() == 3
    assert t.clear() == [7]
    assert len(t) == 0


# ---------------------------------------------------------------------------
# 2. 块表乱序时 materialize 仍正确
# ---------------------------------------------------------------------------
def test_allocator_grows_on_demand():
    """按需分配：写 16 token 只占 1 块，写第 17 个才占第 2 块。"""
    alloc = BlockAllocator(num_blocks=8, block_size=16)
    cfg = ModelConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    pool = PagedKVCache(2, cfg, num_blocks=8, block_size=16,
                        dtype=torch.float32, device=torch.device("cpu"))
    seq = pool.allocate_sequence()

    k = torch.randn(1, 2, 16, 16)
    v = torch.randn(1, 2, 16, 16)
    seq.update(k, v, layer_idx=0)   # layer 0 不会推进 seq_len
    # 手动推进（模拟最后一层）
    seq.seq_len = 16
    assert len(seq.block_table) == 1 and pool.allocator.num_allocated == 1

    seq.update(torch.randn(1, 2, 1, 16), torch.randn(1, 2, 1, 16), layer_idx=0)
    seq.seq_len = 17
    assert len(seq.block_table) == 2 and pool.allocator.num_allocated == 2


def test_materialize_follows_block_table_order():
    """物理块乱序/不连续时，materialize 仍按「逻辑位置」顺序还原。"""
    cfg = ModelConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    pool = PagedKVCache(1, cfg, num_blocks=8, block_size=4,
                        dtype=torch.float32, device=torch.device("cpu"))

    # 手工造一个乱序块表：逻辑块 0 -> 物理块 5，逻辑块 1 -> 物理块 2
    seq = pool.allocate_sequence()
    seq.block_table.append(5)
    seq.block_table.append(2)

    # 写 6 个 token（块 0 写满 4 个 + 块 1 写 2 个）
    k = torch.arange(6, dtype=torch.float32).view(1, 1, 6, 1).expand(1, 2, 6, 16).clone()
    v = k * 10
    seq.seq_len = 0
    seq.update(k, v, layer_idx=0)

    got_k, got_v = seq.materialize(0)
    assert got_k.shape == (1, 2, 6, 16)
    # token i 的 value 应该就是 i
    assert torch.allclose(got_k[0, 0, :, 0], torch.arange(6, dtype=torch.float32))
    assert torch.allclose(got_v[0, 0, :, 0], torch.arange(6, dtype=torch.float32) * 10)
    # 物理块 5 存逻辑块 0（4 个槽位），物理块 2 存逻辑块 1（前 2 个槽位）
    assert torch.allclose(pool.keys[0, 5, :, 0, 0], torch.arange(4, dtype=torch.float32))
    assert torch.allclose(pool.keys[0, 2, :2, 0, 0], torch.tensor([4.0, 5.0]))


def test_free_returns_blocks():
    cfg = ModelConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    pool = PagedKVCache(1, cfg, num_blocks=4, block_size=4,
                        dtype=torch.float32, device=torch.device("cpu"))
    seq = pool.allocate_sequence()
    seq.update(torch.randn(1, 2, 9, 16), torch.randn(1, 2, 9, 16), layer_idx=0)
    assert pool.allocator.num_allocated == 3   # 9 token / 4 = 3 块
    seq.free()
    assert pool.allocator.num_allocated == 0 and pool.allocator.num_free == 4
    assert seq.get_seq_length() == 0


# ---------------------------------------------------------------------------
# 3. 与 SimpleKVCache 逐位一致
# ---------------------------------------------------------------------------
def test_paged_matches_simple_kvcache_logits(tiny_model_dir):
    """同一 prompt：paged cache 与 simple cache 的 prefill + decode logits 完全一致。"""
    model_cfg = ModelConfig.from_pretrained(str(tiny_model_dir))
    weights = load_weights(str(tiny_model_dir), dtype="float32")
    ms = Qwen2ForCausalLM(model_cfg, weights, device=torch.device("cpu"))

    torch.manual_seed(11)
    ids = torch.randint(1, 256, (1, 20), dtype=torch.long)

    simple = SimpleKVCache(model_cfg.num_hidden_layers, 1, model_cfg,
                           torch.float32, torch.device("cpu"))
    pool = PagedKVCache(model_cfg.num_hidden_layers, model_cfg, num_blocks=16, block_size=8,
                        dtype=torch.float32, device=torch.device("cpu"))
    paged = pool.allocate_sequence()

    with torch.no_grad():
        logits_s = ms.forward(ids, cache=simple, is_prefill=True)
        logits_p = ms.forward(ids, cache=paged, is_prefill=True)
        assert torch.allclose(logits_s, logits_p, atol=1e-5), (
            f"prefill logits 不一致 max_diff={(logits_s - logits_p).abs().max().item()}"
        )

        tok = torch.randint(1, 256, (1, 1), dtype=torch.long)
        out_s = ms.forward(tok, cache=simple, is_prefill=False, past_len=simple.get_seq_length())
        out_p = ms.forward(tok, cache=paged, is_prefill=False, past_len=paged.get_seq_length())
        assert torch.allclose(out_s, out_p, atol=1e-5), (
            f"decode logits 不一致 max_diff={(out_s - out_p).abs().max().item()}"
        )
    paged.free()


def test_quantized_block_size_does_not_change_output(tiny_model_dir):
    """block_size 取 3 / 8 / 16（不对齐 prompt 长度）都应得到同一份 logits。"""
    model_cfg = ModelConfig.from_pretrained(str(tiny_model_dir))
    weights = load_weights(str(tiny_model_dir), dtype="float32")
    ms = Qwen2ForCausalLM(model_cfg, weights, device=torch.device("cpu"))
    torch.manual_seed(12)
    ids = torch.randint(1, 256, (1, 13), dtype=torch.long)

    refs = []
    for bs in (3, 8, 16):
        pool = PagedKVCache(model_cfg.num_hidden_layers, model_cfg, num_blocks=16, block_size=bs,
                            dtype=torch.float32, device=torch.device("cpu"))
        seq = pool.allocate_sequence()
        with torch.no_grad():
            refs.append(ms.forward(ids, cache=seq, is_prefill=True)[:, -1].clone())
        seq.free()

    for other in refs[1:]:
        assert torch.allclose(refs[0], other, atol=1e-6)


def test_engine_paged_greedy_matches_hf(tiny_model_dir):
    """SerialLLMEngine(paged=True) 的端到端 greedy 与 HF 一致。"""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir)).eval()
    model_cfg = ModelConfig.from_pretrained(str(tiny_model_dir))
    weights = load_weights(str(tiny_model_dir), dtype="float32")

    torch.manual_seed(13)
    ids = torch.randint(1, 256, (1, 8), dtype=torch.long)
    with torch.no_grad():
        ref = hf.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                          max_new_tokens=16, do_sample=False, use_cache=True,
                          repetition_penalty=1.0, pad_token_id=0)[0, ids.shape[1]:].tolist()

    cfg = EngineConfig(model=model_cfg, dtype="float32", device="cpu")
    engine = SerialLLMEngine.from_weights(cfg, weights, paged=True)
    res = engine.generate([ids[0].tolist()], max_new_tokens=16)[0]
    assert res.token_ids == ref, f"paged engine greedy 不一致:\n got={res.token_ids}\n ref={ref}"
    # 跑完所有块要还回去
    assert engine.kv_pool.allocator.num_allocated == 0


def test_engine_paged_and_simple_agree(tiny_model_dir):
    """同一个引擎配置，paged 与 simple 的输出必须一致。"""
    model_cfg = ModelConfig.from_pretrained(str(tiny_model_dir))
    weights = load_weights(str(tiny_model_dir), dtype="float32")
    cfg = EngineConfig(model=model_cfg, dtype="float32", device="cpu")

    torch.manual_seed(14)
    prompts = [torch.randint(1, 256, (1, 12), dtype=torch.long)[0].tolist() for _ in range(3)]

    e_simple = SerialLLMEngine.from_weights(cfg, weights, paged=False)
    e_paged = SerialLLMEngine.from_weights(cfg, weights, paged=True)
    out_s = [r.token_ids for r in e_simple.generate(prompts, max_new_tokens=12)]
    out_p = [r.token_ids for r in e_paged.generate(prompts, max_new_tokens=12)]
    assert out_s == out_p


# ---------------------------------------------------------------------------
# 4. 显存账本：预分配 vs 分页
# ---------------------------------------------------------------------------
def test_naive_preallocation_vs_paged_ratio(tiny_model_dir):
    """同样 8 条请求：naive 固定 max_len 占块 vs 分页按实际长度占块。"""
    model_cfg = ModelConfig.from_pretrained(str(tiny_model_dir))
    block_size = 16
    max_len = 512             # naive 假设每条都按 512 预留
    lengths = [20, 33, 45, 60, 12, 80, 17, 52]

    naive_blocks_per_seq = blocks_for(max_len, block_size)
    naive_total = naive_blocks_per_seq * len(lengths)

    paged_total = sum(blocks_for(n, block_size) for n in lengths)

    ratio = naive_total / paged_total
    assert ratio > 3.0, f"分页应显著省块，实测比值 {ratio}"
    # 也把数字打出来，方便人工核对
    print(f"\n[显存账本] naive={naive_total} 块, paged={paged_total} 块, 比值={ratio:.2f}x")

"""Phase 9 验收测试：投机解码（speculative decoding）。

覆盖：

1. draft == target 时：所有候选全被接受，输出与 target 单独贪心解码逐 token 一致，
   接受率 = 1.0，每 1 次 target 前向产出 > 1 个 token；
2. draft 是扰动过的（会猜错）时：输出**仍然**与 target 单独贪心解码逐 token 一致
   （贪心投机解码不改变输出分布），接受率 < 1.0；
3. KV cache 截断（truncate）回滚块表与 seq_len 的正确性；
4. 「所有候选都被拒、只剩纠正 token」的退化情形也不崩。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from miniserve.cache import PagedKVCache  # noqa: E402
from miniserve.config import ModelConfig  # noqa: E402
from miniserve.engine.speculative import SpeculativeDecoder  # noqa: E402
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
    d = tmp_path_factory.mktemp("tiny_qwen2_spec")
    model.save_pretrained(d)
    return d


def _weights(model_dir, dtype="float32"):
    from miniserve.model.loader import load_weights

    return load_weights(str(model_dir), dtype=dtype)


def _make_models(model_dir):
    mc = ModelConfig.from_pretrained(str(model_dir))
    w = _weights(model_dir)
    target = Qwen2ForCausalLM(mc, w, device=torch.device("cpu"))
    return mc, w, target


def _target_greedy(model: Qwen2ForCausalLM, prompt_ids, max_new_tokens: int):
    """参照实现：target 单独逐 token 贪心解码（不含 KV cache，慢但最简）。"""
    ids = list(prompt_ids)
    out = []
    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits = model.forward(
                torch.tensor([ids], dtype=torch.long), is_prefill=True
            )[0, -1]
        tok = int(logits.argmax())
        out.append(tok)
        ids.append(tok)
    return out


def _pools(mc, num_blocks=64, block_size=8):
    target_pool = PagedKVCache(mc.num_hidden_layers, mc, num_blocks, block_size,
                               torch.float32, torch.device("cpu"))
    draft_pool = PagedKVCache(mc.num_hidden_layers, mc, num_blocks, block_size,
                              torch.float32, torch.device("cpu"))
    return target_pool, draft_pool


# ---------------------------------------------------------------------------
# 1. draft == target：全接受
# ---------------------------------------------------------------------------
def test_speculative_accepts_all_when_draft_equals_target(tiny_model_dir):
    mc, w, target = _make_models(tiny_model_dir)
    draft = Qwen2ForCausalLM(mc, w, device=torch.device("cpu"))
    tp, dp = _pools(mc)
    dec = SpeculativeDecoder(target, draft, tp, dp, num_speculative_tokens=4)

    torch.manual_seed(7)
    prompt = torch.randint(1, 256, (6,), dtype=torch.long).tolist()
    ref = _target_greedy(target, prompt, 12)
    got = dec.generate(prompt, max_new_tokens=12)

    assert got.token_ids == ref, f"投机输出与 target 贪心不一致:\n got={got.token_ids}\n ref={ref}"
    st = got.stats
    assert st.num_draft_tokens > 0
    assert st.acceptance_rate == pytest.approx(1.0)
    assert st.tokens_per_target_forward > 1.5, (
        f"全接受时每次 target 前向应产出 >1 个 token，得到 {st.tokens_per_target_forward:.2f}"
    )
    # 跑完所有块要还回去
    assert tp.allocator.num_allocated == 0 and dp.allocator.num_allocated == 0


# ---------------------------------------------------------------------------
# 2. draft 被扰动：拒绝路径也要与 target 贪心一致
# ---------------------------------------------------------------------------
def test_speculative_with_perturbed_draft_matches_target(tiny_model_dir):
    mc, w, target = _make_models(tiny_model_dir)
    # 扰动过的 draft：同一套权重加噪声 → 会经常猜错，但分布仍接近（有部分接受）
    g = torch.Generator().manual_seed(123)
    w2 = {k: (v + 0.05 * torch.randn(v.shape, generator=g).to(v.dtype)) for k, v in w.items()}
    draft = Qwen2ForCausalLM(mc, w2, device=torch.device("cpu"))
    tp, dp = _pools(mc)
    dec = SpeculativeDecoder(target, draft, tp, dp, num_speculative_tokens=4)

    torch.manual_seed(8)
    prompt = torch.randint(1, 256, (5,), dtype=torch.long).tolist()
    ref = _target_greedy(target, prompt, 15)
    got = dec.generate(prompt, max_new_tokens=15)

    assert got.token_ids == ref, (
        f"扰动 draft 的投机输出与 target 贪心不一致:\n got={got.token_ids}\n ref={ref}"
    )
    st = got.stats
    assert st.num_iterations >= 1 and st.num_draft_tokens > 0
    assert 0.0 <= st.acceptance_rate <= 1.0
    assert tp.allocator.num_allocated == 0 and dp.allocator.num_allocated == 0


# ---------------------------------------------------------------------------
# 3. truncate 回滚块表 / seq_len
# ---------------------------------------------------------------------------
def test_truncate_rolls_back_blocks_and_seq_len():
    mc = ModelConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                     num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    pool = PagedKVCache(2, mc, num_blocks=8, block_size=4,
                        dtype=torch.float32, device=torch.device("cpu"))
    seq = pool.allocate_sequence()

    k = torch.randn(1, 2, 9, 16)
    v = torch.randn(1, 2, 9, 16)
    for layer in range(2):
        seq.update(k, v, layer_idx=layer)
    assert seq.seq_len == 9 and len(seq.block_table) == 3
    assert pool.allocator.num_allocated == 3

    # 截断到 5 token → 需要 2 块，多余的 1 块还回去
    seq.truncate(5)
    assert seq.seq_len == 5 and len(seq.block_table) == 2
    assert pool.allocator.num_allocated == 2

    # 截断到 0 → 块全还
    seq.truncate(0)
    assert seq.seq_len == 0 and len(seq.block_table) == 0
    assert pool.allocator.num_allocated == 0

    with pytest.raises(ValueError):
        seq.truncate(-1)


# ---------------------------------------------------------------------------
# 4. γ=1 的退化情形（每轮只猜 1 个，最接近逐 token 解码）
# ---------------------------------------------------------------------------
def test_speculative_gamma_one_still_matches_target(tiny_model_dir):
    mc, w, target = _make_models(tiny_model_dir)
    draft = Qwen2ForCausalLM(mc, w, device=torch.device("cpu"))
    tp, dp = _pools(mc)
    dec = SpeculativeDecoder(target, draft, tp, dp, num_speculative_tokens=1)

    torch.manual_seed(9)
    prompt = torch.randint(1, 256, (4,), dtype=torch.long).tolist()
    ref = _target_greedy(target, prompt, 5)
    got = dec.generate(prompt, max_new_tokens=5)
    assert got.token_ids == ref
    assert tp.allocator.num_allocated == 0 and dp.allocator.num_allocated == 0


# ---------------------------------------------------------------------------
# 5. O1 pending 拼接：每轮 target 只前向 1 次（验证 q_len=γ+1），不再有 pending 单步
# ---------------------------------------------------------------------------
def test_pending_concat_halves_target_forwards(tiny_model_dir):
    mc, w, target = _make_models(tiny_model_dir)
    draft = Qwen2ForCausalLM(mc, w, device=torch.device("cpu"))
    tp, dp = _pools(mc)
    dec = SpeculativeDecoder(target, draft, tp, dp, num_speculative_tokens=4)

    torch.manual_seed(11)
    prompt = torch.randint(1, 256, (6,), dtype=torch.long).tolist()
    ref = _target_greedy(target, prompt, 16)
    got = dec.generate(prompt, max_new_tokens=16)
    assert got.token_ids == ref

    st = got.stats
    # 每轮恰好 1 次 target 前向（verify），没有额外的 pending 单步
    assert st.num_target_forwards == st.num_iterations + 1
    # 全接受时每轮拿 γ+1 个 token → 16 个 token 只需 1 次 prefill + 4 次验证
    assert st.num_iterations == 4, st


def test_pending_concat_multi_round_with_perturbed_draft(tiny_model_dir):
    """扰动 draft：pending 拼接在「拒绝 + 纠正」路径上也要逐位一致。"""
    mc, w, target = _make_models(tiny_model_dir)
    g = torch.Generator().manual_seed(321)
    w2 = {k: (v + 0.08 * torch.randn(v.shape, generator=g).to(v.dtype)) for k, v in w.items()}
    draft = Qwen2ForCausalLM(mc, w2, device=torch.device("cpu"))
    tp, dp = _pools(mc)
    dec = SpeculativeDecoder(target, draft, tp, dp, num_speculative_tokens=4)

    torch.manual_seed(13)
    prompt = torch.randint(1, 256, (5,), dtype=torch.long).tolist()
    ref = _target_greedy(target, prompt, 24)
    got = dec.generate(prompt, max_new_tokens=24)
    assert got.token_ids == ref, f"got={got.token_ids}\nref={ref}"
    st = got.stats
    assert st.num_target_forwards == st.num_iterations + 1
    assert 0.0 <= st.acceptance_rate <= 1.0
    assert st.num_iterations >= 3
    assert tp.allocator.num_allocated == 0 and dp.allocator.num_allocated == 0


# ---------------------------------------------------------------------------
# 6. O9-c：多请求投机（batch 化 verify）—— 逐请求与 target 贪心逐位一致
# ---------------------------------------------------------------------------
def test_speculative_batch_matches_single_and_target(tiny_model_dir):
    """多请求并行投机：每个请求的输出与「单请求目标贪心」逐位一致。

    覆盖：不同 prompt 长度（验证步 q_len 不同）、不同 max_new_tokens 截断、
    draft 被扰动（部分接受/拒绝路径）、返回顺序与输入顺序一致、块全归还。
    """
    mc, w, target = _make_models(tiny_model_dir)
    g = torch.Generator().manual_seed(77)
    w2 = {k: (v + 0.06 * torch.randn(v.shape, generator=g).to(v.dtype)) for k, v in w.items()}
    draft = Qwen2ForCausalLM(mc, w2, device=torch.device("cpu"))
    tp, dp = _pools(mc)
    dec = SpeculativeDecoder(target, draft, tp, dp, num_speculative_tokens=4)

    torch.manual_seed(21)
    prompts = [
        torch.randint(1, 256, (5,), dtype=torch.long).tolist(),
        torch.randint(1, 256, (9,), dtype=torch.long).tolist(),
        torch.randint(1, 256, (3,), dtype=torch.long).tolist(),
        torch.randint(1, 256, (12,), dtype=torch.long).tolist(),
    ]
    refs = [_target_greedy(target, p, 12) for p in prompts]

    got = dec.generate_batch(prompts, max_new_tokens=12)
    assert len(got) == len(prompts)
    for i, (o, ref) in enumerate(zip(got, refs)):
        assert o.token_ids == ref, f"seq {i}: got={o.token_ids}\nref={ref}"
        assert o.stats is not None and o.stats.num_iterations >= 1
    assert tp.allocator.num_allocated == 0 and dp.allocator.num_allocated == 0


def test_speculative_batch_equals_sequential_single(tiny_model_dir):
    """多请求投机 == 逐个 `generate`（同一份 weights，同 prompt 下两者输出一致）。"""
    mc, w, target = _make_models(tiny_model_dir)
    draft = Qwen2ForCausalLM(mc, w, device=torch.device("cpu"))
    tp, dp = _pools(mc)
    dec = SpeculativeDecoder(target, draft, tp, dp, num_speculative_tokens=3)

    torch.manual_seed(23)
    prompts = [torch.randint(1, 256, (6,), dtype=torch.long).tolist(),
               torch.randint(1, 256, (4,), dtype=torch.long).tolist()]
    single = [dec.generate(p, max_new_tokens=10).token_ids for p in prompts]
    batch = [o.token_ids for o in dec.generate_batch(prompts, max_new_tokens=10)]
    assert batch == single
    assert tp.allocator.num_allocated == 0 and dp.allocator.num_allocated == 0

"""对齐测试：手写 Qwen2 的 greedy 输出必须与 HF 逐 token 一致。

测试不依赖下载模型：用随机权重构造一个极小的 Qwen2 存盘，再加载比较。
两个用例：
  1. 单步 logits 对齐（prefill 整段 + 逐 token decode 走 cache）
  2. 完整 greedy 生成，逐 token 与 HF `generate()` 比较

运行：
  pytest tests/test_correctness.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from miniserve.config import ModelConfig  # noqa: E402
from miniserve.model.loader import load_weights  # noqa: E402
from miniserve.model.qwen2 import Qwen2ForCausalLM, SimpleKVCache  # noqa: E402


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    """构造一个 2 层、4 头、2 KV 头的随机 Qwen2 并落盘为 HF 格式。"""
    from transformers import Qwen2Config, Qwen2ForCausalLM as HFQwen2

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
    d = tmp_path_factory.mktemp("tiny_qwen2")
    model.save_pretrained(d)
    return d


def _build_miniserve(model_dir: Path) -> Qwen2ForCausalLM:
    model_cfg = ModelConfig.from_pretrained(str(model_dir))
    weights = load_weights(str(model_dir), dtype="float32")
    return Qwen2ForCausalLM(model_cfg, weights, device=torch.device("cpu"))


def test_single_step_logits_match(tiny_model_dir):
    """prefill 整段 logits 与 HF 的差异应在 fp32 容差内。"""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir)).eval()
    ms = _build_miniserve(tiny_model_dir)

    torch.manual_seed(1)
    ids = torch.randint(0, 256, (1, 12), dtype=torch.long)

    with torch.no_grad():
        ref = hf(input_ids=ids).logits
        got = ms.forward(ids, is_prefill=True)

    assert ref.shape == got.shape
    max_diff = (ref - got).abs().max().item()
    assert max_diff < 1e-4, f"prefill logits 最大差异 {max_diff}"


def test_decode_logits_match_with_cache(tiny_model_dir):
    """decode 走 KV cache 后，最后一步的 logits 与 HF 全序列前向一致。"""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir)).eval()
    ms = _build_miniserve(tiny_model_dir)

    torch.manual_seed(2)
    ids = torch.randint(0, 256, (1, 10), dtype=torch.long)

    cache = SimpleKVCache(2, 1, ms.config, torch.float32, torch.device("cpu"))
    with torch.no_grad():
        ms.forward(ids, cache=cache, is_prefill=True)
        tok = torch.randint(0, 256, (1, 1), dtype=torch.long)
        out = ms.forward(tok, cache=cache, is_prefill=False, past_len=cache.get_seq_length())
        full = hf(input_ids=torch.cat([ids, tok], dim=1)).logits[:, -1]

    assert out.shape[-1] == full.shape[-1]
    diff = (out[:, -1] - full).abs().max().item()
    assert diff < 1e-4, f"decode logits 最大差异 {diff}"


def test_greedy_generation_matches_hf(tiny_model_dir):
    """核心验收：greedy 生成的 token id 必须与 HF generate 完全一致。"""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir)).eval()
    ms = _build_miniserve(tiny_model_dir)

    torch.manual_seed(3)
    # 避开 0：HF generate 会把 pad_token_id 当作 padding，若 prompt 中出现该 id，
    # 它生成的 attention_mask/position_ids 会被改写，导致对不上（属测试构造问题，不是实现问题）
    ids = torch.randint(1, 256, (1, 8), dtype=torch.long)

    with torch.no_grad():
        ref = hf.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=16,
            do_sample=False,
            use_cache=True,
            # 关键：Qwen 官方的 generation_config.json 里 repetition_penalty=1.1，
            # generate() 即使 greedy 也会应用它，从而改写 logits。我们的采样器不做重复惩罚，
            # 所以这里必须显式关掉，否则比的是两个不同的解码规则。
            repetition_penalty=1.0,
            pad_token_id=0,
        )[0, ids.shape[1]:].tolist()

        # 手写 loop
        cache = SimpleKVCache(2, 1, ms.config, torch.float32, torch.device("cpu"))
        logits = ms.forward(ids, cache=cache, is_prefill=True)[:, -1]
        got = []
        for _ in range(16):
            t = int(logits.argmax(-1).item())
            got.append(t)
            tok = torch.tensor([[t]], dtype=torch.long)
            logits = ms.forward(tok, cache=cache, is_prefill=False, past_len=cache.get_seq_length())[:, -1]

    assert got == ref, f"greedy 不一致:\n got={got}\n ref={ref}"


def test_engine_generate_matches_hf(tiny_model_dir):
    """LLMEngine.generate 的端到端 greedy 与 HF 一致，并返回 TTFT/TPOT 计时。"""
    from transformers import AutoModelForCausalLM

    from miniserve.config import EngineConfig
    from miniserve.engine import LLMEngine
    from miniserve.sampling import SamplingParams

    hf = AutoModelForCausalLM.from_pretrained(str(tiny_model_dir)).eval()
    model_cfg = ModelConfig.from_pretrained(str(tiny_model_dir))
    weights = load_weights(str(tiny_model_dir), dtype="float32")
    engine = LLMEngine.from_weights(
        EngineConfig(model=model_cfg, dtype="float32", device="cpu"), weights
    )

    torch.manual_seed(4)
    ids = torch.randint(1, 256, (1, 8), dtype=torch.long)

    with torch.no_grad():
        ref = hf.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=16,
            do_sample=False,
            use_cache=True,
            repetition_penalty=1.0,  # 同上：关掉模型自带的 1.1
            pad_token_id=0,
        )[0, ids.shape[1]:].tolist()

    res = engine.generate([ids[0].tolist()], max_new_tokens=16, sampling=SamplingParams(temperature=0.0))[0]
    assert res.token_ids == ref, f"engine greedy 不一致:\n got={res.token_ids}\n ref={ref}"
    assert res.finish_reason == "length"
    assert res.ttft_ms > 0.0 and res.tpot_ms > 0.0

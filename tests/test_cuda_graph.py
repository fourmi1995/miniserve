"""Phase 8 验收测试：decode step 的 CUDA Graph 捕获 / 重放。

需要 Triton + CUDA（无 CUDA 环境整份跳过）。覆盖：

1. 静态 decode 路径（`forward_packed(..., static_decode=...)`）与 eager flash decode
   路径的 logits 逐元素一致 —— 先验证「图里的前向」本身是对的；
2. 捕获 → replay：连续几步 replay 的 logits 与 eager 逐元素一致（含跨块边界：
   14/15/16 的预填长度里，第 16 个 token 会申请新块，块表 / write_block /
   write_slot 都要跟着变）；
3. 不同 batch size 的图各自独立：batch 4 / 1 / 3 / 4 交替 replay 与 eager 一致；
4. 引擎级：`use_cuda_graph=True` 与 `False` 的 greedy 生成完全一致
   （batch=1 单条 + 5 条并发含 chunked prefill）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from miniserve.model import ops  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (ops.TRITON_AVAILABLE and torch.cuda.is_available()),
    reason="CUDA Graph 需要 Triton + CUDA",
)


@pytest.fixture(scope="module")
def tiny_gpu_model():
    """2 层小 Qwen2（fp16，GPU）：hidden=64 / 4 head / 2 kv head → head_dim=16。"""
    from transformers import Qwen2Config
    from transformers import Qwen2ForCausalLM as HFQwen2

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, rope_theta=1000000.0, rms_norm_eps=1e-6,
        attention_bias=True, tie_word_embeddings=False, hidden_act="silu",
    )
    model = HFQwen2(cfg).to(torch.float16).eval()
    return cfg, model


def _model_config(cfg):
    """从 HF Qwen2Config 取 MiniServe 的 ModelConfig。

    注意：transformers 5.x 的 Qwen2Config 在做 in-place 改属性（如 `hf(...).to()`
    或 save）后 rope_theta 可能退化成 per-layer attribute，直接 `cfg.rope_theta`
    会抛 AmbiguousGlobalPerLayerAttributeError；这里只读构造时用过的显式值。
    """
    from miniserve.config import ModelConfig

    return ModelConfig(
        vocab_size=cfg.vocab_size, hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size, num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        max_position_embeddings=256, rms_norm_eps=1e-6, rope_theta=1000000.0,
        tie_word_embeddings=False, attention_bias=True,
    )


def _hf_to_miniserve_weights(hf_model):
    """把 HF Qwen2 的 state_dict 转成 MiniServe 的融合布局（qkv / gate_up）。"""
    sd = hf_model.state_dict()
    out = {"embed_tokens": sd["model.embed_tokens.weight"], "norm": sd["model.norm.weight"],
           "lm_head": sd["lm_head.weight"]}
    for i in range(hf_model.config.num_hidden_layers):
        p = f"model.layers.{i}."
        o = f"layers.{i}."
        out[o + "self_attn.qkv"] = torch.cat(
            [sd[p + "self_attn.q_proj.weight"], sd[p + "self_attn.k_proj.weight"],
             sd[p + "self_attn.v_proj.weight"]], dim=0)
        out[o + "self_attn.qkv_bias"] = torch.cat(
            [sd[p + "self_attn.q_proj.bias"], sd[p + "self_attn.k_proj.bias"],
             sd[p + "self_attn.v_proj.bias"]], dim=0)
        out[o + "self_attn.o_proj"] = sd[p + "self_attn.o_proj.weight"]
        out[o + "input_layernorm"] = sd[p + "input_layernorm.weight"]
        out[o + "post_attention_layernorm"] = sd[p + "post_attention_layernorm.weight"]
        out[o + "mlp.gate_up"] = torch.cat(
            [sd[p + "mlp.gate_proj.weight"], sd[p + "mlp.up_proj.weight"]], dim=0)
        out[o + "mlp.down_proj"] = sd[p + "mlp.down_proj.weight"]
    return out


def _make_miniserve(cfg, hf_model):
    from miniserve.model.qwen2 import Qwen2ForCausalLM

    mc = _model_config(cfg)
    w = {k: v.cuda() for k, v in _hf_to_miniserve_weights(hf_model).items()}
    return Qwen2ForCausalLM(mc, w, device=torch.device("cuda"))


def _tiny_pool(mc, num_blocks=64, block_size=16):
    from miniserve.cache import PagedKVCache

    return PagedKVCache(
        mc.num_hidden_layers, mc, num_blocks=num_blocks, block_size=block_size,
        dtype=torch.float16, device=torch.device("cuda"),
    )


# ---------------------------------------------------------------------------
# 1. 静态 decode 路径（不捕获）与 eager flash decode 一致
# ---------------------------------------------------------------------------
def test_static_decode_forward_matches_eager(tiny_gpu_model):
    cfg, hf = tiny_gpu_model
    ms = _make_miniserve(cfg, hf)
    pool = _tiny_pool(ms.config)

    torch.manual_seed(1)
    n = 3
    prompts = [torch.randint(1, 256, (1, 8 + i), dtype=torch.long) for i in range(n)]
    caches = [pool.allocate_sequence() for _ in range(n)]
    ids = torch.cat([p[0] for p in prompts]).cuda()
    cu = [0, 8, 17, 27]
    pos = torch.cat([torch.arange(p.shape[1]) for p in prompts]).cuda()
    with torch.no_grad():
        ms.forward_packed(ids, pos, cu, caches, [cu[i + 1] - 1 for i in range(n)])

    # 下一步 decode：所有输入都是预建静态张量，走 static_decode 路径
    dec_ids = torch.tensor([11, 22, 33], dtype=torch.long, device="cuda")
    dec_pos = torch.tensor([8, 9, 10], dtype=torch.long, device="cuda")
    bt = torch.zeros((n, 8), dtype=torch.int32, device="cuda")
    for i, c in enumerate(caches):
        bt[i, :len(c.block_table)] = torch.tensor(c.block_table.as_list(), dtype=torch.int32, device="cuda")
    wblock = torch.tensor([c.block_table[c.seq_len // 16] for c in caches], dtype=torch.long, device="cuda")
    wslot = torch.tensor([c.seq_len % 16 for c in caches], dtype=torch.long, device="cuda")
    seq_lens = torch.tensor([c.seq_len + 1 for c in caches], dtype=torch.int32, device="cuda")
    sd = {"block_tables": bt, "seq_lens": seq_lens, "write_block": wblock,
          "write_slot": wslot, "max_blocks": 8}
    with torch.no_grad():
        static_logits = ms.forward_packed(dec_ids, dec_pos, [0, 1, 2, 3], caches, [0, 1, 2], static_decode=sd)
    assert [c.seq_len for c in caches] == [8, 9, 10]      # 静态路径不推进 seq_len

    # eager 对照：新开一个 pool 从同一个 prefill 重跑一遍，再走普通 decode
    pool2 = _tiny_pool(ms.config)
    caches2 = [pool2.allocate_sequence() for _ in range(n)]
    with torch.no_grad():
        ms.forward_packed(ids, pos, cu, caches2, [cu[i + 1] - 1 for i in range(n)])
        eager_logits = ms.forward_packed(dec_ids, dec_pos, [0, 1, 2, 3], caches2, [0, 1, 2])
    diff = (static_logits.float() - eager_logits.float()).abs().max().item()
    assert diff < 1e-2, f"static_decode vs eager 最大差异 {diff}"


# ---------------------------------------------------------------------------
# 2. 捕获 + replay：连续多步与 eager 一致（跨块边界）
# ---------------------------------------------------------------------------
def test_cuda_graph_replay_matches_eager_across_block_boundary(tiny_gpu_model):
    from miniserve.engine.cuda_graph import CudaGraphRunner

    cfg, hf = tiny_gpu_model
    ms = _make_miniserve(cfg, hf)
    pool = _tiny_pool(ms.config)
    runner = CudaGraphRunner(ms, pool, max_batch=3, max_blocks=8)
    assert runner.can_run(3)

    torch.manual_seed(2)
    n = 3
    prompts = [torch.randint(1, 256, (1, 14 + i), dtype=torch.long) for i in range(n)]
    ids = torch.cat([p[0] for p in prompts]).cuda()
    cu = [0, 14, 29, 45]
    pos = torch.cat([torch.arange(p.shape[1]) for p in prompts]).cuda()
    caches_g = [pool.allocate_sequence() for _ in range(n)]
    pool_e = _tiny_pool(ms.config)
    caches_e = [pool_e.allocate_sequence() for _ in range(n)]
    with torch.no_grad():
        ms.forward_packed(ids, pos, cu, caches_g, [cu[i + 1] - 1 for i in range(n)])
        ms.forward_packed(ids, pos, cu, caches_e, [cu[i + 1] - 1 for i in range(n)])

    # prefill 后 seq_len = 14/15/16；连续 6 步 decode，第 1 步就跨块（15→16 申请新块）
    cur_tokens = [100, 101, 102]
    for step in range(6):
        positions = [c.seq_len for c in caches_g]
        lg = runner.replay(cur_tokens, positions, caches_g).clone()
        with torch.no_grad():
            le = ms.forward_packed(
                torch.tensor(cur_tokens, dtype=torch.long, device="cuda"),
                torch.tensor(positions, dtype=torch.long, device="cuda"),
                [0, 1, 2, 3], caches_e, [0, 1, 2],
            )
        diff = (lg.float() - le.float()).abs().max().item()
        assert diff < 1e-2, f"step {step} graph vs eager max diff {diff}"
        assert [c.seq_len for c in caches_g] == [c.seq_len for c in caches_e]
        cur_tokens = [int(x) for x in lg.argmax(dim=-1).tolist()]


# ---------------------------------------------------------------------------
# 3. 不同 batch size 的图各自独立，可交替 replay
# ---------------------------------------------------------------------------
def test_cuda_graph_batch_sizes_interleave(tiny_gpu_model):
    from miniserve.engine.cuda_graph import CudaGraphRunner

    cfg, hf = tiny_gpu_model
    ms = _make_miniserve(cfg, hf)
    pool = _tiny_pool(ms.config)
    runner = CudaGraphRunner(ms, pool, max_batch=4, max_blocks=8)
    assert all(runner.can_run(n) for n in range(1, 5))

    torch.manual_seed(3)
    prompts = [torch.randint(1, 256, (1, 10), dtype=torch.long) for _ in range(4)]
    caches_g = [pool.allocate_sequence() for _ in range(4)]
    pool_e = _tiny_pool(ms.config)
    caches_e = [pool_e.allocate_sequence() for _ in range(4)]
    flat = torch.cat([p[0] for p in prompts]).cuda()
    pos = torch.cat([torch.arange(10) for _ in range(4)]).cuda()
    cu = [0, 10, 20, 30, 40]
    with torch.no_grad():
        ms.forward_packed(flat, pos, cu, caches_g, [9, 19, 29, 39])
        ms.forward_packed(flat, pos, cu, caches_e, [9, 19, 29, 39])

    # 交替：batch=4 → batch=1（第 0 条）→ batch=3（第 1..3 条）→ batch=4
    for order in ([0, 1, 2, 3], [0], [1, 2, 3], [0, 1, 2, 3]):
        ids = [100 + i for i in range(len(order))]
        p = [caches_g[i].seq_len for i in order]
        lg = runner.replay(ids, p, [caches_g[i] for i in order]).clone()
        with torch.no_grad():
            le = ms.forward_packed(
                torch.tensor(ids, dtype=torch.long, device="cuda"),
                torch.tensor(p, dtype=torch.long, device="cuda"),
                list(range(len(order) + 1)), [caches_e[i] for i in order],
                list(range(len(order))),
            )
        diff = (lg.float() - le.float()).abs().max().item()
        assert diff < 1e-2, f"order={order} max diff {diff}"


# ---------------------------------------------------------------------------
# 4. 引擎级：use_cuda_graph True/False 的 greedy 输出完全一致
# ---------------------------------------------------------------------------
def test_engine_cuda_graph_greedy_matches_eager(tiny_gpu_model):
    from miniserve.config import EngineConfig, SchedulerConfig
    from miniserve.engine import LLMEngine

    cfg, hf = tiny_gpu_model
    mc = _model_config(cfg)
    w = {k: v.cuda() for k, v in _hf_to_miniserve_weights(hf).items()}

    def make(use_graph: bool):
        ec = EngineConfig(
            model=mc,
            scheduler=SchedulerConfig(
                max_num_batched_tokens=256, max_num_sequences=8,
                enable_chunked_prefill=True, prefill_chunk_size=4,
            ),
            dtype="float16", device="cuda",
            use_cuda_graph=use_graph,
            cuda_graph_max_batch=8,
            cuda_graph_max_blocks=16,
        )
        ec.cache.block_size = 16
        ec.cache.num_gpu_blocks = 64
        return LLMEngine.from_weights(ec, w)

    torch.manual_seed(4)
    prompts = [torch.randint(1, 256, (1, n), dtype=torch.long)[0].tolist()
               for n in (7, 15, 16, 4, 30)]

    eng_e = make(False)
    ref = [o.token_ids for o in eng_e.generate(prompts, max_new_tokens=12)]

    # batch=1 单条走 graph
    eng_g = make(True)
    assert eng_g.graph_runner is not None
    for p, r in zip(prompts, ref):
        got = eng_g.generate([p], max_new_tokens=12)[0].token_ids
        assert got == r, f"batch=1 graph 输出不一致:\n got={got}\n ref={r}"

    # 5 条并发（含 chunked prefill 跨步、混合 batch size 的 decode step）
    eng_g2 = make(True)
    got_all = [o.token_ids for o in eng_g2.generate(prompts, max_new_tokens=12)]
    assert got_all == ref, f"并发 graph 输出不一致:\n got={got_all}\n ref={ref}"


# ---------------------------------------------------------------------------
# 5. W4A16 量化路径 + CUDA Graph：与量化 eager 输出一致
# ---------------------------------------------------------------------------
def test_engine_w4a16_cuda_graph_greedy_matches_eager(tiny_gpu_model):
    """量化层的 w4a16_linear 走 Triton kernel（形状固定为 [N, K]），也能被捕获。

    判据：`use_cuda_graph=True/False` 两份量化引擎的 greedy 输出完全一致；
    并且量化输出确实与 fp16 不同（保证图里真的走了量化层，而不是被回退成 F.linear）。
    """
    from miniserve.config import EngineConfig, SchedulerConfig
    from miniserve.engine import LLMEngine
    from miniserve.quant import quantize_w4a16

    cfg, hf = tiny_gpu_model
    mc = _model_config(cfg)
    full = {k: v.cuda() for k, v in _hf_to_miniserve_weights(hf).items()}
    group_size = 32
    quantized = {}
    weights = {}
    quant_suffixes = ("self_attn.qkv", "self_attn.o_proj", "mlp.gate_up", "mlp.down_proj")
    for k, v in full.items():
        if k.startswith("layers.") and k.endswith(quant_suffixes):
            quantized[k] = quantize_w4a16(v, group_size=group_size)
        else:
            weights[k] = v
    assert quantized, "这个测试要求至少量化掉一层"
    for name, (qw, sc) in quantized.items():
        assert qw.dtype == torch.int32 and sc.dtype == torch.float16, name

    def make(use_graph: bool):
        ec = EngineConfig(
            model=mc,
            scheduler=SchedulerConfig(
                max_num_batched_tokens=256, max_num_sequences=8,
                enable_chunked_prefill=True, prefill_chunk_size=4,
            ),
            dtype="float16", device="cuda",
            use_cuda_graph=use_graph,
            cuda_graph_max_batch=8,
            cuda_graph_max_blocks=16,
        )
        ec.cache.block_size = 16
        ec.cache.num_gpu_blocks = 64
        return LLMEngine.from_weights(ec, weights, quantized=quantized, quant_group_size=group_size)

    torch.manual_seed(5)
    prompts = [torch.randint(1, 256, (1, n), dtype=torch.long)[0].tolist()
               for n in (7, 15, 16, 4, 30)]

    eng_e = make(False)
    assert eng_e.graph_runner is None
    ref_q = [o.token_ids for o in eng_e.generate(prompts, max_new_tokens=12)]

    # fp16 对照：量化后的输出不应与 fp16 完全相同（否则说明量化层没生效）
    eng_fp16 = LLMEngine.from_weights(
        EngineConfig(
            model=mc,
            scheduler=SchedulerConfig(max_num_batched_tokens=256, max_num_sequences=8,
                                      enable_chunked_prefill=True, prefill_chunk_size=4),
            dtype="float16", device="cuda", use_cuda_graph=False,
            cuda_graph_max_batch=8, cuda_graph_max_blocks=16,
        ),
        full,
    )
    ref_fp16 = [o.token_ids for o in eng_fp16.generate(prompts, max_new_tokens=12)]
    assert ref_q != ref_fp16, "量化输出与 fp16 完全一致：量化层可能没走到"

    # batch=1 单条走图
    eng_g = make(True)
    assert eng_g.graph_runner is not None
    assert eng_g.graph_runner.num_failures == 0, "W4A16 图捕获失败"
    for p, r in zip(prompts, ref_q):
        got = eng_g.generate([p], max_new_tokens=12)[0].token_ids
        assert got == r, f"batch=1 W4A16 graph 输出不一致:\n got={got}\n ref={r}"

    # 5 条并发（混合 batch size 的 decode step 都走图）
    eng_g2 = make(True)
    got_all = [o.token_ids for o in eng_g2.generate(prompts, max_new_tokens=12)]
    assert got_all == ref_q, f"并发 W4A16 graph 输出不一致:\n got={got_all}\n ref={ref_q}"

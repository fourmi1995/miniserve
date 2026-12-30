"""Qwen2/Qwen2.5 手写 decoder 前向。

设计要点：
- 不继承 nn.Module，权重全部来自 `load_weights()` 返回的字典。这样
  权重布局与融合方式可以完全由我们控制（qkv / gate_up 已融合）。
- 显式区分 prefill（整段、causal）与 decode（单 token）两条路径：
  decode 时不重算整段 mask，也不重算 RoPE 表，只按 position 取一行。
- 数值对齐 HF：RMSNorm 在 fp32 算方差；attention 的 softmax 在 fp32
  计算后再转回 query dtype，否则 fp16 下 argmax 会偶发不一致。
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from ..config import ModelConfig
from . import ops


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm。GPU 上走 Triton（ops.rms_norm），否则走这里等价的 torch 实现。"""
    return ops.rms_norm(x, weight, eps)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding:
    """预计算 RoPE 的 inv_freq；cos/sin 按 position 现取。"""

    def __init__(self, config: ModelConfig, device: torch.device, max_position: Optional[int] = None):
        head_dim = config.head_dim
        self.theta = config.rope_theta
        self.device = device
        inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
        )
        self.inv_freq = inv_freq  # [head_dim/2]
        self.max_position = max_position or config.max_position_embeddings
        self._cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def cos_sin(self, positions: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """positions: [batch, q_len] -> cos/sin [batch, 1, q_len, head_dim]。"""
        # 与 HF 一致：用 float32 算 freqs 再转 dtype
        freqs = (self.inv_freq[None, :, None].float() @ positions[:, None, :].float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype).unsqueeze(1), emb.sin().to(dtype).unsqueeze(1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """[batch, n_kv_head, seq, head_dim] -> [batch, n_head, seq, head_dim]。"""
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scaling: float,
    n_rep: int,
    is_causal: bool,
    mask: Optional[torch.Tensor] = None,
    q_len: int,
) -> torch.Tensor:
    """手写注意力。q: [b, h, q_len, d]；k/v: [b, h_kv, kv_len, d]。

    数值注意：qk^T 与 softmax 都必须在 fp32 里算。Qwen2.5-1.5B 实测 fp16 下
    layer 0 的 q/k absmax 分别约 104 / 319，qk^T 的原始分数可达 2e4，
    而 fp16 上限是 65504 —— 直接 fp16 matmul 会溢出成 inf，softmax 之后整段 NaN。
    HF 的 eager attention 在 fp16 下同样 NaN，只有 sdpa（cuBLAS 内部 fp32 累积）例外。
    """
    k = repeat_kv(k, n_rep)
    v = repeat_kv(v, n_rep)
    attn_weights = torch.matmul(q.float(), k.float().transpose(2, 3)) * scaling
    if mask is not None:
        attn_weights = attn_weights + mask
    elif is_causal:
        # decode 时 q_len=1 不需要 causal mask；prefill 时构造下三角
        kv_len = k.shape[-2]
        causal = torch.full((q_len, kv_len), float("-inf"), device=q.device, dtype=attn_weights.dtype)
        causal = torch.triu(causal, diagonal=kv_len - q_len + 1)
        attn_weights = attn_weights + causal
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(attn_weights, v)


class KVCacheProtocol:
    """KV cache 需要实现的最小接口（与 HF DynamicCache.update 语义一致）。"""

    def update(self, key: torch.Tensor, value: torch.Tensor, layer_idx: int):
        raise NotImplementedError

    def get_seq_length(self) -> int:
        raise NotImplementedError

    def free(self) -> None:
        """释放该序列占用的资源（SimpleKVCache 是 no-op，PagedKVCache 会归还块）。"""
        return None


class SimpleKVCache(KVCacheProtocol):
    """连续布局的 KV cache：给 Phase 1 用，验证模型正确性。

    形状：[batch, n_kv_head, seq, head_dim]，每次 update 直接 cat。
    """

    def __init__(self, num_layers: int, batch_size: int, config: ModelConfig,
                 dtype: torch.dtype, device: torch.device):
        self.config = config
        self.dtype = dtype
        self.device = device
        self.keys: list[torch.Tensor | None] = [None] * num_layers
        self.values: list[torch.Tensor | None] = [None] * num_layers
        self.seq_len = 0

    def update(self, key: torch.Tensor, value: torch.Tensor, layer_idx: int):
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = key
            self.values[layer_idx] = value
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], key], dim=-2)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], value], dim=-2)
        # 只由最后一层推进 seq_len，避免同一 step 内多次自增
        if layer_idx == len(self.keys) - 1:
            self.seq_len = self.keys[layer_idx].shape[-2]
        return self.keys[layer_idx], self.values[layer_idx]

    def get_seq_length(self) -> int:
        return self.seq_len


class Qwen2ForCausalLM:
    """手写 Qwen2 因果语言模型。

    与 HF 的对应关系：
    - `Qwen2DecoderLayer` 的两个 residual 顺序完全一致（先 attn 后 mlp）。
    - `qkv` 是 q/k/v 沿 dim=0 拼接，切分后得到 q、k、v。
    - `gate_up` 是 gate/up 沿 dim=0 拼接，切分后 sigmoid(gate)*up 再 down。
    """

    def __init__(self, config: ModelConfig, weights: Dict[str, torch.Tensor],
                 device: Optional[torch.device] = None,
                 quantized: Optional[dict] = None, quant_group_size: int = 128):
        """quantized 不为 None 时，权重字典里的线性层被替换成 W4A16 三件套。

        quantized: {layer 前缀名: (qweight int32, scales fp16)}，例如
            {"layers.0.self_attn.qkv": (qw, sc), ...}
        存在 quantized 的层走 `w4a16_linear`，其余（embed/norm）仍用 fp16。
        `lm_head` 可选 int8 per-row 量化：键为 `lm_head_int8`，值为
        `(w8 int8 [vocab, hidden], scale fp16 [vocab])`，存在时走 `w8a16_linear`。
        `embed_tokens` 可选 int8 per-row 量化：键为 `embed_tokens_int8`，同一口径，
        查表后按行乘 scale 反量化（O2 剩余部分）。
        """
        self.config = config
        self.device = device or torch.device("cpu")
        self.weights = {k: v.to(self.device) for k, v in weights.items()}
        self.quantized: Optional[dict] = None
        self.quant_group_size = quant_group_size
        self.lm_head_int8: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.embed_tokens_int8: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if quantized is not None:
            self.quantized = {
                k: (qw.to(self.device), sc.to(self.device)) for k, (qw, sc) in quantized.items()
            }
            lm8 = self.quantized.pop("lm_head_int8", None)
            if lm8 is not None:
                self.lm_head_int8 = lm8
            em8 = self.quantized.pop("embed_tokens_int8", None)
            if em8 is not None:
                self.embed_tokens_int8 = em8
                # 量化后 embed_tokens 的 fp16 权重不再需要（省显存）
                self.weights.pop("embed_tokens", None)
        self.dtype = (
            self.embed_tokens_int8[1].dtype
            if self.embed_tokens_int8 is not None
            else self.weights["embed_tokens"].dtype
        )
        self.rotary = RotaryEmbedding(config, self.device)

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """embedding 查表；`embed_tokens_int8` 存在时走 int8 表 + per-row scale 反量化。"""
        if self.embed_tokens_int8 is not None:
            w8, sc = self.embed_tokens_int8
            return F.embedding(input_ids, w8).to(sc.dtype) * sc[input_ids].unsqueeze(-1)
        return F.embedding(input_ids, self.weights["embed_tokens"])

    def _linear(self, x: torch.Tensor, bias: Optional[torch.Tensor] = None,
                name: Optional[str] = None) -> torch.Tensor:
        """按层名取权重并做线性变换。

        若该层在 `self.quantized` 里 → 走 W4A16 GEMM（反量化融进 kernel）；
        `lm_head` 若走 int8 per-row → `w8a16_linear`；
        否则从 `self.weights` 里取 fp16 权重走普通 F.linear。
        量化层**不保留 fp16 权重**，所以权重必须在 name 确定之后才取。
        """
        if name is None:
            raise ValueError("_linear 需要 name（用于查量化层与 fp16 权重）")
        if name == "lm_head" and self.lm_head_int8 is not None:
            from ..quant import w8a16_linear

            w8, sc = self.lm_head_int8
            return w8a16_linear(x, w8, sc, bias=bias)
        if self.quantized is not None and name in self.quantized:
            from ..quant import w4a16_linear

            qw, sc = self.quantized[name]
            return w4a16_linear(x, qw, sc, self.quant_group_size, bias=bias)
        return F.linear(x, self.weights[name], bias)

    def _split_qkv(self, qkv: torch.Tensor, bias: Optional[torch.Tensor]):
        head_dim = self.config.head_dim
        n_head = self.config.num_attention_heads
        n_kv = self.config.num_key_value_heads
        q_size = n_head * head_dim
        k_size = n_kv * head_dim
        q = qkv[..., :q_size]
        k = qkv[..., q_size:q_size + k_size]
        v = qkv[..., q_size + k_size:]
        if bias is not None:
            qb = bias[:q_size]
            kb = bias[q_size:q_size + k_size]
            vb = bias[q_size + k_size:]
        else:
            qb = kb = vb = None
        return q, k, v, qb, kb, vb

    # ---- 单层 ----
    def _layer_forward(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Optional[KVCacheProtocol],
        *,
        is_causal: bool,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        cfg = self.config
        layer = f"layers.{layer_idx}."
        w = self.weights

        residual = hidden_states
        normed = rms_norm(hidden_states, w[layer + "input_layernorm"], cfg.rms_norm_eps)

        qkv_bias = w.get(layer + "self_attn.qkv_bias")
        qkv = self._linear(normed, qkv_bias, name=layer + "self_attn.qkv")
        q, k, v, _, _, _ = self._split_qkv(qkv, qkv_bias)

        b, q_len, _ = q.shape
        q = q.view(b, q_len, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
        k = k.view(b, q_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        v = v.view(b, q_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if cache is not None:
            k, v = cache.update(k, v, layer_idx)

        attn = attention(
            q, k, v,
            scaling=1.0 / math.sqrt(cfg.head_dim),
            n_rep=cfg.num_key_value_groups,
            is_causal=is_causal,
            mask=mask,
            q_len=q_len,
        )
        attn = attn.transpose(1, 2).contiguous().reshape(b, q_len, cfg.hidden_size)
        attn = self._linear(attn, name=layer + "self_attn.o_proj")

        hidden_states = residual + attn

        residual = hidden_states
        normed = rms_norm(hidden_states, w[layer + "post_attention_layernorm"], cfg.rms_norm_eps)
        gate_up = self._linear(normed, name=layer + "mlp.gate_up")
        gate, up = gate_up.chunk(2, dim=-1)
        mlp_out = ops.silu_mul(gate, up)
        mlp_out = self._linear(mlp_out, name=layer + "mlp.down_proj")
        return residual + mlp_out

    # ---- 主前向 ----
    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        cache: Optional[KVCacheProtocol] = None,
        *,
        is_prefill: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
        past_len: int = 0,
    ) -> torch.Tensor:
        """返回 logits，形状 [batch, q_len, vocab]。

        参数
        ----
        input_ids: [batch, q_len]
        position_ids: [batch, q_len]；不传时按 past_len 递增
        cache: 传入后在每层写入 KV
        is_prefill: prefill 需要 causal 掩码；decode（q_len=1）不需要
        attention_mask: 额外的 additive mask（例如 padding），shape 需可广播
        past_len: decode 时已有的 KV 长度（用于生成 position_ids）
        """
        cfg = self.config
        w = self.weights
        b, q_len = input_ids.shape

        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + q_len, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand(b, -1)

        hidden = self._embed(input_ids)
        cos, sin = self.rotary.cos_sin(position_ids, hidden.dtype)

        for i in range(cfg.num_hidden_layers):
            hidden = self._layer_forward(
                i, hidden, cos, sin, cache,
                is_causal=is_prefill,
                mask=attention_mask,
            )

        hidden = rms_norm(hidden, w["norm"], cfg.rms_norm_eps)
        logits = self._linear(hidden, name="lm_head")
        return logits

    # ---- 变长批（packed）前向：Phase 3 continuous batching 用 ----
    @torch.no_grad()
    def forward_packed(
        self,
        input_ids: torch.Tensor,          # [T] 所有 sequence 的 token 拼成一维
        positions: torch.Tensor,          # [T] 每个 token 的绝对位置
        cu_seqlens: list[int],            # 长度 N+1，第 i 个 sequence 的区间 [cu[i], cu[i+1])
        caches: list[KVCacheProtocol],    # 每个 sequence 自己的 KV cache
        last_indices: list[int],          # 每个 sequence 最后一个 token 在 T 维的索引
        static_decode: Optional[dict] = None,
        static_varlen: Optional[dict] = None,
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        """一次前向处理同一 step 里的多条 sequence（变长）。返回 [N, vocab] 的 logits。

        实现方式：**packed**。所有 token 拼成一个 1D 序列 `[T]`，线性层 / RMSNorm / RoPE
        一次算完（这才是 batching 的收益所在）；attention 按「本 step 每条 seq 喂几个
        token」分三条路：
          1. 全 decode（每条 1 token）+ paged + Triton → `paged_flash_decode`（split-KV）
          2. 含 prefill（有 seq 多于 1 token）+ paged + Triton → `paged_varlen_attn`
             （整个 packed batch 一次 kernel，不 materialize KV）
          3. 其余（CPU / 关掉 Triton / 非分页 cache）→ 逐 seq `update + attention`，
             作为可复现的消融基线（`all_torch`）

        `static_decode`（CUDA Graph 用）：全 decode 且所有输入都是静态 buffer 时传入 dict，键为
            block_tables [N, max_blocks] int32、seq_lens [N] int32、
            write_block [N] int64、write_slot [N] int64、max_blocks int
        这时**不做任何 host 侧分支/同步**：不读 c.seq_len、不申请块、不建新索引张量，
        全部用静态张量（embedding 读 input_ids、RoPE 读 positions 都是张量），
        因此整段前向可以被 CUDA Graph 捕获并在 replay 时只换 buffer 内容。
        seq_len 的推进也不在这里做（replay 不重跑 Python），由 runner 负责。

        `static_varlen`：投机解码「一次验证 γ 个 token」的静态路径（1 条 seq，q_len=γ，
        走 `paged_varlen_attn`）。键为 block_tables [1, max_blocks] int32、seq_lens [1]
        int32、write_block [T] int64、write_slot [T] int64、cu_seqlens [2] int32、
        pos_t [T] int32。同样不读 c.seq_len、不申请块、不新建索引张量；返回全部 T 个
        位置的 logits（验证步要逐位比对，不按 last_indices gather）。
        """
        cfg = self.config
        w = self.weights
        T = input_ids.shape[0]
        n_seq = len(cu_seqlens) - 1
        hidden = self._embed(input_ids)                                # [T, hidden]
        cos, sin = self.rotary.cos_sin(positions.unsqueeze(0), hidden.dtype)
        # cos/sin: [1, 1, T, head_dim] -> 取 [T, 1, head_dim]，与 q 的 [T, n_head, hd] 广播
        cos = cos[0, 0].unsqueeze(1)
        sin = sin[0, 0].unsqueeze(1)

        n_head = cfg.num_attention_heads
        n_kv = cfg.num_key_value_heads
        hd = cfg.head_dim
        n_rep = cfg.num_key_value_groups

        # 两条 Triton 快路径，按「本 step 每条 seq 喂几个 token」分工：
        #   use_flash  —— 每条 seq 恰好 1 个 token（decode）：split-KV flash-decoding
        #   use_varlen —— 至少一条 seq 有多个 token（prefill / chunked prefill）：
        #                 varlen 分页 attention，一次算完整个 packed batch
        # static_decode（CUDA Graph capture/replay）时所有输入都是预建好的静态张量，
        # 这里直接走 flash 快路径，不再读 c.seq_len、不再申请块（那些在 replay 前做完）。
        all_decode_1tok = all(cu_seqlens[i + 1] - cu_seqlens[i] == 1 for i in range(n_seq))
        paged_caches = [c for c in caches if hasattr(c, "block_table")]
        fast_path_ok = (
            len(paged_caches) == len(caches)
            and ops.triton_enabled()
            and hidden.is_cuda
        )
        use_flash = fast_path_ok and (
            static_decode is not None or (static_varlen is None and all_decode_1tok)
        )
        use_varlen = fast_path_ok and static_decode is None and (
            static_varlen is not None or not all_decode_1tok
        )

        # 两条路径都需要「本 step 写入后的 seq_len」（seq_len 只在最后一层推进）。
        # static_decode 时下面的值只被使用一部分（seq_ends 不会用到），pre_lens 读
        # c.seq_len 是纯 Python 不触发同步，保留这几行是为了让分支逻辑少一层。
        pre_lens = [c.seq_len for c in caches]
        q_lens = [cu_seqlens[i + 1] - cu_seqlens[i] for i in range(n_seq)]
        seq_ends = [pre_lens[i] + q_lens[i] for i in range(n_seq)]
        # 只有 static_varlen 路径会带预建的 token→seq 索引；eager 路径为 None
        sidx_t = None
        # O8：tile 表与 tile 行数。eager 路径在下面按 q_lens 现算；静态图路径由 runner
        # 预建后塞进 static_varlen（形状固定，图里不能算）
        tiles = None
        block_q = None

        if static_decode is not None:
            # 静态 buffer 路径（CUDA Graph）：块表、长度、写入位置全部来自 runner
            # 预先填好的张量；这里只取引用，不新建任何东西。
            pool = caches[0].pool
            block_size = pool.block_size
            bt = static_decode["block_tables"]
            lens = static_decode["seq_lens"]
            write_block = static_decode["write_block"]
            write_slot = static_decode["write_slot"]
            static_max_blocks = static_decode["max_blocks"]
        elif static_varlen is not None:
            # 静态 varlen 路径（投机解码验证步 / O4 混合 step 的 CUDA Graph）：
            # 块表 / 长度 / 写入位置 / positions / cu_seqlens / sidx 全是 runner 预建好的张量。
            pool = caches[0].pool
            block_size = pool.block_size
            bt = static_varlen["block_tables"]
            lens = static_varlen["seq_lens"]
            write_block_t = static_varlen["write_block"]
            write_slot_t = static_varlen["write_slot"]
            pos_t = static_varlen["pos_t"]
            cu_t = static_varlen["cu_seqlens"]
            sidx_t = static_varlen.get("sidx")
            tiles = static_varlen.get("tiles")
            block_q = static_varlen.get("block_q")
        elif use_flash or use_varlen:
            # 循环外一次性把块申请好、把块表/长度搬上 GPU —— 否则 28 层每层都要
            # torch.tensor(list) 触发 host->device 同步，把 kernel 收益全吃掉。
            pool = caches[0].pool
            block_size = pool.block_size
            for i, c in enumerate(caches):
                need = (seq_ends[i] + block_size - 1) // block_size
                while len(c.block_table) < need:
                    c.block_table.append(pool.allocator.allocate())
            lens = torch.tensor(seq_ends, dtype=torch.int32, device=hidden.device)
            max_blocks = max(1, max((l + block_size - 1) // block_size for l in seq_ends))
            bt = torch.zeros((n_seq, max_blocks), dtype=torch.int32, device=hidden.device)
            for i, c in enumerate(caches):
                blocks = c.block_table.as_list()
                bt[i, :len(blocks)] = torch.tensor(blocks, dtype=torch.int32, device=hidden.device)

            if use_flash:
                # ---- 预先算好「本 step 每条 seq 要写哪个 (block, slot)」----
                # decode 时每条 seq 正好写 1 个 token，所以每层只需一次向量化索引，
                # 而不是 N 次 Python 循环 + 2N 次 copy_（那是 28 层 × 16 并发 = 896 次 launch）。
                write_block = torch.tensor(
                    [caches[i].block_table[pre_lens[i] // block_size] for i in range(n_seq)],
                    dtype=torch.long, device=hidden.device,
                )
                write_slot = torch.tensor(
                    [pre_lens[i] % block_size for i in range(n_seq)],
                    dtype=torch.long, device=hidden.device,
                )
            else:
                # ---- varlen：一次性算好「所有 token」的 (block, slot) ----
                # token t 属于第 seq_idx[t] 条 seq、位置 pos[t]，物理块由块表查得：
                #   write_block[t] = bt[seq_idx[t], pos[t] // block_size]
                # 这样层循环里只有一次向量化写入，不需要按 seq 循环。
                seq_idx_t = torch.repeat_interleave(
                    torch.arange(n_seq, device=hidden.device),
                    torch.tensor(q_lens, dtype=torch.long, device=hidden.device),
                )                                             # [T]
                pos_t = positions.to(torch.int32)              # [T]
                write_block_t = bt[seq_idx_t, (pos_t // block_size).to(torch.long)].to(torch.long)
                write_slot_t = (pos_t % block_size).to(torch.long)
                cu_t = torch.tensor(cu_seqlens, dtype=torch.int32, device=hidden.device)

                # O8：tile 表也在循环外算一次（每层复用）。只有长 prompt（最大 q_len
                # ≥ 64）才走 tiled kernel —— 短 prompt 逐 token 更省（tile 尾部会
                # 白算 padding）。选型看 host 已知的 q_lens，不读 device 张量。
                if max(q_lens) >= 64:
                    block_q = 64
                    t_seq, t_start, t_qlen = ops.build_varlen_tiles(
                        cu_seqlens, T, block_q
                    )
                    tiles = (
                        t_seq.to(hidden.device),
                        t_start.to(hidden.device),
                        t_qlen.to(hidden.device),
                    )

        for layer_idx in range(cfg.num_hidden_layers):
            layer = f"layers.{layer_idx}."
            residual = hidden
            normed = rms_norm(hidden, w[layer + "input_layernorm"], cfg.rms_norm_eps)
            qkv_bias = w.get(layer + "self_attn.qkv_bias")
            qkv = self._linear(normed, qkv_bias, name=layer + "self_attn.qkv")
            q, k, v, _, _, _ = self._split_qkv(qkv, qkv_bias)

            q = q.view(T, n_head, hd)
            k = k.view(T, n_kv, hd)
            v = v.view(T, n_kv, hd)
            q, k = apply_rope(q, k, cos, sin)

            if use_flash:
                # 1) 一次向量化写入：把 N 条 seq 的 (block, slot) 一起写进分页池
                #    k: [N, n_kv, hd] -> pool.keys[layer, block, slot, n_kv, hd]
                #    统一走 pool.write_kv：int8 池在写入点量化（全张量操作，可捕获）
                pool.write_kv(layer_idx, write_block, write_slot, k, v)
                # 2) 一次调用：所有 sequence、所有 head、按 KV block 切分并行
                # static_decode 时传静态 max_blocks —— 否则 max_blocks 依赖
                # seq_lens.max().item()（host 同步 + 随数据变化），图捕获不住。
                out = ops.paged_flash_decode(
                    q.contiguous(), pool.keys[layer_idx], pool.values[layer_idx],
                    bt, lens,
                    n_rep=n_rep, block_size=block_size,
                    sm_scale=1.0 / math.sqrt(hd),
                    k_scales=pool.k_scales[layer_idx] if pool.is_int8 else None,
                    v_scales=pool.v_scales[layer_idx] if pool.is_int8 else None,
                    max_blocks=static_max_blocks if static_decode is not None else None,
                )                                             # [N, n_head, hd]
                attn_out = out.reshape(T, n_head * hd)
            elif use_varlen:
                # 1) 一次向量化写入：T 个 token 的 (block, slot) 一起写
                pool.write_kv(layer_idx, write_block_t, write_slot_t, k, v)
                # 2) 一次调用：整个 packed batch（含混合 prefill/decode）的 causal attention
                out = ops.paged_varlen_attn(
                    q.contiguous(), pool.keys[layer_idx], pool.values[layer_idx],
                    bt, lens, cu_t, pos_t,
                    n_rep=n_rep, block_size=block_size,
                    sm_scale=1.0 / math.sqrt(hd),
                    k_scales=pool.k_scales[layer_idx] if pool.is_int8 else None,
                    v_scales=pool.v_scales[layer_idx] if pool.is_int8 else None,
                    sidx=sidx_t,
                    tiles=tiles,
                    block_q=block_q,
                )                                             # [T, n_head, hd]
                attn_out = out.reshape(T, n_head * hd)
            else:
                attn_out = torch.empty_like(q).view(T, n_head * hd)
                for i in range(n_seq):
                    s, e = cu_seqlens[i], cu_seqlens[i + 1]
                    q_i = q[s:e].transpose(0, 1).unsqueeze(0)      # [1, h, q_len, d]
                    k_i = k[s:e].transpose(0, 1).unsqueeze(0)
                    v_i = v[s:e].transpose(0, 1).unsqueeze(0)
                    k_i, v_i = caches[i].update(k_i, v_i, layer_idx)   # 写入并返回全量 KV
                    q_len = e - s
                    out_i = attention(
                        q_i, k_i, v_i,
                        scaling=1.0 / math.sqrt(hd),
                        n_rep=n_rep,
                        is_causal=True,          # q_len==1 时该 mask 退化为空操作
                        q_len=q_len,
                    )                             # [1, h, q_len, d]
                    attn_out[s:e] = out_i[0].transpose(0, 1).contiguous().view(q_len, n_head * hd)

            attn_out = self._linear(attn_out.view(T, n_head * hd), name=layer + "self_attn.o_proj")
            hidden = residual + attn_out

            residual = hidden
            normed = rms_norm(hidden, w[layer + "post_attention_layernorm"], cfg.rms_norm_eps)
            gate_up = self._linear(normed, name=layer + "mlp.gate_up")
            gate, up = gate_up.chunk(2, dim=-1)
            mlp_out = self._linear(ops.silu_mul(gate, up), name=layer + "mlp.down_proj")
            hidden = residual + mlp_out

        if static_varlen is not None and "last_indices" in static_varlen:
            # 混合 step 静态路径：varlen 路返回全部 T 个位置，但只需要每条 seq 最后
            # 一个位置的 logits → 用 runner 预建好的静态索引张量 index_select
            # （预建索引放 buffer 里，捕获期不新建 device 张量）。
            last_hidden = hidden.index_select(0, static_varlen["last_indices"])
        elif static_decode is not None or static_varlen is not None:
            # 静态路径：隐藏态本身就是每个位置的结果，不需要 gather（decode 时
            # T == N，varlen 时验证步本来就要全部 T 个位置的 logits）。seq_len 推进
            # 由 runner 在 replay 前/后做（replay 不重跑 Python），且捕获期不能新建
            # device 张量（那会触发一次不可捕获的 H2D 拷贝）。
            last_hidden = hidden
        else:
            if use_flash or use_varlen:
                # 快路径没有走 c.update()，这里补上 seq_len 推进
                for i, c in enumerate(caches):
                    c.seq_len = seq_ends[i]

            if return_all_logits:
                # O9-c：多请求投机的验证步要「每条 seq 每个位置」的 logits
                #（逐位比对接受/拒绝），不做 last_indices gather。
                last_hidden = hidden
            else:
                # 只对每条 sequence 的最后一个位置算 lm_head（省掉 prefill 中间位置的巨型 logits）
                last_hidden = hidden[torch.tensor(last_indices, device=hidden.device)]
        last_hidden = rms_norm(last_hidden, w["norm"], cfg.rms_norm_eps)
        return self._linear(last_hidden, name="lm_head")

"""集中配置：模型结构、KV cache 与调度参数。

所有字段都能从 HuggingFace 的 config.json 读取，因此支持任意 Qwen2 架构模型
（Qwen2 / Qwen2.5）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = False
    attention_bias: bool = True
    eos_token_id: Optional[int] = None

    @property
    def head_dim(self) -> int:
        """Qwen2 始终 head_dim = hidden_size / heads，不等长会报错，先校验。"""
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size {self.hidden_size} 不能被 num_attention_heads "
                f"{self.num_attention_heads} 整除"
            )
        return self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_groups(self) -> int:
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads {self.num_attention_heads} 不能被 "
                f"num_key_value_heads {self.num_key_value_heads} 整除"
            )
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        dtype: str = "float16",
        num_layers: Optional[int] = None,
    ) -> "ModelConfig":
        """从 HF 模型目录读取 config.json。"""
        cfg_path = Path(model_path) / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"找不到 config.json: {cfg_path}")
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        # HF 的 config.json 里存在多层嵌套（text_config 等），这里只取顶层
        # Qwen2 的平坦字段，必要时从 text_config 取。
        source = raw
        if "num_hidden_layers" not in source and "text_config" in raw:
            source = raw["text_config"]
        kwargs = dict(
            vocab_size=source["vocab_size"],
            hidden_size=source["hidden_size"],
            intermediate_size=source["intermediate_size"],
            num_hidden_layers=source["num_hidden_layers"],
            num_attention_heads=source["num_attention_heads"],
            num_key_value_heads=source.get(
                "num_key_value_heads", source["num_attention_heads"]
            ),
        )
        for key in (
            "max_position_embeddings",
            "rms_norm_eps",
            "rope_theta",
            "tie_word_embeddings",
            "attention_bias",
            "eos_token_id",
        ):
            if key in source:
                kwargs[key] = source[key]
        cfg = cls(**kwargs)
        if num_layers is not None:
            cfg.num_hidden_layers = min(cfg.num_hidden_layers, num_layers)
        return cfg


@dataclass
class CacheConfig:
    """KV cache 与分页参数。"""

    block_size: int = 16
    num_gpu_blocks: int = 0  # 0 表示按可用显存自动计算
    dtype: str = "float16"
    # KV 存储精度："float16" | "int8"。int8 采用块级 per-(block, slot, head) scale：
    # 对每个 (物理块, 槽位, kv head) 记一个 fp16 amax scale，量化误差上界 ~1/127 相对幅度，
    # 换取 KV 显存约减半（scales 的额外开销是 head_dim 分之一量级）。
    kv_dtype: str = "float16"
    # 是否启用 prefix cache（块共享 + 引用计数）。默认关，供消融对照；
    # 开启后相同 prompt 前缀的请求复用已算好的 KV 块，省 prefill 计算与块占用。
    enable_prefix_cache: bool = False
    # 前缀索引的容量上限（条目数）。0 = 不限制（条目仍随块被覆写而清理）。
    # 设上限后按 LRU 淘汰最久未命中的前缀条目（O6 驱逐策略实测用）。
    prefix_cache_max_entries: int = 0

    @staticmethod
    def estimate_num_blocks(
        gpu_memory_utilization: float,
        total_gpu_memory_bytes: int,
        bytes_per_block: int,
        reserved_bytes: int,
        min_blocks: int = 64,
    ) -> int:
        """按「总显存 × 利用率 − 已占用」估算可分配的 block 数。

        bytes_per_block = 2 (K+V) * block_size * n_kv_heads * head_dim * dtype_size
        """
        budget = int(total_gpu_memory_bytes * gpu_memory_utilization) - reserved_bytes
        if budget <= 0:
            raise ValueError(
                f"显存预算不足: total={total_gpu_memory_bytes}, reserved={reserved_bytes}"
            )
        return max(min_blocks, budget // bytes_per_block)


@dataclass
class SchedulerConfig:
    """continuous batching 调度参数。"""

    max_num_batched_tokens: int = 2048
    max_num_sequences: int = 32
    max_model_len: int = 4096
    block_size: int = 16
    max_num_computed_tokens: int = 0  # 0 表示不限制（chunked prefill 用）
    enable_chunked_prefill: bool = True
    prefill_chunk_size: int = 512
    watermark: float = 0.01  # 触发抢占的空闲块水位
    enable_priority: bool = False
    # O9-b：抢占时优先 swap（KV 挪 CPU，回来时拷回）而非 recompute（丢弃 KV 重算）。
    # 默认 False 保持原行为（recompute 更简单、不需要 CPU 内存）；swap 需要 seq.kv
    # 实现 swap_out/swap_in（PagedKVCache 的 SequenceKVCache 有）。
    enable_swap: bool = False


@dataclass
class EngineConfig:
    """引擎总配置，聚合三块配置。"""

    model: ModelConfig
    cache: CacheConfig = field(default_factory=CacheConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    dtype: str = "float16"
    device: str = "cuda"
    seed: int = 0

    # CUDA Graph（Phase 8）：对「每条 seq 正好 1 token」的纯 decode step 做捕获/重放。
    # use_cuda_graph=False 时走原来的 eager 路径（消融对照用）。
    use_cuda_graph: bool = True
    # 为每个 batch size 1..max 各捕获一张图；0 表示按 max_num_sequences 自动取。
    # 同时显存里要为每个图各留一份静态中间 buffer，batch 上限越大占用越多。
    cuda_graph_max_batch: int = 0
    # 静态块表宽度（= max_model_len / block_size 向下取整后向上取整）。
    # 决定 split-KV 的 split 数：max_blocks=256 时 num_splits=8、blocks_per_split=32。
    # 0 表示按 scheduler.max_model_len 自动算。
    cuda_graph_max_blocks: int = 0
    # O4 混合 step 图化：含 prefill 的 step（N 条 seq、总 token 数是固定集合）
    # 也走 CUDA Graph（static_varlen 路，每个 seq 的 q_len 在捕获时固定）。
    # 1 表示开启（默认）；置 0 关闭（只图化纯 decode step，旧行为）。
    cuda_graph_mixed: int = 1
    # 混合 step 图的 shape 集合：每行的 N 与总 token 数 T 必须在集合里才会走图，
    # 其余组合退回 eager（不浪费显存捕获用不到的图）。
    # 空 = 自动生成（见 cuda_graph.mixed_shapes()）。
    cuda_graph_mixed_shapes: tuple = ()

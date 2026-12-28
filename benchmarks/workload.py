"""固定 workload：可复现的 prompt 集与统计工具。

所有基准都从这里取数据，保证「同一个 prompt 集」这个前提不被破坏。
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List


@dataclass
class Prompt:
    text: str
    length_bucket: str  # short / medium / long


_TOPICS = [
    "解释一下 KV cache 在 LLM 推理中的作用",
    "为什么 decode 阶段是 memory-bound 的",
    "对比 continuous batching 与静态 batching 的差异",
    "paged attention 解决了什么问题",
    "chunked prefill 的收益和代价各是什么",
    "CUDA Graph 在动态 shape 下的限制有哪些",
    "W4A16 量化的反量化开销体现在哪里",
    "prefill 和 decode 的算术强度差几个数量级",
    "为什么 GQA 能减少 KV cache 占用",
    "top-p 采样和 top-k 采样有什么区别",
    "H100 和 3080Ti 在推理场景的差异",
    "如何设计一个公平的吞吐基准测试",
    "显存碎片是怎么来的，怎么观测",
    "模型并行和张量并行的区别是什么",
    "batch 大小对 TTFT 和 TPOT 的影响",
    "RoPE 的位置编码是怎么实现的",
    "RMSNorm 和 LayerNorm 的差别",
    "SwiGLU 相比 ReLU 的优势在哪里",
    "投机解码的接受率由什么决定",
    "prefix cache 在什么场景下收益最大",
]

_PREFIXES = [
    "",
    "请用三句话说明：",
    "从系统实现的角度看，",
    "在单卡 12GB 显存的约束下，",
]


def build_prompts(n: int = 20, seed: int = 0) -> List[Prompt]:
    """按长度分层构造固定 prompt 集。

    短：1 句话；中：2 句话；长：4 句话。数量按 n 均分。
    """
    rng = random.Random(seed)
    topics = _TOPICS * ((n // len(_TOPICS)) + 1)
    out: List[Prompt] = []
    for i in range(n):
        bucket = ["short", "medium", "long"][i % 3]
        reps = {"short": 1, "medium": 2, "long": 4}[bucket]
        picked = rng.sample(_TOPICS, reps)
        prefix = rng.choice(_PREFIXES)
        text = prefix + " ".join(picked)
        out.append(Prompt(text=text, length_bucket=bucket))
    return out


def build_concurrent_workload(n: int = 20, seed: int = 0) -> List[Prompt]:
    """并发场景用：固定混合长度，顺序打乱。"""
    return build_prompts(n=n, seed=seed)

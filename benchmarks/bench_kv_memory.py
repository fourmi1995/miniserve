"""Phase 2 显存账本实验：连续预分配 vs 分页分配。

对比两种 KV cache 布局下，同样 8 条请求（真实 length 分布）需要多少 KV 显存。

- **naive**（连续预分配）：每条请求启动时按 max_model_len 预留一整段 KV，
  这是 HuggingFace / 早期推理框架的默认做法（`cache = k/v of shape [b, h, max_len, d]`）。
- **paged**（分页）：预分配一个全局块池，每条请求只在当前块写满时才申请新块。

用法（GPU 上）：
  python benchmarks/bench_kv_memory.py --model /root/models/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

WORKLOAD_DIR = Path(__file__).resolve().parent
ROOT_DIR = WORKLOAD_DIR.parent
sys.path.insert(0, str(WORKLOAD_DIR))
sys.path.insert(0, str(ROOT_DIR))

from workload import build_prompts  # noqa: E402


def kv_bytes_per_token(num_layers: int, n_kv_head: int, head_dim: int, dtype_bytes: int) -> int:
    """每个 token 的 KV 字节数：2(K,V) × layers × n_kv_head × head_dim × dtype。"""
    return 2 * num_layers * n_kv_head * head_dim * dtype_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--num-prompts", type=int, default=8)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--out", default=str(WORKLOAD_DIR / "results" / "kv_memory.json"))
    args = ap.parse_args()

    from miniserve.config import ModelConfig

    mc = ModelConfig.from_pretrained(args.model)
    dtype_bytes = 2  # fp16
    per_tok = kv_bytes_per_token(mc.num_hidden_layers, mc.num_key_value_heads,
                                  mc.head_dim, dtype_bytes)

    # 用真实 prompt 的长度（tokenizer 编码后）
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = build_prompts(n=args.num_prompts, seed=0)
    prompt_lens = [len(tok.encode(p.text, add_special_tokens=True)) for p in prompts]

    # 假设每条都生成 32 个 token（与 baseline 一致）
    gen_len = 32
    seq_lens = [n + gen_len for n in prompt_lens]

    bs = args.block_size
    # naive：每条按 max_model_len 预留
    naive_tokens = args.max_model_len * len(seq_lens)
    naive_bytes = naive_tokens * per_tok

    # paged：按实际长度向上取整到块
    paged_blocks = [(n + bs - 1) // bs for n in seq_lens]
    paged_bytes = sum(paged_blocks) * bs * per_tok

    ratio = naive_bytes / paged_bytes

    result = {
        "model": args.model,
        "dtype": "float16",
        "block_size": bs,
        "max_model_len": args.max_model_len,
        "num_requests": len(seq_lens),
        "prompt_lens": prompt_lens,
        "seq_lens": seq_lens,
        "kv_bytes_per_token": per_tok,
        "kv_kib_per_token": round(per_tok / 1024, 1),
        "naive": {
            "tokens_reserved": naive_tokens,
            "blocks": naive_tokens // bs,
            "kv_bytes": naive_bytes,
            "kv_gib": round(naive_bytes / 1024**3, 3),
        },
        "paged": {
            "tokens_reserved": sum(paged_blocks) * bs,
            "blocks": sum(paged_blocks),
            "blocks_per_seq": paged_blocks,
            "kv_bytes": paged_bytes,
            "kv_gib": round(paged_bytes / 1024**3, 3),
        },
        "ratio_naive_over_paged": round(ratio, 3),
        "saving_pct": round((1 - paged_bytes / naive_bytes) * 100, 2),
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")

    # 另外记一下 3080Ti 12GB 上能装多少块
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"GPU free={free/1024**3:.2f}GiB total={total/1024**3:.2f}GiB  "
              f"单块 {per_tok * bs / 1024:.1f}KiB  → 空闲可放 {(free // (per_tok*bs))} 块")


if __name__ == "__main__":
    main()

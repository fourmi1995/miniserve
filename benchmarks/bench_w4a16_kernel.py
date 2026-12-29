"""W4A16 量化 GEMM 微基准：按 Qwen2.5-1.5B 的真实层形状，测不同 M 下
`w4a16_linear`（新 kernel）与 fp16 cuBLAS 的对比。

为什么需要它：`bench_quant.py` 只看端到端（受调度/attention/HTTP 等影响），
没法判断 kernel 本身的好坏。这里直接对 4 种线性层形状 × 多个 M 做
「正确性（vs dequant→F.linear） + 耗时」的对照，调 tile 时用。
耗时全部是 **CUDA Graph 捕获计时**得到的纯 GPU 时间（见 `_time` 的说明）。

跑法（GPU 机器）：
    python benchmarks/bench_w4a16_kernel.py
    python benchmarks/bench_w4a16_kernel.py --tile 64 64 64   # 测指定 (BM, BN, BK)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from miniserve.quant import dequantize_w4a16, quantize_w4a16, w4a16_linear  # noqa: E402

# Qwen2.5-1.5B 的层形状：(N, K)
SHAPES = {
    "qkv": (2560, 1536),      # (12+2+2)*128, hidden 1536
    "o_proj": (1536, 1536),
    "gate_up": (17920, 1536),  # 2 * intermediate 8960
    "down_proj": (1536, 8960),
}
GROUP_SIZE = 128
M_LIST = (1, 4, 8, 16, 32, 64, 128, 512)


def _sync() -> None:
    torch.cuda.synchronize()


def _time(fn, repeats: int = 10, iters: int = 15) -> float:
    """返回一次调用的纯 GPU 时间中位数（ms），用 CUDA Graph 捕获计时。

    为什么必须用图：Triton / cuBLAS 的 Python 侧 launch 开销有 30~60µs/次
    （空的 Triton kernel 一次 launch 也要 14µs），比这些 M 下 kernel 本身的 GPU 时间
    还长。用 `time.perf_counter + sync` 测到的是 launch 开销；用 CUDA events 把连续
    iters 次调用夹在一起也不够（队列排空后 CPU 跟不上，GPU 会有空洞）。
    正确做法是把 repeats 次调用**捕获进一张图**再 replay —— replay 不跑 Python，
    测到的就是 kernel 的纯 GPU 时间。与 `bench_quant.py` 里引擎路径（也开图）一致。
    """
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    _sync()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(repeats):
            fn()
    for _ in range(3):
        g.replay()
    _sync()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        start.record()
        g.replay()
        end.record()
        _sync()
        ts.append(start.elapsed_time(end) / repeats)
    ts.sort()
    return ts[len(ts) // 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", nargs=3, type=int, default=None, metavar=("BM", "BN", "BK"),
                    help="覆盖 kernel tile 大小（默认用 kernel 内部按 M 选）")
    ap.add_argument("--iters", type=int, default=15, help="图的 replay 次数（取中位数）")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA GPU")
    from miniserve.quant import kernel as qk

    if not qk.TRITON_AVAILABLE:
        raise SystemExit("需要 Triton")

    if args.tile is not None:
        qk._TILE_OVERRIDE = tuple(args.tile)  # type: ignore[attr-defined]
        print("tile override:", args.tile)

    torch.manual_seed(0)
    print(f"{'shape':>10} {'M':>5} | {'fp16 ms':>8} {'w4 ms':>8} {'speedup':>8} | "
          f"{'maxdiff':>9} {'BW fp16':>8} {'BW w4':>8}")
    print("-" * 86)
    for name, (n, k) in SHAPES.items():
        w = (torch.randn(n, k, device="cuda") * 0.1).to(torch.float16)
        qw, sc = quantize_w4a16(w, group_size=GROUP_SIZE)
        w_ref = dequantize_w4a16(qw, sc, group_size=GROUP_SIZE)
        for m in M_LIST:
            x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.float16)
            y_ref = torch.nn.functional.linear(x, w)
            y_q = w4a16_linear(x, qw, sc, group_size=GROUP_SIZE)
            diff = (y_q.float() - torch.nn.functional.linear(x, w_ref).float()).abs().max().item()

            t_fp16 = _time(lambda: torch.nn.functional.linear(x, w), iters=args.iters)
            t_q = _time(lambda: w4a16_linear(x, qw, sc, group_size=GROUP_SIZE), iters=args.iters)

            # 有效带宽：权重 bytes / 耗时（ms）→ GB/s
            w_bytes_fp16 = n * k * 2
            w_bytes_q = n * k // 8 * 4 + n * (k // GROUP_SIZE) * 2
            bw_fp16 = w_bytes_fp16 / (t_fp16 / 1000) / 1e9
            bw_q = w_bytes_q / (t_q / 1000) / 1e9
            print(f"{name:>10} {m:>5} | {t_fp16:8.3f} {t_q:8.3f} {t_fp16 / t_q:7.2f}x | "
                  f"{diff:9.4f} {bw_fp16:8.0f} {bw_q:8.0f}", flush=True)


if __name__ == "__main__":
    main()

# 基准测试方法与实测数据

本文件记录 **每个数字是怎么测出来的**，以及三方（MiniServe / HF Transformers / vLLM）的
同卡同模型对照结果。所有原始数据都在 `benchmarks/results/*.json`，可复跑。

## 0. 环境

| 项 | 值 |
|---|---|
| GPU | RTX 3080 Ti 12 GiB（sm_86，带宽 912 GB/s） |
| 驱动 / CUDA | 595.80 / CUDA 13.2 |
| 模型 | Qwen2.5-1.5B-Instruct（28 层，hidden 1536，12 head，2 KV head，head_dim 128） |
| MiniServe 环境 | torch 2.13.0+cu132，triton 3.7.1，transformers 5.27.1 |
| vLLM 环境 | 独立 venv：vllm 0.36.0，torch 2.14.0+cu130（vLLM 要求 torch≥2.14） |
| 线程/进程 | 单卡单进程；vLLM 用默认 TP=1 |

## 1. 口径（三条评测线，别混用）

### 1.1 引擎内计分板（`bench_engine.py`）

绕过 HTTP，直接在 Python 里调引擎，测「纯引擎」能力。

- **TTFT**：提交请求 → 首 token 可读（`torch.cuda.synchronize()` 包裹）
- **TPOT**：首 token 之后每个 token 的平均耗时
- **吞吐**：总输出 token / 总墙钟（含 prefill）
- **显存**：`max_memory_allocated`（真实分配）与 `memory_reserved`（含缓存池）分开记
- **warmup=2，repeats=3，取 wall 中位数那一轮**
- workload：`benchmarks/workload.py` 固定 20 条中文 prompt（seed=0，短/中/长三层）

### 1.2 HTTP 压测（`bench_http.py`）

经过 FastAPI + SSE，测「端到端服务」能力。三方（MiniServe / vLLM default / vLLM eager）
用**同一份脚本、同一批 prompt、同一 max_tokens=32**。

- **TTFT**：发请求 → 收到第一个带 `content` 的 SSE chunk（含排队、HTTP、tokenizer）
- **TPOT**：(最后一个 content chunk − 第一个 content chunk) / (token 数 − 1)
- **e2e**：发请求 → `[DONE]`
- **吞吐**：该并发档位下所有请求的总 completion token / 总墙钟
- 32 条请求，并发 1/4/8/16/32，warmup=1，repeats=2 取较快一轮
- **为什么必须流式**：非流式只能测到 e2e，无法把 prefill 与 decode 分开

### 1.3 对齐精度（`tests/` + `bench_quant.py`）

- logits 逐位对比（fp32 判据 1e-4，fp16 判据是「差异必须落在 top1-top2 gap ≈ 0 的位置」）
- greedy 逐 token 对比
- perplexity 相对变化（固定中文文本，**只看相对值**，绝对值依赖 tokenizer 与语料域）

## 2. 引擎内基线（Phase 0，batch=1，串行）

| backend | TTFT (ms) | TPOT (ms) | e2e p50 (ms) | e2e p99 (ms) | 吞吐 (tok/s) | peak alloc (MB) | reserved (MB) |
|---|---|---|---|---|---|---|---|
| HF (sdpa) | 30.75 | 29.01 | 930.7 | 977.2 | 34.15 | 2974 | 3192 |
| MiniServe 串行（SimpleKVCache） | 29.99 | 27.25 | 878.5 | 916.8 | 36.26 | 3429 | 3594 |
| MiniServe 串行（PagedKVCache 512 块） | 57.29 | 32.29 | 1064.4 | 1101.2 | 29.99 | 3646 | 3810 |

理论下限：1.5B fp16 权重 3.3 GB ÷ 912 GB/s ≈ **3.6 ms/token**。串行实测 27 ms = 7.5×。
差距来源：PyTorch eager 逐层 kernel launch、attention 的 fp32 物化（`[b,h,q,kv]` 中间矩阵）。

## 3. Continuous batching（Phase 3/4，引擎内）

| 并发 | TTFT (ms) | TPOT (ms) | e2e p50 (ms) | e2e p99 (ms) | 吞吐 (tok/s) | peak (MB) | KV 池 (MB) |
|---|---|---|---|---|---|---|---|
| 1 | 67.0 | 35.2 | 1166.5 | 1243.5 | 27.4 | 3634 | 224 |
| 4 | 214.7 | 36.9 | 1367.9 | 1398.6 | 93.4 | 3645 | 224 |
| 8 | 399.2 | 36.7 | 1538.0 | 1575.5 | 144.3 | 3654 | 224 |
| 16 | 830.6 | 37.6 | 1996.4 | 1996.4 | 193.0 | 3677 | 224 |

相对串行 36.26 tok/s：**5.3×**（16 并发）。

**优化前后**（同一组 batch，只改代码）：

| 版本 | b8 TPOT | b16 TPOT | b16 吞吐 |
|---|---|---|---|
| 逐层 `write()` + torch attention | 49.6 ms | 63.4 ms | 145.3 tok/s |
| 向量化 KV 写入 + flash-decoding | 36.7 ms | 37.6 ms | 193.0 tok/s |

## 4. Triton 消融（Phase 4，batch=8）

| 配置 | TTFT (ms) | TPOT (ms) | e2e (ms) | 吞吐 (tok/s) |
|---|---|---|---|---|
| `all_torch`（materialize + torch attention） | 432.67 | 173.46 | 5809.93 | 44.06 |
| `all_triton`（flash-decoding 路径） | 429.99 | 39.11 | 1642.34 | 155.78 |

**TPOT 4.4×，吞吐 3.5×**。注意这组同时变了「算子」与「attention 路径」，
是 Phase 4 的总体收益，不是单 kernel 消融；单 kernel 的数值正确性由 `tests/test_ops.py` 守。

## 5. W4A16 量化（Phase 5，分进程跑）

| 项 | fp16 | W4A16 | 变化 |
|---|---|---|---|
| 权重总量 | 3.09 GB | 1.61 GB | −48% |
| 其中量化层（112 层） | — | 644 MB（qw 625 + scales 19.5） | — |
| 未量化（embed + lm_head + norm） | — | 890 MB | — |
| load 耗时 | 1.64 s | 0.57 s | −65% |
| peak alloc | 3796 MB | 1964 MB | **−48%** |
| perplexity | 30.1934 | 37.3512 | **+23.71%** |
| 8×32 贪心一致 | — | 0/8 序列，40/256 token | — |
| 吞吐（batch=8） | 167.95 tok/s | 150.16 tok/s | −11% |
| TTFT / TPOT | 394.46 / 36.42 | 450.51 / 40.44 | 变慢 |

**归因**（详见 `docs/design.md` Phase 5）：

- 量化 GEMM 数值精确（`w4a16_linear` vs `dequantize→F.linear` maxdiff = 0.0）
- +23.7% ppl 是 **naive RTN 对称 int4 的极限**：每层权重相对误差 ~12.5%；
  gs=64 → +22.8%，gs=32 → +17.6%，o_proj/down_proj 保 fp16 → +12.3%
- 速度没变快：1.5B batch=8 decode 还没到纯带宽受限，kernel launch 与 attention 占比更大
- 显存只降 48%：vocab 151936×1536 的 embed + lm_head 是 fp16（890 MB）

## 6. HTTP 三方对照（Phase 6，最关键的一组）

32 条聊天请求（chat template 后 prompt 平均 ~60 token），max_tokens=32，流式 SSE。

| 并发 | MiniServe TTFT / TPOT / 吞吐 | vLLM(eager) | vLLM(默认) |
|---|---|---|---|
| 1 | 107.8 ms / 35.5 ms / **26.1** | 77.4 / 34.5 / 27.6 | 21.1 / 4.9 / **182.9** |
| 4 | 398.7 / 39.0 / **79.5** | 118.5 / 35.6 / 102.9 | 34.2 / 5.4 / **624.5** |
| 8 | 742.5 / 40.5 / **125.5** | 126.8 / 35.9 / 206.3 | 46.4 / 5.6 / **1121.2** |
| 16 | 1405.4 / 43.5 / **185.5** | 146.4 / 37.6 / 391.6 | 82.4 / 5.8 / **1874.4** |
| 32 | 2765.9 / 45.8 / **243.3** | 177.6 / 37.4 / 750.7 | 122.7 / 6.5 / **2960.6** |

（每格格式：TTFT p50 / TPOT p50 / 吞吐 tok/s）

### 6.1 怎么读这组数（差距归因，逐条对应）

**① 并发 1 时 MiniServe ≈ vLLM(eager)：27.6 vs 26.1 tok/s，TPOT 34.5 vs 35.5 ms。**
说明 decode 路径的**基本正确**——同模型同精度同卡，单请求性能应该接近。
这是最好的自证：如果 decode 实现有数量级问题，这里就露馅了。

**② 与 vLLM(eager) 的差距随并发放大：16 并发 391.6 vs 185.5（2.1×），
主要体现在 TTFT（146 vs 1405 ms，9.6×），而 TPOT 几乎一样（37.6 vs 43.5）。**
根因明确：**prefill 的 attention 还是「按序列 for 循环」逐条做 torch matmul**。
32 条同时 submit 时，scheduler 在一个 step 里把 32 条全收进来，第一步要跑
32 × 28 层 × 2 次 matmul，TTFT 直接到 2.7 秒。
vLLM 用 varlen flash-attention 一次 kernel 处理所有序列的 prefill。
→ **这是下一步最明确的优化点**，不是玄学。

**③ vLLM(默认) 比 vLLM(eager) 快 4~16×，TPOT 从 37.4 → 6.5 ms（5.7×）。**
这部分是 **CUDA Graph + torch.compile 融合 + 高度调优的 decode kernel**。
MiniServe 没做 CUDA Graph，每步 Python 侧构建 `cu_seqlens`/`block_table`、
逐层 kernel launch 都要付 CPU 时间，这正是 TPOT 卡在 36~46 ms 的原因
（对比理论下限 3.6 ms，即使 vLLM 也还差 1.8×，说明 3080Ti 上还有大量固定开销）。

**④ 与 vLLM(默认) 的 12× 吞吐差距怎么解释（诚实版）**：
- ~5.7× 来自 CUDA Graph / 编译融合（同 eager 对比可见）
- ~2.1× 来自 varlen prefill attention（②）
- 剩余是调度细节（prefix cache、更激进的 chunk 策略、logits 处理等）
- 结论：**MiniServe 的差距是「工程优化深度」的差距，不是「机制不懂」的差距**——
  双方都用 Paged KV + continuous batching + chunked prefill，机制一致。

**⑤ 为什么 MiniServe 吞吐到 32 并发还在涨**：TPOT 只从 35.5 涨到 45.8 ms，
decode 侧远未饱和；瓶颈是 prefill，所以加大并发仍在提升总吞吐（只是 TTFT 变差）。

### 6.2 与引擎内数字不可横比的点

HTTP 线的 prompt 经过 chat template（平均 60+ token，最长 ~120），
`bench_engine.py` 的 prompt 是 20~80 token 直接 encode；
HTTP 还多出 tokenizer 编码、SSE 序列化、HTTP 往返（并发 1 时约 40 ms）。
所以 **HTTP 的 26.1 tok/s 低于引擎内的 27.4 tok/s 是正常的**，不是回归。

## 7. 复现命令

```bash
# 环境
source /root/miniserve_env.sh

# 单测（GPU 上 46 passed）
cd /root/miniserve && pytest tests/ -q

# 引擎内基线 + continuous batching
python benchmarks/bench_engine.py --backend hf --model $M --batch 1
python benchmarks/bench_engine.py --backend miniserve --model $M --batch 1
python benchmarks/bench_engine.py --backend miniserve --model $M --batch 1 --paged --num-gpu-blocks 512
for b in 1 4 8 16; do
  python benchmarks/bench_engine.py --backend miniserve-cb --model $M --batch $b \
      --num-gpu-blocks 512 --warmup 2 --repeats 3
done

# KV 显存 / Triton 消融 / 量化
python benchmarks/bench_kv_memory.py --model $M --num-requests 8
python benchmarks/bench_ablation.py --model $M --batch 8
python scripts/quantize_w4a16.py --model $M --out /root/models/Qwen2.5-1.5B-W4A16
python benchmarks/bench_quant.py --tag fp16  --out benchmarks/results/quant_fp16.json
python benchmarks/bench_quant.py --tag w4a16 --out benchmarks/results/quant_w4a16.json
python benchmarks/bench_quant.py --compare

# HTTP 三方对照
python -m miniserve.server.api --model $M --port 8000 --num-gpu-blocks 512 &
python benchmarks/bench_http.py --url http://127.0.0.1:8000 --concurrency 1,4,8,16,32 \
    --num-requests 32 --max-tokens 32 --warmup 1 --repeats 2
# vLLM（独立 venv，torch 2.14）
/root/vllm_venv/bin/vllm serve $M --port 8001 --max-model-len 4096 \
    --gpu-memory-utilization 0.85 --dtype float16 [--enforce-eager] &
python benchmarks/bench_http.py --url http://127.0.0.1:8001 --model $M \
    --concurrency 1,4,8,16,32 --num-requests 32 --max-tokens 32 \
    --warmup 1 --repeats 2 --out benchmarks/results/http_vllm.json
```

## 8. 原始数据索引

| 文件 | 内容 |
|---|---|
| `baseline_hf_b1.json` | HF sdpa 串行基线 |
| `baseline_miniserve_b1.json` | MiniServe 串行 + SimpleKVCache |
| `baseline_miniserve_paged_b1.json` | MiniServe 串行 + PagedKVCache |
| `baseline_miniserve-cb_b{1,4,8,16}.json` | continuous batching 四档并发 |
| `kv_memory.json` | naive 预分配 vs paged 的 KV 显存 |
| `ablation.json` | Triton 总开关消融（batch=8） |
| `quant_fp16.json` / `quant_w4a16.json` / `quant.json` | 量化精度与速度（含 8×32 输出 id） |
| `http.json` | MiniServe HTTP 并发曲线 |
| `http_vllm.json` | vLLM（默认，含 CUDA Graph）HTTP 并发曲线 |
| `http_vllm_eager.json` | vLLM（`--enforce-eager`）HTTP 并发曲线 |

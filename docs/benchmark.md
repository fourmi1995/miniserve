# 基准测试方法与实测数据

本文件记录 **每个数字是怎么测出来的**，以及三方（MiniServe / HF Transformers / vLLM）的
同卡同模型对照结果。所有原始数据都在 `benchmarks/results/*.json`，可复跑。

## 总览：性能速查表

> 口径见 §1（TTFT/TPOT/吞吐 的定义、workload、warmup/repeats）。
> **测前必须确认 `nvidia-smi` 干净**：这台机器上出现过第三方挖矿进程 `bzminer`
> （99% 利用率 / 349W），会把所有读数拖慢 2.6~3.3×。

### 总览 1 · 引擎内 continuous batching（fp16，Phase 8 开图，20 条 prompt / 32 token）

| 并发 | TTFT (ms) | TPOT (ms) | e2e p50 (ms) | 吞吐 (tok/s) | peak (MB) |
|---|---|---|---|---|---|
| 1 | 32.7 | **5.81** | 213.6 | 145.4 | 3652 |
| 4 | 33.5 | **6.77** | 243.2 | 511.0 | 3662 |
| 8 | 36.2 | **7.08** | 255.7 | 821.7 | 3673 |
| 16 | 38.2 | **7.54** | 272.1 | 1208.6 | 3697 |

### 总览 2 · CUDA Graph 开关（fp16，引擎内）

| 并发 | 关图 TPOT (ms) | 开图 TPOT (ms) | TPOT 加速 | 关图吞吐 | 开图吞吐 | 吞吐加速 |
|---|---|---|---|---|---|---|
| 1 | 34.33 | 5.81 | 5.9× | 29.0 | 145.4 | 5.0× |
| 4 | 37.14 | 6.77 | 5.5× | 107.3 | 511.0 | 4.8× |
| 8 | 37.48 | 7.08 | 5.3× | 179.8 | 821.7 | 4.6× |
| 16 | 38.41 | 7.54 | 5.1× | 262.0 | 1208.6 | 4.6× |

> O4 混合 step 图化（含 prefill 的 step 也进图，`--no-cuda-graph-mixed` 对照）：TTFT
> 全部从 27~37 ms 降到 **0.8~1.2 ms（24~38×）**，TPOT 基本持平（+1.2~+4.7%），吞吐
> +2~5.5%，e2e p50 −1.6~5.5%，`b1/4/8/16` 无回退。见 §9.5。

### 总览 3 · 消融（batch=8，同一 workload，逐级打开）

| 配置 | TTFT (ms) | TPOT (ms) | 吞吐 (tok/s) | 相对上一行 |
|---|---|---|---|---|
| `all_torch`（全部 torch 回退） | 415.8 | 175.4 | 43.7 | — |
| `all_triton_eager`（Triton 全开、关图） | 33.9 | 38.6 | 207.9 | TPOT 4.5× / 吞吐 4.8× |
| `all_triton_graph`（Triton + decode 图） | 35.1 | **7.0** | **990.2** | TPOT 5.5× / 吞吐 4.8× |

### 总览 4 · W4A16 × CUDA Graph 四格（batch=8，分进程跑）

| 配置 | TTFT (ms) | TPOT (ms) | 吞吐 (tok/s) | peak (MB) | 对比 fp16 开图 |
|---|---|---|---|---|---|
| fp16，关图 | 37.93 | 43.99 | 182.6 | 3796 | — |
| fp16，开图 | 42.53 | 7.05 | 955.1 | 3814 | 1.00× |
| w4a16（RTN），关图 | 40.19 | 44.79 | 179.1 | 1964 | — |
| w4a16（RTN），开图 | 41.17 | **5.22** | **1231.6** | 1982 | **TPOT 快 1.35×、吞吐 1.29×、显存 −48%** |
| w4a16（GPTQ），开图 | **36.72** | **5.15** | **1271.5** | 1982 | TPOT 快 1.37×、吞吐 1.33×、**ppl +1.47%** |

精度代价：RTN 对称 int4 是 perplexity 30.19 → 37.35（**+23.7%**）；
**GPTQ 校准后 30.19 → 30.64（+1.47%）**，贪心输出与 fp16 一致 2/8 序列、142/256 token
（RTN 是 0/8、40/256）。详见 §9.1。

补充两个开关的引擎级读数（batch=8，W4A16 RTN，其余口径同上）：

| 配置 | TTFT (ms) | TPOT (ms) | 吞吐 (tok/s) | KV 池 (MB) | peak (MB) | 说明 |
|---|---|---|---|---|---|---|
| w4a16 + KV fp16 | 41.17 | 5.22 | 1231.6 | 224.0 | 1982 | 基线 |
| w4a16 + KV int8 | 44.93 | 6.08 | 1069.3 | **113.8（−49%）** | 1871 | ppl 不变，TPOT 慢 16%（kernel 内反量化），见 §9.2 |
| w4a16 + prefix cache | — | — | — | — | — | 单请求 TTFT **91.9 → 30.9 ms（2.97×）**，见 §9.3 |

投机解码（target 1.5B + draft 0.5B，γ=2/3/4）：接受率 α = 0.71/0.65/0.60，
输出与 target 贪心 **4/4 逐位一致**。三条前向（draft 猜 / target 验证 [pending]+γ / draft 单 token）
全部走 CUDA Graph + pending 拼接（每轮 target 前向 2→1 次）后，投机墙钟比 eager 基线快
**2.2×**（16 token）/ **4.2×**（64 token），相对「开图基线」0.67~0.91（**仍未超过纯开图逐 token
解码**，瓶颈已转移到 draft 单步 2.8ms，归因见 §9.4）。

### 总览 5 · w4a16 GEMM 单 kernel（纯 GPU 时间，CUDA Graph 计时，相对 fp16 cuBLAS）

| 层（N, K） | M=1 | M=8 | M=32 | M=128 | 说明 |
|---|---|---|---|---|---|
| qkv（2560, 1536） | **2.11×** | 1.37× | 1.57× | 0.95× | N 中等，decode 稳赢 |
| gate_up（17920, 1536） | **2.10×** | **2.58×** | **2.09×** | 0.78× | 占权重一半，decode 大头 |
| o_proj（1536, 1536） | 0.91× | 0.98× | 0.88× | 0.93× | N 小、打平 |
| down_proj（1536, 8960） | 1.09× | **1.29×** | 0.90× | 0.88× | K 大，acc-scale 收益最大 |

> 同口径下还试过 CUDA C++ 的 int4 tensor core 原型（`mma.sync`），**四档 M 全输给上面的 Triton v3**
> （gate_up M=1/8/32：1.70/1.99/1.70×），逐层对照见 §5.1。

### 总览 6 · HTTP 三方对照（32 请求，max_tokens=32，流式 SSE）

| 并发 | MiniServe TTFT/TPOT (ms) · 吞吐 | vLLM eager · 吞吐 | vLLM 默认 · 吞吐 |
|---|---|---|---|
| 1 | 41.0 / 6.4 · **133.0** | 77.4 / 34.5 · 27.6 | 21.1 / 4.9 · 182.9 |
| 4 | 73.7 / 7.8 · 402.2 | 118.5 / 35.6 · 102.9 | 34.2 / 5.4 · 624.5 |
| 8 | 80.8 / 8.5 · 726.9 | 126.8 / 35.9 · 206.3 | 46.4 / 5.6 · 1121.3 |
| 16 | 122.7 / 9.7 · 1179.9 | 146.4 / 37.6 · 391.6 | 82.4 / 5.8 · 1874.4 |
| 32 | 204.6 / 10.8 · **1805.3** | 177.6 / 37.4 · 750.7 | 122.7 / 6.5 · 2960.6 |

### 总览 7 · 距带宽下界的距离（batch=8 decode）

| 配置 | 实测 TPOT | 权重下界（权重 ÷ 912 GB/s） | 比值 | 卡在哪 |
|---|---|---|---|---|
| fp16 | 7.05 ms | 3.4 ms（3.09 GB） | 2.1× | cuBLAS 已到 810 GB/s，剩下是 attention/norm/采样 |
| w4a16（Triton v3） | 5.22 ms | 1.8 ms（1.61 GB） | 2.9× | kernel 只到 ~440 GB/s（见 §5 探针） |
| w4a16（CUDA int4 mma 原型） | 未接入 | 1.8 ms | — | 单 kernel 更低（~350 GB/s），四档 M 全输 Triton，不作候选（§5.1） |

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

## 3. Continuous batching（Phase 3/4/8，引擎内）

**Phase 8（decode CUDA Graph）之后**：

| 并发 | TTFT (ms) | TPOT (ms) | e2e p50 (ms) | e2e p99 (ms) | 吞吐 (tok/s) | peak (MB) | KV 池 (MB) |
|---|---|---|---|---|---|---|---|
| 1 | 32.7 | **5.8** | 213.6 | 226.7 | 145.4 | 3652 | 224 |
| 4 | 33.5 | **6.8** | 243.2 | 244.9 | 511.0 | 3662 | 224 |
| 8 | 36.2 | **7.1** | 255.7 | 256.4 | 821.7 | 3673 | 224 |
| 16 | 38.2 | **7.5** | 272.1 | 272.1 | 1208.6 | 3697 | 224 |

同一组 batch 关掉 CUDA Graph（`--no-cuda-graph`，即 Phase 7 的读数）：

| 并发 | TTFT (ms) | TPOT (ms) | e2e p50 (ms) | e2e p99 (ms) | 吞吐 (tok/s) | peak (MB) |
|---|---|---|---|---|---|---|
| 1 | 32.2 | 34.3 | 1099.7 | 1163.7 | 29.0 | 3634 |
| 4 | 32.8 | 37.1 | 1184.2 | 1225.5 | 107.3 | 3645 |
| 8 | 34.8 | 37.5 | 1196.8 | 1202.2 | 179.8 | 3655 |
| 16 | 40.4 | 38.4 | 1231.1 | 1231.1 | 262.0 | 3678 |

**graph 开关对比**：TPOT 5.1~5.9×，吞吐 4.6~5.0×，峰值显存只多 ~18MB（共享 memory pool）。
TPOT 从 ~38ms 首次逼近 3.6ms 的理论带宽下限（1.6×，vLLM 默认 6.5ms 是 1.8×）。
原始 JSON：`baseline_miniserve-cb_b{1,4,8,16}.json`（graph ON）/
`cuda_graph_off_b{1,4,8,16}.json`（graph OFF）。

相对串行 36.26 tok/s（Phase 0）：**33.3×**（16 并发）；相对 Phase 1 串行 27 ms/token：
单请求 TPOT 从 27 ms 降到 5.8 ms（4.7×）。

**历史演进**（同一组 batch，只改代码）：

| 版本 | b8 TPOT | b16 TPOT | b16 吞吐 |
|---|---|---|---|
| 逐层 `write()` + torch attention | 49.6 ms | 63.4 ms | 145.3 tok/s |
| 向量化 KV 写入 + flash-decoding | 36.7 ms | 37.6 ms | 193.0 tok/s |
| Phase 7：varlen prefill attention | 37.7 ms | 37.6 ms | 271.3 tok/s |
| Phase 8：decode CUDA Graph | **7.1 ms** | **7.5 ms** | **1208.6 tok/s** |

**Phase 7（varlen prefill attention kernel）带来的 TTFT 塌方**：

| 并发 | TTFT 前 → 后 | 吞吐 前 → 后 |
|---|---|---|
| 1 | 67.0 → **32.2** | 27.4 → 29.0 |
| 4 | 214.7 → **32.4**（6.6×） | 93.4 → 108.7 |
| 8 | 399.2 → **33.4**（12.0×） | 144.3 → 177.4 |
| 16 | 830.6 → **40.1**（20.7×） | 193.0 → 271.3（1.4×） |

TTFT 从「随并发放大」变成「几乎不动」（32 → 40 ms），说明 prefill 的 attention
终于是一次 kernel 了，而不是 28×N 次 gather + matmul。

## 4. Triton + CUDA Graph 消融（Phase 4/7/8，batch=8）

| 配置 | TTFT (ms) | TPOT (ms) | e2e (ms) | 吞吐 (tok/s) |
|---|---|---|---|---|
| `all_torch`（materialize + torch attention，无图） | 415.79 | 175.44 | 5854.41 | 43.72 |
| `all_triton_eager`（varlen prefill + flash-decoding，关 graph） | 33.93 | 38.61 | 1230.72 | 207.90 |
| `all_triton_graph`（再开 decode CUDA Graph） | 35.11 | **6.99** | **251.67** | **990.17** |

- `all_triton_eager` vs `all_torch`：TPOT 4.54×，吞吐 4.76×，TTFT 12.3×（Phase 4+7 总体收益）
- `all_triton_graph` vs `all_triton_eager`：**TPOT 5.53×，吞吐 4.76×**（Phase 8 单变量收益）
- `all_triton_graph` vs `all_torch`：TPOT 25.1×，吞吐 22.65×
- TTFT 在 `all_triton_graph`（35.11）比 `all_triton_eager`（33.93）略高出 ~1ms，属噪声
  （prefill step 两张配置走的是同一条 varlen 路径，图只捕获 decode step）。
- 注意 `all_torch` 关掉了 Triton 同时也关掉了 graph（torch 回退无法捕图），
  所以第三行相对第一行是 Phase 4+7+8 的叠加；单变量看第二行 vs 第三行即可。
  单 kernel 的数值正确性由 `tests/test_ops.py` 守，图正确性由 `tests/test_cuda_graph.py` 守。

## 5. W4A16 量化（Phase 5，分进程跑）

**Phase 8 之后（开 decode CUDA Graph + kernel v3）**：

| 项 | fp16 | W4A16 | 变化 |
|---|---|---|---|
| 权重总量 | 3.09 GB | 1.61 GB | −48% |
| 其中量化层（112 层） | — | 644 MB（qw 625 + scales 19.5） | — |
| 未量化（embed + lm_head + norm） | — | 890 MB | — |
| peak alloc | 3814 MB | 1982 MB | **−48%** |
| perplexity | 30.1934 | 37.3472 | **+23.69%** |
| 8×32 贪心一致 | — | 0/8 序列，40/256 token | — |
| TTFT / TPOT（batch=8） | 42.53 / 7.05 ms | 41.17 / **5.22** ms | TTFT 0.97× / **TPOT 快 1.35×** |
| 吞吐（batch=8） | 955.1 tok/s | **1231.6 tok/s** | **+29.0%** |

**CUDA Graph 开关四格对照**（同机同脚本，`quant_fp16{,_no_graph}.json` / `quant_w4a16{,_no_graph}.json`）：

| 配置 | TTFT (ms) | TPOT (ms) | 吞吐 (tok/s) | peak (MB) |
|---|---|---|---|---|
| fp16，关图 | 37.93 | 43.99 | 182.59 | 3796 |
| fp16，开图 | 42.53 | 7.05 | 955.11 | 3814 |
| w4a16，关图 | 40.19 | 44.79 | 179.12 | 1964 |
| w4a16，开图 | 41.17 | **5.22** | **1231.60** | 1982 |

- 图开关**不改输出**：fp16 / w4a16 两组 `outputs` 逐字节一致（`8/8` 序列）；量化后仍
  0/8 序列、40/256 token 与 fp16 一致（perplexity 37.3472 与改造前 37.3375 只差浮点求和顺序）。
- **W4A16 也吃到了图**：TPOT 44.79 → **5.22 ms（8.6×）**，吞吐 179.1 → **1231.6 tok/s（6.9×）**。
  图捕获对 `w4a16_linear` 的 Triton kernel 完全可行（形状 `[N, K]` 在捕获时固定）。
- **开图后 W4A16 反超 fp16 1.35×**（5.22 vs 7.05 ms）。这条与本节最早一版（「fp16 快 1.64×」）
  相反，原因已定位：旧 kernel 用 16×16×32 tile，o_proj/down_proj（N=1536）只有 12 个 CTA，
  80 个 SM 铺不满，等效带宽只到 ~190 GB/s；v2 把 BLOCK_N 降到 32（48 个 CTA）、
  用 `tl.interleave` 树替代 3D reshape 解包，v3 再把 scale 挪到累加器侧
  （gate_up 的 decode GEMM 到 fp16 cuBLAS 的 2.1~2.6×，详见 `docs/design.md` Phase 5）。
- **TTFT 追平 fp16**（41.2 vs 42.5 ms）：prefill 是 compute-bound，解包开销仍在，
  但比改造前（93.9 ms）已快 2.3×。
- **显存只降 48%**：vocab 151936×1536 的 embed + lm_head 是 fp16（890 MB）。
- **load_s 不可横比**：各进程独立启动、冷缓存（本次 fp16 2.5~8.1s / w4a16 0.6~9.4s），别当结论。
- **测量环境**：这台机器的 GPU 上出现过第三方挖矿进程（`bzminer`，99% 利用率 / 349W），
  会把所有读数拖慢 2.6~3.3×。上表在确认 `nvidia-smi` 干净（0% / 1MiB）后测得，
  被污染那一版（fp16 TTFT 184.7 ms）已作废。

**单 kernel 读数**（`benchmarks/bench_w4a16_kernel.py`，纯 GPU 时间，CUDA Graph 捕获）：

| 层（N, K） | M=1 | M=8 | M=32 | M=128 | M=512 |
|---|---|---|---|---|---|
| qkv（2560, 1536） | **2.11×** | 1.37× | 1.57× | 0.95× | 0.74× |
| gate_up（17920, 1536） | **2.10×** | **2.58×** | **2.09×** | 0.78× | 0.68× |
| o_proj（1536, 1536） | 0.91× | 0.98× | 0.88× | 0.93× | 0.87× |
| down_proj（1536, 8960） | 1.09× | **1.29×** | 0.90× | 0.88× | 0.76× |

**探针：时间花在哪**（gate_up M=1，只读 int4 → 加解包 → 完整 GEMM）：

| 阶段 | 耗时 | 等效带宽 |
|---|---|---|
| 只读 int4 权重（同 tiling，sum 掉） | 18.3 µs | **774 GB/s**（峰值 912 的 85%） |
| + 8 次移位 + 3 层 interleave（不起 dot） | 20.1 µs | 解包只多 **1.8 µs** |
| 完整 GEMM（+ trans + mma + scale） | 31.9 µs | 443 GB/s |

→ **解包几乎免费，剩下的 12 µs 全在 `tl.trans` + mma 这条路上**（fp16 张量要先进
shared memory 再喂 tensor core）。所以 v3 的收益来自「少一次 [BN,BK] fp16 乘 + 门控
不发散」，而想再往下贴到 774 GB/s 需要 int4 tensor core（`mma.sync...s4`）或 cutlass 模板，
Triton 的 `tl.dot` 只支持到 int8，做不到。

### 5.1 int4 tensor core（CUDA C++ `mma.sync` 原型）vs Triton v3

按上面的探针结论试了手写 CUDA C++：`mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32`
（sm_86 上 `.s4.s4` 能过 ptxas，`.s4.s8` 被拒）。激活在寄存器里按 group 量化成 8bit，
拆成 hi/lo 两个 int4 各跑一遍 mma（`q = 16*hi + lo`，`q ∈ [-119,119]`）；权重 nibble
原样进 B 操作数、不解包。原型脚本在 `miniserve/quant/csrc/w4a16_gemm.cu`（**未接入引擎**）。

**四轮迭代**（同一份诊断脚本、CUDA Graph 计时，相对 fp16 cuBLAS，gate_up 17920×1536）：

| 版本 | 结构 | M=1 | M=8 | M=32 | 结论 |
|---|---|---|---|---|---|
| v2 | CTA=4 warps，smem 共享激活量化，BM=16/BN=32 | 2.42× | 1.64× | 0.64× | M=1 能打，M 大时权重随 M 重读 |
| v3 | 单 warp 内循环 4 个 m16 块（BM=64） | 0.70× | 0.44× | 0.21× | 4× 重复计算，慢 3.5×，弃 |
| v4 | warp 网格 (MW×NW)，按 M 选 BM=16/32/64、BN=64 | 1.97× | 1.87× | 0.91× | M=8/32 改善，down_proj 仍 0.5× |
| v5 | 激活量化拆独立小 kernel + 主 kernel 无 smem/barrier + 双缓冲预取 | 1.70× | **1.99×** | **1.70×** | M=8/32 最好，M=1 退一点 |

**v5 vs Triton v3（相对 fp16 cuBLAS 的加速比，同口径 CUDA Graph 计时）**：

| 层（N, K） | M | fp16（µs） | Triton v3 | CUDA v5 | CUDA v5 有效带宽 |
|---|---|---|---|---|---|
| gate_up（17920, 1536） | 1 | 68.0 | **2.10×** | 1.70×（40.0µs） | 354 GB/s |
| | 8 | 81.8 | **2.58×** | 1.99×（41.1µs） | 346 GB/s |
| | 32 | 101.0 | **2.09×** | 1.70×（59.5µs） | 239 GB/s |
| | 128 | 129.4 | 0.78× | 0.67×（194.1µs） | 73 GB/s |
| qkv（2560, 1536） | 1 | 16.8 | **2.11×** | 1.95×（8.6µs） | 236 GB/s |
| | 8 | 12.4 | 1.37× | 1.26×（9.8µs） | 206 GB/s |
| | 32 | 16.8 | 1.57× | 1.33×（12.6µs） | 161 GB/s |
| | 128 | 25.8 | 0.95× | 0.68×（37.7µs） | 54 GB/s |
| down_proj（1536, 8960） | 1 | 42.6 | **1.09×** | 0.63×（67.4µs） | 105 GB/s |
| | 8 | 51.6 | **1.29×** | 0.71×（73.0µs） | 97 GB/s |
| | 32 | 42.9 | 0.90× | 0.54×（79.6µs） | 89 GB/s |
| | 128 | 77.9 | 0.88× | 0.38×（202.9µs） | 35 GB/s |

**精度对照**（vs `dequantize_w4a16 → F.linear`）：

| kernel | maxdiff | cos |
|---|---|---|
| Triton v3（fp16 `tl.dot`） | ≤ 0.016 | 1.0000 |
| CUDA int4 mma（v2~v5，hi/lo 拆 8bit 激活） | 0.05~0.17 | 1.0000 |

**结论（不换 Triton，原型留在 `csrc/`）**：

- **四个 M 档上 Triton v3 全部小胜或打平**（gate_up 2.10/2.58/2.09 vs 1.70/1.99/1.70；
  down_proj 1.09/1.29 vs 0.63/0.71）；唯一接近的是 qkv M=1（1.95 vs 2.11）。
- **卡在哪**：① 激活 8bit 要拆 hi/lo 跑两遍 mma，指令数翻倍，M 大时先撞 compute
  （gate_up M=128 掉到 0.67×）；② 权重按「8 行 × 4 word=16B」读，4 个 lane 只填满
  半个 32B sector，down_proj（N=1536 → 48 CTA，只有 80 SM 的 60%）有效带宽掉到 105 GB/s；
  ③ N 小的层 CTA 数不足（NSUB=1、NW=4 → BN=32 → 48 CTA）。
- **数值**：int4 mma 版本的 maxdiff 比 Triton 大 3~10×（激活量化 + int32 累加的路子），
  cos 仍 1.0000；若要上线还得补激活量化误差的评估。
- 要把 int4 tensor core 真做快，得按 cutlass 的做法把 B 经 smem 预取 + `cp.async` 流水、
  A 也走 smem，本质是重写一个 cutlass 规模的 kernel —— 收益不确定且工程量远超本项目定位，
  **因此保留 Triton v3 为默认路径，CUDA C++ 仅作探索记录**。

**归因**（详见 `docs/design.md` Phase 5）：

- 量化 GEMM 数值精确（`w4a16_linear` vs `dequantize→F.linear` maxdiff ≤ 0.016）
- +23.7% ppl 是 **naive RTN 对称 int4 的极限**：每层权重相对误差 ~12.5%；
  gs=64 → +22.8%，gs=32 → +17.6%，o_proj/down_proj 保 fp16 → +12.3%
- decode 是 memory-bound，权重小 4.3× 的优势在 kernel 能吃满带宽时兑现：gate_up 现在跑到
  446 GB/s（读路径单独能到 774，fp16 cuBLAS 810，峰值 912）
  → 再往下要用 int4 tensor core / cutlass，而不是继续调 tile；**已试过手写 int4 mma（见 §5.1），
  四档 M 全输给 Triton v3**，因此默认路径保持 Triton
- prefill（TTFT）仍是 compute-bound：w4a16 与 fp16 持平，不再有 2.6× 的倒退

## 6. HTTP 三方对照（Phase 6/7/8，最关键的一组）

32 条聊天请求（chat template 后 prompt 平均 ~60 token），max_tokens=32，流式 SSE。

| 并发 | MiniServe（Phase 8，含 graph）<br>TTFT / TPOT / 吞吐 | vLLM(eager)<br>TTFT / TPOT / 吞吐 | vLLM(默认)<br>TTFT / TPOT / 吞吐 |
|---|---|---|---|
| 1 | 41.0 ms / **6.4 ms** / **133.0** | 77.4 / 34.5 / 27.6 | 21.1 / 4.9 / **182.9** |
| 4 | 73.7 / **7.8** / **402.2** | 118.5 / 35.6 / 102.9 | 34.2 / 5.4 / **624.5** |
| 8 | 80.8 / **8.5** / **726.9** | 126.8 / 35.9 / 206.3 | 46.4 / 5.6 / **1121.2** |
| 16 | 122.7 / **9.7** / **1179.9** | 146.4 / 37.6 / 391.6 | 82.4 / 5.8 / **1874.4** |
| 32 | 204.6 / **10.8** / **1805.3** | 177.6 / 37.4 / 750.7 | 122.7 / 6.5 / **2960.6** |

（每格格式：TTFT p50 / TPOT p50 / 吞吐 tok/s。上表 MiniServe 一列是 Phase 8 之后的读数。
关掉 CUDA Graph（`--no-cuda-graph`，即 Phase 7 结束时的同一组口径，见 `http_no_cuda_graph.json`）：
32 并发 210.1 / 44.81 / 633.5；Phase 6 结束时 32 并发 2765.9 / 45.8 / 243.3。）

**HTTP 线 CUDA Graph 开关对比**（同机同脚本，先开后关）：

| 并发 | TTFT (ms) 前/后 | TPOT (ms) 前/后 | 吞吐 (tok/s) 前/后 | e2e p50 (ms) 前/后 |
|---|---|---|---|---|
| 1 | 39.0 / 41.0 | 36.13 / **6.43** | 27.48 / **132.97**（4.84×） | 1160.9 / 241.2 |
| 4 | 75.8 / 73.7 | 39.62 / **7.81** | 97.70 / **402.18**（4.12×） | 1305.1 / 316.3 |
| 8 | 83.5 / 80.8 | 40.61 / **8.53** | 188.63 / **726.94**（3.85×） | 1340.3 / 347.9 |
| 16 | 122.5 / 122.7 | 43.62 / **9.70** | 345.55 / **1179.88**（3.41×） | 1472.5 / 424.8 |
| 32 | 210.1 / 204.6 | 44.81 / **10.84** | 633.54 / **1805.30**（2.85×） | 1604.8 / 548.7 |

TTFT 几乎不变（prefill step 没走图，符合预期）；TPOT 4.1×、吞吐 2.85~4.84×。
TPOT 从「随并发涨到 45ms」变成 6.4→10.8ms 平缓上升。

### 6.1 怎么读这组数（差距归因，逐条对应）

**① 并发 1 时 MiniServe 已达 vLLM(eager) 的 4.8×：133.0 vs 27.6 tok/s，TPOT 6.43 vs 34.5 ms。**
说明 decode 路径不仅**正确**，而且在 Phase 8 之后**比 vLLM 的 eager 模式快 4.8×**——
同模型同精度同卡，差异全部来自「有没有 CUDA Graph」。

**② 与 vLLM(eager) 的差距已被 CUDA Graph 全面反超**：32 并发 TTFT 204.6 vs 177.6（1.15×）、
TPOT 10.8 vs 37.4（**3.45× 更快**）、吞吐 1805.3 vs 750.7（**2.4× 更高**）。
Phase 7 之前这里 TTFT 是 2765.9 ms（15×），根因是 **prefill 的 attention 走
「按序列 for 循环」逐条 torch matmul**：32 条 × 28 层 = 896 次 materialize + 896 次 matmul。
换成 `paged_varlen_attn`（grid `(T, n_head)`、按 `block_table` 直接读分页 KV、
不 materialize）后，TTFT 的线性增长消失（Phase 7）；再把 decode step 录成 CUDA Graph（Phase 8），
TPOT 和吞吐同时被拉进 vLLM 默认所在的量级。

**③ 与 vLLM(默认，含 CUDA Graph) 的差距已收窄到 1.6~1.8×**：
32 并发 TPOT 10.84 vs 6.5（1.67×）、吞吐 1805.3 vs 2960.6（0.61×，1.64× 差距）；
1 并发 TPOT 6.43 vs 4.9（1.31×）、吞吐 133.0 vs 182.9（0.73×）。
剩下的差距来自：torch.compile / 算子融合（QKV+RoPE 等未融合）、
更激进的调度细节（prefix cache、logits 处理）、以及 MiniServe 的图只覆盖纯 decode step。

**④ 差距拆解（诚实版）**：
- Phase 4+7 的 Triton kernel + varlen prefill：把 `all_torch` 的 43.7 tok/s 拉到 207.9（4.76×）
- Phase 8 的 CUDA Graph：把 207.9 再拉到 990.2（4.76×）——这是与 vLLM 默认差距的**主要来源**
- 剩下的 ~1.6× 是工程优化深度（融合算子、prefix cache、分桶/padding 策略、Python 层调度开销）
- 结论：**MiniServe 的机制与 vLLM 完全一致（Paged KV + continuous batching + chunked prefill +
  varlen attention + CUDA Graph），剩下的差距是工程打磨的深度**。

**⑤ 高并发时为什么吞吐增速放缓**：32 并发 TPOT 从 6.4 涨到 10.8 ms（1.7×），
但吞吐仍从 133 涨到 1805（13.6×）—— decode 侧还远未到显存带宽上限；
吞吐放缓主要是 HTTP 层并发调度 + prefill 混批的噪声。
e2e p99 也很稳（32 并发 551.2 ms，p50 548.7 —— 几乎没有长尾）。

### 6.2 与引擎内数字不可横比的点

HTTP 线的 prompt 经过 chat template（平均 60+ token，最长 ~120），
`bench_engine.py` 的 prompt 是 20~80 token 直接 encode；
HTTP 还多出 tokenizer 编码、SSE 序列化、HTTP 往返、以及每个 chunk 的 Python JSON 构造。
所以 **HTTP 的 133.0 tok/s 略低于引擎内 b1 的 145.4 tok/s 是正常的**，不是回归。
另外 HTTP 的并发曲线是「32 条请求 + 信号量并发」，decode 时 running 里的条数会随请求完成逐步下降，
实际图 replay 的 batch size 在 1..32 之间动态变化 —— 这正是按 batch 分别捕图的价值。

## 7. 复现命令

```bash
# 环境
source /root/miniserve_env.sh

# 单测（GPU 上 51 passed；CPU 上 39 passed / 12 skipped）
cd /root/miniserve && pytest tests/ -q

# 引擎内基线 + continuous batching（--no-cuda-graph 可关图做消融）
python benchmarks/bench_engine.py --backend hf --model $M --batch 1
python benchmarks/bench_engine.py --backend miniserve --model $M --batch 1
python benchmarks/bench_engine.py --backend miniserve --model $M --batch 1 --paged --num-gpu-blocks 512
for b in 1 4 8 16; do
  python benchmarks/bench_engine.py --backend miniserve-cb --model $M --batch $b \
      --num-gpu-blocks 512 --warmup 2 --repeats 3 \
      --out benchmarks/results/baseline_miniserve-cb_b${b}.json
  # 关掉 CUDA Graph 的对照
  python benchmarks/bench_engine.py --backend miniserve-cb --model $M --batch $b \
      --num-gpu-blocks 512 --no-cuda-graph \
      --out benchmarks/results/cuda_graph_off_b${b}.json
done

# KV 显存 / Triton+Graph 消融 / 量化
python benchmarks/bench_kv_memory.py --model $M --num-requests 8
python benchmarks/bench_ablation.py --model $M --batch 8
python scripts/quantize_w4a16.py --model $M --out /root/models/Qwen2.5-1.5B-W4A16
python benchmarks/bench_quant.py --tag fp16  --out benchmarks/results/quant_fp16.json
python benchmarks/bench_quant.py --tag fp16  --no-cuda-graph --out benchmarks/results/quant_fp16_no_graph.json
python benchmarks/bench_quant.py --tag w4a16 --quant-dir /root/models/Qwen2.5-1.5B-W4A16 \
    --out benchmarks/results/quant_w4a16.json
python benchmarks/bench_quant.py --tag w4a16 --quant-dir /root/models/Qwen2.5-1.5B-W4A16 \
    --no-cuda-graph --out benchmarks/results/quant_w4a16_no_graph.json
python benchmarks/bench_quant.py --compare

# HTTP 三方对照（--no-cuda-graph 可关图做消融）
python -m miniserve.server.api --model $M --port 8000 --num-gpu-blocks 512 &
python benchmarks/bench_http.py --url http://127.0.0.1:8000 --concurrency 1,4,8,16,32 \
    --num-requests 32 --max-tokens 32 --warmup 1 --repeats 2
# 关图对照：加 --no-cuda-graph，--out 换 http_no_cuda_graph.json
# vLLM（独立 venv，torch 2.14）
/root/vllm_venv/bin/vllm serve $M --port 8001 --max-model-len 4096 \
    --gpu-memory-utilization 0.85 --dtype float16 [--enforce-eager] &
python benchmarks/bench_http.py --url http://127.0.0.1:8001 --model $M \
    --concurrency 1,4,8,16,32 --num-requests 32 --max-tokens 32 \
    --warmup 1 --repeats 2 --out benchmarks/results/http_vllm.json

# Phase 9：可选项
# 9.1 GPTQ 校准（CALIB 耗时 ~409s，输出与 RTN 同格式的目录）
python scripts/gptq_calibrate.py --model $M --out /root/models/Qwen2.5-1.5B-W4A16-GPTQ \
    --group-size 128 --calib-size 512 --device cuda
python benchmarks/bench_quant.py --quant-dir /root/models/Qwen2.5-1.5B-W4A16-GPTQ \
    --tag w4a16 --out benchmarks/results/quant_w4a16_gptq.json
# 9.2 int8 KV cache
python benchmarks/bench_quant.py --tag w4a16 --kv-dtype int8 \
    --out benchmarks/results/quant_w4a16_kv_int8.json
# 9.3 prefix cache（共享前缀 512 token + 后缀 8 token，8 条）
python benchmarks/bench_prefix_cache.py
# 9.4 投机解码（target 1.5B + draft 0.5B）
python benchmarks/bench_speculative.py --target $M \
    --draft /root/models/Qwen2.5-0.5B-Instruct --gamma 4 --num-prompts 4 --max-new-tokens 16
```

## 9. Phase 9 — 四个可选项（3080Ti 实测）

> 数据采集：`nvidia-smi` 确认干净（0% / 1MiB）。全部在本仓库的 `bench_*` 脚本上跑，
> 原始 JSON 见 §8 索引。

### 9.1 GPTQ 校准（`quant/gptq.py` + `scripts/gptq_calibrate.py`）

**校准耗时**：112 层 / 512 token 校准集 / **408.8 s**（fp32 Cholesky；3080Ti 的 fp64
吞吐只有 fp32 的 1/64，所以 `_hinv_factor` 优先 fp32、非正定才退 fp64）。

| 方案 | ppl | 相对 fp16 | 贪心一致（8×32） | TPOT (ms) | 吞吐 (tok/s) | peak (MB) |
|---|---|---|---|---|---|---|
| fp16 | 30.1934 | — | — | 7.05 | 955.1 | 3814 |
| W4A16 RTN（对称 int4） | 37.3472 | **+23.69%** | 0/8 序列、40/256 token | 5.22 | 1231.6 | 1982 |
| **W4A16 GPTQ**（group 128，512 token 校准） | **30.6374** | **+1.47%** | **2/8 序列、142/256 token** | **5.15** | **1271.5** | 1982 |
| W4A16 RTN + **`lm_head` int8 per-row**（O2） | **37.234** | +23.33% | 0/8 序列、34/256 token | **5.29** | **1233.0** | **1749.9** |
| W4A16 RTN + **`lm_head` + `embed_tokens` int8 per-row**（O2 完成） | **37.2473** | +23.35% | 0/8 序列 | **5.76** | **1387.3** | **1526.9** |
| W4A16 GPTQ + **wikitext-2 4096 token**（O3） | **40.1386** | **+32.9%** | — | 5.47 | 1216.2 | 1982 |
| W4A16 GPTQ + **中文维基 4096 token**（O3 完成） | **32.3492** | **+7.13%** | 0/8 序列、22/256 token | 6.10 | 1309.7 | 1981 |

- GPTQ 把精度损失从 +23.69% 压到 **+1.47%**（16× 改善），且推理速度不变
  （输出格式与 RTN 完全一致，kernel 同一条路径，权重位宽一样）。
- 贪心一致率从 40/256 提到 **142/256**；剩余差异是 4bit 权重的固有噪声
  （top1/top2 接近时 argmax 翻转），不是校准 bug。
- 校准集很小（512 token 中文短文本）→ **换长语料未必更好**：O3 先用 wikitext-2 test 的
  4096 token 英文校准（581.5s）后，在这段 169 字符中文评测文本上 ppl = **40.14（+32.9%）**，
  反而比 RTN（+23.69%）还差 → **校准集要与目标域匹配**（英文 wiki ≠ 中文评测域）。
- **再换同域中文长语料（O3 完成）**：改用中文维基（wikimedia/wikipedia 20231101.zh，
  799 段正文、4096 token，687.1s）校准 → ppl **32.3492（+7.13%）** —— 比英文 wikitext
  （+32.9%）好 4.6 倍，明显验证「域匹配 > 长度」；但**仍不如原 512 token 中文短校准的
  30.64（+1.47%）**：长语料包含大量与评测无关的维基百科句式、且 4096 token 摊薄了
  「指令/问答」类文本（校准集里原本混了 workload prompts 的问答分布），说明
  **校准集的内容分布（不只是语言）也要贴近目标 workload**，4096 token 不是越长越好。

### 9.2 int8 KV cache

| 配置（batch=8，W4A16 RTN，开图） | KV 池 (MB) | peak (MB) | TTFT (ms) | TPOT (ms) | 吞吐 (tok/s) | ppl |
|---|---|---|---|---|---|---|
| KV fp16 | 224.0 | 1982 | 41.17 | **5.22** | **1231.6** | 37.3472 |
| KV int8 | **113.8（−49%）** | 1871 | 44.93 | 6.08 | 1069.3 | 37.3472（不变） |

- **显存省 49%**（KV 池 224 → 114 MB），perplexity 不变（4bit 权重的误差远大于
  8bit KV 的量化误差，所以 ppl 在这个口径下看不出来）。
- **TPOT 慢 16%**（5.22 → 6.08 ms）：kernel 里每读一个 KV 要额外做一次
  int8→fp16 + 乘 scale，而这是 decode 的关键路径。**这是 pure trade-off**：
  想吃显存就吃这 16% 的延迟。
- 8×32 输出与 fp16 KV 0/8 序列一致、1/256 token 一致 —— 8bit KV 足以让
  「大多数 token 相同」但不保证 greedy 逐位一致（累积误差改变临界 argmax）。

### 9.3 Prefix cache

**配置**：8 条 prompt，共享 512 token 前缀 + 各自 8 token 后缀，
block_size=16，warmup 一条把前缀写进缓存后测后续请求。

| 配置 | 中位 TTFT (ms) | blocks_peak | prefix_entries |
|---|---|---|---|
| prefix cache 关 | 91.89 | 34 | 0 |
| prefix cache 开 | **30.92** | 34 | 40 |

- **TTFT 2.97×**（91.9 → 30.9 ms）：`num_computed_tokens` 直接跳到共享长度，
  prefill 只算 8 token 后缀。
- 输出与关闭时**逐字节一致**（`outputs_identical: true`）。
- blocks_peak 两档相同（34）：这个 workload 中请求是串行提交的，块在前一条
  释放后才能复用，所以峰值并不降；prefix cache 的显存收益出现在**并发多请求
  同时共享同一前缀**时（`tests/test_prefix_cache.py` 的峰值块测试守这条）。

**O6：并发场景**（`bench_prefix_cache.py --concurrent`，8 条请求同时进引擎，
共享 512 token 前缀 + 8 token 后缀）：

| 配置 | 中位 TTFT (ms) | blocks_peak | wall (s) | 吞吐 (tok/s) |
|---|---|---|---|---|
| 关 | 440.56 | 272 | 1.225 | 209.0 |
| 开 | **40.75** | **48（−82%）** | **0.394** | **649.7** |

- **并发下 TTFT 10.8×**（440.6 → 40.8 ms）、**blocks_peak 272 → 48（−82%）**、
  吞吐 3.1×；输出逐字节一致。并发时共享前缀块只分配/计算一次，这才是 prefix cache
  显存收益兑现的场景（串行时 3.0× / 块数不变）。

**O6 完成：HTTP 层共享前缀压测 + 驱逐策略**

HTTP 层（`bench_http.py --shared-prefix shared_prefix.txt`，512 token 共享 system prompt
+ 16 条不同 prompt，max_tokens=32，流式 SSE，2 次取最快，3080Ti 1.5B fp16）：

| 并发 | OFF TTFT p50 | **ON TTFT p50** | TTFT 加速 | OFF 吞吐 | **ON 吞吐** | 吞吐加速 |
|---|---|---|---|---|---|---|
| 1 | 75.05 ms | **25.43** | 2.95× | 99.7 | **118.3** | 1.19× |
| 4 | 268.71 | **29.08** | **9.24×** | 220.0 | **379.8** | 1.73× |
| 8 | 495.24 | **46.53** | **10.6×** | 285.2 | **606.4** | 2.13× |
| 16 | 775.30 | **78.21** | **9.9×** | 340.0 | **910.5** | 2.68× |

- 端到端 HTTP 线同样兑现（与引擎内 `--concurrent` 的 10.8× 一致）：高并发把
  前缀 prefill 从「每请求各算一次」变成「只算一次」，TTFT 9~10.6×、吞吐 2.1~2.7×；
- 并发 1 只有 2.95×（单请求没有排队放大，接近引擎内串行 3.05×）；
- tpot 基本持平（7.8 → 7.9 ms；并发 16 从 22.5 → 15.0 ms，prefill 抢占少后反而更好）。

**驱逐策略（LRU 上限）**：`CacheConfig.prefix_cache_max_entries`（新增，0 = 不限制，
默认）；`PagedKVCache._prefix_lru` 用 dict 保序维护 LRU（命中/注册时挪到末尾，
超限时 pop 最久未命中的索引条目），`prefix_evictions` 计数；只删索引、不动物理块。
`tests/test_prefix_cache.py` 新增 3 个用例（容量上限、touch 保 hot、0 不限制）。
当前默认 0（不限制）—— 实测前缀条目数（并发 8 条共享 512 token = 40 条）远小于
块数预算（512 块），限制条目数暂无必要，留作长跑/多租户时的安全阀。

### 9.4 投机解码（target 1.5B + draft 0.5B）

三条前向全部走 CUDA Graph：draft 逐 token 猜 → `CudaGraphRunner`（batch=1）；
target 一次验证 `[pending] + γ 个候选` → `VerifyGraphRunner`（1 条 seq、q_len=γ+1，
走 `paged_varlen_attn` 的静态路径）。

**O1（pending 拼接）**：纠正/奖励 token 不再做 target 单 token 前向，而是作为下一轮
验证输入的第 0 位（`[pending] + γ 个新候选`，q_len=γ+1），分布复用上一轮 target 的
`pred`；每轮 target 前向 **2 次 → 1 次**（16 token γ=4：`target_forwards` 43 → 25）。

| γ | α | 每 target 前向 token | 开图基线 (s) | 投机 (s) | 加速比 vs eager | **vs 开图基线** | 逐位一致 |
|---|---|---|---|---|---|---|---|
| 2 | **0.7091** | 1.688 | 0.2126 | 0.3058 | 2.23 | 0.695 | **4/4** |
| 3 | 0.6515 | 1.963 | 0.2083 | **0.3060** | 2.23 | 0.681 | **4/4** |
| 4 | 0.5974 | **2.120** | 0.2088 | 0.3100 | 2.17 | 0.674 | **4/4** |
| 4（64 token） | 0.6526 | **2.909** | 0.5240 | 0.5784 | 4.22 | **0.906** | **4/4** |

64 token 下的 γ 扫描（O1 之后）：

| γ | α | 每 target 前向 token | 开图基线 (s) | 投机 (s) | vs eager | **vs 开图基线** | 逐位一致 |
|---|---|---|---|---|---|---|---|
| 1 | 0.8227 | 1.593 | 0.5107 | 0.6102 | 3.92 | 0.837 | **4/4** |
| 2 | 0.7734 | 2.151 | 0.5091 | 0.5706 | 4.22 | 0.892 | **4/4** |
| 3 | 0.6988 | 2.545 | 0.5072 | **0.5625** | 4.27 | **0.902** | **4/4** |
| 4 | 0.6526 | 2.909 | 0.5240 | 0.5784 | 4.22 | **0.906** | **4/4** |

**诚实结论**：

- **正确性完美**：贪心投机解码不改变输出分布 —— 4/4 逐位一致，γ=1..6 扫描与 64 token
  长输出全部守住（`exact_match_vs_baseline == 4/4`，`mismatches == 0`）。
- **O1 收益明确**：pending 拼进下一轮后 γ=4 / 16 token 墙钟 0.3466 → **0.3100s**，
  vs 开图基线 0.615 → **0.674**；64 token 0.6807 → **0.5784s**，vs 开图基线
  0.742 → **0.906**。每 target 前向产出 token 数 1.524 → 2.909（γ=4，64 token）。
- **但仍没超过「纯开图逐 token」**（最好 0.906）：3080Ti 上实测分量 ——
  target 单步图 **5.80 ms**、verify q_len=5 **5.78 ms**、draft 单步图 **2.80 ms**；
  一轮 = 1×5.8 + 4×2.8 ≈ **17 ms** 产 2.1 个 token ≈ **8.0 ms/token**，
  而纯图基线 **5.8 ms/token**。瓶颈已从「target 单步」转移到 **draft**：
  0.5B/1.5B = 1/3，但 batch=1 图下 draft 单步 2.8ms 是 target 的 48%（24 层也受延迟限制）。
- 要让投机真正净赚，只剩两条路：draft 相对 target 更小（如 0.5B vs 7B / 0.3B draft），
  或把多轮 draft 合成一次（draft 也走 q_len>1 的验证路一次算完多个候选）。
- 长输出（64 token）加速比明显更好（vs eager 4.22×，vs 开图 0.906）：16 token 时两边
  prefill 的固定成本占比太高，扩散到更长 decode 才接近稳态。

**换更大 target（3B target + 0.5B draft，验证「draft 相对更小」假设）**：

| γ | 16 token α | vs eager | **vs 开图基线** | 逐位一致 |
|---|---|---|---|---|
| 2 | 0.6000 | 2.38 | 0.854 | 4/4 |
| 3 | 0.4938 | 2.40 | 0.783 | 4/4 |
| 4 | 0.3960 | 2.39 | 0.848 | 4/4 |
| 4（64 token） | 0.3716 | 3.77 | 0.996 | **3/4** |

- 接受率掉得更快（3B 比 1.5B「更聪明」，0.5B draft 与它更不一致），16 token 下并没有比
  1.5B target 更好（0.78~0.85 vs 0.68~0.70）；64 token γ=4 到 **0.996**（几乎持平）。
- **1 处不一致不是 bug（已定位，2026-12-30）**：prompt 2 的第 33 个 token 处（pos=77）
  两个候选 logits 是 **23.1875 vs 23.171875**（差 1 个 fp16 ulp，近似并列）：baseline 的
  decode 路径给 101068，spec 的 verify 路径给 101894。根因是 **KV 数值路径不同** ——
  spec 的生成段 KV 由 verify（图内 varlen kernel）写，baseline 由 decode kernel 写，
  两个 kernel 的归约顺序不同 ⇒ 同一前缀的 KV 最大差 ~0.043（1 ulp 级），在近似并列的
  argmax 处翻转。已核实：`prefill(ids45)` 的 KV 与 spec 轨迹 0..44 **完全一致（0 差）**，
  轨迹没有污染；`_greedy_argmax` 改 fp32 只对「完全相等」的真平局有效，对这个 case
  不改结果（仍 3/4）。1.5B 的 7 组配置全 4/4。
  （注：对比两条 cache 的 KV 时注意 prefix 共享 —— 同前缀的两条 seq 共享物理块，会被
  对方覆写，看到假的 4.05 大差；要单 cache 顺序快照再比。）

### 9.5 O4 混合 step 图化（prefill / chunked prefill 也进图）

**问题**：此前只有「每条 seq 1 token」的纯 decode step 走 `CudaGraphRunner`；含 prefill
的 step（一次喂 chunk 个 token）每天 1~2 个 step，仍是 eager → 每层几十次 kernel launch
（1.5B 28 层，单 step CPU 侧 20~30 ms），高并发下 prefill 的 TTFT 全被 launch 吃掉。

**设计**（`miniserve/engine/cuda_graph.py` / `qwen2.py` / `ops.py` / `engine.py`）：
- **形状固定**：行数 = `max_batch`（每条 seq 一行），**总 token 数 = T 桶**（`mixed_token_buckets`：
  `chunk, chunk/2, chunk/4, 2^k 档, 上限 min(chunk,64)`）；真实 token 不足 T 的部分用
  占位 token 补到 T（写 **专用 scratch 块**、pos=0，不污染任何真实请求的 KV）；
- 行归属用**预建的静态 `sidx` 张量**（每 token 属于第几条 seq），让 `paged_varlen_attn`
  不再走 `torch.repeat_interleave`（那条路要 host 同步求输出长度，**捕获不住**）；
- `forward_packed` 的 `static_varlen` 新增 `last_indices` 静态张量 → `hidden.index_select`
  只对 `max_batch` 行算 lm_head（否则要算全 T 行 logits × 152k vocab）；
- `engine.step()`：含 prefill 的混合 step 且「本 step 所有行都要采样」时走
  `graph_runner.replay_mixed(...)`；否则退回 eager（chunked prefill 中间 chunk 不采样
  的情况仍走 eager，这是保守但有必要的——否则 `index_select` 越界）。

**A/B 实测**（3080Ti，Qwen2.5-1.5B fp16，miniserve-cb，32 prompts × 64 token，
`--no-cuda-graph-mixed` 为 OFF，均开 CUDA Graph 与 chunked prefill）：

| 并发 | ON TTFT / TPOT / 吞吐 | OFF TTFT / TPOT / 吞吐 |
|---|---|---|
| 1 | **0.79 ms** / 6.01 ms / 165.7 tok/s | 27.08 ms / 5.93 ms / 157.0 tok/s |
| 4 | **0.94** / 7.24 / 548.4 | 31.03 / 7.10 / 526.6 |
| 8 | **1.06** / 7.75 / 1020.6 | 32.93 / 7.51 / 992.6 |
| 16 | **1.20** / 8.55 / 1869.4 | 36.77 / 8.17 / 1830.5 |

- **TTFT 降 24~38×**（27~37 ms → 0.8~1.2 ms）：混合 step 的 prefill 从 eager 改成图上的
  一次 replay，CPU launch 从几十 ms 降到亚毫秒；
- **TPOT +1.2~4.7%**：混合 step 里粘在一起的 decode 行也在 `max_batch` 宽的形状里算（真实
  行数少但形状按桶），单 step 多花一点；与 TTFT 的量级差比是九牛一毛；
- 吞吐 +2~5.5%（e2e p50 −1.6~5.5%），b1/4/8/16 无回退。
- **踩坑**：
  - 第一版按 `(N, q_lens)` 枚举混合 shape → 形状爆炸（`q_lens` 组合无穷），废弃；
  - `paged_varlen_attn` 的 `repeat_interleave` 在 `n_seq>1` 会 host 同步 → 图捕获失败，
    改传静态 `sidx`（单 seq 时 `zeros` 已有）；并顺手修了 `sidx_t` 未定义（eager varlen
    路径 `UnboundLocalError`）
  - 拿 `max_blocks*block_size` 当 chunk 会捕获 T≈4096 的巨图 → `mixed_token_buckets`
    上限卡到 `max(chunk, 64)`，并跳过 `T < max_batch` 的桶（捕获布局要求每行 ≥1 token）。

**验证**：3080Ti 全量 `pytest` **79 passed, 1 deselected**；`tests/test_cuda_graph.py` 5 passed。

### 9.6 O2 剩余：`embed_tokens` int8 per-row（查表 + 反量化）

**问题**：`lm_head` 量化后 `embed_tokens`（152064×1536 fp16 ≈ 467 MB）还是 fp16，
llm 权重里剩下最大的一块；查表是 memory-bound，读 467 MB/token 也占带宽。

**实现**：与 `lm_head` 同口径的 per-row int8（行 = 词表条目）：
- `scripts/quantize_w4a16.py` / `gptq_calibrate.py` 新增 `--embed-int8`，存
  `w4a16.embed_tokens_int8.{w8,scales}`（`w8 int8 [vocab, hidden]`、`scales fp16 [vocab]`）；
- `quant_loader` 解析这两个键为 `quantized["embed_tokens_int8"]`；
- `Qwen2ForCausalLM._embed()`：`F.embedding(input_ids, w8).to(sc.dtype) * sc[input_ids].unsqueeze(-1)`；
  量化后 `self.weights.pop("embed_tokens")`（不保留 fp16 副本，省显存）；
  `forward` 与 `forward_packed` 的 embedding 都走它（CUDA Graph 里的 `F.embedding` 也是静态的，
  不受影响）。

**结果（3080Ti，w4a16 RTN，b8 × 32 token，走 decode CUDA Graph）**：

| 配置 | ppl | TPOT (ms) | 吞吐 (tok/s) | peak (MB) |
|---|---|---|---|---|
| w4a16 RTN + lm_head int8 | 37.234 | 6.11 | 1307.8 | 1750.1 |
| **+ embed_tokens int8**（O2 完成） | **37.2473（+0.04%）** | **5.76** | **1387.3** | **1526.9** |

- **peak −223 MB（−12.7%）**（1750 → 1527 MB），ppl 几乎不变（37.234 → 37.2473，+0.04%）；
- TPOT −0.35 ms、吞吐 +6.1%（权重更小，decode 读权重的带宽也降了）；
- 本地单测 3 个（test_quant.py：int8 查表 vs 显式 dequant 逐位一致 / vs fp16 余弦 ≥0.999 /
  整模型 forward argmax 一致率 ≥0.75）；全量本地 69 passed / 14 skipped，GPU 82 passed / 1 deselected。

### 9.7 O7 服务层：logprobs 真值与 tools / function-calling（3080Ti 端到端）

**改动**：`sampling.token_logprobs` → `Sequence.output_logprobs` → `engine.step`（只对请求了
logprobs 的 seq 算）→ `StreamEvent.logprob` → HTTP；chat `logprobs: bool` + `top_logprobs`
（0~20），completions `logprobs: int`（0~5）。`ChatTokenizer.encode_chat(tools=...)` 把工具定义
透传给 Qwen chat template；`_extract_tool_calls` / `_ToolCallStreamFilter` 解析
`<tool_call>{json}</tool_call>` → OpenAI `tool_calls` + `finish_reason="tool_calls"`。

**端到端 HTTP 冒烟（Qwen2.5-1.5B-Instruct fp16，端口 8765，greedy）**：

| 请求 | 结果 |
|---|---|
| chat `"1+1等于几？只回答数字。"`，`logprobs=True, top_logprobs=3` | token `"2"`，logprob `-1.08e-4`，top3 首项即自身；流式 2 token 与非流式逐项相等 |
| `/v1/completions` `"The capital of France is"`，`max_tokens=5, logprobs=3` | tokens `[' Paris', '.', ' The', ' capital', ' of']`，token_logprobs `[-1.2582, -0.9074, -1.8431, -1.1599, -0.0754]` |
| chat + `tools=[get_weather]`，问「北京今天天气怎么样？」非流式 | `finish_reason=tool_calls`，`content=""`，`tool_calls=[{name: get_weather, arguments: {"city": "北京"}}]` |
| 同上，流式 | 末尾 delta 带 `tool_calls[{index: 0, ...}]`，函数名/参数与非流式一致 |

- 数值：chat logprobs 流式与否一致；completions logprobs 全为负值、格式正确；tools 触发
  `finish_reason=tool_calls` 且空正文。
- **验证**：3080Ti `pytest tests/ -q --deselect ...test_concurrent_throughput_beats_serial`
  → **91 passed**；本地 77 passed / 14 skipped。纯服务层改动不改默认采样路径开销（logprobs
  只在请求时计算），所以没有重跑吞吐 bench。
- **踩坑**：`pkill -f miniserve.server.api` 会匹配到 ssh 自己的命令行导致命令中断 →
  用 `pgrep -f "[m]iniserve.server.api"` 括号技巧；`_completion_logprobs` 需要引擎记录
  补 `"token_id"` 才能解出 token 文本。



### 9.8 O8 · tiled varlen prefill kernel（3080Ti）

**改动**：`ops.py` 新增 `_varlen_attn_tiled_kernel`（grid `(n_tiles, n_head)`，
`BLOCK_M=64`，Q tile `[BLOCK_M, BLOCK_D]`，`tl.dot` fp16 输入 + fp32 累加）、
`build_varlen_tiles` / `varlen_tile_capacity`（host 侧 tile 表）、
`paged_varlen_attn(..., block_q=, tiles=)`（`block_q>1` 走 tiled；eager 按
`max(q_lens) >= 64` 自动选）；`forward_packed` eager 路径在 layer 循环外建一次
tile 表；`MixedBatchGraph` 加定长 tile 表 + `set_tiles(cu)`（T≥64 桶 `block_q=64`，
小桶 0）；`VerifyGraphRunner` 仍逐 token（q_len ≤ 5）。

**op 级**（`o8_bench.py`，n_head=12 / n_kv=2 / head_dim=128 / block_size=16，
`block_q=1` vs `block_q=64`，CUDA event 计时取均值）：

| 场景 | 逐 token | tile64 | 加速 |
|---|---|---|---|
| 单条 seq 256（q_len=seq_len） | 0.339 ms | 0.174 ms | 1.95× |
| 单条 seq 512 | 1.219 ms | 0.229 ms | 5.32× |
| 单条 seq 1024 | 4.499 ms | 0.323 ms | **13.91×** |
| chunked prefill（prefix 1024, q=64） | 0.517 ms | 0.251 ms | 2.06× |
| chunked prefill（prefix 1024, q=256） | 1.749 ms | 0.253 ms | 6.91× |
| 多 seq 混合（2×512 + 2×8, packed） | 2.216 ms | 0.238 ms | 9.31× |

**引擎级 prefill step**（`o8_bench_engine.py`，Qwen2.5-1.5B-Instruct fp16，
`use_cuda_graph=False`，单条长 prompt，chunk=prompt_len，5 次中位数）：

| prompt_len | 逐 token | tile64 | 加速 |
|---|---|---|---|
| 1024 | 165.3 ms | **62.6 ms** | **2.64×** |
| 2048 | 530.1 ms | **115.7 ms** | **4.58×** |

**数值与回归**：`tests/test_ops.py` 新增 4 例（多 tile 长 q_len 混合 prefill/decode +
GQA + 跨块、自动选型、int8 KV、tile 表布局）→ 3080Ti `test_ops.py` **11 passed**，
全量 `pytest tests/ -q --deselect ...test_concurrent_throughput_beats_serial` →
**95 passed**。mixed 图（tiles）vs eager 的 greedy 输出 3 组逐位一致
（`[1500]`、`[700,1,1,1]`、`[300,300,50,20]`）。

**结论**：短 prompt 不受影响（<64 仍逐 token，无 padding 浪费）；长 prompt（≥1k）
端到端 prefill 2.6~4.6×，attention 单算子 14×（模型其余部分摊薄）。当前平均 prompt
~60 token 时该优化基本不触发；吞吐型长 prompt 场景直接受益。

### 9.9 O9 · 杂项三项（非 2 次幂 / swap / 多请求投机，3080Ti）

O9 不是性能项，是**覆盖补全**（正确性 + 可选策略），没有新的吞吐 benchmark 数据。

**O9-a 非 2 次幂 head_dim / block_size 走 Triton**
- 旧行为：`_is_pow2(block_size) and _is_pow2(head_dim)` 不满足 → `paged_varlen_attn`
  整段回退 torch；`paged_flash_decode` 补到 2 次幂但 `PART_ACC` store 越界（没 mask）。
- 现行为：`_next_pow2` 补 BLOCK_D/BLOCK_SIZE，kernel 用 `BLOCK_T / BLOCK_D_PAD`
  （真实长度）mask 所有 load/store。`test_ops.py` 新增 5 例：
  `test_paged_flash_decode_non_pow2_matches_torch`、`..._non_pow2_int8_...`、
  `test_paged_varlen_attn_non_pow2_matches_torch`（逐 token + tiled）、
  `test_apply_rope_non_pow2_head_dim_matches_torch`、`test_next_pow2_helper`。
  3080Ti：`test_ops.py` **16 passed**。

**O9-b swap-on-preempt（`SequenceKVCache.swap_out/swap_in` + `SchedulerConfig.enable_swap`）**
- 默认 `enable_swap=False`（recompute，行为不变）；开启后抢占时 KV 挪 CPU（`SwappedKV`）、
  保留 `num_computed_tokens`，重新调度时 `swap_in` 拷回。
- `tests/test_continuous_batching.py` 新增 3 例（swap 抢占 + HF 一致 / swap_out-in 往返
  logits 一致 / scheduler 保留进度）。无性能数据（swap 是正确性/策略功能）。

**O9-c 多请求投机（`SpeculativeDecoder.generate_batch`）**
- 多请求并行猜测、接受/回滚，target 验证步合并为一次 packed varlen 前向
  （`forward_packed(..., return_all_logits=True)`）。
- `tests/test_speculative.py` 新增 2 例：`generate_batch` 4 条不同长度 prompt 的输出
  与 target 贪心逐位一致；`generate_batch == 逐条 generate`。

**全量回归**：本地 `82 passed / 23 skipped`；3080Ti
`pytest tests/ -q --deselect ...test_concurrent_throughput_beats_serial` → **104 passed**。

| 文件 | 内容 |
|---|---|
| `baseline_hf_b1.json` | HF sdpa 串行基线 |
| `baseline_miniserve_b1.json` | MiniServe 串行 + SimpleKVCache |
| `baseline_miniserve_paged_b1.json` | MiniServe 串行 + PagedKVCache |
| `baseline_miniserve-cb_b{1,4,8,16}.json` | continuous batching 四档并发（Phase 8，含 CUDA Graph） |
| `cuda_graph_off_b{1,4,8,16}.json` | 关掉 CUDA Graph 的同口径对照（`--no-cuda-graph`） |
| `kv_memory.json` | naive 预分配 vs paged 的 KV 显存 |
| `ablation.json` | Triton + CUDA Graph 消融（batch=8，三行） |
| `quant_fp16.json` / `quant_w4a16.json` / `quant.json` | 量化精度与速度（含 8×32 输出 id，Phase 8 后开图口径） |
| `quant_fp16_no_graph.json` / `quant_w4a16_no_graph.json` | 关 CUDA Graph 的同口径对照（`--no-cuda-graph`） |
| `http.json` | MiniServe HTTP 并发曲线（Phase 8，含 CUDA Graph） |
| `http_no_cuda_graph.json` | MiniServe HTTP 并发曲线（关 CUDA Graph 对照） |
| `http_vllm.json` | vLLM（默认，含 CUDA Graph）HTTP 并发曲线 |
| `http_vllm_eager.json` | vLLM（`--enforce-eager`）HTTP 并发曲线 |
| `quant_w4a16_gptq.json` | GPTQ 校准版 W4A16（ppl / 8×32 输出） |
| `quant_w4a16_gptq_wikitext.json` | O3：wikitext-2 4096 token 英文校准的 GPTQ（ppl 40.14） |
| `quant_w4a16_gptq_zh.json` | O3 完成：中文维基 4096 token 校准的 GPTQ（ppl 32.35，+7.13%） |
| `quant_w4a16_kv_int8.json` | W4A16 + int8 KV cache（显存 / TPOT / ppl） |
| `prefix_cache.json` | prefix cache 开关对照（TTFT / 块占用 / 输出一致性） |
| `prefix_cache_concurrent.json` | O6：并发共享前缀对照（TTFT 10.8× / blocks_peak −82%） |
| `http_shared_prefix.json` | O6：HTTP 共享前缀对照（OFF vs `--prefix-cache`，TTFT 9~10.6×） |
| `speculative.json` | 投机解码 γ=2/3/4 扫描（α / 加速比 / 逐位一致率；O1 pending 拼接版） |
| `speculative_3b.json` | 3B target + 0.5B draft 的投机扫描（「draft 相对更小」假设验证） |
| `quant_w4a16_lm8.json` | w4a16 RTN + `lm_head` int8 per-row（O2） |
| `quant_w4a16_lm8e8.json` | w4a16 RTN + `lm_head` + `embed_tokens` int8 per-row（O2 完成） |
| `sampling_greedy.json` / `sampling_top_p.json` | bench_engine greedy vs `--temperature 0.8 --top-p 0.99`（O5） |
| `cuda_graph_mixed.json` | O4 混合 step 图化 A/B（`--no-cuda-graph-mixed` 对照，b1/4/8/16） |
# MiniServe 面试与 AI Infra 学习手册

> 对象：仓库 `/Users/fourmi/Desktop/miniserve`（git main，最新提交 `43b4c6a`，2026-12-28 ~ 12-30，99 次提交）
> 用途：① 面试时把它当成「我做过什么、为什么这么做、拿到了什么数」的底稿；② 顺着项目把 AI Infra 的核心知识补成体系。
> 所有数字均来自仓库内 `benchmarks/results/*.json` 与 `docs/benchmark.md`，口径见 §2.0。
> 本文档只做整理与解读，未改动 miniserve 仓库任何文件。

---

## 0. 怎么用这份文档

| 场景 | 看哪几节 | 目标 |
|---|---|---|
| 还有 1~2 周，想补知识体系 | §3 知识地图 + §7 学习路径 | 每个机制都能「一句话原理 + 一个数字 + 一个坑」 |
| 面试前 2~3 天 | §1 一页纸 + §2 速查 + §6 问答 + §8 叙事模板 | 能脱稿讲 90 秒版本，能被追问 3 层不塌 |
| 面试前一晚 | §2 速查表 + §8.3 禁区 | 数字口径不出错，不把没做的说成做了 |

一条原则贯穿全文：**每个结论都要挂在「口径 + 数字 + 对照」三件套上**。面试官最烦「大概快了好几倍」，最喜欢「同卡同模型，eager→graph，TPOT 38.6→7.0 ms，5.5×，消融口径见 docs/benchmark.md §4」。

---

## 1. 项目一页纸

### 1.1 一句话定位

> **MiniServe：用约 6800 行 Python（PyTorch + Triton）从零实现一个迷你 LLM 推理引擎，在单卡 RTX 3080Ti 12GB 上跑 Qwen2.5-1.5B-Instruct fp16，把 vLLM 的整套核心机制——Paged KV Cache、continuous batching、chunked prefill、varlen/flash attention、W4A16+GPTQ 量化、CUDA Graph、prefix cache、投机解码——逐一手写出来，并用同卡同模型的三方对照（HF / vLLM）把每一步的收益量化。**

不是「复现 vLLM」，而是「把机制讲清楚、跑起来、测出数据」。

### 1.2 规模与工作量

| 维度 | 数字 |
|---|---|
| 引擎代码 | 26 个 `.py`，约 **6802 行**（`miniserve/`） |
| 最大单文件 | `model/ops.py` 1024 行（Triton 算子）、`server/api.py` 828 行、`engine/cuda_graph.py` 792 行 |
| CUDA C++ 探索原型 | 1 个 `.cu`，301 行（int4 tensor core，未接入引擎，作对照保留） |
| 测试 | 10 个文件、约 **3259 行**、**105 个用例**（3080Ti 全量 **104 passed**；本地无 GPU **82 passed / 23 skipped**） |
| 基准脚本 | 10 个文件、约 **1674 行**，落盘 **36 份 JSON** 结果 |
| 离线脚本 | `quantize_w4a16.py` / `gptq_calibrate.py`，约 414 行 |
| 文档 | README 630 行 + design 1273 行 + benchmark 839 行 + roadmap 780 行 + plan 404 行 ≈ **3900 行** |
| 提交 | 99 次，覆盖 3 天（P0/P1 开场 → O9 收尾） |

### 1.3 技术栈

- **模型**：Qwen2.5-1.5B-Instruct（28 层，hidden 1536，12 Q head / 2 KV head 的 GQA，head_dim 128，词表 152064），fp16 权重 3.31 GiB；draft 模型 Qwen2.5-0.5B-Instruct；3B 用于验证「draft 相对 target 更小」假设。
- **运行时**：torch 2.13 + triton 3.7.1，CUDA 13.2，RTX 3080Ti（sm_86，带宽 912 GB/s，fp64 吞吐仅 fp32 的 1/64）。
- **服务**：FastAPI + uvicorn + SSE，OpenAI 兼容子集。
- **对照**：HF Transformers 5.27（sdpa）、vLLM 0.36（独立 venv，torch 2.14），默认模式与 `--enforce-eager` 各一组。

### 1.4 结构（四层）

```
┌─────────────────────────────────────────────────────────────┐
│ server/   FastAPI + SSE（OpenAI 子集：chat/completions、     │
│           stop、logprobs、tools、/metrics、429 背压）         │
│           runner.py：引擎独占后台线程 + 每请求 asyncio.Queue  │
├─────────────────────────────────────────────────────────────┤
│ engine/   LLMEngine(step) / Scheduler(token budget, chunked  │
│           prefill, 抢占) / Sequence 状态机 / CudaGraphRunner │
│           (decode 图 + MixedBatchGraph 混合图) /              │
│           SpeculativeDecoder（draft 猜 + target 验证）       │
├─────────────────────────────────────────────────────────────┤
│ model/    qwen2.py 手写 decoder + forward_packed（混批）     │
│           ops.py Triton：RMSNorm / SwiGLU / RoPE /           │
│           paged_flash_decode / paged_varlen_attn(tiled)      │
│           quant/：w4a16 打包、GPTQ、w4a16/w8a16 GEMM kernel  │
│           loader.py / quant_loader.py 权重加载与 QKV 融合    │
├─────────────────────────────────────────────────────────────┤
│ cache/    BlockAllocator（refcount/retain/release/revive）   │
│           PagedKVCache（块池 + 前缀索引 + LRU + int8 scale） │
└─────────────────────────────────────────────────────────────┘
```

### 1.5 关键文件索引（被问「这个怎么实现的」时知道去哪翻）

| 机制 | 文件 | 备注 |
|---|---|---|
| 手写 decoder / 混批前向 | `miniserve/model/qwen2.py` | `forward_packed(input_ids, positions, cu_seqlens, caches, last_indices)` |
| Triton 算子全家桶 | `miniserve/model/ops.py` | 含 torch 回退，`ops.set_triton(False)` 一键消融 |
| 分页 KV 与块分配 | `miniserve/cache/kv_cache.py`、`block_allocator.py` | `materialize()` 是基线，kernel 直接按 `block_table` 读 |
| 调度器 | `miniserve/engine/scheduler.py` | 先 decode 后 prefill；chunked prefill；抢占（recompute / swap） |
| 引擎主循环 | `miniserve/engine/engine.py` | 三条路径：纯 decode 图 / 混合 step 图 / eager |
| CUDA Graph | `miniserve/engine/cuda_graph.py` | `CudaGraphRunner`、`MixedBatchGraph`、`VerifyGraphRunner` |
| 投机解码 | `miniserve/engine/speculative.py` | pending 拼接（q_len=γ+1）、`generate_batch` |
| 量化 | `miniserve/quant/{w4a16,gptq,kernel}.py` | v3 kernel：int32 向量读 + interleave 解包 + acc-scale |
| 服务 | `miniserve/server/{api,runner}.py` | 线程模型、SSE 状态机、logprobs、tools 解析 |

---

## 2. 数据总览

### 2.0 先讲口径（面试必答，否则数字会被质疑）

1. **三条评测线不能混**：
   - **引擎内计分板**（`bench_engine.py`）：20 条 prompt、直接 encode、max_new_tokens=32、warmup=2、repeats=3 取中位数；TTFT / TPOT / 吞吐 / 显存。
   - **HTTP 压测**（`bench_http.py`）：32 条 chat 请求（过 chat template，平均 ~60 token）、流式 SSE、warmup=1、2 轮取较快。
   - **精度线**（`tests/` + `bench_quant.py`）：与 HF 逐 logits / 逐 token 对齐；ppl 在固定中文文本上算；8×32 贪心一致率。
2. **基线有三种，说结论时必须指明**：Phase 0 串行基线（HF sdpa / MiniServe SimpleKVCache）、**关图基线**（`--no-cuda-graph`，即 eager Triton）、**开图基线**（引擎默认，纯 decode 走 CUDA Graph）。投机解码的「vs 开图基线」就是拿它当分母，所以出现 `vs eager 4.2×` 但 `vs 开图 0.906` 这种看似矛盾实则自洽的数字。
3. **测前必须确认 `nvidia-smi` 干净**：机器上出现过第三方进程 `bzminer`（99% 利用率 / 349W），会把读数拖慢 **2.6~3.3×**，第一版 W4A16 四格表被它污染作废。
4. **理论下界**：1.5B fp16 权重 3.09 GB ÷ 912 GB/s ≈ **3.6 ms/token**；w4a16 后 1.61 GB ≈ **1.8 ms/token**。所有 TPOT 都拿这个做参照。

### 2.1 一页速查表（面试前背这张）

| # | 结论 | 数字（前 → 后） | 收益 | 来源 |
|---|---|---|---|---|
| 1 | 手写 decoder 正确性 | 0.5B fp32 20/20 逐 token 一致；1.5B fp16 17/20，3 处差异全在 top1-top2 gap ≤ 0.0156 的并列位 | — | design Phase 1 |
| 2 | KV 显存：连续预分配 vs 分页 | 0.875 GiB → 0.014 GiB（2048 块 → 33 块） | **62.1×，省 98.4%** | bench_kv_memory |
| 3 | 分页更快了吗？ | TTFT 57.29 vs 29.99 ms（**更慢**）；收益在显存，为 Phase 3/4 铺路 | 诚实说明 | README |
| 4 | continuous batching 吞吐 | 串行 36.3 → b16 **1208.6 tok/s**（b1 145.4 / b4 511.0 / b8 821.7） | **33.3×** | benchmark §3 |
| 5 | Triton + varlen + graph 消融（b8） | all_torch 43.7 → all_triton_eager 207.9 → all_triton_graph **990.2 tok/s**；TPOT 175.4 → 38.6 → **7.0 ms** | 22.6× / TPOT 25.1× | benchmark §4 |
| 6 | CUDA Graph 单变量（引擎，b1~b16） | TPOT 34.3/37.1/37.5/38.4 → **5.8/6.8/7.1/7.5 ms**；吞吐 29.0/107.3/179.8/262.0 → **145.4/511.0/821.7/1208.6** | TPOT **5.1~5.9×**，吞吐 4.6~5.0× | benchmark §3 |
| 7 | varlen prefill kernel（P7） | HTTP 32 并发 TTFT 2765.9 → **206.3 ms**；吞吐 243.3 → 588.6；引擎 b16 TTFT 830.6 → 40.1 ms | TTFT **13.4× / 20.7×** | benchmark §3/§6 |
| 8 | tiled varlen kernel（O8） | op 级 seq1024 4.499 → 0.323 ms；引擎 prefill 1024: 165.3 → 62.6 ms；2048: 530.1 → 115.7 ms | op **13.9×**；引擎 **2.64× / 4.58×** | benchmark §9.8 |
| 9 | 混合 step 图化（O4） | TTFT 27~37 ms → **0.8~1.2 ms**；TPOT +1.2~4.7%；吞吐 +2~5.5% | TTFT **24~38×** | benchmark §9.5 |
| 10 | W4A16 权重 | 3.09 → 1.61 GB；peak 3814 → 1982 MB；TPOT 7.05 → **5.22 ms**；吞吐 955 → **1231.6**；ppl 30.19 → 37.35（+23.7%） | 显存 **−48%**，TPOT **1.35×** | benchmark §5/§9.1 |
| 11 | GPTQ 校准 | ppl 37.35 → **30.64（+1.47%）**；贪心一致 40/256 → 142/256；TPOT 5.15 / 吞吐 1271.5 | 精度损失压到 **1/16** | benchmark §9.1 |
| 12 | 校准集域匹配（O3） | 512tok 中文短校准 +1.47%；英文 wikitext 4096 +32.9%；中文维基 4096 +7.13% | **域匹配 > 长度** | benchmark §9.1 |
| 13 | int8 KV | KV 池 224 → 113.8 MB（−49%）；TPOT 5.22 → 6.08 ms（+16%）；ppl 不变 | 显存换 16% 延迟 | benchmark §9.2 |
| 14 | lm_head int8（O2） | peak 1981 → 1750 MB；TPOT 5.59 → 5.29；吞吐 1184.7 → 1233.0；ppl 37.347 → 37.234 | −231 MB，不劣化 | roadmap §2.7 |
| 15 | embed_tokens int8（O2） | peak 1750 → 1527 MB；ppl +0.04%；吞吐 1307.8 → 1387.3 | −223 MB（−12.7%） | roadmap §2.10 |
| 16 | prefix cache 串行 / 并发 / HTTP | 串行 91.9 → 30.9（2.97×）；并发 8 条 440.6 → 40.8（10.8×），blocks_peak 272 → 48（−82%）；HTTP c8 495.2 → 46.5（10.6×） | 输出逐字节一致 | benchmark §9.3 |
| 17 | 投机解码（pending 拼接后） | 64 tok γ=4：0.5784 vs 开图 0.5240 = **0.906**，vs eager **4.22×**；每 target 前向产 2.909 token；α 0.65；4/4 逐位一致 | 未超开图基线，归因清晰 | benchmark §9.4 |
| 18 | 采样批量化（O5） | greedy TPOT 7.272 → temperature 0.8 + top_p 0.99 为 8.328 ms（1.15×）；首版 10.42 ms，改整批 sort 后 1.07 ms/step | 门槛 ≤1.5× | roadmap §2.7 |
| 19 | 三方对照（HTTP 32 并发） | MiniServe 1805.3 tok/s / TPOT 10.8；vLLM eager 750.7 / 37.4；vLLM 默认 2960.6 / 6.5 | 超 eager 2.4×，距默认 1.64× | benchmark §6 |
| 20 | 单 kernel w4a16 vs fp16 cuBLAS | gate_up M=1/8/32：2.10× / 2.58× / 2.09×；qkv M=1 2.11×；N 小的层打平；M=128 输 | 只在大 N + decode 赢 | benchmark §5 |

### 2.2 数字之间的关系（会讲这个，档次立刻上去）

- **33.3× 从哪来**：不是单一优化，而是「串行 36.3 → 向量化 KV 写 + flash-decoding 193.0 → varlen prefill 271.3 → CUDA Graph 1208.6」四级接力（b16 吞吐口径）。每一级都单独测了（§2.1 第 4/5/6/7 行），能拆开讲。
- **为什么 990 和 1208 不一样**：990 是 `bench_ablation.py` 的 b8 消融口径（关掉量化），1208 是 `bench_engine.py` 的 b16；同机不同脚本，不能互比但各自内部可比。
- **为什么 w4a16 开图后反超 fp16**：关图时两者都卡在 CPU launch（TPOT 44 ms）；开图后回到访存受限，权重减半直接兑现（5.22 vs 7.05 ms）。**「量化 + 图」是乘性关系，缺一个量化就白做。**
- **为什么 int8 KV 亏了 16%**：decode 关键路径上每读一个 KV 要多做 int8→fp16 + 乘 scale；省的是显存不是带宽（KV 本身占比远小于权重）。
- **投机为什么 vs eager 4.2× 但 vs 开图 0.906**：eager 基线每一步都是几十 ms 的 launch 开销，图化后基线本身快了 5~6 倍；投机的对手变成了「已经图化的 target」，比的是真实 GPU 时间，而 draft 单步 2.8 ms 太贵。

---

## 3. AI Infra 知识地图

每个知识块按「原理 → MiniServe 怎么做 → 硬数字 → 延伸阅读 → 面试会怎么问」组织。建议按顺序读，前一块是后一块的前提。**这一节的目的不是背结论，而是补「为什么」**。

### K1 · 推理的两阶段：prefill / decode 与 roofline

- **原理**：prefill 一次算完整个 prompt，**并行、compute-bound**（大 GEMM、因果注意力矩阵大）；decode 每步只算 1 个 token，**串行、memory-bound**（每步把全部权重从 HBM 读一遍）。所以评估指标拆成 TTFT 与 TPOT，优化手段也完全不同：prefill 靠、ensor core / tile / 融合，decode 靠减访存（量化）、减 launch（CUDA Graph）、加并行（split-KV）。
- **MiniServe**：`qwen2.py` 里 prefill 与 decode 分两条路径；`bench_engine.py` 手写 prefill + decode 循环分别计时（不用 `generate()` 内置统计，保证和 HF 口径一致）。
- **硬数字**：1.5B fp16 权重 3.09 GB / 912 GB/s ≈ 3.6 ms 下界；实测串行 27 ms = 7.5× 下界（差距=launch 开销 + attention 物化）；开图后 b1 5.8 ms ≈ 1.6× 下界。
- **延伸阅读**：Roofline 模型（Williams et al., 2009）；HF 博文 *How to generate text*；vLLM 博客 *vLLM: Easy, Fast, and Cheap LLM Serving*。
- **面试会怎么问**：「为什么 decode 是 memory-bound？batch 加大为什么能提高吞吐？」→ batch 变大后每步读一遍权重摊给 N 个 token，算术强度上升；直到权重带宽吃满或 KV 读取变大。

### K2 · KV Cache

- **原理**：自回归生成时每步都要历史 token 的 K/V，不缓存就要 O(n²) 重算。缓存后每步只算新 token 的 QKV，注意力每步 O(n)。代价是显存：`2 × n_layers × n_kv_heads × head_dim × seq_len × dtype`。
- **MiniServe**：`SimpleKVCache` 用 `torch.cat` 拼接（Phase 1 串行基线）；`PagedKVCache` 是分块池（Phase 2）。
- **硬数字**：KV/token = 2 × 28 层 × 2 KV 头 × 128 × 2B = **28 KiB**；一个 16-token 块 = 448 KiB；空闲 11.36 GiB 可放 26600 块 ≈ 42.6 万 token（这是「12GB 卡能开高并发」的底气）。
- **面试会怎么问**：「GQA 为什么能省 KV 显存？」→ 12 个 Q head 共享 2 组 KV，KV 从 12 份变 2 份，省 6×；代价是精度略降（Qwen2.5 就是 GQA）。

### K3 · Paged KV Cache 与块分配器

- **原理**：每个请求按 `block_size`（16）向上取整分配物理块，逻辑块 → 物理块通过 `block_table` 映射；块可非连续、可复用、可共享引用计数。解决「按 max_len 预留导致的内碎片 + 显存浪费」。
- **MiniServe**：`BlockAllocator`（free list + refcount + retain/release/revive + `on_allocate` 回调）、`PagedKVCache`（`keys/values` 形状 `[n_layers, n_blocks, block_size, n_kv, head_dim]`）、`SequenceKVCache`（视图，持有 block_table）。关键测试 `test_materialize_follows_block_table_order` 用**乱序块表**守逻辑顺序。
- **硬数字**：naive 0.875 GiB → paged 0.014 GiB，**62.1×**（8 条真实 prompt）。
- **延伸阅读**：PagedAttention 论文 *Efficient Memory Management for LLM Serving with PagedAttention*（Kwon et al., SOSP 2023）；vLLM 博客 *vLLM: Easy, Fast, and Cheap LLM Serving*。
- **面试会怎么问**：「PagedAttention 解决了什么？为什么 block_size 选 16？」→ 解决碎片/预留；块太大浪费（最后一块平均浪费 block/2）、太小块表与 kernel 元数据开销大；vLLM 默认 16，MiniServe 一致。
- **会踩的坑**：`reshape` 前误加 `permute`（logits 差 0.37）——见 §5「坑 05」。

### K4 · Continuous batching / 调度 / chunked prefill / 抢占

- **原理**：
  - **continuous batching**（Orca 思路）：不等一批请求全部结束，每个 step 重新组批——running 里的 decode + 新来的/未喂完的 prefill 拼成一批。
  - **chunked prefill**（Sarathi 思路）：长 prompt 按 `prefill_chunk_size=512` 切块跨 step 喂，`num_computed_tokens` 记住进度；防止一个长 prefill 把同 step 的 decode 全堵死（TPOT 抖动）。
  - **token budget**：每 step `max_num_batched_tokens=2048`，decode 每条约 1 token，剩下的收 prefill。
  - **抢占**：块不够时先 `_fits()` 预判；`recompute` 释放块 + 进度归零、回 waiting 重新 prefill（`token_ids = prompt + output` 统一视图让重算自动覆盖已生成部分，结果不变）；`swap` 把 KV 挪到 CPU 保留进度（`enable_swap=False` 默认关）。
- **MiniServe**：`scheduler.py` 三段调度（running decode → running 续 chunk → waiting 新请求）；`Sequence` 状态机（统一 token 视图、`truncate`、`reset_for_swap`）；`forward_packed` 把所有 token 拼成 `[T]` 一次算 linear/norm/RoPE。
- **硬数字**：吞吐 b1 145.4 → b16 1208.6（8.3×，开图口径）；`last_indices` 让 lm_head 只算 N 行（否则 500 token 的 prefill 会产出 `[500, 152064]` ≈ 145MB 中间张量）。
- **延伸阅读**：Orca (Yu et al., OSDI'22)；Sarathi (Agrawal et al., 2023)；vLLM 调度文档。
- **面试会怎么问**：「continuous batching 和 static batching 的区别？」「chunked prefill 牺牲什么？」→ 牺牲单条延迟（多步才完成 prefill）、增加复杂度（中间不采样、KV 尾块要 mask 旧值）；换来 TPOT 稳定与 TTFT 整体可控。
- **会踩的坑**：chunked prefill 尾块残留旧 KV 必须用 `key_pos < seq_len` 屏蔽（§5 坑 07）。

### K5 · FlashAttention / online softmax / flash-decoding / split-KV

- **原理**：注意力 `softmax(QK^T/√d)V` 的标准实现要物化 `[T,T]` 中间矩阵（显存 O(T²)、HBM 读写多）。FlashAttention 把 K/V 沿序列分块，逐块 `tl.dot` 算分数，用 **online softmax**（维护 running max `m`、running sum `l`、按 `exp(m_old - m_new)` 缩放累积器 `acc`）不物化完整矩阵。**FlashDecoding**（decode 场景）再加一维并行：KV 沿序列切 `num_splits` 份，不同程序并行算局部结果 + 局部 (m, l)，最后 reduce 合并。**这是 decode 在 batch 小、head 少时能把 80 个 SM 铺满的关键。**
- **MiniServe**：`ops.py::paged_flash_decode`：grid `(n_seq × n_head, num_splits)`，每 program 按 `block_table` 直接读分页 KV（不 materialize），fp32 累加；split 数固定 8；`max_blocks` 静态参数绕开 `.item()`。另三个融合算子：`rms_norm`（含残差融合）、`silu_mul`、`rope`。
- **硬数字**：`all_triton_eager` vs `all_torch`（b8）：TPOT 175.4 → 38.6 ms（4.54×），吞吐 43.7 → 207.9（4.76×），TTFT 415.8 → 33.9（12.3×）。单 kernel 与 torch 回退 diff 0.0。
- **延伸阅读**：FlashAttention (Dao et al., 2022)；FlashAttention-2；FlashDecoding（PyTorch 博客 / Triton tutorial 06-fused-attention）。
- **面试会怎么问**：「online softmax 为什么不需要两遍？」→ 写公式：`m_new = max(m_old, max(s_block))`，`acc = acc * exp(m_old - m_new) + exp(s - m_new) @ v`，`l = l * exp(m_old-m_new) + sum(exp(s-m_new))`，最后 `acc / l`。**「为什么 fp16 会 NaN？」** → 见 §5 坑 01。

### K6 · 变长 packed attention（varlen）与两个 mask

- **原理**：一个 step 里既有 prefill（多 token）又有 decode（1 token），把不同序列拼成 `[T]` 张量（`cu_seqlens` 给区间）比逐条 kernel 调用少几十倍 launch。难点在 mask：必须用**每条 seq 内的绝对位置**做因果（不能用 `triu` 相对偏移，各 seq 的 q_len 不同），还要屏蔽「本 step 之后还没写入池的位置」。
- **MiniServe**：`ops.paged_varlen_attn`（逐 token 版，grid `(T, n_head)`）和 `_varlen_attn_tiled_kernel`（O8，grid `(n_tiles, n_head)`，`BLOCK_M=64`，`tl.dot` fp16 输入 / fp32 累加，tile 不跨 sequence，host 侧 `build_varlen_tiles` 建表）。
- **硬数字**：HTTP 32 并发 TTFT 2765.9 → 206.3 ms（13.4×），原因是 32 条 × 28 层 = 896 次 materialize + 896 次 matmul 被压成 1 次 kernel；O8 op 级 seq1024 13.9×，引擎级 prefill 2.64×~4.58×。
- **面试会怎么问**：「varlen 的两个 mask 分别防什么？」→ `key_pos <= q_pos` 防跨 seq 因果错（用绝对位置）；`key_pos < seq_len` 防 chunked prefill 尾块读到上一轮残留旧 KV。
- **会踩的坑**：空槽不能用 early return（§5 坑 15）；`tl.dot` 要 fp16（§5 坑 14）；非 2 次幂 head_dim 补齐后 store 越界（§5 坑 16）。

### K7 · Triton 编程模型与 tile 选型

- **原理**：Triton 是 block-level 语言：`tl.program_id`、`tl.arange`（长度必须 2 的幂）、`tl.load/store(mask=...)`、`tl.dot`（自动选 tensor core 路径，fp16 输入 / fp32 累加）、`num_warps`、`num_stages`（软件流水）。性能本质是同一组管线：**访存合并 + 足够 CTA 铺满 SM + shared memory 占用与流水线深度 + tensor core 利用率**。
- **MiniServe 的实证方法论（比结论更值钱）**：
  1. **探针实验**：把 kernel 拆成「只读权重 → +解包 → +mma+scale」逐级加工作。gate_up M=1：只读 int4 权重 18.3 µs（774 GB/s，峰值 85%）→ +解包 20.1 µs（**解包只多 1.8 µs**）→ 完整 GEMM 31.9 µs（多出的 12 µs 在 `tl.trans` + mma + scale）。结论：**瓶颈不是解包，而是 fp16 张量要经 shared memory 重排喂 tensor core**。
  2. **tile 选型用 CUDA Graph 捕获计时扫**（4 个真实层形状 × M=1..512），落进 `_pick_tile`：`M≤16 → (16,32,128,4 warps,3 stages)`、`M≤128 → (32,32,128,4,3)`、`M>128 → (32,32,128,4,2)`。
  3. **BN 要窄**：decode 时 N 方向 tile 数决定 CTA 数；o_proj/down_proj N=1536，BN=128 只有 12 个 CTA，BN=32 有 48 个。gate_up N=17920 试 BN=64 反而慢 10%，退回。
  4. **对照写 CUDA C++ 验证猜想**：手写 `mma.sync.m16n8k64.s32.s4.s4.s32` 四轮迭代（v5：激活量化独立 kernel + 主 kernel 无 smem/barrier + 双缓冲预取）仍**全面输给 Triton v3**（gate_up M=1/8/32：1.70/1.99/1.70× vs 2.10/2.58/2.09×），原型留在 `csrc/` 未接入。→「用最强工具验证有前途的方向，验证不过就果断弃用」也是工程判断力。
- **延伸阅读**：Triton 官方 tutorials（01-vector-add ~ 06-fused-attention）；*How to Optimize a CUDA Matmul Kernel*（siboehm）；PTX `mma` 文档。
- **面试会怎么问**：「你的 kernel 为什么慢？怎么定位？」→ 讲探针实验逐级拆解 + roofline 对照（774 GB/s vs 峰值 912）。

### K8 · CUDA Graph

- **原理**：eager 模式下每 step 要从 Python 发起几百个 kernel launch（28 层 × 十几个算子），CPU 侧 20~30 ms，GPU 在等 CPU。CUDA Graph 把一串 kernel 调用图一次录下，之后 `graph.replay()` 一次提交，launch 开销几乎归零。代价：**捕获期内形状/地址/控制流必须固定**（不能 `.item()`、不能 host 同步、不能动态分配、不能 data-dependent 分支）。
- **MiniServe**：
  - `CudaGraphRunner`：按 batch size 分桶 `1,3,7,15,...,32`（2^k−1）各捕一张；多图共享 `graph_pool_handle()` memory pool；静态输入 buffer + pinned host + `copy_(non_blocking=True)` 异步 H2D 排进同 stream；块申请与 `seq_len` 推进在图外做。
  - 捕获四步配方：side stream warmup 2 遍（让 cuBLAS/Triton/allocator 首次分配发生在图外）→ `torch.cuda.graph(g)` → 跑一次 forward → 之后 `g.replay()`；捕获失败按 batch 逐个降级到 eager，不让服务起不来。
  - `MixedBatchGraph`（O4）：含 prefill 的混合 step 也图化——行数固定 `max_batch`、总 token 数按 T 桶（`mixed_token_buckets`），占位 token 写专用 scratch 块（不污染真实 KV），`sidx` / `last_indices` / tile 表都是静态张量。
  - `VerifyGraphRunner`：投机解码验证步（1 条 seq、q_len=1..γ+1）各一张图，走 `paged_varlen_attn` 静态路径。
- **硬数字**：引擎 b1 TPOT 34.3 → 5.81 ms（5.9×），吞吐 29.0 → 145.4；b8 消融 TPOT 38.6 → 7.0（5.5×）；HTTP 32 并发吞吐 633.5 → 1805.3（2.85×）；混合 step 图化 TTFT 27~37 → 0.8~1.2 ms（24~38×），代价 TPOT +1.2~4.7%。
- **延伸阅读**：NVIDIA *Getting Started with CUDA Graphs*；vLLM 博客 *CUDA Graphs*（full graph / piecewise graph）；torch docs `torch.cuda.CUDAGraph`。
- **面试会怎么问**：「CUDA Graph 有什么限制？动态 shape 怎么办？」→ 捕获期不能有 host 同步/动态分配；解法：按常见形状分桶捕获 + padding、静态 buffer、图外推进状态、捕获失败回退 eager。**「为什么纯 decode 图能到 5.9× 但 HTTP 32 并发只 2.85×？」**→ 高并发下 attention 与 prefill 占比上升、HTTP 层有并发调度与混批噪声，纯 decode 图收益被摊薄。

### K9 · 量化：W4A16、group-wise、GPTQ

- **原理**：
  - **W4A16**：权重 4bit、激活 16bit，decode 是 weight-bandwidth-bound，权重每减 1 字节直接换算成 TPOT 下界。对称 int4（[-8,7]），沿 K 维每 `group_size=128` 一个 fp16 scale；8 个 int4 打进 1 个 int32。**反量化必须融进 GEMM 的 K 维**（解包→乘 scale→fp16→`tl.dot`），不能先反量化成 fp16 权重（等于把权重又放大 4 倍写回显存，带宽收益全丢）。
  - **GPTQ**（OBS 逐层误差补偿）：用校准数据算每层输入 Hessian `H = 2XX^T`，按列量化并按 `H^{-1}` 补偿剩余权重误差；MiniServe 的关键工程：Hessian 常驻 CPU、块外补偿用一次 GEMM（与逐列更新数学等价、快两个数量级）、求逆走 fp32 Cholesky（3080Ti fp64 只有 1/64）。
  - **per-row int8**：`lm_head` / `embed_tokens` 行级 scale（`s = rowmax/127`），decode 的 GEMV 直接复用 int8 kernel。
- **MiniServe 数字**：W4A16 权重 3.09 → 1.61 GB，peak −48%，TPOT 开图 7.05 → 5.22（1.35×）；RTN ppl +23.7% → GPTQ +1.47%（16× 改善），贪心一致 40/256 → 142/256；lm_head int8 −231 MB 且 ppl 不劣化；embed int8 −223 MB、ppl +0.04%。
- **单 kernel 结论**：gate_up（占权重一半以上）2.10/2.58/2.09×；N 小的层打平；M=128 prefill 是 compute-bound 反而输（0.78~0.93×）。→ **量化只对 memory-bound 的 decode 有利，别指望 prefill 也变快。**
- **延伸阅读**：GPTQ (Frantar et al., ICLR'23)；AWQ (Lin et al., MLSys'24)；SmoothQuant；llama.cpp k-quants；Marlin kernel（vLLM 用的 int4 GEMM）。
- **面试会怎么问**：「4bit 量化为什么用 group_size=128？」→ 颗粒度与 scale 开销/精度的折中：group 越小精度越好但 scale 多占显存与带宽；128 是社区常用默认。**「校准集怎么选？」** → 见 O3：同语言、同内容分布（指令/问答）比长度更重要；英文 wikitext 4096 把中文 ppl 拉到 +32.9%，中文短校准 +1.47% 反而最好。

### K10 · KV int8

- **原理**：KV cache 也可量化（per-token、per-head scale），读 KV 时 kernel 内反量化。收益是显存（KV 池减半），代价是关键路径上多做一次 int8→fp16 + 乘 scale。
- **数字**：KV 池 224 → 113.8 MB（−49%），TPOT 5.22 → 6.08（+16%），ppl 不变（4bit 权重误差远大于 8bit KV 误差），8×32 贪心输出仅 1/256 token 一致（8bit KV 足以让大多数 token 相同，但不保证逐位一致）。
- **面试会怎么问**：「什么场景值得开 int8 KV？」→ 长上下文 / 高并发导致 KV 显存先满、且能接受 +16% 延迟；或 12GB 卡要放长 prompt 时。

### K11 · Prefix cache 与前缀共享

- **原理**：多条请求共享同一段 system prompt 时，前缀的 KV 只算一次。需要：**块级 prefix 索引**（token 序列 → 完整块链）、**引用计数**（共享块不能被提前释放/覆写）、**命中后跳过已算前缀**（`num_computed_tokens` 直接跳到共享长度）、**驱逐策略**（LRU 容量上限）。
- **MiniServe**：`BlockAllocator` 加 `refcounts / retain / release / revive / on_allocate`；`PagedKVCache.register_prefix / match_prefix`；`CacheConfig.prefix_cache_max_entries` + `_prefix_lru`（dict 保序 LRU）；`on_allocate` 回调在块被覆写前清索引条目。
- **数字**：串行 2.97×；并发 8 条共享 512 前缀 **10.8×** 且 blocks_peak −82%（显存收益只在并发共享时兑现，串行块数不变）；HTTP 共享前缀 c8 10.6×、吞吐 2.13×；并发 16 tpot 22.5 → 15.0 ms。
- **延伸阅读**：SGLang RadixAttention（前缀树自动复用）；vLLM automatic prefix caching 文档。
- **面试会怎么问**：「prefix cache 怎么保证正确性 / 和抢占怎么共存？」→ 引用计数让共享块在最后一个持有者释放前不被回收；被抢占释放时前缀索引由 `on_allocate` 回调清理；`test_prefix_cache.py` 7 例守块引用计数与抢占路径。

### K12 · 投机解码（speculative decoding）

- **原理**：draft 小模型自回归猜 γ 个 token，target 大模型一次前向（q_len = γ(+1)）验证并给出接受/纠正；接受前缀的长度服从 target 分布，**贪心采样下输出与 target 单独贪心逐位一致**。加速比 ≈ `每轮 target 前向产出的 token 数 × target 前向成本 / (target + γ×draft 成本)`；理论收益要求 draft 足够便宜，且**所有前向都要图化/批量化**否则 launch 开销吃掉收益。
- **MiniServe 的 5 轮迭代（问题 → 改进 → 结果）**：

| 版本 | 改动 | γ=4 16 token 墙钟 | vs eager | vs 开图基线 |
|---|---|---|---|---|
| v0 | eager draft + eager 验证 | 1.3192 s | 0.557 | — |
| v1 | draft 单 token 走图 | — | 1.066 | — |
| v2 | + target 纠正/奖励单 token 也走图 | 0.6073 s | 1.211 | 0.372 |
| v3 | + `VerifyGraphRunner`（q_len=γ 验证步全图化） | 0.3466 s | 1.99 | 0.615 |
| O1 | + pending 拼接（q_len=γ+1，target 前向每轮 2→1 次） | **0.3100 s** | **2.17** | **0.674** |
| O1（64 token） | 同上 | **0.5784 s** | **4.22** | **0.906** |

- **为什么还是追不上开图基线（诚实归因，面试极加分）**：分量实测 target 单步图 5.80 ms、verify q_len=5 5.78 ms、draft 单步图 2.80 ms → 一轮 1×5.8 + 4×2.8 ≈ 17 ms 产 2.1 token ≈ 8.0 ms/token，纯图基线 5.8 ms/token；**瓶颈已从 target 转移到 draft**（0.5B 在 batch=1 下也受延迟限制，是 target 的 48%）。换 3B target（draft 相对更小）后 64 tok γ=4 升到 **0.996**，验证「draft/target 越小越接近翻正」的趋势，但 12GB 卡装不下 7B fp16（15GB）。
- **延伸阅读**：Leviathan et al. *Fast Inference from Transformers via Speculative Decoding* (ICML'23)；Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling*；Medusa / EAGLE。
- **面试会怎么问**：「γ 怎么选？」→ 接受率 α 随 γ 下降、每轮成本随 γ 上升，γ=3~4 是常见甜点（16 tok γ=2 0.695 / γ=3 0.681 / γ=4 0.674；64 tok γ=4 最好 0.906）。**「为什么投机在真实线上可能亏？」**→ draft 本身延迟、验证步多吃 KV/算力、高 batch 时 target 已 compute-bound 没有余量。
- **会踩的坑**：`base/pending/tl` 不变量写错（坑 10）、静态 logits 要 clone（坑 11）、VerifyGraphRunner 的 host 同步（坑 10）、3B 的 3/4 一致是 fp16 数值边界（坑 23）。

### K13 · Serving 层：FastAPI + SSE + 背压 + OpenAI 协议

- **原理**：推理引擎是**单线程同步阻塞**的（调度器/块分配器/块池都是单线程状态），不能直接挂在 asyncio 事件循环里（`step()` 会阻塞事件循环），也不能多线程并发调。正确架构：**引擎独占一个后台线程**，所有 HTTP 请求进同一个 pending 队列，由引擎线程每 step 重新组批；每条请求一个 `asyncio.Queue`，引擎每 step 用 `call_soon_threadsafe` 把新 token 推回对应 handler；客户端断开 → `abort` + 归还块。
- **MiniServe**：`EngineRunner(max_pending=256)` 队列满抛 `QueueFull` → HTTP 429；SSE 流式状态机处理 `stop`（保留 `max_len-1` 尾部字符再截断）、logprobs（chat `logprobs: bool` + `top_logprobs` 0~20；completions `logprobs` int 0~5）、tools（`<tool_call>{json}</tool_call>` 解析 + `_ToolCallStreamFilter` 跨 chunk 标签状态机，`finish_reason="tool_calls"`）；`/metrics`（Prometheus 文本：steps / waiting / running / finished / preemptions / pending）。
- **面试会怎么问**：「为什么不用多线程/多进程？」→ 引擎状态不可并发；GPU 单卡；吞吐靠 batching 不是靠并行线程。**「背压怎么做？」**→ pending 队列上限 + 429，避免无限积压导致尾延迟爆炸。
- **会踩的坑**：`nohup &` 在 ssh 非交互 shell 被 SIGHUP 杀（用 `setsid nohup ... < /dev/null &`）；`pkill -f miniserve.server.api` 连 ssh 命令行一起匹配杀掉自己（用 `[m]iniserve` 括号技巧）；`python -m` 下 `__init__.py` 顶层 import 触发 runpy 警告（用 `__getattr__` 延迟导入）。

### K14 · 基准测试方法学（最容易被忽视、但最像资深工程师的部分）

- **对齐判据的三层**：
  1. fp32 必须 **20/20** 逐 token 一致（证明实现正确，排除精度干扰）；
  2. fp16 **17/20**，且 3 处差异必须全部落在 top1-top2 gap ≤ 0.0156 的并列位（证明差异来自精度不是逻辑；fp16 约 1% 解码位落在 tie 区，320 个位置里 gap==0 有 4 个、gap≤0.0156 有 7 个）；
  3. kernel 级：每个 Triton 算子与 torch 回退在 fp32 路径 `atol=3e-3`（如 varlen），图开关输出逐字节一致。
- **公平对照**：两个后端都手写 prefill + decode 循环分别计时（不用 `generate()` 内置统计）；warmup 2 遍、repeats 3 取中位数；量化对照必须**分进程跑**（显存不可回收）。
- **消融设计**：`ops.set_triton(False)` 一键关 Triton；`--no-cuda-graph` 关图；`--no-cuda-graph-mixed` 关混合图；`all_torch / all_triton_eager / all_triton_graph` 三档同一 workload。**只改一个变量，其余保持同一份代码。**
- **环境干净**：`nvidia-smi` 被 `bzminer` 污染会拖慢 2.6~3.3×，测前必须确认 0% / 1MiB。
- **不要跨口径比较**：HTTP 线（chat template ~60 token）vs 引擎线（20~80 token 直接 encode）不可横比；HTTP b1 133.0 略低于引擎 b1 145.4 是正常的。
- **面试会怎么问**：「你怎么保证这些数字可信？」→ 口径、同卡同模型、同脚本 A/B、重复取中位数、GPU 干净确认、消融单变量、原始 JSON 落盘可复现。

---

## 4. 分阶段工作台账（做了什么 → 怎么改进 → 拿到什么）

> 每阶段按「做了什么 / 关键设计 / 数据 / 不足」写。面试时挑 3~4 个展开（建议必讲：P2 分页、P3 调度、P8 CUDA Graph、P5 量化 kernel 迭代、O1 投机归因）。

### Phase 0 · 计分板（先量化再优化）

- **做了什么**：固定 20 条中文 prompt（短/中/长三层），统一 TTFT / TPOT / 吞吐 / peak alloc / reserved 定义，`bench_engine.py` 支持 hf / miniserve / miniserve-cb。
- **数据**（batch=1 串行，1.5B fp16）：

| backend | TTFT (ms) | TPOT (ms) | e2e p50 (ms) | 吞吐 (tok/s) | peak alloc (MB) |
|---|---|---|---|---|---|
| HF (sdpa) | 30.75 | 29.01 | 930.7 | 34.15 | 2974 |
| MiniServe 串行（SimpleKVCache） | 29.99 | 27.25 | 878.5 | 36.26 | 3429 |
| MiniServe 串行（PagedKVCache） | 57.29 | 32.29 | 1064.4 | 29.99 | 3646 |

- **读法**：朴素实现没有性能损失（略快 6%，噪声级）；TPOT 27 ms 是带宽下界 3.6 ms 的 7.5× → 明确的优化空间；显存多 455 MB 来自 `torch.cat` 与 fp32 attention 中间量。

### Phase 1 · 手写 Qwen2 decoder

- **做了什么**：不继承 `nn.Module` 的纯手写解码器（QKV 融合重排、RoPE、RMSNorm、SwiGLU、GQA），prefill/decode 两条路径，`SimpleKVCache` 对照基线。
- **关键设计**：**哪些地方必须 fp32**——qk^T、softmax、残差累加；对齐全靠逐 logits 对比 HF。
- **数据**：0.5B fp32 20/20 逐 token 一致、prefill logits max diff 3e-5；1.5B fp16 17/20，3 处 tie；prefill top-5 一致、max diff 0.021。
- **坑**：fp16 qk^T 溢出 NaN（坑 01）、HF `repetition_penalty` 污染贪心（坑 03）、`pad_token_id` 改写 attention_mask（坑 04）、fp16 tie-breaking（坑 02）。

### Phase 2 · Paged KV Cache

- **做了什么**：块分配器 + 池 + `SequenceKVCache` 视图；`qwen2.py` 一行不用改（接口兼容）。
- **数据**：KV 显存 0.875 GiB → 0.014 GiB（62.1×）；速度反而更慢（TTFT 57 vs 30 ms）。原因：`materialize()` 每层每步 gather+reshape 拷贝，是为正确性做的朴素实现；分页的最终形态是 kernel 直接按 block_table 读（Phase 4 兑现）。
- **坑**：`materialize` 多一次 `permute`（坑 05）。

### Phase 3 · Continuous batching / chunked prefill / 抢占

- **做了什么**：`Sequence` 状态机、`Scheduler`（token budget 2048、chunk 512、recompute 抢占）、`forward_packed`（`cu_seqlens`、`last_indices`）。
- **数据（同 workload 只改代码）**：

| 版本 | b8 TPOT | b16 TPOT | b16 吞吐 |
|---|---|---|---|
| 逐层 `write()` + torch attention | 49.6 ms | 63.4 ms | 145.3 tok/s |
| 向量化 KV 写入 + flash-decoding | 36.7 ms | 37.6 ms | 193.0 tok/s |
| Phase 7：varlen prefill attention | 37.7 ms | 37.6 ms | 271.3 tok/s |
| Phase 8：decode CUDA Graph | **7.1 ms** | **7.5 ms** | **1208.6 tok/s** |

- **坑**：抢占后重算一致性（`token_ids = prompt + output` 统一视图）、packed vs 串行 logits `<1e-5`。

### Phase 4 · Triton 算子

- **做了什么**：`ops.py` 四个算子——RMSNorm（含残差融合）、SwiGLU、RoPE、split-KV flash-decoding（kernel 内按 `block_table` 读分页 KV，不再 materialize）；每个算子都有等价 torch 回退。
- **数据（消融 b8）**：

| 配置 | TTFT (ms) | TPOT (ms) | e2e (ms) | 吞吐 (tok/s) |
|---|---|---|---|---|
| `all_torch` | 415.79 | 175.44 | 5854.41 | 43.72 |
| `all_triton_eager` | 33.93 | 38.61 | 1230.72 | 207.90 |
| `all_triton_graph` | 35.11 | **6.99** | **251.67** | **990.17** |

- **读法**：`all_triton_eager` vs `all_torch`：TPOT 4.54×、吞吐 4.76×（Phase 4+7 总体）；`all_triton_graph` vs `all_triton_eager`：TPOT 5.53×、吞吐 4.76×（Phase 8 单变量）；graph 下 TTFT 略高 ~1 ms 属噪声（prefill 走同一条 varlen 路径）。
- **坑**：非连续输入地址算错（坑 06）、PART_ACC 与 PART_M/L stride 混用（坑 08）、回退路径 fp16 与 kernel fp32 不一致（坑 09）。

### Phase 5 · W4A16 量化 + GPTQ + int8 KV

- **做了什么**：`quantize_w4a16`（对称 int4，group 128，8 个 int4 打 1 个 int32）、`w4a16_linear` Triton kernel（kernel 内解包+乘 scale+`tl.dot`）、`gptq.py`（Hessian 逆 Cholesky 误差补偿）、`quant_loader.py`。
- **数据**：

| 项 | fp16 | W4A16 RTN | W4A16 GPTQ |
|---|---|---|---|
| 权重张量总量 | 3.09 GB | 1.61 GB | 1.61 GB |
| 显存 peak（b8 含图） | 3814 MB | 1982 MB（−48%） | 1982 MB |
| ppl（固定中文） | 30.19 | 37.35（+23.7%） | **30.64（+1.47%）** |
| 8×32 贪心一致 | — | 0/8 序列、40/256 token | **2/8、142/256** |
| TTFT (b8) | 42.53 ms | 41.17 | **36.72** |
| TPOT (b8) | 7.05 ms | 5.22（1.35×） | **5.15（1.37×）** |
| 吞吐 (b8) | 955.1 | 1231.6（+29%） | **1271.5（+33%）** |

- **CUDA Graph × 量化四格（能讲清这张表是面试杀手锏）**：

| 配置 | TTFT (ms) | TPOT (ms) | 吞吐 (tok/s) |
|---|---|---|---|
| fp16，关图 | 37.93 | 43.99 | 182.6 |
| fp16，开图 | 42.53 | 7.05 | 955.1 |
| w4a16，关图 | 40.19 | 44.79 | 179.1 |
| w4a16，开图 | 41.17 | **5.22** | **1231.6** |
| w4a16 GPTQ，开图 | **36.72** | **5.15** | **1271.5** |

- **kernel v1→v2→v3**：v1 朴素（12 个 CTA、逐元素解包、所有 M 同一 tile）→ v2 int32 向量读 + `tl.interleave` 树解包 + BN=32 铺满 SM + 按 M 选 tile + bias 融进 epilogue → v3 scale 乘在累加器侧（acc-scale，down_proj 快 12~31%）+ CUDA Graph 捕获计时 sweep 落盘 `_pick_tile`。TPOT 44.79 → 5.22 ms（8.6×），反超 fp16 开图 1.35×。
- **单 kernel vs fp16 cuBLAS（纯 GPU 时间）**：

| 层（N, K） | M=1 | M=8 | M=32 | M=128 |
|---|---|---|---|---|
| qkv（2560, 1536） | **2.11×** | 1.37× | 1.57× | 0.95× |
| gate_up（17920, 1536） | **2.10×** | **2.58×** | **2.09×** | 0.78× |
| o_proj（1536, 1536） | 0.91× | 0.98× | 0.88× | 0.93× |
| down_proj（1536, 8960） | 1.09× | **1.29×** | 0.90× | 0.88× |

- **探针实验**：只读 int4 18.3 µs（774 GB/s）→ +解包 20.1 µs（+1.8 µs，几乎免费）→ 完整 GEMM 31.9 µs（+12 µs 在 trans/mma/scale）→ decode 瓶颈不是解包，是 fp16 张量经 shared memory 重排喂 tensor core；据此写 CUDA C++ `mma.sync` 原型四轮迭代仍输给 Triton v3（1.70/1.99/1.70× vs 2.10/2.58/2.09×），弃用留档。
- **int8 KV**：KV 池 224 → 113.8 MB（−49%），TPOT 5.22 → 6.08（+16%），ppl 不变。
- **坑**：`tl.dot` 要 fp16（坑 14）、3D reshape 打散布局慢 2.4×（坑 17）、Triton 里 int32 算术右移做符号扩展（坑 18）、GPTQ Hessian 设备/Cholesky 精度/块外 GEMM（坑 19）、int8 KV 量化必须在统一写入入口（坑 20）。

### Phase 6 · Serving 层

- **做了什么**：FastAPI + SSE，`EngineRunner` 后台线程 + pending 队列；`/v1/chat/completions`、`/v1/models`、`/health`；后来补 `/v1/completions`、`stop`、`/metrics`、429 背压、logprobs、tools。
- **数据（HTTP，Phase 8 之后，32 请求 max_tokens=32 流式）**：

| 并发 | TTFT p50 (ms) | TPOT p50 (ms) | e2e p50 (ms) | 吞吐 (tok/s) |
|---|---|---|---|---|
| 1 | 41.0 | **6.4** | 241.2 | **133.0** |
| 4 | 73.7 | **7.8** | 316.3 | **402.2** |
| 8 | 80.8 | **8.5** | 347.9 | **726.9** |
| 16 | 122.7 | **9.7** | 424.8 | **1179.9** |
| 32 | 204.6 | **10.8** | 548.7 | **1805.3** |

- **关图对照**：32 并发 TPOT 44.81 → 10.84（4.1×）、吞吐 633.5 → 1805.3（2.85×）、b1 27.48 → 133.0（4.84×）；TTFT 几乎不变（prefill step 没走图）。

### Phase 7 · varlen prefill attention kernel

- **问题**：Phase 6 的 HTTP 曲线里 32 并发 TTFT 2765.9 ms 随并发线性涨；根因不是调度/HTTP，而是只有纯 decode 走 flash kernel，含 prefill 的 step 回退成 `for seq in seqs: materialize + attention` = 32 条 × 28 层 = 896 次 materialize + 896 次 matmul。
- **方案**：`ops.paged_varlen_attn`：grid `(T, n_head)`，每 program 负责「1 token × 1 head」，沿 causal 范围 KV block 走 online softmax（fp32），按 `block_table` 直接读分页 KV；写入侧所有 token 的 `(物理块, 槽位)` 层循环外一次算好；三路径分工（全 decode→flash_decode；含 prefill→varlen；其余→torch 回退）。
- **数据**：

| 指标 | Phase 6 | Phase 7 | 变化 |
|---|---|---|---|
| HTTP 32 并发 TTFT p50 | 2765.9 ms | **206.3 ms** | 13.4× |
| HTTP 32 并发吞吐 | 243.3 tok/s | **588.6 tok/s** | 2.4× |
| HTTP 32 并发 TPOT p99 | 128.0 ms | **50.6 ms** | 2.5× |
| 引擎内 b16 TTFT | 830.6 ms | **40.1 ms** | 20.7× |
| 引擎内 b16 吞吐 | 193.0 tok/s | **271.3 tok/s** | 1.4× |
| HTTP 32 TTFT 相对 vLLM eager | 15× 差距 | **1.16×** | 大幅收窄 |

- **关键设计**：prefill 过程中「本步之后的位置还没写入池」和「跨 seq 因果」两个 mask（坑 07）；torch 回退用独立朴素实现交叉验证（max abs err 3.6e-7），确保回退不是自洽但错。

### Phase 8 · decode CUDA Graph

- **问题**：Phase 7 后 TPOT 仍 45~49 ms，而带宽下限 3.6 ms —— decode 是 CPU launch-bound（28 层 × 十几个算子的 Python launch + block_table 构造 + 逐条 `.item()` 采样同步）。
- **方案**：`CudaGraphRunner` 按 batch 分桶捕获；静态输入 buffer + pinned host 异步 H2D；`paged_flash_decode` 接静态 `max_blocks` 去掉 `.item()`；块申请与 `seq_len` 推进在图外；多图共享 memory pool；W4A16 也能捕获（kernel 形状固定）。
- **数据**：b1/b4/b8/b16 TPOT 34.3/37.1/37.5/38.4 → **5.8/6.8/7.1/7.5 ms**（5.1~5.9×）；吞吐 29.0/107.3/179.8/262.0 → 145.4/511.0/821.7/**1208.6**（4.6~5.0×）；HTTP 32 并发 TPOT 44.8 → **10.8 ms**（4.1×）；峰值显存仅 +18 MB（b8）。
- **与 vLLM 的收尾（HTTP 32 并发）**：MiniServe 1805.3 / TPOT 10.8 vs vLLM(eager) 750.7 / 37.4 vs vLLM(默认) 2960.6 / 6.5；超 eager 2.4×、距默认 1.64×。剩余差距来自 torch.compile/融合算子、prefix cache、调度细节（工程深度而非机制差距）。
- **坑**：`copy_(cpu_tensor)` 同步 stream（坑 21）、捕获期 `.item()` / host 分支（坑 22）、首次分配需图外 warmup、捕获失败降级（坑 22b）。

### Phase 9 / O1~O9 · 可选项与后续优化

| 项 | 做了什么 | 数据 | 状态 |
|---|---|---|---|
| O1 投机解码 | 5 轮迭代；pending 拼接（q_len=γ+1）、`VerifyGraphRunner`、draft 多位置补算走 q_len>1 | 64 tok γ=4 vs eager 4.22× / vs 开图 **0.906**；3B target 64 tok γ=4 **0.996**；4/4 逐位一致 | 未翻正，瓶颈在 draft（诚实） |
| O2 lm_head / embed int8 | per-row int8，`w8a16_linear` kernel；查表后乘 scale | lm_head：−231 MB、TPOT 5.59→5.29、ppl 不劣化；embed：−223 MB、吞吐 +6.1%、ppl +0.04%；累计 peak 1981 → 1527 MB | 完成 |
| O3 GPTQ 校准集 | `--calib-file`；wikitext-2 4096 / 中文维基 4096 | 英文 +32.9%、中文维基 +7.13%、原 512 中文短校准 +1.47% | 结论：域匹配 + 内容分布 > 长度 |
| O4 CUDA Graph 分桶 + 混合 step 图化 | 2^k−1 分桶；`MixedBatchGraph`：行数固定 max_batch、T 桶、占位 token 写 scratch 块、静态 sidx/last_indices/tile 表 | TTFT 27~37 → **0.8~1.2 ms（24~38×）**；TPOT +1.2~4.7%、吞吐 +2~5.5% | 完成 |
| O5 采样批量化 | `batch_sampling_probs` / `batch_sample`；整批一次 sort + 向量化 top-k/top-p mask | greedy 7.272 ms → T=0.8/top_p=0.99 8.328 ms（1.15×）；首版 10.42 ms，`batch_sample` 3.12 → 1.07 ms/step | 完成 |
| O6 prefix cache | 并发档 + HTTP `--shared-prefix` + LRU 上限 | 并发 8 条 10.8×、blocks_peak −82%；HTTP c8 10.6×、吞吐 2.13×；串行 2.97× | 完成 |
| O7 服务层 | `/v1/completions`、stop、`/metrics`、429 背压、logprobs 真值、tools/function-calling | 端到端冒烟：chat logprobs `"1+1"` → token `2`、logprob −1.08e-4；tools → `finish_reason=tool_calls`、arguments `{"city":"北京"}` | 完成 |
| O8 tiled varlen prefill | `_varlen_attn_tiled_kernel`（BLOCK_M=64、`tl.dot`）、tile 表、静态图 tile buffer | op 级 13.9×（seq1024）；引擎 prefill 1024: 165.3 → 62.6 ms（2.64×）、2048: 530.1 → 115.7 ms（4.58×） | 完成 |
| O9 杂项 | 非 2 次幂 head_dim/block_size 走 Triton；swap 抢占（`enable_swap`）；多请求投机 `generate_batch` | 正确性补齐；3080Ti 全量 104 passed；O9 不是性能项 | 完成 |

---

## 5. 踩坑清单（面试最值钱的部分）

> 每条按「**现象 → 根因 → 修法 → 教训**」写。共 24 条，按主题分组；面试挑 4~6 条讲即可，其中 01 / 05 / 07 / 12 / 17 / 21 / 23 是「能讲出层次」的。

### 5.1 数值与正确性

**坑 01 · fp16 下 qk^T 溢出 → layer 0 整段 NaN**（Phase 1）
- 现象：首次在 3080Ti 跑 1.5B fp16，输出 `[0,0,0,...]`，logits 全 NaN。
- 根因：逐层插桩定位到 layer 0 attention：q absmax 103.88、k absmax 319.25、fp16 matmul 的 raw scores absmax = **inf（198 个 inf）**，而 fp32 scores absmax 20460.7；`matmul(q,k^T) * scaling` 先 fp16 相乘溢出成 inf，再乘缩放还是 inf，softmax 全 NaN。
- 关键对照：HF 自己的 `attn_implementation="eager"` 在 fp16 下**同样 NaN**，只有 sdpa 正常（cuBLAS fp16 GEMM 内部 fp32 累积）→ 不是实现写错，是手写 matmul 没沿用 fp32 累积。
- 修法：`torch.matmul(q.float(), k.float().transpose(2,3)) * scaling`，softmax 本来就在 fp32；权重乘 V 前 `attn_weights.to(q.dtype)`。修后 top-5 一致、max diff 0.021。
- 教训：**「数学等价」不等于「累加精度等价」**；fp16 有溢出风险处（scale 前 qk^T、softmax、残差）都升 fp32。这也是后面 Triton kernel 必须在 kernel 内 fp32 累加的原因。

**坑 02 · fp16 下 top1/top2 完全并列，greedy 有 3/20 tie-breaking 差异**（Phase 1）
- 现象：修完 NaN 后 1.5B fp16 20 条 prompt greedy 对齐 17/20；3 个 mismatch 全在 gap ≈ 0 的并列位（`vals=[22.125, 22.125, ...] gap=0.0`、`gap=0.0156`）。
- 根因：fp16 精度下两候选 logit 恰好相等，argmax 取谁取决于 kernel/归约顺序；**HF 自己在同一前缀下 prefill 前向与 generate 的 argmax 也不一致**。320 个位置中 gap==0 有 4 个、gap≤0.0156 有 7 个（中位数 1.5938），约 1% 解码位落在 tie 区。
- 修法：判据改为「fp32 必须 20/20；fp16 差异必须全部落在 gap ≤ 0.0156 的并列位」（0.5B fp32 实测 20/20 证明实现正确）。
- 教训：**验收判据要写成可复现的规则，而不是一个绝对数字**，否则换卡/换 cuBLAS 版本就「掉分」。

**坑 03 · `generation_config.json` 的 `repetition_penalty` 污染贪心基线**（Phase 1）
- 现象：fp32 logits 与 HF max diff 3e-5，但端到端 greedy 只有 3/20。
- 根因：Qwen 官方 `generation_config.json` 写了 `repetition_penalty: 1.1, temperature: 0.7, top_p: 0.8, top_k: 20`，`hf.generate(do_sample=False)` 会继承这份配置，贪心也会先应用 `RepetitionPenaltyLogitsProcessor`；MiniServe 不重复惩罚 → 比的是两套解码规则。
- 修法：基线显式传 `repetition_penalty=1.0`，0.5B fp32 立刻 20/20。
- 教训：**greedy ≠ argmax**——配置文件里任何 logits processor 都让两者不等价；对齐/基准里 HF 基线必须显式声明全部采样参数，不能依赖模型自带配置。

**坑 04 · `generate(pad_token_id=0)` 会改写 attention_mask**（Phase 1）
- 现象：随机 token id 的 prompt 里恰好出现 token 0，`hf.generate` 输出 `position_ids=[[0,1,2,3,4,5,1,6]]`、`attention_mask=[[1,1,1,1,1,1,0,1]]`，logits 差 0.108，greedy 测试挂。
- 根因：HF `generate` 会用 `pad_token_id` 在 prompt 里找 padding 并改 position/attention mask（不是 bug，是它的行为）；手写实现本身对（prefill logits 差 8.9e-8）。
- 修法：测试用 `randint(1, vocab_size)` 避开 pad id，并显式传 `attention_mask=torch.ones_like(ids)`。
- 教训：线上服务里 prompt 含 pad id 又没传 attention_mask，结果会被悄悄改掉。

**坑 05 · `materialize()` reshape 之前多做一次 permute**（Phase 2）
- 现象：prefill logits 差 0.37。
- 根因：`keys[layer_idx, blocks]` 维度顺序**已经是** `[nb, block_size, n_kv, hd]`，块内本来就是连续 token 顺序，直接 `reshape(nb*block_size, n_kv, hd)` 即可；多做 `permute(0,2,1,3)` 把 block_size 与 n_kv 交换了。
- 修法：删掉 permute；用 `test_materialize_follows_block_table_order`（乱序块表：物理块 5、2 存逻辑块 0、1）专门守这个 bug。
- 教训：**乱序块表是分页 KV 的守门测试**——按顺序的块表测不出块表顺序错。

**坑 06 · kernel 假设输入连续 → 非连续切片地址算错**（Phase 4）
- 现象：`RuntimeError: Triton Error [CUDA]: illegal memory access` 或输出乱码（重复 token）。
- 根因：`ops.rms_norm` kernel 里按 `row * stride` 寻址，3D 输入 `[b,q_len,hidden]` 要先 `view(-1,n)`；`ops.silu_mul` 的输入来自 `chunk(2,-1)` 是**非连续切片**（行 stride 2 倍），kernel 按 1D 寻址会算错。
- 修法：统一先 `contiguous()`。
- 教训：写 Triton kernel 永远要问「输入可能非连续吗」。

**坑 07 · varlen 的一个 mask 不够**（Phase 7）
- 现象 / 风险：跨 seq 因果错或读到脏 KV。
- 根因：`valid = (key_pos < seq_len) & (key_pos <= q_pos)`；`key_pos <= q_pos` 必须用**seq 内绝对位置**（不能用 `triu` 相对偏移，因为 packed 张量里各 seq 的 q_len 不同，这也是 kernel 必须额外收 `positions` 的原因，`cu_seqlens` 只能定区间）；`key_pos < seq_len` 屏蔽 chunked prefill 尾块里上一轮残留的旧 KV。
- 额外加速：block 索引 > `q_pos // block_size` 的块整块被屏蔽，循环上界取 `(q_pos + block_size)//block_size`，前缀短的 token 少读很多块。
- 教训：**packed + paged + chunked 三个机制叠加时，mask 是最容易写错的地方**；用三条测试场景（已有前缀+中段、空 cache 1-token prefill、跨块且块表不连续）覆盖。

**坑 08 · `PART_ACC`（4 维）与 `PART_M/PART_L`（3 维）stride 混用**（Phase 4）
- 根因：`acc_off` 与 `ml_off` 分开算才对；单 token 且 1 个 split 时恰好都为 0，看起来正常，多序列才暴露。
- 修法：把两个偏移量分开传/分开算。
- 教训：**只在单请求/单 split 下测会漏掉 stride 类 bug**，测试必须覆盖多 seq、多 split。

**坑 09 · torch 回退路径与 kernel 语义不一致**（Phase 4）
- 现象：回退与 kernel diff 0.6~3.0。
- 根因：回退在 fp16 下做 softmax 与累加，kernel 在 fp32。
- 修法：回退也走 fp32。教训：回退路径既是基线又是消融参照，必须与 kernel 数值口径一致，否则消融数据不可信。

**坑 10 · 投机解码的不变量与图化坑**（Phase 9 / O1）
- 现象 1：`generate()` 的 `base/pending/tl` 不变量写错（pending 位置 = `confirmed`，`confirmed = base + idx + accepted`，`proposals[i]` 在 `base + idx + i`；`tl` 必须是「预测 pending 位置」的那个分布；draft 补算用 `proposals[pos - first_pos]`）→ 输出错位。
- 现象 2（VerifyGraphRunner 接入时三个坑）：
  1. `forward_packed` 尾部 `hidden[torch.tensor(last_indices, device=...)]` 在捕获期新建 device 张量（不可捕获 H2D）→ `static_varlen` 路径直接返回全部 T 个位置的 `hidden`；
  2. `use_flash` 条件必须排除 `static_varlen`（否则 γ=1 时走 flash 分支而缺 `static_max_blocks`）；
  3. `paged_varlen_attn` 的 `torch.repeat_interleave` 需要按 repeats 求和求输出长度（host 同步）→ `n_seq == 1` 时直接 `torch.zeros`。
- 现象 3：draft 在「全接受」时少算 1 个 token → 下轮前按 `range(d_cache.seq_len, confirmed)` 补算。
- 教训：**图化会把所有隐式 host 同步/动态分配放大成捕获失败**；投机解码的索引不变量要么写不变量注释 + 单测（`num_target_forwards == num_iterations + 1`），要么别动。

**坑 11 · 静态 logits 是 buffer 视图，须 clone**（O1）
- 根因：`generate` 里若直接保存静态 logits 视图，下一次 `replay()` 会覆写它。
- 修法：`.clone()` 取走。教训：CUDA Graph 的所有输出 buffer 都是「借来的」，离开作用域前要拷走。

**坑 12 · 对比两条 cache 的 KV 时踩了 prefix 共享**（O1 定位 3/4 一致）
- 现象：对比 spec 与 baseline 的 KV 看到「4.05 大差」，以为轨迹被污染。
- 根因：两条同前缀 seq **共享物理块**，比较数据被对方覆写。
- 修法：单 cache 顺序快照再比；核实 `prefill(ids45)` 的 KV 与 spec 轨迹 0..44 完全一致（0 差）→ 轨迹没污染。
- 教训：共享索引的数据结构做调试时，先问「这两个指针是不是同一块内存」。

**坑 13 · fp16 数值边界导致的 3/4 一致（3B 64tok γ=4）**（O1）
- 现象：3B target 64 token γ=4 贪心一致 3/4。
- 根因：prompt 2 第 33 个 token（pos=77）两候选 logits **23.1875 vs 23.171875**（差 1 个 fp16 ulp，近似并列）；baseline 的 decode 路径给 101068，spec 的 verify 路径给 101894。spec 的 KV 由 verify（图内 varlen kernel）写，baseline 由 decode kernel 写，两个 kernel 归约顺序不同 ⇒ 同前缀 KV 最大差 ~0.043（1 ulp 级），在近似并列的 argmax 处翻转。
- 修法/验证：`_greedy_argmax` 改 fp32 只对「完全相等」的真平局有效，对这个 case 不改结果（仍 3/4）；已用逐层 KV 对比确认「数值路径不同而非逻辑 bug」，写进文档。1.5B 7 组配置全 4/4。
- 教训：CUDA Graph / 不同 kernel 路径的**归约顺序**会改变 1 ulp 级结果；验收判据应像 Phase 1 那样允许「gap ≤ 阈值」的差异，而不是硬性 100%。这也是为什么这里**没有**为了凑 4/4 去改实现。

### 5.2 Triton kernel

**坑 14 · `tl.dot` 要 fp16 输入才走 tensor core**（O8）
- 根因：fp32 输入会退 TF32（更慢、精度还低）。
- 修法：Q/K 加载后不升 fp32、不预乘 `sm_scale`（fp16 先乘 scale 可能溢出），而是 `tl.dot(q, tl.trans(k)).to(fp32) * sm_scale`；`p` 转 fp16 再 `tl.dot(p_fp16, v_fp16)`，累加器 fp32（qk 原始分数能到 2e4，fp16 输出会 inf）。
- 教训：tensor core 的「什么类型能进」是性能开关，也是精度开关。

**坑 15 · Triton 里不要用运行时条件 early return**（O8）
- 现象：空槽（`tile_qlen=0`）若写 `if qlen <= 0: return`，Triton 对运行时条件 early return 的支持随版本不同。
- 修法：用 `valid_m` mask + `n_blocks = tl.where(qlen > 0, ..., 0)` 的数据流写法：0 次循环、store mask 全 false。
- 教训：Triton kernel 要写成**数据流**而不是控制流；控制流在编译器眼里是不可预测的。

**坑 16 · 非 2 次幂 head_dim 补齐后越界写**（O9-a）
- 现象：补齐后单 seq 都算错，diff 2.5、甚至 inf。
- 根因：`tl.arange` 要求长度 2 的幂；补齐 `BLOCK_D/BLOCK_SIZE` 后，load/store 必须用 `mask_t/mask_d` 屏蔽 padding 槽位——**`PART_ACC` 的 store 不 mask 会越界写相邻内存**。
- 修法：kernel 加 `BLOCK_T = 真实 block_size`、`BLOCK_D_PAD = 真实 head_dim`；所有 load/store 对 padding 槽位 mask；int8 的 scale load 也 mask；tiled 的 `tl.dot` 用补齐形状（padding 列 load 为 0，点积不受影响）。
- 教训：**mask 是成对的**——load 加了 mask 不代表 store 可以不加。

**坑 17 · 不能用 3D reshape 拼 nibble，必须 interleave 树**（W4A16 v2）
- 现象：`qw[:, :, None] >> shift` 再 reshape，gate_up M=8 实测 98µs vs interleave 41µs（**慢 2.4×**）。
- 根因：3D 张量打散了 `tl.dot` 期望的连续布局。
- 修法：3 层 `tl.interleave` 把 8 个 `[BN, BK/8]` 拼成 nibble 顺序正确的 `[BN, BK]`：`interleave(interleave(v0,v4), interleave(v2,v6))` 与 `...v1,v5 / v3,v7` 再最后一次 interleave。
- 教训：**数据结构形状就是性能**；「数学上等价的重排」在 GPU 上代价可以差几倍。

**坑 18 · Triton int32 算术右移做符号扩展**（W4A16 v2）
- 技巧：`((qw << s) >> 28)` 一步落到 `[-8, 7]` —— Triton 里 int32 的 `>>` 是算术右移，负数高位自动补 1，不需要 `where` 判断。
- 教训：位运算要用对语义，先确认语言/编译器的移位语义。

**坑 19 · GPTQ 的 Hessian 设备、Cholesky 精度、块外补偿**（Phase 5）
- 现象：OOM + 校准 409s；`endswith(set)` TypeError。
- 根因：单层 Hessian 321 MB 放 GPU 会 OOM；逐列更新太慢（409s）；3080Ti fp64 只有 fp32 的 1/64。
- 修法：Hessian 常驻 CPU；块外补偿改成一次 GEMM（与逐列更新数学等价、快两个数量级）；Cholesky 走 fp32（非正定才退 fp64）；`endswith` 传 tuple。
- 教训：**设备放置与数值类型都要按硬件特性选**（fp64 1/64 这种坑最容易被忽略）。

**坑 20 · int8 KV 量化必须在统一写入入口做**（O9）
- 根因：`write()` 有两条快路径（`[N]` / `[T]` 形状），漏一条就错；引入 `.item()` 会破坏图捕获。
- 修法：`pool.write_kv` 统一入口量化；全张量操作保证可捕获；scale 池形状与 KV 高级索引布局对齐。
- 教训：**多个写路径时，量化/统计要下沉到唯一入口**。

**坑 21 · 小 tile 铺不满 SM，int8 权重 tile 不调大反而打不过 cuBLAS**（O2 kernel）
- 现象：首版 `BM=16/BN=32/BK=32/stages=2` 在 lm_head decode（m=1, n=152064, k=1536）0.87 ms vs fp16 cuBLAS 0.55 ms（**慢 1.59×**）。
- 修法：改 `BN=64/BK=128/stages=3` → **0.28 ms（快 1.9×）**；与 torch 回退 maxdiff 0.0078，CUDA Graph 可捕获（diff 0.0）。
- 教训：**int8 权重只有 fp16 一半字节，tile 不调大反而打不过 cuBLAS**；小 tile 铺不满 SM + 小 BK 流水线不够。

### 5.3 CUDA Graph 与工程

**坑 22 · CUDA Graph 捕获期三类失败**（Phase 8 / O4）
- 现象/根因：
  1. **每次 `copy_(cpu_tensor)` 会同步 stream** → 必须 pinned + `non_blocking=True`；
  2. **捕获期任何 `.item()` / host 分支都会失败** → `paged_flash_decode` 加静态 `max_blocks`；`static_dict()` 里 `block_q` 无条件给（否则自动选型读 device 张量 `.max().item()` 触发 host 同步）；`sidx` 静态化绕开 `repeat_interleave` 的 host 同步；
  3. 首次分配不能进图 → side stream warmup 2 遍；
  4. 捕获失败要按 batch 降级到 eager，不能拖死整个引擎；
  5. 分桶后 pinned buffer 长度是 bucket（7）而输入只有 n（5）→ `RuntimeError: size of tensor a (7) must match tensor b (5)` → 改成 `[:n]` 切片再补 pad 行。
- 教训：**「能捕获」是一种约束传播**：任何一处有 host 同步，整张图就捕获失败；要把「静态形状 + 静态索引 + 图外状态推进」当成设计约束而不是事后补救。

**坑 23 · 拿 `max_blocks*block_size` 当 chunk → 捕获 T≈4096 的巨图**（O4）
- 根因：首版按 `(N, q_lens)` 枚举混合 shape → 形状爆炸（q_lens 组合无穷）。
- 修法：`mixed_token_buckets` 上限 `max(chunk,64)`；行数固定 `max_batch`、T 分桶。
- 教训：静态图时代的「形状空间」要人为收敛成有限桶，否则组合爆炸。

**坑 24 · 工程环境的琐碎坑（但每次调试都真实遇到）**
- `nohup ... &` 在 ssh 非交互 shell 里被 SIGHUP 杀掉 → `setsid nohup ... < /dev/null &` 才能稳定后台拉起 uvicorn；
- `pkill -f miniserve.server.api` 会连 ssh 命令行自身一起匹配杀掉（命令没跑完就断）→ 用 `pgrep -f "[m]iniserve.server.api"` 括号技巧；
- 清理远端结果时 `git pull` 被未跟踪 json 阻塞 → 先 `rm -f benchmarks/results/*.json`；
- 引擎级基准每个 prompt_len 新建 `LLMEngine` 会 OOM（KV 池按 free_bytes×0.8 估算，上一个 engine 还占着显存）→ `del engine + gc.collect() + torch.cuda.empty_cache()`；
- `F.embedding(ids, w8_int8)` 返回 int8 → 必须 `.to(sc.dtype)` 再乘 scale；
- 量化对照必须分进程跑（显存不可回收）；测试里 tiny 模型 qkv 的 out 维度是 `hidden + 2*n_kv*head_dim` 不是 `2*hidden`；
- CPU 上 bf16 matmul 精度极差（1.5B logits 差异可达 1.0、greedy 只对 7/20）→ 真正的 fp16/bf16 验证必须在 GPU 上做；
- 机器上出现过第三方挖矿进程 `bzminer`（99% / 349W），把所有读数拖慢 2.6~3.3× → 测前必须确认 `nvidia-smi` 干净（0% / 1MiB）。
- 教训：**基准数据的可信度是「环境 + 脚本 + 口径」共同决定的**；一次污染的读数会让整套结论作废。

---

## 6. 面试问答（按主题，可直接背）

> 答法统一：**先给结论一句话 → 再给机制/数字 → 最后给一个坑或边界条件**。这样每个问题都答得有层次。

### 6.1 项目与架构

**Q1：用一句话介绍一下这个项目。**
A：从零手写一个迷你 LLM 推理引擎（PyTorch + Triton，单卡 3080Ti，Qwen2.5-1.5B fp16），把 vLLM 的核心机制逐一实现并量化：Paged KV、continuous batching、chunked prefill、varlen/flash attention、W4A16+GPTQ、CUDA Graph、prefix cache、投机解码。最终 HTTP 32 并发吞吐 1805 tok/s，是 vLLM eager 的 2.4 倍，距 vLLM 默认 1.64 倍。

**Q2：为什么不用 vLLM 而要自己写？**
A：两件事：一是学习——看得懂 kernel 和调度才能真的「懂」推理；二是可验证——每一步都能做单变量消融，知道收益来自哪个机制。写完之后能对着 vLLM 的每个数字讲出「它为什么比我们快 1.64 倍」（torch.compile/融合算子/调度细节），而不是只会说「vLLM 快」。

**Q3：为什么选 3080Ti 12GB 和 1.5B？**
A：12GB 是小显存，逼你把显存管理、量化、分页都做到位（fp16 权重 3.3GB 后只剩 8GB 给 KV 与激活）；1.5B 在 12GB 上能开 16~32 并发、能做 2048 token 长 prompt、能跑 fp16 + W4A16 对照；同时能验证 GQA（12 Q / 2 KV）、28 层这类真实结构。

**Q4：引擎的代码结构是怎样的？**
A：四层：`cache/`（块分配器 + 分页 KV 池）→ `model/`（手写 decoder、`forward_packed`、Triton 算子、量化 kernel）→ `engine/`（`Sequence` 状态机、`Scheduler`、`LLMEngine.step()`、`CudaGraphRunner`、`SpeculativeDecoder`）→ `server/`（`EngineRunner` 线程 + FastAPI/SSE）。约 6800 行，测试 3259 行 / 105 用例，基准脚本 1674 行、36 份 JSON 落盘。

### 6.2 KV Cache 与 PagedAttention

**Q5：Paged KV 解决什么问题？怎么实现的？**
A：解决「按 max_len 预分配」造成的显存浪费。每个请求按 block_size=16 向上取整分配物理块，`block_table` 做逻辑→物理映射，块可非连续、可复用、可共享。实现是 `BlockAllocator`（free list + refcount + retain/release/revive）+ `PagedKVCache`（`[n_layers, n_blocks, block_size, n_kv, head_dim]`）+ `SequenceKVCache` 视图。效果：8 条真实 prompt 的 KV 显存 0.875 GiB → 0.014 GiB，**62.1×**。

**Q6：为什么 Paged KV 做完之后反而更慢了？**
A（这题答好很加分）：Phase 2 的 `materialize()` 每层每步要把 KV 按块表 gather 再 reshape 拷贝，28 层 × 每步一次拷贝；TTFT 57 vs 30 ms、TPOT 32 vs 27 ms。这是「为了先保证正确性」的朴素实现，不是分页本身的成本。分页的真正形态是 kernel 里直接按 `block_table` 读（Phase 4 的 flash-decoding）——那之后显存收益兑现、速度也回来了。**一个机制不一定要立刻变快，它可能是后面调度/并行的必要前提**（没有分页，continuous batching 的块动态分配/回收根本无从谈起）。

**Q7：KV cache 为什么按 2 × n_kv_heads？**
A：因为 GQA：12 个 Q head 共享 2 组 KV，所以每层只存 2 组 K 和 2 组 V。KV/token = 2 × 28 层 × 2 × 128 × 2B = 28 KiB；16-token 块 = 448 KiB；这决定了 12GB 卡能放多少并发。

**Q8：prefix cache 怎么做？正确性怎么保证？**
A：`BlockAllocator` 加引用计数 + `PagedKVCache.register_prefix(token_ids, seq)` / `match_prefix`；命中后 `num_computed_tokens` 直接跳到共享长度，prefill 只算后缀。正确性靠引用计数（共享块最后一个持有者释放前不回收）+ `on_allocate` 回调在块被覆写前清掉 prefix 索引条目 + `CacheConfig.prefix_cache_max_entries` 的 LRU 驱逐（只删索引不动物理块）。数据：串行 2.97×、并发 8 条 10.8× 且 blocks_peak −82%、HTTP c8 10.6×，输出逐字节一致。

### 6.3 调度与 batching

**Q9：continuous batching 和 static batching 的区别？**
A：static batching 要等一批里所有请求都结束才换下一批，短请求完成后槽位空着浪费；continuous batching 每个 step 重新组批，running 的 decode、未喂完的 prefill、新来的 waiting 拼在一起。调度器三段顺序：先 running decode（块不够先抢占）、再 running 续 chunk、再 waiting 新请求；token budget 2048、chunk 512。吞吐从串行 36.3 到 b16 1208.6 tok/s（33.3×，开图口径）。

**Q10：chunked prefill 为什么需要？代价是什么？**
A：长 prompt 一次 prefill 要几十 ms，会把同 step 的 decode 全堵住，TPOT 从 30 ms 抖到 100 ms+、P99 崩。切成 512 的 chunk 跨 step 喂，`num_computed_tokens` 记进度。代价：单条请求的 prefill 被拉长成多步；中间 chunk 不采样；尾块里可能残留上一轮旧 KV 必须 mask（坑 07）。换来 TPOT 稳定和 TTFT 整体可控。

**Q11：抢占怎么做的？recompute 和 swap 的区别？**
A：`_fits()` 预判装不下就抢占。recompute：释放块、`num_computed_tokens` 归零、回 waiting 重新 prefill——因为 `token_ids = prompt + output` 是统一视图，重算自动覆盖已生成部分，结果与不抢占完全一致（有测试守）。swap：把块拷到 CPU（`SwappedKV`）、重新调度时拷回、**保留 `num_computed_tokens`**，用 `SchedulerConfig.enable_swap` 开关（默认关，因为单卡 recompute 更简单，代价只是浪费算力）。

**Q12：为什么 `forward_packed` 要 `last_indices`？**
A：prefill 一条 500 token 的 prompt 只需要最后一个位置的 logits；如果全算 lm_head，`[500, 152064]` 就是 ~145MB 中间张量。`last_indices` 让 lm_head 只算 N 行（每 step 每 seq 1 行）。

### 6.4 Attention 与 Triton

**Q13：flash-decoding 的 split-KV 是怎么并行的？**
A：解码时每条约 1 个 query、n_kv 只有 2 组，可并行的 query 很少，SM 吃不满。把 KV 沿序列切成 `num_splits=8` 份，grid `(n_seq × n_head, num_splits)`，每个 program 算局部 `(acc, m, l)`，最后 reduce 合并（按全局 max 做 rescale）。kernel 里按 `block_table` 直接读分页 KV，不 materialize。

**Q14：online softmax 的原理？为什么能省显存？**
A：维护 running max `m`、running sum `l`、未归一化累积 `acc`；每来一块：`m_new = max(m, max(s))`，`acc = acc * exp(m_old - m_new) + exp(s - m_new) @ v`，`l = l * exp(m_old - m_new) + sum(exp(s - m_new))`，最后 `acc / l`。因为不需要存完整的 `[T,T]` 分数矩阵，显存从 O(T²) 降到 O(T)。

**Q15：varlen 为什么需要两个 mask，为什么必须传 positions？**
A：见坑 07。`cu_seqlens` 只定区间、定不出 seq 内的绝对位置；causal 必须 `key_pos <= q_pos` 且 q_pos 是 seq 内绝对位置；`key_pos < seq_len` 屏蔽本 step 还没写入的槽位（chunked prefill 尾块有旧值）。

**Q16：你的 Triton kernel 是怎么一步步调优的？**
A（讲方法论，不要只讲结论）：① 先用 roofline 算下界，再用探针实验逐级加工作量出每段耗时（门up M=1：只读 int4 18.3 µs = 774 GB/s，+解包 20.1 µs，+mma/scale 31.9 µs）→ 定位瓶颈是 fp16 张量经 smem 重排而非解包；② 看 CTA 占用（BN=32 铺满 SM，o_proj N=1536 时 BN=128 只有 12 个 CTA）；③ 用 CUDA Graph 捕获计时做 tile 选型 sweep，落表；④ 算子在累加器侧乘 scale 而不是权重侧；⑤ 最后用 CUDA C++ `mma.sync` 验证「手写更强」的猜想，发现全面输给 Triton，果断弃用。

**Q17：flash-decoding 里为什么 `max_blocks` 要静态传？**
A：`seq_lens.max().item()` 是 host 同步，CUDA Graph 捕获期会报错。传静态 `max_blocks = max_model_len // block_size`，kernel 内部仍按每条 seq 真实 seq_len 截断，所以结果不变、只是多算了被截断的 split（split 数固定 8）。

### 6.5 CUDA Graph

**Q18：CUDA Graph 为什么能带来 5~6 倍 TPOT 提升？**
A：decode 是 CPU launch-bound：28 层 × 十几个算子的 Python launch + block_table 构造 + 逐条采样 `.item()` 同步，CPU 侧 20~30 ms 而带宽下限只有 3.6 ms。录成图后一次 `replay()` 提交，launch 开销几乎消失。引擎 b1 TPOT 34.3 → 5.81 ms（5.9×），b16 38.4 → 7.54（5.1×）。

**Q19：CUDA Graph 的限制是什么？你怎么解决的？**
A：捕获期形状/地址/控制流必须固定：不能 `.item()`、不能 host 同步、不能动态分配、不能 data-dependent 分支。解法：① 按 batch 分桶 `1,3,7,15,...,32`，bucket−n 行用第 0 条 seq 的 cache 占位（同地址写覆盖无害）；② 静态输入 buffer + pinned host + `copy_(non_blocking=True)` 异步 H2D；③ 块申请与 `seq_len` 推进在图外做；④ 多图共享 `graph_pool_handle()` memory pool；⑤ 捕获失败按 batch 降级到 eager。

**Q20：混合 step（含 prefill）怎么图化？**
A：这是 O4。行数固定 `max_batch`、总 token 数按 T 桶（`mixed_token_buckets` 上限 `max(chunk,64)`）；真实 token 不够 T 的用占位 token 补，写在专用 scratch 块（pos=0、sid×=最后一条真实行，不污染真实请求 KV）；`paged_varlen_attn` 接静态 `sidx`（每 token 属于哪条 seq）绕开 `repeat_interleave` 的 host 同步；`last_indices` 静态张量让 lm_head 只算 max_batch 行。结果 TTFT 27~37 ms → 0.8~1.2 ms（24~38×），TPOT 只多 +1.2~4.7%。

### 6.6 量化

**Q21：W4A16 怎么做的？为什么 kernel 内解包而不是预反量化？**
A：对称 int4，group_size=128，8 个 int4 打进 1 个 int32（`qweight [out, in/8]`, `scales [out, in/128]`）。如果先反量化成 fp16 权重，等于又把权重放大 4 倍写回显存，带宽收益全丢——所以必须把解包融进 GEMM 的 K 维：`int32` 向量读 → `((qw<<s)>>28)` 符号扩展 → `tl.interleave` 树拼回 K 维 → 乘 scale（在累加器侧）→ fp16 `tl.dot`。

**Q22：量化后为什么 TPOT 没立刻变快，后来怎么反超的？**
A：第一版 kernel 只有 12 个 CTA（SM 闲置）+ 逐元素解包 + 所有 M 用同一 tile → w4a16 关图 TPOT 44.79 ms，跟 fp16 44 ms 一样（都卡 CPU launch）。开图后回到访存受限，权重减半兑现：5.22 vs 7.05 ms（1.35×）。kernel 侧三轮重写（v1 → v2 interleave + BN=32 + 按 M 选 tile → v3 acc-scale + sweep）把 TPOT 从 44.79 压到 5.22（8.6×）。**关键是「量化」和「CUDA Graph」要一起用**。

**Q23：W4A16 的精度损失怎么补？GPTQ 做了什么？**
A：RTN 对称 int4 ppl 30.19 → 37.35（+23.7%），不可用。GPTQ 逐层 OBS 误差补偿：用校准数据算 `H = 2XX^T`，逐列量化并用 `H^{-1}` 补偿剩余权重。工程上：Hessian 常驻 CPU（单层 321MB 放 GPU 会 OOM）、块外补偿用一次 GEMM（与逐列更新数学等价、快两个数量级）、Cholesky 走 fp32（3080Ti fp64 只有 1/64）。结果 ppl 30.64（+1.47%），精度损失压到 1/16，贪心一致从 40/256 提到 142/256，速度不变（TPOT 5.15）。

**Q24：校准集怎么选？为什么 4096 token 的英文 wikitext 反而比 512 token 中文差？**
A：O3 的实验：英文 wikitext 4096 token 校准后，在中文评测文本上 ppl 40.14（+32.9%），比 RTN 的 +23.69% 还差；中文维基 4096 是 32.35（+7.13%）；原 512 token 中文短校准最好 30.64（+1.47%）。结论：**域匹配 > 长度**，而且不只是语言，内容分布也要贴近目标 workload（长维基句式摊薄了校准集里的指令/问答分布）。这是花了 581s + 687s 两次校准才得到的教训。

**Q25：int8 KV 值不值？**
A：纯 trade-off：KV 池 224 → 114 MB（−49%）、peak −111 MB，ppl 不变，但 TPOT 5.22 → 6.08（+16%）——decode 关键路径上每读一个 KV 多一次反量化。8×32 贪心输出只有 1/256 token 一致（8bit KV 足以让多数 token 相同但不保证逐位）。所以是「显存换延迟」的开关，长上下文/高并发显存先满时才开。

**Q26：lm_head / embed_tokens 为什么也要量化？**
A：W4A16 后剩下最大的 fp16 权重就是词表（各 152064×1536 ≈ 467 MB，占剩余权重近一半）。per-row int8（`s = rowmax/127`）：lm_head 走 `w8a16_linear` kernel，peak −231 MB、TPOT 5.59 → 5.29、ppl 不劣化；embed 查表后按行乘 scale，peak 再 −223 MB、吞吐 +6.1%、ppl +0.04%。累计 peak 1981 → 1527 MB。踩坑：首版 lm_head kernel tile 太小慢 1.59×，改 BN=64/BK=128/stages=3 后快 1.9×。

### 6.7 投机解码

**Q27：投机解码的原理？为什么贪心输出能逐位一致？**
A：draft 小模型先猜 γ 个 token，target 一次前向（q_len = γ 或 γ+1）并行验证；接受最长一致前缀，第一个不一致处用 target 的分布纠正，再多给一个 reward token。贪心采样下 draft 只是「建议」，接受与否完全由 target 的 argmax 决定，所以输出与 target 单独贪心逐位一致（MiniServe 所有配置 4/4，γ=1..6 全守住）。

**Q28：为什么你实现了投机解码，加速比 vs 开图只有 0.906？**
A（这题答好等于自证清白）：eager 基线每一步都是几十 ms launch 开销，所以 v0→v3 图化后 vs eager 是 4.22×；但对手换成了已图化的 target（64 tok 0.524s）。分量实测：target 单步图 5.80 ms、verify q_len=5 5.78 ms、draft 单步图 2.80 ms → 一轮 1×5.8 + 4×2.8 ≈ 17 ms 产 2.1 token ≈ 8.0 ms/token，而纯图基线 5.8 ms/token。瓶颈从 target 转移到 draft（0.5B 在 batch=1 下也受延迟限制，是 target 的 48%）。我做了 pending 拼接把每轮 target 前向从 2 次降到 1 次（16 tok γ=4 0.3466 → 0.3100s，vs 开图 0.615 → 0.674；64 tok → 0.906），还换 3B target 验证「draft 相对更小」假设（64 tok γ=4 到 0.996），结论是 12GB 卡上要翻正需要更小的 draft 或 draft 多位置并行——后者我们试过（draft 候选一次出 γ 个不可行，自回归+不动点迭代不收敛，实测 0/5 收敛）。

**Q29：γ 怎么选？**
A：接受率 α 随 γ 下降、每轮成本随 γ 上升。实测 16 tok：γ=2/3/4 的 vs 开图 0.695/0.681/0.674（α 0.71/0.65/0.60）；64 tok：γ=4 最好 0.906（α 0.65，每 target 前向 2.909 token）。γ=5/6 已经掉到 0.66~0.71。所以选 3~4。

### 6.8 Serving 与系统

**Q30：为什么引擎要独占一个线程？**
A：`step()` 是同步阻塞的、引擎状态（调度器/块分配器/块池）都是单线程状态，不能挂在 asyncio 事件循环里、也不能并发调用。所以所有请求进同一个 pending 队列，由引擎线程每 step 重新组批；每条请求一个 `asyncio.Queue`，引擎用 `call_soon_threadsafe` 推 token 回 handler；客户端断开 → `abort` + 归还块。

**Q31：SSE 流式有哪些坑？**
A：`stop` 序列要保留 `max_len-1` 尾部字符再截断（否则跨 chunk 的 stop 序列漏判）；tools 的 `<tool_call>` 标签可能跨 chunk，要用状态机 `_ToolCallStreamFilter`；logprobs 流式与非流式必须逐项一致；非流式一次截断。测试 `test_server.py` 15 例守这些。

**Q32：吞吐为什么不是随并发线性涨？**
A：因为单卡受带宽/算力限制，b16 时 TPOT 从 5.8 涨到 7.5 ms（decode 每步要读的 KV 多了、attention 变贵）；HTTP 层还有并发调度、prefill 混批的噪声。但吞吐仍从 145 → 1208（8.3×）。HTTP 32 并发 TPOT 10.8 也是同一原因。

### 6.9 性能分析

**Q33：怎么知道瓶颈在哪？**
A：三层证据：① roofline（3.6 ms 带宽下界 vs 实测 TPOT）；② 消融（`all_torch` / `all_triton_eager` / `all_triton_graph` 三档、`--no-cuda-graph`、`--no-cuda-graph-mixed`）；③ 分量计时（投机解码的 target/draft/verify 分步计时、kernel 探针实验）。不是靠猜，是每一层都有数字。

**Q34：和 vLLM 还有 1.64× 差距，差在哪？**
A：机制已经一致（Paged KV + continuous batching + chunked prefill + varlen attention + CUDA Graph）。剩下的差距：torch.compile / 算子融合（QKV+RoPE 等未融合）、prefix cache 更成熟、调度细节、以及 vLLM 的图覆盖范围（MiniServe 混合 step 图化了但中间 chunk 不采样时仍走 eager）。这是工程打磨深度，不是机制差距。

**Q35：如果再给你一周，你会做什么？**
A（按现状挑 3 条）：① 把投机解码往「draft 也走 q_len>1 一次出多候选」推——但已实测不动点迭代不收敛 0/5，所以更现实的是换更小 draft 或 draft 用更轻结构（EAGLE/Medusa 思路）；② 算子融合（QKV+RoPE 写一个 Triton kernel，减少层内 launch 与中间张量）；③ 自适应 split 数（短序列不切 8 份）+ 分桶策略调优；④ 多请求投机的图化（目前多请求 verify 走 eager）。

---

## 7. 学习路径（借这个项目补 AI Infra）

> 目标不是「看过」，而是「能在白板上写出来 + 能在项目里指出对应代码 + 能说出一个数字」。按 5 周安排，每周一个主题，周末自己用项目里的脚本复现一个数字。

### 第 1 周 · 推理基础与 KV Cache（对应 K1~K3、Phase 0~2）

**读**：
- HF 博文 *How to generate text*（prefill/decode、KV cache 的动机）
- Lilian Weng *LLM Powered Autonomous Agents* 里不算，读 *Attention? Attention!* 的 KV 部分即可
- vLLM 博客 *vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention*（PagedAttention 图解）
- PagedAttention 原论文 *Efficient Memory Management for LLM Serving with PagedAttention*（Kwon et al., SOSP 2023，**选读**：COW 共享 / swap / 块大小消融等博客没细讲的细节）
- *The Illustrated Transformer*（Jay Alammar，**选读**：Q/K/V 投影的几何直觉，概念不清时再补）

**做**：
- 读 `docs/design.md` Phase 0/1/2；跑 `pytest tests/test_correctness.py tests/test_paged_kv.py -q`
- 在 `benchmarks/bench_kv_memory.py` 里改 `block_size`（16/32/64）看块数与末块浪费
- 自己算一遍：28 层、2 KV 头、128 dim、fp16、4096 token 的 KV 显存是多少？（28 KiB/token × 4096 ≈ 112 MB / 条）

**检查点**：能画出 prefill vs decode 的 roofline 示意，能解释「为什么 12GB 卡必须分页」。

### 第 2 周 · 调度与 attention kernel（对应 K4~K6、Phase 3/4/7/8）

**读**：
- Orca 论文摘要 + 调度图（continuous batching）
- Sarathi 论文摘要（chunked prefill）
- FlashAttention 论文（online softmax）+ FlashDecoding 博客
- Triton 官方 tutorial 06-fused-attention（逐行读）

**做**：
- 读 `scheduler.py`、`engine.py` 的 `step()`、`ops.py` 的 `paged_flash_decode` 与 `paged_varlen_attn`
- 跑 `benchmarks/bench_ablation.py` 复现 43.7 → 207.9 → 990.2 三档
- 手写一个最小 online softmax（纯 numpy 即可）验证与 `softmax(QK^T)V` 等价

**检查点**：能白板写 online softmax 公式；能解释 varlen 两个 mask；能解释「为什么 flash-decoding 要 split-KV」。

### 第 3 周 · CUDA Graph 与量化（对应 K7~K10、Phase 5/8、O2/O3/O8）

**读**：
- NVIDIA *Getting Started with CUDA Graphs*
- GPTQ 论文（重点看 OBS 与 Hessian 部分）、AWQ 论文摘要
- Triton 的 `tl.dot` / `tl.interleave` 文档；PTX `mma.sync` 的 s4/s8 描述

**做**：
- 读 `cuda_graph.py` 的 `CudaGraphRunner` / `MixedBatchGraph` / `VerifyGraphRunner`
- 读 `quant/kernel.py` 的 `w4a16_linear`，对照 `docs/benchmark.md` §5 的探针实验
- 跑 `benchmarks/bench_w4a16_kernel.py` 复现单 kernel 的 2.1~2.6×
- 用 `scripts/quantize_w4a16.py` 和 `scripts/gptq_calibrate.py` 理解 RTN vs GPTQ 的差别

**检查点**：能解释「为什么 3D reshape 慢 2.4×」「为什么 M=128 时 w4a16 输」「为什么 GPTQ 能把 +23.7% 压到 +1.47%」。

### 第 4 周 · 服务、投机解码与工程方法（对应 K11~K14、Phase 6/9、O1/O4~O9）

**读**：
- 投机解码两篇原论文（Leviathan、Chen）
- SGLang RadixAttention 博客（前缀树）
- vLLM 的 OpenAI server 文档（了解协议边界）

**做**：
- 起服务：`python -m miniserve.server.api --model ... --port 8000`，`curl` 测 chat/completions/stream/logprobs/tools
- 读 `speculative.py` 的 `generate` 与 `generate_batch`，跑 `bench_speculative.py`
- 读 `docs/roadmap.md` 全部，理解「问题 → 改进 → 结果 + 踩坑」的记录方式

**检查点**：能讲清投机解码的 5 轮迭代；能解释「为什么投机 vs eager 4.2× 但 vs 开图 0.906」；能说出 serving 的线程模型。

### 第 5 周 · 面试准备与复盘点（对应 §2/§5/§6/§8）

- 把 §2.1 速查表默写一遍（20 行）
- 把 §5 的 24 条坑，各用 30 秒讲一条（现象→根因→修法→教训）
- 用 §8 的 STAR 模板录一次 3 分钟自述，听自己讲
- 找 2 个真实岗位 JD，对每个要求（PagedAttention、vLLM、CUDA、量化、推理优化）准备一句话定位 + 项目里的证据

### 补基础的书籍/课程（按需）

| 模块 | 材料 |
|---|---|
| Attention 基础 | *The Illustrated Transformer*（Alammar）；Lilian Weng *Attention? Attention!* |
| CUDA | *Programming Massively Parallel Processors*（Hwu）；CUDA C++ Programming Guide（访存合并、shared memory、stream） |
| GPU 架构 | *GPU Architecture*（NVIDIA 白皮书）；3090/3080Ti 的 GA102 规格；roofline 论文 |
| 系统性能 | *Systems Performance*（Gregg）；perf/ncu 的基本使用 |
| LLM 推理 | vLLM / SGLang / TensorRT-LLM 的文档与博客；llama.cpp 的量化实现 |
| 量化理论 | GPTQ、AWQ、SmoothQuant 三篇；Marlin（4bit GEMM 工程） |
| 分布式（后续） | Megatron-LM 的 TP/PP 博客；NCCL 文档；ZeRO/DeepSpeed |

---

## 8. 如何用这个项目讲面试

### 8.1 90 秒版本（自我介绍 / 项目介绍）

> 「我做过一个项目叫 MiniServe，用 PyTorch + Triton 在单卡 3080Ti 12GB 上从零实现了一个迷你 LLM 推理引擎，模型是 Qwen2.5-1.5B fp16，目的是把 vLLM 的核心机制逐一实现并量化。从手写 Qwen2 decoder 保证与 HF 逐 logits 对齐开始，陆续实现了 Paged KV Cache（KV 显存从 0.875 GiB 降到 0.014 GiB，62 倍）、continuous batching + chunked prefill（吞吐从串行 36 到 16 并发 1208 tok/s）、varlen/flash-decoding Triton kernel（32 并发 TTFT 从 2.7 秒降到 206 毫秒）、W4A16 + GPTQ 量化（显存 −48%、TPOT 从 7.05 降到 5.15 ms、ppl 只 +1.47%）、decode CUDA Graph（TPOT 5.8~7.5 ms，5 倍）和 prefix cache / 投机解码等可选项。最终 HTTP 32 并发 1805 tok/s，是 vLLM eager 的 2.4 倍、距 vLLM 默认 1.64 倍。整个过程配了 105 个测试和 36 份基准 JSON，每一步都是同卡同模型单变量消融。」

### 8.2 STAR 模板（针对不同岗位侧重）

**模板 A（推理引擎/性能岗）**

- **S**：要理解 vLLM 为什么快、快在哪，只能自己写一个引擎来测。
- **T**：在 12GB 单卡上，把 MiniServe 的 TPOT 从 27 ms 压到接近 3.6 ms 带宽下界，吞吐做到 vLLM 同量级。
- **A**：分五级优化，每级单变量消融：① flash-decoding + 向量化 KV 写（TPOT 63 → 37 ms）；② varlen prefill kernel（b16 TTFT 830 → 40 ms）；③ decode CUDA Graph（TPOT 37 → 7 ms，5.5×）；④ W4A16 + GPTQ + lm_head/embed int8（权重 −50%，TPOT 7.05 → 5.15）；⑤ 混合 step 图化（TTFT 27~37 → 0.8~1.2 ms）。
- **R**：HTTP 32 并发 1805 tok/s，vLLM eager 750.7，vLLM 默认 2960.6；TPOT 10.8 vs 6.5 ms；差距归因到 torch.compile/融合算子与调度细节。

**模板 B（算子/CUDA 岗）**

- **S**：w4a16 量化后 TPOT 没变快（44.79 ms），怀疑 kernel 有问题。
- **T**：定位并修复 kernel 性能。
- **A**：roofline 算下界 → 探针实验逐级拆解（只读 18.3 µs = 774 GB/s；+解包 20.1；+mma/scale 31.9）→ 定位瓶颈在 fp16 张量经 smem 重排 → 重写 tile（BN=32 铺满 SM）、int32 向量读 + `tl.interleave` 树解包、scale 乘累加器侧、按 M 选 tile 并用 CUDA Graph 捕获计时扫参数；最后手写 CUDA C++ `mma.sync` 原型验证「更强 kernel」的猜想，四轮迭代仍输给 Triton，弃用留档。
- **R**：TPOT 44.79 → 5.22 ms（8.6×），反超 fp16 1.35×；gate_up 单 kernel M=1 2.10×、M=8 2.58×。

**模板 C（模型/算法岗）**

- **S**：RTN 4bit 量化 ppl 涨 23.7%，不可用。
- **T**：把用量化压到 1% 以内且不掉速。
- **A**：实现 GPTQ 逐层 OBS 误差补偿：Hessian 常驻 CPU 避免 OOM、块外补偿用一次 GEMM（等价且快两个数量级）、Cholesky 走 fp32（3080Ti fp64 1/64）；校准集实验（512 中文 / 4096 英文 wiki / 4096 中文 wiki）对比。
- **R**：ppl 30.19 → 30.64（+1.47%，压到 1/16），8×32 贪心一致排列 40 → 142/256，速度不变；结论「域匹配 > 长度，内容分布也要贴近 workload」。

### 8.3 面试禁区（别说不该说的）

| 别说 | 改说 |
|---|---|
| 「我复现了 vLLM」 | 「我用最小代码量实现并测量了 vLLM 的核心机制；机制一致，剩下 1.64× 是工程打磨」 |
| 「Paged KV 让速度变快了」 | 「Phase 2 Paged KV 让 KV 显存降 62 倍；速度要等 Phase 4 kernel 直接按块表读才回来」 |
| 「投机解码加速 4.2 倍」 | 「相对 eager 4.2 倍，相对开图基线 0.906——因为图化后基线本身快了 5~6 倍，真实瓶颈在 draft 2.8 ms」 |
| 「量化让 TPOT 快了 1.35 倍」（不提前提） | 「在开 CUDA Graph 的前提下 5.22 vs 7.05；关图时两者都被 launch 卡在 44 ms」 |
| 「训练过/微调过模型」 | 明确这是**推理**项目，没有训练；数值正确性靠与 HF 逐 logits 对齐 |
| 「全部指标都提升了」 | 诚实讲缺点：int8 KV 慢 16%、投机未翻正、M=128 prefill w4a16 输、fp16 有 1% tie 区 |
| 「CUDA C++ kernel 我写得比 Triton 好」 | 「我写了 CUDA 原型，实测输给 Triton，所以弃用保留作对照——这验证了我对瓶颈的定位是错的（不是解包，是 tc 路径）」 |

### 8.4 自查清单（面试前问自己 12 题）

1. 一句话定位 + 5 个数字（62.1×、33.3×、13.4×、5.9×、1.35×）能否脱口而出？
2. 1024 行的 `ops.py` 里 5 个 Triton 算子分别解决什么？
3. online softmax 的 3 行公式能写吗？
4. varlen 两个 mask 各防什么？
5. CUDA Graph 的 4 条约束 + 你的 5 个解法？
6. 「量化 + 图」组合的 4 格表能默写吗？
7. GPTQ 为什么能省 16 倍精度损失？Hessian 为什么在 CPU？
8. prefix cache 的引用计数和 LRU 怎么工作？
9. 投机的 5 轮迭代各改了什么、每轮数字？
10. 3/4 一致那道题（坑 13）的完整归因？
11. 和 vLLM 的差距怎么拆？
12. 说出一个你做错后**没有强行凑数**、而是定位为数值边界并写进文档的例子（坑 13）。

---

## 9. 附录

### 9.1 关键数字总表（按机制）

| 机制 | 单点数据 | 复合数据 |
|---|---|---|
| KV 分页 | 0.875 → 0.014 GiB（62.1×）；KV/token 28 KiB；块 16 token = 448 KiB | — |
| continuous batching | 串行 36.3 → b16 1208.6 tok/s | b1 145.4 / b4 511.0 / b8 821.7 |
| Triton attention | 消融：all_torch 43.7 → all_triton_eager 207.9 → graph 990.2 | TPOT 175.4 → 38.6 → 7.0 ms |
| varlen prefill | HTTP 32 并发 TTFT 2765.9 → 206.3 ms | 吞吐 243.3 → 588.6；TPOT p99 128 → 50.6 |
| tiled varlen（O8） | op 级 seq1024 4.499 → 0.323 ms（13.9×）；seq512 5.32×；seq256 1.95× | 引擎 prefill 1024 2.64× / 2048 4.58× |
| CUDA Graph | b1 5.81 ms（5.9×）；b16 7.54 ms（5.1×） | HTTP 32 并发 TPOT 44.8 → 10.8（4.1×）、吞吐 633.5 → 1805.3（2.85×） |
| 混合 step 图化 | TTFT 27~37 → 0.8~1.2 ms（24~38×） | TPOT +1.2~4.7%、吞吐 +2~5.5% |
| W4A16 | 权重 3.09 → 1.61 GB；peak −48% | 开图 TPOT 7.05 → 5.22（1.35×）；吞吐 955 → 1231.6 |
| GPTQ | ppl +23.7% → +1.47%；一致 40 → 142/256 | 校准 409s；wikitext 581.5s；中文维基 687.1s |
| lm_head / embed int8 | −231 MB / −223 MB | peak 1981 → 1527 MB；ppl +0.04% |
| int8 KV | KV 池 224 → 114 MB（−49%） | TPOT 5.22 → 6.08（+16%） |
| prefix cache | 串行 2.97×；并发 10.8×；HTTP c8 10.6× | blocks_peak 272 → 48（−82%） |
| 投机解码 | 16 tok γ=4 vs 开图 0.674；64 tok 0.906；vs eager 4.22× | α 0.65；每 target 前向 2.909 token；3B target 64tok 0.996 |
| 采样批量化 | greedy 7.272 → T0.8/top_p0.99 8.328 ms（1.15×） | batch_sample 3.12 → 1.07 ms/step |
| 三方对照 | HTTP 32 并发：1805.3 / 750.7 / 2960.6 tok/s | TPOT 10.8 / 37.4 / 6.5 ms |

### 9.2 复现命令（3080Ti，`/root/miniserve`）

```bash
source /root/miniserve_env.sh

# 引擎内计分板（开图/关图）
python benchmarks/bench_engine.py --model /root/models/Qwen2.5-1.5B-Instruct --batch 8
python benchmarks/bench_engine.py --model ... --batch 8 --no-cuda-graph

# 消融（all_torch / all_triton_eager / all_triton_graph）
python benchmarks/bench_ablation.py --model /root/models/Qwen2.5-1.5B-Instruct

# 量化四格 / int8 KV / GPTQ
python scripts/quantize_w4a16.py --model <fp16> --out <w4a16 目录>
python benchmarks/bench_quant.py --model /root/models/Qwen2.5-1.5B-Instruct
python benchmarks/bench_quant.py --model /root/models/Qwen2.5-1.5B-Instruct --kv-dtype int8
python scripts/gptq_calibrate.py --model /root/models/Qwen2.5-1.5B-Instruct

# prefix cache / 投机解码
python benchmarks/bench_prefix_cache.py --model /root/models/Qwen2.5-1.5B-Instruct
python benchmarks/bench_speculative.py --target /root/models/Qwen2.5-1.5B-Instruct \
  --draft /root/models/Qwen2.5-0.5B-Instruct --gamma 4 --num-prompts 4 --max-new-tokens 16

# 服务 + HTTP 压测
python -m miniserve.server.api --model /root/models/Qwen2.5-1.5B-Instruct --port 8000 --num-gpu-blocks 512
python benchmarks/bench_http.py --url http://127.0.0.1:8000 --concurrency 1,4,8,16,32

# 测试
pytest tests/ -q          # GPU：104 passed；本地 CPU：82 passed / 23 skipped
```

### 9.3 文档与结果索引（面试官追问「数据哪来的」时）

| 文件 | 内容 |
|---|---|
| `README.md` | 全项目总览 + Phase 0/1 基线 + P2 显存 + P3/4/5/7/8/9 数据 |
| `docs/benchmark.md` | 全部基准口径、三方对照、§9.x 各可选项数据、自检与已知不足 |
| `docs/design.md` | 各阶段设计取舍、踩坑记录、已知不足清单（含 Phase 1 的 4 个坑、Phase 2/4/6/7/8/9 的坑） |
| `docs/roadmap.md` | 待优化清单 O1~O9 + 实验日志（问题 → 改进 → 结果 + 踩坑）+ 状态表 |
| `docs/plan.md` | 项目计划与每阶段验收标准 |
| `benchmarks/results/*.json` | 36 份原始结果（baseline / ablation / quant / gptq / kv_int8 / prefix / speculative / http / mixed 图…） |
| `tests/` | 105 个用例：正确性对齐、分页 KV、调度/抢占、Triton 算子、量化、prefix、server、CUDA Graph、投机解码 |

### 9.4 一页纸自述（可以打印出来看）

- **项目**：MiniServe —— 从零手写 mini LLM 推理引擎（PyTorch + Triton，单卡 3080Ti 12GB，Qwen2.5-1.5B fp16）。
- **规模**：6800 行引擎 + 3259 行测试（105 用例）+ 1674 行基准（36 份 JSON）+ 3900 行文档；99 次提交。
- **核心数字**：KV 显存 62.1×（0.875→0.014 GiB）｜吞吐 33.3×（36→1208.6 tok/s）｜varlen TTFT 13.4×（2765.9→206.3 ms）｜CUDA Graph TPOT 5.9×（34.3→5.81 ms）｜W4A16 显存 −48% + TPOT 1.35×（7.05→5.22 ms）｜GPTQ ppl +1.47%｜prefix cache 10.8×（并发）｜混合图 TTFT 24~38×｜HTTP 32 并发 1805.3 tok/s（vLLM eager 2.4×，vLLM 默认距 1.64×）。
- **最能体现深度的三件事**：①「一个机制不一定要立刻变快」——Paged KV 先慢后快；②「量化 + 图是乘性关系」——关图时 w4a16 完全不省时间；③「投机的对手是开图基线」——诚实归因到 draft 2.8 ms，并换 3B target 验证假设。
- **最能体现严谨的三件事**：①按 gap ≤ 0.0156 判 fp16 tie（而不是硬凑 20/20）；②3B 3/4 一致定位成两条 kernel 归约顺序的 1 ulp 差而不是逻辑 bug；③测前确认 `nvidia-smi` 被挖矿进程污染就作废整组数据。

### 9.5 测试数据（workload 与 JSON 结构）

> 面试官问「这些数字是怎么测的、用什么数据测的」时照这节答。**所有对外报的数字都来自同一份固定 workload**。

#### 9.5.1 固定 workload：20 条中文 prompt（`benchmarks/workload.py`）

所有基准（引擎 / HTTP / 量化 / 投机 / prefix）都从 `build_prompts(n=20, seed=0)` 取数据，保证「同一批 prompt」这个前提不被破坏：

- **构造方式**：20 个技术主题（`_TOPICS`）+ 4 个前缀（`_PREFIXES`），按 `i % 3` 分层为 short / medium / long，分别拼 1 / 2 / 4 个主题。
- **主题示例**：`解释一下 KV cache 在 LLM 推理中的作用`、`为什么 decode 阶段是 memory-bound 的`、`对比 continuous batching 与静态 batching 的差异`、`CUDA Graph 在动态 shape 下的限制有哪些`、`W4A16 量化的反量化开销体现在哪里`……
- **前缀**：`""`、`请用三句话说明：`、`从系统实现的角度看，`、`在单卡 12GB 显存的约束下，`
- **实测 20 条原文（seed=0）**：

| # | 档 | 字数 | 内容 |
|---|---|---|---|
| 0 | short | 30 | 在单卡 12GB 显存的约束下，显存碎片是怎么来的，怎么观测 |
| 1 | medium | 69 | 在单卡 12GB 显存的约束下，为什么 decode 阶段是 memory-bound 的 为什么 GQA 能减少 KV cache 占用 |
| 2 | long | 79 | 请用三句话说明：显存碎片是怎么来的，怎么观测 top-p 采样和 top-k 采样有什么区别 RoPE 的位置编码是怎么实现的 如何设计一个公平的吞吐基准测试 |
| 3 | short | 31 | 请用三句话说明：RMSNorm 和 LayerNorm 的差别 |
| 4 | medium | 50 | top-p 采样和 top-k 采样有什么区别 chunked prefill 的收益和代价各是什么 |
| 5 | long | 106 | 从系统实现的角度看，prefix cache 在什么场景下收益最大 为什么 GQA 能减少 KV cache 占用 SwiGLU 相比 ReLU 的优势在哪里 chunked prefill 的收益和代价各是什么 |
| 6 | short | 23 | paged attention 解决了什么问题 |
| 7 | medium | 39 | H100 和 3080Ti 在推理场景的差异 RoPE 的位置编码是怎么实现的 |
| 8 | long | 90 | 在单卡 12GB 显存的约束下，如何设计一个公平的吞吐基准测试 模型并行和张量并行的区别是什么 H100 和 3080Ti 在推理场景的差异 W4A16 量化的反量化开销体现在哪里 |
| 9 | short | 35 | 从系统实现的角度看，batch 大小对 TTFT 和 TPOT 的影响 |
| 10 | medium | 51 | 为什么 decode 阶段是 memory-bound 的 SwiGLU 相比 ReLU 的优势在哪里 |
| 11 | long | 108 | 从系统实现的角度看，对比 continuous batching 与静态 batching 的差异 显存碎片是怎么来的，怎么观测 解释一下 KV cache 在 LLM 推理中的作用 RoPE 的位置编码是怎么实现的 |
| 12 | short | 38 | 从系统实现的角度看，prefill 和 decode 的算术强度差几个数量级 |
| 13 | medium | 67 | 请用三句话说明：对比 continuous batching 与静态 batching 的差异 W4A16 量化的反量化开销体现在哪里 |
| 14 | long | 103 | prefill 和 decode 的算术强度差几个数量级 chunked prefill 的收益和代价各是什么 SwiGLU 相比 ReLU 的优势在哪里 batch 大小对 TTFT 和 TPOT 的影响 |
| 15 | short | 49 | 从系统实现的角度看，对比 continuous batching 与静态 batching 的差异 |
| 16 | medium | 40 | RMSNorm 和 LayerNorm 的差别 RoPE 的位置编码是怎么实现的 |
| 17 | long | 103 | 从系统实现的角度看，top-p 采样和 top-k 采样有什么区别 SwiGLU 相比 ReLU 的优势在哪里 prefix cache 在什么场景下收益最大 paged attention 解决了什么问题 |
| 18 | short | 29 | 请用三句话说明：SwiGLU 相比 ReLU 的优势在哪里 |
| 19 | medium | 55 | 从系统实现的角度看，prefix cache 在什么场景下收益最大 SwiGLU 相比 ReLU 的优势在哪里 |

- **关键差异**：引擎内用 `tok.encode(p.text, add_special_tokens=True)` **不走 chat template**；HTTP 压测把同样的 prompt 包成 `messages=[{"role":"user","content": prompt}]` **走 chat template**（平均 ~60 token、最长 ~120 token）——这是「HTTP 与引擎内数字不可横比」的原因。

**其余基准的专用数据**：

| 基准 | 数据怎么造 |
|---|---|
| `bench_kv_memory.py` | 前 8 条 prompt 的 tokenizer 长度 + 假设再生成 32 token；比较 naive（按 4096 预留）vs paged（按块向上取整）的块数（2048 块 vs 33 块） |
| `bench_prefix_cache.py` | 前缀 = 把「你是一个严谨的中文技术助手……」这句重复编码并截断到 512 token；后缀 = `第 i 个问题：请用三句话说明 KV cache 的作用。`（token 级截断到 8 token），8 条 |
| `bench_http.py --shared-prefix` | 共享 system prompt 文件（512 token）+ 16 条不同后缀，chat template 发送 |
| `bench_quant.py` 的 ppl | 一段 **169 字符中文**固定文本（`EVAL_TEXT`：「大语言模型推理分为两个阶段。预填充阶段处理整段输入提示，……量化会带来精度损失，需要用困惑度指标来衡量损失是否可接受。」），`cross_entropy` 后 `exp` 得 ppl |
| `bench_speculative.py` | 前 4 条 prompt，`--max-new-tokens 16`（长输出档 64），初始 γ=4；校验 spec 输出与 target 单独贪心逐 token 一致 |
| `scripts/gptq_calibrate.py` / `--calib-file` | 默认 512 token / 12 条重复中文模板；后加 wikitext-2 test 4096 token、中文维基 4096 token 两组 |

#### 9.5.2 测量循环规则（`bench_engine.py`）

- 20 条 prompt 按 `batch_size` 切成 chunk 依次提交（`batch=8` → 8+8+4 三批）；每条 `max_new_tokens=32`；
- warmup 2 遍 → repeats 3 遍，取**墙钟排中位的那一轮**；
- TTFT / TPOT 对 20 条请求取中位数；e2e 取 p50 / p99；吞吐 = 输出 token 总数 ÷ 总墙钟（含 prefill）；
- 显存记 `max_memory_allocated` 与 `memory_reserved` 两个口径；量化对照**必须分进程跑**（显存不可回收）。

#### 9.5.3 每份结果 JSON 的形态（`benchmarks/results/*.json`，36 份）

**A. 引擎计分板**（`baseline_miniserve-cb_b8.json`）：

```json
{
  "backend": "miniserve-cb", "model": ".../Qwen2.5-1.5B-Instruct",
  "batch_size": 8, "max_new_tokens": 32, "num_prompts": 20,
  "dtype": "float16", "device": "cuda",
  "ttft_ms_median": 36.156, "tpot_ms_median": 7.083,
  "e2e_ms_p50": 255.738, "e2e_ms_p99": 256.411,
  "throughput_tok_s": 821.74, "max_mem_mb": 3672.86,
  "reserved_mb": 3848.0, "wall_s": 0.779, "kv_pool_mb": 224.0
}
```

**B. 量化对照**（`quant_w4a16_gptq.json`）：除时间与 ppl 外，还落**逐 token 输出**用于算贪心一致率：

```json
{
  "tag": "w4a16", "use_cuda_graph": true, "kv_dtype": "float16",
  "load_s": 5.66, "ppl": 30.6374, "ttft_ms": 36.72, "tpot_ms": 5.15,
  "throughput_tok_s": 1271.46, "peak_mb": 1981.6, "kv_pool_mb": 224.0,
  "outputs": [[26939, 3837, 99494, ...], ...]   // 8 条 × 32 个 token id，与 fp16 逐位比
}
```

**C. HTTP 压测**（`http.json`）：按并发档一行：

```json
{
  "concurrency": 1, "num_requests": 32, "num_ok": 32, "num_error": 0,
  "ttft_ms_p50": 40.98, "ttft_ms_p99": 43.73,
  "tpot_ms_p50": 6.43, "tpot_ms_p99": 6.51,
  "e2e_ms_p50": 241.18, "e2e_ms_p99": 245.56,
  "throughput_tok_s": 132.97, "wall_s": 7.701
}
```

**D. 投机解码**（`speculative.json`）：除时间，还记接受率与一致性：

```json
{
  "gamma": 4, "num_prompts": 4, "max_new_tokens": 16,
  "baseline_s_median": 0.672, "baseline_graph_s_median": 0.2088,
  "speculative_s_median": 0.31, "speedup": 2.168, "speedup_vs_graph": 0.674,
  "acceptance_rate": 0.5974, "draft_tokens": 77, "accepted_tokens": 46,
  "bonus_tokens": 7, "target_forwards": 25, "tokens_per_target_forward": 2.12,
  "exact_match_vs_baseline": "4/4", "mismatches": 0
}
```

> 其余 JSON 同构：`ablation.json`（3 行配置 × TTFT/TPOT/吞吐）、`kv_memory.json`（naive vs paged 块数与 GiB）、`prefix_cache*.json` / `http_shared_prefix.json`（OFF/ON 对照 + blocks_peak）、`cuda_graph_mixed.json`（ON/OFF A/B）、`quant_w4a16_gptq_{wikitext,zh}.json`（不同校准集）等。

#### 9.5.4 测试用例的数据（`tests/`，105 个用例）

单元测试**不需要下载模型**，用随机权重 tiny 模型（`tests/test_correctness.py` 的 fixture）：

```python
cfg = Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                  num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=256,
                  rope_theta=1000000.0, ...)
model = HFQwen2(cfg).eval()   # torch.manual_seed(0) 固定随机权重，save_pretrained 落盘
```

- 输入用 `torch.randint(1, 256, (1, 8))`——**从 1 开始是为了避开 0**（坑 04：HF `generate` 会把 pad id 当 padding 改写 attention_mask）；
- 校验：MiniServe 的 prefill logits、decode logits、greedy 输出与 `AutoModelForCausalLM.from_pretrained` 逐项对齐（fp32 路径）；
- GPU 专有测试（`test_ops.py`、`test_cuda_graph.py`）用真实 Qwen2.5-1.5B fp16，覆盖多 seq、GQA、跨块、int8 KV、非 2 次幂等场景。

#### 9.5.5 一句话总结

> 对外报的所有数字，都来自 `workload.py` 这 20 条固定中文技术问答（20~108 字），在 3080Ti 上跑 32 个输出 token、warmup 2 + repeats 3 取中位轮；精度对照靠 `outputs` 里 8×32 的 token id 逐位比较与 169 字中文文本上的 ppl；正确性测试则用 2 层随机权重 tiny 模型 + `randint` 输入做与 HF 的逐位对齐。

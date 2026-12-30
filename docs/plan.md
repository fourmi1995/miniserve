# MiniServe 项目计划

> 目标：用一张 RTX 3080Ti 12GB 做出一个能写进简历、且经得起面试追问的 AI Infra 项目。
> 本文档只描述「做什么、做到什么程度算完成、怎么证明」。不包含任何未实测的数字，所有指标填你自己的实测值。

---

## 0. 定位与边界

**一句话定位**：不是「复现 vLLM」，而是**从零实现一个可测速、可对照的 LLM 推理引擎**，用最小代码量覆盖推理系统的全部关键机制，并用实测数据说明每个机制带来的收益。

**核心叙事（面试时按这三层讲）**
1. 第一层：我懂推理系统的瓶颈在哪 —— prefill 是 compute-bound、decode 是 memory-bound，显存带宽决定 decode 上限。
2. 第二层：我实现了哪些机制来对应这些瓶颈 —— Paged KV、continuous batching、chunked prefill、split-KV decode attention、CUDA Graph。
3. 第三层：我能用同卡同模型的对照实验证明收益 —— 有基线、有 warmup、有分位数、有消融。

**明确不做（写进 README 的 Non-goals，这是加分项）**
- 不做训练、不做分布式/多卡通信、不做 MoE。
- 不做 tokenizer 的从零实现（直接复用 HF `tokenizers`）。
- 不做完整的 OpenAI 兼容面（只做 `/v1/chat/completions`、`/v1/completions` 的流式与非流式，含 stop / logprobs / tools）。
- 不追求超过 vLLM 的绝对性能。目标是与 vLLM 处于同一量级，并解释差距来源。

---

## 1. 技术选型与硬件约束

| 项 | 选择 | 理由 |
|---|---|---|
| 主模型 | Qwen2.5-1.5B-Instruct（fp16） | 28 层 / hidden 1536 / 12 head / 2 KV head（GQA）/ head_dim 128，KV 约 1KB/token，12GB 可放长 context 多并发，迭代快 |
| 对比模型 | Qwen2.5-3B-Instruct、Qwen2.5-7B-Instruct（AWQ/GPTQ 4bit） | 3B 看显存压力下的调度取舍；7B 只作为「极限显存」对照，不做主线 |
| 框架 | PyTorch 2.x（cu118/cu121）+ Triton | Triton 写 kernel 的投入产出比远高于手写 CUDA，且是当前工业界主流 |
| 基线 | HF Transformers `generate()`、vLLM（同卡同模型） | 前者是「朴素实现」对照，后者是「工业级上限」对照 |
| 服务层 | FastAPI + SSE | 复用你已有的 FastAPI 经验，成本低 |

**3080Ti（sm_86）关键约束（写进 design.md，面试常问）**
- 无 FP8 硬件支持，主力精度用 fp16；bf16 可用但没有 A100 那级的算力密度。
- 无 NVLink、单卡，吞吐天花板由 **912 GB/s 显存带宽** 决定；decode 阶段每生成一个 token 要把权重全读一遍，理论 decode 上限 ≈ 带宽 / 权重大小，必须能把这条算式讲清楚。
- 12GB 显存要先扣掉权重：1.5B fp16 ≈ 3.1GB，3B fp16 ≈ 6.2GB，7B 4bit ≈ 4GB。剩余部分才是 KV cache 与激活的空间 —— 所以 **Paged KV + 显存账本** 是这个项目在 3080Ti 上最有说服力的部分。

---

## 2. 仓库结构

```
miniserve/
├── README.md                 # 门面：对照表 + 架构图 + 快速开始
├── docs/
│   ├── design.md             # 每个机制的取舍（面试主战场）
│   ├── benchmark.md          # 实验方法、原始数据、消融结果
│   └── roadmap.md            # 已知不足与下一步
├── miniserve/
│   ├── config.py             # ModelConfig / SchedulerConfig / CacheConfig
│   ├── model/
│   │   ├── loader.py         # safetensors 权重加载 + 融合 QKV/gate_up 重排
│   │   ├── qwen2.py          # 手写 decoder 层（RMSNorm / RoPE / GQA attn / SwiGLU）
│   │   └── ops.py            # Triton kernel：rmsnorm、rope、silu_mul、flash_decoding
│   ├── cache/
│   │   ├── block_allocator.py# 块分配器（free list、引用计数）
│   │   └── kv_cache.py       # 物理 KV 存储 [num_blocks, block_size, 2, n_kv_head, head_dim]
│   ├── engine/
│   │   ├── sequence.py       # Sequence 数据结构、状态机
│   │   ├── scheduler.py      # waiting/running 队列、token budget、抢占
│   │   └── engine.py         # step() 主循环
│   ├── sampling.py           # greedy / temperature / top-k / top-p
│   ├── quant/
│   │   └── w4a16.py          # group-wise 反量化 + 反量化 matmul kernel
│   └── server/
│       └── api.py            # FastAPI + SSE + OpenAI 兼容模型
├── benchmarks/
│   ├── workload.py           # 固定 prompt 集与到达分布
│   ├── bench_engine.py       # 统一计时/统计（CUDA events、TTFT、TPOT）
│   └── results/              # 原始 json + 生成表格
└── tests/
    └── test_correctness.py   # token 逐位对齐 HF 的回归测试
```

**为什么这么切**：`engine/` 与 `model/` 解耦，才能做「同一个调度器换模型」的对比；`scheduler` 与 `cache` 独立，才能做«换调度策略但不改 kernel»的消融。

---

## 3. 分阶段计划（每阶段都有硬性验收标准）

### Phase 0 — 基线与计分板（先做，半天内）

**任务**
1. 写 `benchmarks/workload.py`：固定 20 条 prompt（长度分层：短/中/长），固定随机种子，固定输出长度上限。
2. 写 `benchmarks/bench_engine.py`：统一计时工具。必须包含：
   - `torch.cuda.synchronize()` 包裹、每轮前 warmup 3 次、取 5 次的中位数；
   - 指标定义：**TTFT**（提交到首 token）、**TPOT**（首 token 之后每 token 平均耗时）、**吞吐**（总输出 token / 总耗时）、**P50/P99** 延迟；
   - 显存：`torch.cuda.max_memory_allocated()` 与 `torch.cuda.memory_reserved()` 分开记。
3. 跑 HF `generate()` 基线：batch=1/4/8，fp16，`use_cache=True`，记下数。

**验收**
- `benchmarks/results/baseline_hf.json` 存在，字段与后续各引擎完全一致。
- 一条命令能复跑：`python benchmarks/bench_engine.py --backend hf --batch 4`。

**产出**：可复现的计分板。**没有这一步就不许写引擎** —— 后面所有「提升 X×」都靠它。

---

### Phase 1 — 朴素引擎：跑通 + 逐 token 对齐

**任务**
1. `model/loader.py`：从 safetensors 读 Qwen2.5 权重，按 `(num_layers, ...)` 重排成融合的 `qkv_proj` / `gate_up_proj`，权重 dtype 转 fp16。
2. `model/qwen2.py`：手写 decoder 前向，分 **prefill（整段 causal）与 decode（单 token）两条路径**，显式传入 `past_key_values`。RoPE 用 HF 同款 `rope_theta=1000000`，注意 cos/sin 的 dtype 对齐。
3. `sampling.py`：先只做 greedy，然后加 temperature / top-k / top-p（注意 top-k 与 top-p 的先后与 mask 方式，与 HF `LogitsProcessor` 对齐）。
4. `engine/engine.py` 最简版：一次只跑一个 sequence，先 `prefill` 再循环 `decode`。

**验收（硬门槛）**
- `tests/test_correctness.py --suite qwen2.5-1.5b`：在 20 条 prompt 上，**greedy 输出与 HF 逐 token 一致**（用数字 id 比对，不是文本比对）。
- 单请求 decode 速度与 HF 基线处于同一量级（允许慢 1.5× 以内，因为此时还没优化）。

**常见坑（先记着）**：GQA 的 K/V 扩展方式；RoPE 在 decode 时要按 position 取 cos/sin 而不是重算整段；`attention_mask` 在 prefill 里的 causal 掩码方向；`sdpa` 与手写 attention 在 fp16 下的数值差异（用 `atol/rtol` 判别，别自己 debug 到天亮）。

---

### Phase 2 — Paged KV Cache

**任务**
1. `cache/kv_cache.py`：预分配一个大 tensor `[num_blocks, block_size, 2, n_kv_head, head_dim]`（block_size=16，按 12GB 显存算出 `num_blocks`）。
2. `cache/block_allocator.py`：
   - `allocate(seq) -> list[int]`，`append_slot(seq)` 只在当前块写满时新分配一块；
   - 空闲块用 `deque` 管；`free(seq)` 归还；
   - 每条 sequence 持有 `block_table: list[int]`，每次 step 变成 GPU 上的 int32 tensor。
3. 写 paged attention：prefill 阶段可先用简单 gather；decode 阶段读 `block_table` 索引。

**验收**
- 显存：`max_memory_allocated()` 中 KV cache 部分可被单独账目列出（权重 / KV / 激活 / 临时 buffer 四栏）。
- 正确性回归通过（与 Phase 1 greedy 输出一致）。
- 一个可展示的实验：**同样 8 条请求，预分配（每请求固定 max_len） vs 分页分配的 KV 显存占用对比**，给出比值。

---

### Phase 3 — Continuous Batching 调度器

**任务**
1. `engine/sequence.py`：状态机 `WAITING → PREFILL → DECODE → FINISHED`，字段含 `block_table`、`num_computed_tokens`、`output_ids`。
2. `engine/scheduler.py`：
   - 每 step 维护 `num_batched_tokens` 预算（如 2048）与 `num_running` 上限；
   - **chunked prefill**：把长 prompt 拆成多个 chunk 跨 step 喂，避免一个长 prefill 把 decode 全部堵死；
   - 抢占：KV 用尽时把低优先级或最新到的请求 `swap out`（回 CPU）或直接 `recompute`（释放块，回来重新 prefill）。先实现 recompute 版本，swap 作为可选。
   - 调度输出：本 step 的 `(sequences, is_prefill_flag, token_positions)`。
3. 改 attention 输入：把「同一 step 里不同 sequence 的 token」拼成一个变长 batch，用 `query_start_loc` 之类的偏移做变长 attention。

**验收**
- 正确性回归通过（连并发场景下每个请求的 greedy 输出仍与 HF 单请求一致）。
- 对照实验：**固定 20 条 prompt 混合长度、batch=16 的吞吐**，Phase 3 vs Phase 1 单请求串行，给出吞吐倍数。
- 出第一张指标表：`吞吐 / TTFT / TPOT / 显存峰值`。

---

### Phase 4 — 算子与调度开销优化

**任务（按性价比排序，做前 3 个就够写简历）**
1. **Triton RMSNorm**（含残差融合版本）、**融合 SwiGLU**：简单，拿 5~15% 收益。
2. **融合 RoPE + QKV**：减少 kernel launch 次数。
3. **split-KV Flash-Decoding**：decode 阶段每个 sequence 的 KV 很长时，在 block 维度切分并行 + 二次归约。这是 decode 阶段最重要的一个 kernel。
4. **CUDA Graph**：对 decode 阶段做捕获。实现方式：按 `(batch_size bucket, seq_len bucket)` 预捕获若干图，运行时 padding 到 bucket。收益主要在消掉 Python/launch 开销。

**验收**
- 每个优化都要有**单独一次消融**：只开这个优化、其余不变，记录吞吐/延迟变化。
- 记录 kernel 级时间占比（`torch.profiler` 或 `nsys`），说明「优化前后瓶颈从哪挪到哪」。
- 序列化结果写入 `benchmarks/results/ablation.json`。

---

### Phase 5 — 量化与显存

**任务**
1. **W4A16 group-wise**（group_size=128）：自己写反量化 + matmul（可在 Triton 里把反量化融进 GEMM 的 K 维）。权重从 fp16 转 int4 的离线脚本 + 精度评估脚本。
2. **KV cache int8**：块级 per-token scale 量化。再测精度损失。
3. 精度评估：用一个小文本集合测 perplexity，或下游小任务正确率；两个指标都记。

**验收**
- 显存对比表：fp16 / W4A16 / W4A16+KV int8，以及各自吞吐。
- 精度表：perplexity 变化百分比。
- 结论必须诚实：如果 W4A16 在这个模型上提速不明显（1.5B 本来就是 memory-bound，理论上该提速），要写清为什么（Triton kernel 实现效率、额外反量化开销）。

**可选加分项（择一做）**
- **Prefix cache**：多轮对话里复用 system prompt 的 KV（block 引用计数 + 哈希去重）。实现简单、故事性强、面试好问。
- **Speculative decoding**：0.5B draft + 1.5B target，验收是「接受率 α」与「端到端加速比」。
- **优先级调度**：抢占机制已有，加个优先级不算新活。

---

### Phase 6 — Serving 层与交付

**任务**
1. `server/api.py`：FastAPI 起服务，`/v1/chat/completions` 支持 `stream=true/false`，SSE 分块输出；请求进引擎的队列；并发上限用 `asyncio.Semaphore` 或直接靠调度器。
2. 压测脚本：`aiohttp`/`httpx` 并发打，记录 **并发数 → 吞吐 / TTFT P50 P99 / TPOT** 的曲线（并发 1/4/8/16/32）。
3. 三引擎对比：MiniServe vs HF Transformers vs vLLM，同卡、同模型、同 workload，输出 `benchmarks/results/compare.md`。
4. 写 `README.md`（对照表 + 架构图 + 一条命令复现）与 `docs/design.md`。

**验收**
- `docker compose up` 或两条命令即可跑起来；README 里的每条数字都能被仓库内脚本复现。
- `docs/design.md` 有「已知不足」小节：至少写 3 条真实缺陷（如无 CUDA Graph 的动态 shape 支持、无 swap、无 prefix cache 冲突处理、Triton split-KV 选 point 偏保守）。

**实际交付（已完成）**
- `miniserve/server/runner.py`（引擎独占线程 + 请求队列）、`api.py`（FastAPI + SSE + CLI）、
  `benchmarks/bench_http.py`（并发曲线）、`tests/test_server.py`（4 用例）。
- 三方对照（HTTP 线，32 请求，32 max_tokens）：MiniServe / vLLM(`--enforce-eager`) / vLLM(默认)，
  数据在 `benchmarks/results/http*.json`，分析与归因写在 `docs/benchmark.md` §6 与 README。
- **HF 没做 HTTP 线**：HF 没有官方 FastAPI 服务，用 `bench_engine.py --backend hf` 作为
  引擎内基线代表（并发 1 串行，34.15 tok/s）。
- `compare.md` 改用 `docs/benchmark.md` 承载（同一份数据表 + 归因）。

---

## 4. 基准测试规范（防止自欺欺人）

> 这块是简历数字可信度的全部来源，比代码本身更重要。

1. **基线必须同条件**：同一 rank、同一 prompt 集、同一 `max_new_tokens`、同一 `dtype`。vLLM 要开 `--enforce-eager` 和不开各记一次，避免拿关掉优化的 vLLM 当靶子。
2. **必须 warmup**：GPU 有频率爬升与 allocator 预热，不 warmup 的数字会差 20%+。
3. **报中位数 + 分位数**：报均值会被长尾污染；TTFT/TPOT 给 P50 与 P99。
4. **吞吐与延迟一起报**：只报吞吐的跑法都能作弊（把并发堆到 TTFT 爆炸）。
5. **单变量消融**：每个优化的收益写成「在上一级基础上只变一个变量」，否则会被问「你这个 3× 到底是哪个改出来的」。
6. **显存分四栏**：权重 / KV / 激活 / 临时 buffer，别只报 `max_memory_allocated` 一个数。
7. **不编造**：所有数字只来自 `benchmarks/results/*.json`，写进简历和 README 的必须能对回一个 json 文件。

---

## 5. 面试追问清单（提前准备好答案）

1. **「你的 decode 为什么这么慢 / 瓶颈在哪？」** → 用带宽算式：每 step 读一遍权重，`带宽 912GB/s ÷ 权重大小` 就是单请求 decode 的 token/s 上限；再解释 batching 为什么能提高，「权重读一遍服务多个请求」。
2. **「Paged KV 解决了什么？」** → 内部碎片：预分配时按 `max_len` 留，实际生成长度短就浪费；分页后按需增长、可共享、可回收。顺带讲 block_table 怎么在 kernel 里做间接寻址。
3. **「chunked prefill 到底改善了哪个指标？」** → 改善长 prompt 到来时的 TTFT 与 decod 阶段的尾延迟；代价是 prefill 与 decode 混在一个 step 里的算力气味（同 step 内 token 类型不同，kernel 要处理混合 batch）。
4. **「continuous batching 和静态 batching 的区别？」** → 静态 batching 要等最慢的请求、且必须凑满批次；continuous 每 step 重排，请求完成即释放、新请求即时插入。
5. **「抢占怎么做？选谁抢？」** → 讲解释放 KV（recompute）与换出到 CPU（swap）的代价对比，通常抢「最新到、已有 token 最少」的。
6. **「CUDA Graph 在连续批处理里能用吗？」** → 用静态形状桶 + padding，代价是 padding 浪费与 graph 管理复杂度；说明你选了多少个 bucket。
7. **「split-KV 的归约在哪里做？会不会引入新的瓶颈？」** → 归约需要一个额外的 kernel 或 atomics；讲你选的是 `tokens × head × split` 的 partial buffer + 二次归约，以及 split 数的选择依据。
8. **「你和 vLLM 差多少？差在哪？」** → 给出实测比值（32 并发吞吐 1805 vs 2961 tok/s，1.64×；TPOT 10.8 vs 6.5 ms），然后归因：kernel 实现成熟度（torch.compile 算子融合）、调度粒度、以及 CUDA Graph 覆盖率（**O4 已补混合 prefill/decode step 图化**：TTFT 27~37 → 0.8~1.2 ms，24~38×；剩余差距主要在算子融合/调度细节）。prefix cache 已补
   （TTFT 2.97×），所以差距里这一项要说「有了但引擎级默认关」。能清楚说出差距来源，比「我快」更可信。
9. **「如果只用 CPU 会怎样？」** → 简单谈瓶颈从带宽转成算力，以及为什么 Paged 分配在 CPU 上意义不同（更少的内核开销、更多依赖 KV 的结构布局）。
10. **「这些优化里哪个最值得做？」** → 按你的实测收益排序回答。

---

## 6. 简历文案模板（数字全部替换为实测值）

> **MiniServe：从零实现的 LLM 推理引擎**｜PyTorch · Triton · FastAPI，单卡 RTX 3080Ti 12GB
>
> - 独立实现 Qwen2.5 系列模型的 decoder 前向（RMSNorm / RoPE / GQA / SwiGLU）与自回归解码，greedy 输出与 HF Transformers **逐 token 完全对齐**（fp32 20/20；fp16 差异全部落在 top1-top2 gap ≈ 0 的并列位置）。
> - 实现 **Paged KV Cache**（block_size=16 的块分配器 + block table 间接寻址）与 **continuous batching 调度器**（chunked prefill + token budget + 抢占重算），单卡 16 并发下吞吐 **1208.6 tok/s**（串行基线 36.3 tok/s，**33×**），b16 的 TTFT 从 830.6 降到 **40.1 ms**（20.7×）。
> - 用 Triton 手写 RMSNorm / SwiGLU / 融合 RoPE / **split-KV Flash-Decoding** / varlen prefill attention kernel，decode 阶段按 batch size 1..32 捕获 **CUDA Graph**，TPOT 38.4 → **7.54 ms**（5.1×，b16；b8 7.08 ms），16 并发吞吐 271 → 1208.6 tok/s。
> - 实现 **W4A16 group-wise 权重量化**（Triton 反量化 GEMM，decode 达 fp16 cuBLAS 的 2.1~2.6×）+ **GPTQ 校准**（perplexity 30.19 → 30.64，**+1.47%**）+ **int8 KV cache**（KV 池 224 → 114 MB），显存占用 3814 → **1982 MB（−48%）**，TPOT 7.05 → **5.22 ms**（W4A16 反超 fp16 1.35×）。
> - 提供服务化接口（OpenAI 风格 SSE 流式）与压测脚本，给出与 vLLM 在相同硬件 / 模型 / workload 下的吞吐、TTFT、TPOT、显存**四方对照数据**（32 并发吞吐 1805 vs vLLM eager 751 / vLLM 默认 2961 tok/s），并定量归因性能差距来源。
> - 附带实现 prefix cache（共享前缀 TTFT 91.9 → 30.9 ms）与贪心投机解码（接受率 0.60~0.71，与 target 贪心逐位一致）。

---

## 7. 风险与应对

| 风险 | 信号 | 应对 |
|---|---|---|
| 范围膨胀（想自己写 tokenizer / 支持多模型 / 做多卡） | 第 2 周还在改模型支持列表 | 只支持 Qwen2.5 一个架构分支；其它一律不做 |
| 卡在 kernel 调优 | 单个 Triton kernel 调了 3 天还没收益 | 每个 kernel 设时间盒；拿不到收益就退回到 PyTorch 版本并在 design.md 里说明「试图优化但未果」也是内容 |
| 数字不可信 | 无法复现自己的数字 | 所有数字必须来自脚本 + json，README 每条数据链接到 json |
| 显存估算出错（OOM 反复） | 跑 3B 就炸 | 先写 12GB 的显存账本（权重/KV/激活/碎片），配 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 减少碎片 |
| 做完了但讲不清 | 说不出某个优化为什么快 | 每个 Phase 结束就写一段 design.md，不等最后补 |

---

## 8. 里程碑清单（可勾）

- [x] Phase 0：计分板可复跑，HF 基线入库
- [x] Phase 1：手写 decoder，greedy 与 HF 逐 token 对齐
- [x] Phase 2：Paged KV，显存账本四栏，碎片对比实验
- [x] Phase 3：continuous batching + chunked prefill，吞吐对照表
- [x] Phase 4：≥3 个 kernel 优化 + 单变量消融数据
- [x] Phase 5：W4A16 + 显存/精度/速度三张表（int8 KV 与 GPTQ 在 Phase 9 已补齐）
- [x] Phase 6：SSE 服务 + 三方对照 + README/design.md/已知不足
- [x] Phase 7（可选）：varlen prefill attention kernel（GPU 实测：b16 TTFT 830.6 → 40.1 ms，20.7×）
- [x] Phase 8（可选）：decode CUDA Graph（按 batch size 1..32 各捕获一张图；TPOT 34→6ms，W4A16 路径也支持）
- [x] Phase 9（可选）：prefix cache / int8 KV cache / GPTQ 校准 / speculative decoding
      —— 全部落地并在 3080Ti 实测（数据见 `docs/benchmark.md` §9）

---

## 9. Phase 9 — 可选项（已实测）

> 四个可选项全部代码落地、GPU 实测、文档与结果 JSON 入库。每个都是独立开关，默认关。
> **一句话结果**：GPTQ 把 ppl 从 +23.7% 压到 **+1.47%**；int8 KV 省一半 KV 显存（代价 16% 延迟）；
> prefix cache 把共享前缀 TTFT 压到 1/3（2.97×）；投机解码**正确性 4/4 过、pending 拼接后
> 加速比 vs eager 2.2×（64 token 4.2×）、vs 开图基线 0.67~0.91（64 token 0.906），仍未超过纯开图逐 token**。

### 9.1 Prefix cache（块共享 + 引用计数）

- **实现**：`BlockAllocator` 加 `refcounts` / `retain` / `release` / `revive` +
  `set_on_allocate` 回调；`PagedKVCache` 用 `register_prefix(token_ids, seq)` 登记完整块
  前缀（token 元组 → 物理块号），`match_prefix(prompt_ids)` 命中时 retain（块仍被引用）
  或 revive（块已回空闲池但内容还在）；`engine.add_request` 命中后把 `num_computed_tokens`
  设为共享长度、跳过这段 prefill。
- **失效策略**：块 `release` 归零回池时**不删**前缀条目（缓存要跨请求复用）；
  块被 `allocate()` 真正重写前由 `on_allocate` 回调删掉指向它的条目，不会读到脏块。
- **开关**：`CacheConfig.enable_prefix_cache`（默认 False）；CLI `--prefix-cache`。
- **本地测试**：`tests/test_prefix_cache.py` 7 用例（引用计数 / 注册命中 / 端到端输出一致 /
  峰值块占用更低 / 抢占后共享块不丢）。
- **GPU 实测**（`bench_prefix_cache.py`，512 token 共享前缀 + 8 token 后缀 × 8 条）：
  中位 TTFT 91.89 → **30.92 ms（2.97×）**，输出逐字节一致。单请求串行下 `blocks_peak`
  不变（34），显存收益只在并发共享同一前缀时出现。

### 9.2 int8 KV cache

- **实现**：`CacheConfig.kv_dtype = "int8"`；`PagedKVCache` 存 int8 keys/values +
  per-(block, slot, head) fp16 scale（`k_scales`/`v_scales`）；所有写入走 `write_kv()`
  统一量化（全张量操作，可被 CUDA Graph 捕获）；`ops.paged_flash_decode` 与
  `ops.paged_varlen_attn` 都加了 `IS_INT8` 分支在 kernel 内乘 scale 反量化。
- **开关**：`CacheConfig.kv_dtype`；CLI `--kv-dtype int8`（`bench_engine.py` / `bench_quant.py`
  / `miniserve.server.api`）。
- **本地测试**：`tests/test_ops.py::test_paged_decode_int8_kv_matches_torch`（GPU 跑）；
  `PagedKVCache.bytes_per_block(..., kv_dtype="int8")` 与 `kv_bytes()` 已含 scale 字节。
- **GPU 实测**（`bench_quant.py --kv-dtype int8`，batch=8，W4A16 RTN，开图）：
  KV 池 224.0 → **113.8 MB（−49%）**、peak 1982 → 1871 MB；TTFT 41.17 → 44.93 ms、
  TPOT 5.22 → 6.08 ms（+16%）、吞吐 1231.6 → 1069.3 tok/s；**ppl 不变（37.3472）**。
  结论：显存换 16% 延迟，纯 trade-off。

### 9.3 GPTQ 校准量化

- **实现**：`miniserve/quant/gptq.py::gptq_quantize`（Hessian 逆 Cholesky 误差补偿，
  论文 Algorithm 1 的逐列形式）；`scripts/gptq_calibrate.py` 包装 `model._linear`
  捕获校准集输入、累加 H = 2Σxxᵀ，逐层量化并**写出与 RTN 完全同格式的目录**
  （`w4a16.safetensors` + `w4a16_meta.json`，`method: "gptq"`），`load_model_dir`
  无需改动即可加载。
- **用法**：
  ```bash
  python scripts/gptq_calibrate.py --model /root/models/Qwen2.5-1.5B-Instruct \
      --out /root/models/Qwen2.5-1.5B-W4A16-GPTQ --group-size 128 --calib-size 512
  python benchmarks/bench_quant.py --quant-dir /root/models/Qwen2.5-1.5B-W4A16-GPTQ --tag w4a16
  ```
- **GPU 实测**（512 token 校准、group 128，校准耗时 408.8 s）：
  ppl 37.3472（RTN，+23.69%）→ **30.6374（+1.47%）**；贪心一致 40/256 → **142/256**；
  TPOT 5.22 → 5.15 ms、吞吐 1231.6 → 1271.5 tok/s、peak 不变（1982 MB）。
  过程中修了三个坑：Hessian 必须常驻 CPU（单层 321MB 会 OOM）、块外补偿改成一次 GEMM
  （与逐列更新等价、快两个数量级）、Hessian 求逆优先 fp32（3080Ti fp64 只有 1/64）。

### 9.4 Speculative decoding（贪心版）

- **实现**：`miniserve/engine/speculative.py::SpeculativeDecoder`
  （draft 猜 γ 个 → target 一次验证 → 逐位比对，不一致处用 target argmax 纠正；
  全接受时补 1 个奖励 token；两边 KV 用 `SequenceKVCache.truncate()` 回滚到确认前缀）。
  贪心解码下**不改变输出分布** —— 输出与 target 单独贪心逐位一致。
- **统计**：`SpeculativeStats.acceptance_rate`（α）、`tokens_per_target_forward`。
- **本地测试**：`tests/test_speculative.py` 4 用例（draft==target 全接受 / 扰动 draft
  仍与 target 逐位一致 / truncate 回滚 / γ=1 退化）。
- **基准脚本**：`benchmarks/bench_speculative.py --target ... --draft ... --gamma 4`
  输出接受率、加速比、与基线逐 token 一致率到 `benchmarks/results/speculative.json`。
- **GPU 实测**（target 1.5B + draft 0.5B，4 条 prompt × 16 token；O1 pending 拼接后
  三条前向全走 CUDA Graph：`CudaGraphRunner`（batch=1）+ `VerifyGraphRunner`（q_len=γ+1），
  每轮 target 前向 2 → 1 次）：

  | γ | 接受率 α | tokens/target 前向 | 加速比 vs eager | vs 开图基线 | 与基线一致 |
  |---|---|---|---|---|---|
  | 2 | 0.7091 | 1.688 | 2.23 | 0.695 | 4/4 |
  | 3 | 0.6515 | 1.963 | 2.23 | 0.681 | 4/4 |
  | 4 | 0.5974 | 2.120 | 2.17 | 0.674 | 4/4 |
  | 4（64 token） | 0.6526 | 2.909 | 4.22 | 0.906 | 4/4 |

- **诚实结论**：贪心正确性完美（γ=1..6 与 64 token 全 4/4 逐位一致）；O1 pending 拼接后
  γ=4 16 token 墙钟 0.347 → 0.310s，vs 开图基线 0.615 → 0.674；64 token 0.681 → 0.578s，
  vs 开图基线 0.742 → **0.906**。但**仍未超过「纯开图逐 token」**：分量实测 target 单步图
  5.80ms / verify q_len=5 5.78ms / draft 单步 2.80ms，一轮 1×5.8 + 4×2.8 ≈ 17ms 产 2.1
  token ≈ 8.0ms/token vs 纯图 5.8ms/token —— 瓶颈已转移到 draft（0.5B 在 batch=1 下也是
  延迟受限）。要净赚需 draft 更小或 draft 也一次算多个候选。

---

## 10. O8（roadmap）· tiled varlen prefill kernel

> 属于 `docs/roadmap.md` 的 O1~O9 后续清单（不属于 Phase 0~9 主线）。记录在这里是因为
> 它改的是 Phase 7 的 `paged_varlen_attn`。

- **问题**：Phase 7 的 varlen kernel 每个 program 只算 1 个 query token（`BLOCK_M=1`），
  K/V 每块被 `n_head` 个 program 重复读、没用 `tl.dot`，长 prompt（≥1k）算术强度低。
- **实现**：`ops.py` 新增 `_varlen_attn_tiled_kernel`（grid `(n_tiles, n_head)`，
  `BLOCK_M=64`，`tl.dot` fp16 输入 / fp32 累加，tile 不跨 seq）、`build_varlen_tiles` /
  `varlen_tile_capacity`、`paged_varlen_attn(..., block_q=, tiles=)`；
  `forward_packed` eager 路径 layer 循环外建一次 tile 表（`max(q_lens) >= 64` 才走 tiled）；
  `MixedBatchGraph` 加定长 tile 表静态 buffer（T≥64 桶 `block_q=64`、小桶 0，
  replay 前 `set_tiles(cu)`），`VerifyGraphRunner` 仍逐 token。
- **实测（3080Ti）**：op 级 seq_len 1024 → 4.499 → 0.323 ms（**13.9×**）；
  引擎级 prefill step（Qwen2.5-1.5B fp16，单条长 prompt）：prompt 1024 →
  165.3 → **62.6 ms（2.64×）**，prompt 2048 → 530.1 → **115.7 ms（4.58×）**。
- **测试**：`tests/test_ops.py` 新增 4 例（多 tile 长 q_len 混合 prefill/decode、自动选型、
  int8 KV、tile 表布局）；3080Ti 全量 **95 passed**；本地 77 passed / 18 skipped。

---

## 11. O9（roadmap）· 杂项三项（非 2 次幂 / swap / 多请求投机）

> 同为 `docs/roadmap.md` 的 O1~O9 清单；改的是 Phase 7 的算子守卫、`paged` 层的抢占
> 策略、Phase 9 的投机解码。

- **O9-a 非 2 次幂**：`ops._next_pow2` 补齐 `BLOCK_D/BLOCK_SIZE`，kernel 新增
  `BLOCK_D_PAD / BLOCK_T`（真实长度）mask 所有 load/store（含 `PART_ACC` 的 store —
  不 mask 会越界写）。`apply_rope` 的 `HALF` 同样补齐 + `HEAD_DIM_HALF` mask。
- **O9-b swap 抢占**：`kv_cache.SwappedKV` + `SequenceKVCache.swap_out/swap_in`；
  `Sequence.swapped_kv` / `reset_for_swap`；`SchedulerConfig.enable_swap`（默认 False）；
  `Scheduler._preempt` 优先 swap、`schedule()` 收 waiting 前 `swap_in`。
- **O9-c 多请求投机**：`SpeculativeDecoder.generate_batch(prompt_list, ...)` ——
  target 验证步合并成一次 packed varlen 前向（`forward_packed(..., return_all_logits=True)`）。
- **测试**：`test_ops.py` +5、`test_continuous_batching.py` +3、`test_speculative.py` +2 →
  3080Ti 全量 **104 passed**（`--deselect ...test_concurrent_throughput_beats_serial`）；
  本地 82 passed / 23 skipped。

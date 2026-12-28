# MiniServe

从零实现的迷你 LLM 推理引擎（PyTorch + Triton，单卡 RTX 3080Ti 12GB）。

不是「复现 vLLM」，而是用尽量小的代码量把推理引擎的关键机制讲清楚、跑起来、测出数据：
**手写 Qwen2 decoder → Paged KV Cache → continuous batching → Triton kernel → W4A16 量化 → FastAPI 服务**，
每一步都配一套与 HF Transformers / vLLM 同卡同模型的对照实验。

> 详细路线与每阶段的验收标准见 [docs/plan.md](docs/plan.md)，
> 各阶段的设计取舍与踩坑记录见 [docs/design.md](docs/design.md)，
> 基准测法与三方对照数据见 [docs/benchmark.md](docs/benchmark.md)。

## 当前状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| Phase 0 | 固定 prompt 集 + 统一计分板（TTFT / TPOT / 吞吐 / 显存） | 已完成（GPU 基线已采集） |
| Phase 1 | 手写 Qwen2 decoder + 最简串行引擎，greedy 逐 token 对齐 HF | 已完成（GPU 验证通过） |
| Phase 2 | Paged KV Cache（block allocator + 块表） | 已完成（GPU 验证 + 显存实验） |
| Phase 3 | continuous batching / chunked prefill / 抢占 | 已完成（GPU 验证 + 吞吐对照） |
| Phase 4 | Triton kernel：RMSNorm、融合 RoPE/SwiGLU、split-KV flash decoding | 已完成（GPU 验证 + 消融） |
| Phase 5 | W4A16 权重量化（+ int8 KV 规划中） | 已完成（GPU 验证 + 精度评估） |
| Phase 6 | FastAPI SSE 服务、HTTP 并发曲线、三方对照（MiniServe / HF / vLLM） | 已完成（服务 + 压测 + vLLM 对照） |

**已验证**（RTX 3080Ti，Qwen2.5-1.5B-Instruct，fp16）：

| 验证项 | 结果 |
|---|---|
| 1.5B fp16 prefill logits vs HF | top-5 完全一致，max diff 0.021 |
| 1.5B fp16 · 20 条 prompt · greedy 16 token | 17/20，3 个差异全部是 top1-top2 gap ≈ 0 的并列位置 |
| 0.5B fp32 · 20 条 prompt · greedy | 20/20 逐 token 完全一致 |
| CPU 小模型（2 层随机权重，fp32） | 4 个 pytest 用例全绿 |

> **fp16 并列位置的处理**：fp16 精度下约 1% 的解码位置 top1/top2 logit 完全相等，
> 此时 argmax 取谁都取决于 kernel 的归约顺序（HF 自己的 prefill 前向与 generate 也不一致）。
> 所以验收判据是「fp32 必须 20/20；fp16 的差异必须全部落在 gap ≤ 0.0156 的并列位置」。
> 详见 [docs/design.md](docs/design.md)。

## 基线数据（Phase 0）

环境：RTX 3080Ti 12GB（sm_86）、驱动 595.80、CUDA 13.2、torch 2.13.0+cu132、transformers 5.27.1。
模型 Qwen2.5-1.5B-Instruct fp16（3.31 GiB），20 条 prompt，max_new_tokens=32，warmup=2，repeats=3，
取中位数那一轮。原始 JSON 见 `benchmarks/results/`。

| backend | batch | TTFT (ms) | TPOT (ms) | e2e p50 (ms) | e2e p99 (ms) | 吞吐 (tok/s) | peak alloc (MB) | reserved (MB) |
|---|---|---|---|---|---|---|---|---|
| hf (sdpa) | 1 | 30.75 | 29.01 | 930.7 | 977.2 | 34.15 | 2974 | 3192 |
| miniserve（SimpleKVCache） | 1 | 29.99 | 27.25 | 878.5 | 916.8 | 36.26 | 3429 | 3594 |
| miniserve（PagedKVCache，512 块池） | 1 | 57.29 | 32.29 | 1064.4 | 1101.2 | 29.99 | 3646 | 3810 |

**怎么读这组数**：

- HF 与 Phase 1 同量级（MiniServe 略快 ~6%，属噪声级），说明 Phase 1 的「朴素实现」
  没有明显性能损失，后续所有优化都从这个基线出发。
- **TPOT ≈ 27 ms/token**。1.5B fp16 权重 3.3GB，理论下限 = 3.3GB / 912GB/s ≈ 3.6 ms；
  实测 27 ms 是下限的 7.5 倍 —— 差距来自 PyTorch eager 的逐层 kernel launch 开销、
  以及 attention 的 fp32 物化（`[b,h,q,kv]` 中间矩阵）。这正是 Phase 4 Triton kernel
  和 CUDA Graph 要解决的问题，**有明确的优化空间和量化目标**。
- MiniServe 显存比 HF 多 455MB：`SimpleKVCache` 用 `torch.cat` 拼接且没有预分配，
  还有 fp32 的 attention 中间量。
- `batch_size` 只对 HF 有效（按 chunk 串行调用）；MiniServe 目前是**纯串行**。

**Paged 那一行为什么更慢**（重要，别被数字误导）：

Paged 的 TTFT 57ms 是 Phase 1 的 1.9 倍，TPOT 32ms 也慢 18%。原因是
`SequenceKVCache.materialize()` 每层每步都要 `keys[layer, blocks]` gather 再
reshape 拷贝一遍 —— 这是**为了正确性先做的朴素实现**，不是分页本身的开销。
分页换来的是**显存**（见下一节），速度要等 Phase 4 的 flash-decoding kernel
直接在 kernel 里按 `block_table` 读（不再 materialize）才拿得回来。

换句话说：Phase 2 的价值在「KV 显存从 0.875 GiB 降到 0.014 GiB」，
而不是「跑得更快」。这本身也是面试可讲的一点：**一个机制不一定要立刻变快，
它可能是后面调度/并行的必要前提**。

## KV 显存：连续预分配 vs 分页（Phase 2 验收实验）

脚本 `benchmarks/bench_kv_memory.py`，同样 8 条真实 prompt（seq_len 39~80），
Qwen2.5-1.5B fp16，block_size=16，max_model_len=4096。

| 方案 | 每条预留 | 总块数 | KV 显存 |
|---|---|---|---|
| naive（连续预分配，按 max_len） | 4096 token | 2048 | **0.875 GiB** |
| paged（按实际长度向上取整到块） | 4~5 块 | 33 | **0.014 GiB** |

**比值 62.1×，省 98.4%**。KV/token = 28 KiB（2×28 层×2 KV 头×128 head_dim×2B），
一个块 16 token = 448 KiB；空闲 11.36 GiB 可放 26600 块 ≈ 42.6 万 token。

这就是「没有 Paged KV，12GB 卡上根本不可能开多并发」的量化依据：
按 naive 的 0.875 GiB / 8 请求算，12GB 扣掉 3.3GB 权重后只够 7~8 条；
按 paged 的 0.014 GiB / 8 请求算，同样的显存可以放到几百条，**瓶颈从显存变成算力**。

## Continuous batching 与 Triton kernel（Phase 3 / 4）

**Phase 3（continuous batching）**：`Sequence` 状态机 + `Scheduler`（token budget、
chunked prefill、recompute 抢占）+ `forward_packed` 变长批前向。
GPU 上 42 个测试全绿（含并发下每个请求与 HF 单请求逐 token 一致）。

| 并发 | TTFT (ms) | TPOT (ms) | 吞吐 (tok/s) | peak alloc (MB) |
|---|---|---|---|---|
| 1 | 67.0 | 35.2 | 27.4 | 3634 |
| 4 | 214.7 | 36.9 | 93.4 | 3645 |
| 8 | 399.2 | 36.7 | 144.3 | 3654 |
| 16 | 830.6 | 37.6 | 193.0 | 3677 |

**吞吐从串行 36.3 tok/s 提升到 193.0 tok/s（5.3×）**，显存只增加 ~250MB。
TPOT 在 1~16 并发之间几乎不动（35~38ms），说明 batched decode 的成本被摊薄了；
单并发下 cb 引擎（27.4 tok/s）反而慢于 Phase 1 串行，固定开销更高，这是预期。
（这是向量化 KV 写入 + flash-decoding 接入之后的最终值；优化前 batch=16 只有 145.3 tok/s / TPOT 63.4ms。）

**Phase 4（Triton）**：`miniserve/model/ops.py` 四个算子 —— RMSNorm（含残差融合）、
融合 SwiGLU、融合 RoPE、**split-KV flash-decoding**（在 kernel 内按 `block_table`
读分页 KV，不再 `materialize()`）。每个算子都有等价的 torch 回退实现，
`ops.set_triton(False)` 可一键关掉用于消融；`ops` 测试在 GPU 上 6/6 通过
（flash-decode 与 int8-KV 版本 diff 0.0）。

decode 路径接入了 flash-decoding：`use_flash = 所有 seq 都是 1 token && paged KV &&
Triton 可用`，并且把每层的 N 次 `write()` 合并成一次向量化索引写入、
块表与长度在层循环外一次建好，避免 28 层重复 host→device 同步。

**踩过的坑（Phase 4，已修）**：
- `ops.rms_norm` / `ops.silu_mul` 的 kernel 假设输入连续，3D 输入与 `chunk()` 得到的
  非连续切片会算错地址（表现为 illegal memory access / 结果乱码）→ 统一先 `contiguous()`。
- flash-decode 的 `PART_ACC`（4 维）与 `PART_M/PART_L`（3 维）stride 混用 → 分开传。
- flash-decode 的 torch 回退路径在 fp16 下做 softmax 与 kernel（fp32）不一致 → 都统一 fp32。

## W4A16 权重量化（Phase 5）

`miniserve/quant/`：`quantize_w4a16`（对称 int4，group_size=128，8 个 int4 打进 1 个 int32）、
`w4a16_linear`（Triton kernel 内解包 + 乘 scale + `tl.dot`，不预反量化成 fp16 权重）、
离线脚本 `scripts/quantize_w4a16.py`、加载器 `model/quant_loader.py`。

| 项 | fp16 | W4A16 |
|---|---|---|
| 权重张量总量 | 3.09 GB | 1.61 GB |
| 其中量化层 | — | qweight+scales 644 MB（112 层） |
| 显存 peak alloc（加载 + 评测） | 3796 MB | 1964 MB（**−48%**） |
| load 耗时 | 1.64 s | 0.57 s |
| perplexity（固定中文文本） | 30.19 | 37.35（**+23.7%**） |
| 8×32 tok 贪心一致 | — | 0/8 序列、40/256 token |
| 吞吐（batch=8 并发） | 167.95 tok/s | 150.16 tok/s |

**诚实结论（写在 README 里，不粉饰）**：

- 量化 GEMM 本身**完全正确**（`w4a16_linear` vs `dequantize→F.linear` diff 0.0）。
- 但 **naive RTN 对称 int4 在这个模型上精度损失很大**：每层权重相对误差约 12.5%，
  28 层累积后 logits 余弦相似度 0.952，perplexity +23.7%，贪心输出几乎全变。
  把 group_size 降到 64/32 仍为 +22.8% / +17.6%；把 o_proj/down_proj 保留 fp16 能降到 +12.3%。
  → 这不是实现 bug，而是 **4bit 对称 RTN（无零点、无 Hessian 校准）的精度极限**，
  真正的 GPTQ/AWQ 用校准数据做误差补偿才能把损失压到个位数百分比。
- **速度没有变快（150.2 vs 168.0 tok/s）**：1.5B 的 batch=8 decode 在这个实现里
  还没跑到「纯权重带宽受限」——kernel launch 与 attention 的 fp32 物化占比更大；
  量化 kernel 每次还要多做一次解包 + 乘 scale，所以略慢。要看到量化提速，
  需要更深的 batch / 更长的 context，或先做 CUDA Graph 把 launch 开销压掉。
- **显存没有降那么多**：`embed_tokens` + `lm_head`（Qwen2.5-1.5B 的 vocab 151936×1536）
  是 fp16、没量化，占 890 MB；量化层只有 644 MB。如果连这两层也量化，
  总权重才能到 ~1.0 GB。

→ **下一步如果要把量化故事讲完**：换 GPTQ 式校准（Hessian / 逐层重建），或改成
per-group 非对称（带 zero-point），这两条都在 `docs/plan.md` 的可选项里。

## Serving 层与 HTTP 并发曲线（Phase 6）

`miniserve/server/`：FastAPI + SSE 的 OpenAI 兼容子集（`/v1/chat/completions` 的
`stream=true/false`、`/health`、`/v1/models`）。关键设计：

- 引擎**独占一个后台线程**（`EngineRunner`）：`step()` 是同步阻塞的，不能跑在 asyncio
  事件循环里；同时引擎不能并发调用（调度器/块分配器/块池都是单线程状态），所以并发请求
  不是加锁排队，而是全部进同一个 pending 队列，由引擎线程每个 step 重新组批。
- 每条请求一个 `asyncio.Queue`，引擎每 step 把新增 output token 用
  `call_soon_threadsafe` 推给对应 HTTP handler；客户端断开时把 sequence 标 `abort`、
  归还块。
- 流式与非流式共用同一条生成路径，输出文本一致（`tests/test_server.py` 守着）。

```bash
python -m miniserve.server.api --model <模型目录> --port 8000 --num-gpu-blocks 512
python benchmarks/bench_http.py --url http://127.0.0.1:8000 --concurrency 1,4,8,16,32 \
    --num-requests 32 --max-tokens 32
```

实测（RTX 3080Ti，1.5B fp16，32 条聊天请求，max_tokens=32，流式 SSE，warmup=1，取 2 轮中较快一轮）：

| 并发 | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | e2e p50 (ms) | 吞吐 (tok/s) |
|---|---|---|---|---|---|
| 1 | 107.8 | 149.2 | 35.5 | 1219.9 | 26.1 |
| 4 | 398.7 | 438.3 | 39.0 | 1599.5 | 79.5 |
| 8 | 742.5 | 821.2 | 40.5 | 2039.7 | 125.5 |
| 16 | 1405.4 | 1457.2 | 43.5 | 2732.2 | 185.5 |
| 32 | 2765.9 | 2771.9 | 45.8 | 4198.0 | 243.3 |

**怎么读**：

- 吞吐 26 → 243 tok/s（9.3×），且到 32 并发仍未饱和（TPOT 只从 35.5 涨到 45.8ms）。
- **TTFT 随并发近似线性增长**（108 → 2766ms）：这是排队时间 —— 32 条同时 submit，
  引擎每 step 的 token budget 是 2048，prompt 平均 ~60 token，一次能把 32 条都收进来，
  但 prefill 的 attention 是「按序列 for 循环」，32 条 × 28 层 × 2 次（qk^T 与 attn·v）
  的 torch matmul 循环把第一步拖到 2.7 秒。这是当前最明显的瓶颈，
  下一步要么把 prefill attention 写成真正的 varlen Triton kernel，要么调整调度（先收一部分）。
- **rps 视角**：并发 32 时 32 条 32 token 的请求 4.2s 内跑完（~7.6 请求/秒），
  并发 1 时 ~0.8 请求/秒。
- 与 `bench_engine.py` 的 miniserve-cb 数字不可直接横比：HTTP 走的是 chat template
  （prompt 更长，平均 60+ token vs benchmark 的 20~80）、且有 SSE/HTTP 与 tokenizer 开销。

## 三方对照：MiniServe vs vLLM（Phase 6）

同卡（3080Ti）、同模型（Qwen2.5-1.5B-Instruct fp16）、同 workload（32 条聊天请求，
max_tokens=32，流式 SSE）、同脚本 `benchmarks/bench_http.py`。

| 并发 | MiniServe<br>TTFT / TPOT / 吞吐 | vLLM `--enforce-eager`<br>TTFT / TPOT / 吞吐 | vLLM 默认（CUDA Graph）<br>TTFT / TPOT / 吞吐 |
|---|---|---|---|
| 1 | 107.8 / 35.5 / **26.1** | 77.4 / 34.5 / 27.6 | 21.1 / 4.9 / **182.9** |
| 4 | 398.7 / 39.0 / **79.5** | 118.5 / 35.6 / 102.9 | 34.2 / 5.4 / **624.5** |
| 8 | 742.5 / 40.5 / **125.5** | 126.8 / 35.9 / 206.3 | 46.4 / 5.6 / **1121.2** |
| 16 | 1405.4 / 43.5 / **185.5** | 146.4 / 37.6 / 391.6 | 82.4 / 5.8 / **1874.4** |
| 32 | 2765.9 / 45.8 / **243.3** | 177.6 / 37.4 / 750.7 | 122.7 / 6.5 / **2960.6** |

单位：TTFT p50 / TPOT p50（ms），吞吐 tok/s。

**这组数怎么读（差距归因，不粉饰）**：

1. **并发 1 时 MiniServe ≈ vLLM(eager)**：26.1 vs 27.6 tok/s，TPOT 35.5 vs 34.5 ms。
   单请求性能基本持平 —— 说明 decode 路径的实现没有数量级问题，这是自证的关键一条。
2. **与 vLLM(eager) 的差距主要来自 TTFT**：32 并发 2766 vs 178 ms（15×），
   而 TPOT 只差 45.8 vs 37.4 ms（1.2×）。根因明确：**prefill 的 attention 仍是
   「按序列 for 循环」逐条 torch matmul**，一个 step 收 32 条 prefill 就要
   32 × 28 层 × 2 次 matmul。vLLM 用 varlen flash-attention 一次 kernel 搞定。
3. **vLLM 默认比 eager 快 4~16×，TPOT 从 37.4 → 6.5 ms**：这部分是 CUDA Graph +
   编译融合 + 调优过的 decode kernel。MiniServe 没做 CUDA Graph，每步 Python 侧
   构建 `cu_seqlens`/`block_table` 与逐层 launch 的 CPU 时间就落在 TPOT 里。
4. **与 vLLM 默认的 12× 吞吐差**可拆成：~5.7× CUDA Graph/编译融合、
   ~2.1× varlen prefill attention、其余是调度细节（prefix cache、chunk 策略、logits 处理）。
   **双方机制一致（Paged KV + continuous batching + chunked prefill），
   差的是工程优化深度，不是对机制的理解。**
5. 即使 vLLM 也只到 6.5 ms/token，离带宽下限 3.6 ms 还差 1.8× —— 3080Ti 上
   固定开销占比很大，这个量级差距是正常的。

详细的测法、口径与复现命令见 [docs/benchmark.md](docs/benchmark.md)。

## Non-goals

- 不做训练、分布式、多卡通信、MoE。
- 不重新实现 tokenizer（直接复用 HF `tokenizers` / `AutoTokenizer`）。
- 不做完整的 OpenAI 兼容面，只做 `/v1/chat/completions` 的流式与非流式。
- 不追求绝对性能超过 vLLM，目标是同一量级并能解释差距来源。

## 仓库结构

```
miniserve/
├── miniserve/
│   ├── config.py              # ModelConfig / CacheConfig / SchedulerConfig / EngineConfig
│   ├── sampling.py            # greedy / temperature / top-k / top-p
│   ├── model/
│   │   ├── loader.py          # safetensors 权重加载 + QKV / gate_up 融合重排
│   │   ├── qwen2.py           # 手写 Qwen2 decoder + forward_packed（prefill/decode 混批）
│   │   ├── ops.py             # Phase 4 Triton 算子（rms_norm / silu_mul / rope / flash decode）+ torch 回退
│   │   └── quant_loader.py    # 自动识别 fp16 / w4a16 权重目录
│   ├── cache/
│   │   ├── block_allocator.py # 块分配器
│   │   └── kv_cache.py        # PagedKVCache 池 + SequenceKVCache 视图
│   ├── engine/
│   │   ├── serial.py          # Phase 1 串行引擎（SimpleKVCache 对照基线）
│   │   ├── sequence.py        # Sequence 状态机（统一 token 视图 + recompute）
│   │   ├── scheduler.py       # token budget / chunked prefill / 抢占
│   │   ├── outputs.py         # GenerationOutput / StepResult
│   │   └── engine.py          # Phase 3 continuous batching LLMEngine
│   ├── quant/
│   │   ├── w4a16.py           # 量化打包/解包/反量化
│   │   └── kernel.py          # Triton 反量化 GEMM（w4a16_linear）
│   └── server/                # Phase 6 FastAPI + SSE
│       ├── runner.py          # 引擎独占线程 + 请求队列
│       └── api.py             # /v1/chat/completions（SSE）、/health、/v1/models
├── scripts/
│   └── quantize_w4a16.py      # 离线量化脚本：生成 w4a16.safetensors + meta
├── benchmarks/
│   ├── workload.py            # 固定 20 条中文 prompt，短/中/长三层
│   ├── bench_engine.py        # 统一计分板：hf / miniserve / miniserve-cb
│   ├── bench_kv_memory.py     # naive vs paged 的 KV 显存实测
│   ├── bench_ablation.py      # Triton 总开关消融
│   ├── bench_quant.py         # fp16 vs w4a16（ppl / 一致率 / 显存 / 吞吐，需分进程）
│   └── bench_http.py          # HTTP 并发曲线（httpx + SSE）
├── tests/
│   ├── test_correctness.py    # 与 HF 的逐 logits / 逐 token 对齐
│   ├── test_paged_kv.py       # 分页 KV cache（12 用例）
│   ├── test_continuous_batching.py  # 调度 / 抢占 / 混批（14 用例）
│   ├── test_ops.py            # Triton 算子数值对齐（6 用例，需 GPU）
│   ├── test_quant.py          # 量化打包 / 精度 / Triton GEMM（6 用例）
│   └── test_server.py         # FastAPI / SSE / 并发批处理（4 用例）
└── docs/
    ├── plan.md                # 完整项目计划
    ├── design.md              # 各阶段设计取舍、踩坑与已知不足
    └── benchmark.md           # 基准口径、三方对照数据、复现命令
```

Phase 6 已完成。后续可选：varlen prefill attention kernel、CUDA Graph、prefix cache、
GPTQ 校准 / int8 KV cache。

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) 对齐回归测试（不需要 GPU，也不需要下载模型：用随机权重小模型）
pytest tests/test_correctness.py -q

# 2) 计分板（在 3080Ti 机器上跑，结果落到 benchmarks/results/）
python benchmarks/bench_engine.py --backend hf        --model <Qwen2.5-1.5B-Instruct 路径> --batch 1
python benchmarks/bench_engine.py --backend miniserve --model <Qwen2.5-1.5B-Instruct 路径> --batch 1
```

`bench_engine.py` 也可以用 `--out` 指定输出文件；默认写
`benchmarks/results/baseline_{backend}_b{batch}.json`。

```bash
# 3) continuous batching 计分板（Paged KV + 调度 + Triton）
python benchmarks/bench_engine.py --backend miniserve-cb --model <模型路径> \
    --batch 16 --num-gpu-blocks 512 --warmup 2 --repeats 3

# 4) Triton 总开关消融 / 量化精度对照（量化必须分进程跑）
python benchmarks/bench_ablation.py --model <模型路径>
python scripts/quantize_w4a16.py --model <fp16 模型路径> --out <w4a16 输出目录>
python benchmarks/bench_quant.py --tag fp16  --out benchmarks/results/quant_fp16.json
python benchmarks/bench_quant.py --tag w4a16 --quant-dir <w4a16 输出目录> \
    --out benchmarks/results/quant_w4a16.json
python benchmarks/bench_quant.py --compare

# 5) 全部测试（GPU 上 46 passed；纯 CPU 上 39 passed / 7 skipped）
pytest tests/ -q

# 6) 起服务 + HTTP 并发曲线
python -m miniserve.server.api --model <模型路径> --port 8000 --num-gpu-blocks 512
python benchmarks/bench_http.py --url http://127.0.0.1:8000 --concurrency 1,4,8,16,32
```

## 指标定义

- **TTFT**：prefill 从提交到拿到首 token 的耗时（`torch.cuda.synchronize()` 包裹）。
- **TPOT**：首 token 之后每个输出 token 的平均 decode 耗时。
- **吞吐**：总输出 token / 总墙钟时间（含 prefill）。
- **P50 / P99**：单请求端到端延迟的分位数。
- **显存**：`max_memory_allocated` 与 `memory_reserved` 分开记。

两个后端都用手动 prefill + 逐步 decode 计时，不用 `generate()` 的内置统计，
保证口径一致；每轮前 warmup，取多轮中位数那一轮。

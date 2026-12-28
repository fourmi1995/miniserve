# MiniServe

从零实现的迷你 LLM 推理引擎（PyTorch + Triton，单卡 RTX 3080Ti 12GB）。

不是「复现 vLLM」，而是用尽量小的代码量把推理引擎的关键机制讲清楚、跑起来、测出数据：
**手写 Qwen2 decoder → Paged KV Cache → continuous batching → Triton kernel → W4A16 量化 → FastAPI 服务**，
每一步都配一套与 HF Transformers / vLLM 同卡同模型的对照实验。

> 详细路线与每阶段的验收标准见 [docs/plan.md](docs/plan.md)，
> Phase 0/1 的设计取舍与踩坑记录见 [docs/design.md](docs/design.md)。

## 当前状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| Phase 0 | 固定 prompt 集 + 统一计分板（TTFT / TPOT / 吞吐 / 显存） | 已完成（GPU 基线已采集） |
| Phase 1 | 手写 Qwen2 decoder + 最简串行引擎，greedy 逐 token 对齐 HF | 已完成（GPU 验证通过） |
| Phase 2 | Paged KV Cache（block allocator + 块表） | 已完成（GPU 验证 + 显存实验） |
| Phase 3 | continuous batching / chunked prefill / 抢占 | 规划中 |
| Phase 4 | Triton kernel：RMSNorm、融合 RoPE/SwiGLU、split-KV flash decoding、CUDA Graph | 规划中 |
| Phase 5 | W4A16 量化、int8 KV、prefix cache（可选） | 规划中 |
| Phase 6 | FastAPI SSE 服务、三方对照（MiniServe / HF / vLLM）、README 与实测数据 | 规划中 |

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

## Non-goals

- 不做训练、分布式、多卡通信、MoE。
- 不重新实现 tokenizer（直接复用 HF `tokenizers` / `AutoTokenizer`）。
- 不做完整的 OpenAI 兼容面，只做 `/v1/chat/completions` 的流式与非流式。
- 不追求绝对性能超过 vLLM，目标是同一量级并能解释差距来源。

## 仓库结构

```
miniserve/
├── miniserve/
│   ├── config.py          # ModelConfig / CacheConfig / SchedulerConfig / EngineConfig
│   ├── model/
│   │   ├── loader.py      # safetensors 权重加载 + QKV / gate_up 融合重排
│   │   └── qwen2.py       # 手写 Qwen2 decoder（RMSNorm / RoPE / GQA / SwiGLU）+ SimpleKVCache
│   ├── engine/engine.py   # Phase 1 最简串行引擎（prefill -> decode loop）
│   └── sampling.py        # greedy / temperature / top-k / top-p
├── benchmarks/
│   ├── workload.py        # 固定 20 条中文 prompt，短/中/长三层
│   └── bench_engine.py    # 统一计分板：hf / miniserve 两个后端产出同构 JSON
├── tests/
│   └── test_correctness.py# 与 HF 的逐 logits / 逐 token 对齐回归测试
└── docs/
    ├── plan.md            # 完整项目计划
    └── design.md          # Phase 0/1 设计取舍、口径与已知不足
```

后面阶段会新增 `miniserve/cache/`、`miniserve/engine/scheduler.py`、`miniserve/model/ops.py`、
`miniserve/quant/`、`miniserve/server/`。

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

## 指标定义

- **TTFT**：prefill 从提交到拿到首 token 的耗时（`torch.cuda.synchronize()` 包裹）。
- **TPOT**：首 token 之后每个输出 token 的平均 decode 耗时。
- **吞吐**：总输出 token / 总墙钟时间（含 prefill）。
- **P50 / P99**：单请求端到端延迟的分位数。
- **显存**：`max_memory_allocated` 与 `memory_reserved` 分开记。

两个后端都用手动 prefill + 逐步 decode 计时，不用 `generate()` 的内置统计，
保证口径一致；每轮前 warmup，取多轮中位数那一轮。

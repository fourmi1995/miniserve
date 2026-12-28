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
| Phase 0 | 固定 prompt 集 + 统一计分板（TTFT / TPOT / 吞吐 / 显存） | 代码完成，GPU 基线数据待在 3080Ti 上采集 |
| Phase 1 | 手写 Qwen2 decoder + 最简串行引擎，greedy 逐 token 对齐 HF | 已完成（CPU 小模型回归测试 4/4 通过） |
| Phase 2 | Paged KV Cache（block allocator + 块表） | 规划中 |
| Phase 3 | continuous batching / chunked prefill / 抢占 | 规划中 |
| Phase 4 | Triton kernel：RMSNorm、融合 RoPE/SwiGLU、split-KV flash decoding、CUDA Graph | 规划中 |
| Phase 5 | W4A16 量化、int8 KV、prefix cache（可选） | 规划中 |
| Phase 6 | FastAPI SSE 服务、三方对照（MiniServe / HF / vLLM）、README 与实测数据 | 规划中 |

**已验证**（本机 macOS CPU，2 层随机权重小模型，fp32）：
- prefill / decode（走 KV cache）的 logits 与 HF 最大差异 < 1e-4；
- greedy 生成 16 个 token 与 HF `generate()` 逐 id 完全一致；
- `LLMEngine.generate()` 端到端 greedy 与 HF 一致，并返回 TTFT / TPOT 计时。

> 说明：真实 Qwen2.5-1.5B 在 RTX 3080Ti 上的性能数字尚未采集，本仓库不放任何未实测的指标。
> 采集后在 `benchmarks/results/` 落 JSON，并在本节补表格。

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

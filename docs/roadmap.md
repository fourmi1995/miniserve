# MiniServe 待优化清单与实验日志（Roadmap）

> 主线 Phase 0~9 全部已完成并推送（设计见 `design.md`、完整数据见 `benchmark.md`、
> 阶段计划见 `plan.md`）。本文是后续安排的唯一入口，记两件事：
> 1. **还没做、值得做的优化**（按建议顺序，每项写清 问题 / 改进 / 预期 / 验证口径）；
> 2. **已经做过的关键优化——问题 → 改进 → 结果**，以及踩过的坑，避免重复踩。
>
> 硬件口径：单卡 RTX 3080Ti 12GB（带宽 912 GB/s，fp64 只有 1/64），
> 模型 Qwen2.5-1.5B-Instruct fp16 + Qwen2.5-0.5B-Instruct draft，远端仓库 `/root/miniserve`。

---

## 0. 当前基线快照（3080Ti，全部可用代码复现）

| 配置 | TTFT (ms) | TPOT (ms) | 吞吐 (tok/s) | 显存 peak (MB) | ppl | 备注 |
|---|---|---|---|---|---|---|
| fp16，开图，b8 | 42.53 | 7.05 | 955.1 | 3814 | 30.19 | 引擎基线 |
| w4a16（RTN），开图，b8 | 41.17 | 5.22 | 1231.6 | 1982 | 37.35（+23.7%） | 显存 −48% |
| w4a16（GPTQ），开图，b8 | **36.72** | **5.15** | **1271.5** | 1982 | **30.64（+1.47%）** | 贪心一致 142/256 token |
| w4a16 + KV int8，b8 | 44.93 | 6.08 | 1069.3 | 1871 | 不变 | KV 池 224→113.8 MB（−49%） |
| **w4a16 + lm_head int8**，b8 | 38.5 | **5.29** | **1233.0** | **1749.9** | 37.23 | **O2 新增**：peak −231 MB（−11.7%），TPOT −0.30 ms，ppl −0.11（vs RTN 37.35） |
| prefix cache（512 前缀 + 8 后缀） | **30.92**（关 91.89） | — | — | — | — | 输出逐字节一致，2.97× |
| 投机解码 γ=4，16 token | — | — | — | — | — | eager 0.691s / 开图 0.213s / 投机 0.347s（vs 开图 **0.615**，α 0.597，4/4 一致） |
| 投机解码 γ=4，64 token | — | — | — | — | — | eager 2.347s / 开图 0.505s / 投机 0.681s（vs 开图 **0.742**，α 0.653，4/4 一致） |

> 投机解码「开图基线」= target 单请求贪心 + batch=1 decode 图，等于引擎开图后的真实
> decode 速度；`speedup_vs_graph` 才是纯投机收益。

---

## 1. 待优化清单（按建议顺序）

### O1 · 让投机解码真正净赚（P0）

- **问题**：三条前向全图化后，vs eager 已有 2.0×（64 token 3.45×），但 vs 开图基线仍只有
  0.61~0.74（**未超过纯开图逐 token**）。一轮迭代 = 3 次 draft 前向（0.5B）+ 1 次 target
  验证（1.5B，q_len=γ）+ 1 次 target 纠正/奖励 token 的单 token 前向；draft 是 target 的 1/3，
  3 次 draft 前向 ≈ 1.4 次 target 前向，再叠上纠正 token 的额外一次 target 单步，总 GPU
  时间仍高于 target 自己逐 token 走图。
- **改进**（任选/叠加）：
  1. **消掉纠正 token 的单 token 前向**：把 pending token 直接作为下一轮 draft 的起点，
     下一轮 target 验证 `[pending] + γ 个新候选`（q_len=γ+1 的 VerifyGraphRunner 已在
     static_varlen 路上支持任意 q_len），省掉每轮「target 单步 + draft 单步」；
  2. **换更小比例的 draft**（如 0.5B / 7B 这一档）验证「draft/target ≤ ~1/10 才翻正」的假设；
  3. 验证步顺带把已算好的 `t_all[accepted]` 分布复用作下一轮 `t_logits`（现在 pending 那步
     会重新算一次）。
- **预期结果**：改进 1 每轮 target 前向从 2 次降到 1 次，16 token 下 vs 开图基线有望
  ≥ 1.0；64 token 下 ≥ 1.2。
- **验证口径**：`bench_speculative.py --gamma 2/3/4 --max-new-tokens 16/64`，
  要求 `exact_match_vs_baseline == 4/4` 且 `speedup_vs_graph ≥ 1`；本地 CPU 测试全绿。
- **涉及文件**：`miniserve/engine/speculative.py`、`miniserve/engine/cuda_graph.py`
  （VerifyGraphRunner 需支持 q_len=γ、γ+1 两种长度）。
- **结果（O1 已实现，3080Ti，2026-12-30，见 §2.8）**：改进 1（pending 拼接，q_len=γ+1，
  每轮 target 前向 2→1 次）落地并实测：γ=4 16 token 墙钟 0.3466 → **0.3100s**，
  vs 开图基线 0.615 → **0.674**（γ=2 0.695、γ=3 0.681）；64 token 0.6807 → **0.5784s**，
  vs 开图基线 0.742 → **0.906**（γ=3 0.902、γ=2 0.892、γ=1 0.837）；tptf 1.524 → **2.909**；
  γ=1..6 全 4/4 逐位一致。**未达到 ≥1.0 验收线**：分量实测 target 单步图 5.80 ms、
  verify q_len=5 5.78 ms、draft 单步图 2.80 ms → 一轮 1×5.8 + 4×2.8 ≈ 17 ms 产 2.1 token
  ≈ 8.0 ms/token，纯图基线 5.8 ms/token，**瓶颈已从 target 转到 draft**（0.5B 在 batch=1
  下也受延迟限制，是 target 的 48%）。改进 3（复用 `t_all[accepted]`）已随pending 拼接一并生效。
  **剩余方向**：改进 2（draft 相对 target 更小：0.5B vs 3B 已在跑、0.5B vs 7B/14B 待测；
  或 draft 多次前向合并成一次 q_len>1 的验证路）。

### O2 · 量化 `embed_tokens` / `lm_head`（P1）—— **已完成（`lm_head_int8` + `embed_tokens_int8`）**

- **问题**：w4a16 后权重峰值 1982 MB，其中线性层已量化，但 `embed_tokens` 和 `lm_head`
  仍是 fp16（各 152064×1536×2B，合计约 890 MB，占剩余权重近一半）。
- **改进**：`lm_head` decode 时是 GEMV，直接复用 w4a16（或 int8）kernel，per-row scale；
  `embed_tokens` 做 int8 查表（或与 lm_head 共享量化格式）；注意 `lm_head` 对 ppl 最敏感，
  先试 int8 per-row，保留回退开关。
- **预期结果**：权重再降 0.5~0.9 GB → KV 池可扩、并发上限提高；decode 读 lm_head 的带宽
  下降（当前 lm_head 读 ~467 MB/token 理论 ~0.5 ms）。
- **验证口径**：`bench_quant.py` 四格重测 + `scripts/gptq_calibrate.py` 量 ppl、贪心一致率
  不劣化（ppl +1.47% 基准上再 +≤1%）。
- **涉及文件**：`miniserve/model/qwen2.py`（`_linear` 取 lm_head 的量化分支）、
  `miniserve/model/quant_loader.py`、`scripts/gptq_calibrate.py`。
- **结果（3080Ti，2026-12-30，见 §2.7）**：`lm_head` int8 per-row 已落地并实测：
  peak 1981.1 → **1749.9 MB（−231 MB）**、TPOT 5.59 → **5.29 ms**、吞吐 1184.7 → **1233.0**；
  ppl 37.347 → 37.234（不劣化）。
- **embed_tokens int8（2026-12-30，见 §2.10/§9.6）**：与 lm_head 同口径 per-row int8
  （`w4a16.embed_tokens_int8.{w8,scales}`），`_embed()` 查表后按行乘 scale；`--embed-int8`
  两个量化脚本都加了。3080Ti 实测：peak 1750 → **1527 MB（−223 MB，−12.7%）**、
  ppl 37.234 → **37.2473（+0.04%）**、TPOT 6.11 → **5.76 ms**、吞吐 1308 → **1387 tok/s**；
  本地单测 3 个，GPU 82 passed / 1 deselected。

### O3 · GPTQ 校准集与 ppl 评测语料太短（P2）—— **已完成（中文维基 4096 token）**

- **问题**：校准集只有 512 token / 12 条重复中文模板（同一段模板重复 12 次）；ppl 评测
  文本仅 169 字符。GPTQ 的 +1.47% 是在这个短文本上量的，换长语料绝对值会变。
- **改进**：校准集换 wikitext-2 的 128~512 段（≥4096 token，常驻 CPU Hessian 的显存账要
  重算）；ppl 用 512 token 滑窗、多段平均；把校准耗时（当前 409s）记进结果。
- **预期结果**：GPTQ 数字更可信；预期 ppl 退化略变大（+2~5%），「RTN→GPTQ 差 16 倍」的
  方向不变。
- **验证口径**：`scripts/gptq_calibrate.py` 重跑 → 更新 `benchmarks/results/quant_w4a16_gptq.json`
  与 `benchmark.md` §9.1 对比表。
- **结果（3080Ti，2026-12-30，见 §2.9）**：`--calib-file` 已加（`scripts/gptq_calibrate.py`）；
  wikitext-2 test 取 4096 token 校准（112 层，**581.5s**，648 MB qweight+scales）。
  **不理想但重要**：在项目自带评测文本（169 字符中文）上 ppl = **40.1386**（比 RTN 37.3472
  的 +23.69% 还差，+32.9%），**远差于原 512 token 中文短校准的 30.6374**。
  → 结论：**校准集要与目标域匹配**（英文 wiki 语料 vs 中文评测域不匹配），长度不是关键；
  原短中文校准的 +1.47% 不是侥幸。结果落盘 `benchmarks/results/quant_w4a16_gptq_wikitext.json`。
- **补充（同域中文长语料，2026-12-30）**：用 wikimedia/wikipedia `20231101.zh`（799 段正文、
  4096 token、**687.1s** 校准）重跑：ppl **32.3492（+7.13%）** —— 比英文 wikitext（+32.9%）
  好 **4.6×**，印证「域匹配 > 长度」；但**仍不如原 512 token 中文短校准（30.6374，+1.47%）**，
  因为长语料以维基百科句式为主、摊薄了原校准集里混入的指令/问答分布 →
  **校准集的内容分布（不只语言）也要贴近目标 workload**。结果落盘
  `benchmarks/results/quant_w4a16_gptq_zh.json`。

### O4 · CUDA Graph：分桶捕获 + `max_blocks` 配置化 + 混合 step（P2）

- **问题**：
  1. 按 batch 1..32 线性捕获（启动数秒，随 `max_num_sequences` 线性涨）；
  2. `cuda_graph_max_blocks` 写死 256（等价假设所有序列 ≤4096 token，超了 replay 会
     raise；split 数固定 8，短序列也起 8 个 split）；
  3. 含 prefill 的混合 step 仍走 eager（当前 workload 下 prefill 只占 1~2 step，影响有限）。
- **改进**：batch 分桶（1,2,4,8,…,32 + padding 到桶大小）；`max_blocks` 从
  `max_model_len / block_size` 推导并透传；混合 step 复用 `static_varlen` 路径（本次
  VerifyGraphRunner 已验证该路径可捕获，kernel 侧 `paged_varlen_attn` 单 seq 已去掉
  `repeat_interleave` 的 host 同步）。
- **预期结果**：启动时间降一个量级；换模型不用手改常量；混合 step 每 step 省 ~30ms
  CPU launch（高并发 prefill 场景 TTFT 受益）。
- **验证口径**：`bench_engine.py` b1/4/8/16 TPOT/吞吐不回退，启动耗时对比；
  `tests/test_cuda_graph.py` 与投机 CPU 测试全绿。
- **涉及文件**：`miniserve/engine/cuda_graph.py`、`miniserve/engine/engine.py`、
  `miniserve/model/qwen2.py`。
- **结果（GPU 实测，见 §2.7、§2.9）**：**1、2、3 全部完成**。
  - 分桶捕获（1/3/7/15/…/max_batch）生效，replay 支持任意 batch（pad 到桶大小）；
  - `max_blocks` 上限夹到池的实际块数；
  - **混合 step 图化**（按总 token 数 T 分桶 + 行数固定 `max_batch` + 静态 `sidx` /
    `last_indices` + 占位行写 scratch 块）：3080Ti A/B（`--no-cuda-graph-mixed` 对照）
    **TTFT 27~37 ms → 0.8~1.2 ms（24~38×）**，TPOT +1.2~4.7%，吞吐 +2~5.5%，
    b1/4/8/16 无回退；GPU pytest **79 passed, 1 deselected**（`test_cuda_graph.py` 5 passed）。

### O5 · 非 greedy 采样批量化（P2）

- **问题**：只有 greedy 路径做了批量化；temperature / top-p 仍是逐条 `apply_sampling().item()`
  （N 次 GPU→CPU 同步，会吃掉 CUDA Graph 的收益）。
- **改进**：一次批量 `torch.multinomial`（或 Gumbel-max）在 GPU 侧产出 `[N]` token id，
  直接作为 device tensor 参与下一步，不再 `.tolist()`。
- **预期结果**：temperature>0 时 TPOT 与 greedy 接近（当前会退化回几十 ms 量级）。
- **验证口径**：`bench_engine.py` 加 `--temperature 0.8 --top-p 0.9` 档，TPOT 不劣于 greedy
  的 1.5×；采样分布单测（固定 seed 与参考实现一致）。
- **结果（GPU 实测，见 §2.7）**：**已完成** —— `batch_sampling_probs` / `batch_sample`
  整批采样，engine.step() 一次采样一次 `.tolist()`；与逐条参考实现 max prob diff = 0.0。
  `--temperature` 档的 bench_engine 数据尚未补（留待后续）。

### O6 · prefix cache：并发/HTTP 读数 + 驱逐策略（P3）—— **已完成**

- **问题**：只测了单请求串行 TTFT（91.9→30.9 ms）；串行提交时 `blocks_peak` 不变（34），
  显存/吞吐收益只在「多请求并发共享同一前缀」时出现，目前没有数据；也没有缓存容量上限/
  驱逐策略（块被 allocate 覆写前由 `on_allocate` 回调删条目，等于无上限 LRU 缺失）。
- **改进**：`bench_prefix_cache.py` 加并发档（N 条同前缀同时提交，量 TTFT 与 blocks_peak）；
  allocator 加前缀 LRU / 容量水位；HTTP 层补一组带共享 system prompt 的压测。
- **预期结果**：并发共享前缀时 TTFT 与显存双降；数据补进 `benchmark.md` §9.3。
- **验证口径**：`bench_prefix_cache.py` 新增并发输出，`tests/test_prefix_cache.py` 守住
  块引用计数与 preemption 路径。
- **结果（3080Ti，2026-12-30，见 §2.10）**：`bench_prefix_cache.py --concurrent` 已加并实测：
  8 条同前缀（512 token）请求同时提交，TTFT **440.56 → 40.75 ms（10.8×）**、
  `blocks_peak` **272 → 48（−82%）**、吞吐 209 → 650 tok/s、输出逐字节一致；
  串行档 TTFT 82.0 → 26.9 ms（3.05×，与旧数据 2.97× 一致）。
- **O6 完成（HTTP 共享前缀 + LRU 驱逐，2026-12-30，见 §2.11）**：
  - **HTTP 层**（`bench_http.py --shared-prefix`，512 token 共享 system prompt + 16 条
    不同 prompt，max_tokens=32）：TTFT p50 OFF/ON = 75.1/**25.4** ms（并发 1，2.95×）、
    268.7/**29.1**（4，**9.24×**）、495.2/**46.5**（8，**10.6×**）、775.3/**78.2**（16，**9.9×**）；
    吞吐 99.7→118.3、220→380、285→606、340→**911** tok/s（2.1~2.7×）；tpot 基本持平。
  - **驱逐策略**：`CacheConfig.prefix_cache_max_entries`（默认 0 不限制）+
    `PagedKVCache._prefix_lru`（dict 保序 LRU，命中/注册挪末尾、超限 pop 最旧）+
    `prefix_evictions` 计数；只删索引不动物理块。单测 3 个（`tests/test_prefix_cache.py`）。

### O7 · 服务层补齐（P3）—— **已完成：/v1/completions、stop、/metrics、背压 429、logprobs 真值、tools / function-calling**

- **问题**：OpenAI 面只做了最小子集：无 `/v1/completions`、tools、logprobs、stop 序列；
  pending 队列无上限（只靠 `max_num_sequences` 在调度器里限流）。
- **改进**：按需补字段；加 /metrics 与简单背压（队列超限返回 429）。
- **验证口径**：`tests/test_api.py` 扩展；`benchmarks/bench_http.py` 回归。
- **结果（本地 CPU 实测，2026-12-30）**：`miniserve/server/api.py` 新增
  `/v1/completions`（字符串或字符串数组 prompt、stream/non-stream）、chat 与 completions
  均支持 `stop`（流式用 `_StopMatcher` 保留 `max_len-1` 尾部字符再截断；非流式一次截断；
  命中时 `finish_reason="stop"`）；`/metrics`（Prometheus 文本：steps / waiting / running
  / finished / preemptions / pending）；`EngineRunner(max_pending=256)` 背压，
  `QueueFull` → HTTP 429。
  **logprobs 真值**（`sampling.token_logprobs` → `Sequence.output_logprobs` →
  `engine.step` 仅对请求了 logprobs 的 seq 做 `log_softmax` + `gather` + 可选 `topk` →
  `StreamEvent.logprob` → HTTP）：chat `logprobs: bool` + `top_logprobs`（0~20）→
  `choices[].logprobs.content[{token, logprob, bytes, top_logprobs}]`（流式逐 token chunk 带）；
  completions `logprobs: int`（0~5）→ `choices[].logprobs{tokens, token_logprobs, top_logprobs}`；
  越界 400。
  **tools / function-calling**：`ChatTokenizer.encode_chat(messages, tools=...)` 把
  OpenAI 工具定义透传给 `apply_chat_template(tools=...)`（模板不支持 → `UnsupportedFeature` → 400）；
  输出用 `_extract_tool_calls` 解析 Qwen `<tool_call>{json}</tool_call>` 块 → OpenAI
  `tool_calls` 且 `finish_reason="tool_calls"`（流式用 `_ToolCallStreamFilter` 状态机处理跨
  chunk 的标签）；`tool_choice` 只接受 `auto`/`none`（`none` 时不注入 tools），其余 400。
  `tests/test_server.py` 扩到 15 个用例，本地 `pytest tests/ -q` → **77 passed / 14 skipped**。

### O8 · varlen prefill kernel 的 tile 版（P3）—— **已完成**

- **问题**：`paged_varlen_attn` 每个 program 只算 1 个 query token（`BLOCK_M=1`），
  K/V 被 `n_head` 个 program 重复读，也没用 `tl.dot` 的 tensor core；prompt ≥1k token 时
  算术强度低。
- **改进**：`BLOCK_M=64/128` 的 tile 版 + `tl.dot`，一个 program 不跨 sequence 边界。
  当前平均 prompt ~60 token，收益要在长 prompt 才有。
- **验证口径**：长 prompt（≥1k）TTFT 对比；`tests/test_ops.py` 数值一致。
- **结果（3080Ti，2026-12-30，见 §2.13）**：新增 `_varlen_attn_tiled_kernel`
  （grid `(n_tiles, n_head)`，`BLOCK_M=64`，Q tile `[64, 128]`，`tl.dot` fp16 输入 /
  fp32 累加）+ host 侧 tile 表 `build_varlen_tiles`（`(tile_seq, tile_start, tile_qlen)`）
  + `paged_varlen_attn(..., block_q=, tiles=)`；eager 长 prompt（max q_len ≥ 64）自动走
  tiled，短 prompt 仍逐 token（选型不读 device 张量）。CUDA Graph mixed 路径按 T 桶
  固定 `block_q`（T ≥ 64 → 64、否则 0），静态 tile 表 `MixedBatchGraph.tiles`
  （`varlen_tile_capacity` = max_batch + ceil(T/64)）+ replay 时 `set_tiles(cu)`；
  VerifyGraphRunner 保持逐 token（q_len ≤ 5）。
  **op 级**（单条 seq，n_head=12/n_kv=2/hd=128/bs=16）：seq_len 256 → 512 → 1024，
  0.339→1.219→4.499 ms 降到 0.174→0.229→0.323 ms（**1.95× / 5.32× / 13.91×**）；
  chunked prefill（prefix 1024 + q 64/256）2.06× / 6.91×；多 seq 混合（2×512+2×8）9.31×。
  **引擎级 prefill step**（Qwen2.5-1.5B fp16，use_cuda_graph=False，单条长 prompt，
  chunk=prompt_len）：prompt 1024 → **165.3 → 62.6 ms（2.64×）**，prompt 2048 →
  **530.1 → 115.7 ms（4.58×）**。
  数值：`tests/test_ops.py` 新增 4 例（多 tile 长 q_len 混合 prefill/decode、
  自动选型、int8 KV、tile 表布局）→ 3080Ti `test_ops.py` 11 passed，全量 **95 passed**；
  mixed 图（tiles）vs eager 的 greedy 生成 3 组用例逐位一致（单条 1500 chunked、
  700+1+1+1 混合、300/300/50/20 混合）。
- **踩坑**：`tl.dot` 要 fp16 输入才走 tensor core（fp32 输入退 TF32，精度/速度都不划算）；
  Q 保持 fp16、`qk*sm_scale` 在 fp32 输出上做（fp16 先乘 scale 可能溢出）；`p` 转 fp16
  再 `tl.dot(p, v)`。静态图里的 tile 表必须定长（空槽 `tile_qlen=0`，kernel 用 mask+0 次
  循环表达，不用运行时 `if ... return`），replay 只换内容不改形状；静态图路径若漏传
  `block_q` 会走「按 device 张量自动选型」→ `.max().item()` host 同步 → 图捕获失败。
  引擎级测量每次 `load_weights` 会 OOM（KV 池占 80% 显存），要 `del engine +
  empty_cache()` 后再建下一个。

### O9 · 杂项（P3）—— **已完成**（2026-12-30，见 §2.14）

- **无 swap**（preemption 只有 recompute 型）：已补 swap —— `SequenceKVCache.swap_out/
  swap_in` + `SwappedKV`（CPU 快照）+ `SchedulerConfig.enable_swap`（默认 False，
  保持 recompute 行为）；`_preempt` 在开启时走 swap（保留 `num_computed_tokens`），
  waiting 重新收进 running 时先 `swap_in`。
- **`block_size` / `head_dim` 必须是 2 的幂**（`tl.arange` 硬约束，否则自动回退 torch）：
  已改为「补到 2 次幂 + 边界 mask」—— `_next_pow2` + kernel 的 `BLOCK_T / BLOCK_D_PAD`
  （真实长度）参数；`paged_flash_decode` / `paged_varlen_attn`（逐 token 与 tiled）
  / `apply_rope` 都支持非 2 次幂 head_dim / block_size 走 Triton。
- **投机解码只支持单请求**：已加 `SpeculativeDecoder.generate_batch(prompt_list, ...)`
  —— 多请求并行投机，每个 seq 独立猜/接受/回滚，只有 target 验证步合并成一次
  packed varlen 前向（`forward_packed(..., return_all_logits=True)`）；
  单请求路径不变（仍走 `VerifyGraphRunner` 图）。

---

## 2. 已完成的优化日志（问题 → 改进 → 结果 + 踩坑）

> 细节口径见 `benchmark.md` 对应小节；这里只留「为什么改、改了什么、结果多少、坑在哪」。

### 2.1 W4A16 GEMM kernel（v1 → v2 → v3）

- **问题**：RTN int4 权重反量化后 TPOT 44.79 ms（8× 慢于 fp16 开图），量化没兑现带宽收益。
  根因：朴素 kernel 只有 12 个 CTA（SM 大量闲置）、逐元素解包、每个 M 用同一 tile。
- **改进**：
  1. v1：per-group dequant GEMV（Triton）；
  2. v2：`int32` 向量读权重 + 寄存器 interleave 解包；`BN=32` 铺满 SM；tile 按 M 选型；
  3. v3：scale 乘在累加器侧（acc-scale），并做 CUDA Graph 计时 sweep 落盘 `_pick_tile`；
  4. 另写 CUDA C++ `mma.sync` int4 tensor core 原型（`csrc/`）做对比。
- **结果**：w4a16 TPOT 44.79 → **5.22 ms（8.6×）**，反超 fp16 开图 1.35×；吞吐 179.1 →
  **1231.6**；gate_up 单 kernel M=1 相对 cuBLAS **2.10×**；CUDA C++ `mma.sync` 原型四档 M
  全输 Triton v3（gate_up M=1/8/32：1.70/1.99/1.70× vs 2.10/2.58/2.09×）→ 弃用，保留在
  `csrc/` 作对照。
- **踩坑**：仅看理论带宽会低估 CTA 占用率的影响；M=1（decode）与 M=128（prefill）必须
  分档；3080Ti fp64 性能 1/64，任何 fp64 计算都要先换 fp32。

### 2.2 GPTQ 校准

- **问题**：RTN 对称 int4 ppl 30.19 → 37.35（**+23.7%**），精度不可用。
- **改进**：实现 GPTQ（逐层 OBS 误差补偿）：Hessian 常驻 CPU（单层 321 MB 放 GPU 会 OOM）；
  块外补偿改成一次 GEMM（与逐列更新数学等价、快两个数量级）；Hessian 求逆走 fp32 Cholesky；
  校准集 512 token / 12 条模板。
- **结果**：ppl 30.19 → **30.64（+1.47%）**；贪心输出与 fp16 一致 **142/256 token**
  （RTN 只有 40/256）；速度不变（TPOT 5.15 / 吞吐 1271.5）。校准耗时 409s（一次性离线）。
- **踩坑**：`endswith(set)` TypeError（改 tuple）；OOM 与 409s 慢的两个根因都是 Hessian
  放错设备/更新方式太朴素；单层块外 GEMM 后 Cholesky 必须 fp32。

### 2.3 int8 KV cache

- **问题**：KV 池 224 MB（batch=8 / 128 blocks）是 w4a16 后第二大显存项。
- **改进**：池加 `k_scales/v_scales`（per token, per head）；`pool.write_kv` 统一写入点
  量化；kernel 内反量化（`IS_INT8` 分支）；全张量操作保证 CUDA Graph 可捕获。
- **结果**：KV 池 224 → **113.8 MB（−49%）**；TPOT 5.22 → 6.08 ms（+16%，反量化开销）；
  吞吐 1231.6 → 1069.3；ppl 不变；peak 1982 → 1871 MB。
- **踩坑**：量化必须在统一写入入口做（两条快路径 [N]/[T] 形状），否则容易漏一条或引入
  `.item()` 破坏图捕获；scale 池形状与 KV 高级索引布局要对齐。

### 2.4 prefix cache

- **问题**：多条请求共享同一 system prompt 时每次都重算整段 prefill，TTFT 91.9 ms。
- **改进**：`BlockAllocator` 加 `refcounts / retain / release / revive` 与 `on_allocate`
  回调；`PagedKVCache.register_prefix(token_ids, seq)` 登记完整块前缀；
  `match_prefix` 命中后 `num_computed_tokens` 跳到共享长度，prefill 只算后缀。
- **结果**：512 token 共享前缀 + 8 token 后缀 × 8 条：TTFT 91.89 → **30.92 ms（2.97×）**；
  输出逐字节一致；`blocks_peak` 串行提交时同为 34（显存收益只在并发共享时出现）。
- **踩坑**：
  - `AttributeError: 'SequenceKVCache' object has no attribute 'token_ids'` → 登记时显式
    传 `token_ids`，不去 cache 上找；
  - `pool.allocate()` 不存在 → `pool.allocator.allocate()`；
  - `test_prefix_cache_lower_peak_blocks` 峰值不降 → 测试改成先串行跑第 1 条再跑其余
    （块释放后才能复用）；
  - `test_shared_block_survives_preemption` 挂起 → 测试里重复 `scheduler.add(seq_b)`；
  - 清理远端结果时 `git pull` 被未跟踪 json 阻塞 → 先 `rm -f benchmarks/results/*.json`。

### 2.5 decode CUDA Graph（Phase 8）

- **问题**：TPOT 38 ms（稳态），带宽下限只有 3.6 ms/token —— decode 是 CPU launch-bound
  （28 层 × 十几个算子的 Python launch + block_table 构造 + 逐条采样 `.item()` 同步）。
- **改进**：按 batch 1..max_batch 各捕一张图；所有随数据变化的量放静态 buffer，
  pinned host buffer `copy_(..., non_blocking=True)` 异步 H2D；块申请与 `seq_len`
  推进在 replay 前做；多图共享 memory pool；`paged_flash_decode` 传静态 `max_blocks`
  避免 `.item()`。
- **结果**：b1 TPOT 34.33 → **5.81 ms（5.9×）**、吞吐 29.0 → 145.4；b16 TPOT 38.41 →
  **7.54 ms（5.1×）**、吞吐 262.0 → **1208.6（4.6×）**；消融（b8）`all_triton_eager`
  → `all_triton_graph`：TPOT 38.6 → 7.0 / 吞吐 207.9 → 990.2。
- **踩坑**：
  - 每次 `copy_(cpu_tensor)` 会同步 stream → 必须 pinned + non_blocking；
  - 捕获期任何 `.item()` / host 分支都会失败 → 静态 `max_blocks`；
  - 捕获要 side stream warmup 2 遍再录（cuBLAS/Triton/allocator 首次分配不能进图）；
  - 捕获失败要按 batch 降级到 eager，不能拖死整个引擎。

### 2.6 投机解码（4 轮迭代，v0 → v3）

| 版本 | 改动 | γ=4 16 token 投机墙钟 | vs eager | vs 开图基线 | α | 逐位一致 |
|---|---|---|---|---|---|---|
| v0 | eager draft + eager 验证 | 1.3192 s | 0.557 | — | 0.5974 | 4/4 |
| v1 | draft 单 token 走 `CudaGraphRunner` | — | 1.066 | — | 0.5974 | 4/4 |
| v2 | + target 纠正/奖励单 token 也走图 | 0.6073 s | 1.211 | 0.372 | 0.5974 | 4/4 |
| v3 | + `VerifyGraphRunner`（验证步 q_len=γ 全图化） | **0.3466 s** | **1.99** | **0.615** | 0.5974 | 4/4 |
| v3（64 token） | 同上，max_new_tokens=64 | 0.6807 s | **3.45** | **0.742** | 0.6526 | 4/4 |

γ 扫描（v3，16 token）：γ=2 α 0.7091 / vs eager 2.06 / vs graph 0.606；
γ=3 α 0.6515 / 2.01 / 0.632；γ=4 α 0.5974 / 1.99 / 0.615。

- **问题链**：
  1. v0 比 eager 基线还慢（0.56×）：draft 每次前向 ~40 ms 固定 launch 开销，16 token
     输出 draft 要前向 ~19 次 > 省下的 target 前向（16→10.8）；
  2. v1 后仍 1.07×：target 的纠正/奖励 token 也是单 token eager 前向；
  3. v2 后 1.21×，但加入「开图基线」后发现 vs 图只有 **0.372**：验证步（q_len=γ 的
     28 层 eager launch）是最后一块 CPU 开销；
  4. v3 图化验证步：0.607 → 0.347 s（**1.75×**），vs 图 0.372 → **0.615**。
- **踩坑**：
  - CPU 路径没有 CUDA，`SpeculativeDecoder.__init__` 要先初始化 `draft_runner /
    target_runner / verify_runners` 为 None（否则本地单测 AttributeError）；
  - 贪心正确性硬性验收：输出必须与 target 单独贪心**逐位一致**（4 个 γ 全 4/4），
    `tests/test_speculative.py` 守这条；
  - draft 在「全接受」时少算 1 个 token → 下轮前按
    `range(d_cache.seq_len, confirmed)` 补算；
  - `is_prefill=True` 的语义是「q_len > 1 需要 causal mask」，不是「没有 cache」；
  - 两边 KV 回滚用 `SequenceKVCache.truncate()`（块表 release 多余块 + seq_len 回退）；
  - **CUDA Graph 捕获期的三个坑（VerifyGraphRunner 接入时踩到）**：
    1. `forward_packed` 尾部 `hidden[torch.tensor(last_indices, device=...)]` 会在捕获期
       新建 device 张量（触发不可捕获的 H2D）→ `static_varlen` 路径直接返回全部 T 个
       位置的 `hidden`；
    2. `use_flash` 条件必须排除 `static_varlen`（否则 γ=1 时走 flash 分支而缺
       `static_max_blocks`）；
    3. `paged_varlen_attn` 的 `torch.repeat_interleave` 需要按 repeats 求和求输出长度
       （host 同步，图捕获失败）→ `n_seq == 1` 时直接 `torch.zeros`；
  - 静态 logits 是 buffer 视图，`generate` 里用 `.clone()` 取走，防下一次 replay 覆写；
  - 验证图按 `q_len = 1..γ` 各捕一张（尾部 `min(γ, remaining)` 会落在表里）。
- **归因结论（为什么 v3 仍 <1 vs 图）**：draft 0.5B 是 target 1.5B 的 1/3，一轮 3 次
  draft 前向 + 1 次 target 验证 + 1 次 target 纠正 token 前向，总 GPU 时间仍高于 target
  自己逐 token 走图。**下一步见 O1（已完成，见 §2.8）**。

### 2.8 O1 · pending 拼接（纠正/奖励 token 拼进下一轮验证，q_len=γ+1）

- **问题**：v3 每轮 = γ 次 draft 单 token + 1 次 target verify（q_len=γ）+ 1 次 target
  pending 单 token（纠正/奖励 token）。单 token 前向读一遍全部权重、和 verify 一样贵（5.8ms），
  所以 target 侧成本翻倍；vs 开图基线 0.615（γ=4，16 token）/ 0.742（64 token）。
- **改进**：pending 作为下一轮验证输入的第 0 位（`[pending] + γ 个新候选`，q_len=γ+1，
  `verify_runners` 扩到 1..γ+1），其 next-token 分布复用上一轮 target 的 `pred`
  （`pred.argmax() == pending`）；draft 仍需先吃掉 pending（挪到本轮开头，数量不变）；
  比对时 `pred` 初值跳过 pending 直接取 `t_out[0]`，第 i 个候选的分布是 `t_out[idx+i]`。
  每轮 target 前向 **2 → 1 次**（16 token γ=4：`target_forwards` 43 → 25）。
- **结果（3080Ti，4 prompt，逐位一致全 4/4）**：

  | γ | 16 token 投机 (s) | vs 开图 | 64 token 投机 (s) | vs 开图 | tptf (64 tok) |
  |---|---|---|---|---|---|
  | 1 | — | — | 0.6102 | 0.837 | 1.593 |
  | 2 | 0.3058 | 0.695 | 0.5706 | 0.892 | 2.151 |
  | 3 | 0.3060 | 0.681 | 0.5625 | 0.902 | 2.545 |
  | 4 | 0.3100 | **0.674** | 0.5784 | **0.906** | 2.909 |

  16 token γ=4：spec 0.3466 → 0.3100s，vs 开图 0.615 → 0.674；64 token γ=4：0.6807 → 0.5784s，
  vs 开图 0.742 → 0.906。γ=5/6 16 token 的 vs 开图 0.661 / 0.714（α 0.52 / 0.51）。
  本地 `pytest tests/ -q` → 66 passed / 14 skipped（新增 2 用例：`num_target_forwards == num_iterations + 1`、
  16 token 全接受 `num_iterations == 4`；扰动 draft 24 token 逐位一致）。
- **为什么还是 <1（分量实测，`/root/o1_prof.py`）**：target 单步图 **5.80 ms**、
  verify q_len=5 **5.78 ms**、draft 单步图 **2.80 ms**。一轮 = 1×5.8 + 4×2.8 ≈ **17 ms**
  产 2.1 token ≈ 8.0 ms/token，纯图基线 5.67~5.80 ms/token。**瓶颈从 target 转到 draft**
  （0.5B 是 1.5B 的 1/3，但 batch=1 图下 draft 是 target 的 48%——24 层也受 launch/延迟限制）。
- **踩坑**：`generate()` 的 `base/pending/tl` 不变量容易写错（pending 位置 = `confirmed`，
  `confirmed = base + idx + accepted`，`proposals[i]` 在 `base + idx + i`）；`tl = pred`
  必须是「预测 pending 位置」的那个分布（纠正位 `t_out[idx+accepted-1]` 或全接受时的
  `t_out[idx+γ-1]`）；draft 补算用 `proposals[pos - first_pos]`（first_pos = base + idx）。
- **未做**：draft 更小（0.5B vs 3B 在跑、0.5B vs 7B/14B-GPTQ 需 fp16 放不下 12GB 的 7B 方案）；
  draft 也一次算多候选（draft 走 q_len>1 验证路）。

- **draft 更小实测（3080Ti，2026-12-30，`benchmarks/results/speculative_3b.json`）**：
  target 换 3B（draft 仍 0.5B），16 token γ=2/4：**speedup_vs_graph 0.854 / 0.848**
  （1.5B 时 0.674）；64 token γ=4：**0.996**（1.5B 时 0.906）。α 0.60 / 0.40 / 0.37。
  → 「draft 相对 target 更小 ⇒ 翻正」的趋势成立（越接近 1.0），但 12GB 卡装不下
  7B fp16（15GB）；14B-GPTQ-Int4（9.4GB）没接（miniserve 的 `quant_loader` 只认
  自己 `quantize_w4a16.py` 产出的 `w4a16.safetensors`，不认 HF GPTQ 目录）。
- **64 token γ=4 的 `exact_match 3/4`（已定位：fp16 数值边界，不是逻辑 bug）**：
  prompt 2 的第 33 个 token 处，pos=77 的两个候选 logits 是 **23.1875 vs 23.171875**
  （差 1 个 fp16 ulp，近似并列）。baseline 的 decode 路径给 101068、spec 的 verify
  路径给 101894。逐层对比 KV：spec 轨迹的 KV 与「干净 prefill」的最大绝对差
  **0.043**（1 ulp 级，来自 prefill eager 路径与图内 varlen kernel 的归约顺序差），
  在近似并列的 argmax 处翻转。验证：`prefill(ids45)` 的 KV 与 spec 轨迹 0..44 完全
  一致（0 差）—— 轨迹本身没有污染；`_greedy_argmax` 改 fp32 只对「完全相等」的
  真平局有效，对这个 case 不改结果（仍 3/4）。1.5B 的 7 组配置全 4/4。
- **踩坑**：两 cache 对比 KV 时注意 prefix 共享（两条同前缀 seq 共享物理块 → 比较
  数据会被对方覆写，看到假的「4.05 大差」）；要单 cache 顺序快照再比。

### 2.7 O2 / O4 / O5（lm_head int8 + CUDA Graph 分桶 + 批量采样）

**O2 · `lm_head` int8 per-row**

- **问题**：w4a16 后 peak 1981 MB，`lm_head`（152064×1536 fp16 = 467 MB）还没量化；
  decode 每 step 读它一遍是权重带宽的一大块。
- **改进**：
  - `miniserve/quant/kernel.py` 新增 `w8a16_linear`（int8 per-row scale 的 Triton kernel
    + torch 回退）；`qwen2.py` 的 `_linear` 对 `name == "lm_head"` 走它；
    `quantized` 里用键 `lm_head_int8` 存 `(w8 int8, scale fp16)`；
  - 两个量化脚本加 `--lm-head-int8`（RTN / GPTQ 共用同一口径：`s = rowmax/127`，
    四舍五入到 [-127, 127]）；`quant_loader` 解析 `w4a16.lm_head_int8.{w8,scales}`。
- **结果（3080Ti，b8，32 token，开图）**：

  | 配置 | ppl | TTFT | TPOT | 吞吐 | peak |
  |---|---|---|---|---|---|
  | w4a16 RTN（lm_head fp16） | 37.3472 | 37.4 | 5.59 | 1184.7 | 1981.1 |
  | w4a16 RTN + lm_head int8 | **37.234** | 38.5 | **5.29** | **1233.0** | **1749.9** |

  peak −231 MB（−11.7%）、TPOT −0.30 ms（5.6%）、吞吐 +4.1%；贪心输出与 fp16 一致
  34/256 token（RTN 是 40/256，lm8 vs rtn 159/256 —— 基本持平，属量化噪声）。
- **踩坑（kernel tile）**：首版 kernel `BM=16/BN=32/BK=32/stages=2` 在 lm_head decode
  （m=1, n=152064, k=1536）0.87 ms vs fp16 cuBLAS 0.55 ms（**慢 1.59×**）→ 改
  **BN=64/BK=128/stages=3** 后 **0.28 ms（0.52×，快 1.9×）**；同一 kernel m=8/32 也
  0.29/0.31 ms；与 torch 回退 maxdiff 0.0078，CUDA Graph 可捕获（diff 0.0）。
  教训同 w4a16：小 tile 铺不满 SM + 小 BK 流水线不够，int8 权重本身只有 fp16 一半字节，
  tile 不调大反而打不过 cuBLAS。
- **未做**：`embed_tokens` 量化（~233 MB）留作下一步。

**O4 · CUDA Graph 分桶 + max_blocks**

- **问题**：`CudaGraphRunner` 原来按 batch 1..max_batch 线性捕获；`replay` 要求 batch 精确
  匹配；`max_blocks` 没夹到池的实际块数。
- **改进**：`buckets = 1,3,7,15,…,max_batch`（2^k−1），`_pick_bucket(n)` 取最小 ≥n 的桶；
  replay 时 bucket−n 行用第 0 条 seq 的 cache 占位（同地址写覆盖无害），只返回前 n 行；
  pinned host 的 `input_ids/positions` 按 `[:n]` 写入再补 pad 行。
- **结果**：GPU pytest **79 passed, 1 deselected**（`test_cuda_graph.py` 5 passed）；
  bench_speculative γ=4 16 token：spec 0.3773 s、vs 图 0.612、4/4（无回退，噪声内）。
  **混合 step 图化**：见 §2.9。
- **O4 混合 step 图化（§2.9）**：TTFT 27~37 ms → 0.8~1.2 ms（24~38×），TPOT +1.2~4.7%。
- **踩坑**：
  - **分桶后 `g.input_ids_h.copy_(torch.tensor(input_ids))` 长度不匹配**
    → `RuntimeError: The size of tensor a (7) must match the size of tensor b (5) at
    non-singleton dimension 0`（`test_engine_cuda_graph_greedy_matches_eager` 与 w4a16 版
    双失败）：pinned buffer 是 bucket（7）长度，输入只有 n（5）个 → 改成 `[:n]` 切片
    再补 pad 行；
  - 模块 docstring 里「N = 1..max_batch 各一张」的旧描述要一起改。

**O5 · 非 greedy 采样批量化**

- **问题**：temperature/top-p 走逐条 `apply_sampling().item()`，N 条就是 N 次 GPU→CPU 同步。
- **改进**：`sampling.batch_sampling_probs`（逐行等价 apply_sampling 的
  temperature → top-k → top-p mask；greedy 行置 `-inf` + argmax 0 → one-hot）+
  `batch_sample`；`engine.step()` 一次 `index_select` + 一次采样 + 一次 `.tolist()`。
- **结果**：GPU 上 5 组参数（greedy / T=0.7 / T=1.0+top_k=20 / T=0.8+top_p=0.9 /
  T=0.5+top_k=10+top_p=0.8）与逐条参考概率 **max diff = 0.0**；本地 pytest 50 passed。
- **结果（3080Ti，miniserve-cb batch=8，1.5B fp16，32 token，8 prompt）**：
  greedy TPOT **7.272 ms** / 967.3 tok/s；`--temperature 0.8 --top-p 0.99` TPOT **8.328 ms** /
  860.7 tok/s（**1.15× greedy**，验收门槛 ≤1.5× 达成）。
  首测采样档 10.42 ms（1.43×）—— 微基准定位：`batch_sample` 整批 3.12 ms/step，其中逐行
  `torch.sort`（8 行 × 152k vocab）是主因；改成**整批一次 sort + 向量化 top-k/top-p mask**
  后 1.07 ms/step → TPOT 8.33 ms。
  （`bench_engine.py` 新增 `--temperature/--top-k/--top-p`；结果落盘 `benchmarks/results/sampling_greedy.json` / `sampling_top_p.json`。）

### 2.9 O4 · 混合 step（prefill + decode）图化

- **问题**：只有「每条 seq 1 token」的纯 decode step 走 CUDA Graph；含 prefill /
  chunked prefill 的 step 仍是 eager → 1.5B 28 层一次几十个 kernel launch，
  高并发下 TTFT 27~37 ms 全被 launch 吃掉。
- **改进**（`cuda_graph.py` / `model/qwen2.py` / `model/ops.py` / `engine.py`）：
  - 形状固定：**行数 = `max_batch`**、**总 token 数 = T 桶**（`mixed_token_buckets`：
    `chunk, chunk/2, chunk/4, 2^k 档`，上限 `min(chunk,64)`，`T < max_batch` 的桶跳过）；
    真实 token 不够 T 的用**占位 token** 补（写专用 scratch 块、pos=0、sid×=最后一条
    真实行，不污染真实请求的 KV）
  - `paged_varlen_attn` 新增可选 `sidx` 参数：传**预建的静态 seq 归属索引**（每 token
    属于第几条 seq），绕开 `n_seq>1` 时 `torch.repeat_interleave` 的 host 同步（捕获不住）；
  - `forward_packed(static_varlen=...)` 新增 `last_indices` 静态张量，`hidden.index_select`
    只对 `max_batch` 行算 lm_head（否则全 T 行 × 152k vocab logits）；
  - `engine.step()`：混合 step 且「本 step 所有行都要采样」→ `replay_mixed(...)`；
    否则退回 eager（chunked prefill 中间不采样的 chunk 仍走 eager）。
  - `bench_engine.py` 新增 `--no-cuda-graph-mixed`（A/B 对照）。
- **结果（3080Ti A/B，1.5B fp16，32 prompts × 64 token）**：

  | 并发 | ON TTFT / TPOT / 吞吐 | OFF TTFT / TPOT / 吞吐 |
  |---|---|---|
  | 1 | **0.79 ms** / 6.01 / 165.7 | 27.08 / 5.93 / 157.0 |
  | 4 | **0.94** / 7.24 / 548.4 | 31.03 / 7.10 / 526.6 |
  | 8 | **1.06** / 7.75 / 1020.6 | 32.93 / 7.51 / 992.6 |
  | 16 | **1.20** / 8.55 / 1869.4 | 36.77 / 8.17 / 1830.5 |

  **TTFT 24~38×**（27~37 → 0.8~1.2 ms），TPOT +1.2~4.7%，吞吐 +2~5.5%，
  b1/4/8/16 无回退；GPU pytest **79 passed, 1 deselected**（`test_cuda_graph.py` 5 passed）。
- **踩坑**：
  - 首版按 `(N, q_lens)` 枚举混合 shape → 形状爆炸（q_lens 组合无穷），废；
  - `repeat_interleave` 在 `n_seq>1` host 同步 → 捕获失败 → 改静态 `sidx`；
    顺带补 `sidx_t = None` 默认值（否则 eager varlen 路径 `UnboundLocalError`）；
  - 拿 `max_blocks*block_size` 当 chunk 会捕获 T≈4096 巨图 → `mixed_token_buckets`
    上限 `max(chunk,64)`。

### 2.10 O2 剩余 · `embed_tokens` int8 per-row 查表

- **问题**：`lm_head` 量化后 `embed_tokens`（467 MB fp16，词表 152064×1536）仍是最大的 fp16
  权重；decode 每 step 读它一遍也占带宽。
- **改进**：per-row int8（行 = 词表条目），`w8 = round(w / (rowmax/127))`、`scale = rowmax/127`；
  两个量化脚本加 `--embed-int8`（存 `w4a16.embed_tokens_int8.{w8,scales}`）；
  `quant_loader` 解析；`Qwen2ForCausalLM._embed()` 查 int8 表后按行乘 scale 反量化，
  `embed_tokens` 的 fp16 副本不再保留；`forward` 与 `forward_packed` 统一走 `_embed`。
- **结果（3080Ti，w4a16 RTN，b8×32 token，开图）**：

  | 配置 | ppl | TPOT | 吞吐 | peak |
  |---|---|---|---|---|
  | lm_head int8 | 37.234 | 6.11 ms | 1307.8 | 1750.1 MB |
  | **+ embed_tokens int8** | **37.2473** | **5.76 ms** | **1387.3** | **1526.9 MB** |

  **peak −223 MB（−12.7%）**、ppl +0.04%（不劣化）、吞吐 +6.1%。
- **踩坑**：`F.embedding(ids, w8_int8)` 返回 int8 → 必须 `.to(sc.dtype)` 再乘 scale；
  测试里 tiny 模型 qkv 的 out 维度要算对（`hidden + 2*n_kv*head_dim`，不是 `2*hidden`）。

### 2.11 O6 · prefix cache HTTP 共享前缀 + 驱逐策略

- **问题**：只测了引擎内并发（`bench_prefix_cache.py --concurrent`），没有 HTTP 层数据；
  前缀索引无容量上限（条目只在块被覆写时清理，等于只能等块被复用）。
- **改进**：
  - `benchmarks/bench_http.py` 加 `--shared-prefix <file>`：每条请求前置同一段长前缀
    （512 token system prompt），其余 prompt 不同 → 只有第一条算全量 prefill；
  - `CacheConfig.prefix_cache_max_entries`（0 = 不限制，默认）+ `PagedKVCache._prefix_lru`
    （dict 保序：注册/命中挪到末尾，超限 pop 最旧的索引条目）+ `prefix_evictions` 计数；
    `_evict_prefix_on_allocate` / `free_all` 同步清 LRU。
- **结果（HTTP，3080Ti 1.5B fp16，`http_shared_prefix.json`）**：

  | 并发 | OFF TTFT | **ON TTFT** | 加速 | OFF 吞吐 | **ON 吞吐** |
  |---|---|---|---|---|---|
  | 1 | 75.05 ms | **25.43** | 2.95× | 99.7 | **118.3** |
  | 4 | 268.71 | **29.08** | **9.24×** | 220.0 | **379.8** |
  | 8 | 495.24 | **46.53** | **10.6×** | 285.2 | **606.4** |
  | 16 | 775.30 | **78.21** | **9.9×** | 340.0 | **910.5** |

  与引擎内并发 10.8× 一致；tpot 持平或更好（并发 16：22.5 → 15.0 ms）。
- **验证**：本地 pytest 72 passed / 14 skipped；GPU 85 passed / 1 deselected。
- **踩坑**：服务端 `nohup ... &` 在 ssh 非交互 shell 里会被 SIGHUP 杀掉 →
  用 `setsid nohup ... < /dev/null &` 才能稳定后台拉起 uvicorn。

### 2.12 O7 · 服务层补齐（logprobs 真值 + tools / function-calling）

- **问题**：O7 前半 `/v1/completions`、`stop`、`/metrics`、429 背压已做，但 `logprobs`
  与 `tools` 还明确 400；需要引擎把每个 token 的 logprob 真正传出来，并接上
  function-calling 的模板注入与输出解析。
- **改进**：
  - **引擎侧**：`sampling.token_logprobs(logits, token_ids, top_k=0)`（`log_softmax` +
    `gather` + 可选 `topk`，一次 `.tolist()` 取回）；`Sequence` 加
    `return_logprobs / top_logprobs / output_logprobs`；`LLMEngine.add_request(...,
    return_logprobs=False, top_logprobs=0)`；`step()` 只对请求了 logprobs 的 seq 用
    `rows.index_select(...)` 算（位置映射 `lp_map`），记录
    `{"logprob", "token_id", "top"}`；`EngineRunner.submit(...)` 透传，`StreamEvent.logprob`
    带出。
  - **HTTP 侧**：`_logprobs_args(body, chat=...)`（chat：`logprobs` bool + `top_logprobs`
    0~20；completions：`logprobs` int 0~5；越界 400）；非流式/流式 chat 写
    `choices[].logprobs.content`，completions 写 `tokens / token_logprobs / top_logprobs`。
  - **tools**：`ChatTokenizer.encode_chat(messages, tools=...)` → `apply_chat_template(tools=...)`
    （`TypeError` → `UnsupportedFeature` → 400）；`tool_choice` 只允许 `auto`/`none`
    （`none` 不注入 tools），其余 400；`_extract_tool_calls` 解析 Qwen
    `<tool_call>{json}</tool_call>`（解析失败原样留正文），流式用 `_ToolCallStreamFilter`
    状态机处理跨 chunk 标签，产出 OpenAI `tool_calls` 并置 `finish_reason="tool_calls"`。
- **结果**：`tests/test_server.py` 扩到 15 例（chat/completions logprobs 非流式与流式一致、
  流式逐字符切开的工具块、坏块保留、非法 tool_choice 400、无 chat_template 时 tools 退路），
  本地 `pytest tests/ -q` → **77 passed / 14 skipped**。
  **3080Ti 实测（Qwen2.5-1.5B-Instruct，端口 8765 起服务）**：GPU 全量
  `pytest tests/ -q --deselect ...test_concurrent_throughput_beats_serial` → **91 passed**；
  端到端 HTTP 冒烟全部符合预期——
  - chat `logprobs=True, top_logprobs=3`：`"1+1"` → token `2`，logprob `-1.08e-4`，
    top3 首项即自身；流式 2 个 token 的 token/logprob 与非流式逐项相等；
  - `/v1/completions` `prompt="The capital of France is", logprobs=3`：
    tokens `[' Paris', '.', ' The', ' capital', ' of']`，
    token_logprobs `[-1.2582, -0.9074, -1.8431, -1.1599, -0.0754]`；
  - `tools=[get_weather]` + 问「北京今天天气怎么样？」：非流式 `finish_reason=tool_calls`、
    `content=""`、`tool_calls=[{name: get_weather, arguments: {"city": "北京"}}]`；流式
    delta 里带 `tool_calls[{index: 0, ...}]` 且函数名与非流式一致。
- **踩坑**：`_completion_logprobs` 一度拿不到 token → 引擎记录里补 `"token_id"`；
  `lp_vals` 必须在 `if to_sample:` 块内配合 `index_select` 的位置列表，不能直接用
  `to_sample.index`；远端 `pkill -f miniserve.server.api` 会连 ssh 命令行自身一起匹配杀掉
  （命令没执行完就断）→ 用 `pgrep -f "[m]iniserve.server.api"` 括号技巧，服务没起来时先确认。

### 2.13 O8 · tiled varlen prefill kernel（BLOCK_M=64 + tl.dot）

- **问题**：`paged_varlen_attn`（Phase 7）每个 program 只算 1 个 query token：
  K/V 的每个块被 `n_head` 个 program 各读一遍，`tl.sum(q*k)` 也没用 tensor core。
  短 prompt（平均 ~60 token）时它够用，长 prompt（≥1k）时算术强度很低 ——
  实测 op 级 seq_len 1024 需要 4.5 ms（12 head × 1024×1024 的注意力），
  与 `paged_flash_decode` 的效率差一个数量级。
- **改进**：
  - **`_varlen_attn_tiled_kernel`**（`ops.py`）：grid `(n_tiles, n_head)`，一个 program
    负责一个 `[BLOCK_M, BLOCK_D]` 的 Q tile（`BLOCK_M=64`），沿 causal 范围遍历 KV 块：
    `qk = tl.dot(q, tl.trans(k)) * sm_scale`（fp16 输入、fp32 累加）、mask
    （`key_pos < seq_len` 且 `key_pos <= q_pos`，其中 q_pos 是 tile 内各 token 的绝对位置）、
    向量化 online softmax（`m_i/l_i/alpha` 都是 `[BLOCK_M]`）、
    `acc += tl.dot(p.to(fp16), v)`。tile 尾部不满 BLOCK_M 的行用 `valid_m` mask 掉
    load/store。IS_INT8 分支：先在 fp32 乘 scale 再转回 fp16 给 dot。
  - **tile 表**：`build_varlen_tiles(cu_seqlens, n_q, block_m, capacity=None)` 返回
    `(tile_seq, tile_start, tile_qlen)` 三张 int32 表（每条 seq 的 tile 数 =
    ceil(q_len/BLOCK_M)，**不跨 sequence**）；`capacity` 给定时定长（空槽 `tile_qlen=0`
    → kernel 里用 mask+0 次循环表达，什么都不写）。`varlen_tile_capacity(n_seq, n_tok, block_m)`
    = `n_seq + ceil(n_tok/BLOCK_M)` 是静态图要的固定容量上界。
  - **`paged_varlen_attn(..., tiles=None, block_q=None)`**：`block_q>1` 走 tiled kernel，
    `block_q==1/0` 走原逐 token kernel；都不传时按 host 已知 q_lens 自动选
    （eager：`max(q_lens) >= 64` → 64，否则 1）。**静态图不能自动选**（读 device 张量
    `.max()` 会 host 同步）→ `static_varlen["block_q"]` 显式给（MixedBatchGraph
    的 T≥64 桶 = 64、小桶 = 0；VerifyGraphRunner 不传 → 逐 token）。
  - **`forward_packed`**：eager varlen 路径在 layer 循环外按 host 的 `q_lens`
    建一次 tile 表（每层复用）；`static_varlen` 路径从 dict 取 `tiles/block_q`。
  - **`MixedBatchGraph`**：`block_q` 字段 + 定长 tile 表静态 buffer（`tile_seq/start/qlen`
    + pinned 副本），`set_tiles(cu)` 在 host 侧按真实 `cu_seqlens` 重填，replay 前随其它输入
    一起异步 H2D；捕获期用捕获布局的 cu 填表（确保图里的地址/值合法）。
- **结果（3080Ti）**：
  - **op 级**（n_head=12 / n_kv=2 / head_dim=128 / block_size=16）：

    | 场景 | 逐 token | tile64 | 加速 |
    |---|---|---|---|
    | 单条 seq 256（q_len=seq_len） | 0.339 ms | 0.174 ms | 1.95× |
    | 单条 seq 512 | 1.219 ms | 0.229 ms | 5.32× |
    | 单条 seq 1024 | 4.499 ms | 0.323 ms | **13.91×** |
    | chunked prefill（prefix 1024，q=64） | 0.517 ms | 0.251 ms | 2.06× |
    | chunked prefill（prefix 1024，q=256） | 1.749 ms | 0.253 ms | 6.91× |
    | 多 seq 混合（2×512 + 2×8，packed） | 2.216 ms | 0.238 ms | 9.31× |

  - **引擎级 prefill step**（Qwen2.5-1.5B-Instruct fp16，`use_cuda_graph=False`，
    单条长 prompt，chunk = prompt_len，中位数 5 次）：

    | prompt_len | 逐 token | tile64 | 加速 |
    |---|---|---|---|
    | 1024 | 165.3 ms | **62.6 ms** | **2.64×** |
    | 2048 | 530.1 ms | **115.7 ms** | **4.58×** |

    （op 级的 13.9× 是 attention 单算子的；引擎级还含 28 层 linear / RMSNorm /
    SwiGLU 等，整体被摊薄到 2.6× / 4.6×。）
  - **数值**：`tests/test_ops.py` 新增 4 例（命名 `test_paged_varlen_attn_tiled_*`）：
    多 tile 长 q_len（200/130/5/1 + 前缀）+ GQA + 跨块、自动选型、int8 KV、
    tile 表布局 → 3080Ti `test_ops.py` **11 passed**，全量
    `pytest tests/ -q --deselect ...test_concurrent_throughput_beats_serial` → **95 passed**。
  - **mixed 图（tiles）vs eager 一致性**：3 组用例（单条 1500 chunked、700+1+1+1、
    300/300/50/20）greedy 8 token 输出逐位一致。
- **踩坑**：
  - `tl.dot` 要 **fp16 输入**才走 tensor core；fp32 输入会退 TF32（更慢、精度还低）。
    所以 Q/K 加载后**不升 fp32**、不预乘 `sm_scale`（fp16 先乘 scale 可能溢出），
    而是 `tl.dot(q, tl.trans(k)).to(fp32) * sm_scale`；`p` 转 fp16 再
    `tl.dot(p_fp16, v_fp16)`，累加器 fp32（qk 原始分数能到 2e4，fp16 输出会 inf）。
  - 空槽（`tile_qlen=0`）不要用 `if qlen <= 0: return`（Triton 对运行时条件 early return
    的支持随版本不同）→ 用 `valid_m` mask + `n_blocks = tl.where(qlen > 0, ..., 0)`
    的数据流写法：0 次循环、store mask 全 false。
  - 静态图里的 tile 表必须**定长**（grid 在捕获时固定）；replay 只换内容。
    `build_varlen_tiles(capacity=...)` 的 `tile_seq/start` 空槽填 0（不是 -1，保证 load 合法）。
  - 静态图路径如果漏传 `block_q`，`paged_varlen_attn` 会走「按 device 张量自动选型」
    → `cu[1:] - cu[:-1]` 的 `.max().item()` host 同步 → **图捕获失败**。
    所以 `static_dict()` 里 `block_q` 无条件给（MixedBatchGraph 小桶给 0）。
  - 引擎级基准每个 prompt_len 新建 `LLMEngine` 会 OOM（KV 池按 free_bytes×0.8 估算，
    上一个 engine 还占着显存）→ `del engine + gc.collect() + torch.cuda.empty_cache()`。

### 2.14 O9 · 杂项三项（非 2 次幂、swap、多请求投机）

- **O9-a：非 2 次幂 head_dim / block_size 走 Triton**（不再是「只能回退 torch」）
  - **问题**：`_is_pow2(block_size) and _is_pow2(head_dim)` 是 `paged_varlen_attn`
    的硬守卫（`tl.arange` 要求长度为 2 的幂），Qwen2 系常见 head_dim=80（如
    Qwen2-1.5B 的 128 没问题但其变体/Qwen1.5 的 80）会整段掉到 torch 回退（慢 ~10×）。
  - **改法**：`ops._next_pow2(n)` 把 `BLOCK_D / BLOCK_SIZE` 补到 2 的幂，kernel 多加
    两个 constexpr `BLOCK_T = 真实 block_size`、`BLOCK_D_PAD = 真实 head_dim`
    （不传则等于 `BLOCK_SIZE / BLOCK_D`，保持旧行为）。kernel 内所有 load/store
    对补出来的 padding 槽位用 `mask_t / mask_d` 屏蔽：
    - `paged_flash_decode`：`q/k/v` 的 load + **`PART_ACC` 的 store 必须 mask**
      （否则越界写相邻内存 → 单 seq 都算错，diff 2.5、甚至 inf）；int8 的 scale
      load 也 mask。
    - `paged_varlen_attn` 两条（逐 token + O8 tiled）：`offs_t/offs_d` 的 load/store 都 mask；
      tiled 的 `tl.dot` 用 [BLOCK_M, BLOCK_D] / [BLOCK_D, ...] 补齐后的形状，padding 列
      load 为 0 所以点积不受影响。
    - `apply_rope`：`HALF = next_pow2(head_dim//2)`，真实长度 `HEAD_DIM_HALF` 做 mask。
  - **测试**（`tests/test_ops.py` 新增 5 例）：`_next_pow2` 纯 CPU；decode
    non-pow2（head_dim=80/block_size=12，GQA、多 seq、跨块）与回退一致；
    decode non-pow2 + int8 KV；varlen non-pow2（逐 token 与 tiled 各一遍）；
    RoPE head_dim=80。3080Ti：**16 passed**（原 11 + 5）。

- **O9-b：preemption 支持 swap（可选，默认仍 recompute）**
  - **问题**：抢占只有 recompute（释放 KV、`num_computed_tokens=0` 重新 prefill），
    长上下文被抢占后要重算整段 prefill（贵）。
  - **改法**：`cache/kv_cache.py` 新增 `SwappedKV`（dataclass：`seq_len / n_blocks /
    keys / values / k_scales / v_scales / is_int8 / registered`）与
    `SequenceKVCache.swap_out() -> SwappedKV`（`pool.keys[:, blocks].to("cpu",
    copy=True)` 后 `free()` 归还物理块）/ `swap_in(data)`（按 `blocks_for(seq_len)`
    重新 `allocate()` 再拷回）。
    `Sequence.swapped_kv` + `reset_for_swap(swapped)`（**保留** `num_computed_tokens`）；
    `SchedulerConfig.enable_swap: bool = False`（默认 false = 旧行为）；
    `Scheduler._can_swap / _preempt` 开启时优先 swap，`schedule()` 的 waiting 环节把
    swapped seq 收进 running 前先 `swap_in`。
  - **测试**（`tests/test_continuous_batching.py` 新增 2 例）：
    `test_swap_preemption_keeps_correctness`（enable_swap=True + 小块池 3 条并发强制抢占，
    greedy 输出仍与 HF 一致）；`test_swap_out_swap_in_roundtrip`（prefill → swap_out →
    中间别的 seq 占块写脏 → swap_in → 再 decode 的 logits 与不 swap 逐位一致，atol 1e-5）；
    `test_scheduler_swap_preempt_keeps_progress`（swap 抢占保留进度、块表归零、
    再调度时 swap_in 回来）。
  - **踩坑**：`swap_out` 后块已归还，别的 seq 会 `allocate()` 覆写这些块（prefix index
    的旧条目由 `on_allocate` 回调清掉，不会读到脏数据）；`swap_in` 前断言块表为空
    （`swap_out` 的 `free()` 已 clear）；`swap_in` 的块数按 `data.seq_len` 重新算
    （`n_blocks` 是 swap 时刻的块数，截断后可能不同，只搬 `min(need, data.n_blocks)` 个）。

- **O9-c：投机解码多请求（batch 化 verify）**
  - **问题**：`SpeculativeDecoder.generate` 只处理单个 prompt；多请求时只能逐条投机，
    target 验证步每条都要读一遍权重。
  - **改法**：新增 `SpeculativeDecoder.generate_batch(prompt_list, max_new_tokens,
    eos_token_id=None)`（`n == 1` 直接委托 `generate`）：
    - 每条 seq 独立维护 `base / pending / tl / outputs / stats`（与单请求 `generate`
      的不变式一致）；
    - prefill 合并：`target.forward_packed` + `draft.forward_packed` 各一次（packed
      varlen，N 条 prompt 拼一起）；
    - draft 猜候选仍按 seq 逐个 `_draft_step`（draft 是小模型、延迟受限，batch 化
      收益小）；
    - **target 验证合并**：把所有 seq 的 `[pending] + γ 候选` 拼成一次 packed varlen
      前向 —— `forward_packed(..., return_all_logits=True)`（新增参数：不做
      `last_indices` gather，返回全 T 位置的 logits → 逐位比对接受/拒绝）；
    - 逐 seq 比对/接受/截断（`truncate`）/pending，与单请求路径同语义；
    - 单请求仍走原 `generate`（含 `VerifyGraphRunner` 静态图）；多请求走 eager
      （形状随 N、q_len 变，图捕获不了）。
  - **测试**（`tests/test_speculative.py` 新增 2 例）：`generate_batch` 4 条不同长度
    prompt（含扰动 draft、部分接受/拒绝）的输出与 target 单独贪心逐位一致；
    `generate_batch` == 逐条 `generate`；块池全归还。

- **整体验证**：本地 `pytest tests/ -q` → **82 passed / 23 skipped**
  （`test_concurrent_throughput_beats_serial` 偶发抖动单独重跑可过）；
  3080Ti `pytest tests/ -q --deselect ...test_concurrent_throughput_beats_serial` →
  **104 passed**；`test_ops.py` 16 passed。

---

## 3. 后续安排（建议顺序与验收门槛）

| 顺序 | 项 | 状态 | 预期收益 | 验收门槛 |
|---|---|---|---|---|
| 1 | O1 投机消掉纠正 token 单步 / draft 更小 | **pending 拼接完成**（§2.8），未达 ≥1.0；draft 更小待测（3B 在跑） | vs 开图基线 ≥ 1.0 | `exact_match 4/4` + `speedup_vs_graph ≥ 1` |
| 2 | O2 量化 embed / lm_head | **完成**（lm_head int8 + embed int8，§2.10） | 权重再 −0.23 GB（已达成） | ppl 退化 ≤ 1%（+0.04%），TPOT 不回退（6.11→5.76） |
| 3 | O4 图分桶 + max_blocks 配置化 + 混合 step | **完成**（混合图 TTFT 24~38×，§2.9） | 启动时间 ↓，换模型免改常量 | b1/4/8/16 不回退 |
| 4 | O5 采样批量化 | **完成**（含 temperature 档数据，§2.7） | 非 greedy TPOT 1.15× greedy | temperature 档 TPOT ≤ 1.5× greedy |
| 5 | O3 GPTQ 校准集 / ppl 语料 | **完成**（中文维基 4096 token：ppl 32.35 / +7.13%，优于英文 wikitext 40.14，仍不如 512-token 中文 30.64） | 校准集需同时匹配目标域 + 内容分布 | 结果落盘 + 文档同步 |
| 6 | O6~O9 | **全部完成**：O6（HTTP 共享前缀 TTFT 9~10.6× + LRU，§2.11）；O7（logprobs 真值 + tools，§2.12）；O8（tiled varlen：引擎级 prefill 1024→2.64×、2048→4.58×，§2.13）；O9（非 2 次幂走 Triton + swap 抢占 + 多请求投机，§2.14） | 按需 | — |

**每项完成后的固定流水线**：
本地 `pytest tests/ -q`（当前 82 passed / 23 skipped，`test_concurrent_throughput_beats_serial`
与 `test_w4a16_group_size_choice_changes_fidelity` 偶发抖动可单独重跑）→ 推送 → 3080Ti `git pull`（先清掉未跟踪的
`benchmarks/results/*.json`）→ 跑对应 bench → 把新指标写进 `benchmarks/results/*.json`
与 `benchmark.md` / `design.md` / `plan.md` / 本文 → commit + push。

## 4. 复现命令速查（3080Ti，`/root/miniserve`）

```bash
source /root/miniserve_env.sh
# 投机解码（γ 扫描 + 开图基线）
python benchmarks/bench_speculative.py --target /root/models/Qwen2.5-1.5B-Instruct \
  --draft /root/models/Qwen2.5-0.5B-Instruct --gamma 4 --num-prompts 4 --max-new-tokens 16
# 量化四格 / KV int8
python benchmarks/bench_quant.py --model /root/models/Qwen2.5-1.5B-Instruct
python benchmarks/bench_quant.py --model /root/models/Qwen2.5-1.5B-Instruct --kv-dtype int8
# GPTQ 校准（409s）
python scripts/gptq_calibrate.py --model /root/models/Qwen2.5-1.5B-Instruct
# O2：lm_head int8 量化目录 + 基准（w4a16 tag 指向该目录）
python scripts/quantize_w4a16.py --model /root/models/Qwen2.5-1.5B-Instruct \
  --out /root/models/Qwen2.5-1.5B-W4A16-LM8 --lm-head-int8
python benchmarks/bench_quant.py --tag w4a16 --quant-dir /root/models/Qwen2.5-1.5B-W4A16-LM8
# prefix cache / 引擎与 HTTP
python benchmarks/bench_prefix_cache.py --model /root/models/Qwen2.5-1.5B-Instruct
python benchmarks/bench_engine.py --model /root/models/Qwen2.5-1.5B-Instruct
```

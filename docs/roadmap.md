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

### O2 · 量化 `embed_tokens` / `lm_head`（P1）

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

### O3 · GPTQ 校准集与 ppl 评测语料太短（P2）

- **问题**：校准集只有 512 token / 12 条重复中文模板（同一段模板重复 12 次）；ppl 评测
  文本仅 169 字符。GPTQ 的 +1.47% 是在这个短文本上量的，换长语料绝对值会变。
- **改进**：校准集换 wikitext-2 的 128~512 段（≥4096 token，常驻 CPU Hessian 的显存账要
  重算）；ppl 用 512 token 滑窗、多段平均；把校准耗时（当前 409s）记进结果。
- **预期结果**：GPTQ 数字更可信；预期 ppl 退化略变大（+2~5%），「RTN→GPTQ 差 16 倍」的
  方向不变。
- **验证口径**：`scripts/gptq_calibrate.py` 重跑 → 更新 `benchmarks/results/quant_w4a16_gptq.json`
  与 `benchmark.md` §9.1 对比表。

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

### O5 · 非 greedy 采样批量化（P2）

- **问题**：只有 greedy 路径做了批量化；temperature / top-p 仍是逐条 `apply_sampling().item()`
  （N 次 GPU→CPU 同步，会吃掉 CUDA Graph 的收益）。
- **改进**：一次批量 `torch.multinomial`（或 Gumbel-max）在 GPU 侧产出 `[N]` token id，
  直接作为 device tensor 参与下一步，不再 `.tolist()`。
- **预期结果**：temperature>0 时 TPOT 与 greedy 接近（当前会退化回几十 ms 量级）。
- **验证口径**：`bench_engine.py` 加 `--temperature 0.8 --top-p 0.9` 档，TPOT 不劣于 greedy
  的 1.5×；采样分布单测（固定 seed 与参考实现一致）。

### O6 · prefix cache：并发/HTTP 读数 + 驱逐策略（P3）

- **问题**：只测了单请求串行 TTFT（91.9→30.9 ms）；串行提交时 `blocks_peak` 不变（34），
  显存/吞吐收益只在「多请求并发共享同一前缀」时出现，目前没有数据；也没有缓存容量上限/
  驱逐策略（块被 allocate 覆写前由 `on_allocate` 回调删条目，等于无上限 LRU 缺失）。
- **改进**：`bench_prefix_cache.py` 加并发档（N 条同前缀同时提交，量 TTFT 与 blocks_peak）；
  allocator 加前缀 LRU / 容量水位；HTTP 层补一组带共享 system prompt 的压测。
- **预期结果**：并发共享前缀时 TTFT 与显存双降；数据补进 `benchmark.md` §9.3。
- **验证口径**：`bench_prefix_cache.py` 新增并发输出，`tests/test_prefix_cache.py` 守住
  块引用计数与 preemption 路径。

### O7 · 服务层补齐（P3）

- **问题**：OpenAI 面只做了最小子集：无 `/v1/completions`、tools、logprobs、stop 序列；
  pending 队列无上限（只靠 `max_num_sequences` 在调度器里限流）。
- **改进**：按需补字段；加 /metrics 与简单背压（队列超限返回 429）。
- **验证口径**：`tests/test_api.py` 扩展；`benchmarks/bench_http.py` 回归。

### O8 · varlen prefill kernel 的 tile 版（P3）

- **问题**：`paged_varlen_attn` 每个 program 只算 1 个 query token（`BLOCK_M=1`），
  K/V 被 `n_head` 个 program 重复读，也没用 `tl.dot` 的 tensor core；prompt ≥1k token 时
  算术强度低。
- **改进**：`BLOCK_M=64/128` 的 tile 版 + `tl.dot`，一个 program 不跨 sequence 边界。
  当前平均 prompt ~60 token，收益要在长 prompt 才有。
- **验证口径**：长 prompt（≥1k）TTFT 对比；`tests/test_triton_ops.py` 数值一致。

### O9 · 杂项（P3）

- 无 swap：preemption 只有 recompute 型（简单但浪费算力）。
- `block_size` / `head_dim` 必须是 2 的幂（`tl.arange` 硬约束），否则自动回退 torch。
- 投机解码目前只支持单请求（batch=1 图）；多请求投机需要 batch 化 VerifyGraphRunner。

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
  自己逐 token 走图。**下一步见 O1**。

---

## 3. 后续安排（建议顺序与验收门槛）

| 顺序 | 项 | 预期收益 | 验收门槛 |
|---|---|---|---|
| 1 | O1 投机消掉纠正 token 单步 / draft 更小 | vs 开图基线 ≥ 1.0 | `exact_match 4/4` + `speedup_vs_graph ≥ 1` |
| 2 | O2 量化 embed / lm_head | 权重 −0.5~0.9 GB | ppl 退化 ≤ 1%，TPOT 不回退 |
| 3 | O4 图分桶 + max_blocks 配置化 + 混合 step | 启动时间 ↓，换模型免改常量 | b1/4/8/16 不回退 |
| 4 | O5 采样批量化 | 非 greedy TPOT 接近 greedy | temperature 档 TPOT ≤ 1.5× greedy |
| 5 | O3 GPTQ 校准集 / ppl 语料 | 数字更可信 | 结果落盘 + 文档同步 |
| 6 | O6~O9 | 按需 | — |

**每项完成后的固定流水线**：
本地 `pytest tests/ -q`（50 passed / 13 skipped，`test_concurrent_throughput_beats_serial`
偶发抖动可单独重跑）→ 推送 → 3080Ti `git pull`（先清掉未跟踪的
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
# prefix cache / 引擎与 HTTP
python benchmarks/bench_prefix_cache.py --model /root/models/Qwen2.5-1.5B-Instruct
python benchmarks/bench_engine.py --model /root/models/Qwen2.5-1.5B-Instruct
```

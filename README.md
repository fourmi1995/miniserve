# MiniServe

从零实现的迷你 LLM 推理引擎（PyTorch + Triton，单卡 RTX 3080Ti 12GB）。

不是「复现 vLLM」，而是用尽量小的代码量把推理引擎的关键机制讲清楚、跑起来、测出数据：
**手写 Qwen2 decoder → Paged KV Cache → continuous batching → Triton kernel → W4A16 量化 → FastAPI 服务**，
每一步都配一套与 HF Transformers / vLLM 同卡同模型的对照实验。

> 详细路线与每阶段的验收标准见 [docs/plan.md](docs/plan.md)，
> 各阶段的设计取舍与踩坑记录见 [docs/design.md](docs/design.md)，
> 基准测法与三方对照数据见 [docs/benchmark.md](docs/benchmark.md)，
> 后续待优化清单与实验日志（问题 → 改进 → 结果）见 [docs/roadmap.md](docs/roadmap.md)，
> 面试底稿与 AI Infra 学习路径见 [docs/interview_and_ai_infra_handbook.md](docs/interview_and_ai_infra_handbook.md)。

## 当前状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| Phase 0 | 固定 prompt 集 + 统一计分板（TTFT / TPOT / 吞吐 / 显存） | 已完成（GPU 基线已采集） |
| Phase 1 | 手写 Qwen2 decoder + 最简串行引擎，greedy 逐 token 对齐 HF | 已完成（GPU 验证通过） |
| Phase 2 | Paged KV Cache（block allocator + 块表） | 已完成（GPU 验证 + 显存实验） |
| Phase 3 | continuous batching / chunked prefill / 抢占 | 已完成（GPU 验证 + 吞吐对照） |
| Phase 4 | Triton kernel：RMSNorm、融合 RoPE/SwiGLU、split-KV flash decoding | 已完成（GPU 验证 + 消融） |
| Phase 5 | W4A16 权重量化（+ GPTQ 校准 + int8 KV） | 已完成（GPU 验证 + 精度评估） |
| Phase 6 | FastAPI SSE 服务、HTTP 并发曲线、三方对照（MiniServe / HF / vLLM） | 已完成（服务 + 压测 + vLLM 对照） |
| Phase 7 | varlen prefill attention kernel（一次 kernel 算完整个 packed batch） | 已完成（GPU 验证 + TTFT 13.4×） |
| Phase 8 | decode CUDA Graph（按 batch size 1..32 各捕获一张图） | 已完成（GPU 验证 + TPOT 5.3×） |
| Phase 9 | 可选项：GPTQ 校准 / int8 KV / prefix cache / 投机解码 | 已完成（GPU 实测，投机解码正确性过、pending 拼接后 vs eager 2.2× 但未超纯开图逐 token） |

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
GPU 上 47 个测试全绿（含并发下每个请求与 HF 单请求逐 token 一致）。

| 并发 | TTFT (ms) | TPOT (ms) | 吞吐 (tok/s) | peak alloc (MB) |
|---|---|---|---|---|
| 1 | 32.2 | 34.5 | 29.0 | 3634 |
| 4 | 32.4 | 36.9 | 108.7 | 3645 |
| 8 | 33.4 | 37.7 | 177.4 | 3655 |
| 16 | 40.1 | 37.6 | 271.3 | 3678 |

**吞吐从串行 36.3 tok/s 提升到 271.3 tok/s（7.5×）**，显存只增加 ~250MB。
TPOT 在 1~16 并发之间几乎不动（34~38ms），说明 batched decode 的成本被摊薄了；
单并发下 cb 引擎（29.0 tok/s）略低于 Phase 1 串行，固定开销更高，这是预期。
（上表是 Phase 7 之后的读数：向量化 KV 写入 + flash-decoding + varlen prefill。
Phase 3 刚做完时 batch=16 只有 145.3 tok/s / TPOT 63.4ms，接入 flash-decoding 后
193.0 tok/s，接入 varlen prefill 后 TTFT 从 830.6 → 40.1ms、吞吐 271.3 tok/s。）

**Phase 4（Triton）**：`miniserve/model/ops.py` 四个算子 —— RMSNorm（含残差融合）、
融合 SwiGLU、融合 RoPE、**split-KV flash-decoding**（在 kernel 内按 `block_table`
读分页 KV，不再 `materialize()`）。每个算子都有等价的 torch 回退实现，
`ops.set_triton(False)` 可一键关掉用于消融。Phase 7 又加了 `paged_varlen_attn`
（prefill 的变长分页 attention），`ops` 测试在 GPU 上 7/7 通过（单 kernel diff 0.0）。

decode 路径接入了 flash-decoding：`use_flash = 所有 seq 都是 1 token && paged KV &&
Triton 可用`，并且把每层的 N 次 `write()` 合并成一次向量化索引写入、
块表与长度在层循环外一次建好，避免 28 层重复 host→device 同步。
含 prefill 的 step 走 `use_varlen` 路径（见 Phase 7）。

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
| 显存 peak alloc（加载 + 评测，含图） | 3814 MB | 1982 MB（**−48%**） |
| perplexity（固定中文文本） | 30.19 | 37.34（RTN，**+23.7%**）· **30.64（GPTQ，+1.5%）** |
| 8×32 tok 贪心一致 | — | 0/8 序列、40/256 token（RTN）· **2/8、142/256（GPTQ）** |
| TTFT（batch=8，含图） | 42.5 ms | 41.2 ms（RTN）/ **36.7 ms（GPTQ）** |
| TPOT（batch=8，含图） | 7.05 ms | **5.22 ms（RTN，1.35×）** / **5.15 ms（GPTQ，1.37×）** |
| 吞吐（batch=8 并发，含图） | 955.1 tok/s | **1231.6（+29%）** / **1271.5（+33%）**

**CUDA Graph 开关四格对照**（同机同脚本，先开后关；图开关不改输出，两组 `outputs` 逐字节一致）：

| 配置 | TTFT (ms) | TPOT (ms) | 吞吐 (tok/s) |
|---|---|---|---|
| fp16，关图 | 37.93 | 43.99 | 182.59 |
| fp16，开图 | 42.53 | 7.05 | 955.11 |
| w4a16，关图 | 40.19 | 44.79 | 179.12 |
| w4a16，开图 | 41.17 | **5.22** | **1231.60** |
| **w4a16 GPTQ，开图** | **36.72** | **5.15** | **1271.46** |

**三个可选项的引擎级读数**（Phase 9，3080Ti 实测）：

| 项 | 关闭 | 开启 | 结论 |
|---|---|---|---|
| **GPTQ 校准**（512 token，409s） | ppl +23.69% | **+1.47%** | 精度损失压到 1/16，速度不变 |
| **KV int8**（batch=8） | KV 池 224 MB / TPOT 5.22 ms | **114 MB（−49%）/ 6.08 ms** | 显存换 16% 延迟，ppl 不变 |
| **prefix cache**（512 token 前缀） | TTFT 91.9 ms | **30.9 ms（2.97×）** | 输出逐字节一致 |
| **投机解码**（1.5B target + 0.5B draft） | — | α 0.60~0.71、vs eager **2.2×**（64 token 4.2×；vs 开图基线 0.67~0.91） | 全图化 + pending 拼接（每轮 target 前向 2→1 次）；输出 4/4 逐位一致，未超过纯开图逐 token（瓶颈 draft 单步 2.8ms，见 §9.4） |

### 量化 GEMM kernel（v2）

`w4a16_linear` 的 decode/prefill GEMM 经三轮重写后落地为：

- **按 int32 向量读权重 + 寄存器解包**：`qw` tile 形状 `[BLOCK_N, BLOCK_K//8]`，每个 int32
  只读一次；8 个 nibble 用 `((qw << s) >> 28)` 做符号扩展（int32 `>>` 是算术移位，
  负数高位自动补 1，一步就落到 `[-8, 7]`）。
- **`tl.interleave` 树拼回 K 维**：3 层交错把 8 个 `[BN, BK/8]` 拼成 nibble 顺序正确的
  `[BN, BK]`。**不能用 3D reshape**（`qw[:, :, None] >> shift` 再 reshape）—— 会打散
  `tl.dot` 期望的连续布局，实测慢 2.4×（gate_up M=8：98µs vs 41µs）。
- **scale 按 group 取、并乘在累加器侧**：`BLOCK_K` 整除 `group_size` 时一个 k-tile 只属于
  一个 group，scale 退化成 `[BLOCK_N]` 一维向量；乘在 `tl.dot` 之后（`[BM,BN]` 累加器）而不是
  dot 之前（`[BN,BK]` 权重），每步少 4K 次 fp16 乘 —— down_proj（K=8960）因此快 12~31%。
- **tile 按 M 选型、bias 融进 epilogue**（省每层一次加法 kernel）。选型来自
  **CUDA Graph 捕获计时**的 sweep：`M≤16 → (16,32,128)`、`M≤128 → (32,32,128)`、
  `M>128 → (32,32,128, num_stages=2)`。关键是 **BLOCK_N 要窄**——decode 时只有 N 方向
  能提供足够 tile 铺满 80 个 SM（o_proj/down_proj 的 N=1536：BN=128 只有 12 个 CTA，
  BN=32 有 48 个）。gate_up（N=17920）试过 BN=64，端到端反而慢 10%，已退回。

单 kernel 实测（`benchmarks/bench_w4a16_kernel.py`，纯 GPU 时间，CUDA Graph 捕获）：

| 层（N, K） | M=1 | M=8 | M=32 | M=128 |
|---|---|---|---|---|
| qkv（2560, 1536） | **2.11×** | 1.37× | 1.57× | 0.95× |
| gate_up（17920, 1536） | **2.10×** | **2.58×** | **2.09×** | 0.78× |
| o_proj（1536, 1536） | 0.91× | 0.98× | 0.88× | 0.93× |
| down_proj（1536, 8960） | 1.09× | **1.29×** | 0.90× | 0.88× |

结论：**N 大的层（gate_up 占权重一半以上）w4a16 稳赢 2.1~2.6×，N 小的层基本打平**；
M≥128 的 prefill 是 compute-bound，fp16 tensor core 略胜。

**时间到底花在哪**（gate_up M=1 的探针实验，逐级加工作）：

| 阶段 | 耗时 | 含义 |
|---|---|---|
| 只读 int4 权重（同 tiling，sum 掉） | 18.3 µs | 774 GB/s（峰值 912 的 85%），访存没问题 |
| + 8 次移位 + 3 层 interleave | 20.1 µs | **解包只多 1.8 µs，几乎免费** |
| 完整 GEMM（+ trans + mma + scale） | 31.9 µs | 多出的 12 µs 全在 `tl.trans` + mma 路径上 |

→ decode 的瓶颈不是「解包太重」，而是 **fp16 张量要经 shared memory 重排才能喂 tensor core**。
Triton 的 `tl.dot` 只支持到 int8、发不出 `mma.sync`，所以按这条线索试了手写 CUDA C++ 的
int4 tensor core（下一节）。

### CUDA C++ int4 tensor core 原型（`mma.sync.m16n8k64.s32.s4.s4.s32`）

按探针结论，把 GEMM 换成手写 int4 mma（激活按 group 量化成 8bit、拆 hi/lo 两次 mma，
权重 nibble 原样进 B）。四轮迭代后（v5：激活量化拆独立 kernel + 主 kernel 无 smem/barrier
+ 双缓冲预取）仍**全面输给 Triton v3**——原型留在 `miniserve/quant/csrc/w4a16_gemm.cu`，
**未接入引擎**。详细见 [docs/benchmark.md](docs/benchmark.md) §5.1。

| 层（N, K） | M=1 Triton / CUDA | M=8 Triton / CUDA | M=32 Triton / CUDA |
|---|---|---|---|
| gate_up（17920, 1536） | **2.10×** / 1.70× | **2.58×** / 1.99× | **2.09×** / 1.70× |
| qkv（2560, 1536） | **2.11×** / 1.95× | 1.37× / 1.26× | 1.57× / 1.33× |
| down_proj（1536, 8960） | **1.09×** / 0.63× | **1.29×** / 0.71× | 0.90× / 0.54× |

（加速比 = fp16 cuBLAS 耗时 ÷ 本实现耗时，CUDA Graph 计时。均 cos=1.0000；
CUDA 版 maxdiff 0.05~0.17 vs Triton ≤0.016。）

原因：激活 8bit 拆 hi/lo 让指令数翻倍、M 大时先撞 compute；权重按 16B 读只填半个 32B
sector；N 小的层 CTA 数不足。要赢需要 cutlass 级别的 B 经 smem + `cp.async` 流水，
工程量与收益不成比例，**结论是保留 Triton v3 为默认路径**。

**诚实结论（写在 README 里，不粉饰）**：

- 量化 GEMM 本身**完全正确**（`w4a16_linear` vs `dequantize→F.linear` maxdiff ≤ 0.016，
  perplexity 37.3472 与改造前 37.3375 只差浮点求和顺序）。
- 但 **naive RTN 对称 int4 在这个模型上精度损失很大**：每层权重相对误差约 12.5%，
  28 层累积后 logits 余弦相似度 0.952，perplexity +23.7%，贪心输出几乎全变。
  把 group_size 降到 64/32 仍为 +22.8% / +17.6%；把 o_proj/down_proj 保留 fp16 能降到 +12.3%。
  → 这不是实现 bug，而是 **4bit 对称 RTN（无零点、无 Hessian 校准）的精度极限**，
  真正的 GPTQ/AWQ 用校准数据做误差补偿才能把损失压到个位数百分比。
- **量化模型也能走 CUDA Graph**：`w4a16_linear` 是 Triton kernel，形状在捕获时固定为
  `[N, K]`，按 batch size 分别捕图即可。w4a16 TPOT 44.79 → **5.22 ms（8.6×）**，
  吞吐 179.1 → **1231.6 tok/s（6.9×）**。
- **开图后 W4A16 反超 fp16 1.35×**（5.22 vs 7.05 ms）。这个方向是**修正过的**：
  旧 kernel（16×16×32 tile + 3D reshape 解包）时测得「fp16 快 1.64×」，据此一度写成
  「量化只对 memory-bound 有利、朴素 kernel 兑现不了」。换 v2/v3 kernel 后结论反转 ——
  真正的问题不是「量化不划算」，而是**旧 kernel 只有 12 个 CTA、带宽只跑到 ~190 GB/s**。
- **kernel 仍有 ~1.7× 的带宽余量**：同一套 tiling 只读权重能到 774 GB/s，完整 GEMM 只有
  446 GB/s —— 差在 `tl.trans` + mma 的 shared-memory 重排上（见上面的探针表）。
  手写的 int4 tensor core 原型（`mma.sync...s4`）**跑不过 Triton v3**（见上一节），
  所以默认路径保持 Triton；要打满带宽得走 cutlass 规模的工程。
- **TTFT 已追平 fp16（41.2 vs 42.5 ms）**：prefill 是 compute-bound，解包开销仍在，
  但比改造前（93.9 ms）已快 2.3×。
- **显存已经降到 ~1.1 GB**：`embed_tokens` + `lm_head` 都是 int8 per-row 了（O2）——
  RTN w4a16 权重 1090.3 MB，peak 从 1750 → **1527 MB**（−223 MB），ppl 37.234 → 37.2473
  （+0.04%）、TPOT 6.11 → 5.76 ms、吞吐 1308 → 1387 tok/s（见 `benchmark.md` §9.6）。
- **load_s 波动大**（fp16 2.5~8.1s、w4a16 0.6~9.4s，冷缓存），不要当结论。
- **基准环境提示**：这台机器的 GPU 上出现过第三方挖矿进程（`bzminer`），会把所有读数
  拖慢 2.6~3.3×。上表是在确认 `nvidia-smi` 干净（0% / 1MiB）后测的。

→ **量化故事讲完了**：GPTQ 校准已实现并实测 —— ppl 37.35（+23.7%）→ **30.64（+1.47%）**，
贪心一致 40/256 → **142/256**，见 `docs/benchmark.md` §9.1。

### Phase 9 可选项（3080Ti 实测）

| 项 | 结果 | 一句话 |
|---|---|---|
| **GPTQ 校准** | ppl +23.69% → **+1.47%**；贪心 40 → 142/256 | 精度问题解决，速度不变（5.15 ms） |
| **int8 KV cache** | KV 池 224 → **114 MB（−49%）**；TPOT 5.22 → 6.08 ms | 省一半 KV 显存，代价是 16% 延迟；ppl 不变 |
| **prefix cache** | 串行 TTFT 91.9 → **30.9 ms（2.97×）**；并发 **10.8×**、blocks_peak −82%；HTTP 共享前缀 **9~10.6×** | 512 token 共享前缀；输出逐字节一致；O6 补齐并发/HTTP 读数 + LRU 驱逐策略 |
| **投机解码** | α 0.60~0.71；vs eager **2.2×**（64 token 4.2×）、vs 开图基线 0.67~0.91（64 token 0.906） | 输出 4/4 逐位一致；三条前向全走 CUDA Graph + pending 拼接（q_len=γ+1）；仍**未超过纯开图逐 token**——分量实测瓶颈已转到 draft 单步 2.8ms（见 §9.4 诚实归因） |
| **混合 step 图化（O4）** | TTFT 27~37 → **0.8~1.2 ms（24~38×）** | 含 prefill 的 step 也进 CUDA Graph（T 分桶 + 静态 `sidx`/`last_indices`）；b1/4/8/16 无回退，吞吐 +2~5.5% |

所有脚本都在 `benchmarks/` 下（`bench_prefix_cache.py`、`bench_speculative.py`、
`bench_quant.py --kv-dtype int8`、`scripts/gptq_calibrate.py`），详见
[docs/benchmark.md](docs/benchmark.md) §9。

## Phase 7：varlen prefill attention kernel

Phase 6 的压测把最大的一块瓶颈量出来了：**32 并发 TTFT 2765.9ms**，几乎随并发线性增长。
根因不是调度也不是 HTTP，而是 `forward_packed` 里「只有纯 decode 才走 flash kernel」——
含 prefill 的 step 一律回退成 `for seq in seqs: caches[i].update(...) + attention(...)`，
即 32 条 × 28 层 = **896 次 materialize（把 KV 从块池拷出来）+ 896 次 torch matmul**。

`ops.paged_varlen_attn` 把它压成一个 kernel：

- grid `(T, n_head)`，每个 program 负责「1 个 token × 1 个 head」，沿 causal 范围内的
  KV block 走 online softmax（fp32），**按 `block_table` 直接读分页 KV，不 materialize**；
- 两个 mask 缺一不可：`key_pos <= q_pos`（causal，必须用 **seq 内绝对位置**，
  不能用 `triu` 的相对偏移，因为一个 packed 张量里各 seq 的 q_len 不同）+
  `key_pos < seq_len`（屏蔽 chunked prefill 尾块里上一轮残留的旧 KV）；
- 写入侧同样去循环：所有 token 的 `(物理块, 块内槽位)` 在层循环外一次算好，
  层内只剩一次 `pool.keys[layer, wb, ws] = k`；
- 三条路径分工：全 decode → `paged_flash_decode`（split-KV）；含 prefill →
  `paged_varlen_attn`；CPU/关 Triton/非分页 → 原 `update + attention`（消融基线不变）。

效果（同机同脚本，见上节表格）：**32 并发 TTFT 2765.9 → 206.3 ms（13.4×）、
吞吐 243.3 → 588.6 tok/s（2.4×）、TPOT p99 128.0 → 50.6 ms**（prefill 挤占 decode
预算的长尾一起消失）。与 vLLM `--enforce-eager` 的差距从 15× 收窄到 1.16×。
设计与踩坑见 [docs/design.md](docs/design.md) Phase 7。

### O8（roadmap）：tiled varlen prefill kernel —— 长 prompt 再加速

上面这版 varlen kernel 每个 program 只算 1 个 query token（`BLOCK_M=1`）：K/V 每块被
`n_head` 个 program 重复读、也没用上 `tl.dot` 的 tensor core，prompt ≥1k token 时算术强度低。
O8 新增 `ops._varlen_attn_tiled_kernel`：grid `(n_tiles, n_head)`，一个 program 算
`[BLOCK_M=64, head_dim]` 的 Q tile（`tl.dot` fp16 输入 / fp32 累加，tile 永不跨 sequence），
tile 表 `build_varlen_tiles` 在 host 侧算好；eager 路径 `max(q_lens) >= 64` 自动走 tiled，
短 prompt 仍逐 token；CUDA Graph 混合图有定长 tile 表静态 buffer（`MixedBatchGraph.set_tiles`），
`VerifyGraphRunner` 保持逐 token。

效果（3080Ti，Qwen2.5-1.5B-Instruct fp16，单条长 prompt prefill step）：prompt 1024 →
**165.3 → 62.6 ms（2.64×）**，prompt 2048 → **530.1 → 115.7 ms（4.58×）**；op 级单算子
seq_len 1024 → **4.499 → 0.323 ms（13.9×）**。`tests/test_ops.py` 新增 4 例（多 tile 长
q_len 混合 prefill/decode、自动选型、int8 KV、tile 表布局），3080Ti 全量 **95 passed**。
详见 [docs/roadmap.md](docs/roadmap.md) §2.13 / [docs/benchmark.md](docs/benchmark.md) §9.8。

### O9（roadmap）：杂项三项 —— 非 2 次幂算子 / swap 抢占 / 多请求投机

- **非 2 次幂 head_dim / block_size 走 Triton**：`ops._next_pow2` 补齐 `BLOCK_D /
  BLOCK_SIZE`，kernel 用 `BLOCK_D_PAD / BLOCK_T`（真实长度）mask 所有 load/store
  （`PART_ACC` 的 store 不 mask 会越界写）；`apply_rope` 的 `HALF` 同样补齐。
  以前 `head_dim` 不是 2 的幂（如 80）整段注意力回退 torch，现在照走 Triton。
- **preemption 支持 swap**（`SchedulerConfig.enable_swap`，默认 False 仍是 recompute）：
  `SequenceKVCache.swap_out/swap_in` + `SwappedKV` 把 KV 挪 CPU 保留进度，
  重新调度时拷回。
- **投机解码多请求**：`SpeculativeDecoder.generate_batch(prompt_list, ...)` ——
  每个 seq 独立猜/接受/回滚，target 验证步合并成一次 packed varlen 前向
  （`forward_packed(..., return_all_logits=True)`）。
- 测试新增 `test_ops.py` +5 / `test_continuous_batching.py` +3 / `test_speculative.py` +2，
  3080Ti 全量 **104 passed**；详见 [docs/roadmap.md](docs/roadmap.md) §2.14。

## Phase 8：decode CUDA Graph

Phase 7 之后 TTFT 压到 206ms，但 **TPOT 还卡在 45~49ms** —— 而 1.5B fp16 权重 3.3GB ÷
912GB/s 的带宽下限是 **3.6ms/token**。差距不在 GPU：eager 下每个 step 要从 Python 构建
28 层 × 十几个算子的 launch（RMSNorm / linear / RoPE / KV 写入 / flash-decode / SwiGLU…），
加上每 step 拼 block_table、N 条 seq 各一次 `apply_sampling().item()` 的 GPU→CPU 同步，
CPU 侧要 30ms+，GPU 反而在等 CPU。

`miniserve/engine/cuda_graph.py::CudaGraphRunner`：

- **按 batch size `1..max_num_sequences`（默认 32）各捕获一张 decode 图，不 padding**；
  32 张图共享一个 `torch.cuda.graph_pool_handle()` memory pool 和同一条捕获流，
  额外显存只有 pinned host buffer + 一份共享静态 logits（~10MB）。
- **静态输入 buffer**（`input_ids / positions / block_tables / seq_lens / write_block /
  write_slot`）：replay 前写 pinned host buffer，`copy_(non_blocking=True)` 异步 H2D
  排进同 stream，接着一次 `graph.replay()`。
- **消除 host 同步**：`paged_flash_decode` 新增 `max_blocks` 参数，跳过 `seq_lens.max().item()`
  （捕获时会报错、且结果随数据变化）；传入静态 `max_blocks = max_model_len // block_size = 256`，
  split 数固定为 8/32，kernel 仍按每条 seq 的真实 `seq_len` 截断。
- **host 侧状态在图外推进**：块申请在 replay 前做完，`c.seq_len` 由 runner 在 replay 后推进；
  `forward_packed(..., static_decode=dict)` 跳过块表构建与 seq_len 推进。
- **采样批量化**：全 greedy 时一次 `logits.argmax(dim=-1).tolist()` 取回所有 token
  （原来每条 seq 一次 `.item()`）。
- `EngineConfig.use_cuda_graph` 默认开启（CUDA + Triton 时）；`--no-cuda-graph` 可关图做消融。
  捕获/初始化失败会逐 batch 降级回 eager，不会让服务起不来。
- **W4A16 量化路径也支持**：`w4a16_linear` 的 Triton kernel 形状 `[N, K]` 在捕获时固定
  （按 batch size 分别捕图），图开关不改输出。实测 w4a16 TPOT 44.8 → **5.22 ms（8.6×）**、
  吞吐 179.1 → **1231.6 tok/s（6.9×）**；开图后 w4a16 比 fp16 快 **1.35×**
  （5.22 vs 7.05 ms，kernel 把 gate_up 的 decode GEMM 做到 fp16 的 2.1~2.6×，
  详见 [W4A16 量化](#w4a16-权重量化phase-5) 一节）。

**实测**（3080Ti，1.5B fp16，同脚本开/关图对比）：

| 指标 | 关图（Phase 7） | 开图（Phase 8） | 变化 |
|---|---|---|---|
| 引擎内 b1 / b4 / b8 / b16 TPOT | 34.3 / 37.1 / 37.5 / 38.4 ms | **5.8 / 6.8 / 7.1 / 7.5 ms** | 5.1~5.9× |
| 引擎内 b8 吞吐 | 179.8 tok/s | **821.7 tok/s** | 4.6× |
| 引擎内 b16 吞吐 | 262.0 tok/s | **1208.6 tok/s** | 4.6× |
| 消融 b8（eager → graph） | 38.6 ms / 207.9 tok/s | **7.0 ms / 990.2 tok/s** | TPOT 5.5× |
| HTTP 32 并发 TPOT p50 | 44.8 ms | **10.8 ms** | 4.1× |
| HTTP 32 并发吞吐 | 633.5 tok/s | **1805.3 tok/s** | 2.85× |
| HTTP 1 并发吞吐 | 27.5 tok/s | **133.0 tok/s** | 4.8× |
| 峰值显存（b8） | 3654.8 MB | 3672.9 MB | +18 MB |

TPOT 从 ~38ms 首次逼近 3.6ms 的带宽下限（1.6×，vLLM 默认 6.5ms 是 1.8×）。
与 vLLM 默认（2960.6 tok/s @ 32 并发）的差距从 5.0× 收窄到 1.64×，剩下的来自
torch.compile 融合、prefix cache、调度细节等工程深度。设计与已知不足见
[docs/design.md](docs/design.md) Phase 8。

## Serving 层与 HTTP 并发曲线（Phase 6）

`miniserve/server/`：FastAPI + SSE 的 OpenAI 兼容子集（`/v1/chat/completions`、
`/v1/completions` 的 `stream=true/false`、`/health`、`/v1/models`、`/metrics`）。
chat 支持 `stop`、`logprobs` / `top_logprobs`、`tools`（function-calling）；completions
支持 `stop` 与 `logprobs`；`tool_choice` 支持 `auto` / `none`；pending 队列满时返回 429。关键设计：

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

实测（RTX 3080Ti，1.5B fp16，32 条聊天请求，max_tokens=32，流式 SSE，warmup=1，取 2 轮中较快一轮）。

**Phase 8（decode CUDA Graph）之后**：

| 并发 | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | e2e p50 (ms) | 吞吐 (tok/s) |
|---|---|---|---|---|---|---|
| 1 | 41.0 | 43.7 | **6.4** | 6.5 | 241.2 | **133.0** |
| 4 | 73.7 | 81.4 | **7.8** | 8.8 | 316.3 | **402.2** |
| 8 | 80.8 | 96.5 | **8.5** | 9.5 | 347.9 | **726.9** |
| 16 | 122.7 | 148.8 | **9.7** | 11.4 | 424.8 | **1179.9** |
| 32 | 204.6 | 210.8 | **10.8** | 13.7 | 548.7 | **1805.3** |

关掉 CUDA Graph（`--no-cuda-graph`，即 Phase 7 结束时的读数，`http_no_cuda_graph.json`）：

| 并发 | TTFT p50 (ms) | TPOT p50 (ms) | e2e p50 (ms) | 吞吐 (tok/s) |
|---|---|---|---|---|
| 1 | 39.0 | 36.1 | 1160.9 | 27.5 |
| 4 | 75.8 | 39.6 | 1305.1 | 97.7 |
| 8 | 83.5 | 40.6 | 1340.3 | 188.6 |
| 16 | 122.5 | 43.6 | 1472.5 | 345.6 |
| 32 | 210.1 | 44.8 | 1604.8 | 633.5 |

**Phase 8（CUDA Graph）前后对比**（同机同脚本，先把图关掉再跑图）：

| 并发 | TPOT p50 前 → 后 | 吞吐 前 → 后 | e2e p50 前 → 后 |
|---|---|---|---|
| 1 | 36.1 → **6.4**（5.6×） | 27.5 → **133.0**（4.84×） | 1160.9 → 241.2 |
| 4 | 39.6 → **7.8**（5.1×） | 97.7 → **402.2**（4.12×） | 1305.1 → 316.3 |
| 8 | 40.6 → **8.5**（4.8×） | 188.6 → **726.9**（3.85×） | 1340.3 → 347.9 |
| 16 | 43.6 → **9.7**（4.5×） | 345.6 → **1179.9**（3.41×） | 1472.5 → 424.8 |
| 32 | 44.8 → **10.8**（4.1×） | 633.5 → **1805.3**（2.85×） | 1604.8 → 548.7 |

TTFT 几乎不变（prefill step 不走图，符合预期）；TPOT 从「随并发涨到 45ms」
变成 6.4→10.8ms 平缓上升，e2e 缩短 3~5 倍。

**Phase 7（varlen prefill attention kernel）前后对比**（同机同脚本）：

| 并发 | TTFT p50 前 → 后 | 吞吐 前 → 后 |
|---|---|---|
| 1 | 107.8 → **39.0**（2.8×） | 26.1 → 27.3 |
| 4 | 398.7 → **77.2**（5.2×） | 79.5 → 97.5 |
| 8 | 742.5 → **83.8**（8.9×） | 125.5 → 193.1 |
| 16 | 1405.4 → **129.3**（10.9×） | 185.5 → 353.6 |
| 32 | 2765.9 → **206.3**（13.4×） | 243.3 → **588.6**（2.4×） |

**怎么读**：

- 吞吐从 Phase 6 的 27 → 589 tok/s（仅 Phase 7），再到 Phase 8 的 **133 → 1805 tok/s**；
  1 并发 TPOT 6.4ms 已逼近 3.6ms 带宽下限（1.8×），对比 vLLM 默认（4.9ms）。
- **Phase 7 消掉了 TTFT 的线性增长**（108 → 2766ms 变成 39 → 206ms）：根因是 prefill 的
  attention 走「按 sequence 的 Python 循环」—— 32 条 × 28 层 = 896 次 materialize
  （把 KV 从块池拷出来）+ 896 次 torch matmul，第一步就要 2.7 秒。Phase 7 把它换成
  `paged_varlen_attn`：整个 packed batch 一次 kernel（grid `(T, n_head)`），
  按 `block_table` 直接读分页 KV、不 materialize。
- **Phase 8 消掉了 TPOT 的 CPU 开销**：Phase 7 之后 TPOT 卡在 36~49ms，GPU 却在等 CPU
  （每步 28 层 × 十几个 launch + 构建块表 + N 次 `.item()` 同步）。把 decode step 录成
  CUDA Graph 后 TPOT 掉到 6.4~10.8ms，与 vLLM 默认的 4.9~6.5ms 只差 1.3~1.8×。
- **rps 视角**：并发 32 时 32 条 32 token 的请求 0.57s 内跑完（~56 请求/秒），
  并发 1 时 ~4.15 请求/秒。
- 与 `bench_engine.py` 的 miniserve-cb 数字不可直接横比：HTTP 走的是 chat template
  （prompt 更长，平均 60+ token vs benchmark 的 20~80）、且有 SSE/HTTP 与 tokenizer 开销。
  注：HTTP 的并发曲线是「32 条请求 + 信号量」，decode 时 batch size 会随请求完成在
  1..32 之间变化 —— 这正是按 batch 分别捕图（不做 padding）的价值。

## 三方对照：MiniServe vs vLLM（Phase 6/7/8）

同卡（3080Ti）、同模型（Qwen2.5-1.5B-Instruct fp16）、同 workload（32 条聊天请求，
max_tokens=32，流式 SSE）、同脚本 `benchmarks/bench_http.py`。

| 并发 | MiniServe（含 graph）<br>TTFT / TPOT / 吞吐 | vLLM `--enforce-eager`<br>TTFT / TPOT / 吞吐 | vLLM 默认（CUDA Graph）<br>TTFT / TPOT / 吞吐 |
|---|---|---|---|
| 1 | 41.0 / **6.4** / **133.0** | 77.4 / 34.5 / 27.6 | 21.1 / 4.9 / **182.9** |
| 4 | 73.7 / **7.8** / **402.2** | 118.5 / 35.6 / 102.9 | 34.2 / 5.4 / **624.5** |
| 8 | 80.8 / **8.5** / **726.9** | 126.8 / 35.9 / 206.3 | 46.4 / 5.6 / **1121.2** |
| 16 | 122.7 / **9.7** / **1179.9** | 146.4 / 37.6 / 391.6 | 82.4 / 5.8 / **1874.4** |
| 32 | 204.6 / **10.8** / **1805.3** | 177.6 / 37.4 / 750.7 | 122.7 / 6.5 / **2960.6** |

单位：TTFT p50 / TPOT p50（ms），吞吐 tok/s。

> 注：以上 HTTP 数据是 Phase 7/8 口径（平均 prompt ~60 token）；O8 的 tiled varlen kernel
> 只在长 prompt（max q_len ≥ 64）触发，这套 HTTP 曲线基本不受影响（见上文 O8 小节）。

**这组数怎么读（差距归因，不粉饰）**：

1. **并发 1 时 MiniServe 已是 vLLM(eager) 的 4.8×**：133.0 vs 27.6 tok/s，TPOT 6.4 vs 34.5 ms。
   两者唯一的差别就是 CUDA Graph —— 证明了 graph 确实是 decode 的 CPU-bound 根因。
2. **与 vLLM(eager) 全面反超**：32 并发 TTFT 204.6 vs 177.6（1.15×）、
   TPOT 10.8 vs 37.4（**3.45× 更快**）、吞吐 1805.3 vs 750.7（**2.4× 更高**）。
   Phase 7 之前 TTFT 是 2766 ms（15×），根因是 prefill 的逐序列循环，varlen kernel 修掉。
3. **与 vLLM 默认（含 CUDA Graph）的差距已收窄到 1.6~1.8×**：
   32 并发 TPOT 10.8 vs 6.5（1.67×）、吞吐 1805.3 vs 2960.6（0.61×，1.64× 差距）；
   1 并发 TPOT 6.4 vs 4.9（1.31×）。剩下的差距来自 torch.compile 算子融合、
   prefix cache、调度细节，以及 MiniServe 的图只覆盖纯 decode step。
4. **差距拆解**：Phase 4+7（Triton + varlen）把 b8 吞吐 43.7 → 207.9（4.76×）；
   Phase 8（CUDA Graph）再拉到 990.2（4.76×）；剩余 ~1.6× 是工程优化深度。
   **双方机制一致（Paged KV + continuous batching + chunked prefill + varlen attention +
   CUDA Graph），差的是打磨程度。**
5. 即使 vLLM 也只到 6.5 ms/token，离带宽下限 3.6 ms 还差 1.8× —— 3080Ti 上
   固定开销占比很大，这个量级差距是正常的。

详细的测法、口径与复现命令见 [docs/benchmark.md](docs/benchmark.md)。

## Non-goals

- 不做训练、分布式、多卡通信、MoE。
- 不重新实现 tokenizer（直接复用 HF `tokenizers` / `AutoTokenizer`）。
- 不做完整的 OpenAI 兼容面，只做 `/v1/chat/completions`、`/v1/completions` 的流式与非流式（含 stop / logprobs / tools）。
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
│   │   ├── cuda_graph.py      # Phase 8：CudaGraphRunner（按 batch size 捕获/重放）
│   │   ├── speculative.py     # Phase 9：SpeculativeDecoder（draft 猜 + target 验证）
│   │   ├── outputs.py         # GenerationOutput / StepResult
│   │   └── engine.py          # Phase 3 continuous batching LLMEngine
│   ├── quant/
│   │   ├── w4a16.py           # 量化打包/解包/反量化
│   │   ├── gptq.py            # Phase 9：GPTQ（Hessian 逆 Cholesky 误差补偿）
│   │   ├── kernel.py          # Triton 反量化 GEMM（w4a16_linear）
│   │   └── csrc/
│   │       └── w4a16_gemm.cu  # int4 tensor core（mma.sync）探索原型，未接入引擎
│   └── server/                # Phase 6 FastAPI + SSE
│       ├── runner.py          # 引擎独占线程 + 请求队列
│       └── api.py             # /v1/chat/completions（SSE）、/health、/v1/models
├── scripts/
│   ├── quantize_w4a16.py      # 离线量化脚本：RTN → w4a16.safetensors + meta
│   └── gptq_calibrate.py      # Phase 9：GPTQ 校准 → 与 RTN 同格式的目录
├── benchmarks/
│   ├── workload.py            # 固定 20 条中文 prompt，短/中/长三层
│   ├── bench_engine.py        # 统一计分板：hf / miniserve / miniserve-cb（--no-cuda-graph 可关图）
│   ├── bench_kv_memory.py     # naive vs paged 的 KV 显存实测
│   ├── bench_ablation.py      # Triton + CUDA Graph 消融（all_torch / all_triton_eager / all_triton_graph）
│   ├── bench_quant.py         # fp16 vs w4a16（ppl / 一致率 / 显存 / 吞吐，需分进程；--kv-dtype int8）
│   ├── bench_prefix_cache.py  # Phase 9：共享前缀的 TTFT / 块占用 / 输出一致性
│   ├── bench_speculative.py   # Phase 9：投机解码 α / 加速比 / 与基线逐位一致率
│   ├── bench_w4a16_kernel.py  # 单 kernel 微基准（4 个层形状 × M=1..512，CUDA Graph 计时）
│   └── bench_http.py          # HTTP 并发曲线（httpx + SSE）
├── tests/
│   ├── test_correctness.py    # 与 HF 的逐 logits / 逐 token 对齐
│   ├── test_paged_kv.py       # 分页 KV cache（12 用例）
│   ├── test_continuous_batching.py  # 调度 / 抢占 / 混批（14 用例）
│   ├── test_ops.py            # Triton 算子数值对齐（7 用例，需 GPU）
│   ├── test_quant.py          # 量化打包 / 精度 / Triton GEMM（6 用例）
│   ├── test_prefix_cache.py   # Phase 9：块共享 / 引用计数 / 峰值块占用（7 用例）
│   ├── test_server.py         # FastAPI / SSE / 并发批处理（4 用例）
│   ├── test_cuda_graph.py     # Phase 8：捕获/重放与 eager 一致（5 用例，需 GPU）
│   └── test_speculative.py    # Phase 9：投机解码与 target 贪心逐位一致（4 用例）
└── docs/
    ├── plan.md                              # 完整项目计划
    ├── design.md                            # 各阶段设计取舍、踩坑与已知不足
    ├── benchmark.md                         # 基准口径、三方对照数据、复现命令
    ├── roadmap.md                           # 待优化清单（问题/改进/预期/验收）+ 实验日志（问题→改进→结果）
    ├── week1_tech_summary.md                # 第 1 周技术总结（K1~K3 / Phase 0~2）
    └── interview_and_ai_infra_handbook.md   # 面试与 AI Infra 学习手册（速查、问答、5 周学习路径）
```

Phase 0~9 全部完成（含可选项：GPTQ 校准 / int8 KV / prefix cache / 投机解码）。
数据见 [docs/benchmark.md](docs/benchmark.md) §9；尚未收尾的缺口与后续优化安排见
[docs/roadmap.md](docs/roadmap.md)（历史缺口明细在 [docs/design.md](docs/design.md) 的「已知不足」里）。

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
# 3) continuous batching 计分板（Paged KV + 调度 + Triton + CUDA Graph）
python benchmarks/bench_engine.py --backend miniserve-cb --model <模型路径> \
    --batch 16 --num-gpu-blocks 512 --warmup 2 --repeats 3
# 关掉 CUDA Graph 做消融：加上 --no-cuda-graph

# 4) Triton + CUDA Graph 消融 / 量化精度对照（量化必须分进程跑）
python benchmarks/bench_ablation.py --model <模型路径>
python scripts/quantize_w4a16.py --model <fp16 模型路径> --out <w4a16 输出目录>
python benchmarks/bench_quant.py --tag fp16  --out benchmarks/results/quant_fp16.json
python benchmarks/bench_quant.py --tag fp16  --no-cuda-graph \
    --out benchmarks/results/quant_fp16_no_graph.json
python benchmarks/bench_quant.py --tag w4a16 --quant-dir <w4a16 输出目录> \
    --out benchmarks/results/quant_w4a16.json
python benchmarks/bench_quant.py --tag w4a16 --quant-dir <w4a16 输出目录> \
    --no-cuda-graph --out benchmarks/results/quant_w4a16_no_graph.json
python benchmarks/bench_quant.py --compare

# 5) 全部测试（GPU 上 51 passed；纯 CPU 上 39 passed / 12 skipped）
pytest tests/ -q

# 6) 起服务 + HTTP 并发曲线（--no-cuda-graph 可关图）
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

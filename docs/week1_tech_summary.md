# 第 1 周技术总结：推理基础与 KV Cache（K1~K3 / Phase 0~2）

> 范围：`docs/design.md` Phase 0/1/2 的设计与踩坑、第 1 周阅读材料（HF 生成博客、Lilian Weng *Attention? Attention!*、vLLM PagedAttention 博客、PagedAttention 原论文、*The Illustrated Transformer*）、`bench_kv_memory.py` 的 block_size 消融，以及两个检查点（roofline、为什么 12GB 卡必须分页）。
> 所有数字都可以在 `docs/design.md`、`docs/benchmark.md` 和 `benchmarks/results/*.json` 里复查。

---

## 0. 本周目标与验收

| 项 | 内容 |
|---|---|
| 阶段 | Phase 0（计分板）、Phase 1（手写 Qwen2 decoder）、Phase 2（Paged KV Cache） |
| 读 | HF 博客 *How to generate text*；Lilian Weng *Attention? Attention!*（attention / KV 部分）；vLLM 博客 *Easy, Fast, and Cheap LLM Serving with PagedAttention*；延伸：PagedAttention 原论文（SOSP 2023）、*The Illustrated Transformer* |
| 做 | 跑 `pytest tests/test_correctness.py tests/test_paged_kv.py -q`；改 `bench_kv_memory.py --block-size 16/32/64` 看块数与末块浪费；口算 28 层 × 2 KV 头 × 128 dim × fp16 × 4096 token 的 KV 显存 |
| 检查点 | ① 能画出 prefill vs decode 的 roofline 示意；② 能解释「为什么 12GB 卡必须分页」 |

---

## 1. 必背数字

### 1.1 硬件与模型

| 项 | 值 |
|---|---|
| GPU | RTX 3080 Ti 12 GiB，sm_86，显存带宽 **912 GB/s**，80 SM，无 FP8 |
| 模型 | Qwen2.5-1.5B-Instruct：28 层，hidden 1536，12 个 Q head / **2 个 KV head**，head_dim 128（GQA 分组 6，12/2），rope_theta 1e6 |
| fp16 权重 | 约 3.1 GB（1.54B × 2B；GPU 实测 peak allocated 3.32 GiB / reserved 3.47 GiB） |
| 带宽下限 | 3.1~3.3 GB ÷ 912 GB/s ≈ **3.4~3.6 ms/token**（decode 单步理论下限） |

### 1.2 KV 显存账本（能口算）

$$\text{KV/token} = 2(\text{K,V}) \times 28 \text{ 层} \times 2 \text{ KV 头} \times 128 \text{ dim} \times 2\text{ B} = 28\,672\text{ B} = \mathbf{28\ KiB/token}$$

| 量 | 数值 |
|---|---|
| 4096 token 一条请求 | 4096 × 28 KiB = **112 MiB** |
| 一个 block（block_size=16） | 16 × 28 KiB = **448 KiB** |
| 8 条真实请求 naive（按 4096 预留） | 2048 块 = **0.875 GiB** |
| 8 条真实请求 paged（按实际长度） | 33 块 = **0.014 GiB**，浪费 62×，省 **98.4%** |
| 512 块 KV 池 | **224 MiB**，支撑 16 并发（`baseline_miniserve-cb_b16`） |
| 11.36 GiB 空闲 | 约 26 600 块 ≈ 42.6 万 token |
| 自动估算 `num_gpu_blocks=0` | `free_bytes * 0.8 / bytes_per_block` → 会占 8.9 GB，所以 benchmark 必须显式 `--num-gpu-blocks 512` |

### 1.3 Phase 0 基线（batch=1 串行，20 条 prompt / 32 token，warmup=2 repeats=3）

| backend | TTFT (ms) | TPOT (ms) | 吞吐 (tok/s) | peak alloc (MB) |
|---|---|---|---|---|
| HF (sdpa) | 30.75 | 29.01 | 34.15 | 2974 |
| MiniServe 串行 SimpleKV | 29.99 | 27.25 | 36.26 | 3429 |
| MiniServe 串行 PagedKV(512) | 57.29 | 32.29 | 29.99 | 3646 |

- 27.25 ms ≈ 3.6 ms 下限的 **7.5×**，差距来自 PyTorch eager 逐层 kernel launch 和 attention 的 fp32 物化（`[b,h,q,kv]`）。
- **Phase 2 的分页反而更慢**（TTFT 30 → 57 ms，TPOT 27 → 32 ms）：`materialize()` 每层每步都要按块表 gather + reshape 拷贝一遍（28 层 × 每步一次）。分页的收益是**显存 62×**，不是速度；正确形态是后续 Phase 4 在 kernel 里按 `block_table` 直读。
- **结论**：分页是机制正确性/调度前提，速度收益要等 kernel 直读。

### 1.4 数值对齐判据（Phase 1 验收标准）

| 判据 | 数字 |
|---|---|
| fp32 0.5B prefill logits vs HF | max diff **3e-5** |
| fp32 0.5B greedy | **20/20** 逐 token 一致 |
| fp16 1.5B prefill logits | top-5 完全一致，max diff **0.021** |
| fp16 1.5B greedy | **17/20**，3 个差异全是 top1-top2 gap ≤ 0.0156 的并列位置 |
| tie 统计 | 320 个位置里 gap==0 有 4 个、≤0.0156 有 7 个（约 1%）→ 20/20 不现实 |
| bf16 CPU | 1.5B logits 差可达 1.0，greedy 7/20 → **CPU 只验证 fp32** |
| fp16 qk^T 溢出证据 | q absmax 103.88、k 319.25、fp16 raw score absmax **inf（198 个）**、fp32 score absmax 20460.7 |

验收判据应固定为：
- **fp32 下 20/20 完全一致**（证明实现正确）；
- **fp16 下 17/20，且差异全部落在 top1-top2 gap ≈ 0 的并列位置**（证明是 tie-breaking，不是逻辑错）。

---

## 2. 知识点

### 2.1 Prefill 与 decode 是两条路径

- **prefill**：`q_len = prompt 长度`，一次前向，需要 `[q_len, kv_len]` 的下三角 causal mask。
- **decode**：`q_len = 1`，**不需要 mask**（没有未来 token），每步只算新 token 的 Q/K/V 并追加进 cache。
- **KV cache 的动机**：无 cache 时第 t 步要重算前 t−1 步的 K/V，总复杂度 O(L²)；缓存后每步只算增量，总复杂度 O(L)。缓存的是 **K 和 V（不是 Q）**——Q 每步都是新的。
- **指标口径**（三条线不能混）：
  - TTFT：提交 → 首 token，包住 prefill 前后 `torch.cuda.synchronize()`；
  - TPOT：首 token 之后每步 decode 的平均耗时；
  - 吞吐：总输出 token / 总墙钟（含 prefill）；
  - 显存：`max_memory_allocated`（真实分配）和 `memory_reserved`（含缓存池）分开记；
  - warmup=2（丢前两轮），repeats=3 取中位数那一轮的逐请求明细。
- **为什么手写 prefill/decode 循环而不用 `model.generate()`**：`generate()` 内部混了采样、stop 条件和 processor，无法把首 token 与后续 token 切开计时。引擎自己在 `_generate_one()` 里打点返回 `ttft_ms/tpot_ms`，这也是 Phase 3 多请求共享一步时仍能算单请求 TTFT/TPOT 的前提。

### 2.2 Qwen2 decoder 实现要点（`miniserve/model/qwen2.py`）

- 不继承 `nn.Module`：权重就是 `dict[str, Tensor]`；loader 把 q/k/v 拼成一个 `qkv` 矩阵、gate/up 拼成 `gate_up`，减少一次 launch 和一次权重读。
- 数值必须升 fp32 的三处：
  1. **RMSNorm**：先 fp32 算 `mean(x²)` 与 `rsqrt(var+eps)`，再乘 weight；
  2. **softmax**：`F.softmax(..., dtype=torch.float32).to(q.dtype)`（fp16 softmax 在长序列丢尾部概率，argmax 偶发不同）；
  3. **RoPE**：`inv_freq` 用 fp32 算，先 `emb.cos()` 再 `.to(dtype)`（顺序必须与 HF 一致）。
- **注意 qk^T 要先升 fp32**：`torch.matmul(q.float(), k.float().transpose(2,3)) * scaling`。HF eager 在 fp16 下同样 NaN，sdpa 正常是因为 cuBLAS 内部 fp32 累积——不是实现写错，而是累加精度不等价。
- **Qwen2 架构细节**：q/k/v 投影有 bias（o_proj 没有）；`Qwen2Config` 没有 `head_dim` 属性要自己算 `hidden_size // num_attention_heads`；GQA `repeat_kv` 用 `expand + reshape`；`rotate_half = cat(-x2, x1)` 对应 `emb = cat(freqs, freqs)`。

### 2.3 RoPE（`RotaryEmbedding`）

- `inv_freq[i] = theta^(-2i/d)`，`i=0..d/2-1`（1.5B：`head_dim=128`，64 个频率，`i=0 → 1.0`，`i=63 → 1e-6`）。
- `cos_sin(positions, dtype)`：
  - `freqs = (inv_freq[None,:,None] @ positions[:,None,:]).transpose(1,2)` → `[B, q_len, d/2]`，等价于外积 `pos × inv_freq`；
  - `emb = cat((freqs, freqs), -1)` → `[B, q_len, d]`；
  - `cos/sin → .to(dtype) → unsqueeze(1)` → `[B, 1, q_len, d]`，在 head 维广播。
- 旋转由 `apply_rope` 的 `rotate_half` 完成：`out = x*cos + rotate_half(x)*sin`，等价于对每个 `(x_j, x_{j+d/2})` 做二维旋转 `[[cos,-sin],[sin,cos]]`。
- 关键性质：$q_p^\top k_m = (R_p q)^\top(R_m k) = q^\top R_{p-m} k$，只依赖相对距离。
- 工程点：`forward` 在进入 28 层循环前算一次 cos/sin，所有层共享；packed 路径传 `positions [T]`，每个 token 带自己的绝对位置；`_cache` 与 `max_position` 目前未被使用（死字段，无边界校验）；`ops.apply_rope` 的 Triton 版目前只在测试中使用，前向走的是 torch 版。

### 2.4 Paged KV Cache（Phase 2）

- 四层结构：`BlockAllocator`（deque free list，O(1) 分配/释放）→ `BlockTable`（逻辑块 → 物理块）→ `PagedKVCache`（唯一张量池 `[num_layers, num_blocks, block_size, n_kv_head, head_dim]`）→ `SequenceKVCache`（轻量视图：block_table + seq_len）。
- **按需分配**：`need = ceil(seq_end / block_size)`，写第 17 个 token 才申请第 2 块。
- **换 cache 不改模型**：`SequenceKVCache` 实现 `KVCacheProtocol`（`update` / `get_seq_length`），语义同 HF `DynamicCache`，`qwen2.py` 一行不改。
- **block_table 乱序**：materialize 要按块表顺序拼，测试 `test_materialize_follows_block_table_order` 守住（多一次 permute 会让 logits 差 0.37）。
- **已知不足**：块池自动估算占 8.9GB（应显式指定）；无引用计数（不能共享块做 prefix cache/beam）；无抢占/swap（池满直接 `RuntimeError`，是 Phase 3 的触发点）；`materialize()` 有拷贝。

### 2.5 踩坑记录（面试素材）

1. **`generate(pad_token_id=0)` 改写 attention_mask**：测试随机 token 里恰好出现 0，被当 padding，`position_ids` 跳过一个位置，logits 差 0.108（手写实现是对的，prefill 差 8.9e-8）。修法：测试用 `randint(1, vocab_size)` 并显式 `attention_mask=torch.ones_like(ids)`。
2. **`generation_config.json` 的 `repetition_penalty=1.1` 污染贪心基线**：HF `generate` 会继承，即使 `do_sample=False` 也先应用 `RepetitionPenaltyLogitsProcessor`；显式 `repetition_penalty=1.0` 后 0.5B fp32 20/20。教训：greedy ≠ argmax。
3. **fp16 qk^T 溢出**：raw score 到 2 万级，乘 1/√d 前就 inf，softmax 整段 NaN（layer 0）。修法：qk 升 fp32；推论是 softmax/残差累加等易溢处都该升 fp32。
4. **fp16 top1/top2 并列**：3/20 差异全部 gap≈0；HF 自己 prefill 与 generate 的 argmax 也不一致，属于不可复现 tie-breaking。
5. **bf16 在 CPU**：精度极差，不能作为验证环境，CPU 只能验证 fp32。
6. **Phase 2 `materialize()` 多一次 permute**：`keys[layer, blocks]` 已是 `[nb, block_size, n_kv, hd]`，再 permute 会交换 block_size/n_kv，logits 差 0.37。

---

## 3. 第 1 周消融实验

### 3.1 `block_size` 16/32/64：块数与末块浪费

数据来源：`bench_kv_memory.py`，8 条真实 prompt（`seq_lens = [54,68,77,46,55,80,39,56]`，共 **475 token**），Qwen2.5-1.5B 结构，28 KiB/token：

| block_size | paged 块数 | 预留 token | 末块浪费 | KV 显存 | 相对 naive 节省 |
|---|---|---|---|---|---|
| 16 | 33 | 528 | **53 tok**（3.3 块） | 0.014 GiB | 98.39% |
| 32 | 19 | 608 | **133 tok**（4.2 块） | 0.016 GiB | 98.14% |
| 64 | 11 | 704 | **229 tok**（3.6 块） | 0.019 GiB | 97.85% |

- 块数 ≈ $\sum \lceil len_i / bs \rceil$，随 bs 增大而下降（33 → 19 → 11）；
- 末块浪费随 bs 单调上升（约每条 `(bs−1)/2` 量级）；
- 节省率几乎不随 bs 变化，因为 naive 一直按 `max_model_len=4096` 预留；
- 脚本自身**不输出**“末块浪费”字段，需要自己算 `paged.tokens_reserved - sum(seq_lens)`。

**取舍**：小 block 碎片细、可分配粒度好，但块表长、kernel 块循环多；大 block 元数据少但尾块浪费大。16 是 vLLM 默认，也是本仓库默认。

### 3.2 naive vs paged（同一 workload）

| 方案 | 每条预留 | 总块数 | KV 显存 | 比值 |
|---|---|---|---|---|
| naive（max_model_len=4096） | 4096 token | 2048 | 0.875 GiB | 1× |
| paged（block_size=16） | 3~5 块 | 33 | 0.014 GiB | 省 62× / 98.4% |

### 3.3 fp32 vs fp16 对齐判据（“消融”精度）

- fp32：20/20 逐 token 一致（判据成立）；
- fp16：17/20，3 个差异全部落在 gap ≤ 0.0156 的并列位；统计 320 个位置中 gap==0 有 4 个、≤0.0156 有 7 个；
- 结论：对齐测试必须写清「差异必须落在 tie 区」，否则换卡/换 cuBLAS 就会“掉分”。

---

## 4. 两个检查点的标准答案

### 4.1 Roofline：prefill vs decode

$$\text{实际算力} \le \min\big(70\ \text{TFLOPS},\ 912\ \text{GB/s} \times \text{AI}\big),\quad \text{AI}=\frac{\text{FLOPs}}{\text{访存字节}}$$

- 拐点（ridge）≈ 70e12 / 912e9 ≈ **77 FLOP/byte**。
- 一次前向权重只读一遍，FLOPs ≈ 2·P·M（P=1.54e9，M=一次并行处理的 token 数），所以 **AI ≈ M**（权重流量主导）。

| 阶段 | M | AI | 落点 | 时间由谁决定 |
|---|---|---|---|---|
| decode b=1 | 1 | ≈1 | 带宽斜坡最左端 | 3.3GB ÷ 912GB/s ≈ 3.6ms/token 下限；实测 5.8ms（1.6×） |
| decode b=16 | 16 | ≈16 | 仍在斜坡但右移 16 倍 | 权重摊给 16 token，每 token 有效流量 ≈ 0.2GB；TPOT 7.5ms，吞吐 145→1208 tok/s |
| prefill M=512 | 512 | ≈512 | 越过拐点，贴算力平顶 | 2·1.54e9·512 ≈ 1.6 TFLOP ÷ 70 TFLOPS ≈ 23ms 算力 vs 3.4ms 访存 |

- 注意：短 prompt（M≈32）时 prefill 的 AI≈32 仍在带宽侧；只有 M 攒到 ~80 以上才真正算力受限。这解释了为什么仓库的 prefill attention 短 prompt 下不值得上 tensor core（K/V 每块被 `n_head` 个 program 各读一遍，算术强度低）。
- decode 优化方向是降访存（量化、大 batch、CUDA Graph 降 launch 开销）；prefill 优化方向是提升算力利用率（tensor core、融合 kernel、varlen 一次算完）。

### 4.2 为什么 12GB 卡必须分页

1. 12GB 里 fp16 权重占 ~3.3GB，激活 + CUDA Graph 私有池 + 中间张量 ~0.3~0.5GB（实测 peak alloc 3.65GB），**只剩 ~8GB 给 KV**；
2. 请求长度事先未知：按 `max_model_len=4096` 预留每条 112 MiB → 8 条就 0.875 GiB，而实际只用 0.014 GiB（**62× 浪费**）；按短预留则来长请求直接 OOM/拒绝；
3. 连续布局靠 `torch.cat` 增长：每步重新分配 + 拷贝整段，O(n²)，本来被带宽限制的 decode 更慢；释放后的空洞大小不一无法复用（外部碎片）；
4. 分页解法：KV 切成 448 KiB 固定块按需申请，`block_table` 映射，逻辑连续物理随意的，O(1) 回收复用，内部碎片每序列至多 1 块；
5. 省出的显存换来并发：并发从 1 到 16 → decode 的 AI 从 1 推到 16 → 权重读一次摊给 16 个 token → 每 token 有效带宽成本从 3.3GB 降到 0.2GB，吞吐 145 → 1208 tok/s。
6. 一句话：**roofline 上 decode 贴在 912 GB/s 斜坡（AI≈batch），分页让 12GB 卡养得起大 batch，从而把点往右推。**

---

## 5. 阅读材料知识点

### 5.1 HF 博客 *How to generate text*

- 自回归生成：每步 `logits → softmax → 选 token`；一次 `generate()` = 1 次 prefill + N 次 decode → TTFT/TPOT 的由来。
- 四种解码策略：
  - **greedy**：每步 argmax，确定但短视；fp16 并列时由实现决定；
  - **beam search**：保留 `num_beams` 条，score = Σ log p，带 length penalty、`early_stopping`、`no_repeat_ngram_size`；成本 ×beam，开放生成易变通用/重复，翻译摘要更合适，不保证全局最优；
  - **top-k**：每步只留概率最高的 k 个再采样；
  - **top-p (nucleus)**：留累积概率 ≥ p 的最小集合，自适应集合大小；`temperature` 调分布陡峭程度。
- **KV cache**：`use_cache=True` 返回 `past_key_values`，decode 只喂 `input_ids[:, -1:]`；缓存 K/V 不缓存 Q；decode 无需 mask。
- 和仓库对应：`SamplingParams` 只做 temperature/top-k/top-p；`generation_config.json` 的 `repetition_penalty` 坑。

### 5.2 Lilian Weng *Attention? Attention!*（attention / KV 部分）

- $\text{Attention}(Q,K,V)=\text{softmax}(QK^\top/\sqrt{d_k})V$：Q 查什么、K 索引标签、V 内容；decoder self-attention 里三者来自同一 hidden state 的三个投影，**缓存的是投影后的 K、V**。
- 除 $\sqrt{d_k}$ 的原因：点积方差随 $d_k$ 增大，softmax 饱和梯度消失；仓库里 scaling = 1/√128 ≈ 0.0884。
- Multi-head：h 组独立投影并行，concat 后乘 $W_O$；Qwen2.5-1.5B 是 12 头、$d_k$=128。
- GQA：2 个 KV 头被 12 个 Q 头共享（每组 6），KV 显存降到 MHA 的 1/6（28 KiB/token 而不是 168 KiB/token）。
- Mask：prefill `[q_len, kv_len]` 下三角；decode q_len=1 天然因果无 mask。
- 复杂度 O(n²·d)，也是 KV 显存线性增长与 FlashAttention 的动机。
- encoder-decoder cross-attention 的 K/V 来自编码器、可只算一次并缓存——KV cache 思想的源头。

### 5.3 vLLM 博客 *Easy, Fast, and Cheap LLM Serving with PagedAttention*

- 传统连续预留的问题：**预留浪费 + 内部碎片 + 外部碎片 + 无法共享**；论文数字：现有系统只把 **20.4%** 的 KV 显存用于真实 token，**60%~80% 被浪费**。
- PagedAttention：固定 size block（16 token），逻辑连续映射到任意物理块，`block_table` 映射；按需分配使内部碎片每序列 ≤1 块；**attention kernel 按 block_table 直读，不 materialize**（本仓库 Phase 2 的 materialize 是正确性优先的朴素实现）。
- 块共享：引用计数 + copy-on-write（parallel sampling / beam / 共享前缀）；抢占：swap 到 CPU 或 recompute（仓库 Phase 2 尚无抢占，池满抛 `RuntimeError`）。
- 论文结果：同延迟吞吐 **2~4×** 于 FasterTransformer / Orca；相对 HF **24×**、TGI **3.5×**；KV 浪费 60~80% → **<4%**。
- 和 continuous batching（iteration-level scheduling）结合。

### 5.4 PagedAttention 原论文（*Efficient Memory Management for LLM Serving with PagedAttention*，SOSP 2023）

**问题定义（为什么要做分页）**

- LLM serving 是 **memory-bound**：KV cache 在生成过程中动态增长、长度事先未知，且往往占掉显存大头。
- 现有系统（FasterTransformer、Orca 等）把每条请求的 KV 存成一段**连续**内存并按最大长度预留，造成三类浪费：
  1. **预留浪费（reservation）**：为未来 token 预留但最终没用到的槽位；
  2. **内部碎片（internal fragmentation）**：已分配区段内未用满的尾部；
  3. **外部碎片（external fragmentation）**：请求结束留下的空洞大小不一，无法被新请求复用；
  4. 此外连续布局下**无法共享**（parallel sampling、beam search、共享前缀各存一份）。
- 论文实测：现有系统里只有 **20.4%** 的 KV 显存真正存了 token 状态，**60%~80% 被浪费**。

**核心思想：把 OS 虚拟内存分页搬到 KV cache 上**

- KV 切成固定 token 数的 **block**（默认 16 token/块）；每条序列维护一张 **block table**：逻辑块号 → 物理块号；物理块**不必连续**。
- 块**按需分配**：写满一块才申请下一块，因此内部碎片每序列至多 1 块（最后一块未写满）；论文报告浪费降到 **<4%**。
- **PagedAttention kernel**：直接在 kernel 内通过 block table 读取 K/V 块，不把 KV 拼回连续内存（本仓库 Phase 2 的 `materialize()` 是正确性优先的朴素实现，Phase 4 的 flash-decoding 才对应这种直读）；kernel 需处理最后一块只写满部分的情况。
- **block size 的折中**：块小 → 内部碎片小、但 block table 更长、kernel 每次要读的块更多；块大 → 反之。论文做了 block size 消融，16 是折中点（vLLM 与本仓库默认都是 16）。

**内存共享：引用计数 + copy-on-write（COW）**

- 多个序列可以指向同一批物理块，块上带**引用计数**；只有当某个序列要写入共享块时才复制出新块（COW），从而支持：
  - **parallel sampling**：同一 prompt 采样多条，prompt 部分的块共享；
  - **beam search**：各 beam 共享前缀块，分叉时才复制；
  - **共享前缀**（prefix caching）：相同系统提示词 / 长前缀的请求复用块。
- 本仓库 Phase 2 目前**没有引用计数**，块只能被单条序列独占（已知不足）。

**抢占（preemption）**

- 块池耗尽时调度器需要抢占某些序列，论文给了两种方式：
  1. **swap**：把被抢占序列的 KV 块换出到 CPU 内存，之后换回；
  2. **recompute**：直接丢弃其 KV 块，轮到时用已有 token 重新做一次 prefill（仓库 Phase 3 走的是 recompute 路线）。
- 抢占是「块不够」时的兜底；仓库 Phase 2 的 `BlockAllocator.allocate()` 满时直接抛 `RuntimeError`，就是留给 Phase 3 抢占接管的触发点。

**结果与影响**

- 同延迟下吞吐比 FasterTransformer / Orca 高 **2~4×**；相对 HF **24×**、相对 TGI **3.5×**（博客口径）；
- KV 显存浪费从 60~80% 降到 **<4%**；
- 与 **continuous batching（iteration-level scheduling）** 结合：调度器每步根据剩余块决定接纳/抢占哪些序列。

### 5.5 *The Illustrated Transformer*（Jay Alammar）

**整体结构**

- 原论文是 **encoder-decoder**（seq2seq）：编码器 N=6 层、解码器 N=6 层，每层含两个子层（self-attention + FFN），各子层带**残差连接 + LayerNorm**。
- 输入 = token embedding + **位置编码**（原论文用正弦/余弦：$PE_{(pos,2i)}=\sin(pos/10000^{2i/d})$、$PE_{(pos,2i+1)}=\cos(\cdot)$）——Transformer 没有循环结构，必须显式注入位置信息。
- FFN：每个位置独立过一个两层线性（中间 ReLU），再经残差 + LayerNorm。

**Self-attention 的逐步拆解（必会）**

1. 每个 token 的 embedding 乘三个权重矩阵 $W^Q, W^K, W^V$ 得 q、k、v；
2. 打分：$\text{score}(i,j) = q_i \cdot k_j$；
3. 缩放：除以 $\sqrt{d_k}$（防止点积过大让 softmax 饱和、梯度消失）；
4. softmax 归一化成注意力权重；
5. 用权重对 v 加权求和得该位置的输出 z。
   矩阵形式：$Z = \text{softmax}(QK^\top/\sqrt{d_k})\,V$。

**Multi-head**

- h 组独立的 $W^Q_i, W^K_i, W^V_i$ 并行算 attention（不同头关注不同表示子空间 / 不同位置关系），各自得到 $Z_i$，**concat 后乘 $W^O$** 融合。
- 每个头的维度 $d_k = d_{model}/h$；这与 Qwen2.5-1.5B 的 12 头、$d_k$=128 一致。

**Decoder 的两个 attention（关键区别）**

- **Masked self-attention**：解码器只能看当前及之前的 token，实现方式是在 softmax **之前**把未来位置的 score 加上 $-\infty$（实现里常用 `-1e9`）再 softmax，使未来位置权重为 0。这正是本仓库 prefill 的 `[q_len, kv_len]` 下三角 causal mask；而 decode 时 q_len=1、没有未来位置，天然因果，**不需要 mask**。
- **Encoder-decoder attention（cross-attention）**：Q 来自 decoder 当前层，K/V 来自 encoder 的输出——K/V 只算一次、所有解码步复用，这就是 KV cache 思想的源头（也是本仓库 decoder-only 只缓存 self-attention 的 K/V 的对照）。

**输出与训练/推理**

- decoder 顶层输出 → linear 投影到词表 → softmax → 下一个 token 的概率分布；训练用 teacher forcing，推理自回归把输出接回输入。
- 原始 Transformer 是 encoder-decoder；**Qwen2 是 decoder-only**（只有解码器堆叠），并且把几个组件换掉了：

| 原始 Transformer | Qwen2.5（本仓库 `qwen2.py`） |
|---|---|
| LayerNorm | **RMSNorm**（fp32 算 `mean(x²)` 与 `rsqrt`） |
| ReLU 两层 FFN | **SwiGLU**：`down(silu(gate) * up)` |
| 正弦位置编码（加在 embedding 上） | **RoPE**（旋转 q/k，见 2.3） |
| MHA（Q/K/V 头数相同） | **GQA**（12 Q 头 / 2 KV 头） |
| encoder-decoder | decoder-only，无 cross-attention |

**读完后应能回答**

- 为什么 attention 要除以 $\sqrt{d_k}$？multi-head 相比单头多了什么能力？
- masked self-attention 的 mask 具体加在 softmax 之前还是之后？加什么值？
- encoder-decoder attention 的 Q/K/V 分别来自哪里？为什么说它的 K/V 可以缓存？
- 原始 Transformer 的哪些组件在 Qwen2 里被替换成了什么？

---

## 6. 命令与 CPU 运行说明

```bash
# 1) 对齐 + 分页测试（本机 CPU 实测：16 passed in 12.52s）
python -m pytest tests/test_correctness.py tests/test_paged_kv.py -q

# 2) 显存账本 block_size 消融（只能跑 config + tokenizer，不需要权重）
#    本机 ~/models/Qwen2.5-1.5B-Instruct-meta 下载的是 config.json + tokenizer（约 11MB）
for bs in 16 32 64; do
  python benchmarks/bench_kv_memory.py \
      --model ~/models/Qwen2.5-1.5B-Instruct-meta \
      --block-size $bs --out benchmarks/results/kv_memory_bs${bs}.json
done

# 3) 引擎内计分板（CPU 可跑通，需 --device cpu --dtype float32；结果不能与 GPU 对比）
python benchmarks/bench_engine.py --backend miniserve-cb --model <模型目录> \
    --device cpu --dtype float32 --batch 2 --num-prompts 2 --max-new-tokens 4 \
    --num-gpu-blocks 32

# 4) 3080Ti 上的 Phase 0 基线（benchmark.md 的口径）
for b in 1 4 8 16; do
  python benchmarks/bench_engine.py --backend miniserve-cb --model /root/models/Qwen2.5-1.5B-Instruct \
      --batch $b --num-gpu-blocks 512 --warmup 2 --repeats 3 \
      --out benchmarks/results/baseline_miniserve-cb_b${b}.json
done
```

CPU 运行要点：
- `bench_engine.py` / `bench_prefix_cache.py` 有 `--device`，需 `--device cpu --dtype float32`（fp16 在 CPU 支持差）；CUDA Graph 因 `device.type != "cuda"` 自动跳过，Triton 因 `x.is_cuda` 为假自动回退 torch；显存字段输出 `0.0`。
- `bench_quant.py` / `bench_ablation.py` / `bench_w4a16_kernel.py` 硬编码 `cuda`，CPU 跑不了。
- `bench_kv_memory.py` 是纯算术，唯一的 `torch.cuda.is_available()` 分支在最后一行，CPU 结果与 GPU 完全一致；缺的是最后一行的 GPU 空闲块数打印。
- 本机只有 config + tokenizer（无权重），只能跑 `bench_kv_memory.py` 和 pytest；推理类数据必须在 3080Ti 机器上复跑。
- `--out` 必须每次不同，否则默认都写 `benchmarks/results/kv_memory.json` 会互相覆盖。

---

## 7. 自检问题清单

1. KV cache 缓存的是哪两个张量？为什么 Q 不缓存？为什么 decode 不需要 mask？
2. 4096 token 的 1.5B 模型 KV 占多少？一个 block_size=16 的块多大？
3. TTFT / TPOT / 吞吐的定义各是什么？为什么不能直接用 `generate()` 计时？
4. 手写 attention 的哪几处必须升 fp32？fp16 下 qk^T 为什么会 NaN？
5. fp16 greedy 只有 17/20，怎么用数据证明这不是实现错误？
6. `RotaryEmbedding` 的 `inv_freq` 怎么算？为什么 `cat((freqs, freqs))` 能与 `rotate_half` 对上？
7. 为什么 Phase 2 的分页比 Phase 1 反而慢？收益体现在哪里？
8. 画出 3080Ti 的 roofline，标出 decode b=1、decode b=16、prefill M=512 三个点，并说明拐点怎么算。
9. 为什么 12GB 卡必须分页？不给分页会卡在哪一步、哪个数字上？
10. block_size 从 16 改到 64，块数和末块浪费怎么变？代价是什么？
11. naive 为什么浪费 62×？如果请求长度事先完全已知，还会需要分页吗？
12. `materialize()` 为什么每层每步都要拷贝？Phase 4 怎么消掉它？
13. PagedAttention 论文里的三类 KV 浪费分别是什么？block table 如何把内部碎片限制到 ≤1 块？
14. parallel sampling / beam search 共享块时为什么要引用计数 + copy-on-write？抢占的两种方式（swap / recompute）各适合什么场景？
15. *The Illustrated Transformer* 里 decoder 的 masked self-attention 具体在哪一步、加什么值来实现因果？encoder-decoder attention 的 Q/K/V 各来自哪里？
16. 原始 Transformer 的哪些设计在 Qwen2 里被换掉了（LayerNorm→RMSNorm、ReLU FFN→SwiGLU、正弦位置编码→RoPE、MHA→GQA、encoder-decoder→decoder-only）？

---

## 8. 与后续阶段的衔接（仅参考，不在第 1 周要求内）

| 阶段 | 关键读数/机制 |
|---|---|
| Phase 3 continuous batching | token budget 2048、chunked prefill 512、抢占（recompute） |
| Phase 4/7 Triton kernel | flash-decoding、varlen prefill；b16 TTFT 830.6 → 40.1 ms（20.7×） |
| Phase 8 CUDA Graph | TPOT 34.3 → 5.81 ms（b=1，5.9×）；吞吐 29 → 145 tok/s（5.0×）；峰值显存 +18MB |
| 消融主线 `all_torch → all_triton_eager → all_triton_graph`（b=8） | TPOT 175.4 → 38.6 → 7.0 ms；吞吐 43.7 → 207.9 → 990.2 tok/s |
| W4A16 | fp16 开图 7.05ms → RTN 5.22ms（显存 −48%，ppl +23.7%）→ GPTQ 5.15ms（ppl +1.47%） |
| 投机解码 | α=0.71/0.65/0.60（γ=2/3/4），相对 eager 2.2×/4.2×，仍慢于纯开图（0.67~0.91） |

# MiniServe 设计说明（Phase 0 / Phase 1）

本文只记录**已经写完并能跑的部分**：为什么这么设计、口径是什么、踩了什么坑、已知不足。
后面每个 Phase 完成后追加对应小节。

硬件约束（RTX 3080Ti，sm_86，912 GB/s 显存带宽，12GB，单卡、无 FP8）在
[plan.md](plan.md) 第 1 节，这里不重复。

---

## Phase 0：计分板

### 为什么要先写计分板

后续所有「提升 X 倍」的说法都必须来自同一套口径。所以 Phase 0 的产出不是性能数字，
而是一份**字段结构固定的 JSON**，HF 基线和后面的 MiniServe / vLLM 都往里填。

### 指标口径

| 指标 | 定义 | 采集方式 |
|---|---|---|
| `ttft_ms` | 提交到拿到首 token | 包住 prefill 那一次 forward，前后 `torch.cuda.synchronize()` |
| `tpot_ms` | 首 token 之后每 token 的平均 decode 耗时 | 累加每步 decode 的耗时，除以 decode 步数 |
| `throughput_tok_s` | 总输出 token / 总墙钟时间（含 prefill） | 整轮 wall time |
| `e2e_ms_p50/p99` | 单请求端到端延迟的分位数 | 每请求 `ttft + decode` |
| `max_mem_mb` | `torch.cuda.max_memory_allocated()` | 每轮开始前 reset peak |
| `reserved_mb` | `torch.cuda.memory_reserved()` | 同上（含 PyTorch 缓存池，和 allocated 分开记） |

### 关键取舍：两个后端都手写 prefill + decode 循环

**不用 `model.generate()` 来测 HF 基线**。原因：

1. `generate()` 无法在循环外把首 token 和后续 token 分开，TTFT 只能拿 `e2e / n_tokens` 近似，
   口径就和后面自己写的引擎对不上。
2. `generate()` 内部还有 logits processor / stopping criteria 等额外开销，和「纯模型前向」不是一回事。

所以 `benchmarks/bench_engine.py` 里 HF 后端是：

```python
cache = DynamicCache()
logits = model(input_ids=input_ids, past_key_values=cache, use_cache=True).logits[:, -1, :]
# ttft 到此为止
while len(out) < max_new_tokens and not eos:
    logits = model(input_ids=next_tok, past_key_values=cache, use_cache=True).logits[:, -1, :]
    # 累加 tpot
```

MiniServe 后端则直接读 `GenerationOutput.ttft_ms / tpot_ms`，这两个字段由
`LLMEngine._generate_one()` 在引擎内部按上面同一口径打点。
**引擎自己返回时间戳**而不是让 benchmark 在外面猜，是后面做 continuous batching 时
仍然能算出「单个请求的 TTFT/TPOT」的前提（那时多个请求共享一个 step，外面已经没法分段了）。

### warmup 与重复

- `warmup=2`：前两轮整段跑完丢弃（触发 CUDA kernel 编译、显存池预热）。
- `repeats=3`：每轮跑全部 prompt，记录 wall time；取**中位数那一轮**的逐请求明细，
  而不是把所有轮混在一起算分位数。这样 `throughput` 和延迟分位数来自同一批样本。

### 已知不足

- 目前只跑了「串行单请求」路径（`batch_size` 实际没有把多个 prompt 拼成一个 batch 前向，
  只是按 chunk 串行调用）。Phase 3 的 continuous batching 会把这块补上。
- 延迟分位数用的是「取排序后第 `round(p/100*(n-1))` 个」，样本 20 条时 p99 ≈ 最大值，属于粗略估计。
- 没有测 KV cache 长度增长对 TPOT 的影响（应该作为单独一组实验，固定 prompt 长度、变输出长度）。

---

## Phase 1：手写 Qwen2 decoder

### 文件职责

| 文件 | 做什么 |
|---|---|
| `miniserve/config.py` | `ModelConfig`（从 `config.json` 读，兼容多模态模型的 `text_config` 嵌套）、`CacheConfig`、`SchedulerConfig`、`EngineConfig` |
| `miniserve/model/loader.py` | 读 safetensors（单文件或 `index.json` 分片），把 q/k/v 拼成 `qkv`、gate/up 拼成 `gate_up`，可选截断层数 |
| `miniserve/model/qwen2.py` | RMSNorm / RoPE / GQA attention / SwiGLU 的手写实现 + `SimpleKVCache` |
| `miniserve/sampling.py` | greedy / temperature / top-k / top-p |
| `miniserve/engine/engine.py` | 最简串行引擎：一个 prompt 一次 prefill，然后逐步 decode |

### 为什么**不继承 `nn.Module`**

权重就是 `dict[str, Tensor]`，前向自己写。好处：

- 权重布局完全可控：`qkv` 一个矩阵、`gate_up` 一个矩阵（少一次 kernel launch、少两张权重读）。
  如果用 `nn.Module`，要么改写 HF 的模块结构，要么前向得拆成三次 `F.linear`。
- 后面上 Triton kernel 时，`F.linear(x, weight)` 换成自己的 kernel 只需要改一行，不用绕过模块封装。
- 反过来说，代价是没有 `.to(device)` / `.parameters()` 这些便利接口，得自己管
  `self.weights = {k: v.to(device)}`。这个项目不需要训练，可控性比便利性重要。

### prefill 与 decode 分开两条路径

`forward(..., is_prefill=True/False)`：

- prefill：q_len = prompt 长度，需要 `[q_len, kv_len]` 的下三角 mask，只算一次。
- decode：q_len = 1，**不需要任何 mask**。

没有用 `F.scaled_dot_product_attention`：虽然它更快，但它是黑盒 ——
面试里「prefill 的 causal mask 怎么构造」「decode 为什么不用 mask」这两个问题
拿手写 `matmul + mask + softmax` 讲得干净得多。等 Phase 4 上 Triton 再换。

### 数值对齐：哪些地方必须用 fp32

这是 Phase 1 最容易翻车的地方。为了保证 fp16 下 greedy 逐 token 与 HF 一致：

1. **RMSNorm**：先把 x 转 fp32 算 `mean(x^2)` 和 `rsqrt(var + eps)`，再乘 weight
   （HF 的 `Qwen2RMSNorm` 也是这个写法）。fp16 直接算平方和在 hidden=1536 时容易溢。
2. **softmax**：`F.softmax(..., dtype=torch.float32).to(q.dtype)`。fp16 的 softmax 在
   长序列上会丢掉尾部的概率质量，导致 argmax 偶发不同。
3. **RoPE 的 freqs**：`inv_freq` 用 fp32 算，`cos/sin` 转 dtype 的时间点要和 HF 一致
   （先算 `emb.cos()` 再 `.to(dtype)`，不是先转 dtype 再 cos）。

### 对齐的关键细节（HF 的 Qwen2 与常见实现的差别）

- Qwen2/Qwen2.5 的**注意力层有 bias**（`q_proj`/`k_proj`/`v_proj` 都有，`o_proj` 没有）。
  `ModelConfig.attention_bias` 默认 `True`。注意 `qkv_bias` 也是沿 dim=0 拼接后再切开。
- MLP 无 bias：`down_proj(silu(gate) * up)`。
- GQA：`num_key_value_heads=2`，`num_attention_heads=12`，`n_rep = 6`。
  `repeat_kv` 用的是 `expand + reshape`（不复制内存，但 reshape 会拷贝一次）。
- **`Qwen2Config` 没有 `head_dim` 属性**（transformers 4.57.1 实测），
  必须自己算 `hidden_size // num_attention_heads`。
- `RoPE` 的 `rotate_half` 是 `cat(-x2, x1)`，对应 `emb = cat(freqs, freqs)`。

### `SimpleKVCache` 的接口设计

故意让它继承一个只有两个方法的 `KVCacheProtocol`：

```python
class KVCacheProtocol:
    def update(self, key, value, layer_idx) -> (k, v): ...
    def get_seq_length(self) -> int: ...
```

这两个方法就是 HF `DynamicCache` 的语义。Phase 2 的 `PagedKVCache` 只要实现同样的接口，
`qwen2.py` 一行都不用改 —— 这是「换 cache 而不改模型」的关键。

`SimpleKVCache` 用 `torch.cat` 每次拼接，复杂度 O(n^2) 拷贝，**只是正确性参考实现**，
不是给性能用的。这也是 Phase 2 要做 Paged KV 的直接动机。

### 踩过的坑：`generate(pad_token_id=0)` 会改写 attention_mask

测试里用随机 token id 构造 prompt，`pad_token_id=0`，结果 **prompt 里恰好出现了 token 0**，
HF `generate` 把它当成了 padding：

```
position_ids    = [[0, 1, 2, 3, 4, 5, 1, 6]]
attention_mask  = [[1, 1, 1, 1, 1, 1, 0, 1]]
```

位置编码因此被改成了「跳过那个位置」，logits 和直接 `hf(input_ids=ids)` 差了 0.108，
于是 greedy 测试挂掉。而手写实现本身是对的（prefill logits 差 8.9e-8）。

**这不是 bug，是测试构造问题**。修法：测试里用 `randint(1, vocab_size)` 避开 pad id，
并且显式传 `attention_mask=torch.ones_like(ids)`。
顺带学到一个真实行为：**HF `generate` 会用 `pad_token_id` 在你传的 prompt 里找 padding**，
所以线上服务里如果 prompt 含 pad id 而又没传 attention_mask，结果就会被悄悄改掉。

### 踩过的坑：`generation_config.json` 里的 `repetition_penalty` 会污染贪心基线

在真实 Qwen2.5 上做对齐时，fp32 下 logits 与 HF 完全一致（max diff 3e-5），
但端到端 greedy 只有 3/20 对得上。根因是 Qwen 官方 `generation_config.json` 里写了：

```json
{ "repetition_penalty": 1.1, "temperature": 0.7, "top_p": 0.8, "top_k": 20 }
```

`hf.generate(do_sample=False)` 会**继承这份配置**，即使贪心也会先应用 `RepetitionPenaltyLogitsProcessor`。
而 MiniServe 的 `apply_sampling` 只做 temperature/top-k/top-p，不做重复惩罚 —— 于是比的是两套解码规则。
显式传 `repetition_penalty=1.0` 之后，0.5B fp32 在 20 条 prompt 上 **20/20 逐 token 一致**。

两个直接教训：
1. 对齐/基准测试里，HF 基线必须显式声明 `repetition_penalty=1.0`，不能依赖模型自带配置；
2. 这也说明「greedy ≠ argmax」——只要配置文件里有任何 logits processor，两者就不等价。
   后续若要支持 `repetition_penalty`，应在 `SamplingParams` 里加参数并在 `apply_sampling` 里实现，
   不能用 HF 的默认值当作「没有惩罚」。

另外注意：**CPU 上只能验证到 fp32**。bf16 在 CPU 的 matmul 精度极差（实测 1.5B 上 logits 差异可达 1.0，
greedy 只对 7/20），这是数值噪声而非实现问题；真正的 fp16/bf16 验证必须在 GPU 上做。


### 踩过的坑：fp16 下 qk^T 溢出 → layer 0 整段 NaN

第一次在 RTX 3080Ti 上跑 Qwen2.5-1.5B fp16 时，输出是 `[0, 0, 0, 0, ...]`，logits 里全是 NaN。
逐层插桩定位到 **layer 0 的 attention**：

```
q (pre-rope) absmax = 103.88
k absmax = 319.25
raw scores (fp16 matmul) absmax = inf, inf count = 198
fp32 scores absmax = 20460.7, inf = 0
```

qk^T 的原始分数能到 2 万量级，而 fp16 上限（65504）在乘以 `1/sqrt(d)` 之前就已被撑爆：
`torch.matmul(q, k^T) * scaling` 先 fp16 相乘溢出成 `inf`，再乘缩放还是 `inf`，softmax 出来整段 NaN。

**关键对照**：HF 自己的 `attn_implementation="eager"` 在 fp16 下**同样 NaN**，
只有 `sdpa` 正常（cuBLAS 的 fp16 GEMM 内部用 fp32 累积）。所以这不是「我们的实现写错了」，
而是「手写 matmul 没有沿用 cuBLAS 的 fp32 累积行为」。

修法：`torch.matmul(q.float(), k.float().transpose(2, 3)) * scaling`，softmax 本来就在 fp32，
权重乘 V 时 `attn_weights.to(q.dtype)` 已经转回 fp16。修复后 GPU 上 1.5B fp16 与 HF
top-5 完全一致（logits max diff 0.021，属 fp16 正常精度级别）。

**教训**：手写 attention 不能只看「数学上等价」，还要看「累加精度是否等价」；
fp16 有 inf 风险的地方（scale 前的 qk^T、softmax、残差累加）都应升 fp32。
这也是后面 Phase 4 写 Triton flash-decoding kernel 时必须在 kernel 内做 fp32 累加的原因。

### 踩过的坑：fp16 下 top1/top2 完全并列，greedy 会有 3/20 的 tie-breaking 差异

修完 NaN 后，1.5B fp16 的 20 条 prompt greedy 对齐是 **17/20**。查 3 个 mismatch 的分歧点，
发现它们全都是「并列」：

```
idx 7  step 6: ours top3=[37068, 29330, 278] vals=[22.125, 22.125, 18.781] gap=0.0
               hf   top3=[37068, 29330, 278] vals=[22.141, 22.141, 18.766] gap=0.0
idx 14 step 8: gap=0.0156
idx 19 step 13: gap=0.0
```

并且 `hf argmax == ref[step]` 是 False —— **HF 自己在同一前缀下的 prefill 前向和 generate 的 argmax 也不一致**。
原因：fp16 精度下两个候选 logit 恰好相等，argmax 取谁取决于实现细节（cuBLAS 的 kernel/归约顺序），
属于不可复现的 tie-breaking，不是逻辑错误。

统计 20 条 × 16 步 = 320 个位置，`gap == 0` 的有 4 个，`gap ≤ 0.0156` 的有 7 个（中位数 1.5938）。
即 **fp16 下大约 1% 的解码位置落在 tie 区**，这些位置上 20/20 的对齐要求不现实。

**判据改为**：
- **fp32 下 20/20 逐 token 完全一致**（已在 GPU 上验证，0.5B fp32 实测 20/20）→ 证明实现正确；
- **fp16 下 17/20，且 3 个差异全部落在 top1-top2 gap ≤ 0.0156 的并列位置** → 证明差异来自精度而非逻辑。

这个判据应该写进后续所有对齐测试的验收标准，否则每换一次卡/换一个 cuBLAS 版本都可能「掉分」。

### 已知不足（Phase 1 结束时的诚实清单）

- **串行**：一次只处理一个 sequence，`batch_size` 无意义。
- **KV cache 是 `torch.cat` 拼接**：显存不预分配、碎片化、O(n²) 拷贝。
- **无调度**：没有 waiting/running 队列、没有 token budget、没有抢占。
- **prefill 不做 chunking**：长 prompt 一次性前向，会 OOM。
- **attention 是朴素实现**：没有 flash attention、没有 split-KV，长 context 下显存和时间都不行。
- **权重没做量化**：fp16 加载，1.5B ≈ 3.1GB。
- **没有服务层**：只有 Python API，没有 HTTP。

### GPU 上已验证（RTX 3080Ti，2026-12-28）

环境：RTX 3080Ti 12GB（sm_86）、驱动 595.80、CUDA 13.2、torch 2.13.0+cu132、triton 3.7.1、
transformers 5.27.1。`/root/miniserve_env` 隔离 venv，模型在 `/root/models/`。

| 验证项 | 结果 |
|---|---|
| GPU 设备 / Triton 最小 kernel | 通过（Triton 编译链 OK） |
| Qwen2.5-1.5B fp16 权重上 GPU | 3.31 GiB，peak allocated 3.32 GiB / reserved 3.47 GiB |
| 1.5B fp16 prefill logits vs HF | top-5 完全一致，max diff 0.021 |
| **1.5B fp16 20 条 prompt greedy** | **17/20**，3 个差异全部是 top1-top2 gap ≈ 0 的并列位置 |
| **0.5B fp32 20 条 prompt greedy** | **20/20** 逐 token 完全一致 |
| 0.5B fp32 prefill logits vs HF | max diff 3e-5 |

**结论：手写 decoder 数值正确。** fp16 下的 17/20 是 tie-breaking，不是 bug（见上文两节）

---

## Phase 2：Paged KV Cache

### 为什么需要分页

Phase 1 的 `SimpleKVCache` 是 `[batch, n_kv_head, seq, head_dim]` 连续布局，
每步 `torch.cat` 拼一段。问题有两个层面：

1. **显存**：真实推理服务里每条请求的长度事先不知道。朴素做法是「每条请求按
   `max_model_len` 预留一整段」—— 4096 token 的 1.5B 模型一条请求就要 112 MiB KV
   （28 KiB/token）。8 条请求占 0.875 GiB，而实际只用了 0.014 GiB（**62 倍浪费**）。
   12GB 卡扣掉 3.3GB 权重后，naive 方案只能放 7~8 条并发。
2. **碎片**：`torch.cat` 每次增长都要重新分配 + 拷贝，O(n²)；而且不同请求释放后
   留下的空洞无法复用。

分页的解法：**把 KV 切成固定大小的块（block_size=16 token），按需申请**。
逻辑上连续的 token 可以落在任意物理块，靠一张 `block_table` 映射。
这就是操作系统虚拟内存的思路搬到 KV cache 上。

### 数据结构

```
BlockAllocator       全局空闲块池，deque free list，O(1) allocate/free
   └─ BlockTable     一条 sequence 的「逻辑块 i → 物理块号」列表
PagedKVCache         唯一的张量池 + allocator
   └─ SequenceKVCache  每条请求的块表视图（只有 block_table + seq_len）
```

拆成两层（`PagedKVCache` 池 + `SequenceKVCache` 视图）是为了 Phase 3：
continuous batching 时多个请求共享同一个池，各自只持有一个轻量的块表。

物理布局：

```
keys   [num_layers, num_blocks, block_size, n_kv_head, head_dim]
values [num_layers, num_blocks, block_size, n_kv_head, head_dim]
```

为什么把 `num_layers` 放在最外层：每层用 `keys[layer_idx, blocks]` 索引时
`layer_idx` 是标量、`blocks` 是列表，得到 `[nb, block_size, n_kv_head, head_dim]`
—— 一次高级索引拿完本序列所有块，省掉逐块循环。

### 按需分配

`update()` 里只做：

```python
need = blocks_for(seq_end, block_size)
while len(self.block_table) < need:
    self.block_table.append(pool.allocator.allocate())
```

写第 17 个 token 时才申请第 2 块；写完 16 个只占 1 块。
**这就是显存省的来源**（对比：naive 是 4096 token 一次预占 256 块）。

allocator 满时 `allocate()` 抛 `RuntimeError` —— 这是 Phase 3 抢占的触发点
（现在还没有抢占，会直接冒到这个异常）。

### 接口兼容：`qwen2.py` 一行都不用改

`SequenceKVCache` 实现了 `KVCacheProtocol`（`update` / `get_seq_length`），
所以 `Qwen2ForCausalLM.forward` 的调用方式完全不变。
这是 Phase 1 特意抽 `KVCacheProtocol` 抽象换来的 —— 「换 cache 而不改模型」。

### 踩过的坑：reshape 之前多做了一次 permute

第一版 `materialize()` 写成了：

```python
k = pool.keys[layer_idx, blocks]        # [nb, block_size, n_kv, hd]
k = k.permute(0, 2, 1, 3).reshape(...)  # ← 错！
```

`keys[layer_idx, blocks]` 的维度顺序**已经是** `[nb, block_size, n_kv, hd]`，
块内本来就是连续 token 的顺序，直接 `reshape(nb*block_size, n_kv, hd)` 即可。
多做一次 permute 会把 `block_size` 和 `n_kv` 交换，导致 logits 差 0.37（prefill）。

测试 `test_materialize_follows_block_table_order` 用**乱序块表**（物理块 5、2 分别存
逻辑块 0、1）专门守这个 bug：如果 materialize 不是按块表顺序拼接，token 序列就会错位。

### 为什么 Phase 2 反而更慢了

Paged 的 TTFT 57ms（Phase 1 是 30ms），TPOT 32ms（Phase 1 是 27ms）。原因是
`materialize()` 每层每步都要 `keys[layer, blocks]` gather 再 reshape **拷贝一遍**
（28 层 × 每步一次拷贝）。这是**为了先保证正确性的朴素实现**，分页本身的成本不是这个。

正确的做法（Phase 4 的 flash-decoding kernel）是**直接在 kernel 里按 `block_table` 读**，
不 materialize、不拷贝 —— 那才是分页的最终形态。

**结论：Phase 2 的收益是显存（0.875 → 0.014 GiB，62 倍），不是速度。**
一个机制不一定要立刻变快，它可能是后面调度/并行的必要前提 ——
没有 Paged KV，Phase 3 的 continuous batching 根本无从谈起（块无法动态分配/回收）。

### 显存账本

`benchmarks/bench_kv_memory.py` 的输出（Qwen2.5-1.5B fp16，8 条真实 prompt，
seq_len 39~80，block_size=16）：

| 方案 | 每条预留 | 总块数 | KV 显存 |
|---|---|---|---|
| naive（按 max_model_len=4096） | 4096 token | 2048 | 0.875 GiB |
| paged（按实际长度） | 3~5 块 | 33 | 0.014 GiB |

KV/token = 2 × 28 层 × 2 KV 头 × 128 head_dim × 2B = 28 KiB。16 token 一块 = 448 KiB。
空闲 11.36 GiB 可放 26600 块 ≈ 42.6 万 token。

### 已知不足（Phase 2 结束时）

- **块池是自动估算的**：`num_gpu_blocks=0` 时按 `free_bytes * 0.8 / bytes_per_block` 算，
  会占掉 8.9GB。实际使用时应该显式指定（benchmark 里用 `--num-gpu-blocks 512`）。
  Phase 3 会把这个估算改成「先加载权重，再按剩余显存分配」的条件式。
- **没有引用计数**：块只能被一条 sequence 独占，无法做 prefix cache / beam 共享。
- **没有 swap / 重算**：块池满了直接抛异常（抢占在 Phase 3）。
- **materialize 有拷贝**：见上，Phase 4 的 kernel 会消掉。
- **batch=1**：`SequenceKVCache` 只支持单序列；batch 前向留给 Phase 3。

---

## Phase 3：Continuous Batching

### 三个机制

**1. token budget 与 chunked prefill**

每个 step 有一个 token 预算（`max_num_batched_tokens=2048`）。decode 每条只花 1 个 token，
剩下的预算用来收 prefill。长 prompt 通过 `prefill_chunk_size=512` 切成多块跨 step 喂，
`num_computed_tokens` 记录「喂到哪了」。

为什么必须分块：一个 2000 token 的 prefill 一次算完要几十 ms，如果把同 step 里正在
decode 的请求全堵住，TPOT 会从 30ms 抖到 100ms+，P99 彻底没法看。分块后每个 step
的 prefill 只占预算的一部分，decode 的节奏不被打断。

**2. 抢占（recompute）**

`BlockAllocator.allocate()` 满时抛 `RuntimeError` —— Phase 3 在 `Scheduler.schedule()`
里先检查 `_fits(seq, num_tokens_after)`，不够就抢占。

实现的是 **recompute** 而不是 swap：释放块、`num_computed_tokens` 归零、退回 waiting。
因为 `token_ids = prompt_ids + output_ids` 是统一视图，重新 prefill 会自动把已生成的
token 一起再算一遍，结果与不抢占完全一致（测试 `test_preemption_keeps_correctness` 守着）。

swap（把块换到 CPU 内存）没有做 —— 需要额外的 pinned memory 与拷贝 kernel，
在 3080Ti 单卡上 recompute 更简单，代价是浪费一些算力；写进「已知不足」。

**3. 变长批（packed）前向**

`forward_packed(input_ids, positions, cu_seqlens, caches, last_indices)`：

```
所有 token 拼成 1D [T]：
  - embedding / RMSNorm / 线性层 / RoPE 一次算完（这才是 batching 的收益）
  - attention 按 sequence 循环：cu_seqlens 给出每条 seq 的 [s, e) 区间，
    各自用块表写自己的 KV、各自算 attention
  - lm_head 只对 last_indices 的 N 个位置算（省掉 prefill 中间位置的巨型 logits）
```

`last_indices` 的设计很关键：prefill 一条 500 token 的 prompt 只需要最后一个位置的
logits，如果全算 lm_head，`[500, vocab=151936]` 就是 150MB 的中间张量。只算 N 个位置 →N 行。

### 调度顺序：先 decode，后 prefill

`Scheduler.schedule()` 分三段：
1. running 的 decode（每条 1 token），块不够时先抢占
2. running 里还没喂完 prompt 的（续 chunk）
3. waiting 的新请求（按 chunk 收）

同一个 step 里混着 decode 与 prefill 是 continuous batching 的核心 ——
正是「continuous」这个词的意思：不等一批全部跑完，每个 step 都重新组批。

### 吞吐实测（3080Ti，1.5B fp16，20 prompt，32 new token，Phase 8 之后复测）

| 并发 | TTFT | TPOT | 吞吐 |
|---|---|---|---|
| 1 | 32.7 ms | 5.8 ms | 145.4 tok/s |
| 4 | 33.5 ms | 6.8 ms | 511.0 tok/s |
| 8 | 36.2 ms | 7.1 ms | 821.7 tok/s |
| 16 | 38.2 ms | 7.5 ms | 1208.6 tok/s |

对比 Phase 1 串行 36.3 tok/s → **33.3×**（16 并发 1208.6 tok/s）。
Phase 7 之后、Phase 8 之前（即关掉 CUDA Graph）的读数是
TTFT 32.2/32.8/34.8/40.4 ms、TPOT 34.3/37.1/37.5/38.4 ms、吞吐 29.0/107.3/179.8/262.0 tok/s。

**怎么读这组数**：

- **并发越高收益越大**：TPOT 在 1~16 并发之间几乎不变（5.8~7.5ms），说明 batched decode
  的每 token 成本被摊薄了。单并发 TPOT 5.8ms 已逼近 3.6ms 带宽下限（1.6×）。
- **TTFT 基本不随并发变化**（32 → 38ms）：Phase 7 之后 prefill 的 attention 是
  一次 varlen kernel，多收几条 prompt 不再线性叠加 28×N 次 matmul。
- **Phase 8 的 CUDA Graph 把 TPOT 从 ~38ms 压到 5.8~7.5ms**：Phase 7 结束时 TPOT 仍略高于
  Phase 1 串行（37ms vs 27ms），根因是 flash-decoding 的 split-KV 归约 + 每步 Python 侧重建
  `cu_seqlens`/`block_table` + 28 层逐算子 launch —— 即 CPU-bound；录成图后这些一起消失。

**优化前后对比**（同一组 batch，只改代码）：

| 版本 | batch=8 TPOT | batch=16 TPOT | batch=16 吞吐 |
|---|---|---|---|
| 向量化写之前（torch attention + 逐层 write） | 49.6 ms | 63.4 ms | 145.3 tok/s |
| 向量化写之后（flash-decoding decode 路径） | 36.7 ms | 37.6 ms | 193.0 tok/s |

也就是说批量越大、优化收益越明显（b16 吞吐 +33%，TPOT −41%）。

---

## Phase 4：Triton 算子

`miniserve/model/ops.py`，四个算子 + 等价的 torch 回退：

| 算子 | 做法 | 消融 |
|---|---|---|
| `rms_norm` | fp32 算方差，可选 fused residual（`x + residual` 与归一化一个 kernel） | 列入 all_triton 消融 |
| `silu_mul` | `silu(g)*u` 一个 kernel，省一个中间张量 | 同上 |
| `apply_rope` | half 旋转，一个 kernel 处理整批 | 同上 |
| `paged_flash_decode` | **split-KV flash decoding**，kernel 内按 `block_table` 读分页 KV，online softmax，各 split 归约 | 核心优化 |

### flash-decoding 的设计要点

1. **不再 materialize**：Phase 2 的 `SequenceKVCache.materialize()` 每层每步都要把整段 KV
   gather 出来（O(seq) 拷贝）。flash-decoding 直接在 kernel 里按 `block_table` 读块，
   拷贝没有了。
2. **split-KV**：decode 时 q 只有 1 个 token，整段 KV 的注意力是一次大矩阵向量乘。
   按 KV 的 block 维度切成 `n_splits` 份并行（每份算局部 `max/sum/acc`），
   第二段用 online softmax 合并（`m_max`、`exp(m - m_max)`、加权求和）。这是 vLLM
   FlashInfer 的核心策略。
3. **fp32 累加**：沿用 Phase 1 的教训，qk^T、softmax、acc 全在 fp32。
   Qwen2.5-1.5B fp16 的 q/k absmax 可达 100/300，fp16 会溢出成 inf → 整个 NaN。
4. **块表与长度在层循环外一次建好**：`block_table` 和 `seq_lens` 是变长数据，
   如果 28 层每层都 `torch.tensor(list)` 搬到 GPU，就是 28 次 host→device 同步 ——
   把 kernel 的收益吃掉。所以预先建好。
5. **decode 的 KV 写入向量化**：`write()` 原本是「每条 seq 每层一次 `copy_`」，
   并发 16、28 层 = 448 次 launch。改成一次向量化索引 `pool.keys[layer, write_block,
   write_slot] = k`（所有 seq 的 (block, slot) 一次写完）。

### 消融数据（3080Ti，batch=8）

| 配置 | TTFT | TPOT | 吞吐 |
|---|---|---|---|
| `all_torch`（关全部 Triton，走 materialize + torch attention） | 415.8 ms | 175.4 ms | 43.7 tok/s |
| `all_triton_eager`（全开 Triton，走 flash-decoding + varlen prefill，关图） | 33.9 ms | 38.6 ms | 207.9 tok/s |
| `all_triton_graph`（再加 Phase 8 decode CUDA Graph） | 35.1 ms | **7.0 ms** | **990.2 tok/s** |

**`all_triton_eager` vs `all_torch`：TPOT 4.54×，吞吐 4.76×，TTFT 12.3×**（Phase 7 之后复测，
`all_triton` 里含 varlen prefill kernel，所以 TTFT 的差距也被算进来了）。
**`all_triton_graph` vs `all_triton_eager`：TPOT 5.53×，吞吐 4.76×**（Phase 8 单变量收益）。
注意前两行对比同时变了「算子」与「attention 路径」（开 Triton 时走 flash，关时走 materialize），
所以它是「Phase 4 + Phase 7」的总体收益，不是单个 kernel 的消融。**单个 kernel 的消融**：
`tests/test_ops.py` 的 7 个测试逐个与 torch 比数值；性能上 `bench_ablation.py` 提供
「全关 / 全开 Triton（关图） / 再加 CUDA Graph」三档。

### 踩过的坑（Phase 4，都已修）

- **kernel 假设输入连续**：`ops.rms_norm` 的 kernel 里按 `row * stride` 寻址，3D 输入
  `[b, q_len, hidden]` 需要先 `view(-1, n)`；`ops.silu_mul` 的输入来自 `chunk(2, -1)`
  是**非连续切片**（行 stride 是 2 倍），kernel 按 1D 寻址会算错 → 统一 `contiguous()`。
  这个 bug 的表现是 `RuntimeError: Triton Error [CUDA]: an illegal memory access` 或
  输出乱码（重复 token）。
- **`PART_ACC`（4 维）与 `PART_M/PART_L`（3 维）stride 混用**：`acc_off` 与 `ml_off`
  分开计算。单 token 且 1 个 split 时恰好都为 0，所以看起来正常 —— 是多序列才暴露。
- **torch 回退路径与 kernel 语义不一致**：回退在 fp16 下做 `softmax` 与累加，
  kernel 在 fp32，diff 0.6~3.0。改成回退也走 fp32。
- **`ops.apply_rope` 的 cos/sin 形状**：`[T, 1, hd]` 的 `unsqueeze(1)` 要与 `[T, n_head, hd]`
  广播；回退与 kernel 的 half 旋转符号要一致（`x1*c - x2*s, x2*c + x1*s`）。

### 已知不足（Phase 4 结束时）

- ~~**flash-decoding 只覆盖「纯 decode」**（每条 seq 这 step 只喂 1 token）；
  prefill 与 chunked prefill 仍走 torch attention + materialize。~~
  → Phase 7 用 `paged_varlen_attn` 补上。
- ~~**`forward_packed` 里 prefill 的 attention 循环还在**~~ → 同上，已去掉。
  （`paged_flash_decode` 本身一直是「一次调用覆盖所有 seq/head/split」，问题在 prefill 路径。）
- ~~**没有 CUDA Graph**：每个 step 的 Python 侧开销（构建 cu_seqlens / block_table /
  调度）仍占一部分 TPOT。这是下一步最直接的优化。~~ → Phase 8 补上（TPOT 38 → 7ms）。
- **split 数固定 8**：没有根据 seq_len 自适应；短序列切太细反而有开销。
  （Phase 8 CUDA Graph 里更进一步：split 数按静态 `max_blocks=256` 固定成 8/32。）
- **RMSNorm 的 fused residual 版本还没接进模型**（`ops.rms_norm` 支持 residual 参数，
  但模型里仍分开调用）。接上能再省一点。

---

## Phase 5：W4A16 量化

### 格式

对称 int4，group_size=128，沿 K 维连续打包进 int32（8 个 int4 / int32）。

```
qweight  [out_features, in_features // 8]    int32
scales   [out_features, in_features // 128]  fp16
```

### 反量化 GEMM 的核心约束

**反量化必须融进 GEMM 的 K 维**，不能先反量化成 fp16 权重再 `tl.dot` ——
那样等于把权重又放大 4 倍写回显存，「权重 2B → 0.5B」的带宽收益全丢。
Triton `tl.dot` 要 fp16，所以 kernel 内：解包 int4 → 乘 scale（fp32）→ 转 fp16 → `tl.dot`。

### 精度与速度的实测（3080Ti，1.5B）

> 下表是 Phase 7 之后的读数（**eager，无 CUDA Graph**）。Phase 8 开图后的四格对照见本节末尾。

| 项 | fp16 | W4A16 |
|---|---|---|
| 权重张量总量 | 3.09 GB | 1.61 GB |
| load 后 peak alloc | 3796 MB | 1964 MB（**−48%**） |
| perplexity（固定中文文本） | 30.19 | 37.35（**+23.7%**） |
| 8×32 贪心一致 | — | 0/8 序列，40/256 token |
| TTFT（batch=8） | 33.5 ms | 102.7 ms |
| TPOT（batch=8） | 37.5 ms | 41.3 ms |
| 吞吐（batch=8，同 prompt 集） | 214.0 tok/s | 185.0 tok/s（−13.6%） |

**Phase 8（decode CUDA Graph）之后复测**：W4A16 的 decode 也能被捕获（`w4a16_linear` 的
Triton kernel 形状在捕获时固定为 `[N, K]`），图开关不改输出（两组 `outputs` 逐字节一致）。

| 配置 | TTFT (ms) | TPOT (ms) | 吞吐 (tok/s) | peak (MB) |
|---|---|---|---|---|
| fp16，关图 | 37.93 | 43.99 | 182.59 | 3796 |
| fp16，开图 | 42.53 | 7.05 | 955.11 | 3814 |
| w4a16，关图 | 40.19 | 44.79 | 179.12 | 1964 |
| w4a16，开图 | 41.17 | **5.22** | **1231.60** | 1982 |

（上表在确认 `nvidia-smi` 干净 —— 0% 利用率 / 1MiB 显存 —— 之后测得。这台机器的 GPU 上
出现过第三方挖矿进程 `bzminer`，会把所有读数拖慢 2.6~3.3×；第一版四格表就是被它污染的，
已作废。）

### kernel v2：把「解包」做到接近免费

v1（Phase 5 落地时）是 16×16×32 固定 tile + 按 k 元素取 int32（每个 int32 被读 8 次）
+ 逐元素 gather scale。v2 改了四处：

1. **按 int32 向量读 + 寄存器解包**：`qw` tile 读成 `[BLOCK_N, BLOCK_K//8]`，每个 int32
   只读一次；8 个 nibble 用 `((qw << s) >> 28)` 做符号扩展 —— Triton 里 int32 的 `>>`
   是算术右移，负数高位自动补 1，一步就落到 `[-8, 7]`，不需要 `where` 判断。
2. **`tl.interleave` 树拼回 K 维**：3 层交错把 8 个 `[BN, BK/8]` 拼成 nibble 顺序正确的
   `[BN, BK]`：`interleave(interleave(v0,v4), interleave(v2,v6))` 与 `...v1,v5 / v3,v7`
   再最后一次 interleave。**不能用 3D reshape**（`qw[:, :, None] >> shift` 再 reshape）：
   3D 张量会打散 `tl.dot` 期望的连续布局，实测慢 2.4×（gate_up M=8：98µs vs 41µs）。
3. **scale 按 group 取**：`BLOCK_K` 整除 `GROUP_SIZE` 时一个 k-tile 只属于一个 group，
   scale 退化成 `[BLOCK_N]` 的一维向量，每步一次小 load。
4. **tile 按 M 选型 + bias 融进 epilogue**（省每层一次加法 kernel）。

tile 选型的依据是 **CUDA Graph 捕获计时**的 sweep（4 个真实层形状 × M=1..512，
`_pick_tile` 里落的是下表）：
`M≤16 → (16,32,128,warps=4,stages=3)`、`M≤128 → (32,32,128,4,3)`、`M>128 → (32,32,128,4,2)`。

**为什么 BN=32 是关键**：decode 时 M 只有 1~16，能把 80 个 SM 铺满的维度只剩 N ——
o_proj/down_proj 的 N=1536 在 BN=128 下只有 12 个 CTA（带宽跑不到 1/3），BN=32 有 48 个。
v1 的 BN=128 来自一次**被 launch 开销污染的** sweep（Triton Python 侧 launch 30~60µs/次，
比这些 M 的 GPU 时间还长），那是这次返工的起点。

**v3：scale 乘在累加器侧。** `acc += dot(x, v^T) * s[None, :]` 取代「先 `v * s[:, None]`
再 dot」—— 每步少 4K 次 fp16 乘（`[BN,BK]` → `[BM,BN]`），down_proj（K=8960，70 个 k-step）
因此快 12~31%，gate_up/qkv/o_proj 基本不变。顺带试过 `gate_up` 用 BN=64（CTA 数 280），
端到端反而慢 10%，退回 32。

**探针：时间到底花在哪。** 用只读/只解包两个 probe kernel 把 31.9µs 拆开（gate_up M=1）：

| 阶段 | 耗时 | 等效带宽 |
|---|---|---|
| 只读 int4 权重（同 tiling，sum 掉） | 18.3 µs | 774 GB/s（峰值 912 的 85%） |
| + 8 次算术移位 + 3 层 `tl.interleave` | 20.1 µs | 解包只多 1.8 µs |
| 完整 GEMM（+ `tl.trans` + mma + scale） | 31.9 µs | 446 GB/s |

结论：**解包几乎免费**（与最初「解包开销大」的猜测相反），剩下的 12µs 全在
`tl.trans` + mma 的 shared-memory 重排上。想把 446 拉回 774 GB/s 只能换 int4 tensor core
（`mma.sync.aligned.*.s4.s8.s32`，Triton 的 `tl.dot` 只支持到 int8）或 cutlass 模板。

**试过了：手写 CUDA C++ int4 mma 原型（`csrc/w4a16_gemm.cu`，未接入引擎）。**
sm_86 上 ptxas 只接受 `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32`（`.s4.s8` 被拒）。
激活按 group 量化成 8bit 再拆 hi/lo 两个 int4（`q = 16*hi + lo`、`q ∈ [-119,119]`）各跑一遍
mma，权重 nibble 原样进 B。四轮迭代（v2 CTA 内 smem 量化 → v3 单 warp 4×m16 块（慢 3.5×，弃）
→ v4 warp 网格分块 → v5 激活量化独立 kernel + 主 kernel 无 smem/barrier + 双缓冲预取）。
v5 相对 fp16 cuBLAS（CUDA Graph 计时，gate_up M=1/8/32）：**1.70× / 1.99× / 1.70×**；
Triton v3 是 **2.10× / 2.58× / 2.09×**；qkv M=1 1.95× vs 2.11×、down_proj 0.63× vs 1.09×。
**四个 M 档 Triton 全胜或打平**，原因：① hi/lo 双 mma 让指令数翻倍，M 大先撞 compute；
② 权重按 16B/线程 读只填半个 32B sector，down_proj 有效带宽掉到 105 GB/s；③ N=1536 的层
CTA 数不足。要赢就得把 B 经 smem + `cp.async` 流水（cutlass 规模），收益不确定、
工程量远超项目定位 → **默认路径保持 Triton v3，CUDA C++ 仅作探索记录**。
精度：int4 mma 版 maxdiff 0.05~0.17（激活量化负担），Triton ≤0.016；两者 cos 均 1.0000。

单 kernel 实测（`benchmarks/bench_w4a16_kernel.py`，纯 GPU 时间，CUDA Graph 捕获）：

| 层（N, K） | M=1 | M=8 | M=32 | M=128 |
|---|---|---|---|---|
| qkv（2560, 1536） | **2.11×** | 1.37× | 1.57× | 0.95× |
| gate_up（17920, 1536） | **2.10×** | **2.58×** | **2.09×** | 0.78× |
| o_proj（1536, 1536） | 0.91× | 0.98× | 0.88× | 0.93× |
| down_proj（1536, 8960） | 1.09× | **1.29×** | 0.90× | 0.88× |

**图带来的新结论**：W4A16 也吃到图（TPOT 44.79 → 5.22 ms，8.6×；吞吐 179.1 → 1231.6，6.9×），
**并且开图后 w4a16 反超 fp16 1.35×**（5.22 vs 7.05 ms）。这个方向相对 Phase 8 第一版
（fp16 快 1.64×）是**反转过的**，原因不是「量化不划算」，而是旧 kernel 只有 12 个 CTA、
带宽只跑到 ~190 GB/s：`decode` 是 memory-bound，权重小 4.3× 的优势只有在 kernel 能吃满
带宽时才兑现。当前 gate_up 到 446 GB/s（读路径单独 774，fp16 cuBLAS 810，峰值 912），
即 **kernel 自己还有 ~1.7× 的带宽余量**。

**诚实归因**：

1. **量化 GEMM 本身精确**：`w4a16_linear` 与 `dequantize→F.linear` 的 maxdiff ≤ 0.016，
   perplexity 37.3472 与改造前 37.3375 只差浮点求和顺序。
2. **精度损失大（+23.7% ppl）是 naive RTN 对称 int4 的极限**：每层权重相对误差约 12.5%；
   group_size 降到 64/32 也只到 +22.8% / +17.6%；把 o_proj/down_proj 留 fp16 能到 +12.3%。
   真正的 GPTQ/AWQ 用校准数据做误差补偿（Hessian、逐层重建）才能压到个位数。
3. **关图时 w4a16 与 fp16 基本同速**（179.1 vs 182.6 tok/s）：1.5B 的 batch=8 decode 在 eager
   下是 CPU-bound，两者都在等 Python；图一开差距才由 kernel 决定，方向反转。
4. **prefill（TTFT）已追平（41.2 vs 42.5 ms）**：prefill 是 compute-bound，v2/v3 的解包开销
   仍在，但 tile 从 16×16×32 换成 32×32×128 后比改造前快了 2.3×（93.9 → 41.2 ms）。
5. **显存降了 48% 而不是 75%**：`embed_tokens` + `lm_head`（vocab 151936×1536）
   是 fp16、未量化，占 890 MB；量化层只有 644 MB。

### 已知不足（Phase 5 结束时）

- **只有 naive RTN**：没有 GPTQ 校准、没有非对称（zero-point）、没有 per-group
  min-max 之外的补偿。
- **没有做 int8 KV cache**（计划里的第二项）。
- **`lm_head` / `embed_tokens` 未量化**：如果连它们一起量化，权重能到 ~1.0 GB。
- ~~**量化 kernel 的 BLOCK 是写死的（16×16×32）**~~ → 已按 M 分档选型（见「kernel v2」），
  但仍是固定分档而非 autotune；带宽只到 446/912 GB/s。**已试过手写 CUDA C++ int4 tensor core
  （`csrc/w4a16_gemm.cu`，v2~v5），四档 M 全部输给 Triton v3**，故未接入引擎。
- **perplexity 评测文本仅 169 字符**：绝对值意义有限，只能做相对比较。应该换更长的语料
  （如 wikitext / c4），但本环境外网受限。

---

## Phase 6：Serving 层（FastAPI + SSE）与 HTTP 并发曲线

### 结构：引擎线程 + 每请求异步队列

```
uvicorn (asyncio)        EngineRunner 线程
  POST /v1/chat/completions
   ├ tokenizer 套 chat template → prompt_ids
   ├ runner.submit() ──▶ pending deque ──▶ add_request()
   └ await handle.queue ◀── call_soon_threadsafe ◀── 每 step 新增 token / finish
        │
        └ stream=true → SSE；false → 收集完一次性 JSON
```

**为什么是「独立线程 + 队列」而不是在事件循环里直接 `engine.step()`**：

1. `LLMEngine.step()` 是同步阻塞的（调度 + CUDA 前向 + 采样），放进 asyncio 会卡住
   所有连接；放进 `run_in_executor` 也不行 —— 引擎不能并发调用（调度器、块分配器、
   KV 块池都是单线程状态）。
2. 多个请求不是加锁串行，而是全部进 pending 队列，由引擎线程每个 step 重新组批 ——
   这正是 continuous batching 的语义。
3. 每个请求有自己的 `asyncio.Queue`，引擎线程用 `loop.call_soon_threadsafe` 推事件，
   不跨线程碰 asyncio 对象。

**流式 detokenize**：BPE 可能把 UTF-8 多字节字符切成多个 token，单 token `decode`
会出乱码。做法是保留累计 ids，每次 `decode(ids)` 后只发与已发送文本的最长公共前缀
之后的 delta（`_IncrementalDecoder`）。测试用了一个 encode/decode 单调的假 tokenizer，
断言「流式拼接 == 非流式文本」。

**客户端断开**：SSE 生成器收到 `CancelledError` 时设 `handle.cancelled = True`，引擎线程
下一轮把该 sequence 标 `abort`、归还块（waiting 里直接摘掉；running 里 `mark_finished`
后由 `step()` 的完成逻辑统一回收）。

### HTTP 并发曲线（32 条聊天请求，max_tokens=32，流式 SSE，warmup=1，repeats=2 取较快）

Phase 6 结束时的读数（**保留作对照**）：

| 并发 | TTFT p50 | TTFT p99 | TPOT p50 | e2e p50 | 吞吐 |
|---|---|---|---|---|---|
| 1 | 107.8 ms | 149.2 ms | 35.5 ms | 1219.9 ms | 26.1 tok/s |
| 4 | 398.7 ms | 438.3 ms | 39.0 ms | 1599.5 ms | 79.5 tok/s |
| 8 | 742.5 ms | 821.2 ms | 40.5 ms | 2039.7 ms | 125.5 tok/s |
| 16 | 1405.4 ms | 1457.2 ms | 43.5 ms | 2732.2 ms | 185.5 tok/s |
| 32 | 2765.9 ms | 2771.9 ms | 45.8 ms | 4198.0 ms | 243.3 tok/s |

Phase 8 之后（同机同脚本，见 benchmark.md §6 完整对照表）：

| 并发 | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | e2e p50 | 吞吐 |
|---|---|---|---|---|---|---|
| 1 | 41.0 ms | 43.7 ms | **6.4 ms** | 6.5 ms | 241.2 ms | **133.0 tok/s** |
| 4 | 73.7 ms | 81.4 ms | **7.8 ms** | 8.8 ms | 316.3 ms | **402.2 tok/s** |
| 8 | 80.8 ms | 96.5 ms | **8.5 ms** | 9.5 ms | 347.9 ms | **726.9 tok/s** |
| 16 | 122.7 ms | 148.8 ms | **9.7 ms** | 11.4 ms | 424.8 ms | **1179.9 tok/s** |
| 32 | 204.6 ms | 210.8 ms | **10.8 ms** | 13.7 ms | 548.7 ms | **1805.3 tok/s** |

关掉 CUDA Graph 的同一组（Phase 7 结束时的读数）：TPOT 36.1 / 39.6 / 40.6 / 43.6 / 44.8 ms，
吞吐 27.5 / 97.7 / 188.6 / 345.6 / 633.5 tok/s，详见 `http_no_cuda_graph.json`。

**归因（Phase 6 时）**：

- 吞吐 26 → 243 tok/s（9.3×），TPOT 只从 35.5 涨到 45.8ms，说明 decode 侧基本被摊平，
  **32 并发远未到饱和点**。
- **TTFT 是当时最大的问题**：几乎线性增长（108 → 2766ms）。原因：32 条同时 submit 时
  scheduler 在一个 step 里全收进来（prompt 平均 ~60 token，远小于 token budget 2048），
  而 prefill 的 attention 还是「按序列 for 循环」逐条做 torch matmul（32 条 × 28 层 ×
  2 次），第一步就要 2.7 秒。
  → 换成 varlen Triton kernel 后消失，见下面 Phase 7。
- **TPOT p99 在 32 并发跳到 128ms**：长尾来自 chunked prefill 与 decode 混在同一 step，
  某几步 prefill 占用了大量预算，decode 被挤到后面（Phase 7 之后降到 50.6ms）。
- SSE/HTTP 额外开销：并发 1 时 TTFT 107.8ms（engine 内部 prefill 只要 ~32ms），
  ~7ms 是 HTTP 往返 + chat template 编码 + 首次 SSE 写出。
- **Phase 8 之后 TPOT 从 36~45ms 掉到 6.4~10.8ms**：decode step 走 CUDA Graph，
  CPU 侧不再逐层 launch；TPOT 随并发只从 6.4 缓慢涨到 10.8ms（GPU 侧才刚开始有负载）。

### 踩过的坑（Phase 6）

- `bench_http.py` 的异步函数里引用 `httpx` 但只在 `main()` 里 import → 顶部 import。
- `--url` 传 `http://127.0.0.1:8000` 时要自动拼 `/v1/chat/completions`，否则 404。
- `python -m miniserve.server.api` 时 `server/__init__.py` 顶层 import `.api` 会触发
  runpy 的「module found in sys.modules after import of package」警告 → `__getattr__` 延迟导入。
- 远端 venv 装了 `httpx`（压测用）；`fastapi/uvicorn/starlette/pydantic` 本来就有。

### 已知不足（Phase 6 结束时）

- **prefill attention 是 per-sequence 的 torch 循环**，没有 varlen kernel → TTFT 随并发线性涨
  （已在 Phase 7 修掉，见下节）。
- **无 prefix cache**：相同 system prompt 每条请求都重算。
- ~~**无 CUDA Graph**：每步 Python 侧构建 cu_seqlens/block_table 的开销仍在。~~
  → Phase 8 补上（TPOT 38 → 7ms / 吞吐 262 → 1209 tok/s @ b16）。
- ~~**OpenAI 面只做了最小子集**：没有 `/v1/completions`、tools、logprobs、stop 序列。~~
  → O7 已补：`/v1/completions`、`stop`、`/metrics`、429 背压、logprobs 真值（chat /
  completions，流式与非流式）、tools / function-calling（`<tool_call>` 解析 + 流式过滤）。
  仍只支持 `tool_choice` 为 `auto`/`none`。
- ~~**没有背压**：pending 队列无上限（靠 `max_num_sequences` 在调度器里限流）。~~
  → `EngineRunner(max_pending=256)`，`QueueFull` → HTTP 429。

---

## Phase 7 · varlen prefill attention kernel（可选优化）

### 问题

Phase 6 的 HTTP 压测暴露了最大的一块：32 并发 TTFT 2765.9ms，几乎随并发线性增长。
根因在 `forward_packed` 的 attention —— 只有「每条 seq 恰好 1 个 token」的纯 decode 才走
`paged_flash_decode`，含 prefill 的 step 一律回退成：

```python
for i in range(n_seq):
    k_i, v_i = caches[i].update(k_i, v_i, layer_idx)   # materialize：把 KV 从块池拷出来
    attn_out[s:e] = attention(q_i, k_i, v_i, is_causal=True)
```

32 条 seq × 28 层 = 896 次 gather + 896 次 matmul，每次 gather 都是 O(seq_len) 的显存往返。
而 prefill 本该是 compute-bound 的 GEMM，这一步把算力全浪费在拷贝和 launch 上了。

### 方案：一个 kernel 吃掉整个 packed batch

新增 `ops.paged_varlen_attn(q, k_cache, v_cache, block_tables, seq_lens, cu_seqlens, positions, *, n_rep, block_size, sm_scale)`，
语义与 `attention()` 对齐（fp32 分数 / softmax / 累加、causal、GQA），但：

- **不 materialize**：直接在 kernel 里按 `block_table` 读分页 KV；
- **并行维度是 query token**：grid = `(T, n_head)`，每个 program 负责「1 个 token × 1 个 head」，
  沿自己 causal 范围内的 KV block 走 online softmax；
  （O8 起长 prompt 改走 tiled 版 grid = `(n_tiles, n_head)`、`BLOCK_M=64` + `tl.dot`，
  见下文「O8：tiled varlen prefill kernel」；短 prompt 仍走这一版）
- **与 decode 的分工**：decode 只有 1 个 query，并行度必须靠切 KV（`paged_flash_decode` 的
  split-KV）；prefill 天然有 T 个 query，按 token 并行就够了。

写入侧同样去循环 —— 所有 token 的物理位置在**层循环外**一次算好：

```python
seq_idx_t     = repeat_interleave(arange(n_seq), q_lens)        # token → 属于哪条 seq
write_block_t = bt[seq_idx_t, positions // block_size]          # token → 物理块（查块表）
write_slot_t  = positions % block_size                          # token → 块内槽位
```

层循环里只剩一次 `pool.keys[layer, write_block_t, write_slot_t] = k`（k 为 `[T, n_kv, hd]`），
28 层共 28 次写入，而不是 896 次 `copy_`。

### 两个 mask（最容易写错的地方）

```python
valid = (key_pos < seq_len) & (key_pos <= q_pos)
```

- `key_pos <= q_pos`：causal。**不能用 `torch.triu` 那种「相对偏移」**——同一个 packed
  张量里不同 seq 的 q_len 不同，只有用「seq 内绝对位置」才成立，这也是 kernel 必须额外
  收 `positions` 的原因（`cu_seqlens` 只能定位区间，定不出位置）。
- `key_pos < seq_len`：本 step 之后的位置还没写进池。chunked prefill 的尾块里可能残留
  上一轮的旧值，必须屏蔽，否则读到脏 KV。

因果还带来一个免费的加速：block 索引 > `q_pos // block_size` 的块整块都被屏蔽，
循环上界直接取 `(q_pos + block_size) // block_size`，前缀很短的 token 少读很多块。

### 三条路径的分工（`forward_packed`）

| 条件 | attention 实现 |
|---|---|
| 全 decode（每条 seq 1 token）+ paged + Triton | `paged_flash_decode`（split-KV） |
| 含 prefill + paged + Triton | `paged_varlen_attn`（本节的 varlen kernel） |
| 其余（CPU / 关 Triton / 非分页 cache） | 逐 seq `update + attention`（消融基线 `all_torch`） |

第三条路径一行没改，所以 `bench_engine.py` 的 `all_torch` 基线仍然可复现，
Phase 4 那组「attention 回退 vs kernel」的消融前提没被破坏。

### 验证与实测

- `tests/test_ops.py::test_paged_varlen_attn_matches_torch`：三条 sequence 覆盖
  「已有前缀 + chunked prefill 中段」「从空 cache 开始的 1-token prefill」「跨块且块表不连续」，
  GQA `n_rep=3`，kernel 与 torch 回退 `atol=3e-3`，GPU 上一次通过。
- torch 回退另外用**独立的朴素实现**（逐 token 全量 attention，不分页、不 repeat KV）
  交叉验证过：max abs err `3.6e-7`，确保回退不是「自洽但错」。
- 写入侧「token → (物理块, 块内槽位)」的映射用真实 `PagedKVCache` 走一遍再 `materialize`
  回来核对逻辑顺序，跨块与乱序块表都对。
- `tests/test_continuous_batching.py`（14 例：packed vs 串行 logits `<1e-5`、并发 greedy vs HF、
  chunked prefill、抢占后一致）在新路径下全绿；GPU 全量 `pytest tests/ -q` **47 passed**。

**实测收益**（同机同脚本，见上面两张 HTTP 表与 §3 引擎内表）：

| 指标 | Phase 6 | Phase 7 | 变化 |
|---|---|---|---|
| HTTP 32 并发 TTFT p50 | 2765.9 ms | **206.3 ms** | 13.4× |
| HTTP 32 并发吞吐 | 243.3 tok/s | **588.6 tok/s** | 2.4× |
| HTTP 32 并发 TPOT p99 | 128.0 ms | **50.6 ms** | 2.5× |
| 引擎内 b16 TTFT | 830.6 ms | **40.1 ms** | 20.7× |
| 引擎内 b16 吞吐 | 193.0 tok/s | **271.3 tok/s** | 1.4× |
| 消融 `all_triton` vs `all_torch`（b8）吞吐 | 3.5× | **4.57×** | — |

### 已知不足（Phase 7）

- **每个 program 只算 1 个 query token**（`BLOCK_M=1`）：K/V 会被 `n_head` 个 program 重复读，
  算术强度低，也没法用 `tl.dot` 的 tensor core。~~prompt 很长（≥1k token）时应该改成
  `BLOCK_M=64/128` 的 tile 版 + `tl.dot`，并保证一个 program 不跨 sequence 边界。~~
  → **O8 已补上**（见下文「O8：tiled varlen prefill kernel」）。
- **只支持 fp16 KV**：~~int8 KV cache 还没接进来~~ → 已接（`IS_INT8` 分支，O2）。
- **`block_size` / `head_dim` 必须是 2 的幂**（`tl.arange` 的硬要求），否则自动回退 torch。
  → **O9 已补**（见下文「O9：非 2 次幂 / swap / 多请求投机」）。
- ~~**vLLM 对照尚未完成**~~ → Phase 6/7/8 已补全（见 benchmark.md §6）。

### O8：tiled varlen prefill kernel（BLOCK_M=64 + tl.dot）

**问题**：上面那条「BLOCK_M=1」的不足 —— 每个 program 只有 1 个 query token，
K/V 每块被 `n_head` 个 program 各读一遍、没有 tensor core，长 prompt 时算术强度很低
（op 级 seq_len 1024 要 4.5 ms）。

**方案**：新增 `_varlen_attn_tiled_kernel`（与原 `_varlen_attn_kernel` 同接口风格，
`block_q == 1` 走原 kernel）：

- **grid = `(n_tiles, n_head)`**：一个 program 负责「一个 `[BLOCK_M, BLOCK_D]` 的 Q tile
  × 一个 head」，tile 永远不跨 sequence（tile 表是 host 侧按每条 seq 的 q 区间切的）。
- **tile 表**（host 预计算，`build_varlen_tiles`）：三张 int32 表
  `tile_seq / tile_start / tile_qlen`；每条 seq 的 tile 数 = `ceil(q_len / BLOCK_M)`，
  tile 内第 i 个 query 的全局 token 下标 = `tile_start + i`，只在 `i < tile_qlen` 时读写
  （尾部不满 BLOCK_M 的 padding 行 mask 掉）。
- **`tl.dot` 用 fp16 输入、fp32 累加**：
  `qk = tl.dot(q_fp16, tl.trans(k_fp16)).to(fp32) * sm_scale`，
  `acc += tl.dot(p.to(fp16), v_fp16)`；Q/K 加载后**不升 fp32**（fp32 输入会退 TF32），
  也不预乘 scale（fp16 先乘可能溢出）。IS_INT8：fp32 乘 scale 后转回 fp16 再 dot。
- **causal 上界**：`q_pos_max = max(q_pos over tile)` → `n_blocks =
  (q_pos_max + block_size) // block_size`，与 BLOCK_M=1 版同口径。
- **空槽**：静态图里 tile 表定长、空槽 `tile_qlen=0` → `valid_m` 全 false、
  `n_blocks = tl.where(qlen > 0, ..., 0)` → 0 次循环 + store mask 空（兼容性比
  `if qlen <= 0: return` 好）。
- **选型**：eager 按 host 的 `max(q_lens) >= 64` 自动选（短 prompt 仍逐 token，不浪费
  padding）；`forward_packed` 在 layer 循环外建一次 tile 表供 28 层复用。静态图路径
  必须显式传 `block_q`（`static_varlen["block_q"]`）：`MixedBatchGraph` 的 T≥64 桶 = 64、
  小桶 = 0（`static_dict` 无条件带上，避免走「按 device 张量自动选型」的 host 同步 →
  图捕获失败）；`MixedBatchGraph` 有定长 tile 表静态 buffer（容量
  `varlen_tile_capacity(n_seq, n_tok, block_m) = n_seq + ceil(n_tok/BLOCK_M)`），
  replay 前 `set_tiles(cu)` 按真实 `cu_seqlens` 重填后异步 H2D；`VerifyGraphRunner`
  （q_len ≤ 5）仍逐 token。
- **数值**：`tests/test_ops.py` 新增 4 例（多 tile 长 q_len 混合 prefill/decode + GQA +
  跨块、自动选型、int8 KV、tile 表布局），3080Ti `test_ops.py` 11 passed，全量 95 passed；
  mixed 图（tiles）vs eager 3 组 greedy 输出逐位一致。
- **实测（3080Ti）**：op 级 seq_len 1024 → 4.499 → **0.323 ms（13.9×）**；
  引擎级 prefill step（Qwen2.5-1.5B fp16，单条长 prompt）：prompt 1024 →
  **165.3 → 62.6 ms（2.64×）**，prompt 2048 → **530.1 → 115.7 ms（4.58×）**。

### O9：非 2 次幂 / swap 抢占 / 多请求投机（三件杂项）

**O9-a 非 2 次幂 head_dim / block_size 走 Triton**

- `ops._next_pow2(n)`：≥ n 的最小 2 的幂。`paged_flash_decode` 与 `paged_varlen_attn`
  的 `BLOCK_D / BLOCK_SIZE` 传补齐后的值，另加 constexpr `BLOCK_D_PAD = head_dim`、
  `BLOCK_T = block_size`（不传时等于 BLOCK_D / BLOCK_SIZE，兼容旧调用）。
- kernel 内 `mask_d = offs_d < BLOCK_D_PAD`、`mask_t = offs_t < BLOCK_T`：
  - 所有 `q/k/v`（及 int8 的 `k_scales/v_scales`）的 load 带 mask、other=0；
  - `PART_ACC` 的 store **必须 mask**（未 mask 时越界写相邻内存 → 单 seq 也算错，
    实测 diff 2.5、甚至 inf，是这次最容易踩的坑）；varlen kernel 的 `OUT` store 同理；
  - `qk` / causal 用真实 `block_size` 计算：`valid = ((bi * BLK_T + offs_t) < seq_len) & mask_t`；
  - tiled kernel 的 `tl.dot` 用补齐后的 `[BLOCK_M, BLOCK_D]` 形状，padding 列 load=0，
    点积不受影响。
- `apply_rope`：`HALF = next_pow2(head_dim // 2)`，另传 `HEAD_DIM_HALF` 做 mask。

**O9-b swap-on-preempt（可选，默认 recompute）**

- `PagedKVCache` 新增 `SwappedKV`（dataclass）与
  `SequenceKVCache.swap_out() -> SwappedKV`（`pool.keys[:, blocks].to("cpu", copy=True)`
  + `free()` 归还块）/ `swap_in(data)`（按 `blocks_for(data.seq_len)` 重新 allocate 再拷回）。
- `Sequence.swapped_kv` + `reset_for_swap(swapped)`（**保留** `num_computed_tokens`），
  `SchedulerConfig.enable_swap: bool = False`；`Scheduler._preempt` 开启且能 swap 时走
  swap，否则退 recompute；`schedule()` 的 waiting 循环把 swapped seq 收进 running 前
  先 `swap_in`（`swap_out` 已 free 掉块，所以 `_fits` 看到的 `len(block_table)==0` 正好
  就是需要重新申请的块数）。
- 坑：`swap_out` 后块回 free list，别的 seq 会覆写 → prefix index 的旧条目由
  `allocate()` 的 `on_allocate` 回调清掉（不会读到脏数据）；`swap_in` 前断言块表为空。

**O9-c 多请求投机（`SpeculativeDecoder.generate_batch`）**

- 每个 seq 独立维护 `base / pending / tl / outputs / stats`；prefill 合并为
  `target.forward_packed + draft.forward_packed` 各一次；draft 猜候选仍逐 seq 调
  `_draft_step`；**target 验证合并**为一次 packed varlen 前向
  —— `forward_packed(..., return_all_logits=True)` 跳过 `last_indices` gather，
  返回全 T 位置的 logits（逐位比对接受/拒绝）；之后逐 seq 比对/接受/truncate/pending。
- 单请求 `generate` 不变（仍走 `VerifyGraphRunner` 图）；多请求形状随 N、q_len 变化，
  不能捕获图 → 走 eager varlen（kernel 本就把 N 条并成一次 launch）。

---

## Phase 8 · decode CUDA Graph（可选优化）

### 问题

Phase 7 之后 HTTP 32 并发 TTFT 已经压到 206ms，但 TPOT 还卡在 48.7ms，
而 1.5B fp16 权重 3.3GB ÷ 912GB/s 的带宽下限是 **3.6ms/token**。
差距不在 GPU 计算，而在 **CPU 侧每 step 的 launch 开销**：
- `forward_packed` 28 层 × 十几个算子（RMSNorm / linear / RoPE / KV 写入 /
  flash-decode / SwiGLU …），每个都是独立 kernel launch；
- 每 step 还要从 Python 拼 `block_table`（`torch.tensor(list)` 每次 H2D 同步）、
  算 `write_block` / `write_slot`、循环 N 次 `apply_sampling().item()`（N 次 GPU→CPU 同步）。

GPU 跑 3.6ms，CPU 却花 30ms+，decode 实际是 **CPU-bound**。

### 方案：按 batch size 捕获图 + 静态输入 buffer

`miniserve/engine/cuda_graph.py::CudaGraphRunner`：

1. **每个 batch size 一张图**：`N = 1..max_batch`（默认 = `max_num_sequences` = 32）
   各捕获一张，**不做 padding**。decode 的 batch 就是 running 里 decode 序列的条数，
   1..32 有限；各捕获一张比 padding 到桶浪费算力更划算（32 张图共享一个 memory pool，
   额外显存只有 pinned host buffer + 一份共享静态 logits ~10MB）。
2. **静态输入 buffer**：`input_ids / positions / block_tables / seq_lens / write_block /
   write_slot` 全部预分配；replay 前写 pinned host buffer 再 `copy_(non_blocking=True)`
   异步 H2D（同 stream 排在 replay 前，**不触发同步**）。图里的算子只引用这些地址。
3. **消除 host 同步**：`ops.paged_flash_decode` 新增 `max_blocks` 参数。默认路径用
   `seq_lens.max().item()` 求 split 数（捕获时会报错、且结果随数据变化）；
   传入静态 `max_blocks = max_model_len // block_size = 256` 后，split 数固定为
   `8`（`blocks_per_split = 32`），kernel 内部仍按每条 seq 的真实 `seq_len` 截断。
4. **host 侧状态在图外推进**：replay 不重跑 Python，所以
   - 块申请在 replay 前做完（`while len(block_table) < need: allocate()`）；
   - `c.seq_len` 在 replay 后由 runner 推进；
   - `forward_packed(..., static_decode=dict)` 跳过块申请 / 块表构建 / `seq_len` 推进，
     且因每条 seq 正好 1 token（`T == N`），`last_hidden = hidden` 不再 gather。
5. **采样批量化**（engine.step）：先把本 step 要采样的 seq 挑出来，全 greedy 时
   一次 `logits.argmax(dim=-1).tolist()` 取回所有 token（原来每条 seq 一次 `.item()`）。

### 捕获配方（标准四步）

```python
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):                 # 1) side stream 预热两遍
    for _ in range(2):
        model.forward_packed(..., static_decode=...)
torch.cuda.current_stream().wait_stream(stream)
torch.cuda.synchronize()                        # 2) 同步
gr = torch.cuda.CUDAGraph()
with torch.cuda.graph(gr, pool=self._pool, stream=stream):   # 3) 捕获
    out = model.forward_packed(..., static_decode=...)
    self.logits[:n].copy_(out)                  # 4) 末尾 copy 进共享静态输出
```

多张图共用 `torch.cuda.graph_pool_handle()` 与同一条捕获流（torch 文档要求共享 pool 必须同 stream）。
捕获用 dummy `allocate_sequence()`：图里的 KV 写入 `pool.keys[layer, write_block, write_slot] = k`
会把指针写死，捕获时 write_block/write_slot 全 0 → 只写物理块 0 的第 0 槽，真实请求首写会覆写它。

### 三条路径的分工（`engine.step`）

| 条件 | 前向 |
|---|---|
| 纯 decode（每条 1 token）+ `graph_runner.can_run(N)` | `graph_runner.replay(...)` |
| 含 prefill / chunked prefill / N 超出捕获上限 | eager `forward_packed`（Phase 7 的 varlen / flash 路径） |
| `use_cuda_graph=False` 或非 CUDA / 关 Triton | 同上（消融对照） |

`CudaGraphRunner` 捕获失败（如显存不够）会逐 batch 降级（`num_failures` 计数），
引擎初始化失败也退回 eager，不会让服务起不来。

### 验证与实测

- GPU 新增 `tests/test_cuda_graph.py`（4 例，Triton+CUDA skipif）：
  1. `static_decode` 路径（不捕获）与 eager flash decode 的 logits 一致；
  2. 捕获 → 连续 6 步 replay 与 eager 一致（含跨块边界：14/15/16 的预填长度在第 1 步就跨块）；
  3. batch 4 → 1 → 3 → 4 交替换图 replay 与 eager 一致；
  4. 引擎级 `use_cuda_graph=True/False` 的 greedy 生成完全一致（batch=1 单条 + 5 条并发含 chunked prefill）；
  5. **W4A16 量化路径 + 图**：量化后 `use_cuda_graph=True/False` 输出一致，且与 fp16 输出不同
     （证明真的走了量化层）。
- 全量 GPU `pytest tests/ -q`：**51 passed**（另有 1 例 `test_concurrent_throughput_beats_serial`
  是 CPU 计时比较，在共享机器上与 commit 2260c16 同样偶发失败，与本次改动无关）。

**实测收益**（3080Ti，1.5B fp16，同脚本先关后开，见 benchmark.md §3 / §4 / §6）：

| 指标 | graph OFF | graph ON | 变化 |
|---|---|---|---|
| 引擎内 b1 TPOT | 34.33 ms | **5.81 ms** | 5.9× |
| 引擎内 b8 TPOT | 37.48 ms | **7.08 ms** | 5.3× |
| 引擎内 b16 TPOT | 38.41 ms | **7.55 ms** | 5.1× |
| 引擎内 b16 吞吐 | 262.0 tok/s | **1208.6 tok/s** | 4.6× |
| 消融 b8（`all_triton_eager` → `all_triton_graph`） | 38.61 ms / 207.9 tok/s | **6.99 ms / 990.2 tok/s** | TPOT 5.5× / 吞吐 4.8× |
| HTTP 32 并发 TPOT p50 | 44.81 ms | **10.84 ms** | 4.1× |
| HTTP 32 并发吞吐 | 633.5 tok/s | **1805.3 tok/s** | 2.85× |
| HTTP 1 并发吞吐 | 27.48 tok/s | **132.97 tok/s** | 4.84× |
| **W4A16 b8 TPOT / 吞吐**（`quant_w4a16*.json`） | 44.79 ms / 179.1 tok/s | **5.22 ms / 1231.6 tok/s** | TPOT 8.6× / 吞吐 6.9× |
| **W4A16 vs fp16（开图后）** | w4a16 慢 0.98×（eager） | **w4a16 快 1.35×**（5.22 vs 7.05 ms） | 见 Phase 5 一节 |

峰值显存只多 ~18MB（3654.8 → 3672.9 MB，共享 pool 生效）。

**怎么读**：TPOT 从 ~38ms 掉到 5.8~7.5ms，第一次真正逼近 3.6ms 的带宽下限
（1.6×，vLLM 默认是 6.5ms / 1.8×）。吞吐曲线从「随并发线性涨」变成
1805 tok/s @ 32 并发，超过 vLLM eager 的 750.7 tok/s（2.4×）。
和 vLLM 默认（2960.6 tok/s）的差距只剩 1.64×，来自 torch.compile 算子融合、
更激进的调度与 prefix cache 等工程细节。
**W4A16 也走同一套图**（`w4a16_linear` 的 Triton kernel 形状 `[N, K]` 按 batch 捕获即可），
吞吐 179.1 → 1231.6 tok/s；且开图后 w4a16 比 fp16 **快 1.35×** —— 图消掉 CPU 开销后
比的是 kernel 效率，权重小 4.3× 的收益只有在 kernel 能吃满带宽时才兑现
（kernel v2/v3 重写后兑现了大半，详见 Phase 5 一节）。

### 已知不足（Phase 8）

- **只给纯 decode step 做图**：含 prefill 的混合 step 仍走 eager（vLLM 是把 prefill 分开跑，
  decode 永远走图）。当前 workload 下 prefill 每请求只占 1~2 step，影响有限。
  → **已补（O4 混合 step 图化，见 `benchmark.md` §9.5）**：行数固定 `max_batch`、总 token 数
  按 T 桶（`mixed_token_buckets`），占位 token 写专用 scratch 块、`sidx` / `last_indices`
  静态张量进 `paged_varlen_attn` / `forward_packed`。3080Ti A/B：TTFT 27~37 ms →
  **0.8~1.2 ms（24~38×）**，TPOT +1.2~4.7%，吞吐 +2~5.5%。
- **按 batch size 线性捕获 1..32**：捕获 32 张图约需数秒（启动时一次），
  且 `max_batch` 随 `max_num_sequences` 线性涨；更大并发需要改成分桶（如 1,2,4,...,32 + padding）。
  → **已改为 2^k−1 分桶**（`graph_buckets`：1,3,7,15,…,max_batch）。
- **`cuda_graph_max_blocks` 写死 256**：等价于假设所有序列都 ≤4096 token，
  超过会在 replay 时 raise（当前 `max_model_len=4096` 一致，但换模型需要同步调）
  —— 而且 split 数固定为 8，短序列也会起 8 个 split（由 kernel 截断，算力有少量浪费）。
  → **已从 `max_model_len / block_size` 推导并夹到池的实际块数**。
- **采样非 greedy 时仍有逐条 `.item()`**：只批量化了 greedy 路径；temperature/top-p
  需要逐条采样并同步。
- **vLLM 默认开图后仍比 MiniServe 快 1.64×**：来自 torch.compile / 算子融合、
  prefix cache、调度细节 —— 工程深度差距，不是机制差距。
- ~~**不支持量化权重图**~~ → 已支持 W4A16（`w4a16_linear` 是 Triton kernel，形状在
  捕获时固定为 `[N, K]`）：图开关不改输出，w4a16 TPOT 44.79 → 5.22 ms（8.6×）。
  ~~但开图后 fp16 反而快 1.64×~~ → kernel v2/v3（interleave 解包 + BN=32 铺满 SM +
  scale 乘在累加器侧）后 **w4a16 反超 fp16 1.35×**（5.22 vs 7.05 ms）；此前「量化只对
  memory-bound 有利但朴素 kernel 兑现不了」的判断，问题出在 kernel 只有 12 个 CTA 而非量化本身。
- **int8 KV cache 仍未接**：`paged_flash_decode` 支持 `k_scales/v_scales`，但模型侧未启用。
  → 已在 Phase 9 接入（见下）。

---

## Phase 9 · 四个可选项（GPTQ / int8 KV / prefix cache / 投机解码）

> 这四个在 `docs/plan.md` 里一直是「可选」，本阶段全部落地并在 3080Ti 上实测。
> 数据表见 `docs/benchmark.md` §9，这里只记设计与踩坑。

### 9.1 GPTQ 校准（`quant/gptq.py` + `scripts/gptq_calibrate.py`）

**算法**：GPTQ 论文 Algorithm 1 的逐列形式 —— 对每个量化列 j，
`q = clamp(round(w_j / s_j), -8, 7)`，误差 `err = (w_j - q·s_j) / U[j,j]`，
按 `w[:, j+1:] -= err · U[j, j+1:]` 补偿到所有未量化列（U 是 H⁻¹ 的 Cholesky 上三角）。
与 RTN 的差别就在这里：RTN 每列独立舍入，GPTQ 让**当前列的舍入误差由后面的列去吸收**。

**踩的坑（三个，都影响正确性或可用性）**：

1. **Hessian 不能全放 GPU**：112 层 × in² × 4B，down_proj（in=8960）单层就 321 MB，
   全放显存直接 OOM（12GB 装不下）。改成 Hessian 常驻 CPU、算 `2·xᵀx` 时临时用 GPU，
   量化某层时再搬到设备上、用完 `del`。
2. **逐列全量更新在 GPU 上太慢**：`w[:, j+1:] -= err · U[j, j+1:]` 做 8960 次小 kernel。
   改成分块：块内逐列 rank-1 更新（只动块内剩余列），块尾用**一次 GEMM**
   `w[:, b1:] -= errs @ U[b0:b1, b1:]` 补块外全部列。数学等价
   （本地用 blocksize=16/32/128 跑同一权重，误差完全一致），但 GPU 上快两个数量级。
3. **fp64 Cholesky 是灾难**：3080Ti 的 fp64 只有 fp32 的 1/64。`_hinv_factor` 先试
   fp32 Cholesky，只有报非正定（病态 Hessian）才退 fp64。实测 112 层校准总耗时 409 s。

**结果**：ppl 37.35（RTN，+23.7%）→ **30.64（+1.47%）**；贪心一致 40 → **142/256**。
输出格式与 RTN 完全一样（`w4a16.safetensors` + `w4a16_meta.json`），`load_model_dir`
不用改 —— 这就是**「量化格式与算法解耦」**带来的便利。

**已知不足**：校准集只有 512 token / 12 条短文本（同一段中文模板重复）。
换大校准集（C4 抽 128 条 × 2048）还能再降；当前数值是「算法有效性」的下界证明。

### 9.2 int8 KV cache（`kv_dtype="int8"`）

**存储**：`keys/values` 存 `torch.int8`，`k_scales/v_scales` 存 fp16，粒度是
**per-(block, token_slot, head)**（一个 scale 管 128 个数，scale 开销占比 1/128）。
量化在 `write_kv()` 里统一做（全张量操作，能被 CUDA Graph 捕获 —— 这是不能写 Python 循环的原因）。

**kernel**：`paged_flash_decode` 与 `paged_varlen_attn` 都加了 `IS_INT8: tl.constexpr` 分支，
读出来先 `to(fp16) * scale` 再进 `tl.dot`。**不能**用「读 int8 → 转 fp32 → 乘 scale」
的 fp32 路径（那是给 torch 回退用的），否则 dot 被打到 fp32、慢 10×。

**权衡（`benchmark.md` §9.2）**：KV 池 224 → 114 MB（**−49%**），但 TPOT 5.22 → 6.08 ms
（**+16%**）—— decode 关键路径上每个 KV 元素多一次 int8→fp16 + 乘 scale。
**这不是 bug，是 pure trade-off**：要显存就吃这 16%。ppl 完全不变（4bit 权重的误差
远大于 8bit KV 的量化误差，在这个口径下被淹没）。

### 9.3 prefix cache（`PagedKVCache.register_prefix / match_prefix`）

**要解决的两个问题**：

1. **token 序列不在 cache 层**：第一版在 `SequenceKVCache` 里读 `seq.token_ids`，
   一跑就 `AttributeError` —— cache 只有块表，没有 token。改成 `register_prefix(
   token_ids, seq)` 由 engine 显式传（engine 在每步前向之后调）。
2. **「块回池」与「缓存失效」是两件事**：块引用归零回 free list 时**不能**删前缀条目
   （否则缓存只对「同时活着的请求」有效，跨请求复用没了），但条目也不能一直留着
   （否则下一轮 allocate 拿同一块写新内容，别的请求会 match 到脏块）。
   解法是两块拼起来：**release 不动 index；`allocate()` 前由 `on_allocate` 回调删条目**。
   命中「已回池但内容还在」的块时走 `revive()`（从 free list 摘出来、引用置 1）。

**游标**：`seq.prefix_registered_blocks` 记「已登记到第几块」，保证 chunked prefill
多步喂完一条 prompt 时每块只登记一次；`register_prefix` 用 `seq.seq_len`（已写进 KV 的
长度）而不是 `len(token_ids)`，防止把「还没算的块」注册进去。

**实测**：512 token 共享前缀 + 8 token 后缀 × 8 条，TTFT 91.9 → **30.9 ms（2.97×）**，
输出逐字节一致。单请求串行提交时 `blocks_peak` 不变（34），显存收益只在并发共享时才出现。

### 9.4 投机解码（`engine/speculative.py`）

**算法**（贪心版）：draft 猜 γ 个 → target 一次前向验证（causal mask，一次算完）→
逐位比对：argmax 相同就接受，第一个不同就用 target 的 argmax 纠正；全接受则再采 1 个
奖励 token。两边 KV 用 `SequenceKVCache.truncate()` 回滚到「确认前缀」长度。

**为什么贪心正确性有保证**：被接受的候选都等于 target 自己的 argmax，被拒的位置用
target 的 argmax 覆盖 —— 结果与 target 单独贪心逐位一致。测试里 3 个 γ 全部 **4/4 一致**。

**踩的坑**：

- draft 与 target 的 KV cache 长度必须对齐：draft 在「全接受」时少算 1 个（它只猜 γ 个、
  不验证），下一轮前要把缺的那个补算（`for pos in range(d_cache.seq_len, confirmed)`）。
- `is_prefill=True` 的语义不只是「没有 cache」：是「q_len > 1，需要 causal mask」。
  验证 γ 个候选时 q_len=γ 且带 cache，必须走 is_prefill=True 分支，否则 mask 用错。

**CUDA Graph**：三条前向都图化了 —— draft 逐 token 猜走 `CudaGraphRunner`（batch=1）；
target 一次验证 `[pending] + γ 个候选`（q_len=γ+1）走 `VerifyGraphRunner`
（1 seq × q_len，走 `forward_packed` 的 `static_varlen` 路 + `paged_varlen_attn`；
按 q_len 各捕一张图，pinned host buffer 异步 H2D）。

**O1 · pending 拼接**：纠正/奖励 token（pending）不再做「target 单 token 前向 + draft 单 token
前向」，而是拼进下一轮验证输入的第 0 位（`[pending] + γ 个新候选`，q_len=γ+1），它的
next-token 分布直接复用上一轮 target 的 `pred`（`pred.argmax() == pending`）；draft 仍需
先吃掉 pending 才能继续猜（这一步挪到本轮开头，数量不变）。每轮 target 前向 **2 → 1 次**。

**诚实结论（`benchmark.md` §9.4）**：**1.5B target 下正确性完美（γ=1..6 与 64 token 全 4/4），
O1 后 vs 开图基线从 0.61~0.74 提到 0.67~0.91（64 token γ=4：0.906），但仍没超过开图逐 token**。
3080Ti 分量实测：target 单步图 5.80 ms、verify q_len=5 5.78 ms、draft 单步图 2.80 ms；
一轮 = 1×5.8 + 4×2.8 ≈ 17 ms 产 2.1 token ≈ 8.0 ms/token，而纯图基线 5.8 ms/token ——
瓶颈已从 target 转移到 **draft**（batch=1 下 0.5B 也受延迟限制，是 target 的 48%）。
**换更大 target 的假设验证（3B target + 0.5B draft）**：16 token γ=2/3/4 的 vs 开图 0.854/0.783/0.848、
α 0.60/0.49/0.40（draft 相对更小但接受率掉得更快）；**64 token γ=4 出现 1 处 tie-flip**：
该位置 top-2 logits 同为 23.171875（fp16 tie），eager 取 101894、verify q_len=5 图取 101068（23.1875）
—— 数值并列不是 bug，是 fp16 在 q_len>1 的 varlen 路与 eager 路累积顺序不同的 tie 翻转。
**不吹这个数**。

---

## Phase 5 已知不足的后续更新（Phase 9 之后）

- ~~**只有 naive RTN**~~ → GPTQ 校准已实现，ppl +23.7% → +1.47%（§9.1）。
- ~~**没有做 int8 KV cache**~~ → 已接入，KV 池 −49%、TPOT +16%（§9.2）。
- **`lm_head` / `embed_tokens` 未量化**（仍是真缺口）：如果连它们一起量化，权重 ~1.0 GB。
- **perplexity 评测文本仅 169 字符**：GPTQ 的数字也是在这个短文本上算的，换长语料（wikitext）
  数值会变，但「RTN → GPTQ 差 16 倍」的方向不会变。

---

## 测试矩阵

`tests/test_paged_kv.py`（Phase 2，12 个用例）：

| 用例 | 断言 |
|---|---|
| `test_blocks_for` | 向上取整的块数公式（0/1/16/17/32） |
| `test_allocator_basic` | 分配 4 块 → 满 → 抛错 → 归还 → 能再分配 |
| `test_allocator_free_block_and_util` | `free_block` 与 `utilization` |
| `test_block_table_bookkeeping` | 块表的 append/pop/clear/capacity |
| `test_allocator_grows_on_demand` | 16 token 占 1 块，第 17 个才占第 2 块 |
| `test_materialize_follows_block_table_order` | 乱序块表时仍按逻辑顺序还原（守 permute bug） |
| `test_free_returns_blocks` | free 后 allocator 归零 |
| `test_paged_matches_simple_kvcache_logits` | 同一 prompt，paged 与 simple 的 logits 逐位一致（<1e-5） |
| `test_quantized_block_size_does_not_change_output` | block_size 3/8/16 产出同一份 logits |
| `test_engine_paged_greedy_matches_hf` | `LLMEngine(paged=True)` 端到端 greedy 与 HF 一致，且跑完块全部归还 |
| `test_engine_paged_and_simple_agree` | 同一配置 paged 与 simple 输出一致 |
| `test_naive_preallocation_vs_paged_ratio` | 显存比值 > 3× |

`tests/test_correctness.py`（Phase 0/1，4 个用例）：

| 用例 | 断言 |
|---|---|
| `test_single_step_logits_match` | prefill 整段 logits 与 HF 最大差 < 1e-4 |
| `test_decode_logits_match_with_cache` | 走 `SimpleKVCache` 的 decode logits 与 HF 全序列前向最大差 < 1e-4 |
| `test_greedy_generation_matches_hf` | 16 token greedy 与 HF `generate()` 逐 id 完全一致 |
| `test_engine_generate_matches_hf` | `LLMEngine.generate()` 端到端 greedy 一致，且 `ttft_ms > 0`、`tpot_ms > 0` |

测试**不下载模型**：fixture 用 `Qwen2Config` 构造一个 2 层 / 4 头 / 2 KV 头 / hidden 64 的
随机权重模型，`save_pretrained` 到临时目录，再走 `load_weights` 加载。
这样每次改 `qwen2.py` / `kv_cache.py` 之后能秒级回归，不用等 GPU。

`tests/test_continuous_batching.py`（Phase 3，14 个用例）：Sequence 状态机、Scheduler 的
token budget / chunked prefill / 抢占、`forward_packed` 与逐条串行 logits 一致、并发 greedy
与 HF 一致、抢占后仍一致、吞吐对照。
`tests/test_ops.py`（Phase 4，6 个用例，需 CUDA + Triton，否则 skip）：`rms_norm`（含 residual）、
`silu_mul`、`apply_rope`、`paged_flash_decode`（含 int8-KV 版）逐个与 torch 回退比数值。
Phase 7 追加 `test_paged_varlen_attn_matches_torch`（混合 prefill/decode、跨块、GQA、causal）。

`tests/test_quant.py`（Phase 5，6 个用例）：打包/解包往返、符号扩展、torch 回退误差
（cosine > 0.99 且 L2rel < 0.15）、3D 输入、group_size 保真度单调、Triton vs torch（需 CUDA）。

`tests/test_server.py`（Phase 6，4 个用例）：`/health`、`/v1/models`、非流式 JSON、SSE 与非流式
文本一致、4 并发请求真的被批处理（step 数 ≤ 12 而不是串行的 24）。

`tests/test_cuda_graph.py`（Phase 8，5 个用例，需 Triton + CUDA 否则 skip）：`static_decode`
路径与 eager 一致；捕获 + 连续 6 步 replay（跨块边界）与 eager 一致；batch 4/1/3/4 交替换图
与 eager 一致；引擎级 `use_cuda_graph=True/False` 的 greedy 输出完全一致；
**W4A16 量化路径 + CUDA Graph**（`w4a16_linear` 也能被捕获，与量化 eager 输出一致、
且与 fp16 输出不同）。

`tests/test_prefix_cache.py`（Phase 9，7 个用例）：块引用计数（共享块 retain/release
才回池）、`register_prefix` 只登已写满的完整块、`match_prefix` 命中/不命中、
块回池后 index 保留（可 revive）、块被 `allocate()` 重写前 `on_allocate` 清条目、
端到端 greedy 与关 prefix cache 输出一致、同前缀并发请求的峰值块占用更低。

`tests/test_speculative.py`（Phase 9，4 个用例）：draft==target 时全接受（α=1.0 且
`tokens_per_target_forward>1.5`）且输出与 target 贪心一致；扰动 draft 后拒绝路径的输出
仍与 target 贪心逐位一致；`truncate()` 回滚块表与 `seq_len`；γ=1 退化仍一致。

**当前结果**（Phase 9 完成后）：GPU（3080Ti）上 **62 passed / 1 deselected**
（deselect 的是 `test_concurrent_throughput_beats_serial`，CPU 计时对比在共享机器上不稳定）；
纯 CPU 上 **50 passed / 13 skipped**（Triton、CUDA Graph、int8 KV kernel 等 GPU 用例整份跳过）。

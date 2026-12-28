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

## 测试矩阵

`tests/test_correctness.py`（`pytest tests/test_correctness.py -q`，CPU、8 秒内）：

| 用例 | 断言 |
|---|---|
| `test_single_step_logits_match` | prefill 整段 logits 与 HF 最大差 < 1e-4 |
| `test_decode_logits_match_with_cache` | 走 `SimpleKVCache` 的 decode logits 与 HF 全序列前向最大差 < 1e-4 |
| `test_greedy_generation_matches_hf` | 16 token greedy 与 HF `generate()` 逐 id 完全一致 |
| `test_engine_generate_matches_hf` | `LLMEngine.generate()` 端到端 greedy 一致，且 `ttft_ms > 0`、`tpot_ms > 0` |

测试**不下载模型**：fixture 用 `Qwen2Config` 构造一个 2 层 / 4 头 / 2 KV 头 / hidden 64 的
随机权重模型，`save_pretrained` 到临时目录，再走 `load_weights` 加载。
这样每次改 `qwen2.py` 之后能秒级回归，不用等 GPU。

真实的 1.5B 对齐验证（20 条 prompt、真实 tokenizer）留在 GPU 机器上做。

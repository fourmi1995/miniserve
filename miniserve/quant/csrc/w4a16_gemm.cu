// 注意：这是**未接入引擎**的探索原型（W4A16 int4 tensor core 路线，v5）。
// 结论：四档 M 上全面输给 Triton v3（见 docs/benchmark.md §5.1），默认路径仍是
// miniserve/quant/kernel.py 的 Triton kernel；本文件仅作为实验记录保留。
// 编译方式见 torch.utils.cpp_extension.load(sources=[...], extra_cuda_cflags=["-arch=sm_86"]).
//
// W4A16 GEMM v5 on int4 tensor core（激活量化拆成独立小 kernel，主 kernel 无 smem/barrier）。
//
// v4 的问题（down_proj 只有 0.5× fp16）：
//   1. 每个 CTA 在每个 group 开头都要重新量化的激活（70 个 group → 140 次 syncthreads）；
//   2. 内层循环 load→mma 之间无预取，HBM 延迟（~500 cycle）完全暴露。
// v5 的结构：
//   Kernel A（quantize_act，极小）：x [M,K] fp16 → XH/XL [M,K/8] 两个 int4 打包 + XS [M,K/GRP] scale。
//     按 (row, group) 一个 warp 一个任务：16 个 lane 各处理 1 个 int32 词，warp 内归约 max。
//     所有 CTA 读同一份 XH/XL（L2 命中），量化的 O(M*K) 只做一次而不是 N/BN 次。
//   Kernel B（gemm）：无 smem、无 barrier 的主循环，纯寄存器流式：
//     - A 从 XH/XL 直接按 mma fragment 读（L2 热）；
//     - B 从 QW 直接按 int32 读（每 lane 2 词/子块），nibble 原样进 mma；
//     - 双缓冲预取下一步的 A/B（显式寄存器 ping-pong），把 HBM 延迟藏到 mma 后面；
//     - 组末把 int32 累加器转 fp32 乘 sx*sw 累进 acc。
//
// (BM, BN) 按 M/N 选：BM=16*MW，BN=8*NSUB*NW；窄 N 用 NSUB=1（BN=32），宽 N 用 NSUB=2（BN=64）。

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

__device__ __forceinline__ void mma_s4(
    int& c0, int& c1, int& c2, int& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// ---- Kernel A：激活量化（warp 粒度：1 warp = 1 个 (row, group)） ----
template <int GRP>
__global__ void quantize_act_kernel(const __half* __restrict__ X,
                                    uint32_t* __restrict__ XH, uint32_t* __restrict__ XL,
                                    float* __restrict__ XS,
                                    int M, int K) {
    constexpr int WORDS = GRP / 8;             // 128→16, 64→8
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int n_groups = K / GRP;
    const int row = warp_global / n_groups;
    const int grp = warp_global - row * n_groups;
    if (row >= M) return;

    const __half* xp = X + (size_t)row * K + grp * GRP;
    float mx = 0.f;
    if (lane < WORDS) {
        #pragma unroll
        for (int b = 0; b < 8; ++b)
            mx = fmaxf(mx, fabsf(__half2float(xp[lane * 8 + b])));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
    const float safe = fmaxf(mx, 1e-8f);
    const float inv_sx = 119.f / safe;
    if (lane == 0) XS[(size_t)row * n_groups + grp] = safe / 119.f;
    if (lane < WORDS) {
        uint32_t hi = 0, lo = 0;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            int q = __float2int_rn(__half2float(xp[lane * 8 + b]) * inv_sx);
            q = max(-119, min(119, q));
            int l = q & 0xF;
            l = (l >= 8) ? l - 16 : l;
            int h = (q - l) >> 4;
            hi |= (uint32_t)(h & 0xF) << (4 * b);
            lo |= (uint32_t)(l & 0xF) << (4 * b);
        }
        const int k_words = K / 8;
        const size_t off = (size_t)row * k_words + grp * WORDS + lane;
        XH[off] = hi;
        XL[off] = lo;
    }
}

// ---- Kernel B：主 GEMM（无 smem / 无 barrier，寄存器双缓冲） ----
template <int GRP, int MW, int NW, int NSUB>
__global__ void __launch_bounds__(MW * NW * 32)
w4a16_gemm_kernel(const uint32_t* __restrict__ XH, const uint32_t* __restrict__ XL,
                  const float* __restrict__ XS,
                  const uint32_t* __restrict__ QW, const __half* __restrict__ SCALES,
                  const __half* __restrict__ BIAS, __half* __restrict__ OUT,
                  int M, int N, int K, int has_bias) {
    constexpr int BM = 16 * MW;
    constexpr int BN = 8 * NSUB * NW;
    constexpr int STEPS_PER_GRP = GRP / 64;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;          // 0..7
    const int t = lane & 3;           // 0..3
    const int mw = warp / NW;
    const int nw = warp % NW;

    const int m0 = blockIdx.x * BM + mw * 16;
    const int nbase = blockIdx.y * BN + nw * 8 * NSUB;

    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const int k_words = K / 8;
    const int n_groups = K / GRP;
    const int total_steps = K / 64;

    float acc[NSUB][4];
    #pragma unroll
    for (int s = 0; s < NSUB; ++s)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[s][i] = 0.f;

    // 一次 load：A 的 8 个 hi/lo word + NSUB 个子块的 B（各 2 word）
    struct Regs {
        uint32_t ah0, ah1, ah2, ah3;
        uint32_t al0, al1, al2, al3;
        uint32_t b0[NSUB], b1[NSUB];
    };
    auto load_step = [&](Regs& r, int step) __attribute__((always_inline)) {
        const int word0 = step * 8;
        if (r0 < M) {
            const size_t base = (size_t)r0 * k_words + word0;
            r.ah0 = XH[base + t];     r.ah1 = XH[(size_t)r1 * k_words + word0 + t];
            r.ah2 = XH[base + t + 4]; r.ah3 = XH[(size_t)r1 * k_words + word0 + t + 4];
            r.al0 = XL[base + t];     r.al1 = XL[(size_t)r1 * k_words + word0 + t];
            r.al2 = XL[base + t + 4]; r.al3 = XL[(size_t)r1 * k_words + word0 + t + 4];
        } else {
            r.ah0 = r.ah1 = r.ah2 = r.ah3 = 0;
            r.al0 = r.al1 = r.al2 = r.al3 = 0;
        }
        if (r1 >= M) { r.ah1 = r.ah3 = r.al1 = r.al3 = 0; }

        #pragma unroll
        for (int s = 0; s < NSUB; ++s) {
            const int brow = nbase + s * 8 + g;
            if (brow < N) {
                const size_t base = (size_t)brow * k_words + word0;
                r.b0[s] = QW[base + t];
                r.b1[s] = QW[base + t + 4];
            } else {
                r.b0[s] = 0; r.b1[s] = 0;
            }
        }
    };

    Regs cur, nxt;
    load_step(cur, 0);

    int32_t ag[NSUB][4];
    #pragma unroll
    for (int s = 0; s < NSUB; ++s)
        #pragma unroll
        for (int i = 0; i < 4; ++i) ag[s][i] = 0;

    int grp = 0;
    int sstep = 0;
    for (int step = 0; step < total_steps; ++step) {
        if (step + 1 < total_steps) load_step(nxt, step + 1);

        #pragma unroll
        for (int s = 0; s < NSUB; ++s) {
            int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            int32_t l0 = 0, l1 = 0, l2 = 0, l3 = 0;
            mma_s4(h0, h1, h2, h3, cur.ah0, cur.ah1, cur.ah2, cur.ah3, cur.b0[s], cur.b1[s]);
            mma_s4(l0, l1, l2, l3, cur.al0, cur.al1, cur.al2, cur.al3, cur.b0[s], cur.b1[s]);
            ag[s][0] += h0 * 16 + l0;
            ag[s][1] += h1 * 16 + l1;
            ag[s][2] += h2 * 16 + l2;
            ag[s][3] += h3 * 16 + l3;
        }

        ++sstep;
        if (sstep == STEPS_PER_GRP) {
            const float sx0 = (r0 < M) ? XS[(size_t)r0 * n_groups + grp] : 0.f;
            const float sx1 = (r1 < M) ? XS[(size_t)r1 * n_groups + grp] : 0.f;
            #pragma unroll
            for (int s = 0; s < NSUB; ++s) {
                const int n_a = nbase + s * 8 + 2 * t;
                const int n_b = n_a + 1;
                const float sw_a = (n_a < N) ? __half2float(SCALES[(size_t)n_a * n_groups + grp]) : 0.f;
                const float sw_b = (n_b < N) ? __half2float(SCALES[(size_t)n_b * n_groups + grp]) : 0.f;
                acc[s][0] += (float)ag[s][0] * sx0 * sw_a;
                acc[s][1] += (float)ag[s][1] * sx0 * sw_b;
                acc[s][2] += (float)ag[s][2] * sx1 * sw_a;
                acc[s][3] += (float)ag[s][3] * sx1 * sw_b;
                ag[s][0] = ag[s][1] = ag[s][2] = ag[s][3] = 0;
            }
            ++grp;
            sstep = 0;
        }

        cur = nxt;
    }

    // ---- epilogue ----
    #pragma unroll
    for (int s = 0; s < NSUB; ++s) {
        const int n_a = nbase + s * 8 + 2 * t;
        const int n_b = n_a + 1;
        const float b_a = (has_bias && n_a < N) ? __half2float(BIAS[n_a]) : 0.f;
        const float b_b = (has_bias && n_b < N) ? __half2float(BIAS[n_b]) : 0.f;
        if (r0 < M) {
            if (n_a < N) OUT[(size_t)r0 * N + n_a] = __float2half(acc[s][0] + b_a);
            if (n_b < N) OUT[(size_t)r0 * N + n_b] = __float2half(acc[s][1] + b_b);
        }
        if (r1 < M) {
            if (n_a < N) OUT[(size_t)r1 * N + n_a] = __float2half(acc[s][2] + b_a);
            if (n_b < N) OUT[(size_t)r1 * N + n_b] = __float2half(acc[s][3] + b_b);
        }
    }
}

template <int GRP, int MW, int NW, int NSUB>
void launch_gemm(const uint32_t* xh, const uint32_t* xl, const float* xs,
                 const uint32_t* qw, const __half* sc, const __half* bias, __half* out,
                 int M, int N, int K, int has_bias, cudaStream_t stream) {
    constexpr int BM = 16 * MW, BN = 8 * NSUB * NW, NT = MW * NW * 32;
    dim3 grid((M + BM - 1) / BM, (N + BN - 1) / BN);
    w4a16_gemm_kernel<GRP, MW, NW, NSUB><<<grid, NT, 0, stream>>>(
        xh, xl, xs, qw, sc, bias, out, M, N, K, has_bias);
}

}  // namespace

torch::Tensor w4a16_mma(torch::Tensor x, torch::Tensor qweight, torch::Tensor scales,
                        torch::Tensor bias, int group_size, bool has_bias) {
    int M = x.size(0), K = x.size(1), N = qweight.size(0);
    auto dev = x.device();
    auto out = torch::empty({M, N}, x.options());
    auto xh = torch::empty({M, K / 8}, x.options().dtype(torch::kInt32));
    auto xl = torch::empty({M, K / 8}, x.options().dtype(torch::kInt32));
    auto xs = torch::empty({M, K / group_size}, x.options().dtype(torch::kFloat32));
    cudaStream_t st = at::cuda::getCurrentCUDAStream();

    const int n_groups = K / group_size;
    const int warps = M * n_groups;
    const int threads = 128;   // 4 warps/block
    const int blocks = (warps * 32 + threads - 1) / threads;

    if (group_size == 128) {
        quantize_act_kernel<128><<<blocks, threads, 0, st>>>(
            (const __half*)x.data_ptr(), (uint32_t*)xh.data_ptr(), (uint32_t*)xl.data_ptr(),
            (float*)xs.data_ptr(), M, K);
    } else if (group_size == 64) {
        quantize_act_kernel<64><<<blocks, threads, 0, st>>>(
            (const __half*)x.data_ptr(), (uint32_t*)xh.data_ptr(), (uint32_t*)xl.data_ptr(),
            (float*)xs.data_ptr(), M, K);
    } else {
        TORCH_CHECK(false, "group_size must be 64 or 128");
    }

    const __half* bp = has_bias ? (const __half*)bias.data_ptr() : nullptr;
    const bool wide_n = N > 4096;

#define DISPATCH_N(GRP, MW_)                                                              \
    do {                                                                                  \
        if (wide_n)                                                                       \
            launch_gemm<GRP, MW_, 4, 2>(                                                  \
                (const uint32_t*)xh.data_ptr(), (const uint32_t*)xl.data_ptr(),           \
                (const float*)xs.data_ptr(), (const uint32_t*)qweight.data_ptr(),          \
                (const __half*)scales.data_ptr(), bp, (__half*)out.data_ptr(),            \
                M, N, K, has_bias, st);                                                   \
        else                                                                              \
            launch_gemm<GRP, MW_, 4, 1>(                                                  \
                (const uint32_t*)xh.data_ptr(), (const uint32_t*)xl.data_ptr(),           \
                (const float*)xs.data_ptr(), (const uint32_t*)qweight.data_ptr(),          \
                (const __half*)scales.data_ptr(), bp, (__half*)out.data_ptr(),            \
                M, N, K, has_bias, st);                                                   \
    } while (0)
#define DISPATCH_GRP(GRP)                                \
    do {                                                 \
        if (M <= 16)      DISPATCH_N(GRP, 1);            \
        else if (M <= 32) DISPATCH_N(GRP, 2);            \
        else              DISPATCH_N(GRP, 4);            \
    } while (0)

    if (group_size == 128) DISPATCH_GRP(128);
    else if (group_size == 64) DISPATCH_GRP(64);
    else TORCH_CHECK(false, "group_size must be 64 or 128");

#undef DISPATCH_GRP
#undef DISPATCH_N
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("w4a16_mma", &w4a16_mma, "W4A16 GEMM via int4 tensor core mma.sync");
}

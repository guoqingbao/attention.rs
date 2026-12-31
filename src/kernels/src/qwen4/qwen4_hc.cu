#include <cstdint>
// Qwen4 (Qwen3.8-Flash-Next) Gated Residual / Hyper-Connection kernels.
//
// Reference: HuggingFace transformers `Qwen4ExpTextGatedResidual`
// (models/qwen4_exp/modeling_qwen4_exp.py):
//
//   read (mix):
//     normed  = grouped_rmsnorm(hyper_input, group=hidden) * (1 + w_norm)
//     mix_dn  = silu(W_down @ normed / hc)                      [lowrank]
//     mix_up  = sigmoid(W_up @ mix_dn)                          [hc*hidden]
//     mixed   = mean_h(mix_up[h] * normed[h])                   [hidden]
//   combine (inject gates, computed together with read):
//     inject  = 2 * sigmoid(W_inject @ normed / hc)             [hc]
//   write:
//     hyper_out[h] = hyper_in[h] + inject[h] * block_out        elementwise
//
// Grouped read uses separate normalization, projection and mixing stages.
//
// Dtype-generic: BF16 (SM80+), F16 (SM70/75 fallback), F32. All math is
// done in FP32; only loads/stores convert, so no arch-specific intrinsics
// are needed (warp shuffles and atomicAdd on float work on SM70+).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int QWEN4_HC_MAX_HC = 16;
constexpr int QWEN4_HC_MAX_LOWRANK = 1024;
constexpr int QWEN4_HC_THREADS = 256;

__device__ __forceinline__ float hc_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float hc_to_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float hc_to_f32(float v) { return v; }

__device__ __forceinline__ void hc_from_f32(float v, __nv_bfloat16* out) {
  *out = __float2bfloat16(v);
}
__device__ __forceinline__ void hc_from_f32(float v, __half* out) {
  *out = __float2half(v);
}
__device__ __forceinline__ void hc_from_f32(float v, float* out) { *out = v; }

template <typename T>
__global__ void qwen4_hc_read_kernel(
    const T* __restrict__ hyper_input,   // [seq, hc*hidden]
    const T* __restrict__ norm_weight,   // [hc*hidden] (stored zero-centered; +1 applied)
    const T* __restrict__ mix_down_weight, // [lowrank, hc*hidden]
    const T* __restrict__ mix_up_weight,   // [hc*hidden, lowrank]
    const T* __restrict__ inject_weight,   // [hc, hc*hidden] or nullptr
    T* __restrict__ mixed_out,             // [seq, hidden]
    T* __restrict__ inject_out,            // [seq, hc] or nullptr
    T* __restrict__ normed_scratch,        // [seq, hc*hidden]
    int seq_len,
    int hc,
    int hidden,
    int lowrank,
    float eps) {
    const int token = blockIdx.x;
    if (token >= seq_len) return;
    const int hc_hidden = hc * hidden;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int NWARPS = QWEN4_HC_THREADS / 32;

    const T* x = hyper_input + (size_t)token * hc_hidden;
    T* normed = normed_scratch + (size_t)token * hc_hidden;

    __shared__ float ssq[QWEN4_HC_MAX_HC];
    __shared__ float mix_down_sh[QWEN4_HC_MAX_LOWRANK];

    if (tid < hc) ssq[tid] = 0.0f;
    __syncthreads();

    // 1) grouped sum of squares (group = one residual branch of `hidden`).
    // Warp lanes always cover 32 consecutive elements; when hidden is a
    // multiple of 32 a warp iteration stays inside one group, so reduce in
    // the warp and do a single atomicAdd instead of one per element.
    if ((hidden & 31) == 0) {
        for (int base = warp * 32; base < hc_hidden; base += QWEN4_HC_THREADS) {
            const int i = base + lane;
            const float xv = hc_to_f32(x[i]);
            float sq = xv * xv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
            if (lane == 0) atomicAdd(&ssq[i / hidden], sq);
        }
    } else {
        for (int i = tid; i < hc_hidden; i += QWEN4_HC_THREADS) {
            const float xv = hc_to_f32(x[i]);
            atomicAdd(&ssq[i / hidden], xv * xv);
        }
    }
    __syncthreads();

    // 2) normed = x * (1 + w) * rsqrt(mean_g(x^2) + eps)
    for (int i = tid; i < hc_hidden; i += QWEN4_HC_THREADS) {
        const float inv_rms = rsqrtf(ssq[i / hidden] / (float)hidden + eps);
        hc_from_f32(hc_to_f32(x[i]) * (1.0f + hc_to_f32(norm_weight[i])) * inv_rms,
                    &normed[i]);
    }
    __syncthreads();

    // 3) mix_down[r] = silu((W_down[r] . normed) / hc) — one warp per row
    for (int r = warp; r < lowrank; r += NWARPS) {
        const T* wrow = mix_down_weight + (size_t)r * hc_hidden;
        float acc = 0.0f;
        for (int i = lane; i < hc_hidden; i += 32) {
            acc += hc_to_f32(wrow[i]) * hc_to_f32(normed[i]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            const float v = acc / (float)hc;
            mix_down_sh[r] = v / (1.0f + expf(-v)); // silu
        }
    }
    __syncthreads();

    // 4) mixed[d] = mean_h( sigmoid(W_up[h*hidden+d] . mix_down) * normed[h*hidden+d] )
    // One warp per output dim: lanes stride the lowrank reduction so global
    // loads are coalesced (32 consecutive elements per transaction) and the
    // reduction is a warp shuffle instead of a serial per-thread loop.
    T* mixed = mixed_out + (size_t)token * hidden;
    for (int d = warp; d < hidden; d += NWARPS) {
        float acc = 0.0f;
        for (int h = 0; h < hc; ++h) {
            const int idx = h * hidden + d;
            const T* wrow = mix_up_weight + (size_t)idx * lowrank;
            float macc = 0.0f;
            for (int r = lane; r < lowrank; r += 32) {
                macc += hc_to_f32(wrow[r]) * mix_down_sh[r];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) macc += __shfl_down_sync(0xffffffffu, macc, off);
            // All lanes hold the reduced value after the broadcast-free variant below.
            macc = __shfl_sync(0xffffffffu, macc, 0);
            const float gate = 1.0f / (1.0f + expf(-macc));
            acc += gate * hc_to_f32(normed[idx]);
        }
        if (lane == 0) {
            hc_from_f32(acc / (float)hc, &mixed[d]);
        }
    }

    // 5) inject[h] = 2 * sigmoid((W_inject[h] . normed) / hc) — one warp per branch
    if (inject_weight != nullptr && inject_out != nullptr) {
        T* inject = inject_out + (size_t)token * hc;
        for (int h = warp; h < hc; h += NWARPS) {
            const T* wrow = inject_weight + (size_t)h * hc_hidden;
            float acc = 0.0f;
            for (int i = lane; i < hc_hidden; i += 32) {
                acc += hc_to_f32(wrow[i]) * hc_to_f32(normed[i]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) {
                hc_from_f32(2.0f / (1.0f + expf(-acc / (float)hc)), &inject[h]);
            }
        }
    }
}

// Match Candle's grouped RMS reduction. Each thread folds four lanes of
// the original 1024-lane tree before the block and warp reductions.
template <typename T>
__global__ void hc_group_norm(const T* input, const T* weight, T* out,
                              int hc, int hidden, float eps) {
    const int lane = threadIdx.x;
    const size_t base = (size_t)blockIdx.x * hidden;
    const int w = (blockIdx.x % hc) * hidden;
    float sums[4] = {};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        for (int j = lane + 256 * i; j < hidden; j += 1024) {
            const float x = hc_to_f32(input[base + j]);
            sums[i] += __fmul_rn(x, x);
        }
    }
    __shared__ float buf[256];
    buf[lane] = (sums[0] + sums[2]) + (sums[1] + sums[3]);
    __syncthreads();
    for (int stride = 128; stride >= 32; stride >>= 1) {
        if (lane < stride) buf[lane] += buf[lane + stride];
        __syncthreads();
    }
    if (lane < 32) {
        float sum = buf[lane];
        for (int step = 16; step; step >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, step);
        if (lane == 0) buf[0] = sqrtf(__fmul_rn(sum, 1.f / hidden) + eps);
    }
    __syncthreads();
    for (int j = lane; j < hidden; j += 256) {
        const float x = hc_to_f32(input[base + j]) / buf[0];
        hc_from_f32(x * (1.f + hc_to_f32(weight[w + j])), out + base + j);
    }
}

// 2048-wide Qwen4 branches. Retain inputs and weights across the reduction.
// The first warp folds the eight partial rows in the same order as the
// generic shared-memory tree, saving three block-wide barriers.
template <typename T>
__global__ void hc_norm_2048(const T* __restrict__ input, const T* __restrict__ weight,
                            T* __restrict__ out, int hc, float eps) {
    const int lane = threadIdx.x;
    const size_t base = (size_t)blockIdx.x * 2048 + lane;
    const int w = (blockIdx.x % hc) * 2048 + lane;
    float x[8], scale[8], s[4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i] = hc_to_f32(input[base + 256 * i]);
        scale[i] = 1.f + hc_to_f32(weight[w + 256 * i]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        s[i] = __fmul_rn(x[i], x[i]) + __fmul_rn(x[i+4], x[i+4]);
    __shared__ float buf[256];
    buf[lane] = (s[0] + s[2]) + (s[1] + s[3]);
    __syncthreads();
    if (lane < 32) {
        float a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            a[i] = buf[lane + i * 32] + buf[lane + i * 32 + 128];
        float sum = (a[0] + a[2]) + (a[1] + a[3]);
        #pragma unroll
        for (int step = 16; step; step >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, step);
        if (lane == 0) buf[0] = sqrtf(__fmul_rn(sum, 1.f / 2048) + eps);
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        hc_from_f32((x[i] / buf[0]) * scale[i], out + base + i * 256);
}

// The last hc rows of the packed down projection produce the write gates.
template <typename T>
__global__ void hc_activate(const T* packed, T* down, T* inject, int tokens,
                            int hc, int rank) {
    const int width = rank + (inject ? hc : 0);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * width) return;
    const int token = i / width;
    const int col = i % width;
    const float x = hc_to_f32(packed[i]) / hc;
    const float denom = 1.f + expf(-x);
    if (col < rank)
        hc_from_f32(x / denom, down + token * rank + col);
    else
        hc_from_f32(2.f / denom, inject + token * hc + col - rank);
}

template <typename T>
__global__ void hc_mix(const T* normed, const T* logits, T* mixed,
                       int tokens, int hc, int hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * hidden) return;
    const int token = i / hidden;
    const int col = i % hidden;
    float sum = 0.f;
    for (int h = 0; h < hc; ++h) {
        const size_t idx = ((size_t)token * hc + h) * hidden + col;
        // Preserve activation rounding at the sigmoid and product boundaries.
        T gate, product;
        hc_from_f32(1.f / (1.f + expf(-hc_to_f32(logits[idx]))), &gate);
        hc_from_f32(hc_to_f32(gate) * hc_to_f32(normed[idx]), &product);
        sum += hc_to_f32(product);
    }
    T rounded;
    hc_from_f32(sum, &rounded);
    hc_from_f32(hc_to_f32(rounded) / hc, mixed + i);
}

// Stream the four residual branches in vector loads. Each block owns
// a complete 2048-channel token and can reuse its value across branches.
using HcBF = __nv_bfloat16;
__global__ void hc_write_four(const uint4 *hyper, const uint4 *block, const HcBF *inject, uint4 *out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const uint4 v = block[i];
    #pragma unroll
    for (int branch = 0; branch < 4; ++branch) {
        const int index = (blockIdx.x * 4 + branch) * 256 + threadIdx.x;
        const uint4 x = hyper[index];
        const float scale = hc_to_f32(inject[blockIdx.x * 4 + branch]);
        uint4 result;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float a = hc_to_f32(reinterpret_cast<const HcBF*>(&x)[j]);
            const float b = hc_to_f32(reinterpret_cast<const HcBF*>(&v)[j]);
            hc_from_f32(a + scale * b, reinterpret_cast<HcBF*>(&result) + j);
        }
        out[index] = result;
    }
}

__global__ void hc_mix_four(const uint4* normed, const uint4* logits, uint4* mixed) {
    float sums[8] = {};
    #pragma unroll
    for (int branch = 0; branch < 4; ++branch) {
        const int i = (blockIdx.x * 4 + branch) * 256 + threadIdx.x;
        const uint4 n = normed[i], x = logits[i];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float logit = hc_to_f32(reinterpret_cast<const HcBF*>(&x)[j]);
            const HcBF gate = __float2bfloat16(1.f / (1.f + expf(-logit)));
            const float w = hc_to_f32(reinterpret_cast<const HcBF*>(&n)[j]);
            sums[j] += hc_to_f32(__float2bfloat16(hc_to_f32(gate) * w));
        }
    }
    uint4 result;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        hc_from_f32(hc_to_f32(__float2bfloat16(sums[j])) * 0.25f, reinterpret_cast<HcBF*>(&result) + j);
    mixed[blockIdx.x * 256 + threadIdx.x] = result;
}

template <typename T>
__global__ void qwen4_hc_write_kernel(
    const T* __restrict__ hyper_input, // [seq, hc*hidden]
    const T* __restrict__ block_output, // [seq, hidden]
    const T* __restrict__ inject,       // [seq, hc]
    T* __restrict__ out,                // [seq, hc*hidden]
    int seq_len,
    int hc,
    int hidden) {
    const int token = blockIdx.x;
    if (token >= seq_len) return;
    const int hc_hidden = hc * hidden;
    const T* hyper = hyper_input + (size_t)token * hc_hidden;
    const T* block = block_output + (size_t)token * hidden;
    const T* gate = inject + (size_t)token * hc;
    T* o = out + (size_t)token * hc_hidden;

    for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < hc_hidden; i += blockDim.x * gridDim.y) {
        const int h = i / hidden;
        const float g = hc_to_f32(gate[h]);
        hc_from_f32(hc_to_f32(hyper[i]) + g * hc_to_f32(block[i - h * hidden]), &o[i]);
    }
}

} // namespace

// dtype: 0 = BF16, 1 = F16, 2 = F32
extern "C" int qwen4_hc_read(
    const void* hyper_input,
    const void* norm_weight,
    const void* mix_down_weight,
    const void* mix_up_weight,
    const void* inject_weight,
    void* mixed_out,
    void* inject_out,
    void* normed_scratch,
    int seq_len,
    int hc,
    int hidden,
    int lowrank,
    float eps,
    int dtype,
    cudaStream_t stream) {
    if (seq_len <= 0) return 0;
    if (hc <= 0 || hc > QWEN4_HC_MAX_HC || hidden <= 0 || lowrank <= 0 ||
        lowrank > QWEN4_HC_MAX_LOWRANK) {
        return -1;
    }
    if (dtype == 1) {
        qwen4_hc_read_kernel<__half><<<seq_len, QWEN4_HC_THREADS, 0, stream>>>(
            reinterpret_cast<const __half*>(hyper_input),
            reinterpret_cast<const __half*>(norm_weight),
            reinterpret_cast<const __half*>(mix_down_weight),
            reinterpret_cast<const __half*>(mix_up_weight),
            reinterpret_cast<const __half*>(inject_weight),
            reinterpret_cast<__half*>(mixed_out),
            reinterpret_cast<__half*>(inject_out),
            reinterpret_cast<__half*>(normed_scratch),
            seq_len, hc, hidden, lowrank, eps);
    } else if (dtype == 2) {
        qwen4_hc_read_kernel<float><<<seq_len, QWEN4_HC_THREADS, 0, stream>>>(
            reinterpret_cast<const float*>(hyper_input),
            reinterpret_cast<const float*>(norm_weight),
            reinterpret_cast<const float*>(mix_down_weight),
            reinterpret_cast<const float*>(mix_up_weight),
            reinterpret_cast<const float*>(inject_weight),
            reinterpret_cast<float*>(mixed_out),
            reinterpret_cast<float*>(inject_out),
            reinterpret_cast<float*>(normed_scratch),
            seq_len, hc, hidden, lowrank, eps);
    } else {
        qwen4_hc_read_kernel<__nv_bfloat16><<<seq_len, QWEN4_HC_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hyper_input),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight),
            reinterpret_cast<const __nv_bfloat16*>(mix_down_weight),
            reinterpret_cast<const __nv_bfloat16*>(mix_up_weight),
            reinterpret_cast<const __nv_bfloat16*>(inject_weight),
            reinterpret_cast<__nv_bfloat16*>(mixed_out),
            reinterpret_cast<__nv_bfloat16*>(inject_out),
            reinterpret_cast<__nv_bfloat16*>(normed_scratch),
            seq_len, hc, hidden, lowrank, eps);
    }
    return (int)cudaGetLastError();
}

// dtype: 0 = BF16, 1 = F16, 2 = F32
extern "C" int qwen4_hc_write(
    const void* hyper_input,
    const void* block_output,
    const void* inject,
    void* out,
    int seq_len,
    int hc,
    int hidden,
    int dtype,
    cudaStream_t stream) {
    if (seq_len <= 0) return 0;
    if (hc <= 0 || hc > QWEN4_HC_MAX_HC || hidden <= 0) return -1;
    if (seq_len >= 256 && hc == 4 && hidden == 2048 && dtype == 0 &&
        ((uintptr_t(hyper_input) | uintptr_t(block_output) | uintptr_t(out)) & 15) == 0) {
        hc_write_four<<<seq_len, 256, 0, stream>>>(static_cast<const uint4*>(hyper_input),
            static_cast<const uint4*>(block_output), static_cast<const HcBF*>(inject),
            static_cast<uint4*>(out));
        return cudaGetLastError();
    }
    // A single token must be able to occupy more than one SM.
    const dim3 grid(seq_len, min(32, (hc * hidden + 255) / 256));
    if (dtype == 1) {
        qwen4_hc_write_kernel<__half><<<grid, QWEN4_HC_THREADS, 0, stream>>>(
            reinterpret_cast<const __half*>(hyper_input),
            reinterpret_cast<const __half*>(block_output),
            reinterpret_cast<const __half*>(inject),
            reinterpret_cast<__half*>(out),
            seq_len, hc, hidden);
    } else if (dtype == 2) {
        qwen4_hc_write_kernel<float><<<grid, QWEN4_HC_THREADS, 0, stream>>>(
            reinterpret_cast<const float*>(hyper_input),
            reinterpret_cast<const float*>(block_output),
            reinterpret_cast<const float*>(inject),
            reinterpret_cast<float*>(out),
            seq_len, hc, hidden);
    } else {
        qwen4_hc_write_kernel<__nv_bfloat16><<<grid, QWEN4_HC_THREADS, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(hyper_input),
            reinterpret_cast<const __nv_bfloat16*>(block_output),
            reinterpret_cast<const __nv_bfloat16*>(inject),
            reinterpret_cast<__nv_bfloat16*>(out),
            seq_len, hc, hidden);
    }
    return (int)cudaGetLastError();
}

extern "C" int qwen4_hc_group_norm(const void* input, const void* weight, void* out,
    int tokens, int hc, int hidden, float eps, int dtype, cudaStream_t stream) {
    auto launch = [&](auto value) {
        using T = decltype(value);
        if (hidden == 2048) {
            hc_norm_2048<<<tokens * hc, 256, 0, stream>>>(static_cast<const T*>(input),
                static_cast<const T*>(weight), static_cast<T*>(out), hc, eps);
            return;
        }
        hc_group_norm<<<tokens * hc, 256, 0, stream>>>(static_cast<const T*>(input),
            static_cast<const T*>(weight), static_cast<T*>(out), hc, hidden, eps);
    };
    if (dtype == 0) launch(__nv_bfloat16{});
    else if (dtype == 1) launch(half{});
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

extern "C" int qwen4_hc_activate(const void* packed, void* down, void* inject,
    int tokens, int hc, int rank, int dtype, cudaStream_t stream) {
    const int count = tokens * (rank + (inject ? hc : 0));
    auto launch = [&](auto value) {
        using T = decltype(value);
        hc_activate<<<(count + 255) / 256, 256, 0, stream>>>(static_cast<const T*>(packed),
            static_cast<T*>(down), static_cast<T*>(inject), tokens, hc, rank);
    };
    if (dtype == 0) launch(__nv_bfloat16{});
    else if (dtype == 1) launch(half{});
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

extern "C" int qwen4_hc_mix(const void* normed, const void* logits, void* mixed,
    int tokens, int hc, int hidden, int dtype, cudaStream_t stream) {
    if (tokens >= 256 && hc == 4 && hidden == 2048 && dtype == 0 &&
        ((uintptr_t(normed) | uintptr_t(logits) | uintptr_t(mixed)) & 15) == 0) {
        hc_mix_four<<<tokens, 256, 0, stream>>>(static_cast<const uint4*>(normed),
            static_cast<const uint4*>(logits), static_cast<uint4*>(mixed));
        return cudaGetLastError();
    }
    auto launch = [&](auto value) {
        using T = decltype(value);
        hc_mix<<<(tokens * hidden + 255) / 256, 256, 0, stream>>>(static_cast<const T*>(normed),
            static_cast<const T*>(logits), static_cast<T*>(mixed), tokens, hc, hidden);
    };
    if (dtype == 0) launch(__nv_bfloat16{});
    else if (dtype == 1) launch(half{});
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

template <typename T>
__global__ void qwen4_ple_conv_update_slots_kernel(
    const T* __restrict__ input,       // [batch, channels]
    const float* __restrict__ weights, // [channels, kernel_size]
    T* __restrict__ state,             // [capacity, state_len, channels]
    const int64_t* __restrict__ slots, // [batch]
    T* __restrict__ output,            // [batch, channels]
    int batch,
    int channels,
    int kernel_size,
    int dilation,
    int state_len) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch * channels) return;

    const int batch_idx = index / channels;
    const int channel = index % channels;
    const int64_t slot = slots[batch_idx];
    if (slot < 0) return;

    T* state_ptr = state + (slot * state_len * channels) + channel;
    const float* weight_ptr = weights + channel * kernel_size;
    float acc = hc_to_f32(input[index]) * weight_ptr[kernel_size - 1];
    for (int k = 0; k < kernel_size - 1; ++k) {
        const int history_pos = k * dilation;
        acc += hc_to_f32(state_ptr[history_pos * channels]) * weight_ptr[k];
    }

    // Match the eager Candle path: round the convolution accumulator to the
    // model dtype before applying SiLU, then round the result once more.
    T rounded_conv;
    hc_from_f32(acc, &rounded_conv);
    const float conv = hc_to_f32(rounded_conv);
    const float silu = conv / (1.0f + expf(-conv));
    hc_from_f32(silu, &output[index]);

    // Shift the dilated history by one token and append this input.
    for (int i = 0; i < state_len - 1; ++i) {
        state_ptr[i * channels] = state_ptr[(i + 1) * channels];
    }
    state_ptr[(state_len - 1) * channels] = input[index];
}

// Graph-safe single-token PLE depthwise causal convolution. State is stored in
// model dtype just like the eager implementation; arithmetic accumulates in
// FP32 and supports Qwen4's dilation of ngram_size.
extern "C" int qwen4_ple_conv_update_slots(
    const void* input,
    const float* weights,
    void* state,
    const int64_t* slots,
    void* output,
    int batch,
    int channels,
    int kernel_size,
    int dilation,
    int state_len,
    int dtype,
    cudaStream_t stream) {
    if (batch <= 0 || channels <= 0) return 0;
    if (kernel_size < 2 || kernel_size > 16 || dilation < 1 ||
        state_len != (kernel_size - 1) * dilation) {
        return -1;
    }
    constexpr int threads = 256;
    const int blocks = (batch * channels + threads - 1) / threads;
    if (dtype == 1) {
        qwen4_ple_conv_update_slots_kernel<__half><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __half*>(input), weights,
            reinterpret_cast<__half*>(state), slots,
            reinterpret_cast<__half*>(output), batch, channels, kernel_size,
            dilation, state_len);
    } else if (dtype == 2) {
        qwen4_ple_conv_update_slots_kernel<float><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const float*>(input), weights,
            reinterpret_cast<float*>(state), slots,
            reinterpret_cast<float*>(output), batch, channels, kernel_size,
            dilation, state_len);
    } else {
        qwen4_ple_conv_update_slots_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(input), weights,
            reinterpret_cast<__nv_bfloat16*>(state), slots,
            reinterpret_cast<__nv_bfloat16*>(output), batch, channels,
            kernel_size, dilation, state_len);
    }
    return (int)cudaGetLastError();
}

// Single-token Qwen4 shared expert. One block owns both rows of a
// gate/up pair, with an extra block for the scalar shared-expert gate.
namespace {
using BF = __nv_bfloat16;

template<int Width, int Threads>
__device__ __forceinline__ float shared_dot(const BF* x, const BF* w, int lane, int width = Width) {
    float sum = 0.f;
    #pragma unroll
    for (int k = 0; k < width; k += Threads * 8) {
        const int off = k + lane * 8;
        if constexpr (Width == 0) { if (off >= width) break; }
        const uint4 a = *reinterpret_cast<const uint4*>(x + off);
        const uint4 b = *reinterpret_cast<const uint4*>(w + off);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            sum += hc_to_f32(reinterpret_cast<const BF*>(&a)[j])
                 * hc_to_f32(reinterpret_cast<const BF*>(&b)[j]);
    }
    #pragma unroll
    for (int step = 16; step; step >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, step);
    return sum;
}

template<int Hidden>
__global__ void shared_gate_up(const BF* input, const BF* gate, const BF* up,
                               const BF* router, BF* mid, int hidden, int intermediate) {
    input += size_t(blockIdx.y) * hidden;
    mid += size_t(blockIdx.y) * (intermediate + 8);
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const BF* weight = row == intermediate ? router : (tid < 64 ? gate : up) + size_t(row) * hidden;
    const float dot = shared_dot<Hidden, 64>(input, weight, tid % 64, Hidden ? Hidden : hidden);
    __shared__ float sums[4];
    if (tid % 32 == 0) sums[tid / 32] = dot;
    __syncthreads();
    if (!tid) {
        const float g = hc_to_f32(__float2bfloat16(sums[0] + sums[1]));
        if (row == intermediate) {
            mid[row] = __float2bfloat16(1.f / (1.f + expf(-g)));
        } else {
            const float u = hc_to_f32(__float2bfloat16(sums[2] + sums[3]));
            const BF silu = __float2bfloat16(g / (1.f + expf(-g)));
            mid[row] = __float2bfloat16(hc_to_f32(silu) * u);
        }
    }
}

template<int Intermediate>
__global__ void shared_down(const BF* mid, const BF* weight, BF* output, int intermediate) {
    mid += size_t(blockIdx.y) * (intermediate + 8);
    output += size_t(blockIdx.y) * gridDim.x * 4;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const float dot = shared_dot<Intermediate, 32>(mid, weight + size_t(row) * intermediate,
        threadIdx.x % 32, Intermediate ? Intermediate : intermediate);
    if (threadIdx.x % 32 == 0)
        output[row] = __float2bfloat16(hc_to_f32(__float2bfloat16(dot)) * hc_to_f32(mid[intermediate]));
}
} // namespace

extern "C" int qwen4_shared_decode(const BF* input, const BF* gate, const BF* up,
    const BF* down, const BF* router, BF* mid, BF* output,
    int hidden, int intermediate, int rows, cudaStream_t stream) {
    // Keep the common widths unrolled. All other aligned widths use
    // the same vector loads with a guarded final iteration.
    if (hidden == 2048)
        shared_gate_up<2048><<<dim3(intermediate + 1, rows), 128, 0, stream>>>(input, gate, up, router, mid, hidden, intermediate);
    else
        shared_gate_up<0><<<dim3(intermediate + 1, rows), 128, 0, stream>>>(input, gate, up, router, mid, hidden, intermediate);
    if (intermediate == 512)
        shared_down<512><<<dim3(hidden / 4, rows), 128, 0, stream>>>(mid, down, output, intermediate);
    else
        shared_down<0><<<dim3(hidden / 4, rows), 128, 0, stream>>>(mid, down, output, intermediate);
    return cudaGetLastError();
}

// Decode for four 2048-wide residual streams and a rank-256 mixer.
// Retain BF16 boundaries after projections, sigmoid, product and branch sum.
namespace {
__global__ void hc_down_decode(const BF* normed, const BF* packed, BF* down, BF* inject) {
    normed += blockIdx.y * 8192;
    down += blockIdx.y * 256;
    if (inject) inject += blockIdx.y * 4;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float value = shared_dot<8192, 256>(normed, packed + row * 8192, tid);
    __shared__ float partial[8];
    if (tid % 32 == 0) partial[tid / 32] = value;
    __syncthreads();
    if (tid < 32) {
        value = tid < 8 ? partial[tid] : 0.f;
        #pragma unroll
        for (int i = 4; i; i >>= 1) value += __shfl_down_sync(0xffffffff, value, i);
        if (!tid) {
            float x = hc_to_f32(__float2bfloat16(value)) * .25f;
            float denom = 1.f + expf(-x);
            if (row < 256) down[row] = __float2bfloat16(x / denom);
            else inject[row - 256] = __float2bfloat16(2.f / denom);
        }
    }
}

// Each warp owns one output feature across all four branches.
__global__ void hc_up_decode(const BF* normed, const BF* down, const BF* up, BF* mixed) {
    const int col = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    float sum = 0.f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int row = h * 2048 + col;
        float dot = shared_dot<256, 32>(down, up + row * 256, lane);
        if (!lane) {
            float logit = hc_to_f32(__float2bfloat16(dot));
            BF gate = __float2bfloat16(1.f / (1.f + expf(-logit)));
            sum += hc_to_f32(__float2bfloat16(hc_to_f32(normed[row]) * hc_to_f32(gate)));
        }
    }
    if (!lane) mixed[col] = __float2bfloat16(hc_to_f32(__float2bfloat16(sum)) * .25f);
}
} // namespace

// A block owns 16 output channels across all four branches and up to
// eight tokens. Round the logits, gates and products at the same points
// as the two separate operations.
namespace {
__global__ void hc_up_mix(const BF* normed, const uint2* down, const uint2* up,
                          BF* mixed, int tokens) {
#if __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x, branch = threadIdx.y;
    const int g = lane / 4, c = lane % 4;
    const int col = blockIdx.x * 16 + g;
    const int index = branch * 2048 + col;
    up += index * 64;
    down += (g < tokens ? g : 0) * 64;
    float d[4] = {};
    #pragma unroll
    for (int j = c; j < 64; j += 4) {
        const uint2 l = up[j], h = up[j + 8 * 64], b = down[j];
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(l.x), "r"(h.x), "r"(l.y), "r"(h.y), "r"(b.x), "r"(b.y));
    }
    __shared__ float sums[4][4][32];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = c * 2 + i % 2;
        const float v = hc_to_f32(__float2bfloat16(d[i]));
        const BF gate = __float2bfloat16(1.f / (1.f + expf(-v)));
        const BF x = normed[(row < tokens ? row : 0) * 8192 + index + i / 2 * 8];
        sums[branch][i][lane] = hc_to_f32(__float2bfloat16(hc_to_f32(gate) * hc_to_f32(x)));
    }
    __syncthreads();
    const int row = c * 2 + branch % 2;
    if (row < tokens) {
        float y = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            y += sums[i][branch][lane];
        mixed[row * 2048 + col + branch / 2 * 8] = __float2bfloat16(hc_to_f32(__float2bfloat16(y)) * 0.25f);
    }
#endif
}
}

extern "C" int qwen4_hc_decode(const BF* normed, const BF* packed, const BF* up,
    BF* down, BF* inject, BF* mixed, int tokens, cudaStream_t stream) {
    hc_down_decode<<<dim3(inject ? 260 : 256, tokens), 256, 0, stream>>>(normed, packed, down, inject);
    if (tokens == 1)
        hc_up_decode<<<512, 128, 0, stream>>>(normed, down, up, mixed);
    else
        hc_up_mix<<<128, dim3(32, 4), 0, stream>>>(normed, reinterpret_cast<const uint2*>(down),
            reinterpret_cast<const uint2*>(up), mixed, tokens);
    return cudaGetLastError();
}

namespace {
// Match Candle fast_sum_f32 on aligned 2048-wide rows. Sum consecutive
// groups of four before the warp and block reductions. The other 512
// threads in the general reduction would only contribute zeros.
__device__ __forceinline__ float ple_sum(const float (&v)[4], float* partial) {
    const int t = threadIdx.x;
    float x = v[0] + v[1] + v[2] + v[3];
    #pragma unroll
    for (int step = 16; step; step >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, step);
    if (t % 32 == 0) partial[t / 32] = x;
    __syncthreads();
    if (t < 32) {
        x = t < 16 ? partial[t] : 0.f;
        #pragma unroll
        for (int step = 8; step; step >>= 1)
            x += __shfl_xor_sync(0xffffffff, x, step);
        if (t == 0) partial[0] = x;
    }
    __syncthreads();
    const float result = partial[0];
    __syncthreads();
    return result;
}

template<typename T>
__device__ __forceinline__ float ple_round(float x) {
    T y;
    hc_from_f32(x, &y);
    return hc_to_f32(y);
}

template<typename T>
__global__ void ple_gate(const T* key, const T* value, const T* query,
                         const T* wk, const T* wq, const T* wc,
                         T* gated, T* conv, int groups, float eps) {
    __shared__ float partial[16];
    const size_t base = size_t(blockIdx.x) * 2048 + 4 * threadIdx.x;
    const size_t vbase = size_t(blockIdx.x / groups) * 2048 + 4 * threadIdx.x;
    const int wbase = (blockIdx.x % groups) * 2048 + 4 * threadIdx.x;
    float k[4], q[4], a[4], b[4], g[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        k[j] = hc_to_f32(key[base + j]);
        q[j] = hc_to_f32(query[base + j]);
        // Candle materializes the products before reducing, even for FP32.
        a[j] = __fmul_rn(k[j], k[j]);
        b[j] = __fmul_rn(q[j], q[j]);
    }
    const float krms = __fsqrt_rn(ple_sum(a, partial) / 2048.f + eps);
    const float qrms = __fsqrt_rn(ple_sum(b, partial) / 2048.f + eps);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int w = wbase + j;
        const float kn = ple_round<T>(__fdiv_rn(k[j], krms) * (1.f + hc_to_f32(wk[w])));
        const float qn = ple_round<T>(__fdiv_rn(q[j], qrms) * (1.f + hc_to_f32(wq[w])));
        a[j] = ple_round<T>(__fmul_rn(kn, qn));
    }
    const float dot = ple_round<T>(ple_sum(a, partial));
    const float d = ple_round<T>(dot * 0.02209708691207961f);
    const float mag = ple_round<T>(__fsqrt_rn(fmaxf(fabsf(d), 1e-6f)));
    const float gate = ple_round<T>(__fdiv_rn(1.f, 1.f + expf(-((d > 0) - (d < 0)) * mag)));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        g[j] = ple_round<T>(gate * hc_to_f32(value[vbase + j]));
        hc_from_f32(g[j], gated + base + j);
        a[j] = __fmul_rn(g[j], g[j]);
    }
    const float rms = __fsqrt_rn(ple_sum(a, partial) / 2048.f + eps);
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        hc_from_f32(__fdiv_rn(g[j], rms) * (1.f + hc_to_f32(wc[wbase + j])), conv + base + j);
}
} // namespace

extern "C" int qwen4_ple_gate(const void* key, const void* value, const void* query,
                              const void* wk, const void* wq, const void* wc, void* gated,
                              void* conv, int rows, int groups, float eps, int dtype, int64_t stream) {
    auto launch = [&](auto scalar) {
        using T = decltype(scalar);
        ple_gate<T><<<rows, 512, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            static_cast<const T*>(key), static_cast<const T*>(value), static_cast<const T*>(query),
            static_cast<const T*>(wk), static_cast<const T*>(wq), static_cast<const T*>(wc),
            static_cast<T*>(gated), static_cast<T*>(conv), groups, eps);
    };
    if (dtype == 0) launch(BF{});
    else if (dtype == 1) launch(__half{});
    else if (dtype == 2) launch(float{});
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

// Read the concatenated history without committing any proposals. Preserve
// separate FP32 products and sums, then round to the model dtype before SiLU.
namespace {
template<typename T>
__global__ void ple_short_conv(const T* input, const float* weight, T* output,
                                int width, int taps, int dilation, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t stride = size_t(dilation) * width;
    const float* w = weight + (i % width) * taps;
    float sum;
    if (taps == 4) {
        const float4 v = *reinterpret_cast<const float4*>(w);
        sum = __fmul_rn(hc_to_f32(input[i]), v.x);
        sum = __fadd_rn(sum, __fmul_rn(hc_to_f32(input[i + stride]), v.y));
        sum = __fadd_rn(sum, __fmul_rn(hc_to_f32(input[i + 2 * stride]), v.z));
        sum = __fadd_rn(sum, __fmul_rn(hc_to_f32(input[i + 3 * stride]), v.w));
    } else {
        sum = __fmul_rn(hc_to_f32(input[i]), w[0]);
        for (int t = 1; t < taps; ++t)
            sum = __fadd_rn(sum, __fmul_rn(hc_to_f32(input[i + t * stride]), w[t]));
    }
    const float z = ple_round<T>(sum);
    hc_from_f32(z * __fdiv_rn(1.f, 1.f + expf(-z)), output + i);
}
}

extern "C" int qwen4_ple_short_conv(const void* input, const float* weight, void* output,
                                    int rows, int width, int taps, int dilation, int dtype, int64_t stream) {
    const size_t count = size_t(rows) * width;
    auto launch = [&](auto scalar) {
        using T = decltype(scalar);
        ple_short_conv<T><<<(count + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
            static_cast<const T*>(input), weight, static_cast<T*>(output), width, taps, dilation, count);
    };
    if (dtype == 0) launch(BF{});
    else if (dtype == 1) launch(__half{});
    else if (dtype == 2) launch(float{});
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

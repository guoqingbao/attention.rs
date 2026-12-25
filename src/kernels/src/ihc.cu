// Independent hyper-connections for a single decode token. Each gate reduces
// its own row in FP32, with no scratch shared between prefill and graph replay.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int threads = 256;
using bf16 = __nv_bfloat16;

__global__ void gates(const bf16 *x, const float *weight, const float *scale,
                      const float *bias, float *out, int streams, int width,
                      float eps, float floor, float magnitude) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    weight += (size_t)row * width;
    float dot = 0.f, norm = 0.f;
    for (int i = threadIdx.x; i < width; i += threads) {
        const float v = __bfloat162float(x[i]);
        dot = fmaf(v, weight[i], dot);
        norm = fmaf(v, v, norm);
    }
    __shared__ float2 partial[threads / 32];
    for (int step = 16; step; step >>= 1) {
        dot += __shfl_down_sync(0xffffffff, dot, step);
        norm += __shfl_down_sync(0xffffffff, norm, step);
    }
    if (!lane) partial[warp] = make_float2(dot, norm);
    __syncthreads();
    if (!warp) {
        float2 sum = lane < threads / 32 ? partial[lane] : make_float2(0.f, 0.f);
        for (int step = threads / 64; step; step >>= 1) {
            sum.x += __shfl_down_sync(0xffffffff, sum.x, step);
            sum.y += __shfl_down_sync(0xffffffff, sum.y, step);
        }
        if (!lane) {
            const int post = row >= streams;
            float z = sum.x * rsqrtf(sum.y / width + eps);
            z = __fadd_rn(__fmul_rn(z, scale[post]), bias[row]);
            const float gate = 1.f / (1.f + expf(-z));
            out[row] = __fadd_rn(__fmul_rn(gate, post ? magnitude : 1.f), floor);
        }
    }
}

__global__ void collapse(const bf16 *x, const float *pre, bf16 *out, int streams, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    float y = 0.f;
    for (int j = 0; j < streams; ++j)
        y = fmaf(pre[j], __bfloat162float(x[j * width + i]), y);
    out[i] = __float2bfloat16(y);
}

__global__ void merge(const bf16 *x, const float *post, const bf16 *branch,
                      bf16 *out, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const int j = blockIdx.y * width + i;
    const float delta = __fmul_rn(post[blockIdx.y], __bfloat162float(branch[i]));
    out[j] = __float2bfloat16(__bfloat162float(x[j]) + delta);
}
} // namespace

extern "C" int ihc_decode(const void *x, const float *weight, const float *scale,
                          const float *bias, float *coeff, void *out, int streams,
                          int width, int rows, float eps, float floor, float magnitude,
                          int64_t stream) {
    gates<<<rows, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, weight, scale, bias, coeff, streams, streams * width,
        eps, floor, magnitude);
    collapse<<<(width + threads - 1) / threads, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, coeff, (bf16 *)out, streams, width);
    return cudaGetLastError();
}

extern "C" int ihc_merge(const void *x, const float *coeff, const void *branch,
                         void *out, int streams, int width, int64_t stream) {
    const dim3 grid((width + threads - 1) / threads, streams);
    merge<<<grid, threads, 0, (cudaStream_t)stream>>>(
        (const bf16 *)x, coeff + streams, (const bf16 *)branch, (bf16 *)out, width);
    return cudaGetLastError();
}

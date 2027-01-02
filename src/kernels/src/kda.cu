#include <cuda_runtime.h>
#include <stdint.h>

namespace {
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1)
    x += __shfl_xor_sync(0xffffffff, x, offset);
  return x;
}

// One warp owns a value column of the state. Keep the key channels in
// registers across the chunk. State layout is [head, value, key].
template <int D>
__global__ void kda_scan(const float *q, const float *k, const float *v,
                         const float *log_decay, const float *beta,
                         const float *initial, float *out, float *final_state,
                         int tokens, int heads) {
  const int h = blockIdx.y;
  const int col = blockIdx.x * 4 + threadIdx.y;
  const int lane = threadIdx.x;
  const int64_t base = (int64_t(h) * D + col) * D + lane;
  float s[D / 32];
#pragma unroll
  for (int j = 0; j < D / 32; ++j)
    s[j] = initial[base + j * 32];
  for (int t = 0; t < tokens; ++t) {
    const int64_t row = int64_t(t) * heads + h;
    float predicted = 0.f;
#pragma unroll
    for (int j = 0; j < D / 32; ++j) {
      const int64_t i = row * D + lane + j * 32;
      s[j] *= expf(log_decay[i]);
      predicted = fmaf(s[j], k[i], predicted);
    }
    const float update = beta[row] * (v[row * D + col] - warp_sum(predicted));
    float result = 0.f;
#pragma unroll
    for (int j = 0; j < D / 32; ++j) {
      const int64_t i = row * D + lane + j * 32;
      s[j] = fmaf(k[i], update, s[j]);
      result = fmaf(s[j], q[i], result);
    }
    result = warp_sum(result);
    if (lane == 0)
      out[row * D + col] = result;
  }
#pragma unroll
  for (int j = 0; j < D / 32; ++j)
    final_state[base + j * 32] = s[j];
}
} // namespace

extern "C" int kda_scan_f32(const float *q, const float *k, const float *v,
                            const float *log_decay, const float *beta,
                            const float *initial, float *out,
                            float *final_state, int tokens, int heads, int dim,
                            cudaStream_t stream) {
  dim3 grid(dim / 4, heads);
  dim3 block(32, 4);
  if (dim == 128)
    kda_scan<128><<<grid, block, 0, stream>>>(q, k, v, log_decay, beta, initial,
                                              out, final_state, tokens, heads);
  else if (dim == 64)
    kda_scan<64><<<grid, block, 0, stream>>>(q, k, v, log_decay, beta, initial,
                                             out, final_state, tokens, heads);
  else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace {
__device__ __forceinline__ float logistic(float x) {
  return 1.f / (1.f + expf(-x));
}

// One warp per token/head. The input projection also contains beta and
// two low-rank projections, so never materialize a contiguous QKV copy.
template <typename T, int D>
__global__ void
prepare(const T *input, const T *f, const T *hist, const float *filter,
        const float *rate, const float *bias, float lower, float *q, float *k,
        float *v, float *decay, float *beta, T *next, int tokens, int heads) {
  int h = blockIdx.y, lane = threadIdx.x;
  int t = blockIdx.x;
  int w = heads * D, stride = 3 * w + heads + 2 * D;
  int64_t row = int64_t(t) * heads + h;
  if (!lane)
    beta[row] = logistic(float(input[int64_t(t) * stride + 3 * w + h]));
#pragma unroll
  for (int part = 0; part < 3; ++part) {
    float values[D / 32], sum = 0;
#pragma unroll
    for (int j = 0; j < D / 32; ++j) {
      int id = h * D + lane + 32 * j, c = part * w + id;
      float a = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int s = t + i - 3;
        T sample =
            s < 0 ? hist[(s + 3) * 3 * w + c] : input[int64_t(s) * stride + c];
        a = fmaf(float(sample), filter[i * 3 * w + c], a);
      }
      if (t < 3) {
        int s = t + tokens - 3;
        next[t * 3 * w + c] =
            s < 0 ? hist[(s + 3) * 3 * w + c] : input[int64_t(s) * stride + c];
      }
      values[j] = a * logistic(a);
      sum = fmaf(values[j], values[j], sum);
      if (part == 0) {
        int64_t i = int64_t(t) * w + id;
        decay[i] = lower * logistic((float(f[i]) + bias[id]) * rate[h]);
      }
    }
    float scale = part == 2 ? 1.f
                            : rsqrtf(warp_sum(sum) + 1e-6f) *
                                  (part == 0 ? rsqrtf(float(D)) : 1.f);
#pragma unroll
    for (int j = 0; j < D / 32; ++j)
      (part == 0   ? q
       : part == 1 ? k
                   : v)[row * D + lane + 32 * j] = values[j] * scale;
  }
  // For short chunks, copy the remaining history rows in the same CTA.
  if (!t && tokens < 3) {
    for (int i = tokens; i < 3; ++i)
      for (int j = lane; j < 3 * D; j += 32) {
        int c = h * 3 * D + j, s = i + tokens - 3;
        next[i * 3 * w + c] =
            s < 0 ? hist[(s + 3) * 3 * w + c] : input[int64_t(s) * stride + c];
      }
  }
}

template <typename T, int D>
__global__ void finish(const float *y, const T *gate, const float *norm,
                       float eps, T *out) {
  int64_t base = (int64_t(blockIdx.x) * gridDim.y + blockIdx.y) * D;
  float sum = 0;
#pragma unroll
  for (int j = threadIdx.x; j < D; j += 32)
    sum = fmaf(y[base + j], y[base + j], sum);
  float inv = rsqrtf(warp_sum(sum) / D + eps);
#pragma unroll
  for (int j = threadIdx.x; j < D; j += 32)
    out[base + j] =
        T(y[base + j] * inv * norm[j] * logistic(float(gate[base + j])));
}

template <typename T, int D>
int run_kda(const void *input, const void *f, const void *gate,
            const void *hist, const float *conv, const float *rate,
            const float *bias, const float *norm, const float *state,
            float *temp, void *next, float *memory, void *out, int n, int h,
            float lower, float eps, cudaStream_t stream) {
  int64_t size = int64_t(n) * h * D;
  float *q = temp, *k = q + size, *v = k + size, *g = v + size,
        *beta = g + size, *y = beta + int64_t(n) * h;
  prepare<T, D><<<dim3(n, h), 32, 0, stream>>>(
      (const T *)input, (const T *)f, (const T *)hist, conv, rate, bias, lower,
      q, k, v, g, beta, (T *)next, n, h);
  auto err = cudaGetLastError();
  if (err != cudaSuccess)
    return err;
  kda_scan<D><<<dim3(D / 4, h), dim3(32, 4), 0, stream>>>(
      q, k, v, g, beta, state, y, memory, n, h);
  err = cudaGetLastError();
  if (err != cudaSuccess)
    return err;
  finish<T, D>
      <<<dim3(n, h), 32, 0, stream>>>(y, (const T *)gate, norm, eps, (T *)out);
  return cudaGetLastError();
}
} // namespace
extern "C" int kda_fused(const void *input, const void *f, const void *gate,
                         const void *hist, const float *conv, const float *rate,
                         const float *bias, const float *norm,
                         const float *state, float *temp, void *next,
                         float *memory, void *out, int n, int h, int d,
                         int bf16, float lower, float eps,
                         cudaStream_t stream) {
  auto launch = bf16 ? (d == 128 ? run_kda<__nv_bfloat16, 128>
                                 : run_kda<__nv_bfloat16, 64>)
                     : (d == 128 ? run_kda<half, 128> : run_kda<half, 64>);
  return launch(input, f, gate, hist, conv, rate, bias, norm, state, temp, next,
                memory, out, n, h, lower, eps, stream);
}

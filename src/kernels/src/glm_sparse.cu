#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace {
template <bool Max> __device__ float reduce(float x, float *scratch) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
  for (int i = 16; i; i >>= 1) {
    float other = __shfl_xor_sync(0xffffffff, x, i);
    x = Max ? fmaxf(x, other) : x + other;
  }
  if (!lane)
    scratch[warp] = x;
  __syncthreads();
  x = scratch[lane % 8];
#pragma unroll
  for (int i = 4; i; i >>= 1) {
    float other = __shfl_xor_sync(0xffffffff, x, i);
    x = Max ? fmaxf(x, other) : x + other;
  }
  __syncthreads();
  return x;
}

// Each CTA owns one (token, head). The group list contains complete
// groups only. Append the partial tail, then the optional second-visit
// window. A position in both histories must participate twice.
template <typename T>
__global__ void sparse(const T *q, const T *kv, const uint32_t *groups,
                       const T *local, T *out, int n, int past, int width,
                       int rank, int budget, int group_size, int window,
                       int old, float scale) {
  int t = blockIdx.x, head = blockIdx.y, tid = threadIdx.x;
  int64_t row = int64_t(t) * gridDim.y + head;
  int visible = past + t + 1, complete = visible / group_size;
  int selected = min(complete, budget) * group_size;
  int global_count = selected + visible % group_size;
  int end = old + t + 1, extra = min(window, end);
  int len = global_count + extra;
  extern __shared__ float logits[];
  int *offsets = reinterpret_cast<int *>(logits + len);
  __shared__ float scratch[8], query[576];
  for (int j = tid; j < width; j += 256)
    query[j] = float(q[row * width + j]);
  for (int j = tid; j < len; j += 256) {
    int idx = j;
    if (j >= global_count)
      idx = -(end - extra + j - global_count + 1);
    else if (j >= selected)
      idx = complete * group_size + j - selected;
    else if (complete > budget) {
      uint32_t id = groups[int64_t(t) * budget + j / group_size];
      idx = id < unsigned(complete) ? int(id) * group_size + j % group_size : 0;
    }
    offsets[j] = idx;
  }
  __syncthreads();
  int lane = tid % 32;
  for (int j = tid / 32; j < len; j += 8) {
    int id = offsets[j];
    const T *key =
        id < 0 ? local + int64_t(-1 - id) * width : kv + int64_t(id) * width;
    float score = 0;
    for (int c = lane; c < width; c += 32)
      score = fmaf(query[c], float(key[c]), score);
#pragma unroll
    for (int i = 16; i; i >>= 1)
      score += __shfl_down_sync(0xffffffff, score, i);
    if (!lane)
      logits[j] = score * scale;
  }
  __syncthreads();
  float maximum = -CUDART_INF_F;
  for (int j = tid; j < len; j += 256)
    maximum = fmaxf(maximum, logits[j]);
  maximum = reduce<true>(maximum, scratch);
  float total = 0;
  for (int j = tid; j < len; j += 256) {
    float prob = expf(logits[j] - maximum);
    logits[j] = prob;
    total += prob;
  }
  float inv = 1.f / reduce<false>(total, scratch);
  for (int c = tid; c < rank; c += 256) {
    float val = 0;
    for (int j = 0; j < len; ++j) {
      int id = offsets[j];
      const T *value =
          id < 0 ? local + int64_t(-1 - id) * width : kv + int64_t(id) * width;
      val = fmaf(logits[j], float(value[c]), val);
    }
    out[row * rank + c] = T(val * inv);
  }
}
} // namespace

extern "C" int glm_sparse_attention(const void *q, const void *kv,
                                    const uint32_t *groups, const void *local,
                                    void *out, int n, int heads, int past,
                                    int width, int rank, int budget,
                                    int group_size, int window, int old,
                                    float scale, int bf16,
                                    cudaStream_t stream) {
  int bytes = (budget * group_size + group_size - 1 + window) * 8;
  dim3 grid(n, heads);
  if (bf16)
    sparse<<<grid, 256, bytes, stream>>>(
        (const __nv_bfloat16 *)q, (const __nv_bfloat16 *)kv, groups,
        (const __nv_bfloat16 *)local, (__nv_bfloat16 *)out, n, past, width,
        rank, budget, group_size, window, old, scale);
  else
    sparse<<<grid, 256, bytes, stream>>>(
        (const half *)q, (const half *)kv, groups, (const half *)local,
        (half *)out, n, past, width, rank, budget, group_size, window, old,
        scale);
  return cudaGetLastError();
}

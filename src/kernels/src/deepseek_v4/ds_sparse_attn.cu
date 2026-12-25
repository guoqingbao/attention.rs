#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>

// Grid: (seq_len, num_heads), Block: 256 threads.
// Each block handles one (token, head) pair.
// Online softmax over topk gathered KV rows + attention sink denominator.
// Q: [seq_len, num_heads, head_dim] BF16
// KV: [kv_len, head_dim] BF16 (shared across heads)
// attn_sink: [num_heads] F32
// topk_idxs: [seq_len, topk] I32 (-1 = invalid/skip)
// out: [seq_len, num_heads, head_dim] BF16

static constexpr int kSparseThreads = 256;

static __device__ __forceinline__ float ds_sparse_round_bf16(float value) {
  return __bfloat162float(__float2bfloat16(value));
}

__global__ void ds_sparse_attn_kernel(
    const __nv_bfloat16 *__restrict__ q,
    const __nv_bfloat16 *__restrict__ kv,
    const float *__restrict__ attn_sink,
    const int *__restrict__ topk_idxs,
    __nv_bfloat16 *__restrict__ out,
    int num_heads,
    int head_dim,
    int kv_len,
    int topk,
    float softmax_scale) {
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;
  const int dims_per_thread = head_dim / kSparseThreads;

  const int q_base = (token * num_heads + head) * head_dim;
  float q_reg[4];
  #pragma unroll
  for (int i = 0; i < dims_per_thread; ++i)
    q_reg[i] = __bfloat162float(q[q_base + tid * dims_per_thread + i]);

  // Invalid/padded indices must not participate in the online softmax.  In
  // particular, using a finite sentinel here makes an invalid score equal to
  // the initial running maximum and contributes exp(0) to the denominator.
  float running_max = -INFINITY;
  float running_sum = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  __shared__ float s_score[kSparseThreads / 32];

  const int *tok_idxs = topk_idxs + token * topk;

  // The indexer pads short contexts to the full selection budget. Each
  // warp reads the same 32 indices in parallel and visits valid lanes in
  // order. All warps therefore reach the block barriers in lockstep.
  const int lane = tid & 31;
  for (int base = 0; base < topk; base += 32) {
    int idx = base + lane < topk ? tok_idxs[base + lane] : -1;
    unsigned mask = __ballot_sync(0xffffffff, idx >= 0 && idx < kv_len);
    while (mask) {
      int kv_idx = __shfl_sync(0xffffffff, idx, __ffs(mask) - 1);
      mask &= mask - 1;
      float partial = 0.0f;
      const __nv_bfloat16 *krow = kv + kv_idx * head_dim;
      #pragma unroll
      for (int i = 0; i < dims_per_thread; ++i)
        partial += q_reg[i] * __bfloat162float(krow[tid * dims_per_thread + i]);

      #pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        partial += __shfl_down_sync(0xffffffff, partial, off);

      if ((tid & 31) == 0)
        s_score[tid >> 5] = partial;
      __syncthreads();

      float score;
      if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < kSparseThreads / 32; ++w)
          s += s_score[w];
        score = s * softmax_scale;
        s_score[0] = score;
      }
      __syncthreads();
      score = s_score[0];
      // All threads must consume s_score[0] before warp leaders overwrite the
      // shared buffer in the next iteration.
      __syncthreads();

      float new_max = fmaxf(running_max, score);
      float old_scale = expf(running_max - new_max);
      float exp_score = expf(score - new_max);

      #pragma unroll
      for (int i = 0; i < dims_per_thread; ++i)
        acc[i] *= old_scale;
      running_sum = running_sum * old_scale + exp_score;
      running_max = new_max;

      // The official TileLang kernel keeps the softmax denominator in FP32 but
      // casts the unnormalized probabilities to BF16 before the P@V GEMM.
      // Retaining FP32 here looks more accurate in isolation, yet crosses a QAT
      // precision boundary and measurably changes every sparse layer.
      float value_weight = ds_sparse_round_bf16(exp_score);
      #pragma unroll
      for (int i = 0; i < dims_per_thread; ++i)
        acc[i] += value_weight * __bfloat162float(krow[tid * dims_per_thread + i]);
    }
  }

  float sink_val = attn_sink[head];
  float sink_max = fmaxf(running_max, sink_val);
  float old_sc = expf(running_max - sink_max);
  float exp_sink = expf(sink_val - sink_max);
  #pragma unroll
  for (int i = 0; i < dims_per_thread; ++i)
    acc[i] *= old_sc;
  running_sum = running_sum * old_sc + exp_sink;

  float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
  const int out_base = (token * num_heads + head) * head_dim;
  #pragma unroll
  for (int i = 0; i < dims_per_thread; ++i)
    out[out_base + tid * dims_per_thread + i] = __float2bfloat16(acc[i] * inv_sum);
}

// Each warp computes a different gathered row. Stage the values alongside
// the scores so all threads can apply the online updates in index order.
// The eight warp reductions reproduce the scalar kernel's summation tree.
__global__ void ds_sparse_attn_pairs(
    const __nv_bfloat162 *__restrict__ q,
    const __nv_bfloat162 *__restrict__ kv,
    const float *__restrict__ sink, const int *__restrict__ indices,
    __nv_bfloat162 *__restrict__ out, int kv_len, int topk, float scale) {
  constexpr int warps = kSparseThreads / 32;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const size_t base = (size_t(blockIdx.x) * gridDim.y + blockIdx.y) * kSparseThreads;
  indices += size_t(blockIdx.x) * topk;
  __shared__ __nv_bfloat162 values[32][kSparseThreads];
  __shared__ float scores[32], corrections[32], probabilities[32], weights[32];
  float2 query[warps];
  #pragma unroll
  for (int i = 0; i < warps; ++i)
    query[i] = __bfloat1622float2(q[base + i * 32 + lane]);

  float maximum = -INFINITY;
  float sum = 0.0f;
  float2 acc = {0.0f, 0.0f};
  for (int start = 0; start < topk; start += 32) {
    int idx = start + lane < topk ? indices[start + lane] : -1;
    unsigned valid = __ballot_sync(0xffffffff, idx >= 0 && idx < kv_len);
    if (!valid) continue;
    #pragma unroll 1
    for (int offset = 0; offset < 32; offset += warps) {
      int r = offset + warp;
      int row = __shfl_sync(0xffffffff, idx, offset + warp);
      if (valid & (1u << r)) {
        float score = 0.0f;
        #pragma unroll
        for (int i = 0; i < warps; ++i) {
          int col = i * 32 + lane;
          auto pair = kv[size_t(row) * kSparseThreads + col];
          values[r][col] = pair;
          float2 key = __bfloat1622float2(pair);
          float part = query[i].x * key.x + query[i].y * key.y;
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1)
            part += __shfl_down_sync(0xffffffff, part, off);
          score += part;
        }
        if (lane == 0) scores[r] = score * scale;
      }
    }
    __syncthreads();

    // Prefix maxima give each lane the same rescaling factors as an
    // in-order online softmax. Invalid rows contribute no updates.
    if (warp == 0) {
      bool active = valid & (1u << lane);
      float score = active ? scores[lane] : -INFINITY;
      float next = fmaxf(maximum, score);
      #pragma unroll
      for (int step = 1; step < 32; step *= 2)
        next = fmaxf(next, __shfl_up_sync(0xffffffff, next, step));
      float prev = __shfl_up_sync(0xffffffff, next, 1);
      float prob = active ? expf(score - next) : 0.0f;
      probabilities[lane] = prob;
      corrections[lane] = active ? expf((lane ? prev : maximum) - next) : 1.0f;
      weights[lane] = ds_sparse_round_bf16(prob);
      scores[lane] = next;
    }
    __syncthreads();
    maximum = scores[31];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
      if (!(valid & (1u << r))) continue;
      float2 value = __bfloat1622float2(values[r][tid]);
      float correction = corrections[r];
      sum = sum * correction + probabilities[r];
      acc.x = fmaf(weights[r], value.x, acc.x * correction);
      acc.y = fmaf(weights[r], value.y, acc.y * correction);
    }
    __syncthreads();
  }
  float s = sink[blockIdx.y];
  float next = fmaxf(maximum, s);
  float correction = expf(maximum - next);
  sum = sum * correction + expf(s - next);
  float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
  out[base + tid] = __floats2bfloat162_rn(
      acc.x * correction * inverse, acc.y * correction * inverse);
}

// Decode has too few queries to fill the device with a block per head.
// Split QK across rows while retaining the same eight partial sums per dot.
__global__ void ds_sparse_scores(
    const __nv_bfloat162 *q, const __nv_bfloat162 *kv, const int *indices,
    float *scores, int kv_len, int topk, float scale) {
  const int lane = threadIdx.x % 32;
  const int r = blockIdx.x * (kSparseThreads / 32) + threadIdx.x / 32;
  if (r >= topk) return;
  const int row = indices[blockIdx.z * topk + r];
  if (row < 0 || row >= kv_len) return;
  const int head = blockIdx.z * gridDim.y + blockIdx.y;
  float score = 0.f;
  #pragma unroll
  for (int i = 0; i < kSparseThreads; i += 32) {
    float2 query = __bfloat1622float2(q[head * kSparseThreads + i + lane]);
    float2 key = __bfloat1622float2(kv[size_t(row) * kSparseThreads + i + lane]);
    float part = query.x * key.x + query.y * key.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      part += __shfl_down_sync(0xffffffff, part, off);
    score += part;
  }
  if (!lane) scores[head * topk + r] = score * scale;
}

// Each warp updates 64 columns. Scan scores in parallel, then consume
// the values in index order to preserve the online BF16 rounding points.
__global__ void ds_sparse_values(
    const float *scores, const __nv_bfloat162 *kv, const float *sink,
    const int *indices, __nv_bfloat162 *out, int kv_len, int topk) {
  const int head = blockIdx.x * gridDim.y + blockIdx.y;
  const int lane = threadIdx.x % 32;
  const unsigned mask = 0xffffffff;
  float maximum = -INFINITY;
  float sum = 0.f;
  float2 acc = {};
  for (int start = 0; start < topk; start += 32) {
    int r = start + lane;
    int row = r < topk ? indices[blockIdx.x * topk + r] : -1;
    bool active = row >= 0 && row < kv_len;
    unsigned valid = __ballot_sync(mask, active);
    if (!valid) continue;
    float score = active ? scores[head * topk + r] : -INFINITY;
    float next = fmaxf(maximum, score);
    #pragma unroll
    for (int step = 1; step < 32; step *= 2)
      next = fmaxf(next, __shfl_up_sync(mask, next, step));
    float prev = __shfl_up_sync(mask, next, 1);
    float prob = active ? expf(score - next) : 0.f;
    float correction = active ? expf((lane ? prev : maximum) - next) : 1.f;
    float weight = ds_sparse_round_bf16(prob);
    maximum = __shfl_sync(mask, next, 31);
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      int idx = __shfl_sync(mask, active ? row : 0, i);
      float2 value = __bfloat1622float2(kv[size_t(idx) * kSparseThreads + threadIdx.x]);
      if (!(valid & (1u << i))) value = make_float2(0.f, 0.f);
      float c = __shfl_sync(mask, correction, i);
      float w = __shfl_sync(mask, weight, i);
      sum = sum * c + __shfl_sync(mask, prob, i);
      acc.x = fmaf(w, value.x, acc.x * c);
      acc.y = fmaf(w, value.y, acc.y * c);
    }
  }
  float s = sink[blockIdx.y];
  float next = fmaxf(maximum, s);
  float correction = expf(maximum - next);
  sum = sum * correction + expf(s - next);
  float inverse = sum > 0.f ? 1.f / sum : 0.f;
  out[head * kSparseThreads + threadIdx.x] = __floats2bfloat162_rn(
      acc.x * correction * inverse, acc.y * correction * inverse);
}

extern "C" int ds_sparse_attn_dispatch(
    const void* q, const void* kv, const void* attn_sink,
    const int* topk_idxs, void* out, float* scratch,
    int seq_len, int num_heads, int head_dim, int kv_len, int topk,
    float softmax_scale, cudaStream_t stream) {
  if (seq_len <= 0 || kv_len <= 0 || topk <= 0 || num_heads <= 0) return (int)cudaSuccess;
  // Kernel packs head_dim / 256 dims per thread into a fixed float[4] register
  // file. DeepSeek V4 Flash uses head_dim=512 (exactly 2 dims/thread).
  if (head_dim <= 0 || head_dim % kSparseThreads != 0 ||
      (head_dim / kSparseThreads) > 4) {
    return (int)cudaErrorInvalidValue;
  }
  dim3 grid(seq_len, num_heads);
  if (head_dim == 2 * kSparseThreads &&
      ((uintptr_t(q) | uintptr_t(kv) | uintptr_t(out)) % alignof(__nv_bfloat162)) == 0) {
    if (scratch) {
      ds_sparse_scores<<<dim3((topk + 7) / 8, num_heads, seq_len), kSparseThreads, 0, stream>>>(
          (const __nv_bfloat162*)q, (const __nv_bfloat162*)kv, topk_idxs,
          scratch, kv_len, topk, softmax_scale);
      ds_sparse_values<<<grid, kSparseThreads, 0, stream>>>(
          scratch, (const __nv_bfloat162*)kv, (const float*)attn_sink,
          topk_idxs, (__nv_bfloat162*)out, kv_len, topk);
      return (int)cudaGetLastError();
    }
    ds_sparse_attn_pairs<<<grid, kSparseThreads, 0, stream>>>(
        (const __nv_bfloat162*)q, (const __nv_bfloat162*)kv, (const float*)attn_sink,
        topk_idxs, (__nv_bfloat162*)out, kv_len, topk, softmax_scale);
    return (int)cudaGetLastError();
  }
  ds_sparse_attn_kernel<<<grid, kSparseThreads, 0, stream>>>(
      (const __nv_bfloat16*)q, (const __nv_bfloat16*)kv, (const float*)attn_sink,
      topk_idxs, (__nv_bfloat16*)out, num_heads, head_dim, kv_len, topk, softmax_scale);
  return (int)cudaGetLastError();
}

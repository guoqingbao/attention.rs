#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

namespace {

template <typename T> __device__ inline float qsa_load(const T* p, int64_t i) {
  return static_cast<float>(p[i]);
}
template <> __device__ inline float qsa_load(const __nv_bfloat16* p, int64_t i) {
  return __bfloat162float(p[i]);
}
template <> __device__ inline float qsa_load(const __half* p, int64_t i) {
  return __half2float(p[i]);
}
template <> __device__ inline float qsa_load(const float* p, int64_t i) {
  return p[i];
}
template <typename T> __device__ inline void qsa_store(T* p, int64_t i, float v) {
  p[i] = static_cast<T>(v);
}
template <> __device__ inline void qsa_store(__nv_bfloat16* p, int64_t i, float v) {
  p[i] = __float2bfloat16(v);
}
template <> __device__ inline void qsa_store(__half* p, int64_t i, float v) {
  p[i] = __float2half(v);
}
template <> __device__ inline void qsa_store(float* p, int64_t i, float v) {
  p[i] = v;
}

__device__ inline float qsa_load_tq4_value(
    const float* absmax,
    const unsigned char* quant,
    int64_t cache_index,
    int dim,
    int head_dim) {
  const int64_t token_head = cache_index / head_dim;
  const unsigned char packed = quant[token_head * (head_dim / 2) + dim / 2];
  const unsigned int code = (dim & 1) ? (packed >> 4) : (packed & 0x0f);
  return (static_cast<float>(code) - 7.5f) * (absmax[token_head] / 7.5f);
}

template <typename T>
__global__ void qsa_store_groups_kernel(
    const T* __restrict__ groups,
    T* __restrict__ cache,
    const int32_t* __restrict__ destinations,
    int count,
    int head_dim) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int total = count * head_dim;
  if (x < total) {
    int row = x / head_dim;
    cache[(int64_t)destinations[row] * head_dim + (x % head_dim)] = groups[x];
  }
}

template <typename T>
__global__ void qsa_gather_groups_kernel(
    const T* __restrict__ cache,
    T* __restrict__ groups,
    const int32_t* __restrict__ sources,
    int count,
    int head_dim) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int total = count * head_dim;
  if (x < total) {
    int row = x / head_dim;
    groups[x] = cache[(int64_t)sources[row] * head_dim + (x % head_dim)];
  }
}

__global__ void qsa_mask_scores_kernel(
    float* __restrict__ scores,
    const int32_t* __restrict__ visible_groups,
    int rows,
    int groups) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * groups;
  if (x < total) {
    int row = x / groups;
    int group = x - row * groups;
    if (group >= visible_groups[row]) scores[x] = -FLT_MAX;
  }
}

__global__ void qsa_mask_scores_positions_kernel(
    float* __restrict__ scores,
    const int64_t* __restrict__ positions,
    int rows,
    int groups,
    int compress_ratio) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * groups;
  if (x < total) {
    int row = x / groups;
    int group = x - row * groups;
    const int64_t pos = positions[row];
    const int64_t visible = pos < 0 ? 0 : (pos + 1) / compress_ratio;
    if (group >= visible) scores[x] = -FLT_MAX;
  }
}

__device__ inline float reduce_block_sum(float value, float* warp_sums) {
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  for (int mask = 16; mask > 0; mask >>= 1)
    value += __shfl_down_sync(0xffffffff, value, mask);
  if (lane == 0) warp_sums[warp] = value;
  __syncthreads();
  if (warp == 0) {
    value = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.0f;
    for (int mask = 16; mask > 0; mask >>= 1)
      value += __shfl_down_sync(0xffffffff, value, mask);
    if (lane == 0) warp_sums[0] = value;
  }
  __syncthreads();
  return warp_sums[0];
}

template <typename Q>
__device__ inline void qsa_update_token(
    const Q* q,
    const void* key_cache,
    const void* value_cache,
    const int32_t* table,
    const float* k_scales,
    const float* v_scales,
    const float* tq_v_absmax,
    const unsigned char* tq_v_quant,
    Q* output,
    int token_pos,
    int pos,
    int ctx_len,
    int page_size,
    int max_pages,
    int num_kv_heads,
    int kv_head,
    int head_dim,
    int cache_dtype,
    int tid,
    int64_t q_base,
    float softmax_scale,
    float* accum,
    float* running_max,
    float* running_sum,
    float* warp_sums,
    float* score_slot) {
  if (token_pos < 0 || token_pos >= ctx_len || token_pos > pos) return;
  const int page = token_pos / page_size;
  if (page >= max_pages) return;
  const int physical = table[page];
  if (physical < 0) return;
  const int offset = token_pos % page_size;
  const int64_t cache_index =
      (((int64_t)physical * page_size + offset) * num_kv_heads + kv_head) * head_dim;

  float dot = 0.0f;
  for (int d = tid; d < head_dim; d += blockDim.x) {
    const float qd = static_cast<float>(q[q_base + d]);
    float kd = cache_dtype == 3
        ? static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3*>(key_cache)[cache_index + d])
        : cache_dtype == 0
            ? __bfloat162float(static_cast<const __nv_bfloat16*>(key_cache)[cache_index + d])
            : cache_dtype == 1
                ? __half2float(static_cast<const __half*>(key_cache)[cache_index + d])
                : static_cast<const float*>(key_cache)[cache_index + d];
    if (k_scales != nullptr) kd *= k_scales[kv_head];
    dot += qd * kd;
  }
  dot = reduce_block_sum(dot, warp_sums);
  if (tid == 0) *score_slot = dot * softmax_scale;
  __syncthreads();

  const float score = *score_slot;
  const float next_max = fmaxf(*running_max, score);
  const float old_scale = *running_sum == 0.0f ? 0.0f : expf(*running_max - next_max);
  const float new_scale = expf(score - next_max);
  if (tid < head_dim) {
    float raw_v;
    if (tq_v_quant != nullptr) {
      raw_v = qsa_load_tq4_value(tq_v_absmax, tq_v_quant, cache_index, tid, head_dim);
    } else {
      raw_v = cache_dtype == 3
          ? static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3*>(value_cache)[cache_index + tid])
          : cache_dtype == 0
              ? __bfloat162float(static_cast<const __nv_bfloat16*>(value_cache)[cache_index + tid])
              : cache_dtype == 1
                  ? __half2float(static_cast<const __half*>(value_cache)[cache_index + tid])
                  : static_cast<const float*>(value_cache)[cache_index + tid];
      if (v_scales != nullptr) raw_v *= v_scales[kv_head];
    }
    *accum = *accum * old_scale + new_scale * raw_v;
  }
  *running_sum = *running_sum * old_scale + new_scale;
  *running_max = next_max;
  __syncthreads();
}

template <typename Q>
__global__ void qsa_sparse_attention_kernel(
    const Q* __restrict__ q,
    const void* __restrict__ key_cache,
    const void* __restrict__ value_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ selected_groups,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const float* __restrict__ tq_v_absmax,
    const unsigned char* __restrict__ tq_v_quant,
    Q* __restrict__ output,
    int total_queries,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int page_size,
    int max_pages,
    int topk,
    int compress_ratio,
    int cache_dtype,
    int is_prefill,
    float softmax_scale) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  if (row >= total_queries || head >= num_heads) return;

  int seq = row;
  if (is_prefill) {
    int lo = 0, hi = num_seqs;
    while (lo < hi) {
      int mid = (lo + hi) >> 1;
      if (cu_seqlens_q[mid + 1] <= row) lo = mid + 1;
      else hi = mid;
    }
    seq = lo;
  }
  if (seq < 0 || seq >= num_seqs) return;
  const int pos = positions[row];
  const int ctx_len = context_lens[seq];
  const int visible_groups = (pos + 1) / compress_ratio;
  const int kv_head = head / (num_heads / num_kv_heads);
  const int32_t* table = block_tables + (int64_t)seq * max_pages;
  const int32_t* selected = selected_groups + (int64_t)row * topk;
  const int tid = threadIdx.x;
  const int64_t q_base = ((int64_t)row * num_heads + head) * head_dim;
  float accum = 0.0f;
  float running_max = -FLT_MAX;
  float running_sum = 0.0f;
  __shared__ float warp_sums[8];
  __shared__ float score_slot;

  for (int j = 0; j < topk; ++j) {
    int group = selected[j];
    if (group < 0 || group >= visible_groups) continue;
    for (int r = 0; r < compress_ratio; ++r) {
      const int token_pos = group * compress_ratio + r;
      qsa_update_token(q, key_cache, value_cache, table, k_scales, v_scales,
          tq_v_absmax, tq_v_quant,
          output, token_pos, pos, ctx_len, page_size, max_pages, num_kv_heads,
          kv_head, head_dim, cache_dtype, tid, q_base, softmax_scale, &accum,
          &running_max, &running_sum, warp_sums, &score_slot);
    }
  }
  const int tail_start = visible_groups * compress_ratio;
  for (int token = tail_start; token <= pos && token < ctx_len; ++token) {
    qsa_update_token(q, key_cache, value_cache, table, k_scales, v_scales,
        tq_v_absmax, tq_v_quant,
        output, token, pos, ctx_len, page_size, max_pages, num_kv_heads,
        kv_head, head_dim, cache_dtype, tid, q_base, softmax_scale, &accum,
        &running_max, &running_sum, warp_sums, &score_slot);
  }

  if (tid < head_dim) {
    float result = running_sum > 0.0f ? accum / running_sum : 0.0f;
    qsa_store(output, q_base + tid, result);
  }
}

// Process eight sparse KV tokens concurrently. The previous kernel advanced
// one token at a time and executed several CTA-wide barriers for every token.
// This warp-per-token online-softmax tile keeps the paged gather exact while
// reducing the synchronization count by up to 8x.
template <typename Q>
__global__ void qsa_sparse_attention_tiled_kernel(
    const Q* __restrict__ q,
    const void* __restrict__ key_cache,
    const void* __restrict__ value_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ selected_groups,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const float* __restrict__ tq_v_absmax,
    const unsigned char* __restrict__ tq_v_quant,
    Q* __restrict__ output,
    float* __restrict__ partials,
    int total_queries,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int page_size,
    int max_pages,
    int topk,
    int compress_ratio,
    int cache_dtype,
    int is_prefill,
    int num_splits,
    int split_size,
    float softmax_scale) {
  constexpr int kTileTokens = 8;
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int split = blockIdx.z;
  if (row >= total_queries || head >= num_heads || split >= num_splits) return;

  int seq = row;
  if (is_prefill) {
    int lo = 0, hi = num_seqs;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (cu_seqlens_q[mid + 1] <= row) lo = mid + 1;
      else hi = mid;
    }
    seq = lo;
  }
  if (seq < 0 || seq >= num_seqs) return;

  const int pos = positions[row];
  const int ctx_len = context_lens[seq];
  const int visible_groups = (pos + 1) / compress_ratio;
  const int selected_count = min(topk, visible_groups);
  const int tail_count = pos + 1 - visible_groups * compress_ratio;
  const int total_slots = selected_count * compress_ratio + tail_count;
  const int split_start = num_splits == 1 ? 0 : split * split_size;
  const int split_end = num_splits == 1
      ? total_slots
      : min(total_slots, split_start + split_size);

  const int kv_head = head / (num_heads / num_kv_heads);
  const int32_t* table = block_tables + (int64_t)seq * max_pages;
  const int32_t* selected = selected_groups + (int64_t)row * topk;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t q_base = ((int64_t)row * num_heads + head) * head_dim;

  extern __shared__ float shared[];
  float* tile_values = shared;
  float* tile_scores = tile_values + kTileTokens * head_dim;
  float* tile_weights = tile_scores + kTileTokens;
  float* softmax_state = tile_weights + kTileTokens;

  float accumulator = 0.0f;
  float running_max = -FLT_MAX;
  float running_sum = 0.0f;

  for (int tile_start = split_start; tile_start < split_end; tile_start += kTileTokens) {
    const int slot = tile_start + warp;
    bool valid = slot < split_end;
    int token_pos = -1;
    if (valid && slot < selected_count * compress_ratio) {
      const int group = selected[slot / compress_ratio];
      valid = group >= 0 && group < visible_groups;
      if (valid) token_pos = group * compress_ratio + slot % compress_ratio;
    } else if (valid) {
      token_pos = visible_groups * compress_ratio + slot - selected_count * compress_ratio;
    }
    valid = valid && token_pos >= 0 && token_pos <= pos && token_pos < ctx_len;

    int64_t cache_index = 0;
    if (valid) {
      const int page = token_pos / page_size;
      if (page >= max_pages) {
        valid = false;
      } else {
        const int physical = table[page];
        if (physical < 0) {
          valid = false;
        } else {
          const int offset = token_pos % page_size;
          cache_index = (((int64_t)physical * page_size + offset) * num_kv_heads + kv_head) * head_dim;
        }
      }
    }

    float dot = 0.0f;
    if (valid) {
      for (int d = lane; d < head_dim; d += 32) {
        const float qd = qsa_load(q, q_base + d);
        float kd = cache_dtype == 3
            ? static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3*>(key_cache)[cache_index + d])
            : cache_dtype == 0
                ? __bfloat162float(static_cast<const __nv_bfloat16*>(key_cache)[cache_index + d])
                : cache_dtype == 1
                    ? __half2float(static_cast<const __half*>(key_cache)[cache_index + d])
                    : static_cast<const float*>(key_cache)[cache_index + d];
        if (k_scales != nullptr) kd *= k_scales[kv_head];
        dot += qd * kd;
      }
      for (int mask = 16; mask > 0; mask >>= 1)
        dot += __shfl_down_sync(0xffffffff, dot, mask);
    }
    if (lane == 0) tile_scores[warp] = valid ? dot * softmax_scale : -FLT_MAX;
    __syncthreads();

    if (tid == 0) {
      float tile_max = -FLT_MAX;
      for (int t = 0; t < kTileTokens; ++t)
        tile_max = fmaxf(tile_max, tile_scores[t]);
      const float next_max = fmaxf(running_max, tile_max);
      const float old_scale = running_sum == 0.0f ? 0.0f : expf(running_max - next_max);
      float tile_sum = 0.0f;
      for (int t = 0; t < kTileTokens; ++t) {
        const float weight = tile_scores[t] == -FLT_MAX ? 0.0f : expf(tile_scores[t] - next_max);
        tile_weights[t] = weight;
        tile_sum += weight;
      }
      softmax_state[0] = old_scale;
      softmax_state[1] = next_max;
      softmax_state[2] = running_sum * old_scale + tile_sum;
    }
    __syncthreads();

    if (valid) {
      for (int d = lane; d < head_dim; d += 32) {
        float value;
        if (tq_v_quant != nullptr) {
          value = qsa_load_tq4_value(tq_v_absmax, tq_v_quant, cache_index, d, head_dim);
        } else {
          value = cache_dtype == 3
              ? static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3*>(value_cache)[cache_index + d])
              : cache_dtype == 0
                  ? __bfloat162float(static_cast<const __nv_bfloat16*>(value_cache)[cache_index + d])
                  : cache_dtype == 1
                      ? __half2float(static_cast<const __half*>(value_cache)[cache_index + d])
                      : static_cast<const float*>(value_cache)[cache_index + d];
          if (v_scales != nullptr) value *= v_scales[kv_head];
        }
        tile_values[warp * head_dim + d] = value;
      }
    } else {
      for (int d = lane; d < head_dim; d += 32)
        tile_values[warp * head_dim + d] = 0.0f;
    }
    __syncthreads();

    if (tid < head_dim) {
      float tile_value = 0.0f;
      for (int t = 0; t < kTileTokens; ++t)
        tile_value += tile_weights[t] * tile_values[t * head_dim + tid];
      accumulator = accumulator * softmax_state[0] + tile_value;
    }
    running_max = softmax_state[1];
    running_sum = softmax_state[2];
    __syncthreads();
  }

  if (num_splits == 1) {
    if (tid < head_dim) {
      const float result = running_sum > 0.0f ? accumulator / running_sum : 0.0f;
      qsa_store(output, q_base + tid, result);
    }
  } else {
    const int64_t partial_base =
        (((int64_t)row * num_heads + head) * num_splits + split) * (head_dim + 2);
    if (tid < head_dim) partials[partial_base + tid] = accumulator;
    if (tid == 0) {
      partials[partial_base + head_dim] = running_max;
      partials[partial_base + head_dim + 1] = running_sum;
    }
  }
}

// GQA-specialized sparse attention. A CTA owns one KV head and all query
// heads that share it. Each selected K/V tile is fetched once into shared
// memory, then reused by the query-head warps. This avoids rereading the same
// sparse KV data independently for every head in the GQA group. Its 16-token
// tile also halves loop and barrier counts versus the 8-token version.
template <typename Q, int FixedDim>
__global__ void qsa_sparse_attention_gqa_tiled_kernel(
    const Q* __restrict__ q,
    const void* __restrict__ key_cache,
    const void* __restrict__ value_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ context_lens,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ selected_groups,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const float* __restrict__ tq_v_absmax,
    const unsigned char* __restrict__ tq_v_quant,
    Q* __restrict__ output,
    float* __restrict__ partials,
    int total_queries,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int page_size,
    int max_pages,
    int topk,
    int compress_ratio,
    int cache_dtype,
    int is_prefill,
    int num_splits,
    int split_size,
    float softmax_scale) {
  if constexpr (FixedDim != 0) head_dim = FixedDim;
  constexpr int kTileTokens = 16;
  __shared__ int64_t cache_indices[kTileTokens];
  const int row = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int split = blockIdx.z;
  const int group_size = num_heads / num_kv_heads;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (row >= total_queries || kv_head >= num_kv_heads || split >= num_splits ||
      warp >= group_size || group_size > 8)
    return;

  int seq = row;
  if (is_prefill) {
    int lo = 0, hi = num_seqs;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (cu_seqlens_q[mid + 1] <= row) lo = mid + 1;
      else hi = mid;
    }
    seq = lo;
  }
  if (seq < 0 || seq >= num_seqs) return;

  const int head = kv_head * group_size + warp;
  const int pos = positions[row];
  const int ctx_len = context_lens[seq];
  const int visible_groups = (pos + 1) / compress_ratio;
  const int selected_count = min(topk, visible_groups);
  const int tail_count = pos + 1 - visible_groups * compress_ratio;
  const int total_slots = selected_count * compress_ratio + tail_count;
  const int split_start = num_splits == 1 ? 0 : split * split_size;
  const int split_end = num_splits == 1
      ? total_slots
      : min(total_slots, split_start + split_size);

  const int32_t* table = block_tables + (int64_t)seq * max_pages;
  const int32_t* selected = selected_groups + (int64_t)row * topk;
  const int64_t q_base = ((int64_t)row * num_heads + head) * head_dim;
  const int tid = threadIdx.x;
  const int block_threads = blockDim.x;

  extern __shared__ float shared[];
  float* tile_keys = shared;
  float* tile_values = tile_keys + kTileTokens * head_dim;
  float* tile_scores = tile_values + kTileTokens * head_dim;
  // One warp owns a query head throughout the tile loop.
  float query[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = lane + i * 32;
    if (d < head_dim) query[i] = qsa_load(q, q_base + d);
  }

  float accumulator[8] = {0.0f};
  float running_max = -FLT_MAX;
  float running_sum = 0.0f;

  for (int tile_start = split_start; tile_start < split_end; tile_start += kTileTokens) {
    if (tid < kTileTokens) {
      const int slot = tile_start + tid;
      int token_pos = -1;
      if (slot < split_end && slot < selected_count * compress_ratio) {
        const int group = selected[slot / compress_ratio];
        if (group >= 0 && group < visible_groups)
          token_pos = group * compress_ratio + slot % compress_ratio;
      } else if (slot < split_end) {
        token_pos = visible_groups * compress_ratio + slot - selected_count * compress_ratio;
      }

      int64_t cache_index = -1;
      if (token_pos >= 0 && token_pos <= pos && token_pos < ctx_len) {
        const int page = token_pos / page_size;
        if (page < max_pages) {
          const int physical = table[page];
          if (physical >= 0) {
            const int offset = token_pos % page_size;
            cache_index = (((int64_t)physical * page_size + offset) * num_kv_heads + kv_head) * head_dim;
          }
        }
      }
      cache_indices[tid] = cache_index;
    }
    __syncthreads();

    const int tile_elements = kTileTokens * head_dim;
    for (int i = tid; i < tile_elements; i += block_threads) {
      const int token = i / head_dim;
      const int dim = i - token * head_dim;
      const int64_t cache_index = cache_indices[token];
      float key = 0.0f;
      float value = 0.0f;
      if (cache_index >= 0) {
        const int64_t ix = cache_index + dim;
        if (cache_dtype == 3) {
          key = static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3*>(key_cache)[ix]);
          value = tq_v_quant != nullptr
              ? qsa_load_tq4_value(tq_v_absmax, tq_v_quant, cache_index, dim, head_dim)
              : static_cast<float>(reinterpret_cast<const __nv_fp8_e4m3*>(value_cache)[ix]);
        } else if (cache_dtype == 0) {
          key = __bfloat162float(static_cast<const __nv_bfloat16*>(key_cache)[ix]);
          value = tq_v_quant != nullptr
              ? qsa_load_tq4_value(tq_v_absmax, tq_v_quant, cache_index, dim, head_dim)
              : __bfloat162float(static_cast<const __nv_bfloat16*>(value_cache)[ix]);
        } else if (cache_dtype == 1) {
          key = __half2float(static_cast<const __half*>(key_cache)[ix]);
          value = tq_v_quant != nullptr
              ? qsa_load_tq4_value(tq_v_absmax, tq_v_quant, cache_index, dim, head_dim)
              : __half2float(static_cast<const __half*>(value_cache)[ix]);
        } else {
          key = static_cast<const float*>(key_cache)[ix];
          value = tq_v_quant != nullptr
              ? qsa_load_tq4_value(tq_v_absmax, tq_v_quant, cache_index, dim, head_dim)
              : static_cast<const float*>(value_cache)[ix];
        }
        if (k_scales != nullptr) key *= k_scales[kv_head];
        if (tq_v_quant == nullptr && v_scales != nullptr) value *= v_scales[kv_head];
      }
      tile_keys[i] = key;
      tile_values[i] = value;
    }
    __syncthreads();

    #pragma unroll
    for (int token = 0; token < kTileTokens; ++token) {
      float dot = 0.f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) dot += query[i] * tile_keys[token * head_dim + d];
      }
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1)
        dot += __shfl_down_sync(0xffffffff, dot, mask);
      if (lane == 0)
        tile_scores[warp * kTileTokens + token] =
            cache_indices[token] >= 0 ? dot * softmax_scale : -FLT_MAX;
    }
    __syncwarp();

    // Compute exponentials in parallel, then broadcast each weight once
    // for all eight output dimensions. Preserve the original FP32 sum order.
    const float score = lane < kTileTokens ? tile_scores[warp * kTileTokens + lane] : -FLT_MAX;
    float next_max = fmaxf(running_max, score);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
      next_max = fmaxf(next_max, __shfl_xor_sync(0xffffffff, next_max, mask));
    const float old_scale = running_sum == 0.f ? 0.f : expf(running_max - next_max);
    const float weight = score == -FLT_MAX ? 0.f : expf(score - next_max);
    float tile_sum = 0.f;
    float values[8] = {};
    #pragma unroll
    for (int token = 0; token < kTileTokens; ++token) {
      const float w = __shfl_sync(0xffffffff, weight, token);
      tile_sum += w;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) values[i] += w * tile_values[token * head_dim + d];
      }
    }
    const float next_sum = running_sum * old_scale + tile_sum;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
      accumulator[i] = accumulator[i] * old_scale + values[i];
    running_max = next_max;
    running_sum = next_sum;
    __syncthreads();
  }

  const int64_t output_base = ((int64_t)row * num_heads + head) * head_dim;
  if (num_splits == 1) {
    for (int dim = lane; dim < head_dim; dim += 32) {
      const float result = running_sum > 0.0f ? accumulator[dim / 32] / running_sum : 0.0f;
      qsa_store(output, output_base + dim, result);
    }
  } else {
    const int64_t partial_base =
        (((int64_t)row * num_heads + head) * num_splits + split) * (head_dim + 2);
    for (int dim = lane; dim < head_dim; dim += 32)
      partials[partial_base + dim] = accumulator[dim / 32];
    if (lane == 0) {
      partials[partial_base + head_dim] = running_max;
      partials[partial_base + head_dim + 1] = running_sum;
    }
  }
}

template <typename Q>
__global__ void qsa_sparse_attention_reduce_splits_kernel(
    const float* __restrict__ partials,
    Q* __restrict__ output,
    int rows,
    int num_heads,
    int head_dim,
    int num_splits) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  if (row >= rows || head >= num_heads) return;
  const int tid = threadIdx.x;
  const int stride = head_dim + 2;
  const int64_t base = ((int64_t)row * num_heads + head) * num_splits * stride;
  __shared__ float state[2];
  if (tid == 0) {
    float global_max = -FLT_MAX;
    for (int split = 0; split < num_splits; ++split)
      global_max = fmaxf(global_max, partials[base + (int64_t)split * stride + head_dim]);
    float global_sum = 0.0f;
    if (global_max > -FLT_MAX) {
      for (int split = 0; split < num_splits; ++split) {
        const int64_t partial = base + (int64_t)split * stride;
        const float split_sum = partials[partial + head_dim + 1];
        if (split_sum > 0.0f)
          global_sum += expf(partials[partial + head_dim] - global_max) * split_sum;
      }
    }
    state[0] = global_max;
    state[1] = global_sum;
  }
  __syncthreads();
  const int64_t q_base = ((int64_t)row * num_heads + head) * head_dim;
  for (int d = tid; d < head_dim; d += blockDim.x) {
    float value = 0.0f;
    if (state[1] > 0.0f) {
      for (int split = 0; split < num_splits; ++split) {
        const int64_t partial = base + (int64_t)split * stride;
        const float split_sum = partials[partial + head_dim + 1];
        if (split_sum > 0.0f) {
          const float weight = expf(partials[partial + head_dim] - state[0]);
          value += weight * partials[partial + d];
        }
      }
      value /= state[1];
    }
    qsa_store(output, q_base + d, value);
  }
}

template <typename Q>
void launch_sparse_attention(
    const void* query, const void* key_cache, const void* value_cache,
    const int32_t* block_tables, const int32_t* context_lens,
    const int32_t* cu_seqlens_q, const int32_t* positions,
    const int32_t* selected_groups, const float* k_scales,
    const float* v_scales, const float* tq_v_absmax,
    const unsigned char* tq_v_quant, void* output, float* partials,
    int total_queries, int num_seqs, int num_heads, int num_kv_heads,
    int head_dim, int page_size, int max_pages, int topk,
    int compress_ratio, int cache_dtype, int is_prefill,
    int num_splits, int split_size, float softmax_scale,
    cudaStream_t stream) {
  constexpr int kTileTokens = 8;
  const dim3 grid(total_queries, num_heads, num_splits);
  const dim3 block(256);
  const size_t shared_bytes =
      (kTileTokens * head_dim + 2 * kTileTokens + 3) * sizeof(float);
  qsa_sparse_attention_tiled_kernel<Q><<<grid, block, shared_bytes, stream>>>(
      static_cast<const Q*>(query), key_cache, value_cache, block_tables,
      context_lens, cu_seqlens_q, positions, selected_groups, k_scales,
      v_scales, tq_v_absmax, tq_v_quant, static_cast<Q*>(output), partials,
      total_queries, num_seqs,
      num_heads, num_kv_heads, head_dim, page_size, max_pages, topk,
      compress_ratio, cache_dtype, is_prefill, num_splits, split_size,
      softmax_scale);
  if (num_splits > 1) {
    qsa_sparse_attention_reduce_splits_kernel<Q><<<dim3(total_queries, num_heads), block, 0, stream>>>(
        partials, static_cast<Q*>(output), total_queries, num_heads,
        head_dim, num_splits);
  }
}

template <typename Q>
void launch_sparse_attention_gqa(
    const void* query, const void* key_cache, const void* value_cache,
    const int32_t* block_tables, const int32_t* context_lens,
    const int32_t* cu_seqlens_q, const int32_t* positions,
    const int32_t* selected_groups, const float* k_scales,
    const float* v_scales, const float* tq_v_absmax,
    const unsigned char* tq_v_quant, void* output, float* partials,
    int total_queries, int num_seqs, int num_heads, int num_kv_heads,
    int head_dim, int page_size, int max_pages, int topk,
    int compress_ratio, int cache_dtype, int is_prefill,
    int num_splits, int split_size, float softmax_scale,
    cudaStream_t stream) {
  constexpr int kTileTokens = 16;
  const int group_size = num_heads / num_kv_heads;
  const dim3 grid(total_queries, num_kv_heads, num_splits);
  const dim3 block(32 * group_size);
  const size_t shared_bytes =
      (2 * kTileTokens * head_dim + group_size * kTileTokens) * sizeof(float);
  auto kernel = head_dim == 256 ? qsa_sparse_attention_gqa_tiled_kernel<Q, 256>
                                : head_dim == 128 ? qsa_sparse_attention_gqa_tiled_kernel<Q, 128>
                                : qsa_sparse_attention_gqa_tiled_kernel<Q, 0>;
  kernel<<<grid, block, shared_bytes, stream>>>(
      static_cast<const Q*>(query), key_cache, value_cache, block_tables,
      context_lens, cu_seqlens_q, positions, selected_groups, k_scales,
      v_scales, tq_v_absmax, tq_v_quant, static_cast<Q*>(output), partials,
      total_queries, num_seqs,
      num_heads, num_kv_heads, head_dim, page_size, max_pages, topk,
      compress_ratio, cache_dtype, is_prefill, num_splits, split_size,
      softmax_scale);
  if (num_splits > 1) {
    qsa_sparse_attention_reduce_splits_kernel<Q><<<dim3(total_queries, num_heads), 256, 0, stream>>>(
        partials, static_cast<Q*>(output), total_queries, num_heads,
        head_dim, num_splits);
  }
}

template <typename T>
void launch_store(const void* groups, void* cache, const int32_t* destinations,
                  int count, int dim, cudaStream_t stream) {
  int total = count * dim;
  qsa_store_groups_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<const T*>(groups), static_cast<T*>(cache), destinations, count, dim);
}

template <typename T>
void launch_gather(const void* cache, void* groups, const int32_t* sources,
                   int count, int dim, cudaStream_t stream) {
  int total = count * dim;
  qsa_gather_groups_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<const T*>(cache), static_cast<T*>(groups), sources, count, dim);
}

}  // namespace

extern "C" int qwen4_qsa_store_groups(
    const void* groups, void* cache, const int32_t* destinations,
    int count, int head_dim, int dtype, int64_t stream_) {
  if (count <= 0) return (int)cudaSuccess;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  if (dtype == 0) launch_store<__nv_bfloat16>(groups, cache, destinations, count, head_dim, stream);
  else if (dtype == 1) launch_store<__half>(groups, cache, destinations, count, head_dim, stream);
  else if (dtype == 2) launch_store<float>(groups, cache, destinations, count, head_dim, stream);
  else return (int)cudaErrorInvalidValue;
  return (int)cudaGetLastError();
}

extern "C" int qwen4_qsa_gather_groups(
    const void* cache, void* groups, const int32_t* sources,
    int count, int head_dim, int dtype, int64_t stream_) {
  if (count <= 0) return (int)cudaSuccess;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  if (dtype == 0) launch_gather<__nv_bfloat16>(cache, groups, sources, count, head_dim, stream);
  else if (dtype == 1) launch_gather<__half>(cache, groups, sources, count, head_dim, stream);
  else if (dtype == 2) launch_gather<float>(cache, groups, sources, count, head_dim, stream);
  else return (int)cudaErrorInvalidValue;
  return (int)cudaGetLastError();
}

extern "C" int qwen4_qsa_mask_scores(
    float* scores, const int32_t* visible_groups, int rows, int groups,
    int64_t stream_) {
  if (rows <= 0 || groups <= 0) return (int)cudaSuccess;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  int total = rows * groups;
  qsa_mask_scores_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      scores, visible_groups, rows, groups);
  return (int)cudaGetLastError();
}

extern "C" int qwen4_qsa_mask_scores_positions(
    float* scores, const int64_t* positions, int rows, int groups,
    int compress_ratio, int64_t stream_) {
  if (rows <= 0 || groups <= 0 || compress_ratio <= 0)
    return (int)cudaSuccess;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  const int total = rows * groups;
  qsa_mask_scores_positions_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      scores, positions, rows, groups, compress_ratio);
  return (int)cudaGetLastError();
}

extern "C" int qwen4_qsa_sparse_attention(
    const void* query, const void* key_cache, const void* value_cache,
    const int32_t* block_tables, const int32_t* context_lens,
    const int32_t* cu_seqlens_q, const int32_t* positions,
    const int32_t* selected_groups, const float* k_scales,
    const float* v_scales, const float* tq_v_absmax,
    const unsigned char* tq_v_quant, void* output, float* partials,
    int total_queries, int num_seqs,
    int num_heads, int num_kv_heads, int head_dim, int page_size,
    int max_pages, int topk, int compress_ratio, int query_dtype,
    int cache_dtype, int is_prefill, int num_splits, int split_size,
    float softmax_scale, int64_t stream_) {
  if (total_queries <= 0 || num_seqs <= 0 || num_heads <= 0 || num_kv_heads <= 0 ||
      head_dim <= 0 || page_size <= 0 || max_pages <= 0 || topk <= 0 ||
      compress_ratio <= 0 || num_splits <= 0 || split_size <= 0 ||
      (num_splits > 1 && partials == nullptr) ||
      ((tq_v_absmax == nullptr) != (tq_v_quant == nullptr)) ||
      (tq_v_quant != nullptr && (cache_dtype != 3 || is_prefill)))
    return (int)cudaErrorInvalidValue;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  if (head_dim > 256) {
    const dim3 grid(total_queries, num_heads);
    const dim3 block(256);
    if (query_dtype == 0)
      qsa_sparse_attention_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(query), key_cache, value_cache,
          block_tables, context_lens, cu_seqlens_q, positions, selected_groups,
          k_scales, v_scales, tq_v_absmax, tq_v_quant,
          static_cast<__nv_bfloat16*>(output), total_queries,
          num_seqs, num_heads, num_kv_heads, head_dim, page_size, max_pages,
          topk, compress_ratio, cache_dtype, is_prefill, softmax_scale);
    else if (query_dtype == 1)
      qsa_sparse_attention_kernel<__half><<<grid, block, 0, stream>>>(
          static_cast<const __half*>(query), key_cache, value_cache, block_tables,
          context_lens, cu_seqlens_q, positions, selected_groups, k_scales,
          v_scales, tq_v_absmax, tq_v_quant, static_cast<__half*>(output),
          total_queries, num_seqs,
          num_heads, num_kv_heads, head_dim, page_size, max_pages, topk,
          compress_ratio, cache_dtype, is_prefill, softmax_scale);
    else if (query_dtype == 2)
      qsa_sparse_attention_kernel<float><<<grid, block, 0, stream>>>(
          static_cast<const float*>(query), key_cache, value_cache, block_tables,
          context_lens, cu_seqlens_q, positions, selected_groups, k_scales,
          v_scales, tq_v_absmax, tq_v_quant, static_cast<float*>(output),
          total_queries, num_seqs,
          num_heads, num_kv_heads, head_dim, page_size, max_pages, topk,
          compress_ratio, cache_dtype, is_prefill, softmax_scale);
    else return (int)cudaErrorInvalidValue;
  } else if (head_dim <= 256 && num_heads % num_kv_heads == 0 &&
             num_heads / num_kv_heads > 1 && num_heads / num_kv_heads <= 8) {
    if (query_dtype == 0)
      launch_sparse_attention_gqa<__nv_bfloat16>(
          query, key_cache, value_cache, block_tables, context_lens,
          cu_seqlens_q, positions, selected_groups, k_scales, v_scales,
          tq_v_absmax, tq_v_quant, output, partials, total_queries, num_seqs,
          num_heads, num_kv_heads,
          head_dim, page_size, max_pages, topk, compress_ratio, cache_dtype,
          is_prefill, num_splits, split_size, softmax_scale, stream);
    else if (query_dtype == 1)
      launch_sparse_attention_gqa<__half>(
          query, key_cache, value_cache, block_tables, context_lens,
          cu_seqlens_q, positions, selected_groups, k_scales, v_scales,
          tq_v_absmax, tq_v_quant, output, partials, total_queries, num_seqs,
          num_heads, num_kv_heads,
          head_dim, page_size, max_pages, topk, compress_ratio, cache_dtype,
          is_prefill, num_splits, split_size, softmax_scale, stream);
    else if (query_dtype == 2)
      launch_sparse_attention_gqa<float>(
          query, key_cache, value_cache, block_tables, context_lens,
          cu_seqlens_q, positions, selected_groups, k_scales, v_scales,
          tq_v_absmax, tq_v_quant, output, partials, total_queries, num_seqs,
          num_heads, num_kv_heads,
          head_dim, page_size, max_pages, topk, compress_ratio, cache_dtype,
          is_prefill, num_splits, split_size, softmax_scale, stream);
    else return (int)cudaErrorInvalidValue;
  } else if (query_dtype == 0) {
    launch_sparse_attention<__nv_bfloat16>(
        query, key_cache, value_cache, block_tables, context_lens, cu_seqlens_q,
        positions, selected_groups, k_scales, v_scales, tq_v_absmax,
        tq_v_quant, output, partials,
        total_queries, num_seqs, num_heads, num_kv_heads, head_dim, page_size,
        max_pages, topk, compress_ratio, cache_dtype, is_prefill, num_splits,
        split_size, softmax_scale, stream);
  } else if (query_dtype == 1) {
    launch_sparse_attention<__half>(
        query, key_cache, value_cache, block_tables, context_lens, cu_seqlens_q,
        positions, selected_groups, k_scales, v_scales, tq_v_absmax,
        tq_v_quant, output, partials,
        total_queries, num_seqs, num_heads, num_kv_heads, head_dim, page_size,
        max_pages, topk, compress_ratio, cache_dtype, is_prefill, num_splits,
        split_size, softmax_scale, stream);
  } else if (query_dtype == 2) {
    launch_sparse_attention<float>(
        query, key_cache, value_cache, block_tables, context_lens, cu_seqlens_q,
        positions, selected_groups, k_scales, v_scales, tq_v_absmax,
        tq_v_quant, output, partials,
        total_queries, num_seqs, num_heads, num_kv_heads, head_dim, page_size,
        max_pages, topk, compress_ratio, cache_dtype, is_prefill, num_splits,
        split_size, softmax_scale, stream);
  } else return (int)cudaErrorInvalidValue;
  return (int)cudaGetLastError();
}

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
  const int64_t total = (int64_t)count * head_dim;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; x < total; x += stride) {
    const int64_t row = x / head_dim;
    const int64_t dim = x - row * head_dim;
    cache[(int64_t)destinations[row] * head_dim + dim] = groups[x];
  }
}

template <typename T>
__global__ void qsa_gather_groups_kernel(
    const T* __restrict__ cache,
    T* __restrict__ groups,
    const int32_t* __restrict__ sources,
    int count,
    int head_dim) {
  const int64_t total = (int64_t)count * head_dim;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; x < total; x += stride) {
    const int64_t row = x / head_dim;
    const int64_t dim = x - row * head_dim;
    groups[x] = cache[(int64_t)sources[row] * head_dim + dim];
  }
}

__global__ void qsa_mask_scores_kernel(
    float* __restrict__ scores,
    const int32_t* __restrict__ visible_groups,
    int rows,
    int groups) {
  const int64_t total = (int64_t)rows * groups;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; x < total; x += stride) {
    const int64_t row = x / groups;
    const int64_t group = x - row * groups;
    if (group >= visible_groups[row]) scores[x] = -FLT_MAX;
  }
}

__global__ void qsa_mask_scores_positions_kernel(
    float* __restrict__ scores,
    const int64_t* __restrict__ positions,
    int rows,
    int groups,
    int compress_ratio) {
  const int64_t total = (int64_t)rows * groups;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; x < total; x += stride) {
    const int64_t row = x / groups;
    const int64_t group = x - row * groups;
    const int64_t pos = positions[row];
    const int64_t visible = pos < 0 ? 0 : (pos + 1) / compress_ratio;
    if (group >= visible) scores[x] = -FLT_MAX;
  }
}

// Fused ReLU + head reduction + scale + shifted causal mask for tiled QSA
// prefill scoring. Reads [rows, n_heads, k_len] directly from cuBLAS SGEMM
// output and writes masked [rows, k_len] scores without materializing an
// intermediate ReLU or unscaled score buffer.
__global__ void qsa_relu_sum_mask_scores_kernel(
    const float* __restrict__ raw_dots,
    const int64_t* __restrict__ positions,
    float* __restrict__ scores,
    int rows,
    int n_heads,
    int k_len,
    int k_start,
    int compress_ratio,
    float score_scale) {
  const int64_t total = (int64_t)rows * k_len;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const int64_t row = idx / k_len;
    const int64_t local_g = idx - row * k_len;
    const int64_t pos = positions[row];
    const int64_t visible = pos < 0 ? 0 : (pos + 1) / compress_ratio;
    if ((int64_t)k_start + local_g >= visible) {
      scores[idx] = -FLT_MAX;
      continue;
    }
    const int64_t base = row * (int64_t)n_heads * k_len + local_g;
    float sum = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
      const float v = raw_dots[base + (int64_t)h * k_len];
      if (v > 0.0f) sum += v;
    }
    scores[idx] = sum * score_scale;
  }
}

__device__ __forceinline__ bool qsa_topk_before_desc(
    float score_a, uint32_t index_a, float score_b, uint32_t index_b) {
  return score_a > score_b || (score_a == score_b && index_a < index_b);
}

// In-place streaming top-k merge for K-chunked QSA prefill.
// Merges `running_k` existing global (score, index) pairs with `local_k`
// candidates from the current K-chunk starting at `k_start`, preserving exact
// descending-score / ascending-global-index tie-breaking.
__global__ void qsa_merge_topk_chunk_kernel(
    const float* __restrict__ chunk_scores,
    const uint32_t* __restrict__ local_indices,
    float* __restrict__ running_scores,
    uint32_t* __restrict__ running_indices,
    int k_len,
    uint32_t k_start,
    int topk,
    int running_k,
    int local_k,
    int sort_len) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* row_chunk_scores = chunk_scores + (int64_t)row * k_len;
  const uint32_t* row_local_indices =
      local_indices ? local_indices + (int64_t)row * local_k : nullptr;
  float* row_run_scores = running_scores + (int64_t)row * topk;
  uint32_t* row_run_indices = running_indices + (int64_t)row * topk;

  extern __shared__ char smem_raw[];
  float* s_scores = reinterpret_cast<float*>(smem_raw);
  uint32_t* s_indices = reinterpret_cast<uint32_t*>(s_scores + sort_len);

  const int total_cand = running_k + local_k;
  for (int i = tid; i < sort_len; i += blockDim.x) {
    if (i < running_k) {
      s_scores[i] = row_run_scores[i];
      s_indices[i] = row_run_indices[i];
    } else if (i < total_cand) {
      const int j = i - running_k;
      const uint32_t local_idx = row_local_indices ? row_local_indices[j] : (uint32_t)j;
      if (local_idx < (uint32_t)k_len) {
        s_scores[i] = row_chunk_scores[local_idx];
        s_indices[i] = k_start + local_idx;
      } else {
        s_scores[i] = -FLT_MAX;
        s_indices[i] = 0xffffffffu;
      }
    } else {
      s_scores[i] = -FLT_MAX;
      s_indices[i] = 0xffffffffu;
    }
  }
  __syncthreads();

  for (int width = 2; width <= sort_len; width <<= 1) {
    for (int stride = width >> 1; stride > 0; stride >>= 1) {
      for (int i = tid; i < sort_len; i += blockDim.x) {
        const int partner = i ^ stride;
        if (partner > i) {
          const bool ascending = (i & width) == 0;
          const bool i_before = qsa_topk_before_desc(
              s_scores[i], s_indices[i],
              s_scores[partner], s_indices[partner]);
          const bool partner_before = qsa_topk_before_desc(
              s_scores[partner], s_indices[partner],
              s_scores[i], s_indices[i]);
          const bool swap = ascending
              ? (!i_before && partner_before)
              : (i_before && !partner_before);
          if (swap) {
            const float score = s_scores[i];
            const uint32_t index = s_indices[i];
            s_scores[i] = s_scores[partner];
            s_indices[i] = s_indices[partner];
            s_scores[partner] = score;
            s_indices[partner] = index;
          }
        }
      }
      __syncthreads();
    }
  }

  for (int i = tid; i < topk; i += blockDim.x) {
    row_run_scores[i] = s_scores[i];
    row_run_indices[i] = s_indices[i];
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

// Fixed-size verification split. Compute one exponential per split and
// retain the original FP32 accumulation order across splits.
__global__ void qsa_gqa_reduce_65(const float* partials, __nv_bfloat16* out) {
  const int tid = threadIdx.x;
  const int64_t row = (int64_t)blockIdx.x * gridDim.y + blockIdx.y;
  partials += row * 65 * 258;
  __shared__ float weights[65], sums[65], peak, denom;
  if (tid < 32) {
    float m = fmaxf(partials[tid * 258 + 256], partials[(tid + 32) * 258 + 256]);
    if (!tid) m = fmaxf(m, partials[64 * 258 + 256]);
    #pragma unroll
    for (int n = 16; n; n >>= 1)
      m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, n));
    if (!tid) peak = m;
  }
  __syncthreads();
  if (tid < 65) {
    float sum = partials[tid * 258 + 257];
    sums[tid] = sum;
    weights[tid] = sum > 0.f && peak > -FLT_MAX ? expf(partials[tid * 258 + 256] - peak) : 0.f;
  }
  __syncthreads();
  float value = 0.f;
  if (!tid) {
    float d = 0.f;
    #pragma unroll
    for (int s = 0; s < 65; ++s)
      d += weights[s] * sums[s];
    denom = d;
  }
  #pragma unroll
  for (int s = 0; s < 65; ++s)
    value += weights[s] * partials[s * 258 + tid];
  __syncthreads();
  out[row * 256 + tid] = __float2bfloat16(denom > 0.f ? value / denom : 0.f);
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

struct QsaQ8Block {
  __half scale;
  int8_t data[32];
};
static_assert(sizeof(QsaQ8Block) == 34);

// Qwen4 GQA attention. One warp shares 16 selected tokens across all eight
// heads. Compute K Q^T and V^T P in registers, with FP32 online softmax.
// MMA fragments hold two adjacent columns per lane and rows g and g+8.
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned qsa_transpose(unsigned x) {
  unsigned y;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}

__device__ __forceinline__ void qsa_mma(float* d, unsigned a, unsigned b,
                                       unsigned c, unsigned e, unsigned x, unsigned y) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a), "r"(b), "r"(c), "r"(e), "r"(x), "r"(y));
}

__device__ __forceinline__ unsigned qsa_pack(float a, float b) {
  return __bfloat16_as_ushort(__float2bfloat16(a)) |
         (unsigned(__bfloat16_as_ushort(__float2bfloat16(b))) << 16);
}

#endif

__device__ __forceinline__ int qsa_value_column(int i, int g) {
  return (i / 4) * 32 + (g / 2) * 8 + (i % 4) * 2 + g % 2;
}

template<bool Q8>
__global__ void qsa_gqa_mma(
    const unsigned* query, const unsigned* keys, const unsigned* values,
    const int* tables, const int* lengths, const int* cu, const int* positions,
    const int* selected, __nv_bfloat16* output, int seqs, int kv_heads,
    int page_size, int max_pages, int topk, int ratio, float scale, float* partials, int split_size) {
#if __CUDA_ARCH__ >= 800
  const int row = blockIdx.x, kv = blockIdx.y;
  const int g = threadIdx.x / 4, c = threadIdx.x % 4;
  int lo = cu ? 0 : row, hi = cu ? seqs : row;
  while (lo < hi) {
    int mid = (lo + hi) / 2;
    if (cu[mid + 1] <= row) lo = mid + 1;
    else hi = mid;
  }
  if (lo == seqs) return;
  const int pos = positions[row];
  const int groups = (pos + 1) / ratio;
  const int full = min(topk, groups) * ratio;
  const int count = full + (pos + 1) % ratio;
  const int64_t base = ((int64_t)row * kv_heads + kv) * 8;
  // Each lane reads four adjacent K features. Permute Q the same way
  // within each 16-element MMA, keeping the order of the K tiles.
  unsigned q[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i)
    q[i] = query[(base + g) * 128 + (i/2)*8 + c*2 + i%2];
  float acc[16][4] = {};
  float mx[2] = {-FLT_MAX, -FLT_MAX}, sum[2] = {};
  const int begin = gridDim.z == 1 ? 0 : blockIdx.z * split_size;
  const int end = gridDim.z == 1 ? count : min(count, begin + split_size);
  for (int tile = begin; tile < end; tile += 16) {
    int64_t off[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int slot = tile + g + 8 * j;
      int token = -1;
      if (slot < end && slot < full) {
        int group = selected[(int64_t)row * topk + slot / ratio];
        if (group >= 0 && group < groups) token = group * ratio + slot % ratio;
      } else if (slot < end) {
        token = groups * ratio + slot - full;
      }
      int page = -1;
      if (token >= 0 && token < lengths[lo] && token / page_size < max_pages)
        page = tables[(int64_t)lo * max_pages + token / page_size];
      off[j] = page < 0 ? -1 :
          (((int64_t)page * page_size + token % page_size) * kv_heads + kv) * 128 + c;
    }

    float s[4] = {};
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
      uint2 x[2];
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int64_t p = off[h] + c + 8 * t;
        if (off[h] < 0) x[h] = {};
        else if constexpr (Q8) {
          // Each token starts on a block boundary. off includes c in
          // [0,3], so shifting by four recovers its first Q8_0 block.
          const auto& block = reinterpret_cast<const QsaQ8Block*>(keys)[(off[h] >> 4) + t / 2];
          const float d = __half2float(block.scale);
          const auto* src = reinterpret_cast<const unsigned short*>(block.data + (t % 2) * 16 + c * 4);
          const unsigned code = src[0] | (unsigned(src[1]) << 16);
          const auto* bytes = reinterpret_cast<const int8_t*>(&code);
          x[h] = make_uint2(qsa_pack(bytes[0] * d, bytes[1] * d),
                            qsa_pack(bytes[2] * d, bytes[3] * d));
        }
        else x[h] = *reinterpret_cast<const uint2*>(keys + p);
      }
      qsa_mma(s, x[0].x,x[1].x,x[0].y,x[1].y,q[2*t],q[2*t+1]);
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      float a = off[0] < 0 ? -FLT_MAX : s[h] * scale;
      float b = off[1] < 0 ? -FLT_MAX : s[h + 2] * scale;
      float m = fmaxf(mx[h], fmaxf(a, b));
      #pragma unroll
      for (int k = 4; k <= 16; k *= 2)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, k));
      float rescale = expf(mx[h] - m);
      s[h] = off[0] < 0 ? 0.f : expf(a - m);
      s[h + 2] = off[1] < 0 ? 0.f : expf(b - m);
      float z = s[h] + s[h + 2];
      #pragma unroll
      for (int k = 4; k <= 16; k *= 2)
        z += __shfl_xor_sync(0xffffffff, z, k);
      mx[h] = m;
      sum[h] = sum[h] * rescale + z;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        acc[i][h] *= rescale;
        acc[i][h + 2] *= rescale;
      }
    }
    unsigned p0 = qsa_transpose(qsa_pack(s[0], s[1]));
    unsigned p1 = qsa_transpose(qsa_pack(s[2], s[3]));
    // Retain the low part of each weight for near-FP32 probability precision.
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      s[j] -= __bfloat162float(__float2bfloat16(s[j]));
    unsigned r0 = qsa_transpose(qsa_pack(s[0], s[1]));
    unsigned r1 = qsa_transpose(qsa_pack(s[2], s[3]));
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      // V uses eight contiguous features per lane. Undo this permutation on store.
      uint4 x[2];
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int64_t p = off[h] + 3 * c + 16 * t;
        if (off[h] < 0) x[h] = {};
        else if constexpr (Q8) {
          const auto& block = reinterpret_cast<const QsaQ8Block*>(values)[(off[h] >> 4) + t];
          const float d = __half2float(block.scale);
          const auto* src = reinterpret_cast<const unsigned short*>(block.data + c * 8);
          const uint2 code = make_uint2(src[0] | (unsigned(src[1]) << 16), src[2] | (unsigned(src[3]) << 16));
          const auto* bytes = reinterpret_cast<const int8_t*>(&code);
          unsigned* words = reinterpret_cast<unsigned*>(&x[h]);
          #pragma unroll
          for (int j = 0; j < 4; ++j)
            words[j] = qsa_pack(bytes[2 * j] * d, bytes[2 * j + 1] * d);
        } else x[h] = *reinterpret_cast<const uint4*>(values + p);
      }
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = 2*t + j;
        auto* l = reinterpret_cast<const unsigned*>(&x[0]) + 2*j;
        auto* r = reinterpret_cast<const unsigned*>(&x[1]) + 2*j;
        unsigned a = qsa_transpose(l[0]), b = qsa_transpose(l[1]);
        unsigned u = qsa_transpose(r[0]), v = qsa_transpose(r[1]);
        qsa_mma(acc[i], a, b, u, v, p0, p1);
        qsa_mma(acc[i], a, b, u, v, r0, r1);
      }
    }
  }
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int64_t head = base + 2 * c + h;
    if (gridDim.z == 1) {
      const float inv = sum[h] > 0.f ? 1.f / sum[h] : 0.f;
      #pragma unroll
      for (int i = 0; i < 32; ++i)
        output[head * 256 + qsa_value_column(i, g)] =
            __float2bfloat16(acc[i / 2][h + 2 * (i % 2)] * inv);
    } else {
      float* dst = partials + (head * gridDim.z + blockIdx.z) * 258;
      #pragma unroll
      for (int i = 0; i < 32; ++i)
        dst[qsa_value_column(i, g)] = acc[i / 2][h + 2 * (i % 2)];
      if (g == 0) {
        dst[256] = mx[h];
        dst[257] = sum[h];
      }
    }
  }
#endif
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

inline int qsa_grid_blocks_1d(int64_t total) {
  const int64_t needed = (total + 255) / 256;
  return (int)(needed > 262144 ? 262144 : needed);
}

template <typename T>
void launch_store(const void* groups, void* cache, const int32_t* destinations,
                  int count, int dim, cudaStream_t stream) {
  const int64_t total = (int64_t)count * dim;
  qsa_store_groups_kernel<<<qsa_grid_blocks_1d(total), 256, 0, stream>>>(
      static_cast<const T*>(groups), static_cast<T*>(cache), destinations, count, dim);
}

template <typename T>
void launch_gather(const void* cache, void* groups, const int32_t* sources,
                   int count, int dim, cudaStream_t stream) {
  const int64_t total = (int64_t)count * dim;
  qsa_gather_groups_kernel<<<qsa_grid_blocks_1d(total), 256, 0, stream>>>(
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
  const int64_t total = (int64_t)rows * groups;
  qsa_mask_scores_kernel<<<qsa_grid_blocks_1d(total), 256, 0, stream>>>(
      scores, visible_groups, rows, groups);
  return (int)cudaGetLastError();
}

extern "C" int qwen4_qsa_mask_scores_positions(
    float* scores, const int64_t* positions, int rows, int groups,
    int compress_ratio, int64_t stream_) {
  if (rows <= 0 || groups <= 0 || compress_ratio <= 0)
    return (int)cudaSuccess;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  const int64_t total = (int64_t)rows * groups;
  qsa_mask_scores_positions_kernel<<<qsa_grid_blocks_1d(total), 256, 0, stream>>>(
      scores, positions, rows, groups, compress_ratio);
  return (int)cudaGetLastError();
}

extern "C" int qwen4_qsa_relu_sum_mask_scores(
    const float* raw_dots,
    const int64_t* positions,
    float* scores,
    int rows,
    int n_heads,
    int k_len,
    int k_start,
    int compress_ratio,
    float score_scale,
    int64_t stream_) {
  if (rows <= 0 || n_heads <= 0 || k_len <= 0 || k_start < 0 || compress_ratio <= 0)
    return (int)cudaErrorInvalidValue;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  const int64_t total = (int64_t)rows * k_len;
  qsa_relu_sum_mask_scores_kernel<<<qsa_grid_blocks_1d(total), 256, 0, stream>>>(
      raw_dots, positions, scores, rows, n_heads, k_len, k_start, compress_ratio, score_scale);
  return (int)cudaGetLastError();
}

extern "C" int qwen4_qsa_merge_topk_chunk(
    const float* chunk_scores,
    const uint32_t* local_indices,
    float* running_scores,
    uint32_t* running_indices,
    int rows,
    int k_len,
    uint32_t k_start,
    int topk,
    int running_k,
    int local_k,
    int64_t stream_) {
  if (rows <= 0 || k_len <= 0 || topk <= 0 || running_k < 0 || running_k > topk ||
      local_k <= 0 || (local_indices == nullptr && local_k != k_len) ||
      running_k + local_k < topk)
    return (int)cudaErrorInvalidValue;
  const int total_cand = running_k + local_k;
  int sort_len = 1;
  while (sort_len < total_cand) sort_len <<= 1;
  if (sort_len > 4096) return (int)cudaErrorInvalidValue;
  const size_t smem_bytes = (size_t)sort_len * (sizeof(float) + sizeof(uint32_t));
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  qsa_merge_topk_chunk_kernel<<<rows, 256, smem_bytes, stream>>>(
      chunk_scores, local_indices, running_scores, running_indices,
      k_len, k_start, topk, running_k, local_k, sort_len);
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
  if (((is_prefill && (total_queries >= 128 || cache_dtype == 4) && cu_seqlens_q) || (!is_prefill && num_splits > 1)) &&
      head_dim == 256 &&
      num_heads == 8 * num_kv_heads && query_dtype == 0 && (cache_dtype == 0 || cache_dtype == 4) &&
      ((uintptr_t(query) | uintptr_t(key_cache) | uintptr_t(value_cache)) & 3) == 0 &&
      (cache_dtype == 4 || ((uintptr_t(key_cache) | uintptr_t(value_cache)) & 15) == 0) &&
      !k_scales && !v_scales && !tq_v_quant) {
    cudaFuncAttributes attr{};
    const auto mma = cache_dtype == 4 ? qsa_gqa_mma<true> : qsa_gqa_mma<false>;
    if (cudaFuncGetAttributes(&attr, mma) == cudaSuccess &&
        attr.ptxVersion >= 80) {
      mma<<<dim3(total_queries, num_kv_heads, num_splits), 32, 0, stream>>>(
          static_cast<const unsigned*>(query), static_cast<const unsigned*>(key_cache),
          static_cast<const unsigned*>(value_cache), block_tables, context_lens,
          is_prefill ? cu_seqlens_q : nullptr, positions, selected_groups, static_cast<__nv_bfloat16*>(output),
          num_seqs, num_kv_heads, page_size, max_pages, topk, compress_ratio,
          softmax_scale, partials, split_size);
      if (num_splits == 65) {
        // qsa_gqa_mma writes zero accumulators for all empty splits.
        qsa_gqa_reduce_65<<<dim3(total_queries, num_heads), 256, 0, stream>>>(
            partials, static_cast<__nv_bfloat16*>(output));
      } else if (num_splits > 1) {
        qsa_sparse_attention_reduce_splits_kernel<__nv_bfloat16>
            <<<dim3(total_queries, num_heads), 256, 0, stream>>>(
                partials, static_cast<__nv_bfloat16*>(output), total_queries,
                num_heads, head_dim, num_splits);
      }
      return (int)cudaGetLastError();
    }
  }
  // Byte-packed pages cannot be passed to the generic dense or FP8 reader.
  if (cache_dtype == 4) return (int)cudaErrorNotSupported;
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

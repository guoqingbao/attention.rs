// Qwen4 QSA (Qwen Sparse Attention) indexer mask builder.
// Reference: Qwen4ExpTextQSAIndexer in HuggingFace modeling_qwen4_exp.py
//
// Dtype-generic: BF16 (SM80+), F16 (SM70/75 fallback), F32. All math is
// done in FP32 after conversion; only the load/store types differ, so no
// architecture-specific intrinsics are required.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

namespace {

__device__ __forceinline__ float qsa_to_f32(__nv_bfloat16 x) {
  return __bfloat162float(x);
}
__device__ __forceinline__ float qsa_to_f32(__half x) { return __half2float(x); }
__device__ __forceinline__ float qsa_to_f32(float x) { return x; }

template <typename T>
__device__ __forceinline__ float qsa_load(const T* p, int64_t i) {
  return qsa_to_f32(p[i]);
}
template <typename T>
__device__ __forceinline__ void qsa_store(T* p, int64_t i, float value) {
  p[i] = static_cast<T>(value);
}
template <>
__device__ __forceinline__ void qsa_store(__nv_bfloat16* p, int64_t i, float value) {
  p[i] = __float2bfloat16(value);
}
template <>
__device__ __forceinline__ void qsa_store(__half* p, int64_t i, float value) {
  p[i] = __float2half(value);
}

__device__ __forceinline__ float relu(float x) { return x > 0.0f ? x : 0.0f; }

__device__ void apply_rope_partial(
    float* vec,
    int head_dim,
    int rotary_dim,
    const float* cos,
    const float* sin) {
  for (int i = 0; i < rotary_dim / 2; ++i) {
    float x0 = vec[i];
    float x1 = vec[i + rotary_dim / 2];
    float c = cos[i];
    float s = sin[i];
    vec[i] = x0 * c - x1 * s;
    vec[i + rotary_dim / 2] = x0 * s + x1 * c;
  }
}

template <typename T>
__device__ void rms_norm_vec(float* vec, const T* weight, int dim, float eps) {
  float sum_sq = 0.0f;
  for (int i = 0; i < dim; ++i) sum_sq += vec[i] * vec[i];
  float rms = rsqrtf(sum_sq / (float)dim + eps);
  for (int i = 0; i < dim; ++i) {
    float w = 1.0f + qsa_to_f32(weight[i]);
    vec[i] = w * vec[i] * rms;
  }
}

// One block per query position.
template <typename T>
__global__ void qwen4_qsa_indexer_mask_kernel(
    const T* q,
    const T* raw_keys,
    const T* q_norm_weight,
    const T* k_norm_weight,
    const float* cos_table,
    const float* sin_table,
    float* mask_out,
    int seq_len,
    int kv_len,
    int n_heads,
    int head_dim,
    int rotary_dim,
    int compress_ratio,
    int block_topk,
    float score_scale,
    float mask_min,
    float eps) {
  const int q_idx = blockIdx.x;
  if (q_idx >= seq_len) return;

  const int num_visible = min(q_idx + 1, kv_len);
  const int num_complete_blocks = num_visible / compress_ratio;

  const int half_dim = rotary_dim / 2;

  // Prepare query with q_layernorm + partial RoPE at q_idx
  float q_heads[4][128];
  for (int h = 0; h < n_heads; ++h) {
    for (int d = 0; d < head_dim; ++d) {
      q_heads[h][d] = qsa_to_f32(q[(q_idx * n_heads + h) * head_dim + d]);
    }
    rms_norm_vec(q_heads[h], q_norm_weight, head_dim, eps);
    apply_rope_partial(q_heads[h], head_dim, rotary_dim,
                       cos_table + q_idx * half_dim,
                       sin_table + q_idx * half_dim);
  }

  // Score complete blocks
  const int max_blocks = 512;
  float block_scores[max_blocks];
  int num_blocks = min(num_complete_blocks, max_blocks);
  for (int b = 0; b < num_blocks; ++b) {
    float pooled[128];
    for (int d = 0; d < head_dim; ++d) pooled[d] = 0.0f;
    for (int t = 0; t < compress_ratio; ++t) {
      int pos = b * compress_ratio + t;
      for (int d = 0; d < head_dim; ++d) {
        pooled[d] += qsa_to_f32(raw_keys[pos * head_dim + d]);
      }
    }
    for (int d = 0; d < head_dim; ++d) pooled[d] /= (float)compress_ratio;
    rms_norm_vec(pooled, k_norm_weight, head_dim, eps);
    const int block_start = b * compress_ratio;
    apply_rope_partial(pooled, head_dim, rotary_dim,
                       cos_table + block_start * half_dim,
                       sin_table + block_start * half_dim);

    float score = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
      float dot = 0.0f;
      for (int d = 0; d < head_dim; ++d) dot += q_heads[h][d] * pooled[d];
      score += relu(dot);
    }
    block_scores[b] = score * score_scale;
  }

  // Top-k block selection (simple insertion sort for small k)
  int selected[max_blocks];
  int num_selected = min(block_topk, num_blocks);
  for (int i = 0; i < num_selected; ++i) selected[i] = -1;
  for (int k = 0; k < num_selected; ++k) {
    int best = -1;
    float best_score = -1e30f;
    for (int b = 0; b < num_blocks; ++b) {
      bool used = false;
      for (int j = 0; j < k; ++j)
        if (selected[j] == b) used = true;
      if (!used && block_scores[b] > best_score) {
        best_score = block_scores[b];
        best = b;
      }
    }
    selected[k] = best;
  }

  // Build mask: default mask_min (blocked), 0.0 for selected + tail
  float* row = mask_out + q_idx * kv_len;
  for (int i = 0; i < kv_len; ++i) {
    row[i] = (i <= q_idx) ? mask_min : mask_min;
  }
  for (int k = 0; k < num_selected; ++k) {
    int b = selected[k];
    if (b < 0) continue;
    for (int t = 0; t < compress_ratio; ++t) {
      int pos = b * compress_ratio + t;
      if (pos < num_visible) row[pos] = 0.0f;
    }
  }
  // Tail tokens (incomplete block) always visible
  for (int pos = num_complete_blocks * compress_ratio; pos < num_visible; ++pos) {
    row[pos] = 0.0f;
  }
}

}  // namespace

// dtype: 0 = BF16, 1 = F16, 2 = F32
extern "C" int qwen4_qsa_indexer_mask(
    const void* q,
    const void* raw_keys,
    const void* q_norm_weight,
    const void* k_norm_weight,
    const void* cos_table,
    const void* sin_table,
    void* mask_out,
    int seq_len,
    int kv_len,
    int n_heads,
    int head_dim,
    int rotary_dim,
    int compress_ratio,
    int block_topk,
    float score_scale,
    float mask_min,
    float eps,
    int dtype,
    int64_t stream_) {
  if (n_heads > 4 || head_dim > 128 || block_topk > 512) return -2;
  if (rotary_dim <= 0 || rotary_dim > head_dim || (rotary_dim & 1) != 0) return -3;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  if (dtype == 1) {
    qwen4_qsa_indexer_mask_kernel<__half><<<seq_len, 1, 0, stream>>>(
        static_cast<const __half*>(q),
        static_cast<const __half*>(raw_keys),
        static_cast<const __half*>(q_norm_weight),
        static_cast<const __half*>(k_norm_weight),
        static_cast<const float*>(cos_table),
        static_cast<const float*>(sin_table),
        static_cast<float*>(mask_out),
        seq_len, kv_len, n_heads, head_dim, rotary_dim,
        compress_ratio, block_topk, score_scale, mask_min, eps);
  } else if (dtype == 2) {
    qwen4_qsa_indexer_mask_kernel<float><<<seq_len, 1, 0, stream>>>(
        static_cast<const float*>(q),
        static_cast<const float*>(raw_keys),
        static_cast<const float*>(q_norm_weight),
        static_cast<const float*>(k_norm_weight),
        static_cast<const float*>(cos_table),
        static_cast<const float*>(sin_table),
        static_cast<float*>(mask_out),
        seq_len, kv_len, n_heads, head_dim, rotary_dim,
        compress_ratio, block_topk, score_scale, mask_min, eps);
  } else {
    qwen4_qsa_indexer_mask_kernel<__nv_bfloat16><<<seq_len, 1, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(raw_keys),
        static_cast<const __nv_bfloat16*>(q_norm_weight),
        static_cast<const __nv_bfloat16*>(k_norm_weight),
        static_cast<const float*>(cos_table),
        static_cast<const float*>(sin_table),
        static_cast<float*>(mask_out),
        seq_len, kv_len, n_heads, head_dim, rotary_dim,
        compress_ratio, block_topk, score_scale, mask_min, eps);
  }
  return static_cast<int>(cudaGetLastError());
}

// Fixed-capacity decode scorer used by eager execution and CUDA graphs. The
// page-table width fixes the launch shape; the device position masks groups
// beyond the live context without shape-dependent host metadata.
constexpr int kQsaDecodeMaxGrid = 2048;

// Each warp processes a group, retaining the four original 32-lane
// reductions per head and their summation order. Load the query once
// and reuse each key component across all four heads.
template <typename T>
__global__ void qsa_scores_4x128(const T *q, const T *cache, const int *tables, const int64_t *positions,
                                 float *scores, int capacity, int seq, int pages, int groups_per_page,
                                 int ratio, float scale) {
  const int row = blockIdx.y, lane = threadIdx.x % 32;
  const int n = min(capacity, int((positions[row] + 1) / ratio));
  int group = blockIdx.x * 4 + threadIdx.x / 32;
  if (group >= n)
    return;
  float query[4][4];
#pragma unroll
  for (int h = 0; h < 4; h++) {
#pragma unroll
    for (int j = 0; j < 4; j++)
      query[h][j] = qsa_to_f32(q[row * 512 + h * 128 + j * 32 + lane]);
  }
  for (; group < n; group += gridDim.x * 4) {
    int physical = tables[int64_t(seq + row) * pages + group / groups_per_page];
    if (physical < 0) {
      if (!lane)
        scores[int64_t(row) * capacity + group] = -FLT_MAX;
      continue;
    }
    auto key = cache + (int64_t(physical) * groups_per_page + group % groups_per_page) * 128;
    float k[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
      k[j] = qsa_to_f32(key[j * 32 + lane]);
    // Reduce four independent head sums together. After exchanging
    // opposite half-warps, each quarter-warp owns a different head.
    float dot = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float p[4];
      #pragma unroll
      for (int h = 0; h < 4; ++h)
        p[h] = k[j] * query[h][j];
      #pragma unroll
      for (int step = 2; step; step /= 2) {
        const bool upper = lane & (8 * step);
        #pragma unroll
        for (int h = 0; h < step; ++h) {
          const float keep = upper ? p[h + step] : p[h];
          const float send = upper ? p[h] : p[h + step];
          p[h] = keep + __shfl_xor_sync(0xffffffff, send, 8 * step);
        }
      }
      #pragma unroll
      for (int m = 4; m; m /= 2)
        p[0] += __shfl_down_sync(0xffffffff, p[0], m);
      dot += p[0];
    }
    float score = 0.f;
    #pragma unroll
    for (int h = 0; h < 4; ++h)
      score += __shfl_sync(0xffffffff, relu(dot), 8 * h);
    if (!lane)
      scores[int64_t(row) * capacity + group] = score * scale;
  }
}

template <typename T>
__global__ void qwen4_qsa_decode_scores_kernel(
    const T* __restrict__ q,
    const T* __restrict__ cache,
    const int32_t* __restrict__ block_tables,
    const int64_t* __restrict__ positions,
    float* __restrict__ scores,
    int group_capacity,
    int sequence_index,
    int max_pages,
    int page_size,
    int compress_ratio,
    int n_heads,
    int head_dim,
    float score_scale) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row = blockIdx.y;
  q += (int64_t)row * n_heads * head_dim;
  scores += (int64_t)row * group_capacity;
  sequence_index += row;
  const int pos = static_cast<int>(positions[row]);
  const int visible_groups = pos < 0 ? 0 : (pos + 1) / compress_ratio;
  const int groups_per_page = page_size / compress_ratio;
  __shared__ float warp_sums[4 * 4];
  const int group_limit = min(group_capacity, visible_groups);
  for (int group = blockIdx.x; group < group_limit; group += gridDim.x) {
    const int token_pos = group * compress_ratio;
    const int page = token_pos / page_size;
    int physical = -1;
    if (page < max_pages)
      physical = block_tables[(int64_t)sequence_index * max_pages + page];
    if (physical < 0) {
      if (tid == 0) scores[group] = -FLT_MAX;
      continue;
    }

    const int within_page = (token_pos % page_size) / compress_ratio;
    const int64_t key_base =
        ((int64_t)physical * groups_per_page + within_page) * head_dim;
    for (int head = 0; head < n_heads; ++head) {
      float dot = 0.0f;
      for (int dim = tid; dim < head_dim; dim += blockDim.x) {
        const float qv = qsa_to_f32(q[(int64_t)head * head_dim + dim]);
        const float kv = qsa_to_f32(cache[key_base + dim]);
        dot += qv * kv;
      }
      for (int mask = 16; mask > 0; mask >>= 1)
        dot += __shfl_down_sync(0xffffffff, dot, mask);
      if (lane == 0) warp_sums[head * 4 + warp] = dot;
    }
    __syncthreads();
    if (tid == 0) {
      float score = 0.0f;
      for (int head = 0; head < n_heads; ++head) {
        float dot = 0.0f;
        for (int w = 0; w < 4; ++w) dot += warp_sums[head * 4 + w];
        score += relu(dot);
      }
      scores[group] = score * score_scale;
    }
    // Thread 0 is still consuming warp_sums after the preceding barrier.
    // Do not let other warps overwrite that shared buffer for the next group.
    __syncthreads();
  }
}

extern "C" int qwen4_qsa_decode_scores(
    const void* query,
    const void* cache,
    const int32_t* block_tables,
    const int64_t* positions,
    float* scores,
    int rows,
    int group_capacity,
    int sequence_index,
    int max_pages,
    int page_size,
    int compress_ratio,
    int n_heads,
    int head_dim,
    int dtype,
    float score_scale,
    int64_t stream_) {
  if (rows <= 0 || rows > 65535 || group_capacity <= 0 || sequence_index < 0 || max_pages <= 0 || page_size <= 0 ||
      compress_ratio <= 0 || page_size % compress_ratio != 0 ||
      n_heads <= 0 || n_heads > 4 || head_dim <= 0 || head_dim > 128)
    return (int)cudaErrorInvalidValue;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  // Bound empty CTAs on short contexts. The grid-stride loop covers
  // longer contexts without reading positions back to the host.
  const dim3 grid_size(min(group_capacity, max(128, kQsaDecodeMaxGrid / rows)), rows);
  if (n_heads == 4 && head_dim == 128) {
    auto launch = [&](auto value) {
      using T = decltype(value);
      qsa_scores_4x128<<<grid_size, 128, 0, stream>>>(
          static_cast<const T*>(query), static_cast<const T*>(cache), block_tables, positions,
          scores, group_capacity, sequence_index, max_pages, page_size / compress_ratio,
          compress_ratio, score_scale);
    };
    if (dtype == 0) launch(__nv_bfloat16{});
    else if (dtype == 1) launch(__half{});
    else if (dtype == 2) launch(0.f);
    else return (int)cudaErrorInvalidValue;
    return cudaGetLastError();
  }
  if (dtype == 0) {
    qwen4_qsa_decode_scores_kernel<__nv_bfloat16><<<grid_size, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(query),
        static_cast<const __nv_bfloat16*>(cache), block_tables, positions,
        scores, group_capacity, sequence_index, max_pages, page_size,
        compress_ratio, n_heads, head_dim, score_scale);
  } else if (dtype == 1) {
    qwen4_qsa_decode_scores_kernel<__half><<<grid_size, 128, 0, stream>>>(
        static_cast<const __half*>(query), static_cast<const __half*>(cache),
        block_tables, positions, scores, group_capacity, sequence_index,
        max_pages, page_size, compress_ratio, n_heads, head_dim, score_scale);
  } else if (dtype == 2) {
    qwen4_qsa_decode_scores_kernel<float><<<grid_size, 128, 0, stream>>>(
        static_cast<const float*>(query), static_cast<const float*>(cache),
        block_tables, positions, scores, group_capacity, sequence_index,
        max_pages, page_size, compress_ratio, n_heads, head_dim, score_scale);
  } else {
    return (int)cudaErrorInvalidValue;
  }
  return static_cast<int>(cudaGetLastError());
}

// Keep the incomplete compressed-index group in a fixed per-slot accumulator.
// This lets a captured decode graph update it every token without concatenating
// a different-sized pending tensor on each replay.
template <typename T>
__global__ void qwen4_qsa_update_pending_kernel(
    const T* __restrict__ raw_keys,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ slots,
    float* __restrict__ accum,
    T* __restrict__ pooled,
    int64_t* __restrict__ group_positions,
    int batch,
    int max_slots,
    int head_dim,
    int compress_ratio) {
  const int row = blockIdx.x;
  const int dim = threadIdx.x;
  if (row >= batch) return;
  const int64_t pos = positions[row];
  const int64_t slot = slots[row];
  const bool valid_slot = slot >= 0 && slot < max_slots;
  const bool complete = pos >= 0 && ((pos + 1) % compress_ratio == 0);
  if (dim == 0) {
    const int64_t group_start = pos + 1 - compress_ratio;
    group_positions[row] = group_start > 0 ? group_start : 0;
  }
  if (dim >= head_dim) return;
  const int64_t output_idx = (int64_t)row * head_dim + dim;
  if (!valid_slot || pos < 0) {
    qsa_store(pooled, output_idx, 0.0f);
    return;
  }
  const int64_t accum_idx = slot * head_dim + dim;
  const float value = qsa_load(raw_keys, output_idx);
  if (pos % compress_ratio == 0)
    accum[accum_idx] = value;
  else
    accum[accum_idx] += value;
  qsa_store(pooled, output_idx,
            complete ? accum[accum_idx] / (float)compress_ratio : 0.0f);
}

__device__ __forceinline__ int qsa_find_sequence(
    const int32_t* cu_seqlens_q, int num_sequences, int row) {
  int lo = 0;
  int hi = num_sequences;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (cu_seqlens_q[mid + 1] <= row)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

// Prefill counterpart to update_decode_pending. Every token row is handled
// from device positions and cu_seqlens; group boundaries can cross chunk
// boundaries, so the slot accumulator contributes to the first group only.
template <typename T>
__global__ void qwen4_qsa_pool_prefill_kernel(
    const T* __restrict__ raw_keys,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ cu_seqlens_q,
    const int64_t* __restrict__ slots,
    const float* __restrict__ accum,
    T* __restrict__ pooled,
    int64_t* __restrict__ group_positions,
    int total_rows,
    int num_sequences,
    int max_slots,
    int head_dim,
    int compress_ratio) {
  const int row = blockIdx.x;
  const int dim = threadIdx.x;
  if (row >= total_rows) return;
  const int seq = qsa_find_sequence(cu_seqlens_q, num_sequences, row);
  if (seq >= num_sequences) return;
  const int seq_start = cu_seqlens_q[seq];
  const int64_t pos = positions[row];
  const int64_t group_start = pos + 1 - compress_ratio;
  if (dim == 0)
    group_positions[row] = group_start > 0 ? group_start : 0;
  if (dim >= head_dim) return;

  const int64_t output_idx = (int64_t)row * head_dim + dim;
  const int64_t slot = slots[seq];
  if (pos < 0 || slot < 0 || slot >= max_slots ||
      ((pos + 1) % compress_ratio) != 0) {
    qsa_store(pooled, output_idx, 0.0f);
    return;
  }

  const int64_t chunk_start_pos = positions[seq_start];
  const bool crosses_chunk = group_start < chunk_start_pos;
  const int first_row = crosses_chunk
      ? seq_start
      : seq_start + (int)(group_start - chunk_start_pos);
  float sum = crosses_chunk ? accum[slot * head_dim + dim] : 0.0f;
  for (int source_row = first_row; source_row <= row; ++source_row)
    sum += qsa_load(raw_keys, (int64_t)source_row * head_dim + dim);
  qsa_store(pooled, output_idx, sum / (float)compress_ratio);
}

// For packed projections keys points at the first key, after the query heads.
template <typename T>
__device__ __forceinline__ float qsa_key(const T* keys, int row, int d,
                                         int stride, int kv_heads, int dim) {
  const T* p = keys + (int64_t)row * stride + d;
  if (kv_heads == 1) return qsa_load(p, 0);
  float sum = 0.f;
  for (int h = 0; h < kv_heads; ++h) sum += qsa_load(p, h * dim);
  return sum / kv_heads;
}

template <typename T>
__global__ void qwen4_qsa_update_prefill_accum_kernel(
    const T* __restrict__ raw_keys,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ cu_seqlens_q,
    const int64_t* __restrict__ slots,
    float* __restrict__ accum,
    int num_sequences,
    int max_slots,
    int head_dim,
    int compress_ratio, int stride = 0, int kv_heads = 1, float* history = nullptr) {
  const int seq = blockIdx.x;
  const int dim = threadIdx.x;
  if (seq >= num_sequences || dim >= head_dim) return;
  const int start = cu_seqlens_q[seq];
  const int end = cu_seqlens_q[seq + 1];
  if (start >= end) return;
  const int64_t slot = slots[seq];
  if (slot < 0 || slot >= max_slots) return;

  const int64_t start_pos = positions[start];
  // Each sequence gets one initial sum followed by one sum per proposal.
  // Its segment begins at cu[seq] + seq, including previous initial sums.
  if (history) {
    float running = start_pos % compress_ratio ? accum[slot * head_dim + dim] : 0.f;
    history[((int64_t)start + seq) * head_dim + dim] = running;
    for (int row = start; row < end; ++row) {
      running += qsa_key(raw_keys, row, dim, stride, kv_heads, head_dim);
      if ((positions[row] + 1) % compress_ratio == 0) running = 0.f;
      history[((int64_t)row + seq + 1) * head_dim + dim] = running;
    }
    accum[slot * head_dim + dim] = running;
    return;
  }
  const int64_t end_pos = positions[end - 1];
  const int64_t remainder = (end_pos + 1) % compress_ratio;
  const int64_t completed_groups = (end_pos + 1) / compress_ratio -
                                   start_pos / compress_ratio;
  float sum = 0.0f;
  int tail_start = end;
  if (remainder > 0) {
    if (completed_groups == 0) {
      tail_start = start;
      if (start_pos % compress_ratio != 0)
        sum = accum[slot * head_dim + dim];
    } else {
      tail_start = end - (int)remainder;
    }
    for (int row = tail_start; row < end; ++row)
      sum += qsa_key(raw_keys, row, dim, stride ? stride : head_dim, kv_heads, head_dim);
  }
  accum[slot * head_dim + dim] = sum;
}

extern "C" int qwen4_qsa_update_decode_pending(
    const void* raw_keys,
    const int64_t* positions,
    const int64_t* slots,
    float* accum,
    void* pooled,
    int64_t* group_positions,
    int batch,
    int max_slots,
    int head_dim,
    int compress_ratio,
    int dtype,
    int64_t stream_) {
  if (batch <= 0 || max_slots <= 0 || head_dim <= 0 || head_dim > 128 ||
      compress_ratio <= 0)
    return (int)cudaErrorInvalidValue;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  if (dtype == 0) {
    qwen4_qsa_update_pending_kernel<__nv_bfloat16>
        <<<batch, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(raw_keys), positions, slots,
            accum, static_cast<__nv_bfloat16*>(pooled), group_positions,
            batch, max_slots, head_dim, compress_ratio);
  } else if (dtype == 1) {
    qwen4_qsa_update_pending_kernel<__half><<<batch, 128, 0, stream>>>(
        static_cast<const __half*>(raw_keys), positions, slots, accum,
        static_cast<__half*>(pooled), group_positions, batch, max_slots,
        head_dim, compress_ratio);
  } else if (dtype == 2) {
    qwen4_qsa_update_pending_kernel<float><<<batch, 128, 0, stream>>>(
        static_cast<const float*>(raw_keys), positions, slots, accum,
        static_cast<float*>(pooled), group_positions, batch, max_slots,
        head_dim, compress_ratio);
  } else {
    return (int)cudaErrorInvalidValue;
  }
  return static_cast<int>(cudaGetLastError());
}

template <typename T>
__global__ void qwen4_qsa_store_groups_paged_kernel(
    const T* __restrict__ groups,
    T* __restrict__ cache,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ block_tables,
    int batch,
    int max_pages,
    int page_size,
    int compress_ratio,
    int head_dim) {
  const int row = blockIdx.x;
  const int dim = threadIdx.x;
  if (row >= batch || dim >= head_dim) return;
  const int64_t pos = positions[row];
  if (pos < 0 || ((pos + 1) % compress_ratio) != 0) return;
  const int64_t group_start = pos + 1 - compress_ratio;
  const int page = (int)(group_start / page_size);
  if (page < 0 || page >= max_pages) return;
  const int physical = block_tables[(int64_t)row * max_pages + page];
  if (physical < 0) return;
  const int groups_per_page = page_size / compress_ratio;
  const int within_page = (int)((group_start % page_size) / compress_ratio);
  const int64_t destination =
      ((int64_t)physical * groups_per_page + within_page) * head_dim + dim;
  cache[destination] = groups[(int64_t)row * head_dim + dim];
}

extern "C" int qwen4_qsa_store_groups_paged(
    const void* groups,
    void* cache,
    const int64_t* positions,
    const int32_t* block_tables,
    int batch,
    int max_pages,
    int page_size,
    int compress_ratio,
    int head_dim,
    int dtype,
    int64_t stream_) {
  if (batch <= 0 || max_pages <= 0 || page_size <= 0 || compress_ratio <= 0 ||
      page_size % compress_ratio != 0 || head_dim <= 0 || head_dim > 128)
    return (int)cudaErrorInvalidValue;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  if (dtype == 0) {
    qwen4_qsa_store_groups_paged_kernel<__nv_bfloat16>
        <<<batch, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(groups),
            static_cast<__nv_bfloat16*>(cache), positions, block_tables,
            batch, max_pages, page_size, compress_ratio, head_dim);
  } else if (dtype == 1) {
    qwen4_qsa_store_groups_paged_kernel<__half><<<batch, 128, 0, stream>>>(
        static_cast<const __half*>(groups), static_cast<__half*>(cache),
        positions, block_tables, batch, max_pages, page_size,
        compress_ratio, head_dim);
  } else if (dtype == 2) {
    qwen4_qsa_store_groups_paged_kernel<float><<<batch, 128, 0, stream>>>(
        static_cast<const float*>(groups), static_cast<float*>(cache),
        positions, block_tables, batch, max_pages, page_size,
        compress_ratio, head_dim);
  } else {
    return (int)cudaErrorInvalidValue;
  }
  return static_cast<int>(cudaGetLastError());
}

template <typename T>
__global__ void qwen4_qsa_store_groups_prefill_paged_kernel(
    const T* __restrict__ groups,
    T* __restrict__ cache,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ block_tables,
    int total_rows,
    int num_sequences,
    int max_pages,
    int page_size,
    int compress_ratio,
    int head_dim) {
  const int row = blockIdx.x;
  const int dim = threadIdx.x;
  if (row >= total_rows || dim >= head_dim) return;
  const int64_t pos = positions[row];
  if (pos < 0 || ((pos + 1) % compress_ratio) != 0) return;
  const int seq = qsa_find_sequence(cu_seqlens_q, num_sequences, row);
  if (seq >= num_sequences) return;
  const int64_t group_start = pos + 1 - compress_ratio;
  const int page = (int)(group_start / page_size);
  if (page < 0 || page >= max_pages) return;
  const int physical = block_tables[(int64_t)seq * max_pages + page];
  if (physical < 0) return;
  const int groups_per_page = page_size / compress_ratio;
  const int within_page = (int)((group_start % page_size) / compress_ratio);
  const int64_t destination =
      ((int64_t)physical * groups_per_page + within_page) * head_dim + dim;
  cache[destination] = groups[(int64_t)row * head_dim + dim];
}

extern "C" int qwen4_qsa_update_prefill_pending(
    const void* raw_keys,
    const int64_t* positions,
    const int32_t* cu_seqlens_q,
    const int64_t* slots,
    float* accum,
    void* pooled,
    int64_t* group_positions,
    int total_rows,
    int num_sequences,
    int max_slots,
    int head_dim,
    int compress_ratio,
    int dtype,
    int64_t stream_) {
  if (total_rows <= 0 || num_sequences <= 0 || max_slots <= 0 ||
      head_dim <= 0 || head_dim > 128 || compress_ratio <= 0)
    return (int)cudaErrorInvalidValue;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  if (dtype == 0) {
    qwen4_qsa_pool_prefill_kernel<__nv_bfloat16><<<total_rows, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(raw_keys), positions, cu_seqlens_q,
        slots, accum, static_cast<__nv_bfloat16*>(pooled), group_positions,
        total_rows, num_sequences, max_slots, head_dim, compress_ratio);
    qwen4_qsa_update_prefill_accum_kernel<__nv_bfloat16>
        <<<num_sequences, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(raw_keys), positions,
            cu_seqlens_q, slots, accum, num_sequences, max_slots, head_dim,
            compress_ratio);
  } else if (dtype == 1) {
    qwen4_qsa_pool_prefill_kernel<__half><<<total_rows, 128, 0, stream>>>(
        static_cast<const __half*>(raw_keys), positions, cu_seqlens_q, slots,
        accum, static_cast<__half*>(pooled), group_positions, total_rows,
        num_sequences, max_slots, head_dim, compress_ratio);
    qwen4_qsa_update_prefill_accum_kernel<__half><<<num_sequences, 128, 0, stream>>>(
        static_cast<const __half*>(raw_keys), positions, cu_seqlens_q, slots,
        accum, num_sequences, max_slots, head_dim, compress_ratio);
  } else if (dtype == 2) {
    qwen4_qsa_pool_prefill_kernel<float><<<total_rows, 128, 0, stream>>>(
        static_cast<const float*>(raw_keys), positions, cu_seqlens_q, slots,
        accum, static_cast<float*>(pooled), group_positions, total_rows,
        num_sequences, max_slots, head_dim, compress_ratio);
    qwen4_qsa_update_prefill_accum_kernel<float><<<num_sequences, 128, 0, stream>>>(
        static_cast<const float*>(raw_keys), positions, cu_seqlens_q, slots,
        accum, num_sequences, max_slots, head_dim, compress_ratio);
  } else {
    return (int)cudaErrorInvalidValue;
  }
  return static_cast<int>(cudaGetLastError());
}

extern "C" int qwen4_qsa_store_groups_prefill_paged(
    const void* groups,
    void* cache,
    const int64_t* positions,
    const int32_t* cu_seqlens_q,
    const int32_t* block_tables,
    int total_rows,
    int num_sequences,
    int max_pages,
    int page_size,
    int compress_ratio,
    int head_dim,
    int dtype,
    int64_t stream_) {
  if (total_rows <= 0 || num_sequences <= 0 || max_pages <= 0 || page_size <= 0 ||
      compress_ratio <= 0 || page_size % compress_ratio != 0 ||
      head_dim <= 0 || head_dim > 128)
    return (int)cudaErrorInvalidValue;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  if (dtype == 0) {
    qwen4_qsa_store_groups_prefill_paged_kernel<__nv_bfloat16>
        <<<total_rows, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(groups),
            static_cast<__nv_bfloat16*>(cache), positions, cu_seqlens_q,
            block_tables, total_rows, num_sequences, max_pages, page_size,
            compress_ratio, head_dim);
  } else if (dtype == 1) {
    qwen4_qsa_store_groups_prefill_paged_kernel<__half>
        <<<total_rows, 128, 0, stream>>>(
            static_cast<const __half*>(groups), static_cast<__half*>(cache),
            positions, cu_seqlens_q, block_tables, total_rows, num_sequences,
            max_pages, page_size, compress_ratio, head_dim);
  } else if (dtype == 2) {
    qwen4_qsa_store_groups_prefill_paged_kernel<float>
        <<<total_rows, 128, 0, stream>>>(
            static_cast<const float*>(groups), static_cast<float*>(cache),
            positions, cu_seqlens_q, block_tables, total_rows, num_sequences,
            max_pages, page_size, compress_ratio, head_dim);
  } else {
    return (int)cudaErrorInvalidValue;
  }
  return static_cast<int>(cudaGetLastError());
}

// One warp per head. Query warps read the projection directly. The key warp
// pools a complete group before RMSNorm and rotates at the group's first token.
// Prefill reads the previous tail here and updates it in a second launch, so
// blocks spanning a chunk boundary never race with writes to their slot.
template <typename T, typename R>
__global__ void qsa_prepare_packed_kernel(
    const T* packed, const void* q_weight, const void* k_weight,
    const R* cos, const R* sin, const int64_t* positions, const int32_t* cu,
    const int64_t* slots, float* accum, R* queries, R* groups,
    int sequences, int max_slots, int heads, int kv_heads, int dim,
    int ratio, int rotary_dim, int max_pos, float eps, bool interleaved,
    bool norm_f32) {
  const int row = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
  const bool key = head == heads;
  const int stride = (heads + kv_heads) * dim;
  const T* keys = packed + heads * dim;
  const void* weight = key ? k_weight : q_weight;
  R* out = key ? groups + (int64_t)row * dim
               : queries + ((int64_t)row * heads + head) * dim;
  const int64_t pos = positions[row];
  int64_t rope_pos = pos;
  int first = row;
  bool carry = false;
  float* state = nullptr;
  bool valid = pos >= 0 && pos < max_pos;
  if (key && valid) {
    const int seq = cu ? qsa_find_sequence(cu, sequences, row) : row;
    const int64_t slot = seq < sequences ? slots[seq] : -1;
    valid = slot >= 0 && slot < max_slots;
    if (valid) {
      state = accum + slot * dim;
      rope_pos = pos + 1 - ratio;
      if (cu) {
        const int start = cu[seq];
        carry = rope_pos < positions[start];
        first = carry ? start : row + 1 - ratio;
        valid = (pos + 1) % ratio == 0 && first >= start;
      } else {
        carry = pos % ratio != 0;
      }
    }
  }
  if (!valid) {
    for (int d = lane; d < dim; d += 32) qsa_store(out, d, 0.f);
    return;
  }

  float x[4], sum_sq = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane + i * 32;
    if (d >= dim) break;
    float v;
    if (!key) {
      v = qsa_load(packed, (int64_t)row * stride + head * dim + d);
    } else {
      float sum = carry ? state[d] : 0.f;
      for (int r = first; r <= row; ++r)
        sum += qsa_key(keys, r, d, stride, kv_heads, dim);
      if (!cu) state[d] = sum;
      v = sum / ratio;
    }
    // Preserve the rounding of the original projection-precision RMSNorm
    // even when the shared rotary tables and index cache are F32.
    x[i] = norm_f32 ? v : qsa_to_f32(static_cast<T>(v));
    sum_sq = fmaf(x[i], x[i], sum_sq);
  }
  if (key && !cu && (pos + 1) % ratio != 0) {
    for (int d = lane; d < dim; d += 32) qsa_store(out, d, 0.f);
    return;
  }
  for (int mask = 16; mask; mask >>= 1)
    sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, mask);
  const float scale = rsqrtf(sum_sq / dim + eps);
  __shared__ float normed[128];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane + i * 32;
    if (d >= dim) break;
    const float w = norm_f32 ? static_cast<const float*>(weight)[d]
                             : qsa_load(static_cast<const T*>(weight), d);
    const float v = x[i] * scale * w;
    normed[d] = norm_f32 ? v : qsa_to_f32(static_cast<T>(v));
  }
  __syncwarp();
  const int half_dim = rotary_dim / 2;
  for (int i = lane; i < half_dim; i += 32) {
    const int a = interleaved ? 2 * i : i;
    const int b = interleaved ? a + 1 : a + half_dim;
    const int64_t idx = rope_pos * half_dim + i;
    const float c = qsa_load(cos, idx), s = qsa_load(sin, idx);
    qsa_store(out, a, normed[a] * c - normed[b] * s);
    qsa_store(out, b, normed[b] * c + normed[a] * s);
  }
  for (int d = lane + rotary_dim; d < dim; d += 32)
    qsa_store(out, d, normed[d]);
}

extern "C" int qwen4_qsa_prepare_packed(
    const void* packed, const void* q_weight, const void* k_weight,
    const void* cos, const void* sin, const int64_t* positions, const int32_t* cu,
    const int64_t* slots, float* accum, void* queries, void* groups, float* history,
    int rows, int sequences, int max_slots, int heads, int kv_heads, int dim,
    int ratio, int rotary_dim, int max_pos, float eps, int interleaved,
    int input_dtype, int norm_dtype, int rope_dtype, int64_t stream_) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
  auto launch = [&](auto input, auto table) {
    using T = decltype(input);
    using R = decltype(table);
    const T* x = static_cast<const T*>(packed);
    qsa_prepare_packed_kernel<T, R><<<dim3(rows, heads + 1), 32, 0, stream>>>(
        x, q_weight, k_weight, static_cast<const R*>(cos), static_cast<const R*>(sin),
        positions, cu, slots, accum, static_cast<R*>(queries), static_cast<R*>(groups),
        sequences, max_slots, heads, kv_heads, dim, ratio, rotary_dim, max_pos, eps,
        interleaved != 0, norm_dtype == 2);
    if (cu) {
      qwen4_qsa_update_prefill_accum_kernel<T><<<sequences, 128, 0, stream>>>(
          x + heads * dim, positions, cu, slots, accum, sequences, max_slots, dim,
          ratio, (heads + kv_heads) * dim, kv_heads, history);
    }
  };
  if (input_dtype == 1 && rope_dtype == 2) launch(__half{}, float{});
  else if (input_dtype == 1 && rope_dtype == 1) launch(__half{}, __half{});
  else if (input_dtype == 2 && rope_dtype == 2) launch(float{}, float{});
#ifndef NO_BF16_KERNEL
  else if (input_dtype == 0 && rope_dtype == 2) launch(__nv_bfloat16{}, float{});
  else if (input_dtype == 0 && rope_dtype == 0) launch(__nv_bfloat16{}, __nv_bfloat16{});
#endif
  else return (int)cudaErrorInvalidValue;
  return static_cast<int>(cudaGetLastError());
}

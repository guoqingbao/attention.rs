#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>

namespace {

struct DsFp4QuantScratchSlot {
  __nv_bfloat16 *rotated = nullptr;
  size_t rotated_elems = 0;
};

struct DsFp4QuantScratch {
  DsFp4QuantScratchSlot eager;
  DsFp4QuantScratchSlot decode_graph;
  std::mutex mutex;
};

constexpr int kDsMaxDevices = 16;
DsFp4QuantScratch g_ds_fp4_quant_scratch[kDsMaxDevices];

DsFp4QuantScratchSlot &ds_fp4_active_slot(DsFp4QuantScratch &scratch) {
  return scratch.decode_graph;
}

// Grow-only scratch on `stream`. Never malloc/free while stream is capturing.
cudaError_t ds_ensure_bf16_scratch(
    DsFp4QuantScratchSlot &slot, size_t required, cudaStream_t stream) {
  if (slot.rotated_elems >= required) return cudaSuccess;
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  cudaError_t cap_err = cudaStreamIsCapturing(stream, &capture_status);
  if (cap_err == cudaSuccess &&
      capture_status == cudaStreamCaptureStatusActive) {
    return cudaErrorNotSupported;
  }
  if (slot.rotated != nullptr) {
    cudaError_t err = cudaFreeAsync(slot.rotated, stream);
    if (err != cudaSuccess) return err;
    slot.rotated = nullptr;
    slot.rotated_elems = 0;
  }
  cudaError_t err = cudaMallocAsync(
      reinterpret_cast<void **>(&slot.rotated),
      required * sizeof(__nv_bfloat16), stream);
  if (err != cudaSuccess) return err;
  slot.rotated_elems = required;
  return cudaSuccess;
}

}  // namespace

// A warp owns a 128-element transform. Preserve the butterfly order and
// round once before FP4 quantization, including for exact midpoint ties.
__global__ void ds_hadamard_rotate_bf16_kernel(
    const __nv_bfloat16 *__restrict__ x,
    __nv_bfloat16 *__restrict__ out, int row_groups) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (row >= row_groups) return;
  const int lane = threadIdx.x % 32;
  const size_t base = size_t(row) * 128 + lane;
  float v[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float val = __bfloat162float(x[base + 32 * i]) * rsqrtf(128.0f);
    #pragma unroll
    for (int stride = 1; stride < 32; stride *= 2) {
      float other = __shfl_xor_sync(0xffffffff, val, stride);
      val = (lane & stride) ? other - val : val + other;
    }
    v[i] = val;
  }
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    float a = v[2 * i], b = v[2 * i + 1];
    v[2 * i] = a + b;
    v[2 * i + 1] = a - b;
  }
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    out[base + 32 * i] = __float2bfloat16(v[i] + v[i + 2]);
    out[base + 32 * (i + 2)] = __float2bfloat16(v[i] - v[i + 2]);
  }
}

static __device__ __forceinline__ float ds_fp4_e2m1_to_float(uint8_t code) {
  constexpr float values[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  float value = values[code & 0x7];
  return (code & 0x8) != 0 ? -value : value;
}

static __device__ __forceinline__ uint8_t ds_float_to_fp4_e2m1(float value) {
  float abs_value = fabsf(value);
  uint8_t sign = value < 0.0f ? 0x8 : 0x0;
  uint8_t code;
  // Match the official nearest-level loop: exact midpoints select the higher
  // magnitude because a later candidate with equal distance replaces the
  // earlier one. These ties are common after BF16 Hadamard rotation.
  if (abs_value < 0.25f) {
    code = 0;
  } else if (abs_value < 0.75f) {
    code = 1;
  } else if (abs_value < 1.25f) {
    code = 2;
  } else if (abs_value < 1.75f) {
    code = 3;
  } else if (abs_value < 2.5f) {
    code = 4;
  } else if (abs_value < 3.5f) {
    code = 5;
  } else if (abs_value < 5.0f) {
    code = 6;
  } else {
    code = 7;
  }
  return sign | code;
}

static __device__ __forceinline__ float ds_fast_round_scale(float amax) {
  constexpr float fp4_max_inv = 1.0f / 6.0f;
  constexpr float min_amax = 6.0f * 0x1p-126f;
  float value = fmaxf(amax, min_amax) * fp4_max_inv;
  uint32_t bits = __float_as_uint(value);
  int exponent = static_cast<int>((bits >> 23) & 0xff) - 127;
  if ((bits & ((1u << 23) - 1)) != 0) ++exponent;
  return __uint_as_float(static_cast<uint32_t>(exponent + 127) << 23);
}

__global__ void ds_fp4_quant_dequant_bf16_kernel(
    const __nv_bfloat16 *__restrict__ x,
    __nv_bfloat16 *__restrict__ out,
    int rows,
    int groups,
    int dim) {
  constexpr int quant_group = 32;
  int block = blockIdx.x * blockDim.x + threadIdx.x;
  int blocks_per_group = dim / quant_group;
  int total = rows * groups * blocks_per_group;
  if (block >= total) return;

  int group_block = block % blocks_per_group;
  int row_group = block / blocks_per_group;
  int base = row_group * dim + group_block * quant_group;
  float values[quant_group];
  float amax = 0.0f;
  for (int idx = 0; idx < quant_group; ++idx) {
    values[idx] = __bfloat162float(x[base + idx]);
    amax = fmaxf(amax, fabsf(values[idx]));
  }
  float scale = ds_fast_round_scale(amax);
  for (int idx = 0; idx < quant_group; ++idx) {
    float scaled = fminf(fmaxf(values[idx] / scale, -6.0f), 6.0f);
    uint8_t code = ds_float_to_fp4_e2m1(scaled);
    out[base + idx] = __float2bfloat16(ds_fp4_e2m1_to_float(code) * scale);
  }
}

__global__ void ds_indexer_scores_prefill_kernel(
    const __nv_bfloat16 *__restrict__ q,
    const __nv_bfloat16 *__restrict__ kv,
    const __nv_bfloat16 *__restrict__ weights,
    float *__restrict__ scores,
    int seq_len,
    int local_heads,
    int head_dim,
    int compressed_len,
    float score_scale) {
  int token = blockIdx.x;
  int compressed = blockIdx.y;
  int tid = threadIdx.x;
  if (token >= seq_len || compressed >= compressed_len) return;

  extern __shared__ float scratch[];
  float acc = 0.0f;
  for (int head = 0; head < local_heads; ++head) {
    float partial = 0.0f;
    for (int dim = tid; dim < head_dim; dim += blockDim.x) {
      float qv = __bfloat162float(
          q[token * local_heads * head_dim + head * head_dim + dim]);
      float kvv = __bfloat162float(kv[compressed * head_dim + dim]);
      partial += qv * kvv;
    }
    scratch[tid] = partial;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        scratch[tid] += scratch[tid + stride];
      }
      __syncthreads();
    }

    if (tid == 0) {
      float dot = scratch[0];
      float weight = __bfloat162float(weights[token * local_heads + head]);
      acc += fmaxf(dot, 0.0f) * weight;
    }
    __syncthreads();
  }

  if (tid == 0) {
    scores[token * compressed_len + compressed] = acc * score_scale;
  }
}

__global__ void ds_indexer_scores_prefill_serial_kernel(
    const __nv_bfloat16 *__restrict__ q,
    const __nv_bfloat16 *__restrict__ kv,
    const __nv_bfloat16 *__restrict__ weights,
    float *__restrict__ scores,
    int seq_len,
    int local_heads,
    int head_dim,
    int compressed_len,
    float score_scale) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = seq_len * compressed_len;
  if (idx >= total) return;

  int token = idx / compressed_len;
  int compressed = idx - token * compressed_len;
  float acc = 0.0f;
  for (int head = 0; head < local_heads; ++head) {
    float dot = 0.0f;
    int q_base = token * local_heads * head_dim + head * head_dim;
    int kv_base = compressed * head_dim;
    for (int dim = 0; dim < head_dim; ++dim) {
      float qv = __bfloat162float(q[q_base + dim]);
      float kvv = __bfloat162float(kv[kv_base + dim]);
      dot += qv * kvv;
    }
    float weight = __bfloat162float(weights[token * local_heads + head]);
    acc += fmaxf(dot, 0.0f) * weight;
  }

  scores[token * compressed_len + compressed] = acc * score_scale;
}

__global__ void ds_indexer_scores_epilogue_kernel(
    const float *__restrict__ dots,
    const __nv_bfloat16 *__restrict__ weights,
    float *__restrict__ scores,
    int seq_len,
    int local_heads,
    int compressed_len,
    float score_scale) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = seq_len * compressed_len;
  if (idx >= total) return;

  int token = idx / compressed_len;
  int compressed = idx - token * compressed_len;
  float acc = 0.0f;
  for (int head = 0; head < local_heads; ++head) {
    int dot_idx = (token * local_heads + head) * compressed_len + compressed;
    float dot = dots[dot_idx];
    float weight = __bfloat162float(weights[token * local_heads + head]);
    acc += fmaxf(dot, 0.0f) * weight;
  }
  scores[token * compressed_len + compressed] = acc * score_scale;
}

__global__ void ds_indexer_scores_decode_epilogue_kernel(
    const float *__restrict__ dots,
    const __nv_bfloat16 *__restrict__ weights,
    float *__restrict__ scores,
    int local_heads,
    int compressed_len,
    float score_scale) {
  int compressed = blockIdx.x * blockDim.x + threadIdx.x;
  if (compressed >= compressed_len) return;

  float acc = 0.0f;
  for (int head = 0; head < local_heads; ++head) {
    int dot_idx = head * compressed_len + compressed;
    float dot = dots[dot_idx];
    float weight = __bfloat162float(weights[head]);
    acc += fmaxf(dot, 0.0f) * weight;
  }
  scores[compressed] = acc * score_scale;
}

__global__ void ds_indexer_topk_prefill_kernel(
    const float *__restrict__ scores,
    int *__restrict__ topk_idxs,
    int seq_len,
    int compressed_len,
    int topk,
    int ratio,
    int offset) {
  int token = blockIdx.x;
  if (token >= seq_len) return;

  extern __shared__ float scratch[];
  float *select_scores = scratch;
  float *thread_scores = select_scores + compressed_len;
  int *thread_indices = reinterpret_cast<int *>(thread_scores + blockDim.x);
  int valid = (token + 1) / ratio;
  for (int idx = threadIdx.x; idx < compressed_len; idx += blockDim.x) {
    select_scores[idx] =
        idx < valid ? scores[token * compressed_len + idx] : -3.4028234663852886e38f;
  }
  __syncthreads();

  for (int route = 0; route < topk; ++route) {
    int best_idx = -1;
    float best_score = -3.4028234663852886e38f;
    for (int candidate = threadIdx.x; candidate < compressed_len; candidate += blockDim.x) {
      float score = select_scores[candidate];
      if (score > best_score) {
        best_score = score;
        best_idx = candidate;
      }
    }
    thread_scores[threadIdx.x] = best_score;
    thread_indices[threadIdx.x] = best_idx;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        float other_score = thread_scores[threadIdx.x + stride];
        int other_idx = thread_indices[threadIdx.x + stride];
        float current_score = thread_scores[threadIdx.x];
        int current_idx = thread_indices[threadIdx.x];
        if (other_score > current_score ||
            (other_score == current_score && other_idx >= 0 &&
             (current_idx < 0 || other_idx < current_idx))) {
          thread_scores[threadIdx.x] = other_score;
          thread_indices[threadIdx.x] = other_idx;
        }
      }
      __syncthreads();
    }

    if (threadIdx.x == 0) {
      int best_idx = thread_indices[0];
      float best_score = thread_scores[0];
      topk_idxs[token * topk + route] =
          best_idx >= 0 && best_score > -3.0e38f ? best_idx + offset : -1;
      if (best_idx >= 0) {
        select_scores[best_idx] = -3.4028234663852886e38f;
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ bool ds_indexer_topk_better(float lhs_score, int lhs_idx,
                                                            float rhs_score, int rhs_idx) {
  return lhs_score > rhs_score ||
         (lhs_score == rhs_score && lhs_idx >= 0 && (rhs_idx < 0 || lhs_idx < rhs_idx));
}

__global__ void ds_indexer_topk_prefill_bitonic_kernel(
    const float *__restrict__ scores,
    int *__restrict__ topk_idxs,
    int seq_len,
    int compressed_len,
    int topk,
    int ratio,
    int offset) {
  constexpr int sort_n = 4096;
  int token = blockIdx.x;
  if (token >= seq_len) return;

  extern __shared__ unsigned char smem[];
  float *sort_scores = reinterpret_cast<float *>(smem);
  int *sort_indices = reinterpret_cast<int *>(sort_scores + sort_n);

  int valid = (token + 1) / ratio;
  for (int idx = threadIdx.x; idx < sort_n; idx += blockDim.x) {
    if (idx < compressed_len && idx < valid) {
      sort_scores[idx] = scores[token * compressed_len + idx];
      sort_indices[idx] = idx;
    } else {
      sort_scores[idx] = -3.4028234663852886e38f;
      sort_indices[idx] = -1;
    }
  }
  __syncthreads();

  // Static 4096-slot bitonic sort covers the real DSV4 10k prefill shape
  // (`compressed_len=2645`, `topk=512`). Sort descending by score and then
  // ascending by candidate index to preserve the current strict `>` tie order.
  for (int k = 2; k <= sort_n; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int idx = threadIdx.x; idx < sort_n; idx += blockDim.x) {
        int other = idx ^ j;
        if (other > idx) {
          bool ascending = (idx & k) != 0;
          float lhs_score = sort_scores[idx];
          int lhs_idx = sort_indices[idx];
          float rhs_score = sort_scores[other];
          int rhs_idx = sort_indices[other];
          bool rhs_better =
              ds_indexer_topk_better(rhs_score, rhs_idx, lhs_score, lhs_idx);
          bool lhs_better =
              ds_indexer_topk_better(lhs_score, lhs_idx, rhs_score, rhs_idx);
          if ((!ascending && rhs_better) || (ascending && lhs_better)) {
            sort_scores[idx] = rhs_score;
            sort_indices[idx] = rhs_idx;
            sort_scores[other] = lhs_score;
            sort_indices[other] = lhs_idx;
          }
        }
      }
      __syncthreads();
    }
  }

  for (int route = threadIdx.x; route < topk; route += blockDim.x) {
    int best_idx = sort_indices[route];
    float best_score = sort_scores[route];
    topk_idxs[token * topk + route] =
        best_idx >= 0 && best_score > -3.0e38f ? best_idx + offset : -1;
  }
}

// One block per compressed position. Parallelize independent heads while
// preserving both FP32 accumulation orders used to break close top-k ties.
// The odd shared stride lets lanes read the same dimension across heads.
__global__ void ds_indexer_scores_heads_kernel(
    const __nv_bfloat16 *__restrict__ q,
    const __nv_bfloat16 *__restrict__ kv,
    const __nv_bfloat16 *__restrict__ weights,
    float *__restrict__ scores, int heads, float scale) {
  extern __shared__ float query[][129];
  __shared__ float key[128], dots[64];
  const int tid = threadIdx.x;
  key[tid] = __bfloat162float(kv[size_t(blockIdx.x) * 128 + tid]);
  for (int h = 0; h < heads; ++h)
    query[h][tid] = __bfloat162float(q[h * 128 + tid]);
  __syncthreads();
  if (tid < heads) {
    float dot = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < 128; ++i)
      dot += query[tid][i] * key[i];
    dots[tid] = fmaxf(dot, 0.0f);
  }
  __syncthreads();
  if (tid == 0) {
    float acc = 0.0f;
    for (int h = 0; h < heads; ++h)
      acc += dots[h] * __bfloat162float(weights[h]);
    scores[blockIdx.x] = acc * scale;
  }
}

__global__ void ds_indexer_scores_decode_serial_kernel(
    const __nv_bfloat16 *__restrict__ q,
    const __nv_bfloat16 *__restrict__ kv,
    const __nv_bfloat16 *__restrict__ weights,
    float *__restrict__ scores,
    int local_heads,
    int head_dim,
    int compressed_len,
    float score_scale) {
  int compressed = blockIdx.x * blockDim.x + threadIdx.x;
  if (compressed >= compressed_len) return;

  float acc = 0.0f;
  for (int head = 0; head < local_heads; ++head) {
    float dot = 0.0f;
    for (int dim = 0; dim < head_dim; ++dim) {
      float qv = __bfloat162float(q[head * head_dim + dim]);
      float kvv = __bfloat162float(kv[compressed * head_dim + dim]);
      dot += qv * kvv;
    }
    float weight = __bfloat162float(weights[head]);
    acc += fmaxf(dot, 0.0f) * weight;
  }

  scores[compressed] = acc * score_scale;
}

__global__ void ds_indexer_topk_decode_kernel(
    const float *__restrict__ scores,
    int *__restrict__ topk_idxs,
    int compressed_len,
    int topk,
    int offset) {
  extern __shared__ float select_scores[];
  for (int idx = threadIdx.x; idx < compressed_len; idx += blockDim.x) {
    select_scores[idx] = scores[idx];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    for (int route = 0; route < topk; ++route) {
      int best_idx = -1;
      float best_score = -3.4028234663852886e38f;
      for (int candidate = 0; candidate < compressed_len; ++candidate) {
        float score = select_scores[candidate];
        if (score > best_score) {
          best_score = score;
          best_idx = candidate;
        }
      }
      topk_idxs[route] =
          best_idx >= 0 && best_score > -3.0e38f ? best_idx + offset : -1;
      if (best_idx >= 0) {
        select_scores[best_idx] = -3.4028234663852886e38f;
      }
    }
  }
}

// Large-N path: serial select from global memory (no O(N) shared mem).
__global__ void ds_indexer_topk_decode_global_kernel(
    const float *__restrict__ scores,
    int *__restrict__ topk_idxs,
    int compressed_len,
    int topk,
    int offset) {
  if (threadIdx.x != 0) {
    return;
  }
  // Mark selected entries by writing -inf into a scratch slot via local mask:
  // we cannot mutate `scores` (may be reused), so scan with exclusion list.
  int selected[512];
  int n_sel = topk < 512 ? topk : 512;
  for (int route = 0; route < n_sel; ++route) {
    selected[route] = -1;
  }
  for (int route = 0; route < topk; ++route) {
    int best_idx = -1;
    float best_score = -3.4028234663852886e38f;
    for (int candidate = 0; candidate < compressed_len; ++candidate) {
      bool taken = false;
      int lim = route < n_sel ? route : n_sel;
      for (int s = 0; s < lim; ++s) {
        if (selected[s] == candidate) {
          taken = true;
          break;
        }
      }
      if (taken) {
        continue;
      }
      float score = scores[candidate];
      if (score > best_score) {
        best_score = score;
        best_idx = candidate;
      }
    }
    topk_idxs[route] =
        best_idx >= 0 && best_score > -3.0e38f ? best_idx + offset : -1;
    if (best_idx >= 0 && route < n_sel) {
      selected[route] = best_idx;
    }
  }
}

template <int sort_n>
__global__ void ds_indexer_topk_decode_bitonic_kernel(
    const float *__restrict__ scores,
    int *__restrict__ topk_idxs,
    int compressed_len,
    int topk,
    int offset) {
  extern __shared__ unsigned char smem[];
  float *sort_scores = reinterpret_cast<float *>(smem);
  int *sort_indices = reinterpret_cast<int *>(sort_scores + sort_n);

  for (int idx = threadIdx.x; idx < sort_n; idx += blockDim.x) {
    if (idx < compressed_len) {
      sort_scores[idx] = scores[idx];
      sort_indices[idx] = idx;
    } else {
      sort_scores[idx] = -3.4028234663852886e38f;
      sort_indices[idx] = -1;
    }
  }
  __syncthreads();

  // Descending score, then ascending source index. The latter reproduces
  // the strict-`>` serial selector, which keeps the first candidate on ties.
  for (int k = 2; k <= sort_n; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int idx = threadIdx.x; idx < sort_n; idx += blockDim.x) {
        int other = idx ^ j;
        if (other > idx) {
          bool ascending = (idx & k) != 0;
          float lhs_score = sort_scores[idx];
          int lhs_idx = sort_indices[idx];
          float rhs_score = sort_scores[other];
          int rhs_idx = sort_indices[other];
          bool rhs_better =
              ds_indexer_topk_better(rhs_score, rhs_idx, lhs_score, lhs_idx);
          bool lhs_better =
              ds_indexer_topk_better(lhs_score, lhs_idx, rhs_score, rhs_idx);
          if ((!ascending && rhs_better) || (ascending && lhs_better)) {
            sort_scores[idx] = rhs_score;
            sort_indices[idx] = rhs_idx;
            sort_scores[other] = lhs_score;
            sort_indices[other] = lhs_idx;
          }
        }
      }
      __syncthreads();
    }
  }

  for (int route = threadIdx.x; route < topk; route += blockDim.x) {
    int best_idx = sort_indices[route];
    float best_score = sort_scores[route];
    topk_idxs[route] =
        best_idx >= 0 && best_score > -3.0e38f ? best_idx + offset : -1;
  }
}

__global__ void ds_concat_topk_indices_kernel(
    const int *__restrict__ a,
    const int *__restrict__ b,
    int *__restrict__ out,
    int seq_len,
    int a_topk,
    int b_topk) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = seq_len * (a_topk + b_topk);
  if (idx >= total) return;
  int token = idx / (a_topk + b_topk);
  int route = idx % (a_topk + b_topk);
  if (route < a_topk) {
    out[idx] = a[token * a_topk + route];
  } else {
    out[idx] = b[token * b_topk + route - a_topk];
  }
}

__global__ void ds_window_topk_indices_kernel(
    int *__restrict__ out,
    int seq_len,
    int window_size,
    int topk) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = seq_len * topk;
  if (idx >= total) return;
  int token = idx / topk;
  int route = idx - token * topk;
  int key_start = token - (window_size - 1);
  if (key_start < 0) key_start = 0;
  int key = key_start + route;
  out[idx] = key <= token ? key : -1;
}

__global__ void ds_window_topk_indices_decode_kernel(
    int *__restrict__ out,
    int start_pos,
    int window_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= window_size) return;
  if (start_pos >= window_size - 1) {
    int pos = start_pos % window_size;
    int first_count = window_size - 1 - pos;
    out[idx] = idx < first_count ? pos + 1 + idx : idx - first_count;
  } else {
    out[idx] = idx <= start_pos ? idx : -1;
  }
}

__global__ void ds_window_topk_indices_decode_from_pos_kernel(
    int *__restrict__ out,
    const int64_t *__restrict__ positions,
    int window_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= window_size) return;
  int start_pos = static_cast<int>(positions[0]);
  if (start_pos >= window_size - 1) {
    int pos = start_pos % window_size;
    int first_count = window_size - 1 - pos;
    out[idx] = idx < first_count ? pos + 1 + idx : idx - first_count;
  } else {
    out[idx] = idx <= start_pos ? idx : -1;
  }
}

__global__ void ds_compress_topk_indices_kernel(
    int *__restrict__ out,
    int seq_len,
    int compressed,
    int ratio,
    int offset) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = seq_len * compressed;
  if (idx >= total) return;
  int token = idx / compressed;
  int block = idx - token * compressed;
  int valid = (token + 1) / ratio;
  out[idx] = block < valid ? offset + block : -1;
}

__global__ void ds_compress_topk_indices_decode_kernel(
    int *__restrict__ out,
    int compressed,
    int offset) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < compressed) out[idx] = offset + idx;
}

__global__ void ds_compress_topk_indices_decode_from_pos_kernel(
    int *__restrict__ out,
    const int64_t *__restrict__ positions,
    int compressed,
    int offset,
    int ratio) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= compressed) return;
  int start_pos = static_cast<int>(positions[0]);
  int valid = (start_pos + 1) / ratio;
  out[idx] = idx < valid ? offset + idx : -1;
}

// Convert the compressed half of a combined DeepSeek sparse-index row from
// unified-cache coordinates to the local coordinates required by FlashInfer's
// SM120 extra-cache segment.  Invalid entries stay -1 instead of wrapping when
// the storage is passed through Candle as U32.
__global__ void ds_sparse_indices_to_local_kernel(
    int *__restrict__ out,
    const int *__restrict__ in,
    int count,
    int offset) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const int value = in[idx];
  out[idx] = value < 0 ? -1 : value - offset;
}

extern "C" {

cudaError_t ds_hadamard_fp4_quant_bf16(
    __nv_bfloat16 *x,
    int rows,
    int groups,
    int dim,
    cudaStream_t stream) {
  if (x == nullptr || rows <= 0 || groups <= 0 || dim != 128) {
    return cudaErrorInvalidValue;
  }

  int device = 0;
  cudaError_t err = cudaGetDevice(&device);
  if (err != cudaSuccess) return err;
  if (device < 0 || device >= kDsMaxDevices) return cudaErrorInvalidDevice;

  size_t elems = static_cast<size_t>(rows) * groups * dim;
  DsFp4QuantScratch &scratch = g_ds_fp4_quant_scratch[device];
  std::lock_guard<std::mutex> lock(scratch.mutex);
  DsFp4QuantScratchSlot &slot = ds_fp4_active_slot(scratch);
  err = ds_ensure_bf16_scratch(slot, elems, stream);
  if (err != cudaSuccess) return err;

  constexpr int threads = 256;
  int row_groups = rows * groups;
  constexpr int warps = threads / 32;
  int rotate_blocks = (row_groups + warps - 1) / warps;
  ds_hadamard_rotate_bf16_kernel<<<rotate_blocks, threads, 0, stream>>>(
      x, slot.rotated, row_groups);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  constexpr int quant_groups_per_row = 128 / 32;
  int quant_blocks =
      (row_groups * quant_groups_per_row + threads - 1) / threads;
  ds_fp4_quant_dequant_bf16_kernel<<<quant_blocks, threads, 0, stream>>>(
      slot.rotated, x, rows, groups, dim);
  return cudaGetLastError();
}

cudaError_t ds_indexer_scores_prefill(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *kv,
    const __nv_bfloat16 *weights,
    float *scores,
    int seq_len,
    int local_heads,
    int head_dim,
    int compressed_len,
    float score_scale,
    cudaStream_t stream) {
  if (seq_len <= 0 || local_heads <= 0 || head_dim <= 0 || compressed_len <= 0) {
    return cudaErrorInvalidValue;
  }

  constexpr int threads = 256;
  int total = seq_len * compressed_len;
  int blocks = (total + threads - 1) / threads;
  ds_indexer_scores_prefill_serial_kernel<<<blocks, threads, 0, stream>>>(
      q, kv, weights, scores, seq_len, local_heads, head_dim, compressed_len, score_scale);
  return cudaGetLastError();
}

cudaError_t ds_indexer_topk_prefill(
    const float *scores,
    int *topk_idxs,
    int seq_len,
    int compressed_len,
    int topk,
    int ratio,
    int offset,
    cudaStream_t stream) {
  if (scores == nullptr || topk_idxs == nullptr || seq_len <= 0 || compressed_len <= 0 ||
      topk <= 0 || ratio <= 0) {
    return cudaErrorInvalidValue;
  }
  if (compressed_len <= 4096 && topk <= 512) {
    constexpr int threads = 256;
    constexpr int sort_n = 4096;
    size_t shared_bytes = sort_n * (sizeof(float) + sizeof(int));
    ds_indexer_topk_prefill_bitonic_kernel<<<seq_len, threads, shared_bytes, stream>>>(
        scores, topk_idxs, seq_len, compressed_len, topk, ratio, offset);
    return cudaGetLastError();
  }

  constexpr int threads = 256;
  size_t shared_bytes = (compressed_len + threads) * sizeof(float) + threads * sizeof(int);
  ds_indexer_topk_prefill_kernel<<<seq_len, threads, shared_bytes, stream>>>(
      scores, topk_idxs, seq_len, compressed_len, topk, ratio, offset);
  return cudaGetLastError();
}

cudaError_t ds_indexer_scores_decode(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *kv,
    const __nv_bfloat16 *weights,
    float *scores,
    int local_heads,
    int head_dim,
    int compressed_len,
    float score_scale,
    cudaStream_t stream) {
  if (q == nullptr || kv == nullptr || weights == nullptr || scores == nullptr ||
      local_heads <= 0 || head_dim <= 0 || compressed_len <= 0) {
    return cudaErrorInvalidValue;
  }

  constexpr int threads = 256;
  if (head_dim == 128 && local_heads <= 64) {
    size_t bytes = local_heads * 129 * sizeof(float);
    ds_indexer_scores_heads_kernel<<<compressed_len, 128, bytes, stream>>>(
        q, kv, weights, scores, local_heads, score_scale);
    return cudaGetLastError();
  }
  int blocks = (compressed_len + threads - 1) / threads;
  ds_indexer_scores_decode_serial_kernel<<<blocks, threads, 0, stream>>>(
      q, kv, weights, scores, local_heads, head_dim, compressed_len, score_scale);
  return cudaGetLastError();
}

cudaError_t ds_indexer_topk_decode(
    const float *scores,
    int *topk_idxs,
    int compressed_len,
    int topk,
    int offset,
    cudaStream_t stream) {
  if (compressed_len <= 0 || topk <= 0 || topk > compressed_len) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  if ((long long)compressed_len * topk <= 4096) {
    size_t shared_bytes = (size_t)compressed_len * sizeof(float);
    ds_indexer_topk_decode_kernel<<<1, threads, shared_bytes, stream>>>(
        scores, topk_idxs, compressed_len, topk, offset);
  } else if (compressed_len <= 128) {
    constexpr int sort_n = 128;
    size_t shared_bytes = (size_t)sort_n * (sizeof(float) + sizeof(int));
    ds_indexer_topk_decode_bitonic_kernel<sort_n><<<1, threads, shared_bytes, stream>>>(
        scores, topk_idxs, compressed_len, topk, offset);
  } else if (compressed_len <= 256) {
    constexpr int sort_n = 256;
    size_t shared_bytes = (size_t)sort_n * (sizeof(float) + sizeof(int));
    ds_indexer_topk_decode_bitonic_kernel<sort_n><<<1, threads, shared_bytes, stream>>>(
        scores, topk_idxs, compressed_len, topk, offset);
  } else if (compressed_len <= 512) {
    constexpr int sort_n = 512;
    size_t shared_bytes = (size_t)sort_n * (sizeof(float) + sizeof(int));
    ds_indexer_topk_decode_bitonic_kernel<sort_n><<<1, threads, shared_bytes, stream>>>(
        scores, topk_idxs, compressed_len, topk, offset);
  } else if (compressed_len <= 1024) {
    constexpr int sort_n = 1024;
    size_t shared_bytes = (size_t)sort_n * (sizeof(float) + sizeof(int));
    ds_indexer_topk_decode_bitonic_kernel<sort_n><<<1, threads, shared_bytes, stream>>>(
        scores, topk_idxs, compressed_len, topk, offset);
  } else if (compressed_len <= 2048) {
    constexpr int sort_n = 2048;
    size_t shared_bytes = (size_t)sort_n * (sizeof(float) + sizeof(int));
    ds_indexer_topk_decode_bitonic_kernel<sort_n><<<1, threads, shared_bytes, stream>>>(
        scores, topk_idxs, compressed_len, topk, offset);
  } else if (compressed_len <= 4096) {
    constexpr int sort_n = 4096;
    size_t shared_bytes = (size_t)sort_n * (sizeof(float) + sizeof(int));
    ds_indexer_topk_decode_bitonic_kernel<sort_n><<<1, threads, shared_bytes, stream>>>(
        scores, topk_idxs, compressed_len, topk, offset);
  } else {
    // Large N: select in global memory. Do not request O(N) dynamic shared
    // memory (that exceeds the device limit once sparse capacity comes from
    // config max_position_embeddings, e.g. 1M → 256k compressed slots).
    ds_indexer_topk_decode_global_kernel<<<1, 1, 0, stream>>>(
        scores, topk_idxs, compressed_len, topk, offset);
  }
  return cudaGetLastError();
}

__global__ void ds_indexer_mask_scores_by_pos_kernel(
    float *scores,
    int compressed_len,
    const int64_t *positions,
    int ratio) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= compressed_len || ratio <= 0) return;
  int64_t pos = positions[0];
  int valid = (int)((pos + 1) / ratio);
  if (idx >= valid) {
    scores[idx] = -INFINITY;
  }
}

cudaError_t ds_indexer_mask_scores_by_pos(
    float *scores,
    int compressed_len,
    const int64_t *positions,
    int ratio,
    cudaStream_t stream) {
  if (scores == nullptr || positions == nullptr || compressed_len <= 0 || ratio <= 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  int blocks = (compressed_len + threads - 1) / threads;
  ds_indexer_mask_scores_by_pos_kernel<<<blocks, threads, 0, stream>>>(
      scores, compressed_len, positions, ratio);
  return cudaGetLastError();
}

cudaError_t ds_concat_topk_indices(
    const int *a,
    const int *b,
    int *out,
    int seq_len,
    int a_topk,
    int b_topk,
    cudaStream_t stream) {
  constexpr int threads = 256;
  int total = seq_len * (a_topk + b_topk);
  int blocks = (total + threads - 1) / threads;
  ds_concat_topk_indices_kernel<<<blocks, threads, 0, stream>>>(
      a, b, out, seq_len, a_topk, b_topk);
  return cudaGetLastError();
}

cudaError_t ds_window_topk_indices(
    int *out,
    int seq_len,
    int window_size,
    int topk,
    cudaStream_t stream) {
  if (seq_len <= 0 || window_size <= 0 || topk <= 0) return cudaErrorInvalidValue;
  constexpr int threads = 256;
  int total = seq_len * topk;
  int blocks = (total + threads - 1) / threads;
  ds_window_topk_indices_kernel<<<blocks, threads, 0, stream>>>(
      out, seq_len, window_size, topk);
  return cudaGetLastError();
}

cudaError_t ds_window_topk_indices_decode(
    int *out,
    int start_pos,
    int window_size,
    cudaStream_t stream) {
  if (out == nullptr || start_pos < 0 || window_size <= 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  int blocks = (window_size + threads - 1) / threads;
  ds_window_topk_indices_decode_kernel<<<blocks, threads, 0, stream>>>(
      out, start_pos, window_size);
  return cudaGetLastError();
}

cudaError_t ds_compress_topk_indices(
    int *out,
    int seq_len,
    int compressed,
    int ratio,
    int offset,
    cudaStream_t stream) {
  if (seq_len <= 0 || compressed <= 0 || ratio <= 0) return cudaErrorInvalidValue;
  constexpr int threads = 256;
  int total = seq_len * compressed;
  int blocks = (total + threads - 1) / threads;
  ds_compress_topk_indices_kernel<<<blocks, threads, 0, stream>>>(
      out, seq_len, compressed, ratio, offset);
  return cudaGetLastError();
}

cudaError_t ds_compress_topk_indices_decode(
    int *out,
    int compressed,
    int offset,
    cudaStream_t stream) {
  if (out == nullptr || compressed < 0) return cudaErrorInvalidValue;
  if (compressed == 0) return cudaSuccess;
  constexpr int threads = 256;
  int blocks = (compressed + threads - 1) / threads;
  ds_compress_topk_indices_decode_kernel<<<blocks, threads, 0, stream>>>(
      out, compressed, offset);
  return cudaGetLastError();
}

cudaError_t ds_compress_topk_indices_decode_from_pos(
    int *out,
    const int64_t *positions,
    int compressed,
    int offset,
    int ratio,
    cudaStream_t stream) {
  if (out == nullptr || positions == nullptr || compressed <= 0 || ratio <= 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  int blocks = (compressed + threads - 1) / threads;
  ds_compress_topk_indices_decode_from_pos_kernel<<<blocks, threads, 0, stream>>>(
      out, positions, compressed, offset, ratio);
  return cudaGetLastError();
}

cudaError_t ds_sparse_indices_to_local(
    const int *in,
    int *out,
    int count,
    int offset,
    cudaStream_t stream) {
  if (in == nullptr || out == nullptr || count < 0 || offset < 0) {
    return cudaErrorInvalidValue;
  }
  if (count == 0) return cudaSuccess;
  constexpr int threads = 256;
  int blocks = (count + threads - 1) / threads;
  ds_sparse_indices_to_local_kernel<<<blocks, threads, 0, stream>>>(
      out, in, count, offset);
  return cudaGetLastError();
}

cudaError_t ds_window_topk_indices_decode_from_pos(
    int *out,
    const int64_t *positions,
    int window_size,
    cudaStream_t stream) {
  if (out == nullptr || positions == nullptr || window_size <= 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  int blocks = (window_size + threads - 1) / threads;
  ds_window_topk_indices_decode_from_pos_kernel<<<blocks, threads, 0, stream>>>(
      out, positions, window_size);
  return cudaGetLastError();
}


// ============================================================================
// Continued-prefill (position-aware) kernels.
// ============================================================================

__global__ void ds_indexer_mask_scores_prefill_by_pos_kernel(
    float *__restrict__ scores,
    int seq_len,
    int compressed_len,
    const int64_t *__restrict__ positions,
    int ratio) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = seq_len * compressed_len;
  if (idx >= total || ratio <= 0) return;
  int token = idx / compressed_len;
  int compressed = idx - token * compressed_len;
  int64_t pos = positions[token];
  int valid = (int)((pos + 1) / ratio);
  if (compressed >= valid) scores[idx] = -INFINITY;
}

__global__ void ds_indexer_topk_prefill_from_pos_kernel(
    const float *__restrict__ scores,
    int *__restrict__ topk_idxs,
    int seq_len,
    int compressed_len,
    int topk,
    const int64_t *__restrict__ positions,
    int ratio,
    int offset) {
  int token = blockIdx.x;
  if (token >= seq_len) return;

  extern __shared__ float scratch[];
  float *select_scores = scratch;
  float *thread_scores = select_scores + compressed_len;
  int *thread_indices = reinterpret_cast<int *>(thread_scores + blockDim.x);
  int64_t pos = positions[token];
  int valid = (int)((pos + 1) / ratio);
  for (int idx = threadIdx.x; idx < compressed_len; idx += blockDim.x) {
    select_scores[idx] =
        idx < valid ? scores[token * compressed_len + idx] : -3.4028234663852886e38f;
  }
  __syncthreads();

  for (int route = 0; route < topk; ++route) {
    int best_idx = -1;
    float best_score = -3.4028234663852886e38f;
    for (int candidate = threadIdx.x; candidate < compressed_len; candidate += blockDim.x) {
      float score = select_scores[candidate];
      if (score > best_score) {
        best_score = score;
        best_idx = candidate;
      }
    }
    thread_scores[threadIdx.x] = best_score;
    thread_indices[threadIdx.x] = best_idx;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        float other_score = thread_scores[threadIdx.x + stride];
        int other_idx = thread_indices[threadIdx.x + stride];
        float current_score = thread_scores[threadIdx.x];
        int current_idx = thread_indices[threadIdx.x];
        if (other_score > current_score ||
            (other_score == current_score && other_idx >= 0 &&
             (current_idx < 0 || other_idx < current_idx))) {
          thread_scores[threadIdx.x] = other_score;
          thread_indices[threadIdx.x] = other_idx;
        }
      }
      __syncthreads();
    }

    if (threadIdx.x == 0) {
      int best_idx = thread_indices[0];
      float best_score = thread_scores[0];
      topk_idxs[token * topk + route] =
          best_idx >= 0 && best_score > -3.0e38f ? best_idx + offset : -1;
      if (best_idx >= 0) {
        select_scores[best_idx] = -3.4028234663852886e38f;
      }
    }
    __syncthreads();
  }
}

__global__ void ds_window_topk_indices_prefill_from_pos_kernel(
    int *__restrict__ out,
    const int64_t *__restrict__ positions,
    int seq_len,
    int window_size) {
  int token = blockIdx.x;
  if (token >= seq_len) return;
  int idx = blockIdx.y * blockDim.x + threadIdx.x;
  if (idx >= window_size) return;
  int start_pos = static_cast<int>(positions[token]);
  if (start_pos >= window_size - 1) {
    int pos = start_pos % window_size;
    int first_count = window_size - 1 - pos;
    out[token * window_size + idx] =
        idx < first_count ? pos + 1 + idx : idx - first_count;
  } else {
    out[token * window_size + idx] = idx <= start_pos ? idx : -1;
  }
}

// Chrono-gather window topk (vLLM continued-prefill layout).
// KV workspace is chronological: index 0 = absolute position `gather_start`.
// For query at absolute `pos`, visible SWA keys are [max(0, pos-(window-1)), pos]
// mapped into the gather buffer as (key_abs - gather_start).
__global__ void ds_window_topk_indices_chrono_from_pos_kernel(
    int *__restrict__ out,
    const int64_t *__restrict__ positions,
    int seq_len,
    int window_size,
    int gather_start,
    int gather_len) {
  int token = blockIdx.x;
  if (token >= seq_len) return;
  int route = blockIdx.y * blockDim.x + threadIdx.x;
  if (route >= window_size) return;
  int abs_pos = static_cast<int>(positions[token]);
  int key_start = abs_pos - (window_size - 1);
  if (key_start < 0) key_start = 0;
  int key_abs = key_start + route;
  if (key_abs > abs_pos || key_abs < gather_start ||
      key_abs >= gather_start + gather_len) {
    out[token * window_size + route] = -1;
  } else {
    out[token * window_size + route] = key_abs - gather_start;
  }
}

__global__ void ds_compress_topk_indices_prefill_from_pos_kernel(
    int *__restrict__ out,
    const int64_t *__restrict__ positions,
    int seq_len,
    int compressed,
    int offset,
    int ratio) {
  int token = blockIdx.x;
  if (token >= seq_len) return;
  int idx = blockIdx.y * blockDim.x + threadIdx.x;
  if (idx >= compressed) return;
  int start_pos = static_cast<int>(positions[token]);
  int valid = (start_pos + 1) / ratio;
  out[token * compressed + idx] = idx < valid ? offset + idx : -1;
}

__global__ void ds_write_window_rows_from_pos_kernel(
    __nv_bfloat16 *__restrict__ cache,
    const __nv_bfloat16 *__restrict__ rows,
    const int64_t *__restrict__ positions,
    int seq_len,
    int window_size,
    int head_dim) {
  int token = blockIdx.x;
  if (token >= seq_len) return;
  int dim = blockIdx.y * blockDim.x + threadIdx.x;
  if (dim >= head_dim) return;
  int start_pos = static_cast<int>(positions[token]);
  int slot = start_pos % window_size;
  cache[slot * head_dim + dim] = rows[token * head_dim + dim];
}

// Gather chronological rows from a ring cache into a contiguous buffer.
// out[i] = cache[(start_abs + i) % window_size] for i in [0, n).
__global__ void ds_gather_ring_chrono_kernel(
    __nv_bfloat16 *__restrict__ out,
    const __nv_bfloat16 *__restrict__ cache,
    int start_abs,
    int n,
    int window_size,
    int head_dim) {
  int row = blockIdx.x;
  if (row >= n) return;
  int dim = blockIdx.y * blockDim.x + threadIdx.x;
  if (dim >= head_dim) return;
  int slot = (start_abs + row) % window_size;
  out[row * head_dim + dim] = cache[slot * head_dim + dim];
}


cudaError_t ds_indexer_mask_scores_prefill_by_pos(
    float *scores,
    int seq_len,
    int compressed_len,
    const int64_t *positions,
    int ratio,
    cudaStream_t stream) {
  if (scores == nullptr || positions == nullptr || seq_len <= 0 || compressed_len <= 0 ||
      ratio <= 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  int total = seq_len * compressed_len;
  int blocks = (total + threads - 1) / threads;
  ds_indexer_mask_scores_prefill_by_pos_kernel<<<blocks, threads, 0, stream>>>(
      scores, seq_len, compressed_len, positions, ratio);
  return cudaGetLastError();
}

cudaError_t ds_indexer_topk_prefill_from_pos(
    const float *scores,
    int *topk_idxs,
    int seq_len,
    int compressed_len,
    int topk,
    const int64_t *positions,
    int ratio,
    int offset,
    cudaStream_t stream) {
  if (scores == nullptr || topk_idxs == nullptr || positions == nullptr ||
      seq_len <= 0 || compressed_len <= 0 || topk <= 0 || ratio <= 0) {
    return cudaErrorInvalidValue;
  }
  // Prefer serial shared-mem select when it fits; otherwise still use it with
  // a hard cap check — fall back to per-token serial over global for huge N.
  constexpr int threads = 256;
  if (compressed_len <= 8192) {
    size_t shared_bytes =
        (size_t)compressed_len * sizeof(float) + threads * (sizeof(float) + sizeof(int));
    ds_indexer_topk_prefill_from_pos_kernel<<<seq_len, threads, shared_bytes, stream>>>(
        scores, topk_idxs, seq_len, compressed_len, topk, positions, ratio, offset);
  } else {
    // Huge compressed_len: reuse the same kernel but it needs O(N) smem — reject.
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t ds_window_topk_indices_prefill_from_pos(
    int *out,
    const int64_t *positions,
    int seq_len,
    int window_size,
    cudaStream_t stream) {
  if (out == nullptr || positions == nullptr || seq_len <= 0 || window_size <= 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  int blocks_y = (window_size + threads - 1) / threads;
  dim3 grid(seq_len, blocks_y);
  ds_window_topk_indices_prefill_from_pos_kernel<<<grid, threads, 0, stream>>>(
      out, positions, seq_len, window_size);
  return cudaGetLastError();
}

cudaError_t ds_window_topk_indices_chrono_from_pos(
    int *out,
    const int64_t *positions,
    int seq_len,
    int window_size,
    int gather_start,
    int gather_len,
    cudaStream_t stream) {
  if (out == nullptr || positions == nullptr || seq_len <= 0 || window_size <= 0 ||
      gather_len <= 0 || gather_start < 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  int blocks_y = (window_size + threads - 1) / threads;
  dim3 grid(seq_len, blocks_y);
  ds_window_topk_indices_chrono_from_pos_kernel<<<grid, threads, 0, stream>>>(
      out, positions, seq_len, window_size, gather_start, gather_len);
  return cudaGetLastError();
}

cudaError_t ds_compress_topk_indices_prefill_from_pos(
    int *out,
    const int64_t *positions,
    int seq_len,
    int compressed,
    int offset,
    int ratio,
    cudaStream_t stream) {
  if (out == nullptr || positions == nullptr || seq_len <= 0 || compressed <= 0 ||
      ratio <= 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  int blocks_y = (compressed + threads - 1) / threads;
  dim3 grid(seq_len, blocks_y);
  ds_compress_topk_indices_prefill_from_pos_kernel<<<grid, threads, 0, stream>>>(
      out, positions, seq_len, compressed, offset, ratio);
  return cudaGetLastError();
}

cudaError_t ds_write_window_rows_from_pos(
    __nv_bfloat16 *cache,
    const __nv_bfloat16 *rows,
    const int64_t *positions,
    int seq_len,
    int window_size,
    int head_dim,
    cudaStream_t stream) {
  if (cache == nullptr || rows == nullptr || positions == nullptr ||
      seq_len <= 0 || window_size <= 0 || head_dim <= 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  int blocks_y = (head_dim + threads - 1) / threads;
  dim3 grid(seq_len, blocks_y);
  ds_write_window_rows_from_pos_kernel<<<grid, threads, 0, stream>>>(
      cache, rows, positions, seq_len, window_size, head_dim);
  return cudaGetLastError();
}

cudaError_t ds_gather_ring_chrono(
    __nv_bfloat16 *out,
    const __nv_bfloat16 *cache,
    int start_abs,
    int n,
    int window_size,
    int head_dim,
    cudaStream_t stream) {
  if (out == nullptr || cache == nullptr || n <= 0 || window_size <= 0 ||
      head_dim <= 0 || start_abs < 0) {
    return cudaErrorInvalidValue;
  }
  constexpr int threads = 256;
  int blocks_y = (head_dim + threads - 1) / threads;
  dim3 grid(n, blocks_y);
  ds_gather_ring_chrono_kernel<<<grid, threads, 0, stream>>>(
      out, cache, start_abs, n, window_size, head_dim);
  return cudaGetLastError();
}


cudaError_t ds_v4_indexer_fp4_prewarm(int max_elems, int64_t stream_) {
  if (max_elems <= 0) return cudaErrorInvalidValue;
  const cudaStream_t stream = (cudaStream_t)stream_;
  int device = 0;
  cudaError_t err = cudaGetDevice(&device);
  if (err != cudaSuccess) return err;
  if (device < 0 || device >= kDsMaxDevices) return cudaErrorInvalidDevice;
  DsFp4QuantScratch &scratch = g_ds_fp4_quant_scratch[device];
  std::lock_guard<std::mutex> lock(scratch.mutex);
  err = ds_ensure_bf16_scratch(scratch.eager, static_cast<size_t>(max_elems), stream);
  if (err != cudaSuccess) return err;
  return ds_ensure_bf16_scratch(
      scratch.decode_graph, static_cast<size_t>(max_elems), stream);
}

}  // extern "C"

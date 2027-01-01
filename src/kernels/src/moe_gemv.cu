/**
 * @brief Optimized CUDA kernels for MoE GEMV (General Matrix-Vector Multiplication)
 * for the decode phase.
 *
 * This CUDA kernel is developed for xInfer (vLLM.rs) project:
 * https://github.com/guoqingbao/attention.rs/tree/main/src/kernels/src/moe_gemv.cu
 *
 * @details
 * Multiple kernel strategies are provided:
 * - moe_gemv_kernel: standard bf16/f16 weights, one block per output element
 * - moe_gemv_kernel_fp8: FP8 weights with block-wise scales, warp-per-row design
 *   with shared memory input caching and 128-bit vectorized loads
 *
 * SM89+ uses native paired E4M3 conversion. Earlier devices unpack through FP16.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "moe/moe_utils.cuh"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>
#include "attention/attention_dtypes.h"
#include "attention/dtype_fp8.cuh"

namespace vllm {

inline __device__ void from_float(half& dst, float src) {
  dst = __float2half(src);
}

inline __device__ float to_float(half u) {
  return __half2float(u);
}
}

namespace vllm_rs {

template <int WARP_SIZE = 32>
__device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffff, x, offset, WARP_SIZE);
  }
  return x;
}

inline __device__ void zero(__nv_bfloat162& dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  assert(false);
#else
  dst.x = __ushort_as_bfloat16((unsigned short)0x0000U);
  dst.y = dst.x;
#endif
}
inline __device__ void zero(half2& dst) {
  dst.x = __half_as_ushort(__float2half(0));
  dst.y = __half_as_ushort(__float2half(0));
}

} // namespace vllm_rs

// ==========================================================================
// Standard bf16/f16 GEMV kernels
// ==========================================================================

template <typename T, int BLOCK_SIZE = 256>
__global__ void moe_gemv_kernel(
    const T *__restrict__ input,
    const T *__restrict__ weights,
    const int32_t *__restrict__ sorted_token_ids,
    const int32_t *__restrict__ expert_ids,
    const float *__restrict__ topk_weights,
    T *__restrict__ output,
    const int num_experts, const int topk, const int M, const int N,
    const int K) {
  const int row = blockIdx.x;
  const int token_idx = blockIdx.y;

  if (token_idx >= M || row >= N)
    return;

  const int token_id = sorted_token_ids[token_idx];
  const int expert = expert_ids[token_idx];
  if (expert < 0 || expert >= num_experts)
    return;

  const int input_idx = token_id / (topk_weights ? 1 : topk);
  const T *input_row = input + (size_t)input_idx * K;
  const T *weight_row = weights + (size_t)expert * N * K + (size_t)row * K;

  const int tid = threadIdx.x;

  constexpr int LOAD_VEC_SIZE = 8;
  const int k_vec = K / LOAD_VEC_SIZE;

  const float4 *in_vec = reinterpret_cast<const float4 *>(input_row);
  const float4 *w_vec = reinterpret_cast<const float4 *>(weight_row);

  using Vec2T =
      typename std::conditional<std::is_same<T, half>::value, half2,
                                nv_bfloat162>::type;

  float sum = 0.0f;

  for (int k = tid; k < k_vec; k += BLOCK_SIZE) {
    float4 in_val = in_vec[k];
    float4 w_val = w_vec[k];

    const Vec2T *in_v2 = reinterpret_cast<const Vec2T *>(&in_val);
    const Vec2T *w_v2 = reinterpret_cast<const Vec2T *>(&w_val);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if constexpr (std::is_same<T, half>::value) {
        float2 in_f = __half22float2(in_v2[i]);
        float2 w_f = __half22float2(w_v2[i]);
        sum = fmaf(in_f.x, w_f.x, sum);
        sum = fmaf(in_f.y, w_f.y, sum);
      } else {
#ifndef NO_BF16_KERNEL
        float2 in_f = __bfloat1622float2(in_v2[i]);
        float2 w_f = __bfloat1622float2(w_v2[i]);
        sum = fmaf(in_f.x, w_f.x, sum);
        sum = fmaf(in_f.y, w_f.y, sum);
#endif
      }
    }
  }
  const int remainder_start = k_vec * LOAD_VEC_SIZE;
  for (int k = remainder_start + tid; k < K; k += BLOCK_SIZE) {
    sum = __fmaf_rn(vllm::to_float(input_row[k]), vllm::to_float(weight_row[k]),
                    sum);
  }

  sum = vllm_rs::warp_reduce_sum(sum);

  constexpr int NUM_WARPS = BLOCK_SIZE / 32;
  __shared__ float smem[NUM_WARPS];
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;

  if (lane_id == 0) {
    smem[warp_id] = sum;
  }
  __syncthreads();

  if (warp_id == 0) {
    sum = (lane_id < NUM_WARPS) ? smem[lane_id] : 0.0f;

#pragma unroll
    for (int offset = NUM_WARPS / 2; offset > 0; offset >>= 1) {
      sum += __shfl_xor_sync(0xffffffff, sum, offset);
    }

    if (lane_id == 0) {
      if (topk_weights) {
        sum *= topk_weights[token_id];
      }
      T out_val;
      vllm::from_float(out_val, sum);
      output[(size_t)token_id * N + row] = out_val;
    }
  }
}

template <typename T, int BLOCK_SIZE = 256>
__global__ void moe_gemv_transposed_kernel(
    const T *__restrict__ input,
    const T *__restrict__ weights,
    const int32_t *__restrict__ sorted_token_ids,
    const int32_t *__restrict__ expert_ids,
    const float *__restrict__ topk_weights,
    T *__restrict__ output,
    const int num_experts, const int topk, const int M, const int N,
    const int K) {
  const int row = blockIdx.x;
  const int token_idx = blockIdx.y;

  if (token_idx >= M || row >= N)
    return;

  const int token_id = sorted_token_ids[token_idx];
  const int expert = expert_ids[token_idx];
  if (expert < 0 || expert >= num_experts)
    return;

  const int input_idx = token_id / (topk_weights ? 1 : topk);
  const T *input_row = input + (size_t)input_idx * K;
  const T *weight_expert = weights + (size_t)expert * K * N;

  float sum = 0.0f;
  const int tid = threadIdx.x;

  for (int k = tid; k < K; k += BLOCK_SIZE) {
    sum = __fmaf_rn(vllm::to_float(input_row[k]),
                    vllm::to_float(weight_expert[(size_t)k * N + row]), sum);
  }

  sum = vllm_rs::warp_reduce_sum(sum);

  constexpr int NUM_WARPS = BLOCK_SIZE / 32;
  __shared__ float smem[NUM_WARPS];
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;

  if (lane_id == 0) {
    smem[warp_id] = sum;
  }
  __syncthreads();

  if (warp_id == 0) {
    sum = (lane_id < NUM_WARPS) ? smem[lane_id] : 0.0f;

#pragma unroll
    for (int offset = NUM_WARPS / 2; offset > 0; offset >>= 1) {
      sum += __shfl_xor_sync(0xffffffff, sum, offset);
    }

    if (lane_id == 0) {
      if (topk_weights) {
        sum *= topk_weights[token_id];
      }
      T out_val;
      vllm::from_float(out_val, sum);
      output[(size_t)token_id * N + row] = out_val;
    }
  }
}

extern "C" void moe_gemv(
    const void *input,
    const void *weights,
    const int32_t *sorted_token_ids,
    const int32_t *expert_ids,
    const float *topk_weights,
    void *output,
    int num_experts,
    int topk,
    int size_m,
    int size_n,
    int size_k,
    int dtype,
    cudaStream_t stream) {

  constexpr int BLOCK_SIZE = 256;

  dim3 grid(size_n, size_m);
  dim3 block(BLOCK_SIZE);

  if (dtype == 0) {
    moe_gemv_kernel<half, BLOCK_SIZE><<<grid, block, 0, stream>>>(
        reinterpret_cast<const half *>(input),
        reinterpret_cast<const half *>(weights), sorted_token_ids, expert_ids,
        topk_weights, reinterpret_cast<half *>(output), num_experts, topk,
        size_m, size_n, size_k);
  }
#ifndef NO_BF16_KERNEL
  else if (dtype == 1) {
    moe_gemv_kernel<nv_bfloat16, BLOCK_SIZE><<<grid, block, 0, stream>>>(
        reinterpret_cast<const nv_bfloat16 *>(input),
        reinterpret_cast<const nv_bfloat16 *>(weights), sorted_token_ids,
        expert_ids, topk_weights, reinterpret_cast<nv_bfloat16 *>(output),
        num_experts, topk, size_m, size_n, size_k);
  }
#endif
  else {
    fprintf(stderr, "moe_gemv: unsupported dtype.\n");
  }
}

extern "C" void moe_gemv_transposed(
    const void *input,
    const void *weights,
    const int32_t *sorted_token_ids,
    const int32_t *expert_ids,
    const float *topk_weights,
    void *output,
    int num_experts,
    int topk,
    int size_m,
    int size_n,
    int size_k,
    int dtype,
    cudaStream_t stream) {

  constexpr int BLOCK_SIZE = 256;

  dim3 grid(size_n, size_m);
  dim3 block(BLOCK_SIZE);

  if (dtype == 0) {
    moe_gemv_transposed_kernel<half, BLOCK_SIZE><<<grid, block, 0, stream>>>(
        reinterpret_cast<const half *>(input),
        reinterpret_cast<const half *>(weights), sorted_token_ids, expert_ids,
        topk_weights, reinterpret_cast<half *>(output), num_experts, topk,
        size_m, size_n, size_k);
  }
#ifndef NO_BF16_KERNEL
  else if (dtype == 1) {
    moe_gemv_transposed_kernel<nv_bfloat16, BLOCK_SIZE>
        <<<grid, block, 0, stream>>>(
            reinterpret_cast<const nv_bfloat16 *>(input),
            reinterpret_cast<const nv_bfloat16 *>(weights), sorted_token_ids,
            expert_ids, topk_weights, reinterpret_cast<nv_bfloat16 *>(output),
            num_experts, topk, size_m, size_n, size_k);
  }
#endif
  else {
    fprintf(stderr, "moe_gemv_transposed: unsupported dtype.\n");
  }
}

#define CEILDIV(x,y) (((x) + (y) - 1) / (y))

// ==========================================================================
// FP8 GEMV — warp-per-row design with shared memory input caching
// ==========================================================================
//
// Each block processes ROWS_PER_BLOCK output rows for one token.
// Each warp is assigned one output row and performs the full K-reduction.
// The input vector is loaded once into shared memory and reused by all warps.
//
// Grid: (ceil(N / ROWS_PER_BLOCK), M)
// Block: ROWS_PER_BLOCK * 32 threads (one warp per row)
//
// Optimizations for Hopper (SM90) decode path:
// - Input cached in shared memory as native half/bf16, halving smem bandwidth
// - half2 FMA accumulation to exploit SM90 half2 throughput
// - 32-byte vectorized weight loads (uint4) to saturate memory bandwidth
// - Paired FP8→half2 conversion via __nv_cvt_fp8x2_to_halfraw2 (SM90 native)
// - Dual-accumulator technique to hide FMA pipeline latency
// - Tuned ROWS_PER_BLOCK for better occupancy and input reuse

__device__ __forceinline__ float smem_to_float(half v) {
  return __half2float(v);
}
#ifndef NO_BF16_KERNEL
__device__ __forceinline__ float smem_to_float(nv_bfloat16 v) {
  return __bfloat162float(v);
}
#endif

// Convert E4M3 in pairs, then accumulate with FP32 FMA.
template <typename T>
__device__ __forceinline__ void fp8x4_dot_half2(
    uint32_t packed, const T *smem, int offset, float &acc) {
  const float2 wf01 = vllm::fp8::fp8_pair_to_float2(packed);
  const float2 wf23 = vllm::fp8::fp8_pair_to_float2(packed >> 16);
  // Read the cached activation row as two packed 32-bit values instead of four
  // scalar 16-bit shared-memory loads: this kernel is L1/LSU bound (ncu: 97%
  // l1tex throughput on MoE decode), not DRAM bound.
  float2 in01, in23;
#ifndef NO_BF16_KERNEL
  if constexpr (std::is_same<T, nv_bfloat16>::value) {
    in01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&smem[offset]));
    in23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&smem[offset + 2]));
  } else
#endif
  if constexpr (std::is_same<T, half>::value) {
    in01 = __half22float2(*reinterpret_cast<const half2*>(&smem[offset]));
    in23 = __half22float2(*reinterpret_cast<const half2*>(&smem[offset + 2]));
  } else {
    in01 = make_float2(smem[offset + 0], smem[offset + 1]);
    in23 = make_float2(smem[offset + 2], smem[offset + 3]);
  }
  acc = fmaf(in01.x, wf01.x, acc);
  acc = fmaf(in01.y, wf01.y, acc);
  acc = fmaf(in23.x, wf23.x, acc);
  acc = fmaf(in23.y, wf23.y, acc);
}

// Warp-per-row FP8 GEMV. Input cached in shared memory in native T format.
template <typename T, int ROWS_PER_BLOCK>
__global__ void moe_gemv_kernel_fp8(
    const T *__restrict__ input,
    const uint8_t *__restrict__ weights,
    const float *__restrict__ weight_scales,
    const int32_t *__restrict__ sorted_token_ids,
    const int32_t *__restrict__ expert_ids,
    const float *__restrict__ topk_weights,
    T *__restrict__ output,
    const int num_experts, const int topk, const int M, const int N,
    const int K, const int block_size_n, const int block_size_k) {

  const int row_base = blockIdx.x * ROWS_PER_BLOCK;
  const int token_idx = blockIdx.y;

  if (token_idx >= M)
    return;

  const int token_id = sorted_token_ids[token_idx];
  const int expert = expert_ids[token_idx];
  if (expert < 0 || expert >= num_experts)
    return;

  const int input_idx = token_id / (topk_weights ? 1 : topk);
  const T *input_row = input + (size_t)input_idx * K;

  const int scale_k_dim = CEILDIV(K, block_size_k);
  const int scale_n_dim = CEILDIV(N, block_size_n);
  const float *expert_scales = weight_scales + (size_t)expert * scale_n_dim * scale_k_dim;

  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;

  // Shared memory stores input in native T format (half or bf16), halving bandwidth
  extern __shared__ char smem_raw[];
  T *smem_input = reinterpret_cast<T*>(smem_raw);

  constexpr int THREADS = ROWS_PER_BLOCK * 32;

  // Load input into shared memory using 16-byte vectorized loads
  constexpr int LOAD_VEC = 8; // 8 T elements = 16 bytes
  const int k_vec_loads = K / LOAD_VEC;
  for (int i = tid; i < k_vec_loads; i += THREADS) {
    const int base = i * LOAD_VEC;
    // 16-byte load: float4 = 16 bytes = 8 half values
    *reinterpret_cast<float4*>(&smem_input[base]) =
        __ldg(reinterpret_cast<const float4*>(&input_row[base]));
  }
  const int vec_end = k_vec_loads * LOAD_VEC;
  for (int i = vec_end + tid; i < K; i += THREADS) {
    smem_input[i] = input_row[i];
  }
  __syncthreads();

  const int row = row_base + warp_id;
  if (row >= N)
    return;

  const uint8_t *weight_row = weights + (size_t)expert * N * K + (size_t)row * K;
  const int scale_n_idx = row / block_size_n;
  const float *row_scales = expert_scales + scale_n_idx * scale_k_dim;

  float sum0 = 0.0f;
  float sum1 = 0.0f;

  constexpr int VEC = 16;
  const int k_vec = K / VEC;

#pragma unroll 4
  for (int vi = lane_id; vi < k_vec; vi += 32) {
    const int k_base = vi * VEC;
    uint4 w16 = __ldg(reinterpret_cast<const uint4*>(&weight_row[k_base]));
    const float scale = __ldg(&row_scales[k_base / block_size_k]);

    float partial0 = 0.0f, partial1 = 0.0f;
    fp8x4_dot_half2<T>(w16.x, smem_input, k_base + 0, partial0);
    fp8x4_dot_half2<T>(w16.y, smem_input, k_base + 4, partial0);
    fp8x4_dot_half2<T>(w16.z, smem_input, k_base + 8, partial1);
    fp8x4_dot_half2<T>(w16.w, smem_input, k_base + 12, partial1);
    sum0 = fmaf(scale, partial0, sum0);
    sum1 = fmaf(scale, partial1, sum1);
  }

  float sum = sum0 + sum1;

  const int k_remainder_start = k_vec * VEC;
  for (int k = k_remainder_start + lane_id; k < K; k += 32) {
    float wf;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(NO_HARDWARE_FP8)
    __half_raw h = __nv_cvt_fp8_to_halfraw(weight_row[k], __NV_E4M3);
    wf = __half2float(*reinterpret_cast<__half*>(&h));
#else
    wf = vllm::fp8::softmax_fp8_to_float_e4m3(weight_row[k]);
#endif
    float scale = __ldg(&row_scales[k / block_size_k]);
    sum = fmaf(smem_to_float(smem_input[k]), wf * scale, sum);
  }

  sum = vllm_rs::warp_reduce_sum(sum);

  if (lane_id == 0) {
    if (topk_weights) {
      sum *= topk_weights[token_id];
    }
    T out_val;
    vllm::from_float(out_val, sum);
    output[(size_t)token_id * N + row] = out_val;
  }
}

// One-block-per-row FP8 GEMV with shared memory input caching (native T format).
// Uses all BLOCK_SIZE threads for K-reduction on one output row.
template <typename T, int BLOCK_SIZE = 256>
__global__ void moe_gemv_kernel_fp8_single(
    const T *__restrict__ input,
    const uint8_t *__restrict__ weights,
    const float *__restrict__ weight_scales,
    const int32_t *__restrict__ sorted_token_ids,
    const int32_t *__restrict__ expert_ids,
    const float *__restrict__ topk_weights,
    T *__restrict__ output,
    const int num_experts, const int topk, const int M, const int N,
    const int K, const int block_size_n, const int block_size_k) {

  const int row = blockIdx.x;
  const int token_idx = blockIdx.y;

  if (token_idx >= M || row >= N)
    return;

  const int token_id = sorted_token_ids[token_idx];
  const int expert = expert_ids[token_idx];
  if (expert < 0 || expert >= num_experts)
    return;

  const int input_idx = token_id / (topk_weights ? 1 : topk);
  const T *input_row = input + (size_t)input_idx * K;
  const uint8_t *weight_row = weights + (size_t)expert * N * K + (size_t)row * K;

  const int scale_k_dim = CEILDIV(K, block_size_k);
  const int scale_n_dim = CEILDIV(N, block_size_n);
  const float *expert_scales = weight_scales + (size_t)expert * scale_n_dim * scale_k_dim;
  const int scale_n_idx = row / block_size_n;
  const float *row_scales = expert_scales + scale_n_idx * scale_k_dim;

  const int tid = threadIdx.x;

  // Shared memory in native T format + space for warp reduction
  extern __shared__ char smem_single_raw[];
  T *smem_input = reinterpret_cast<T*>(smem_single_raw);

  // Load input into shared memory using 16-byte vectorized loads
  constexpr int LOAD_VEC = 8;
  const int k_vec_loads = K / LOAD_VEC;
  for (int i = tid; i < k_vec_loads; i += BLOCK_SIZE) {
    const int base = i * LOAD_VEC;
    *reinterpret_cast<float4*>(&smem_input[base]) =
        __ldg(reinterpret_cast<const float4*>(&input_row[base]));
  }
  const int vec_end = k_vec_loads * LOAD_VEC;
  for (int i = vec_end + tid; i < K; i += BLOCK_SIZE) {
    smem_input[i] = input_row[i];
  }
  __syncthreads();

  float sum0 = 0.0f;
  float sum1 = 0.0f;

  constexpr int VEC = 16;
  const int k_vec = K / VEC;

#pragma unroll 4
  for (int vi = tid; vi < k_vec; vi += BLOCK_SIZE) {
    const int k_base = vi * VEC;
    uint4 w16 = __ldg(reinterpret_cast<const uint4*>(&weight_row[k_base]));
    const float scale = __ldg(&row_scales[k_base / block_size_k]);

    float partial0 = 0.0f, partial1 = 0.0f;
    fp8x4_dot_half2<T>(w16.x, smem_input, k_base + 0, partial0);
    fp8x4_dot_half2<T>(w16.y, smem_input, k_base + 4, partial0);
    fp8x4_dot_half2<T>(w16.z, smem_input, k_base + 8, partial1);
    fp8x4_dot_half2<T>(w16.w, smem_input, k_base + 12, partial1);
    sum0 = fmaf(scale, partial0, sum0);
    sum1 = fmaf(scale, partial1, sum1);
  }

  float sum = sum0 + sum1;

  const int k_remainder_start = k_vec * VEC;
  for (int k = k_remainder_start + tid; k < K; k += BLOCK_SIZE) {
    float wf;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(NO_HARDWARE_FP8)
    __half_raw h = __nv_cvt_fp8_to_halfraw(weight_row[k], __NV_E4M3);
    wf = __half2float(*reinterpret_cast<__half*>(&h));
#else
    wf = vllm::fp8::softmax_fp8_to_float_e4m3(weight_row[k]);
#endif
    float scale = __ldg(&row_scales[k / block_size_k]);
    sum = fmaf(smem_to_float(smem_input[k]), wf * scale, sum);
  }

  sum = vllm_rs::warp_reduce_sum(sum);

  constexpr int NUM_WARPS = BLOCK_SIZE / 32;
  // Warp reduction area after input data in shared memory
  float *smem_reduce = reinterpret_cast<float*>(smem_single_raw + K * sizeof(T));
  // Align to float boundary
  smem_reduce = reinterpret_cast<float*>(
    (reinterpret_cast<uintptr_t>(smem_reduce) + 3) & ~uintptr_t(3));
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;

  if (lane_id == 0) {
    smem_reduce[warp_id] = sum;
  }
  __syncthreads();

  if (warp_id == 0) {
    sum = (lane_id < NUM_WARPS) ? smem_reduce[lane_id] : 0.0f;
#pragma unroll
    for (int offset = NUM_WARPS / 2; offset > 0; offset >>= 1) {
      sum += __shfl_xor_sync(0xffffffff, sum, offset);
    }
    if (lane_id == 0) {
      if (topk_weights) {
        sum *= topk_weights[token_id];
      }
      T out_val;
      vllm::from_float(out_val, sum);
      output[(size_t)token_id * N + row] = out_val;
    }
  }
}

// Each warp keeps its slice of the activation in registers and applies it
// to two adjacent expert rows. The 128-column scale never splits a vector.
template <typename T, int K, int Rows>
__global__ void moe_fp8_decode_128(
    const T* __restrict__ x, const uint8_t* __restrict__ weights,
    const float* __restrict__ scales, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ experts, const float* __restrict__ routing,
    T* __restrict__ out, int num_experts, int topk, int n) {
    const int token = ids[blockIdx.y];
    const int expert = experts[blockIdx.y];
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * Rows;
    if (expert < 0 || expert >= num_experts || row >= n) return;
    const T* input = x + (size_t)(routing ? token : token / topk) * K;
    const uint8_t* w = weights + ((size_t)expert * n + row) * K;
    const float* s = scales + ((size_t)expert * (n / 128) + row / 128) * (K / 128);
    float lo[Rows] = {}, hi[Rows] = {};
    #pragma unroll
    for (int offset = lane * 16; offset < K; offset += 512) {
        uint4 vals[2] = {*reinterpret_cast<const uint4*>(input + offset),
                         *reinterpret_cast<const uint4*>(input + offset + 8)};
        const T* a = reinterpret_cast<const T*>(vals);
        const float scale = s[offset / 128];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const uint4 p = *reinterpret_cast<const uint4*>(w + r * K + offset);
            float l = 0.f, h = 0.f;
            fp8x4_dot_half2(p.x, a, 0, l);
            fp8x4_dot_half2(p.y, a, 4, l);
            fp8x4_dot_half2(p.z, a, 8, h);
            fp8x4_dot_half2(p.w, a, 12, h);
            lo[r] = fmaf(scale, l, lo[r]);
            hi[r] = fmaf(scale, h, hi[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float sum = vllm_rs::warp_reduce_sum(lo[r] + hi[r]);
        if (lane == 0) {
            if (routing) sum *= routing[token];
            vllm::from_float(out[(size_t)token * n + row + r], sum);
        }
    }
}

extern "C" void moe_gemv_fp8(
    const void *input,
    const uint8_t *weights,
    const float *weight_scales,
    const int32_t *sorted_token_ids,
    const int32_t *expert_ids,
    const float *topk_weights,
    void *output,
    int num_experts,
    int topk,
    int size_m,
    int size_n,
    int size_k,
    int block_size_n,
    int block_size_k,
    int dtype,
    cudaStream_t stream) {

  if (block_size_n == 128 && block_size_k == 128 && size_n % 128 == 0 &&
      (size_k == 512 || size_k == 2048)) {
    auto launch_decode = [&](auto value, auto width) {
      using T = decltype(value);
      constexpr int K = decltype(width)::value;
      constexpr int rows = 2;
      constexpr int threads = 128;
      const dim3 grid(size_n / (rows * (threads / 32)), size_m);
      moe_fp8_decode_128<T, K, rows><<<grid, threads, 0, stream>>>(
          static_cast<const T*>(input), weights, weight_scales, sorted_token_ids,
          expert_ids, topk_weights, static_cast<T*>(output), num_experts, topk, size_n);
    };
    auto dispatch = [&](auto value) {
      if (size_k == 512) launch_decode(value, std::integral_constant<int, 512>{});
      else launch_decode(value, std::integral_constant<int, 2048>{});
    };
    if (dtype == 0) dispatch(half{});
#ifndef NO_BF16_KERNEL
    else if (dtype == 1) dispatch(nv_bfloat16{});
#endif
    return;
  }
  // Shared memory: K elements in native T format (half/bf16 = 2 bytes each)
  int elem_size = (dtype == 0) ? sizeof(half) : sizeof(nv_bfloat16);
  int smem_bytes = size_k * elem_size;

  // Choose ROWS_PER_BLOCK (= warps per block) based on N dimension.
  // More rows → fewer blocks, better input reuse, but need enough N to fill.
  // Thread count = ROWS_PER_BLOCK * 32.
  //
  // For N=512:  RPB=16 → 32 blocks per token, 512 threads/block
  // For N=2048: RPB=8  → 256 blocks per token, 256 threads/block
  // For N=4096: RPB=4  → 1024 blocks per token, 128 threads/block

  auto launch = [&]<int RPB>() {
    dim3 grid(CEILDIV(size_n, RPB), size_m);
    dim3 block(RPB * 32);

    if (dtype == 0) {
      moe_gemv_kernel_fp8<half, RPB><<<grid, block, smem_bytes, stream>>>(
          reinterpret_cast<const half *>(input),
          weights, weight_scales, sorted_token_ids, expert_ids,
          topk_weights, reinterpret_cast<half *>(output), num_experts, topk,
          size_m, size_n, size_k, block_size_n, block_size_k);
    }
#ifndef NO_BF16_KERNEL
    else if (dtype == 1) {
      moe_gemv_kernel_fp8<nv_bfloat16, RPB><<<grid, block, smem_bytes, stream>>>(
          reinterpret_cast<const nv_bfloat16 *>(input),
          weights, weight_scales, sorted_token_ids, expert_ids,
          topk_weights, reinterpret_cast<nv_bfloat16 *>(output), num_experts, topk,
          size_m, size_n, size_k, block_size_n, block_size_k);
    }
#endif
  };

  // Use warp-per-row kernel for all N values. More rows per block gives better
  // input reuse from shared memory and higher per-warp utilization.
  // Each warp processes one output row with the full K-reduction.
  if (size_k <= 512 && size_n > 512) {
    launch.template operator()<16>();
  } else if (size_n <= 512) {
    launch.template operator()<16>();
  } else if (size_n <= 2048) {
    launch.template operator()<8>();
  } else if (size_n <= 4096) {
    launch.template operator()<4>();
  } else {
    launch.template operator()<2>();
  }
}

// ============================================================================
// Compressed-tensors WNA16 GEMV
// ============================================================================
//
// One warp computes one output row for one routed row.  This is intentionally
// separate from the grouped WMMA kernel: decode commonly has one token and
// top-k routed rows, so a WMMA M tile would spend most of its work on zeros.
// The packed layout is [expert, N, K / (32 / bits)] and scales are
// [expert, N, K / group_size].

template <typename T, int BITS, int ROWS_PER_BLOCK>
__global__ void moe_gemv_kernel_wna16(
    const T *__restrict__ input,
    const uint32_t *__restrict__ weights,
    const float *__restrict__ weight_scales,
    const int32_t *__restrict__ sorted_token_ids,
    const int32_t *__restrict__ expert_ids,
    const float *__restrict__ topk_weights,
    T *__restrict__ output,
    const int num_experts, const int topk, const int M, const int N,
    const int K, const int group_size, const int zero_point) {
  const int token_idx = blockIdx.y;
  if (token_idx >= M) return;

  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;
  const int row = blockIdx.x * ROWS_PER_BLOCK + warp_id;
  const int token_id = sorted_token_ids[token_idx];
  const int expert = expert_ids[token_idx];
  if (expert < 0 || expert >= num_experts || row >= N) return;

  const int input_idx = token_id / (topk_weights ? 1 : topk);
  const T *input_row = input + (size_t)input_idx * K;

  // The scheduler can produce a sliced view with a non-16-byte base offset.
  // Keep that case correct, but use 128-bit loads for the normal contiguous
  // case.  The input is shared by all output-row warps in this block.
  extern __shared__ unsigned char wna16_smem_raw[];
  T *smem_input = reinterpret_cast<T *>(wna16_smem_raw);
  const bool input_aligned =
      ((reinterpret_cast<uintptr_t>(input_row) & 15) == 0) && ((K & 7) == 0);
  if (input_aligned) {
    constexpr int INPUT_VEC = 8;
    const int vec_count = K / INPUT_VEC;
    for (int i = tid; i < vec_count; i += blockDim.x) {
      *reinterpret_cast<float4 *>(&smem_input[i * INPUT_VEC]) =
          *reinterpret_cast<const float4 *>(&input_row[i * INPUT_VEC]);
    }
  } else {
    for (int k = tid; k < K; k += blockDim.x) {
      smem_input[k] = input_row[k];
    }
  }
  __syncthreads();

  constexpr int PACK_FACTOR = 32 / BITS;
  const int packed_k = K / PACK_FACTOR;
  const int scale_k = K / group_size;
  const uint32_t mask = (1u << BITS) - 1u;
  const uint32_t *expert_w =
      weights + (size_t)expert * N * packed_k + (size_t)row * packed_k;
  const float *expert_s =
      weight_scales + (size_t)expert * N * scale_k + (size_t)row * scale_k;

  float sum0 = 0.0f;
  float sum1 = 0.0f;
  for (int packed_idx = lane_id; packed_idx < packed_k; packed_idx += 32) {
    const uint32_t word = __ldg(expert_w + packed_idx);
    const int k_base = packed_idx * PACK_FACTOR;
    const bool one_scale_per_word =
        group_size >= PACK_FACTOR && (group_size % PACK_FACTOR) == 0;
    const float word_scale = one_scale_per_word
                                 ? static_cast<float>(expert_s[k_base / group_size])
                                 : 0.0f;

#pragma unroll
    for (int q_idx = 0; q_idx < PACK_FACTOR; ++q_idx) {
      const int k = k_base + q_idx;
      if (k >= K) continue;
      const int q = static_cast<int>((word >> (q_idx * BITS)) & mask) -
                    zero_point;
      const float scale = one_scale_per_word
                              ? word_scale
                              : static_cast<float>(expert_s[k / group_size]);
      const float product =
          vllm::to_float(smem_input[k]) * (static_cast<float>(q) * scale);
      if (q_idx & 1) {
        sum1 += product;
      } else {
        sum0 += product;
      }
    }
  }

  float sum = vllm_rs::warp_reduce_sum(sum0 + sum1);
  if (lane_id == 0) {
    if (topk_weights) sum *= topk_weights[token_id];
    T out_value;
    vllm::from_float(out_value, sum);
    output[(size_t)token_id * N + row] = out_value;
  }
}

extern "C" void moe_gemv_wna16(
    const void *input,
    const uint32_t *weights,
    const void *weight_scales,
    const int32_t *sorted_token_ids,
    const int32_t *expert_ids,
    const float *topk_weights,
    void *output,
    int num_experts,
    int topk,
    int size_m,
    int size_n,
    int size_k,
    int bits,
    int group_size,
    int zero_point,
    int dtype,
    cudaStream_t stream) {
  if (bits != 4 && bits != 8) {
    fprintf(stderr, "moe_gemv_wna16: bits must be 4 or 8.\n");
    return;
  }
  if (group_size <= 0 || size_k % group_size != 0) {
    fprintf(stderr, "moe_gemv_wna16: invalid group size.\n");
    return;
  }

  auto launch = [&]<typename T, int RPB, int BITS>() {
    dim3 grid(CEILDIV(size_n, RPB), size_m);
    dim3 block(RPB * 32);
    const size_t smem_bytes = (size_t)size_k * sizeof(T);
    moe_gemv_kernel_wna16<T, BITS, RPB><<<grid, block, smem_bytes, stream>>>(
        reinterpret_cast<const T *>(input), weights,
        reinterpret_cast<const float *>(weight_scales), sorted_token_ids,
        expert_ids, topk_weights, reinterpret_cast<T *>(output), num_experts,
        topk, size_m, size_n, size_k, group_size, zero_point);
  };

  // Match the FP8 GEMV occupancy choices.  Each warp owns one N row, while
  // all warps in a block reuse the same routed input vector.
  const bool small_n = size_n <= 512;
  const int rpb = small_n ? 16 : (size_n <= 2048 ? 8 : (size_n <= 4096 ? 4 : 2));
  if (dtype == 0) {
    if (bits == 4) {
      if (rpb == 16) launch.template operator()<half, 16, 4>();
      else if (rpb == 8) launch.template operator()<half, 8, 4>();
      else if (rpb == 4) launch.template operator()<half, 4, 4>();
      else launch.template operator()<half, 2, 4>();
    } else {
      if (rpb == 16) launch.template operator()<half, 16, 8>();
      else if (rpb == 8) launch.template operator()<half, 8, 8>();
      else if (rpb == 4) launch.template operator()<half, 4, 8>();
      else launch.template operator()<half, 2, 8>();
    }
  }
#ifndef NO_BF16_KERNEL
  else if (dtype == 1) {
    if (bits == 4) {
      if (rpb == 16) launch.template operator()<nv_bfloat16, 16, 4>();
      else if (rpb == 8) launch.template operator()<nv_bfloat16, 8, 4>();
      else if (rpb == 4) launch.template operator()<nv_bfloat16, 4, 4>();
      else launch.template operator()<nv_bfloat16, 2, 4>();
    } else {
      if (rpb == 16) launch.template operator()<nv_bfloat16, 16, 8>();
      else if (rpb == 8) launch.template operator()<nv_bfloat16, 8, 8>();
      else if (rpb == 4) launch.template operator()<nv_bfloat16, 4, 8>();
      else launch.template operator()<nv_bfloat16, 2, 8>();
    }
  }
#else
  else if (dtype == 1) {
    fprintf(stderr,
            "moe_gemv_wna16: BF16 requested but NO_BF16_KERNEL "
            "(SM70/SM75 build). Pass F16 dtype instead.\n");
  }
#endif
}

// Adjacent threads own adjacent channels. Reduce in routing order and
// convert only the final result, including when the collective needs FP32.
template<class In, class Out, int Routes = 0>
__global__ void sum_expert_rows(const In* in, Out* out, int width, int count, int topk) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int routes = Routes ? Routes : topk;
    const size_t base = (size_t)(i / width) * (routes - 1) * width + i;
    float sum = 0.f;
    for (int j = 0; j < routes; ++j)
        sum += float(in[base + (size_t)j * width]);
    out[i] = Out(sum);
}

template<class In, class Out>
static void launch_expert_sum(const In* input, Out* output, int width, int count,
                              int topk, cudaStream_t stream) {
    const int blocks = 1 + (count - 1) / 128;
    if (topk == 8)
        sum_expert_rows<In, Out, 8><<<blocks, 128, 0, stream>>>(input, output, width, count, topk);
    else
        sum_expert_rows<<<blocks, 128, 0, stream>>>(input, output, width, count, topk);
}

extern "C" int moe_sum_experts(const void* input, void* output, int width, int count,
                               int topk, int bf16, int fp32_out, cudaStream_t stream) {
    if (bf16) {
#ifndef NO_BF16_KERNEL
        auto src = static_cast<const nv_bfloat16*>(input);
        if (fp32_out)
            launch_expert_sum(src, static_cast<float*>(output), width, count, topk, stream);
        else
            launch_expert_sum(src, static_cast<nv_bfloat16*>(output), width, count, topk, stream);
#else
        return cudaErrorNotSupported;
#endif
    } else {
        if (fp32_out)
            launch_expert_sum(static_cast<const float*>(input), static_cast<float*>(output),
                              width, count, topk, stream);
#ifndef NO_BF16_KERNEL
        else
            launch_expert_sum(static_cast<const float*>(input), static_cast<nv_bfloat16*>(output),
                              width, count, topk, stream);
#else
        else return cudaErrorNotSupported;
#endif
    }
    return cudaGetLastError();
}

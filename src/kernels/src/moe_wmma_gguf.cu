/**
 * @brief CUDA kernel for Mixture-of-Experts (MoE) GEMM with GGUF quantized weights and Tensor Core.
 *
 * This kernel performs batched GEMM where the weight matrix is stored in GGUF
 * quantized format (uint8_t blocks). It supports top-k expert selection and
 * segmented expert layouts. Uses shared memory tiles and WMMA (tensor cores)
 * for efficient computation.
 *
 * Copyright (c) 2025, Guoqing Bao.  All rights reserved.
 *
 * This CUDA kernel is developed for xInfer (vLLM.rs) project:
 * https://github.com/guoqingbao/attention.rs/tree/main/src/kernels/src/moe_wmma_gguf.cu
 *
 * Notes:
 * - Each block handles one expert (x), one output tile (y) and a subset of its row tiles (z)
 * - Uses shared memory for tiles of A, B (dequantized), and C
 * - Supports warp-level dequantization and WMMA for high throughput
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
#include "gguf/gguf.cuh"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <vector>
#include <cassert>
#include <cstring>
#include "attention/attention_dtypes.h"
#include "attention/attention_utils.cuh"
using namespace nvcuda::wmma;
#include "moe/moe_utils.cuh"

// Utility namespace for type conversion
namespace vllm {
    __forceinline__ __device__ void from_float(half& out, float in) {
        out = __float2half(in);
    }
} // namespace vllm

// Constants from original kernel
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16; // This is fixed by the hardware instruction
using VecT = float4;

constexpr int VEC_SIZE = 8;
constexpr int WARPS_M = 2;
constexpr int WARPS_N = 2;
constexpr int WARPS_PER_BLOCK = WARPS_M * WARPS_N; // 4 warps

constexpr int M_BLK = WARPS_M * WMMA_M; // 32
constexpr int N_BLK = WARPS_N * WMMA_N; // 32

// Helper for ceiling division
#define CEILDIV(A, B) (((A) + (B)-1) / (B))

// --- GGUF Dequantization Function (Warp-level) ---
/**
 * @brief Dequantizes a single GGUF block using one warp (32 threads).
 *
 * @tparam T           Output type (half or nv_bfloat16)
 * @param dequant_out  Pointer to output in shared mem [qk]
 * @param quant_in     Pointer to input GGUF block in shared mem
 * @param type         GGUF type
 * @param qk           Quantization group size (32 or 256)
 * @param laneId       threadIdx.x % 32
 */
template<typename T>
__forceinline__ __device__ void dequantize_block_warp(
    T* dequant_out,
    const uint8_t* quant_in,
    int gguf_dtype //Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5,
) {
    using namespace nvcuda;
    switch (gguf_dtype) {
        case 0: { // qk = 32, q8_0
            // Block: half d (2B), int8_t qs[32] (32B)
            int laneId = threadIdx.x;
            const half* d_ptr = (const half*)quant_in;
            const int8_t* qs = (const int8_t*)(quant_in + 2);

            // Lane 0 loads scale and broadcasts to all other lanes
            half d_val = (laneId == 0) ? *d_ptr : (half)0.0f;
            d_val = __shfl_sync(0xFFFFFFFF, d_val, 0);
            float d_f = __half2float(d_val);

            // 32 lanes dequantize 32 values
            if (laneId < QK8_0) { // qk should be 32
                dequant_out[laneId] = T( (float)qs[laneId] * d_f );
            }
            break;
        }
        case 1: { // q4k, 32 lanes
            dequantize_block_q4_K<T>(quant_in, dequant_out);
            break;
        }
        case 2: { // q2k, 64 lanes
            dequantize_block_q2_K<T>(quant_in, dequant_out);
            break;
        }
        case 3: { // q3k, 64 lanes
            dequantize_block_q3_K<T>(quant_in, dequant_out);
            break;
        }
        case 4: { // q5k, 64 lanes
            dequantize_block_q5_K<T>(quant_in, dequant_out);
            break;
        }
        case 5: { // q6k, 64 lanes
            dequantize_block_q6_K<T>(quant_in, dequant_out);
            break;
        }
        case 6: { // IQ2_XXS
            dequantize_block_iq2_xxs<T>(quant_in, dequant_out);
            break;
        }
        case 7: { // IQ2_XS
            dequantize_block_iq2_xs<T>(quant_in, dequant_out);
            break;
        }
        case 8: { // IQ3_XXS
            dequantize_block_iq3_xxs<T>(quant_in, dequant_out);
            break;
        }
        case 9: { // IQ4_XS
            dequantize_block_iq4_xs<T>(quant_in, dequant_out);
            break;
        }
        default:
            break;
    }
}

/*
* Template Parameters:
 * @tparam T         Type of input/output (float, half, etc.)
 * @tparam qk        Quantization block size (e.g., 32)
 * @tparam block_q_t Type representing a single GGUF block (e.g., block_q8_0)
 * @tparam lanes Threads cooperating to dequantize one weight block (32 or 64)
 *
 * Kernel Parameters:
 * @param input             Input matrix [size_m, size_k]
 * @param weights           GGUF quantized weights buffer (uint8_t blocks)
 * @param sorted_token_ids  Array of sorted token indices for MoE routing
 * @param expert_offsets   [num_experts] array of {start, len} tokens indices for each expert
 * @param topk_weights      Top-k MoE weights per token (optional)
 * @param output            Output matrix [size_m, size_n]
 * @param num_experts       Number of experts in the MoE
 * @param topk              Number of top experts selected per token
 * @param size_m            Number of input rows / tokens
 * @param size_n            Output feature dimension
 * @param size_k            Input feature dimension
 * @param gguf_dtype        GGUF quantization type ID (e.g., Q8_0)
*/
template<typename T, int qk, typename block_q_t, int lanes, int gguf_dtype>
__global__ void moe_gemm_gguf_prefill_kernel(
    const T* __restrict__ input,
    const uint8_t* __restrict__ weights, // Now uint8_t*
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_offsets,
    const float* __restrict__ topk_weights,
    float* __restrict__ output,
    const int num_experts, const int topk,
    const int32_t size_m,
    const int32_t size_n,
    const int32_t size_k
) {
    const int expert_id = blockIdx.x;
    const int n_tile_idx = blockIdx.y;

    if (expert_id < 0 || expert_id >= num_experts) return;
    const int segment_start = expert_offsets[expert_id];
    const int segment_end = expert_offsets[expert_id + 1];
    const int num_rows_in_segment = segment_end - segment_start;

    const int first_row = blockIdx.z * M_BLK;
    if (first_row >= num_rows_in_segment) return;
    constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * 32;
    
    const int n_base = n_tile_idx * N_BLK;
    if (n_base >= size_n) return;

    const size_t block_size_bytes = sizeof(block_q_t);
    const size_t expert_w_row_stride_bytes = (size_k / qk) * block_size_bytes;
    const uint8_t* expert_w = weights + (size_t)expert_id * size_n * expert_w_row_stride_bytes;

    // Pad the row stride to avoid bank conflicts in WMMA tile loads.
    constexpr int stride = qk + 8;
    extern __shared__ __align__(32) uint8_t smem_bytes[];
    T* A_sh = reinterpret_cast<T*>(smem_bytes);
    T* B_sh = A_sh + M_BLK * stride;
    float* C_sh = reinterpret_cast<float*>(B_sh + N_BLK * stride);

    // A 64-lane dequantization group spans two physical WMMA warps.
    const int threadId = threadIdx.y * lanes + threadIdx.x;
    const int warpId = threadId / 32;
    const int warp_m_idx = warpId / WARPS_N;
    const int warp_n_idx = warpId % WARPS_N;

    const size_t A_ELEMS_PER_BLOCK = (size_t)M_BLK * qk;
    const size_t VEC_ELEMS_A = A_ELEMS_PER_BLOCK / VEC_SIZE;
    VecT zero_vec;
    zero_vec.x = zero_vec.y = zero_vec.z = zero_vec.w = 0.0f;
    
    for (int m_base = first_row; m_base < num_rows_in_segment; m_base += gridDim.z * M_BLK) {
        
        // Per-warp accumulator fragment
        fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
        fill_fragment(c_frag, 0.0f);

        // K-Loop: Strides by GGUF block size `qk`
        for (int k_base = 0; k_base < size_k; k_base += qk) {
            
            // Load A Tile (Inputs) into A_sh
            #pragma unroll
            for (size_t i = threadId; i < VEC_ELEMS_A; i += BLOCK_THREADS) {
                size_t idx = i * VEC_SIZE; // element index
                size_t m_local = idx / qk;
                size_t k_local = idx % qk;

                int m_seg = m_base + m_local;
                int k_global = k_base + k_local;

                if (m_seg < num_rows_in_segment && k_global < size_k) {
                    int token_pair_index = segment_start + m_seg; 
                    int token_index = sorted_token_ids[token_pair_index];
                    int input_index = token_index / (topk_weights? 1: topk);
                    *reinterpret_cast<VecT*>(&A_sh[m_local * stride + k_local]) = *reinterpret_cast<const VecT*>(
                        &input[(size_t)input_index * size_k + k_global]
                    );
                } else {
                    *reinterpret_cast<VecT*>(&A_sh[m_local * stride + k_local]) = zero_vec;
                }
            }

            // Each group reads its compressed rows directly. Staging whole
            // blocks per lane would duplicate both loads and shared writes.
            const size_t k_offset = (k_base / qk) * block_size_bytes;
            constexpr int groups = BLOCK_THREADS / lanes;
            #pragma unroll 2
            for (int row = threadIdx.y; row < N_BLK; row += groups) {
                if (n_base + row < size_n) {
                    const uint8_t* src = expert_w + (n_base + row) * expert_w_row_stride_bytes + k_offset;
                    dequantize_block_warp(B_sh + row * stride, src, gguf_dtype);
                }
            }
            __syncthreads();

            // Inner WMMA Loop
            // A_sh and B_sh are now dequantized and in shared mem
            // We loop over the K-dim (now `qk`) using the hardware `WMMA_K`
            #pragma unroll
            for (int k_tile = 0; k_tile < qk; k_tile += WMMA_K) {
                fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, T, row_major> a_frag;
                fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, T, col_major> b_frag;

                // Point to the correct 16x16 tile inside the [M_BLK, qk] / [N_BLK, qk] buffers
                const T* A_sh_ptr = A_sh + (warp_m_idx * WMMA_M * stride) + k_tile;
                const T* B_sh_ptr = B_sh + (warp_n_idx * WMMA_N * stride) + k_tile;

                load_matrix_sync(a_frag, A_sh_ptr, stride);
                load_matrix_sync(b_frag, B_sh_ptr, stride);
                
                mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            // All warps must finish reading the input tile before any warp replaces it.
            __syncthreads();
        } // end k_base loop

        // Store C_frag to C_sh
        float* C_sh_ptr_warp = C_sh + (warp_m_idx * WMMA_M * N_BLK) + (warp_n_idx * WMMA_N);
        store_matrix_sync(C_sh_ptr_warp, c_frag, N_BLK, mem_row_major);
        __syncthreads();

        // Cooperative Store to Global
        const int C_ELEMS_PER_BLOCK = M_BLK * N_BLK;
        #pragma unroll
        for (int i = threadId; i < C_ELEMS_PER_BLOCK; i += BLOCK_THREADS) {
            int m_local_c = i / N_BLK;
            int n_local_c = i % N_BLK;
            int m_seg = m_base + m_local_c;
            int n_global = n_base + n_local_c;

            if (m_seg < num_rows_in_segment && n_global < size_n) {
                int token_pair_index = segment_start + m_seg;
                if (token_pair_index < size_m) {
                    int token_index = sorted_token_ids[token_pair_index];
                    float val = C_sh[m_local_c * N_BLK + n_local_c]; 
                    if (topk_weights) {
                        val *= topk_weights[token_index];
                    }
                    output[(size_t)token_index * size_n + n_global] = val;
                }
            }
        }
        __syncthreads();
    } // end m_base loop
}

template<typename T>
static void launch_prefill(
    const void* input, const uint8_t* weights, const int32_t* sorted_token_ids,
    const int32_t* expert_offsets, const float* topk_weights, float* output,
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int gguf_type, cudaStream_t stream) {
    // Parallelize long expert segments without reading routing counts on the host.
    const int tiles = CEILDIV(size_m, num_experts * M_BLK);
    const dim3 grid(num_experts, CEILDIV(size_n, N_BLK), min(tiles, 16));
#define LAUNCH(TYPE, QK, BLOCK, LANES) \
    case TYPE: { \
        constexpr int bytes = (M_BLK + N_BLK) * (QK + 8) * sizeof(T) + M_BLK * N_BLK * sizeof(float); \
        const dim3 block(LANES, WARPS_PER_BLOCK * 32 / LANES); \
        moe_gemm_gguf_prefill_kernel<T, QK, BLOCK, LANES, TYPE><<<grid, block, bytes, stream>>>( \
            static_cast<const T*>(input), weights, sorted_token_ids, expert_offsets, \
            topk_weights, output, num_experts, topk, size_m, size_n, size_k); \
        break; \
    }
    switch (gguf_type) {
        LAUNCH(0, QK8_0, block_q8_0, 32)
        LAUNCH(1, QK_K, block_q4_K, 32)
        LAUNCH(2, QK_K, block_q2_K, 64)
        LAUNCH(3, QK_K, block_q3_K, 64)
        LAUNCH(4, QK_K, block_q5_K, 64)
        LAUNCH(5, QK_K, block_q6_K, 64)
        LAUNCH(6, QK_IQ2_XXS, block_iq2_xxs, 32)
        LAUNCH(7, QK_IQ2_XS, block_iq2_xs, 32)
        LAUNCH(8, QK_IQ3_XXS, block_iq3_xxs, 32)
        LAUNCH(9, QK_IQ4_XS, block_iq4_xs, 32)
    }
#undef LAUNCH
}

extern "C" void moe_gemm_gguf_prefill(
    const void* input,
    const uint8_t* weights,
    const int32_t* sorted_token_ids,
    const int32_t* expert_ids,
    const float* topk_weights,
    float* output,
    int num_experts,
    int topk,
    int size_m,
    int size_n,
    int size_k,
    int input_dtype,      // 0 = half, 1 = bfloat16
    int gguf_type, //Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5,
    cudaStream_t stream
) {
    int32_t* expert_counts;
    cudaMallocAsync(&expert_counts, num_experts * sizeof(int32_t), stream);

    int32_t* expert_offsets;
    cudaMallocAsync(&expert_offsets, (num_experts + 1) * sizeof(int32_t), stream);
    g_calculate_expert_offsets(expert_ids, size_m, expert_counts, expert_offsets, num_experts, stream);

    if (input_dtype == 0) {
        launch_prefill<half>(input, weights, sorted_token_ids, expert_offsets, topk_weights,
            output, num_experts, topk, size_m, size_n, size_k, gguf_type, stream);
#ifndef NO_BF16_KERNEL
    } else {
        launch_prefill<nv_bfloat16>(input, weights, sorted_token_ids, expert_offsets, topk_weights,
            output, num_experts, topk, size_m, size_n, size_k, gguf_type, stream);
#endif
    }
    cudaFreeAsync(expert_counts, stream);
    cudaFreeAsync(expert_offsets, stream);
}

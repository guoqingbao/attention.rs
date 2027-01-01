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
#include <type_traits>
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

#ifndef NO_BF16_KERNEL
// Q6_K blocks have only two-byte alignment. Each group of eight
// lanes expands 128 values using a pair of 16-bit loads per word.
__device__ __forceinline__ void unpack_q6(nv_bfloat16* dst, const block_q6_K* block) {
    const int part = threadIdx.x / 8;
    const int col = (threadIdx.x % 8) * 4;
    const uint8_t* lo = block->ql + part * 64 + col;
    const uint8_t* hi = block->qh + part * 32 + col;
    const auto read = [](const uint8_t* p) {
        auto u = reinterpret_cast<const uint16_t*>(p);
        return unsigned(u[0]) | (unsigned(u[1]) << 16);
    };
    const unsigned high = read(hi);
    const half2 d = __half2half2(block->d);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned low = read(lo + (i % 2) * 32);
        const unsigned q = ((low >> ((i / 2) * 4)) & 0x0f0f0f0fu)
                         | (((high >> (2 * i)) & 0x03030303u) << 4);
        const half2 scale = __half2half2(__int2half_rn(block->scales[part * 8 + 2 * i + col / 16]));
        uint2 result;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const unsigned bits = __byte_perm(q, 0x64646464u, p ? 0x4342 : 0x4140);
            const half2 values = __hsub2(reinterpret_cast<const half2&>(bits), __float2half2_rn(1056.f));
            const half2 v = __hmul2(__hmul2(values, scale), d);
            const nv_bfloat162 pair = __float22bfloat162_rn(__half22float2(v));
            if (p) result.y = reinterpret_cast<const unsigned&>(pair);
            else result.x = reinterpret_cast<const unsigned&>(pair);
        }
        *reinterpret_cast<uint2*>(dst + part * 128 + i * 32 + col) = result;
    }
}

// Eight lanes decode a K block. Each lane loads 16 adjacent bytes and
// shares the same scales across four groups of four values. Keep the
// scalar path's half arithmetic before converting the WMMA tile to BF16.
template<class Block>
__device__ __forceinline__ void unpack_k_block(nv_bfloat16* dst, const Block* block) {
    const int group = threadIdx.x / 2;
    const int col = (threadIdx.x % 2) * 16;
    const uint4 packed = *reinterpret_cast<const uint4*>(block->qs + group * 32 + col);
    uint4 high = {};
    if constexpr (std::is_same_v<Block, block_q5_K>)
        high = *reinterpret_cast<const uint4*>(block->qh + col);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint8_t scale, minimum;
        get_scale_min_k4(group * 2 + i, block->scales, scale, minimum);
        const half2 d = __half2half2(__hmul(__low2half(block->dm), __int2half_rn(scale)));
        const half2 m = __half2half2(__hmul(__high2half(block->dm), __int2half_rn(minimum)));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = reinterpret_cast<const unsigned*>(&packed)[j];
            const unsigned hi = reinterpret_cast<const unsigned*>(&high)[j];
            const unsigned q = ((lo >> (4 * i)) & 0x0f0f0f0fu)
                             | (((hi >> (2 * group + i)) & 0x01010101u) << 4);
            // Insert the bytes as mantissas of 1024 + q, then subtract 1024.
            uint2 result;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const unsigned bits = __byte_perm(q, 0x64646464u, p ? 0x4342 : 0x4140);
                const half2 values = __hsub2(reinterpret_cast<const half2&>(bits), __float2half2_rn(1024.f));
                const half2 v = __hsub2(__hmul2(values, d), m);
                const nv_bfloat162 pair = __float22bfloat162_rn(__half22float2(v));
                if (p) result.y = reinterpret_cast<const unsigned&>(pair);
                else result.x = reinterpret_cast<const unsigned&>(pair);
            }
            *reinterpret_cast<uint2*>(dst + group * 64 + i * 32 + col + j * 4) = result;
        }
    }
}
#endif

// One warp expands one IQ1 superblock directly into the WMMA B tile.
template<class T, class Block>
__device__ __forceinline__ void unpack_iq1(T *dst, const Block &b) {
    const int lane = threadIdx.x;
    float scale;
    const int2 v = iq1_unpack8(b, lane, scale);
    T values[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int word = i < 4 ? v.x : v.y;
        values[i] = T(scale * int8_t(word >> (8 * (i % 4))));
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        dst[8 * lane + i] = values[i];
}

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
        case 10:
            unpack_iq1(dequant_out, *reinterpret_cast<const block_iq1_s *>(quant_in));
            break;
        case 11: {
            const auto &b = *reinterpret_cast<const block_iq4_nl *>(quant_in);
            const int j = threadIdx.x;
            const int q = (b.qs[j % 16] >> (4 * (j / 16))) & 15;
            dequant_out[j] = T(__half2float(b.d) * kvalues_iq4nl_cu[q]);
            break;
        }
        case 12:
        case 13: {
            float v[8];
            if (gguf_dtype == 12) gguf_iq_values8<12>(quant_in, 0, threadIdx.x, v);
            else gguf_iq_values8<13>(quant_in, 0, threadIdx.x, v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) dequant_out[8 * threadIdx.x + j] = T(v[j]);
            break;
        }
        case 14:
            unpack_iq1(dequant_out, *reinterpret_cast<const block_iq1_m *>(quant_in));
            break;
        default:
            break;
    }
}

/*
* Template Parameters:
 * @tparam T         Type of input/output (float, half, etc.)
 * @tparam qk        Quantization block size (e.g., 32)
 * @tparam block_q_t Type representing a single GGUF block (e.g., block_q8_0)
 * @tparam lanes Threads cooperating to dequantize one weight block (8, 16, 32 or 64)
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
template<typename T, int qk, typename block_q_t, int lanes, int gguf_dtype, int Tiles, int ColumnTiles = Tiles>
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
    constexpr int rows = M_BLK * Tiles, cols = N_BLK * ColumnTiles;
    const int expert_id = lanes <= 16 ? blockIdx.z : blockIdx.x;
    const int n_tile_idx = lanes <= 16 ? blockIdx.x : blockIdx.y;

    if (expert_id < 0 || expert_id >= num_experts) return;
    const int segment_start = expert_offsets[expert_id];
    const int segment_end = expert_offsets[expert_id + 1];
    const int num_rows_in_segment = segment_end - segment_start;

    const int first_row = (lanes <= 16 ? blockIdx.y : blockIdx.z) * rows;
    if (first_row >= num_rows_in_segment) return;
    constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * Tiles * 32;
    
    const int n_base = n_tile_idx * cols;
    if (n_base >= size_n) return;

    const size_t block_size_bytes = sizeof(block_q_t);
    const size_t expert_w_row_stride_bytes = (size_k / qk) * block_size_bytes;
    const uint8_t* expert_w = weights + (size_t)expert_id * size_n * expert_w_row_stride_bytes;

    // Pad the row stride to avoid bank conflicts in WMMA tile loads.
    constexpr int stride = qk + 8;
    extern __shared__ __align__(32) uint8_t smem_bytes[];
    T* A_sh = reinterpret_cast<T*>(smem_bytes);
    T* B_sh = A_sh + rows * stride;
    float* C_sh = reinterpret_cast<float*>(smem_bytes);

    // A 64-lane dequantization group spans two physical WMMA warps.
    const int threadId = threadIdx.y * lanes + threadIdx.x;
    const int warpId = threadId / 32;
    const int warp_m_idx = warpId / WARPS_N;
    const int warp_n_idx = warpId % WARPS_N;

    const size_t A_ELEMS_PER_BLOCK = (size_t)rows * qk;
    const size_t VEC_ELEMS_A = A_ELEMS_PER_BLOCK / VEC_SIZE;
    VecT zero_vec;
    zero_vec.x = zero_vec.y = zero_vec.z = zero_vec.w = 0.0f;
    
    for (int m_base = first_row; m_base < num_rows_in_segment; m_base += (lanes <= 16 ? gridDim.y : gridDim.z) * rows) {
        
        // For long segments each of the eight warps reuses
        // one activation fragment across adjacent weight fragments.
        fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag[ColumnTiles];
        #pragma unroll
        for (int j = 0; j < ColumnTiles; ++j) fill_fragment(c_frag[j], 0.0f);

        // Each warp stages eight rows. Reuse the route lookup across K tiles.
        // Tail rows read token zero and are discarded by the output scatter.
        int tokens[8];
        if constexpr (lanes <= 16 && ColumnTiles == 4) {
            static_assert(qk == 256 && rows == 64 && BLOCK_THREADS == 256);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m_base + warpId + 8 * i;
                const int route = row < num_rows_in_segment ? sorted_token_ids[segment_start + row] : 0;
                tokens[i] = topk_weights ? route : route / topk;
            }
        }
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

                T* dst = A_sh + m_local * stride + k_local;
#if __CUDA_ARCH__ >= 800
                if constexpr (lanes <= 16 && ColumnTiles == 4) {
                    static_assert(VEC_SIZE * sizeof(T) == 16);
                    const T* src = input + (size_t)tokens[m_local / 8] * size_k + k_global;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
                } else
#endif
                {
                    const bool valid = m_seg < num_rows_in_segment && k_global < size_k;
                    const int route = valid ? sorted_token_ids[segment_start + m_seg] : 0;
                    const int token = topk_weights ? route : route / topk;
                    const T* src = input + (size_t)token * size_k + k_global;
                    *reinterpret_cast<VecT*>(dst) = valid ? *reinterpret_cast<const VecT*>(src) : zero_vec;
                }
            }
#if __CUDA_ARCH__ >= 800
            if constexpr (lanes <= 16 && ColumnTiles == 4)
                asm volatile("cp.async.commit_group;" ::: "memory");
#endif

            // Each group reads its compressed rows directly. Staging whole
            // blocks per lane would duplicate both loads and shared writes.
            const size_t k_offset = (k_base / qk) * block_size_bytes;
            constexpr int groups = BLOCK_THREADS / lanes;
            #pragma unroll 1
            for (int row = threadIdx.y; row < cols; row += groups) {
                if (ColumnTiles == 4 || n_base + row < size_n) {
                    const uint8_t* src = expert_w + (n_base + row) * expert_w_row_stride_bytes + k_offset;
#ifndef NO_BF16_KERNEL
                    if constexpr (lanes == 16)
                        unpack_q6(B_sh + row * stride, reinterpret_cast<const block_q6_K*>(src));
                    else if constexpr (lanes == 8)
                        unpack_k_block(B_sh + row * stride, reinterpret_cast<const block_q_t*>(src));
                    else
#endif
                        dequantize_block_warp(B_sh + row * stride, src, gguf_dtype);
                }
            }
#if __CUDA_ARCH__ >= 800
            if constexpr (lanes <= 16 && ColumnTiles == 4)
                asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
            __syncthreads();

            // Inner WMMA Loop
            // A_sh and B_sh are now dequantized and in shared mem
            // We loop over the K-dim (now `qk`) using the hardware `WMMA_K`
            #pragma unroll
            for (int k_tile = 0; k_tile < qk; k_tile += WMMA_K) {
                fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, T, row_major> af;
                const int m = warp_m_idx * WMMA_M;
                load_matrix_sync(af, A_sh + m * stride + k_tile, stride);
                #pragma unroll
                for (int j = 0; j < ColumnTiles; ++j) {
                    fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, T, col_major> bf;
                    const int n = (warp_n_idx * ColumnTiles + j) * WMMA_N;
                    load_matrix_sync(bf, B_sh + n * stride + k_tile, stride);
                    mma_sync(c_frag[j], af, bf, c_frag[j]);
                }
            }
            // All warps must finish reading the input tile before any warp replaces it.
            __syncthreads();
        } // end k_base loop

        // Reuse the input tile storage after the final K step.
        static_assert((rows + cols) * stride * sizeof(T) >= rows * cols * sizeof(float));
        #pragma unroll
        for (int j = 0; j < ColumnTiles; ++j) {
            const int m = warp_m_idx * WMMA_M;
            const int n = (warp_n_idx * ColumnTiles + j) * WMMA_N;
            store_matrix_sync(C_sh + m * cols + n, c_frag[j], cols, mem_row_major);
        }
        __syncthreads();

        // Store four adjacent channels with each route and scale lookup.
        if constexpr (lanes <= 16 && Tiles == 2) {
            if (size_n % 4 == 0 && reinterpret_cast<uintptr_t>(output) % 16 == 0) {
                #pragma unroll
                for (int i = threadId * 4; i < rows * cols; i += BLOCK_THREADS * 4) {
                    int m_seg = m_base + i / cols;
                    int n_global = n_base + i % cols;
                    if (m_seg < num_rows_in_segment && n_global < size_n && segment_start + m_seg < size_m) {
                        int token = sorted_token_ids[segment_start + m_seg];
                        float4 val = *reinterpret_cast<const float4*>(C_sh + i);
                        if (topk_weights) {
                            float w = topk_weights[token];
                            val = make_float4(val.x*w, val.y*w, val.z*w, val.w*w);
                        }
                        *reinterpret_cast<float4*>(output + (size_t)token * size_n + n_global) = val;
                    }
                }
                __syncthreads();
                continue;
            }
        }
        // Cooperative Store to Global
        const int C_ELEMS_PER_BLOCK = rows * cols;
        #pragma unroll
        for (int i = threadId; i < C_ELEMS_PER_BLOCK; i += BLOCK_THREADS) {
            int m_local_c = i / cols;
            int n_local_c = i % cols;
            int m_seg = m_base + m_local_c;
            int n_global = n_base + n_local_c;

            if (m_seg < num_rows_in_segment && n_global < size_n) {
                int token_pair_index = segment_start + m_seg;
                if (token_pair_index < size_m) {
                    int token_index = sorted_token_ids[token_pair_index];
                    float val = C_sh[m_local_c * cols + n_local_c];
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

// BF16 K-quant tiles use 99 KiB at 64x128 and 66 KiB at 64x64. Fall back
// to 32x32 when neither fits in per-block shared memory.
static bool can_use_large_tile(int bytes) {
    int device, capacity;
    return cudaGetDevice(&device) == cudaSuccess &&
           cudaDeviceGetAttribute(&capacity, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess &&
           capacity >= bytes;
}

template<typename T>
static void launch_prefill(
    const void* input, const uint8_t* weights, const int32_t* sorted_token_ids,
    const int32_t* expert_offsets, const float* topk_weights, float* output,
    int num_experts, int topk, int size_m, int size_n, int size_k,
    int gguf_type, cudaStream_t stream) {
    // Parallelize long expert segments without reading routing counts on the host.
    const int tiles = CEILDIV(size_m, num_experts * M_BLK);
    // Group columns of the same expert for activation reuse. Schedule
    // extra row tiles so heavily routed experts can use more than one SM
    // per column tile, even when the mean segment is short.
    auto grid_for = [&](int width, bool packed) {
        const int columns = CEILDIV(size_n, width);
        const int depth = CEILDIV(tiles, min(width / N_BLK, 2));
        return packed ? dim3(columns, min(depth * 4, 32), num_experts)
                      : dim3(num_experts, columns, min(depth, 16));
    };
#define LAUNCH(TYPE, QK, BLOCK, LANES) \
    case TYPE: { \
        constexpr int bytes = (M_BLK + N_BLK) * (QK + 8) * sizeof(T); \
        constexpr bool packed = std::is_same_v<T, nv_bfloat16> && (TYPE == 1 || TYPE == 4 || TYPE == 5) && QK == 256; \
        constexpr int lanes = packed ? (TYPE == 5 ? 16 : 8) : LANES; \
        const dim3 grid = grid_for(N_BLK, packed); \
        const dim3 block(lanes, WARPS_PER_BLOCK * 32 / lanes); \
        if constexpr (std::is_same_v<T, nv_bfloat16> && (TYPE == 1 || TYPE == 4 || TYPE == 5)) { \
            auto wide = moe_gemm_gguf_prefill_kernel<T, QK, BLOCK, lanes, TYPE, 2, 4>; \
            if (size_m >= num_experts * 64 && size_n % 128 == 0 && can_use_large_tile(3 * bytes) && \
                cudaFuncSetAttribute(wide, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * bytes) == cudaSuccess) { \
                const dim3 big_grid = grid_for(128, packed); \
                wide<<<big_grid, dim3(lanes, 256 / lanes), 3 * bytes, stream>>>( \
                    static_cast<const T*>(input), weights, sorted_token_ids, expert_offsets, \
                    topk_weights, output, num_experts, topk, size_m, size_n, size_k); \
                break; \
            } \
            auto large = moe_gemm_gguf_prefill_kernel<T, QK, BLOCK, lanes, TYPE, 2>; \
            if (size_m >= num_experts * (packed ? 32 : 64) && size_n % 64 == 0 && can_use_large_tile(2 * bytes) && \
                cudaFuncSetAttribute(large, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * bytes) == cudaSuccess) { \
                const dim3 big_grid = grid_for(64, packed); \
                large<<<big_grid, dim3(lanes, 256 / lanes), 2 * bytes, stream>>>( \
                    static_cast<const T*>(input), weights, sorted_token_ids, expert_offsets, \
                    topk_weights, output, num_experts, topk, size_m, size_n, size_k); \
                break; \
            } \
        } \
        moe_gemm_gguf_prefill_kernel<T, QK, BLOCK, lanes, TYPE, 1><<<grid, block, bytes, stream>>>( \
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
        LAUNCH(10, QK_IQ1_S, block_iq1_s, 32)
        LAUNCH(11, QK_IQ4_NL, block_iq4_nl, 32)
        LAUNCH(12, QK_IQ3_S, block_iq3_s, 32)
        LAUNCH(13, QK_IQ2_S, block_iq2_s, 32)
        LAUNCH(14, QK_IQ1_M, block_iq1_m, 32)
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

// Store the BF16 input to the grouped down projection in one pass.
__global__ void gguf_prefill_swiglu(const float* gate, const float* up,
                                    nv_bfloat16* out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float g = gate[i];
        out[i] = __float2bfloat16(up[i] * (g / (1.f + expf(-g))));
    }
}

extern "C" int gguf_prefill_swiglu_bf16(const float* gate, const float* up,
                                        nv_bfloat16* out, int count, cudaStream_t stream) {
    gguf_prefill_swiglu<<<(count - 1) / 256 + 1, 256, 0, stream>>>(gate, up, out, count);
    return cudaGetLastError();
}

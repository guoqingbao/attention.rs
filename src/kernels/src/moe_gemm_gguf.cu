/**
 * @brief CUDA kernel for Mixture-of-Experts (MoE) GEMM using GGUF quantized weights.
 *
 * This kernel performs a dot-product between quantized input tokens and
 * quantized expert weight matrices, accumulating into float outputs.
 * It supports per-token top-k weighting and tiling along the K dimension
 * for efficient vectorized execution.
 *
 * Copyright (c) 2025, Guoqing Bao.  All rights reserved.
 *
 * This CUDA kernel is developed for xInfer (vLLM.rs) project:
 * https://github.com/guoqingbao/attention.rs/tree/main/src/kernels/src/moe_gemm_gguf.cu
 *
 * Notes:
 * - Each warp computes a dot-product for one output row per token.
 * - Each warp reads its own packed weights directly.
 * - Per-lane accumulators are reduced via warp-level sum to get final float output.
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
#include <type_traits>
#include <cassert>
#include "attention/attention_dtypes.h"
#include "attention/attention_utils.cuh"
constexpr int MATRIX_ROW_PADDING = 512;

constexpr int pad(int size, int padding) {
    if (padding == 0) return size;  // avoid divide-by-zero
    return ((size + padding - 1) / padding) * padding;
}

// Optional helper if you want ceil division explicitly
constexpr int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

namespace vllm {
    __forceinline__ __device__ void from_float(half& out, float in) {
        out = __float2half(in);
    }
} // namespace vllm

/*
* Template Parameters:
 * @tparam T                 Type of output elements (float, half, etc.)
 * @tparam qk                Quantization block size for weights (e.g., 32)
 * @tparam qi                Quantization block size for inputs (e.g., 32)
 * @tparam block_q_t         Type of quantized weight block (e.g., block_q8_0)
 * @tparam vdr               Vectorization factor (number of elements per lane)
 * @tparam vec_dot_q_cuda    Function for computing vectorized dot-product between quantized blocks
 *
 * Kernel Parameters:
 * @param all_weights         Pointer to all expert weight matrices, [num_experts, N, K] (quantized)
 * @param all_inputs          Pointer to all input tokens, [M_total, K] (quantized)
 * @param sorted_token_ids    Sorted token indices for batch processing
 * @param expert_ids          Expert ID for each token
 * @param topk_weights        Optional top-k MoE weight per token
 * @param all_outputs         Output buffer [M_total, N] (float)
 * @param num_experts         Number of experts
 * @param topk                Top-k experts selected per token
 * @param size_m              Number of tokens processed (M dimension)
 * @param size_n              Output feature dimension (N dimension)
 * @param size_k              Input feature dimension (K dimension)
 * @param k_padded            Padded K dimension for GGUF stride
*/
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__global__ void moe_gemm_gguf_kernel(
    const void * __restrict__ all_weights,       // [num_experts, N, K] (quantized)
    const void * __restrict__ all_inputs,        // [M_total, K] (quantized, M_total is total tokens)
    const int32_t* __restrict__ sorted_token_ids,// [M] (M = num tokens processed)
    const int32_t* __restrict__ expert_ids,      // [M]
    const float* __restrict__ topk_weights,      // [M]
    float * __restrict__ all_outputs,            // [M_total, N] (float)
    int num_experts,
    int topk,
    int size_m, int size_n, int size_k, // M, N, K are the logical dims
    int k_padded // Padded K-dim for GGUF stride
) {
    const int laneId = threadIdx.x;
    const int wrapId = threadIdx.y;
    const int nWraps = blockDim.y;
    const int row = blockIdx.x * nWraps + wrapId; // This is the 'n' dimension (output row)
    const int m_idx = blockIdx.y + blockIdx.z * gridDim.y;
    
    // This block computes the dot product for `output[token_id][n_row]`
    
    if (row >= size_n || m_idx >= size_m) {
        return;
    }

    // strides
    const size_t weight_expert_stride_bytes = (size_t)(size_n * size_k) / qk * sizeof(block_q_t);
    const size_t input_task_stride_bytes    = (size_t)k_padded / QK8_1 * sizeof(block_q8_1);
    const size_t output_task_stride_elems   = (size_t)size_n;

    const int token_id = sorted_token_ids[m_idx]; // The *actual* row in input/output tensors
    const int expert = expert_ids[m_idx];
    
    // If expert is invalid, this token does not participate.
    if (expert < 0 || expert >= num_experts) return;

    // Get the scaling factor for this token/expert pair
    const float scale = (topk_weights) ? topk_weights[token_id] : 1.0f;

    const block_q_t * __restrict__ w_expert =
        (const block_q_t *)((const char *)all_weights + (size_t)expert * weight_expert_stride_bytes);

    const int input_index = topk_weights ? token_id : (token_id / topk);
    const block_q8_1 * __restrict__ y_ptr =
        (const block_q8_1 *)((const char *)all_inputs + (size_t)input_index * input_task_stride_bytes);

    // dot-product tiling along k
    const int blocks_per_row_x = size_k / qk;
    const int blocks_per_iter  = vdr * WARP_SIZE / qi; // no nwarps factor: one warp per batch item

    // Each packed block is used by just one warp. Load its fields
    // directly to avoid a shared memory copy and block barrier.
    const block_q_t* w_row = w_expert + row * blocks_per_row_x;

    // accumulators for rows_per_block rows (usually 1)
    float acc = 0.0f;

    #pragma unroll
    for (int kbx = laneId / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (laneId % (qi / vdr));
        acc += vec_dot_q_cuda(
            &w_row[kbx],
            &y_ptr[kby],
            kqs);
    }

    float v = warp_reduce_sum(acc) * scale;
    if (laneId == 0) {
        float * __restrict__ out_ptr =
            all_outputs + ((size_t)token_id) * output_task_stride_elems;
        out_ptr[row] = v;
    }
}


#define LAUNCH_MOE_GGUF(qk, qi, block_q_t, vdr, vec_dot_q_cuda) \
    moe_gemm_gguf_kernel<qk, qi, block_q_t, vdr, vec_dot_q_cuda> \
        <<<grid_dim, block_dim, 0, stream>>>(\
        weights, y_q8_1,\
        sorted_token_ids, expert_ids, topk_weights,\
        outputs,\
        num_experts, topk,\
        size_m, size_n, size_k,\
        kx_padded\
    );\


extern "C" void moe_gemm_gguf(
    const float* inputs, //must be float
    const void* weights,
    const int32_t* sorted_token_ids,
    const int32_t* expert_ids,
    const float* topk_weights,
    float* outputs,
    int num_experts,
    int topk,
    int size_m,         // M (num tokens to process)
    int size_n,         // N (output dim)
    int size_k,         // K (input dim)
    int quant_type,     // Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5,
    cudaStream_t stream
) {
    const int QUANTIZE_BLOCK_SIZE = CUDA_QUANTIZE_BLOCK_SIZE;
    const int kx_padded = pad(size_k, MATRIX_ROW_PADDING);
    const int num_blocks = ceil_div(kx_padded, QUANTIZE_BLOCK_SIZE);
    int m = topk_weights ? size_m : size_m / topk;
    // A long prefill can exceed the CUDA grid.y limit for IQ formats
    // without a grouped kernel. Keep the original token indices for routing.
    constexpr int max_grid_y = 65535;
    const size_t row_bytes = (kx_padded / QK8_1) * sizeof(block_q8_1);
    void* y_q8_1 = nullptr;
    cudaMallocAsync(&y_q8_1, m * row_bytes, stream);
    for (int base = 0; base < m; base += max_grid_y) {
        const dim3 grid_quant(num_blocks, min(m - base, max_grid_y));
        quantize_q8_1<<<grid_quant, QUANTIZE_BLOCK_SIZE, 0, stream>>>(
            inputs + (size_t)base * size_k, static_cast<uint8_t*>(y_q8_1) + base * row_bytes,
            size_k, kx_padded);
    }

    const int nWraps = 4;
    const int slices = ceil_div(size_m, max_grid_y);
    dim3 grid_dim(ceil_div(size_n, nWraps), ceil_div(size_m, slices), slices);
    dim3 block_dim(WARP_SIZE, nWraps, 1);

    //Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5,
    switch (quant_type) {
        case 0: // Q8_0
        {
            LAUNCH_MOE_GGUF(QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1);
            break;
        }
        case 1: // Q4K
        {
            LAUNCH_MOE_GGUF(QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1);
            break;
        }
        case 2: // Q2_K
        {
            LAUNCH_MOE_GGUF(QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1);
            break;
        }
        case 3: // Q3_K
        {
            LAUNCH_MOE_GGUF(QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1);
            break;
        }
        case 4: // Q5_K
        {
            LAUNCH_MOE_GGUF(QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1);
            break;
        }
        case 5: // Q6K
        {
            LAUNCH_MOE_GGUF(QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1);
            break;
        }
        case 6: // IQ2_XXS
        {
            LAUNCH_MOE_GGUF(QK_IQ2_XXS, QI_IQ2_XXS, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1);
            break;
        }
        case 7: // IQ2_XS
        {
            LAUNCH_MOE_GGUF(QK_IQ2_XS, QI_IQ2_XS, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1);
            break;
        }
        case 8: // IQ3_XXS
        {
            LAUNCH_MOE_GGUF(QK_IQ3_XXS, QI_IQ3_XXS, block_iq3_xxs, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1);
            break;
        }
        case 9: // IQ4_XS
        {
            LAUNCH_MOE_GGUF(QK_IQ4_XS, QI_IQ4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1);
            break;
        }
        case 10: // IQ1_S
        {
            LAUNCH_MOE_GGUF(QK_IQ1_S, QI_IQ1_S, block_iq1_s, VDR_IQ1_S_Q8_1_MMVQ, vec_dot_iq1_s_q8_1);
            break;
        }
        case 11: // IQ4_NL
        {
            LAUNCH_MOE_GGUF(QK_IQ4_NL, QI_IQ4_NL, block_iq4_nl, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1);
            break;
        }
        case 12: // IQ3_S
        {
            LAUNCH_MOE_GGUF(QK_IQ3_S, QI_IQ3_S, block_iq3_s, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1);
            break;
        }
        case 13: // IQ2_S
        {
            LAUNCH_MOE_GGUF(QK_IQ2_S, QI_IQ2_S, block_iq2_s, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1);
            break;
        }
        case 14: // IQ1_M
        {
            LAUNCH_MOE_GGUF(QK_IQ1_M, QI_IQ1_M, block_iq1_m, VDR_IQ1_M_Q8_1_MMVQ, vec_dot_iq1_m_q8_1);
            break;
        }
        default:
            break;
    }
    cudaFreeAsync(y_q8_1, stream);
}

// Qwen4 GGUF verification. Each warp consumes the same activation for both
// projections and writes only the SiLU product. Keep the indexed GEMV's
// per-lane accumulation and reduction order for both K-quant formats.
namespace {
template<class Block, vec_dot_q_cuda_t Dot>
__global__ void expert_gate_up(const Block* gate, const Block* up, const block_q8_1* x,
                               const unsigned* ids, float* mid, int experts) {
    const int route = blockIdx.y;
    const int col = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const unsigned expert = ids[route];
    if (expert >= experts) {
        if (!lane) mid[route * 512 + col] = 0.f;
        return;
    }
    const int row = expert * 512 + col;
    float a = 0.f, b = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = 2 * i + lane / 16;
        const int offset = row * 8 + k;
        const block_q8_1* input = x + (route / 8) * 64 + k * 8;
        a += Dot(gate + offset, input, 2 * (lane % 16));
        b += Dot(up + offset, input, 2 * (lane % 16));
    }
    a = warp_reduce_sum(a);
    b = warp_reduce_sum(b);
    if (!lane) mid[route * 512 + col] = b * (a / (1.f + expf(-a)));
}

template<class Block, int Lanes, vec_dot_q_cuda_t Dot>
__global__ void expert_down(const Block* down, const block_q8_1* x, const unsigned* ids,
                            const float* scores, float* out, int experts) {
    const int route = blockIdx.y;
    const int col = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const unsigned expert = ids[route];
    float sum = 0.f;
    if (expert < experts) {
        const int row = expert * 2048 + col;
        #pragma unroll
        for (int k = lane / Lanes; k < 2; k += 32 / Lanes)
            sum += Dot(down + row * 2 + k, x + route * 16 + 8 * k, (32 / Lanes) * (lane % Lanes));
        sum = warp_reduce_sum(sum) * scores[route];
    }
    if (!lane) out[route * 2048 + col] = sum;
}
} // namespace

extern "C" int qwen4_gguf_experts(const float* x, const void* gate, const void* up, const void* down,
                                  const unsigned* ids, const float* scores, float* mid, void* scratch,
                                  float* out, int tokens, int experts, int gate_fmt, int down_fmt,
                                  cudaStream_t stream) {
    static_assert(CUDA_QUANTIZE_BLOCK_SIZE == 256 && sizeof(block_q8_1) == 36);
    const int routes = tokens * 8;
    auto* q = static_cast<block_q8_1*>(scratch);
    quantize_q8_1<<<dim3(8, tokens), 256, 0, stream>>>(x, q, 2048, 2048);
    const dim3 grid(128, routes);
    if (gate_fmt == 1)
        expert_gate_up<block_q4_K, vec_dot_q4_K_q8_1><<<grid, 128, 0, stream>>>(
            (const block_q4_K*)gate, (const block_q4_K*)up, q, ids, mid, experts);
    else
        expert_gate_up<block_q5_K, vec_dot_q5_K_q8_1><<<grid, 128, 0, stream>>>(
            (const block_q5_K*)gate, (const block_q5_K*)up, q, ids, mid, experts);
    quantize_q8_1<<<dim3(2, routes), 256, 0, stream>>>(mid, q, 512, 512);
    if (down_fmt == 4)
        expert_down<block_q5_K, 16, vec_dot_q5_K_q8_1><<<dim3(512, routes), 128, 0, stream>>>(
            (const block_q5_K*)down, q, ids, scores, out, experts);
    else
        expert_down<block_q6_K, 32, dot_q6_blocks<true>><<<dim3(512, routes), 128, 0, stream>>>(
            (const block_q6_K*)down, q, ids, scores, out, experts);
    return cudaGetLastError();
}

// Reuse each BF16 activation load for the FP32 router and the expert input.
// One block computes a logit. Only the first expert writes the converted row.
namespace {
__global__ void gguf_route_input(const __nv_bfloat16* x, const float* gate,
                                 float* input, float* logits) {
    const int expert = blockIdx.x;
    const int token = blockIdx.y;
    const int tid = threadIdx.x;
    const int offset = token * 2048 + tid * 8;
    const uint4 packed = *reinterpret_cast<const uint4*>(x + offset);
    const auto* elems = reinterpret_cast<const __nv_bfloat16*>(&packed);
    const float4* w = reinterpret_cast<const float4*>(gate + expert * 2048 + tid * 8);
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float4 weights = w[i];
        const float4 values = make_float4(__bfloat162float(elems[i*4]), __bfloat162float(elems[i*4+1]),
                                          __bfloat162float(elems[i*4+2]), __bfloat162float(elems[i*4+3]));
        sum += weights.x * values.x;
        sum += weights.y * values.y;
        sum += weights.z * values.z;
        sum += weights.w * values.w;
        if (expert == 0) reinterpret_cast<float4*>(input + offset)[i] = values;
    }
    __shared__ float partial[8];
    sum = warp_reduce_sum(sum);
    if (tid % 32 == 0) partial[tid / 32] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = warp_reduce_sum(tid < 8 ? partial[tid] : 0.f);
        if (tid == 0) logits[token * 256 + expert] = sum;
    }
}
} // namespace

extern "C" int qwen4_gguf_router(const __nv_bfloat16* x, const float* gate, float* input,
                                 float* logits, int tokens, cudaStream_t stream) {
    gguf_route_input<<<dim3(256, tokens), 256, 0, stream>>>(x, gate, input, logits);
    return cudaGetLastError();
}

// One CTA per prefill row. Contiguous vector accesses avoid computing
// broadcast strides per channel for the shared-expert gate.
namespace {
template<bool Gate>
__global__ void prefill_row(const uint4* x, const __nv_bfloat16* scale, void* dst) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    uint4 packed = x[i];
    auto* values = reinterpret_cast<__nv_bfloat16*>(&packed);
    if constexpr (Gate) {
        const float g = __bfloat162float(scale[blockIdx.x]);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            values[j] = __float2bfloat16(g * __bfloat162float(values[j]));
        static_cast<uint4*>(dst)[i] = packed;
    } else {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            auto* v = values + 4*j;
            static_cast<float4*>(dst)[i*2+j] = make_float4(
                __bfloat162float(v[0]), __bfloat162float(v[1]),
                __bfloat162float(v[2]), __bfloat162float(v[3]));
        }
    }
}
} // namespace

extern "C" int qwen4_prefill_row(const uint4* x, const __nv_bfloat16* scale, void* dst,
                                 int rows, cudaStream_t stream) {
    if (scale) prefill_row<true><<<rows, 256, 0, stream>>>(x, scale, dst);
    else prefill_row<false><<<rows, 256, 0, stream>>>(x, nullptr, dst);
    return cudaGetLastError();
}

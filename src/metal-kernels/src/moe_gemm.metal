#include "metal_dtype.metal"
#include <metal_stdlib>

using namespace metal;

// MoE GEMM kernel for Metal
//
// Computes: output[m, n] = input[token_id, :] @ weight[expert_id, n, :]^T
// Each sorted route scatters back to its original token * topk + slot.
// Gate/up reads token_id / topk. Weighted down reads the full route index.
//
// Optionally applies topk_weights for weighted accumulation in the down
// projection pass.
//
// Weight layout: [num_experts, N, K] (row-major per expert, N output rows each of K elements)
// Input layout:  [num_input_tokens, K]
// Output layout: [size_m, N]

#define WARP_SIZE 32

// GEMV kernel: one simdgroup per output element (m, n).
// Grid: (N, size_m, 1), threads_per_group: 32
template <typename T>
[[kernel]] void moe_gemv_kernel(
    device const T       *input           [[ buffer(0) ]],   // [num_input_tokens, K]
    device const T       *weights         [[ buffer(1) ]],   // [num_experts, N, K]
    device const int     *sorted_token_ids[[ buffer(2) ]],
    device const int     *expert_ids      [[ buffer(3) ]],
    device const float   *topk_weights    [[ buffer(4) ]],   // nullable
    device       T       *output          [[ buffer(5) ]],   // [size_m, N]
    constant     int     &num_experts     [[ buffer(6) ]],
    constant     int     &topk            [[ buffer(7) ]],
    constant     int     &size_m          [[ buffer(8) ]],
    constant     int     &size_n          [[ buffer(9) ]],
    constant     int     &size_k          [[ buffer(10) ]],
    constant     int     &has_topk_weights[[ buffer(11) ]],
    uint3 gid            [[ threadgroup_position_in_grid ]],
    uint  lane_id        [[ thread_index_in_simdgroup ]]
) {
    int n_out = gid.x;
    int m_out = gid.y;

    if (n_out >= size_n || m_out >= size_m) return;

    int token_id = sorted_token_ids[m_out];
    int expert_id = expert_ids[m_out];

    int input_token = has_topk_weights ? token_id : token_id / topk;

    if (expert_id < 0 || expert_id >= num_experts) {
        if (lane_id == 0) {
            output[long(token_id) * size_n + n_out] = T(0);
        }
        return;
    }

    device const T* x_ptr = input + input_token * size_k;
    device const T* w_ptr = weights + ((long)expert_id * size_n + n_out) * size_k;

    float sum_f = 0.0f;

    // Each lane processes elements stride WARP_SIZE apart, 4 at a time
    for (int k = lane_id * 4; k < size_k; k += WARP_SIZE * 4) {
        if (k + 3 < size_k) {
            float4 xv = float4(
                float(x_ptr[k]),   float(x_ptr[k+1]),
                float(x_ptr[k+2]), float(x_ptr[k+3])
            );
            float4 wv = float4(
                float(w_ptr[k]),   float(w_ptr[k+1]),
                float(w_ptr[k+2]), float(w_ptr[k+3])
            );
            sum_f += dot(xv, wv);
        } else {
            for (int i = 0; i < 4 && k + i < size_k; ++i) {
                sum_f += float(x_ptr[k+i]) * float(w_ptr[k+i]);
            }
        }
    }

    sum_f = simd_sum(sum_f);

    if (lane_id == 0) {
        if (has_topk_weights != 0) {
            float tw = topk_weights[token_id];
            output[long(token_id) * size_n + n_out] = T(sum_f * tw);
        } else {
            output[long(token_id) * size_n + n_out] = T(sum_f);
        }
    }
}

// GEMM kernel using simdgroup_matrix for larger M.
// Uses tiled approach: BLOCK_M x BLOCK_N output tile per threadgroup.
// Grid: (ceil(N/BLOCK_N), ceil(size_m/BLOCK_M) + num_experts - 1, 1)
template <typename T, int BLOCK_M, int BLOCK_N, int BLOCK_K>
[[kernel]] void moe_gemm_kernel(
    device const T       *input           [[ buffer(0) ]],
    device const T       *weights         [[ buffer(1) ]],
    device const int     *sorted_token_ids[[ buffer(2) ]],
    device const int     *expert_ids      [[ buffer(3) ]],
    device const float   *topk_weights    [[ buffer(4) ]],
    device       T       *output          [[ buffer(5) ]],
    constant     int     &num_experts     [[ buffer(6) ]],
    constant     int     &topk            [[ buffer(7) ]],
    constant     int     &size_m          [[ buffer(8) ]],
    constant     int     &size_n          [[ buffer(9) ]],
    constant     int     &size_k          [[ buffer(10) ]],
    constant     int     &has_topk_weights[[ buffer(11) ]],
    uint3 gid            [[ threadgroup_position_in_grid ]],
    uint  lane_id        [[ thread_index_in_simdgroup ]]
) {
    // Every run of one expert inside a route tile has a unique key.
    // Keys are monotone, so one lower_bound replaces the Cartesian product
    // of all experts and all route tiles. Empty experts leave harmless gaps.
    const int tile = int(gid.y);
    int lo = 0, hi = size_m;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        const int expert = expert_ids[mid];
        if (expert >= 0 && expert + mid / BLOCK_M < tile) lo = mid + 1;
        else hi = mid;
    }
    if (lo == size_m) return;
    const int target_expert = expert_ids[lo];
    if (target_expert < 0 || target_expert >= num_experts ||
        target_expert + lo / BLOCK_M != tile) return;

    const int tid = int(lane_id);
    const int row = lo + tid;
    const bool valid = row < size_m && row / BLOCK_M == lo / BLOCK_M &&
                       expert_ids[row] == target_expert;
    const int token_id = valid ? sorted_token_ids[row] : -1;
    const int input_row = valid ? (has_topk_weights ? token_id : token_id / topk) : -1;
    const int global_col_base = gid.x * BLOCK_N;
    const int col = global_col_base + tid;

    threadgroup T s_a[BLOCK_M][BLOCK_K];
    threadgroup T s_b[BLOCK_N][BLOCK_K];
    simdgroup_matrix<float, 8, 8> acc[BLOCK_M/8][BLOCK_N/8];
    for (int i = 0; i < BLOCK_M/8; ++i) {
        for (int j = 0; j < BLOCK_N/8; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (int k = 0; k < size_k; k += BLOCK_K) {
        // Lanes read adjacent K values. Share one route lookup per lane.
        const int gc = k + tid;
        for (int i = 0; i < BLOCK_M; ++i) {
            const int r = simd_shuffle(input_row, i);
            s_a[i][tid] = r >= 0 && gc < size_k ? input[long(r) * size_k + gc] : T(0);
        }
        const long base = (long(target_expert) * size_n + global_col_base) * size_k;
        const bool full = global_col_base + BLOCK_N <= size_n && k + BLOCK_K <= size_k;
        if (!full) {
            for (int i = 0; i < BLOCK_N; ++i) {
                s_b[i][tid] = global_col_base + i < size_n && gc < size_k
                    ? weights[base + long(i) * size_k + gc] : T(0);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int step = 0; step < BLOCK_K; step += 8) {
            simdgroup_matrix<T, 8, 8> b[BLOCK_N/8];
            for (int j = 0; j < BLOCK_N/8; ++j) {
                if (full) {
                    simdgroup_load(b[j], weights + base + long(j * 8) * size_k + k + step,
                                   size_k, ulong2(0,0), true);
                } else {
                    simdgroup_load(b[j], &s_b[j * 8][step], BLOCK_K, ulong2(0,0), true);
                }
            }
            for (int i = 0; i < BLOCK_M/8; ++i) {
                simdgroup_matrix<T, 8, 8> a;
                simdgroup_load(a, &s_a[i * 8][step], BLOCK_K);
                for (int j = 0; j < BLOCK_N/8; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a, b[j], acc[i][j]);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store results
    threadgroup float s_out[BLOCK_M][BLOCK_N];

    #pragma unroll
    for (int row_tile = 0; row_tile < BLOCK_M/8; ++row_tile) {
        #pragma unroll
        for (int col_tile = 0; col_tile < BLOCK_N/8; ++col_tile) {
            simdgroup_store(acc[row_tile][col_tile], &s_out[row_tile * 8][col_tile * 8], BLOCK_N, ulong2(0,0), false);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scatter routes in their original order, with coalesced output stores.
    const float tw = valid && has_topk_weights ? topk_weights[token_id] : 1.0f;
    for (int i = 0; i < BLOCK_M; ++i) {
        const int dst = simd_shuffle(token_id, i);
        const float weight = simd_shuffle(tw, i);
        if (dst >= 0 && col < size_n) {
            output[long(dst) * size_n + col] = T(s_out[i][tid] * weight);
        }
    }
}

// Instantiations: GEMV
template [[host_name("moe_gemv_half")]] [[kernel]]
void moe_gemv_kernel<half>(
    device const half*, device const half*,
    device const int*, device const int*, device const float*,
    device half*,
    constant int&, constant int&, constant int&,
    constant int&, constant int&, constant int&,
    uint3, uint);

#if defined(__HAVE_BFLOAT__)
template [[host_name("moe_gemv_bfloat16")]] [[kernel]]
void moe_gemv_kernel<bfloat16_t>(
    device const bfloat16_t*, device const bfloat16_t*,
    device const int*, device const int*, device const float*,
    device bfloat16_t*,
    constant int&, constant int&, constant int&,
    constant int&, constant int&, constant int&,
    uint3, uint);
#endif

// Instantiations: GEMM 32x32x32
template [[host_name("moe_gemm_half_32_32_32")]] [[kernel]]
void moe_gemm_kernel<half, 32, 32, 32>(
    device const half*, device const half*,
    device const int*, device const int*, device const float*,
    device half*,
    constant int&, constant int&, constant int&,
    constant int&, constant int&, constant int&,
    uint3, uint);

#if defined(__HAVE_BFLOAT__)
template [[host_name("moe_gemm_bfloat16_32_32_32")]] [[kernel]]
void moe_gemm_kernel<bfloat16_t, 32, 32, 32>(
    device const bfloat16_t*, device const bfloat16_t*,
    device const int*, device const int*, device const float*,
    device bfloat16_t*,
    constant int&, constant int&, constant int&,
    constant int&, constant int&, constant int&,
    uint3, uint);
#endif
// Instantiations: GEMM 8x32x32
template [[host_name("moe_gemm_half_8_32_32")]] [[kernel]]
void moe_gemm_kernel<half, 8, 32, 32>(
    device const half*, device const half*,
    device const int*, device const int*, device const float*,
    device half*,
    constant int&, constant int&, constant int&,
    constant int&, constant int&, constant int&,
    uint3, uint);

#if defined(__HAVE_BFLOAT__)
template [[host_name("moe_gemm_bfloat16_8_32_32")]] [[kernel]]
void moe_gemm_kernel<bfloat16_t, 8, 32, 32>(
    device const bfloat16_t*, device const bfloat16_t*,
    device const int*, device const int*, device const float*,
    device bfloat16_t*,
    constant int&, constant int&, constant int&,
    constant int&, constant int&, constant int&,
    uint3, uint);
#endif

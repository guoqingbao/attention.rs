// MoE GEMM/GEMV kernel for GGUF quantized weights on Metal.
//
// The Rust dispatcher uses GEMV for both decode and prefill. The legacy
// tiled kernel below assumes a single expert for a full tile, which sorted
// routes do not guarantee.
//
// Weight layout: [num_experts, N, K/qk * block_size_bytes] (packed GGUF)
// Input layout:  [num_input_tokens, K] (half, bfloat16 or float)
// Output layout: [size_m, N] (float)
//
// Copyright (c) 2025, Guoqing Bao. All rights reserved.
// Licensed under the Apache License, Version 2.0.

#include "metal_dtype.metal"
#include "gguf_utils.metal"
#include <metal_stdlib>

using namespace metal;

#define MOE_WARP_SIZE 32

// Each table entry stores the first four values in the low nibbles
// and the next four in the high nibbles of the same bytes.
inline int iq1_value(int grid_index, int j) {
    const uint shift = 8 * (j % 4) + 4 * (j / 4);
    return int((iq1s_grid_gpu[grid_index] >> shift) & 15);
}

// A pipeline is reused across all layers with the same weight encoding.
constant int gguf_format [[function_constant(0)]];

// ============================================================
// GEMV kernel for packed Q and IQ weights
//
// Each simdgroup streams over the K dimension, dequantizing
// weight blocks on-the-fly and computing the dot product with
// the corresponding input row.
//
// Grid:  (ceil(N/columns), size_m, 1), columns = 16 for formats 6..9, else 4
// Block: (32, 4, 1) — 4 warps per threadgroup
// ============================================================

template <typename T>
[[kernel]] void moe_gguf_gemv_kernel(
    device const T            *input            [[ buffer(0) ]],   // [num_input_tokens, K]
    device const uint8_t      *weights          [[ buffer(1) ]],   // packed GGUF [num_experts, N, K/qk * block_bytes]
    device const int          *sorted_token_ids [[ buffer(2) ]],
    device const int          *expert_ids       [[ buffer(3) ]],
    device const float        *topk_weights     [[ buffer(4) ]],
    device       float        *output           [[ buffer(5) ]],   // [size_m, N] float
    constant     int          &num_experts      [[ buffer(6) ]],
    constant     int          &topk             [[ buffer(7) ]],
    constant     int          &size_m           [[ buffer(8) ]],
    constant     int          &size_n           [[ buffer(9) ]],
    constant     int          &size_k           [[ buffer(10) ]],
    constant     int          &has_topk_weights [[ buffer(11) ]],
    constant     int          &block_size_bytes [[ buffer(13) ]],
    constant     int          &qk               [[ buffer(14) ]],   // 32 for Q8_0, 256 for K-quants
    uint3 gid             [[ threadgroup_position_in_grid ]],
    uint  simd_lane_id    [[ thread_index_in_simdgroup ]],
    uint  simd_group_id   [[ simdgroup_index_in_threadgroup ]]
) {
    // The codebook formats below have eight independent 32-value groups.
    // Four columns per SIMD group keep all 32 lanes busy.
    const bool packed_iq = gguf_format >= 6 && gguf_format <= 9;
    const int column_group = int(gid.x) * 4 + int(simd_group_id);
    const int first_col = packed_iq ? 4 * column_group : column_group;
    const int m_out = int(gid.y);
    if (first_col >= size_n || m_out >= size_m) return;
    const int n_out = first_col + (packed_iq ? int(simd_lane_id / 8) : 0);

    const int token_id = sorted_token_ids[m_out];
    const int expert_id = expert_ids[m_out];
    const int input_token = has_topk_weights ? token_id : (token_id / topk);

    if (expert_id < 0 || expert_id >= num_experts) {
        if ((packed_iq ? simd_lane_id % 8 : simd_lane_id) == 0 && n_out < size_n) {
            output[long(token_id) * size_n + n_out] = 0.0f;
        }
        return;
    }

    // Input pointer for this token
    device const T *x_ptr = input + long(input_token) * long(size_k);

    // Weight pointer for this expert's row n_out
    const int blocks_per_row = size_k / qk;
    const long expert_stride = long(size_n) * blocks_per_row * long(block_size_bytes);
    device const uint8_t *w_expert = weights + long(expert_id) * expert_stride;
    device const uint8_t *w_row = w_expert + long(min(n_out, size_n - 1)) * blocks_per_row * long(block_size_bytes);

    float sum_f = 0.0f;

    // Iterate over K in chunks of qk, with each lane handling elements stride-apart
    if (gguf_format == 41) { // Q1_0, 128 weights per FP16 scale
        // One SIMD group covers one block per iteration. Adjacent lanes
        // consume opposite nibbles of the same byte, low bits first.
        const uint first = simd_lane_id * 4;
        for (int b = 0; b < blocks_per_row; ++b) {
            device const uchar *block = w_row + b * 18;
            const float d = extended::scale(block);
            const uint bits = block[2 + simd_lane_id / 2] >> (first & 7);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const float x = float(x_ptr[b * 128 + first + j]);
                sum_f = fma(x, (bits & (1u << j)) ? d : -d, sum_f);
            }
        }
    } else if (gguf_format >= 34) {
        sum_f = extended::dot_row(gguf_format, w_row, x_ptr, size_k, qk, block_size_bytes, simd_lane_id);
    } else for (int k_block = 0; k_block < int(blocks_per_row); ++k_block) {
        device const uint8_t *block_ptr = w_row + long(k_block) * long(block_size_bytes);
        int k_base = k_block * qk;

        // Dequantize and dot-product within this block
        // Each lane handles elements at stride MOE_WARP_SIZE
        // Only complete quantization blocks are stored. Each lane owns
        // one value per group of 32, in increasing K order.
        const int lane = int(simd_lane_id);
        switch (gguf_format) {
            case 0: { // Q8_0
                device const auto& blk = *reinterpret_cast<device const block_q8_0*>(block_ptr);
                sum_f += float(x_ptr[k_base + lane]) * float(blk.d) * float(blk.qs[lane]);
                break;
            }
            case 1: // Q4_K
            case 4: { // Q5_K adds a high bit for each group.
                device const half* dm = reinterpret_cast<device const half*>(block_ptr);
                device const uint8_t* scales = block_ptr + 4;
                device const uint8_t* qs = scales + K_SCALE_SIZE + (gguf_format == 4 ? 32 : 0);
                const uint high = gguf_format == 4 ? scales[K_SCALE_SIZE + lane] : 0;
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    uint8_t sc, mn;
                    get_scale_min_k4(g, scales, sc, mn);
                    const uint lo = (qs[32 * (g / 2) + lane] >> (4 * (g % 2))) & 15;
                    const uint q = lo | (((high >> g) & 1) << 4);
                    const float w = float(dm[0]) * float(sc) * float(q) - float(dm[1]) * float(mn);
                    sum_f += float(x_ptr[k_base + 32 * g + lane]) * w;
                }
                break;
            }
            case 2: { // Q2_K
                device const auto& blk = *reinterpret_cast<device const block_q2_K*>(block_ptr);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const uint sc = blk.scales[2 * g + lane / 16];
                    const uint q = (blk.qs[32 * (g / 4) + lane] >> (2 * (g % 4))) & 3;
                    const float w = float(blk.dm[0]) * float(sc & 15) * float(q)
                                  - float(blk.dm[1]) * float(sc >> 4);
                    sum_f += float(x_ptr[k_base + 32 * g + lane]) * w;
                }
                break;
            }
            // Q3_K and Q6_K fuse the final integer quant with the scaled
            // activation. Changing this contraction changes F32 output bits.
            case 3: { // Q3_K
                device const auto& blk = *reinterpret_cast<device const block_q3_K*>(block_ptr);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int i = 2 * g + lane / 16;
                    const int lo = (blk.scales[i % 8] >> (4 * (i / 8))) & 15;
                    const int hi = (blk.scales[8 + i % 4] >> (2 * (i / 4))) & 3;
                    const int sc = (lo | (hi << 4)) - 32;
                    const int q = (blk.qs[32 * (g / 4) + lane] >> (2 * (g % 4))) & 3;
                    const int value = q - ((blk.hmask[lane] & (1 << g)) ? 0 : 4);
                    const float d = float(blk.d);
                    const float val = float(value);
                    const float x = float(x_ptr[k_base + 32 * g + lane]);
                    const float coeff = float(sc);
                    sum_f = fma(d * coeff * x, val, sum_f);
                }
                break;
            }
            case 5: { // Q6_K
                device const auto& blk = *reinterpret_cast<device const block_q6_K*>(block_ptr);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int sc = blk.scales[2 * g + lane / 16];
                    const int packed = blk.ql[64 * (g / 4) + 32 * (g % 2) + lane];
                    const int lo = (packed >> (4 * ((g / 2) % 2))) & 15;
                    const int hi = (blk.qh[32 * (g / 4) + lane] >> (2 * (g % 4))) & 3;
                    const float d = float(blk.d);
                    const float val = float((lo | (hi << 4)) - 32);
                    const float x = float(x_ptr[k_base + 32 * g + lane]);
                    const float coeff = float(sc);
                    sum_f = fma(d * coeff * x, val, sum_f);
                }
                break;
            }
            case 6: { // IQ2_XXS — 256 elements per block
                device const block_iq2_xxs *blk = reinterpret_cast<device const block_iq2_xxs *>(block_ptr);
                float d_val = float(blk->d);

                {
                    const int ib = int(simd_lane_id % 8);
                    device const uint16_t *q2 = blk->qs + 4 * ib;
                    const uint32_t aux32 = uint32_t(q2[2]) | (uint32_t(q2[3]) << 16);
                    float db = d_val * (0.5f + float(aux32 >> 28)) * 0.25f;

                    for (int il = 0; il < 4; il++) {
                        uint8_t grid_idx = uint8_t((uint16_t(q2[il / 2]) >> (8 * (il % 2))) & 0xFF);
                        uint64_t grid_val = iq2xxs_grid[grid_idx];
                        const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
                        for (int j = 0; j < 8; j++) {
                            int elem = 32 * ib + 8 * il + j;
                            int k = k_base + elem;
                            if (k < size_k) {
                                uint8_t gv = uint8_t((grid_val >> (8 * j)) & 0xFF);
                                float w = db * float(gv) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                                sum_f += float(x_ptr[k]) * w;
                            }
                        }
                    }
                }
                break;
            }
            case 7: { // IQ2_XS — 256 elements per block
                device const block_iq2_xs *blk = reinterpret_cast<device const block_iq2_xs *>(block_ptr);
                float d_val = float(blk->d);

                {
                    const int ib = int(simd_lane_id % 8);
                    device const uint16_t *q2 = blk->qs + 4 * ib;
                    for (int il = 0; il < 4; il++) {
                        uint64_t grid_val = iq2xs_grid[q2[il] & 511];
                        float db = d_val * (0.5f + float((blk->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
                        const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
                        for (int j = 0; j < 8; j++) {
                            int elem = 32 * ib + 8 * il + j;
                            int k = k_base + elem;
                            if (k < size_k) {
                                uint8_t gv = uint8_t((grid_val >> (8 * j)) & 0xFF);
                                float w = db * float(gv) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                                sum_f += float(x_ptr[k]) * w;
                            }
                        }
                    }
                }
                break;
            }
            case 8: { // IQ3_XXS — 256 elements per block
                device const block_iq3_xxs *blk = reinterpret_cast<device const block_iq3_xxs *>(block_ptr);
                float d_val = float(blk->d);

                {
                    const int ib = int(simd_lane_id % 8);
                    device const uint8_t *q3 = blk->qs + 8 * ib;
                    device const uint8_t *gas_bytes = blk->qs + QK_K / 4 + 4 * ib;
                    const uint32_t aux32 = uint32_t(gas_bytes[0]) | (uint32_t(gas_bytes[1]) << 8)
                                         | (uint32_t(gas_bytes[2]) << 16) | (uint32_t(gas_bytes[3]) << 24);
                    for (int il = 0; il < 4; il++) {
                        float db = d_val * (0.5f + float(aux32 >> 28)) * 0.5f;
                        uint32_t grid1_val = iq3xxs_grid[q3[2 * il + 0]];
                        uint32_t grid2_val = iq3xxs_grid[q3[2 * il + 1]];
                        const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
                        for (int j = 0; j < 4; j++) {
                            int elem = 32 * ib + 8 * il + j;
                            int k = k_base + elem;
                            if (k < size_k) {
                                uint8_t gv = uint8_t((grid1_val >> (8 * j)) & 0xFF);
                                float w = db * float(gv) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                                sum_f += float(x_ptr[k]) * w;
                            }
                        }
                        for (int j = 0; j < 4; j++) {
                            int elem = 32 * ib + 8 * il + j + 4;
                            int k = k_base + elem;
                            if (k < size_k) {
                                uint8_t gv = uint8_t((grid2_val >> (8 * j)) & 0xFF);
                                float w = db * float(gv) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                                sum_f += float(x_ptr[k]) * w;
                            }
                        }
                    }
                }
                break;
            }
            case 9: { // IQ4_XS — 256 elements per block
                device const block_iq4_xs *blk = reinterpret_cast<device const block_iq4_xs *>(block_ptr);
                float d_val = float(blk->d);

                {
                    const int ib = int(simd_lane_id % 8);
                    int sl = (blk->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf;
                    int sh = (blk->scales_h >> (2 * ib)) & 3;
                    float db = d_val * float((sl | (sh << 4)) - 32);
                    device const uint8_t *q4 = blk->qs + 16 * ib;
                    for (int il = 0; il < 4; il++) {
                        for (int j = 0; j < 4; j++) {
                            int elem_lo = 32 * ib + 4 * il + j;
                            int k_lo = k_base + elem_lo;
                            if (k_lo < size_k) {
                                float w = db * float(kvalues_iq4nl[q4[4 * il + j] & 0xf]);
                                sum_f += float(x_ptr[k_lo]) * w;
                            }
                            int elem_hi = 32 * ib + 4 * il + j + 16;
                            int k_hi = k_base + elem_hi;
                            if (k_hi < size_k) {
                                float w = db * float(kvalues_iq4nl[q4[4 * il + j] >> 4]);
                                sum_f += float(x_ptr[k_hi]) * w;
                            }
                        }
                    }
                }
                break;
            }
            case 10: { // IQ1_S — 256 elements per block
                for (int i = int(simd_lane_id); i < qk; i += MOE_WARP_SIZE) {
                    int k = k_base + i;
                    if (k >= size_k) continue;
                    device const block_iq1_s *blk = reinterpret_cast<device const block_iq1_s *>(block_ptr);
                    int ib32 = i / 32;
                    int il = i % 32;
                    int j = il % 8;
                    int group = il / 8;
                    uint16_t h = blk->qh[ib32];
                    device const uint8_t *qs = blk->qs + 4 * ib32;
                    int grid_index = int(qs[group]) | (((h >> (3 * group)) & 7) << 8);
                    int q = iq1_value(grid_index, j);
                    float dl = float(blk->d) * float(2 * ((h >> 12) & 7) + 1);
                    float ml = dl * ((h & 0x8000) ? -1.125f : -0.875f);
                    sum_f += float(x_ptr[k]) * (dl * float(q) + ml);
                }
                break;
            }
            case 11: { // IQ4_NL — 32 elements per block
                for (int i = int(simd_lane_id); i < qk; i += MOE_WARP_SIZE) {
                    int k = k_base + i;
                    if (k >= size_k) continue;
                    device const block_iq4_nl *blk = reinterpret_cast<device const block_iq4_nl *>(block_ptr);
                    // Low nibbles encode columns 0..15, high nibbles 16..31.
                    int q = (int(blk->qs[i % 16]) >> (4 * (i / 16))) & 0xf;
                    sum_f += float(x_ptr[k]) * float(blk->d) * float(kvalues_iq4nl[q]);
                }
                break;
            }
            case 12: { // IQ3_S — 256 elements per block
                for (int i = int(simd_lane_id); i < qk; i += MOE_WARP_SIZE) {
                    int k = k_base + i;
                    if (k >= size_k) continue;
                    device const block_iq3_s *blk = reinterpret_cast<device const block_iq3_s *>(block_ptr);
                    int ib32 = i / 32;
                    int il = i % 32;
                    int l = il / 8;
                    int j = il % 8;
                    device const uint8_t *qs = blk->qs + 8 * ib32;
                    uint8_t qh = blk->qh[ib32];
                    int qidx = int(qs[2 * l + (j >= 4)]) | ((qh & kmask_iq2xs[2 * l + (j >= 4)]) ? 256 : 0);
                    uint32_t grid = iq3s_grid[qidx];
                    uint8_t gv = uint8_t((grid >> (8 * (j % 4))) & 0xff);
                    int sign = blk->signs[4 * ib32 + l] & kmask_iq2xs[j] ? -1 : 1;
                    float d = float(blk->d) * float(1 + 2 * ((blk->scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0xf));
                    sum_f += float(x_ptr[k]) * d * float(gv) * float(sign);
                }
                break;
            }
            case 13: { // IQ2_S — 256 elements per block
                for (int i = int(simd_lane_id); i < qk; i += MOE_WARP_SIZE) {
                    int k = k_base + i;
                    if (k >= size_k) continue;
                    device const block_iq2_s *blk = reinterpret_cast<device const block_iq2_s *>(block_ptr);
                    int ib32 = i / 32;
                    int il = i % 32;
                    int l = il / 8;
                    int j = il % 8;
                    device const uint8_t *qs = blk->qs + 4 * ib32;
                    uint8_t qh = blk->qh[ib32];
                    int group = il >= 16 ? 1 : 0;
                    // l already indexes all four eight-element subgroups.
                    int qidx = int(qs[l]) | ((int(qh) << (8 - 2 * l)) & 0x300);
                    uint64_t grid = iq2s_grid[qidx];
                    uint8_t gv = uint8_t((grid >> (8 * j)) & 0xff);
                    uint8_t signs = blk->qs[QK_K / 8 + 4 * ib32 + l];
                    float d = float(blk->d) * (0.5f + float(group == 0 ? (blk->scales[ib32] & 0xf) : (blk->scales[ib32] >> 4))) * 0.25f;
                    int sign = signs & kmask_iq2xs[j] ? -1 : 1;
                    sum_f += float(x_ptr[k]) * d * float(gv) * float(sign);
                }
                break;
            }
            case 14: { // IQ1_M — 256 elements per block
                for (int i = int(simd_lane_id); i < qk; i += MOE_WARP_SIZE) {
                    int k = k_base + i;
                    if (k >= size_k) continue;
                    device const block_iq1_m *blk = reinterpret_cast<device const block_iq1_m *>(block_ptr);
                    int ib32 = i / 32;
                    int il = i % 32;
                    int j = il % 8;
                    int group = il / 8;
                    device const uint8_t *qs = blk->qs + 4 * ib32;
                    uint8_t qh = blk->qh[2 * ib32 + group / 2];
                    int grid_index = int(qs[group]) | ((int(qh) << (group % 2 == 0 ? 8 : 4)) & 0x700);
                    int q = iq1_value(grid_index, j);
                    device const uint16_t *sc = reinterpret_cast<device const uint16_t *>(blk->scales);
                    uint16_t scale_bits = uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
                    float scale = float(as_type<half>(scale_bits));
                    int scale_shift = 6 * (ib32 % 2) + (il >= 16 ? 3 : 0);
                    float dl = scale * float(2 * ((sc[ib32 / 2] >> scale_shift) & 7) + 1);
                    bool negative = (group & 1) ? (qh & 0x80) : (qh & 0x08);
                    float ml = dl * (negative ? -1.125f : -0.875f);
                    sum_f += float(x_ptr[k]) * (dl * float(q) + ml);
                }
                break;
            }
            default:
                break;
        }
    }

    if (packed_iq) {
        // Keep the original eight-lane reduction order for each column.
        const float tw = has_topk_weights ? topk_weights[token_id] : 1.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = simd_shuffle(sum_f, 8 * j + int(simd_lane_id % 8));
            const float sum = simd_sum(simd_lane_id < 8 ? x : 0.0f);
            if (simd_lane_id == 0 && first_col + j < size_n) {
                output[long(token_id) * size_n + first_col + j] = sum * tw;
            }
        }
    } else {
        sum_f = simd_sum(sum_f);
        if (simd_lane_id == 0) {
            const float tw = has_topk_weights ? topk_weights[token_id] : 1.0f;
            output[long(token_id) * size_n + n_out] = sum_f * tw;
        }
    }
}


// ============================================================
// GEMM Kernel — tiled with threadgroup dequantization
//
// Uses shared memory to cache dequantized weight tiles and
// input tiles, then performs tiled multiply-accumulate.
//
// Grid:  (ceil(N/BLOCK_N), ceil(size_m/BLOCK_M), 1)
// Block: (32, 1, 1) — one simdgroup
// BLOCK_M=32, BLOCK_N=32, BLOCK_K=qk (process one quant block per K-step)
// ============================================================

constant constexpr int GEMM_BLOCK_M = 32;
constant constexpr int GEMM_BLOCK_N = 32;

template <typename T>
[[kernel]] void moe_gguf_gemm_kernel(
    device const T            *input            [[ buffer(0) ]],
    device const uint8_t      *weights          [[ buffer(1) ]],
    device const int          *sorted_token_ids [[ buffer(2) ]],
    device const int          *expert_ids       [[ buffer(3) ]],
    device const float        *topk_weights     [[ buffer(4) ]],
    device       float        *output           [[ buffer(5) ]],
    constant     int          &num_experts      [[ buffer(6) ]],
    constant     int          &topk             [[ buffer(7) ]],
    constant     int          &size_m           [[ buffer(8) ]],
    constant     int          &size_n           [[ buffer(9) ]],
    constant     int          &size_k           [[ buffer(10) ]],
    constant     int          &has_topk_weights [[ buffer(11) ]],
    constant     int          &gguf_type        [[ buffer(12) ]],
    constant     int          &block_size_bytes [[ buffer(13) ]],
    constant     int          &qk               [[ buffer(14) ]],
    uint2 gid             [[ threadgroup_position_in_grid ]],
    uint  lane_id         [[ thread_index_in_simdgroup ]]
) {
    // Output tile position
    const int col_base = int(gid.x) * GEMM_BLOCK_N;
    const int row_base = int(gid.y) * GEMM_BLOCK_M;

    // Precompute token/expert mapping for this tile's rows
    int token_ids_local[GEMM_BLOCK_M];
    int expert_ids_local[GEMM_BLOCK_M];
    int input_tokens_local[GEMM_BLOCK_M];

    for (int i = 0; i < GEMM_BLOCK_M; ++i) {
        int m = row_base + i;
        if (m < size_m) {
            int tid = sorted_token_ids[m];
            token_ids_local[i] = tid;
            expert_ids_local[i] = expert_ids[m];
            input_tokens_local[i] = has_topk_weights ? tid : (tid / topk);
        } else {
            token_ids_local[i] = 0;
            expert_ids_local[i] = -1;
            input_tokens_local[i] = 0;
        }
    }

    // Find reference expert for weight loading (sorted tokens share same expert in a tile)
    int ref_expert = -1;
    for (int i = 0; i < GEMM_BLOCK_M; ++i) {
        if (expert_ids_local[i] >= 0) {
            ref_expert = expert_ids_local[i];
            break;
        }
    }

    // Weight stride calculations
    const long blocks_per_row = long(size_k) / long(qk);
    const long expert_stride = long(size_n) * blocks_per_row * long(block_size_bytes);

    // Accumulators — use simdgroup_matrix for 8x8 tiles
    threadgroup half s_a[GEMM_BLOCK_M][32]; // input tile (max BLOCK_K=32 per step)
    threadgroup half s_b[32][GEMM_BLOCK_N]; // weight tile (dequantized)
    simdgroup_matrix<float, 8, 8> acc[GEMM_BLOCK_M / 8][GEMM_BLOCK_N / 8];

    for (int i = 0; i < GEMM_BLOCK_M / 8; ++i) {
        for (int j = 0; j < GEMM_BLOCK_N / 8; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    int tid = int(lane_id);

    // K-loop: always step 32 elements so simdgroup 8x8 MMA tiles stay full
    // even when qk < 32 (e.g. F8_E4M3 with qk = 1).
    const int k_step = 32;

    for (int k_sub_base = 0; k_sub_base < size_k; k_sub_base += k_step) {
        // Load A tile: input rows
        for (int i = 0; i < GEMM_BLOCK_M; ++i) {
            int gc = k_sub_base + tid;
            half val = half(0);
            if (expert_ids_local[i] >= 0 && gc < size_k) {
                val = static_cast<half>(float(input[long(input_tokens_local[i]) * long(size_k) + gc]));
            }
            s_a[i][tid] = val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load B tile: dequantize weight column for this K sub-block
        if (ref_expert >= 0) {
            device const uint8_t *w_expert = weights + long(ref_expert) * expert_stride;

            for (int n_local = 0; n_local < GEMM_BLOCK_N; ++n_local) {
                int gn = col_base + n_local;
                if (gn < size_n) {
                    device const uint8_t *w_row = w_expert + long(gn) * blocks_per_row * long(block_size_bytes);

                    // Each lane dequantizes elements at stride
                    for (int i = tid; i < k_step; i += 32) {
                        int gk = k_sub_base + i;
                        float dq_val = 0.0f;
                        if (gk < size_k) {
                            int k_block = gk / qk;
                            int elem_in_block = gk % qk;
                            device const uint8_t *w_block = w_row + long(k_block) * long(block_size_bytes);

                            switch (gguf_type) {
                                case 0: { // Q8_0
                                    device const block_q8_0 *blk = reinterpret_cast<device const block_q8_0 *>(w_block);
                                    dq_val = float(blk->d) * float(blk->qs[elem_in_block]);
                                    break;
                                }
                                case 1: { // Q4_K
                                    device const block_q4_K *blk = reinterpret_cast<device const block_q4_K *>(w_block);
                                    int il4 = elem_in_block / 64;
                                    int pos4 = elem_in_block % 64;
                                    int si4 = 2 * il4 + (pos4 >= 32 ? 1 : 0);
                                    uint8_t sc_v, m_v;
                                    if (si4 < 4) { sc_v = blk->scales[si4] & 63; m_v = blk->scales[si4 + 4] & 63; }
                                    else { sc_v = (blk->scales[si4 + 4] & 0xF) | ((blk->scales[si4 - 4] >> 6) << 4); m_v = (blk->scales[si4 + 4] >> 4) | ((blk->scales[si4] >> 6) << 4); }
                                    int nibble;
                                    if (pos4 < 32) { nibble = int(blk->qs[32 * il4 + pos4]) & 0xF; }
                                    else { nibble = int(blk->qs[32 * il4 + (pos4 - 32)]) >> 4; }
                                    dq_val = float(blk->dm[0]) * float(sc_v) * float(nibble) - float(blk->dm[1]) * float(m_v);
                                    break;
                                }
                                case 2: { // Q2_K
                                    device const block_q2_K *blk = reinterpret_cast<device const block_q2_K *>(w_block);
                                    int n2 = elem_in_block / 128;
                                    int wh2 = elem_in_block % 128;
                                    uint8_t q = (blk->qs[32 * n2 + (wh2 % 32)] >> ((wh2 / 32) * 2)) & 3;
                                    uint8_t sc = blk->scales[elem_in_block / 16];
                                    dq_val = float(blk->dm[0]) * float(sc & 0xF) * float(q) - float(blk->dm[1]) * float(sc >> 4);
                                    break;
                                }
                                case 3: { // Q3_K
                                    device const block_q3_K *blk = reinterpret_cast<device const block_q3_K *>(w_block);
                                    int is = elem_in_block / 16;
                                    int sc_val;
                                    if (is < 4) { sc_val = int((blk->scales[is] & 0xF) | (((blk->scales[is + 8] >> 0) & 3) << 4)) - 32; }
                                    else if (is < 8) { sc_val = int((blk->scales[is] & 0xF) | (((blk->scales[is + 4] >> 2) & 3) << 4)) - 32; }
                                    else if (is < 12) { sc_val = int((blk->scales[is - 8] >> 4) | (((blk->scales[is] >> 4) & 3) << 4)) - 32; }
                                    else { sc_val = int((blk->scales[is - 8] >> 4) | (((blk->scales[is - 4] >> 6) & 3) << 4)) - 32; }
                                    int n3 = elem_in_block / 128;
                                    int j3 = (elem_in_block % 128) / 32;
                                    int l3 = elem_in_block % 32;
                                    int ql_val = (int(blk->qs[32 * n3 + l3]) >> (2 * j3)) & 3;
                                    int high_bit = (int(blk->hmask[elem_in_block % 32]) >> (elem_in_block / 32)) & 1;
                                    dq_val = float(blk->d) * float(sc_val) * float(ql_val - (high_bit ? 0 : 4));
                                    break;
                                }
                                case 4: { // Q5_K
                                    device const block_q5_K *blk = reinterpret_cast<device const block_q5_K *>(w_block);
                                    int il5 = elem_in_block / 64;
                                    int pos5 = elem_in_block % 64;
                                    int si5 = 2 * il5 + (pos5 >= 32 ? 1 : 0);
                                    uint8_t sc_v, m_v;
                                    if (si5 < 4) { sc_v = blk->scales[si5] & 63; m_v = blk->scales[si5 + 4] & 63; }
                                    else { sc_v = (blk->scales[si5 + 4] & 0xF) | ((blk->scales[si5 - 4] >> 6) << 4); m_v = (blk->scales[si5 + 4] >> 4) | ((blk->scales[si5] >> 6) << 4); }
                                    int low_nibble;
                                    if (pos5 < 32) { low_nibble = int(blk->qs[32 * il5 + pos5]) & 0xF; }
                                    else { low_nibble = int(blk->qs[32 * il5 + (pos5 - 32)]) >> 4; }
                                    int hm_bit = 2 * il5 + (pos5 >= 32 ? 1 : 0);
                                    int high_bit = (int(blk->qh[elem_in_block % 32]) >> hm_bit) & 1;
                                    dq_val = float(blk->dm[0]) * float(sc_v) * float(low_nibble + (high_bit << 4)) - float(blk->dm[1]) * float(m_v);
                                    break;
                                }
                                case 5: { // Q6_K
                                    device const block_q6_K *blk = reinterpret_cast<device const block_q6_K *>(w_block);
                                    int group = elem_in_block / 16;
                                    int8_t sc = blk->scales[group];
                                    int half_idx = elem_in_block / 128;
                                    int within_half = elem_in_block % 128;
                                    int ql_val, qh_val;
                                    if (within_half < 64) {
                                        ql_val = int(blk->ql[half_idx * 64 + within_half]) & 0xF;
                                        qh_val = (int(blk->qh[half_idx * 32 + (within_half % 32)]) >> ((within_half / 32) * 2)) & 3;
                                    } else {
                                        ql_val = int(blk->ql[half_idx * 64 + (within_half - 64)]) >> 4;
                                        int qh_shift = ((within_half - 64) / 32) * 2 + 4;
                                        qh_val = (int(blk->qh[half_idx * 32 + (within_half % 32)]) >> qh_shift) & 3;
                                    }
                                    dq_val = float(blk->d) * float(sc) * float(int8_t((ql_val | (qh_val << 4))) - 32);
                                    break;
                                }
                                case 6: { // IQ2_XXS
                                    device const block_iq2_xxs *blk = reinterpret_cast<device const block_iq2_xxs *>(w_block);
                                    int ib = elem_in_block / 32;
                                    int il = (elem_in_block % 32) / 8;
                                    int j  = elem_in_block % 8;
                                    device const uint16_t *q2 = blk->qs + 4 * ib;
                                    uint8_t grid_idx = uint8_t((uint16_t(q2[il / 2]) >> (8 * (il % 2))) & 0xFF);
                                    uint64_t grid_val = iq2xxs_grid[grid_idx];
                                    const uint32_t aux32 = uint32_t(q2[2]) | (uint32_t(q2[3]) << 16);
                                    float db = float(blk->d) * (0.5f + float(aux32 >> 28)) * 0.25f;
                                    const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
                                    uint8_t gv = uint8_t((grid_val >> (8 * j)) & 0xFF);
                                    dq_val = db * float(gv) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                                    break;
                                }
                                case 7: { // IQ2_XS
                                    device const block_iq2_xs *blk = reinterpret_cast<device const block_iq2_xs *>(w_block);
                                    int ib = elem_in_block / 32;
                                    int il = (elem_in_block % 32) / 8;
                                    int j  = elem_in_block % 8;
                                    device const uint16_t *q2 = blk->qs + 4 * ib;
                                    uint64_t grid_val = iq2xs_grid[q2[il] & 511];
                                    float db = float(blk->d) * (0.5f + float((blk->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
                                    const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
                                    uint8_t gv = uint8_t((grid_val >> (8 * j)) & 0xFF);
                                    dq_val = db * float(gv) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                                    break;
                                }
                                case 8: { // IQ3_XXS
                                    device const block_iq3_xxs *blk = reinterpret_cast<device const block_iq3_xxs *>(w_block);
                                    int ib = elem_in_block / 32;
                                    int il = (elem_in_block % 32) / 8;
                                    int j  = elem_in_block % 8;
                                    device const uint8_t *q3 = blk->qs + 8 * ib;
                                    device const uint8_t *gas_bytes = blk->qs + QK_K / 4 + 4 * ib;
                                    const uint32_t aux32 = uint32_t(gas_bytes[0]) | (uint32_t(gas_bytes[1]) << 8)
                                                         | (uint32_t(gas_bytes[2]) << 16) | (uint32_t(gas_bytes[3]) << 24);
                                    float db = float(blk->d) * (0.5f + float(aux32 >> 28)) * 0.5f;
                                    const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
                                    if (j < 4) {
                                        uint32_t gval = iq3xxs_grid[q3[2 * il + 0]];
                                        uint8_t gv = uint8_t((gval >> (8 * j)) & 0xFF);
                                        dq_val = db * float(gv) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                                    } else {
                                        uint32_t gval = iq3xxs_grid[q3[2 * il + 1]];
                                        uint8_t gv = uint8_t((gval >> (8 * (j - 4))) & 0xFF);
                                        dq_val = db * float(gv) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                                    }
                                    break;
                                }
                                case 9: { // IQ4_XS
                                    device const block_iq4_xs *blk = reinterpret_cast<device const block_iq4_xs *>(w_block);
                                    int ib = elem_in_block / 32;
                                    int il = (elem_in_block % 32) / 8;
                                    int j_in = elem_in_block % 8;
                                    int sl = (blk->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf;
                                    int sh = (blk->scales_h >> (2 * ib)) & 3;
                                    float db = float(blk->d) * float((sl | (sh << 4)) - 32);
                                    device const uint8_t *q4 = blk->qs + 16 * ib;
                                    if (j_in < 4) {
                                        dq_val = db * float(kvalues_iq4nl[q4[4 * il + j_in] & 0xf]);
                                    } else {
                                        dq_val = db * float(kvalues_iq4nl[q4[4 * il + (j_in - 4)] >> 4]);
                                    }
                                    break;
                                }
                                case 10: { // IQ1_S
                                    device const block_iq1_s *blk = reinterpret_cast<device const block_iq1_s *>(w_block);
                                    int ib32 = elem_in_block / 32;
                                    int il = elem_in_block % 32;
                                    int j = il % 8;
                                    int group = il / 8;
                                    uint16_t h = blk->qh[ib32];
                                    device const uint8_t *qs = blk->qs + 4 * ib32;
                                    int grid_index = group == 3 ? int(qs[group]) | ((int(h) >> 1) & 0x700) : int(qs[group]) | ((int(h) << (group == 0 ? 8 : (group == 1 ? 5 : 2))) & 0x700);
                                    int q = iq1_value(grid_index, j);
                                    float dl = float(blk->d) * float(2 * ((h >> 12) & 7) + 1);
                                    float ml = dl * ((h & 0x8000) ? -1.125f : -0.875f);
                                    dq_val = dl * float(q) + ml;
                                    break;
                                }
                                case 11: { // IQ4_NL
                                    device const block_iq4_nl *blk = reinterpret_cast<device const block_iq4_nl *>(w_block);
                                    int q = (int(blk->qs[elem_in_block % 16]) >> (4 * (elem_in_block / 16))) & 0xf;
                                    dq_val = float(blk->d) * float(kvalues_iq4nl[q]);
                                    break;
                                }
                                case 12: { // IQ3_S
                                    device const block_iq3_s *blk = reinterpret_cast<device const block_iq3_s *>(w_block);
                                    int ib32 = elem_in_block / 32;
                                    int il = elem_in_block % 32;
                                    int l = il / 8;
                                    int j = il % 8;
                                    device const uint8_t *qs = blk->qs + 8 * ib32;
                                    uint8_t qh = blk->qh[ib32];
                                    int qidx = int(qs[2 * l + (j >= 4)]) | ((qh & kmask_iq2xs[2 * l + (j >= 4)]) ? 256 : 0);
                                    uint8_t gv = uint8_t((iq3s_grid[qidx] >> (8 * (j % 4))) & 0xff);
                                    int sign = blk->signs[4 * ib32 + l] & kmask_iq2xs[j] ? -1 : 1;
                                    float d = float(blk->d) * float(1 + 2 * ((blk->scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0xf));
                                    dq_val = d * float(gv) * float(sign);
                                    break;
                                }
                                case 13: { // IQ2_S
                                    device const block_iq2_s *blk = reinterpret_cast<device const block_iq2_s *>(w_block);
                                    int ib32 = elem_in_block / 32;
                                    int il = elem_in_block % 32;
                                    int l = il / 8;
                                    int j = il % 8;
                                    device const uint8_t *qs = blk->qs + 4 * ib32;
                                    uint8_t qh = blk->qh[ib32];
                                    int group = il >= 16 ? 1 : 0;
                                    int qidx = int(qs[l]) | ((int(qh) << (8 - 2 * l)) & 0x300);
                                    uint8_t gv = uint8_t((iq2s_grid[qidx] >> (8 * j)) & 0xff);
                                    uint8_t signs = blk->qs[QK_K / 8 + 4 * ib32 + l];
                                    float d = float(blk->d) * (0.5f + float(group == 0 ? (blk->scales[ib32] & 0xf) : (blk->scales[ib32] >> 4))) * 0.25f;
                                    dq_val = d * float(gv) * float(signs & kmask_iq2xs[j] ? -1 : 1);
                                    break;
                                }
                                case 14: { // IQ1_M
                                    device const block_iq1_m *blk = reinterpret_cast<device const block_iq1_m *>(w_block);
                                    int ib32 = elem_in_block / 32;
                                    int il = elem_in_block % 32;
                                    int j = il % 8;
                                    int group = il / 8;
                                    device const uint8_t *qs = blk->qs + 4 * ib32;
                                    uint8_t qh = blk->qh[2 * ib32 + group / 2];
                                    int grid_index = int(qs[group]) | ((int(qh) << (group % 2 == 0 ? 8 : 4)) & 0x700);
                                    int q = iq1_value(grid_index, j);
                                    device const uint16_t *sc = reinterpret_cast<device const uint16_t *>(blk->scales);
                                    uint16_t scale_bits = uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
                                    float scale = float(as_type<half>(scale_bits));
                                    int scale_shift = 6 * (ib32 % 2) + (il >= 16 ? 3 : 0);
                                    float dl = scale * float(2 * ((sc[ib32 / 2] >> scale_shift) & 7) + 1);
                                    bool negative = (group & 1) ? (qh & 0x80) : (qh & 0x08);
                                    dq_val = dl * float(q) + dl * (negative ? -1.125f : -0.875f);
                                    break;
                                }
                                default:
                                    dq_val = extended::decode(gguf_type, w_block, elem_in_block);
                                    if (gguf_type == 39) dq_val = clamp(dq_val, -65504.f, 65504.f);
                                    break;
                            }
                        }

                        s_b[i][n_local] = half(dq_val);
                    }
                } else {
                    for (int i = tid; i < k_step; i += 32) {
                        s_b[i][n_local] = half(0);
                    }
                }
            }
        } else {
            for (int r = 0; r < k_step; ++r) {
                for (int c = tid; c < GEMM_BLOCK_N; c += 32) {
                    s_b[r][c] = half(0);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute via simdgroup_matrix MMA — 8x8 tiles
        for (int k_tile = 0; k_tile < k_step; k_tile += 8) {
            simdgroup_matrix<half, 8, 8> fragA;
            simdgroup_matrix<half, 8, 8> fragB;

            for (int row_tile = 0; row_tile < GEMM_BLOCK_M / 8; ++row_tile) {
                for (int col_tile = 0; col_tile < GEMM_BLOCK_N / 8; ++col_tile) {
                    simdgroup_load(fragA, &s_a[row_tile * 8][k_tile], 32, ulong2(0, 0), false);
                    simdgroup_load(fragB, &s_b[k_tile][col_tile * 8], GEMM_BLOCK_N, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(acc[row_tile][col_tile], fragA, fragB, acc[row_tile][col_tile]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    } // k_sub_base loop

    // Store results
    threadgroup float s_out[GEMM_BLOCK_M][GEMM_BLOCK_N];

    for (int row_tile = 0; row_tile < GEMM_BLOCK_M / 8; ++row_tile) {
        for (int col_tile = 0; col_tile < GEMM_BLOCK_N / 8; ++col_tile) {
            simdgroup_store(acc[row_tile][col_tile], &s_out[row_tile * 8][col_tile * 8], GEMM_BLOCK_N, ulong2(0, 0), false);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int local_r = tid;
    int global_r = row_base + local_r;

    if (local_r < GEMM_BLOCK_M && global_r < size_m) {
        int token_id = sorted_token_ids[global_r];
        int eid = expert_ids[global_r];
        if (eid >= 0 && eid < num_experts) {
            float tw = 1.0f;
            if (has_topk_weights != 0) {
                tw = topk_weights[token_id];
            }
            for (int local_c = 0; local_c < GEMM_BLOCK_N; ++local_c) {
                int global_c = col_base + local_c;
                if (global_c < size_n) {
                    float val = s_out[local_r][local_c] * tw;
                    output[token_id * size_n + global_c] = val; // see GEMV note
                }
            }
        }
    }
}


// ============================================================
// Template instantiations
// ============================================================

// GEMV instantiations
template [[host_name("moe_gguf_gemv_float")]] [[kernel]]
void moe_gguf_gemv_kernel<float>(
    device const float*, device const uint8_t*,
    device const int*, device const int*, device const float*,
    device float*,
    constant int&, constant int&, constant int&,
    constant int&, constant int&, constant int&,
    constant int&, constant int&,
    uint3, uint, uint);

template [[host_name("moe_gguf_gemv_half")]] [[kernel]]
void moe_gguf_gemv_kernel<half>(
    device const half*, device const uint8_t*,
    device const int*, device const int*, device const float*,
    device float*,
    constant int&, constant int&, constant int&,
    constant int&, constant int&, constant int&,
    constant int&, constant int&,
    uint3, uint, uint);

#if defined(__HAVE_BFLOAT__)
template [[host_name("moe_gguf_gemv_bfloat16")]] [[kernel]]
void moe_gguf_gemv_kernel<bfloat16_t>(
    device const bfloat16_t*, device const uint8_t*,
    device const int*, device const int*, device const float*,
    device float*,
    constant int&, constant int&, constant int&,
    constant int&, constant int&, constant int&,
    constant int&, constant int&,
    uint3, uint, uint);
#endif

// GEMM instantiations
template [[host_name("moe_gguf_gemm_half")]] [[kernel]]
void moe_gguf_gemm_kernel<half>(
    device const half*, device const uint8_t*,
    device const int*, device const int*, device const float*,
    device float*,
    constant int&, constant int&, constant int&,
    constant int&, constant int&, constant int&,
    constant int&, constant int&, constant int&,
    uint2, uint);

#if defined(__HAVE_BFLOAT__)
template [[host_name("moe_gguf_gemm_bfloat16")]] [[kernel]]
void moe_gguf_gemm_kernel<bfloat16_t>(
    device const bfloat16_t*, device const uint8_t*,
    device const int*, device const int*, device const float*,
    device float*,
    constant int&, constant int&, constant int&,
    constant int&, constant int&, constant int&,
    constant int&, constant int&, constant int&,
    uint2, uint);
#endif

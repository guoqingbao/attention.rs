#include "gguf_utils.metal"
#include <metal_simdgroup_matrix>

inline uchar4 bytes4(device const uchar *p) {
    return uchar4(*reinterpret_cast<device const packed_uchar4 *>(p));
}

inline void unpack(device const block_q3_K &b, uint i, thread half4 *values) {
    const uint s = i / 16;
    const uint lo = (b.scales[s % 8] >> (4 * (s / 8))) & 15;
    const uint hi = (b.scales[8 + s % 4] >> (2 * (s / 4))) & 3;
    const float d = float(b.d) * (int(lo + 16 * hi) - 32);
    const uint shift = (s / 2 % 4) * 2;
    const float scale = d / float(1 << shift);
#pragma unroll
    for (uint j = 0; j < 4; j++) {
        uchar4 q = bytes4(b.qs + i / 128 * 32 + i % 32 + j * 4);
        uchar4 h = bytes4(b.hmask + i % 32 + j * 4);
        values[j] = half4(scale * float4(q & uchar(3 << shift)) -
                          select(float4(4.f * d), float4(0), (h & uchar(1 << (s / 2))) != 0));
    }
}

inline void unpack(device const block_q4_K &b, uint i, thread half4 *values) {
    const uint s = i / 32;
    const uint scale = s < 4 ? b.scales[s] & 63 : (b.scales[4 + s] & 15) | ((b.scales[s - 4] >> 6) << 4);
    const uint bias = s < 4 ? b.scales[4 + s] & 63 : (b.scales[4 + s] >> 4) | ((b.scales[s] >> 6) << 4);
    const float d = float(b.dm[0]) * (s % 2 ? 1.f / 16.f : 1.f) * scale;
    const float z = float(b.dm[1]) * bias;
#pragma unroll
    for (uint j = 0; j < 4; j++) {
        uchar4 q = bytes4(b.qs + 32 * (s / 2) + i % 32 + j * 4);
        values[j] = half4(d * float4(q & uchar(s % 2 ? 240 : 15)) - z);
    }
}

inline void unpack(device const block_q6_K &b, uint i, thread half4 *values) {
    const uint s = i / 32;
    const float d = float(b.d) * b.scales[i / 16];
#pragma unroll
    for (uint j = 0; j < 4; j++) {
        const uchar4 lo = bytes4(b.ql + 64 * (s / 4) + i % 64 + j * 4);
        const uchar4 hi = bytes4(b.qh + 32 * (s / 4) + i % 32 + j * 4);
        const uchar4 v = ((lo >> (s / 2 % 2 * 4)) & 15) | (((hi >> (s % 4 * 2)) & 3) << 4);
        values[j] = half4(d * (float4(v) - 32.f));
    }
}

template<int F, int K, int B>
inline void unpack(device const extended::Block<F,K,B> &b, uint i, thread half4 *values) {
    #pragma unroll
    for (int j=0; j<16; ++j) {
        float v = extended::value<F>(b.data,i+j);
        if (F == 39) v = clamp(v, -65504.f, 65504.f);
        values[j/4][j%4] = half(v);
    }
}

template<typename Block>
kernel void gguf_mv(device const uchar *w, device const float *x, device float *out,
                    constant uint &k, constant uint &n, constant uint &m,
                    uint2 group [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint col = group.x*4+sg, token = group.y;
    if (col >= n || token >= m) return;
    long stride = Block::format == 43 ? k : k/Block::lanes*Block::bytes;
    float sum = simd_sum(extended::dot_row(Block::format, w+col*stride, x+long(token)*k,
                                          k, Block::lanes, Block::bytes, lane));
    if (lane == 0) out[long(token)*n+col] = sum;
}

template<typename Block>
kernel void gguf_rows(device const uchar *w, device const uint *ids, device float *out,
                      constant long &width, constant long &stride,
                      uint group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]], uint size [[threads_per_threadgroup]]) {
    w += ids[group]*stride;
    for (long i=lane; i<width; i+=size)
        out[group*width+i] = extended::value<Block::format>(w+i/Block::lanes*Block::bytes,i%Block::lanes);
}

// Use a pair of lanes per channel. Unpack a full scale group per lane
// and transpose in simdgroup_load instead of scattering individual halves.
template <typename Block, uint QK=256>
kernel void gguf_mm8(device const Block *w, device const float *x, device float *out, constant uint &k,
                     constant uint &n, constant uint &m, uint group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 16 + lane / 2;
    const uint r = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint c = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const uint token = min(r, m - 1);
    w += row * (k / QK);
    x += token * k + c;
    threadgroup half a[16 * 32];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint base = 0; base < k; base += 32) {
        half4 v[4];
        const uint offset = base % QK + lane % 2 * 16;
        unpack(w[base / QK], offset, v);
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint j = 0; j < 4; j++)
            ((threadgroup half4 *)a)[lane * 4 + j] = v[j];
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint j = 0; j < 32; j += 8) {
            simdgroup_half8x8 w0, w1, y;
            simdgroup_load(w0, a + j, 32, ulong2(0), true);
            simdgroup_load(w1, a + 256 + j, 32, ulong2(0), true);
            const float2 input = *(device const float2 *)(x + base + j);
            y.thread_elements()[0] = half(input.x);
            y.thread_elements()[1] = half(input.y);
            simdgroup_multiply_accumulate(acc0, y, w0, acc0);
            simdgroup_multiply_accumulate(acc1, y, w1, acc1);
        }
    }
    if (r < m) {
        device float *d = out + r * n + group * 16 + c;
        d[0] = acc0.thread_elements()[0];
        d[1] = acc0.thread_elements()[1];
        d[8] = acc1.thread_elements()[0];
        d[9] = acc1.thread_elements()[1];
    }
}

template [[host_name("gguf_mm8_q3")]] kernel decltype(gguf_mm8<block_q3_K>) gguf_mm8<block_q3_K>;
template [[host_name("gguf_mm8_q4")]] kernel decltype(gguf_mm8<block_q4_K>) gguf_mm8<block_q4_K>;
template [[host_name("gguf_mm8_q6")]] kernel decltype(gguf_mm8<block_q6_K>) gguf_mm8<block_q6_K>;

// Long-prompt projection. Keep both tiles row-major to stage each lane's
// 16 dequantized values in four vector stores. Each weight serves 64 tokens.
template <typename Block, uint QK=256>
kernel void gguf_prompt(device const Block *w, device const float *x, device float *out,
                        constant uint &k, constant uint &n, constant uint &m,
                        uint2 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half a[64 * 32];
    threadgroup half b[64 * 32];
    simdgroup_float8x8 acc[4][4];
    const uint channel = group.x * 64;
    const uint token = group.y * 64;
    const uint lo = (tid & 1) * 16;
    w += (channel + tid/2) * (k/QK);
    x += min(m-1, token+tid/2) * k + lo;
#pragma unroll
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint base = 0; base < k; base += 32) {
        half4 values[4], input[4];
        unpack(w[base / QK], base % QK + lo, values);
#pragma unroll
        for (uint j = 0; j < 4; ++j)
            input[j] = half4(*(device const float4 *)(x + base + j*4));
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            ((threadgroup half4 *)a)[tid * 4 + j] = values[j];
            ((threadgroup half4 *)b)[tid * 4 + j] = input[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint d = 0; d < 32; d += 8) {
            simdgroup_half8x8 weights[4], inputs[4];
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(weights[j], a + (simd%2)*1024 + j*256 + d, 32, ulong2(0), true);
                simdgroup_load(inputs[j], b + (simd/2)*1024 + j*256 + d, 32);
            }
#pragma unroll
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], inputs[i], weights[j], acc[i][j]);
        }
    }
    const uint r = token + (simd/2)*32 + ((lane/4)&4) + (lane/2)%4;
    const uint c = channel + (simd%2)*32 + ((lane/4)&2)*2 + (lane%2)*2;
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        if (r+8*i >= m) break;
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            device float *dst = out + (r+8*i)*n + c + j*8;
            dst[0] = acc[i][j].thread_elements()[0];
            dst[1] = acc[i][j].thread_elements()[1];
        }
    }
}
#define PROMPT(Q,NAME) template [[host_name(NAME)]] kernel decltype(gguf_prompt<Q>) gguf_prompt<Q>;
PROMPT(block_q3_K, "gguf_prompt_q3")
PROMPT(block_q4_K, "gguf_prompt_q4")
PROMPT(block_q6_K, "gguf_prompt_q6")


// FP8 uses a 32-element tile for the matrix kernels.
#define EXTENDED(NAME, F, K, B) \
using NAME = extended::Block<F,K,B>; \
template [[host_name("gguf_mv_" #NAME)]] kernel decltype(gguf_mv<NAME>) gguf_mv<NAME>; \
template [[host_name("gguf_rows_" #NAME)]] kernel decltype(gguf_rows<NAME>) gguf_rows<NAME>; \
template [[host_name("gguf_mm8_" #NAME)]] kernel decltype(gguf_mm8<NAME,K>) gguf_mm8<NAME,K>; \
template [[host_name("gguf_prompt_" #NAME)]] kernel decltype(gguf_prompt<NAME,K>) gguf_prompt<NAME,K>;

EXTENDED(tq1_0, 34, 256, 54)
EXTENDED(tq2_0, 35, 256, 66)
EXTENDED(mxfp4, 39, 32, 17)
EXTENDED(nvfp4, 40, 64, 36)
EXTENDED(q1_0, 41, 128, 18)
EXTENDED(q2_0, 42, 64, 18)
EXTENDED(f8_e4m3, 43, 32, 32)
EXTENDED(ptq1_0, 143, 128, 28)

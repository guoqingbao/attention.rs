#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
// 16 query heads share a KV head. One warp processes all 16 queries at
// one position and a subset of their shared pages, in 32-key tiles.
// Each split stores its online softmax state for a final FP32 reduction.
constexpr int Dim = 128;
constexpr int Group = 16;
constexpr int Stride = Dim + 4;
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma(float *out, unsigned a, unsigned b, unsigned c, unsigned d,
                                    unsigned k, unsigned l) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(out[0]), "+f"(out[1]), "+f"(out[2]), "+f"(out[3])
                 : "r"(a), "r"(b), "r"(c), "r"(d), "r"(k), "r"(l));
}
__device__ __forceinline__ unsigned pair(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return __half_as_ushort(h.x) | (unsigned(__half_as_ushort(h.y)) << 16);
}
#endif
__global__ void partial_attention(const half *q, const half *keys, const half *values,
                                  const unsigned *pages, const unsigned *positions, float *partial,
                                  int kvheads, int page_size, int window, float scale) {
#if __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x, row = lane / 4, col = (lane % 4) * 2;
    const int group = blockIdx.y, pos = positions[blockIdx.z];
    const int first = window > 0 ? max(0, pos + 1 - window) : 0;
    const int batch = blockIdx.z * kvheads + group;
    const int splits = gridDim.x;
    q += batch * Group * Dim;
    const int kvstride = kvheads * Dim;
    __shared__ half v[32][Dim + 8];
    float out[16][4] = {}, mx[2] = {-INFINITY, -INFINITY}, total[2] = {};
    const float logscale = scale * 1.442695040889f;
    for (int start = (first / 32 + blockIdx.x) * 32; start <= pos; start += 32 * splits) {
        size_t off = (size_t(pages[start / page_size]) * page_size + start % page_size) * kvstride +
                     group * Dim;
        // Pad shared rows for transposed ldmatrix reads. Exclude unused
        // slots before P*V so an uninitialized NaN cannot poison the result.
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int i = j * 32 + lane;
            const int key = start + i / 16;
            reinterpret_cast<uint4 *>(v[i / 16])[i % 16] =
                key < first || key > pos ? uint4{} :
                *reinterpret_cast<const uint4 *>(values + off + (i / 16) * kvstride + 8 * (i % 16));
        }
        float scores[4][4] = {};
#pragma unroll
        for (int b = 0; b < Dim; b += 16) {
            const unsigned *qp = reinterpret_cast<const unsigned *>(q + row * Dim + b + col);
#pragma unroll
            for (int t = 0; t < 4; t++) {
                const unsigned *kp = reinterpret_cast<const unsigned *>(
                    keys + off + (t * 8 + row) * kvstride + b + col);
                mma(scores[t], qp[0], qp[4 * Dim], qp[4], qp[4 * Dim + 4], kp[0], kp[4]);
            }
        }
        unsigned probs[4][2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float next = mx[h];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int k = start + 8 * (j / 2) + col + j % 2;
                auto &s = scores[j / 2][2 * h + j % 2];
                s = k >= first && k <= pos ? s * logscale : -INFINITY;
                next = fmaxf(next, s);
            }
            next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 1));
            next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 2));
            float correction = exp2f(mx[h] - next);
            mx[h] = next;
            float sum = 0;
#pragma unroll
            for (int t = 0; t < 4; t++) {
                float a = exp2f(scores[t][2 * h] - next), b = exp2f(scores[t][2 * h + 1] - next);
                probs[t][h] = pair(a, b);
                sum += a + b;
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            total[h] = total[h] * correction + sum;
#pragma unroll
            for (int t = 0; t < 16; t++) {
                out[t][2 * h] *= correction;
                out[t][2 * h + 1] *= correction;
            }
        }
        __syncwarp();
#pragma unroll
        for (int t = 0; t < 16; t++) {
#pragma unroll
            for (int i = 0; i < 4; i += 2) {
                unsigned a, b;
                unsigned addr = __cvta_generic_to_shared(&v[i * 8 + lane % 16][t * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
                             : "=r"(a), "=r"(b)
                             : "r"(addr));
                mma(out[t], probs[i][0], probs[i][1], probs[i + 1][0], probs[i + 1][1], a, b);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        float *dst = partial + ((batch * Group + row + 8 * h) * splits + blockIdx.x) * Stride;
        if (!col) {
            dst[Dim] = mx[h];
            dst[Dim + 1] = total[h];
        }
#pragma unroll
        for (int t = 0; t < 16; t++) {
            *reinterpret_cast<float2 *>(dst + 8 * t + col) =
                make_float2(out[t][2 * h], out[t][2 * h + 1]);
        }
    }
#endif
}

__global__ void merge_attention(const float *partial, half *y, int splits) {
    int lane = threadIdx.x;
    partial += blockIdx.x * splits * Stride;
    float high = -INFINITY;
    for (int i = 0; i < splits; i++)
        high = fmaxf(high, partial[i * Stride + Dim]);
    float sum = 0;
    float4 acc = {};
    for (int i = 0; i < splits; i++) {
        const float *p = partial + i * Stride;
        float w = exp2f(p[Dim] - high);
        sum += p[Dim + 1] * w;
        float4 v = reinterpret_cast<const float4 *>(p)[lane];
        acc.x += w * v.x;
        acc.y += w * v.y;
        acc.z += w * v.z;
        acc.w += w * v.w;
    }
    half2 *dst = reinterpret_cast<half2 *>(y + blockIdx.x * Dim + 4 * lane);
    dst[0] = __floats2half2_rn(acc.x / sum, acc.y / sum);
    dst[1] = __floats2half2_rn(acc.z / sum, acc.w / sum);
}
} // namespace

extern "C" int verify_gqa_f16(const void *q, const void *k, const void *v, const unsigned *pages,
                              const unsigned *positions, float *scratch, void *y, int rows,
                              int kvheads, int page_size, int window, int splits, float scale,
                              cudaStream_t stream) {
    partial_attention<<<dim3(splits, kvheads, rows), 32, 0, stream>>>(
        static_cast<const half *>(q), static_cast<const half *>(k), static_cast<const half *>(v),
        pages, positions, scratch, kvheads, page_size, window, scale);
    merge_attention<<<rows * kvheads * 16, 32, 0, stream>>>(scratch, static_cast<half *>(y),
                                                            splits);
    return cudaGetLastError();
}

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
// Chunked GDN for a single long prompt. A warp owns eight value
// columns of FP32 state across all 16-token chunks. No inter-warp state
// exchange is needed. K and Q are the normalized BF16 model inputs.
// build.rs sets NO_BF16_KERNEL for SM70/75 in both compilation passes.
// __CUDA_ARCH__ alone leaves the host launcher referencing missing kernels.
namespace gdn_chunk {
#if !defined(NO_BF16_KERNEL) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
using B = __nv_bfloat16;
// e_i = product of decays through i, r_ij = product after j through i.
// T = inverse(I + tril(beta_i * r_ij * K_i.K_j, -1)).
// P = tril(r_ij * Q_i.K_j). Form the inverse by forward substitution.
struct Tile {
    float t[16][16], p[16][16];
    float4 factor[16];
};
__device__ __forceinline__ void mul(float *d, unsigned a, unsigned b, unsigned c, unsigned e,
                                    unsigned x, unsigned y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a), "r"(b), "r"(c), "r"(e), "r"(x), "r"(y));
}
__device__ __forceinline__ unsigned trans(unsigned x) {
    unsigned y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}
// Peel off one BF16 component, leaving its FP32 residual for the next
// MMA. State and deltas use three components for a BF16 multiplier.
__device__ __forceinline__ unsigned hi(float &x, float &y) {
    B a = __float2bfloat16(x), b = __float2bfloat16(y);
    x -= __bfloat162float(a);
    y -= __bfloat162float(b);
    return __bfloat16_as_ushort(a) | (unsigned(__bfloat16_as_ushort(b)) << 16);
}
__global__ void prepare(const unsigned *q, const unsigned *k, const float *g, const float *beta,
                        Tile *scratch, int H, int K) {
    int ch = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    int r = tid / 16, c = tid % 16;
    q += (ch * 16 * K + h / (H / K)) * 64;
    k += (ch * 16 * K + h / (H / K)) * 64;
    g += ch * 16 * H + h;
    beta += ch * 16 * H + h;
    auto &m = scratch[ch * H + h];
    __shared__ float kk[16][16], qk[16][16], t[16][16], d[16];
    if (tid < 16)
        d[tid] = expf(g[tid * H]);
    if (tid < 64) {
        int i = lane / 4, j = lane % 4, n = (tid / 32) * 8;
        float a[4] = {}, b[4] = {};
#pragma unroll
        for (int l = 0; l < 8; l++) {
            int off = i * K * 64 + l * 8 + j;
            int y = off + n * K * 64;
            mul(a, k[off], k[off + 8 * K * 64], k[off + 4], k[off + 8 * K * 64 + 4], k[y], k[y + 4]);
            mul(b, q[off], q[off + 8 * K * 64], q[off + 4], q[off + 8 * K * 64 + 4], k[y], k[y + 4]);
        }
#pragma unroll
        for (int z = 0; z < 4; z++) {
            kk[i + 8 * (z / 2)][n + 2 * j + (z % 2)] = a[z];
            qk[i + 8 * (z / 2)][n + 2 * j + (z % 2)] = b[z];
        }
    }
    __syncthreads();
    float rel = 1.f, e = 1.f, f = 1.f;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        if (j <= r)
            e *= d[j];
        else
            f *= d[j];
        if (c < j && j <= r)
            rel *= d[j];
    }
    float b = beta[r * H];
    if (!c)
        m.factor[r] = make_float4(b, e, f, 0.f);
    m.p[r][c] = r >= c ? rel * qk[r][c] : 0.f;
    float a = r > c ? -b * rel * kk[r][c] : 0.f;
    t[r][c] = r == c ? 1.f : 0.f;
    kk[r][c] = a;
#pragma unroll
    for (int j = 0; j < 15; j++) {
        __syncthreads();
        if (r > j)
            t[r][c] += kk[r][j] * t[j][c];
    }
    __syncthreads();
    m.t[r][c] = t[r][c];
}
// Both operands are FP32. Accumulate the six largest cross terms of
// their BF16 expansions, starting with the smallest terms.
__device__ __forceinline__ void apply(float *out, const float x[16][16], float *v, int i, int j) {
    unsigned a[3][4], b[3][2];
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const float *ptr = x[i + (l % 2) * 8] + j * 2 + (l / 2) * 8;
        float p = ptr[0], q = ptr[1];
#pragma unroll
        for (int z = 0; z < 3; z++)
            a[z][l] = hi(p, q);
    }
#pragma unroll
    for (int l = 0; l < 2; l++) {
        float p = v[l * 2], q = v[l * 2 + 1];
#pragma unroll
        for (int z = 0; z < 3; z++)
            b[z][l] = trans(hi(p, q));
    }
#pragma unroll
    for (int z = 2; z >= 0; z--) {
#pragma unroll
        for (int y = 0; y <= z; y++)
            mul(out, a[y][0], a[y][1], a[y][2], a[y][3], b[z - y][0], b[z - y][1]);
    }
}
__global__ void scan(const unsigned *q, const unsigned *k, const B *v, float *state, B *out,
                     const Tile *tmp, int chunks, int H, int K, float scale, const int64_t *slots,
                     int capacity) {
    const auto slot = slots[0];
    if (slot < 0 || slot >= capacity)
        return;
    state += slot * H * 16384;
    int h = blockIdx.y, w = blockIdx.x * blockDim.y + threadIdx.y, i = threadIdx.x / 4,
        j = threadIdx.x % 4;
    int col = w * 8 + j * 2;
    state += h * 16384 + i * 128 + col;
    q += h / (H / K) * 64 + i * K * 64 + j;
    k += h / (H / K) * 64 + i * K * 64 + j;
    v += (i * H + h) * 128 + col;
    out += (i * H + h) * 128 + col;
    float s[8][4];
#pragma unroll
    for (int z = 0; z < 8; z++) {
#pragma unroll
        for (int t = 0; t < 4; t++)
            s[z][t] = state[(z * 16 + (t / 2) * 8) * 128 + t % 2];
    }
    for (int ch = 0; ch < chunks; ch++) {
        auto &m = tmp[ch * H + h];
        float x[4] = {}, y[4] = {};
        uint4 kval[8], qval[8];
#pragma unroll
        for (int z = 0; z < 8; z++) {
            const unsigned *a = k + z * 8;
            const unsigned *b = q + z * 8;
            kval[z] = make_uint4(a[0], a[8 * K * 64], a[4], a[8 * K * 64 + 4]);
            qval[z] = make_uint4(b[0], b[8 * K * 64], b[4], b[8 * K * 64 + 4]);
        }
#pragma unroll
        for (int z = 0; z < 8; z++) {
            auto a = kval[z], b = qval[z];
            float p = s[z][0], r = s[z][1], u = s[z][2], v2 = s[z][3];
#pragma unroll
            for (int l = 0; l < 3; l++) {
                unsigned lo = trans(hi(p, r)), up = trans(hi(u, v2));
                mul(x, a.x, a.y, a.z, a.w, lo, up);
                mul(y, b.x, b.y, b.z, b.w, lo, up);
            }
        }
        float4 a = m.factor[i], b = m.factor[i + 8];
        float end = m.factor[15].y;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            float4 d = l < 2 ? a : b;
            x[l] = d.x * (__bfloat162float(v[(l / 2) * 8 * H * 128 + l % 2]) - d.y * x[l]);
            y[l] *= d.y;
        }
        // D = T * (beta * (V - e K S)), output = scale * (e Q S + P D).
        float delta[4] = {};
        apply(delta, m.t, x, i, j);
        apply(y, m.p, delta, i, j);
#pragma unroll
        for (int l = 0; l < 4; l++) {
            out[(l / 2) * 8 * H * 128 + l % 2] = __float2bfloat16(y[l] * scale);
            delta[l] *= l < 2 ? a.z : b.z;
        }
        // Carry state in FP32: S_next = e_last S + K^T (r_last D).
        unsigned d[3][2];
#pragma unroll
        for (int l = 0; l < 3; l++) {
            d[l][0] = trans(hi(delta[0], delta[1]));
            d[l][1] = trans(hi(delta[2], delta[3]));
        }
#pragma unroll
        for (int z = 0; z < 8; z++) {
            auto p = kval[z];
            unsigned u = trans(p.x), v2 = trans(p.z), e = trans(p.y), f = trans(p.w);
#pragma unroll
            for (int l = 0; l < 4; l++)
                s[z][l] *= end;
#pragma unroll
            for (int l = 2; l >= 0; l--)
                mul(s[z], u, v2, e, f, d[l][0], d[l][1]);
        }
        q += 16 * K * 64;
        k += 16 * K * 64;
        v += 16 * H * 128;
        out += 16 * H * 128;
    }
#pragma unroll
    for (int z = 0; z < 8; z++) {
#pragma unroll
        for (int t = 0; t < 4; t++)
            state[(z * 16 + (t / 2) * 8) * 128 + t % 2] = s[z][t];
    }
}

#endif
} // namespace gdn_chunk
extern "C" int gdn_chunk_bf16(const unsigned *q, const unsigned *k, const __nv_bfloat16 *v,
                              const float *g, const float *b, float *s, __nv_bfloat16 *o,
                              void *workspace, const int64_t *slots, int capacity, int n, int h, int kh,
                              float scale, cudaStream_t stream) {
#if !defined(NO_BF16_KERNEL) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    static_assert(sizeof(gdn_chunk::Tile) == 576 * sizeof(float));
    auto *tmp = static_cast<gdn_chunk::Tile *>(workspace);
    gdn_chunk::prepare<<<dim3(n / 16, h), 256, 0, stream>>>(q, k, g, b, tmp, h, kh);
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    gdn_chunk::scan<<<dim3(16, h), dim3(32, 1), 0, stream>>>(q, k, v, s, o, tmp, n / 16, h, kh, scale,
                                                             slots, capacity);
    return cudaGetLastError();
#else
    return cudaErrorNotSupported;
#endif
}

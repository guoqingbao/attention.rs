// Absorbed MLA. The cache row is both a 576-channel key and, excluding
// the rotary suffix, a 512-channel value. Keep each selected tile on chip.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <type_traits>

namespace {
constexpr int D = 576, V = 512, M = 16, N = 32, Threads = 128;

template <class T> struct Tile {
    T q[M][D], kv[N][D];
    float scores[M][N];
    T p[M][N];
    float alpha[M], maximum[M], sum[M];
};

struct Params {
    const void *q, *k, *v;
    const unsigned *slots, *ids;
    const float *sinks;
    void *out;
    float *partial;
    int heads, tokens, rows, stride, start, count, window;
    float scale;
};

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned addr(const void *p) { return __cvta_generic_to_shared(p); }

// XOR the vector within each 64-element span to spread an 8x8 matrix
// across banks. The normal and transposed loads share this layout.
__device__ __forceinline__ int col(int row, int c) { return c ^ ((row & 7) << 3); }

__device__ __forceinline__ uint4 load_q(const void *p) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
                 : "r"(addr(p))
                 : "memory");
    return a;
}

template <bool transpose> __device__ __forceinline__ uint2 load_k(const void *p) {
    uint2 b;
    if (transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b.x), "=r"(b.y)
                     : "r"(addr(p))
                     : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b.x), "=r"(b.y)
                     : "r"(addr(p))
                     : "memory");
    return b;
}

template <class T> __device__ __forceinline__ void mma(float4 &c, uint4 a, uint2 b) {
#define MMA(t)                                                                                     \
    asm("mma.sync.aligned.m16n8k16.row.col.f32." t "." t ".f32 "                                   \
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"                                       \
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)                                               \
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y))
    if constexpr (std::is_same<T, half>::value) {
        MMA("f16");
    } else {
        MMA("bf16");
    }
#undef MMA
}

template <class T> __device__ __forceinline__ void stage(T *dst, const T *src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr(dst)), "l"(src),
                 "r"(valid ? 16 : 0)
                 : "memory");
}
#endif

template <class T> __global__ void latent(Params a) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char space[];
    auto &s = *reinterpret_cast<Tile<T> *>(space);
    const int t = blockIdx.x, head = blockIdx.y * M, split = blockIdx.z;
    const int tid = threadIdx.x, w = tid / 32, lane = tid % 32;
    const int pos = a.start + t;
    const int left = a.window ? max(0, pos + 1 - a.window) : 0;
    const int end = a.ids ? a.count : pos + 1 - left;
    const int h0 = lane / 4, h1 = h0 + 8;
    const int j = w * 8 + (lane % 4) * 2;
    float4 acc[V / 32] = {};
    for (int i = tid; i < M * (D / 8); i += Threads) {
        const int h = i / (D / 8), c = i % (D / 8) * 8;
        stage(&s.q[h][col(h, c)], (const T *)a.q + ((head + h) * a.tokens + t) * D + c, true);
    }
    asm volatile("cp.async.commit_group;");
    if (tid < M) {
        s.maximum[tid] = -CUDART_INF_F;
        s.sum[tid] = 0;
    }
    // Each split advances through disjoint tiles. Invisible rows are
    // zero-filled, including future members of the last index group.
    for (int k = split * N; k < end; k += gridDim.z * N) {
#pragma unroll
        for (int i = tid; i < N * (D / 8); i += Threads) {
            const int r = i / (D / 8), c = i % (D / 8) * 8;
            const unsigned id = k + r >= end ? ~0u
                                : a.ids      ? a.ids[t * a.count + k + r]
                                             : left + k + r;
            const unsigned row = id > (unsigned)pos ? ~0u : a.slots ? a.slots[id] : id;
            const bool valid = row < (unsigned)a.rows;
            const T *base = (const T *)(c < a.stride ? a.k : a.v);
            const T *src =
                base + (valid ? (size_t)row * a.stride : 0) + (c < a.stride ? c : c - a.stride);
            stage(&s.kv[r][col(r, c)], src, valid);
            if ((i / Threads) % 8 == 7)
                asm volatile("cp.async.commit_group;");
            if (!c)
                s.scores[0][r] = valid ? 0.f : -CUDART_INF_F;
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        float4 scores = {};
        const int r = w * 8 + lane % 8;
#pragma unroll 6
        for (int d = 0; d < D; d += 16) {
            const uint4 q = load_q(&s.q[lane % 16][col(lane, d + (lane / 16) * 8)]);
            const uint2 b = load_k<false>(&s.kv[r][col(r, d + ((lane / 8) % 2) * 8)]);
            mma<T>(scores, q, b);
        }
        const float mask0 = s.scores[0][j], mask1 = s.scores[0][j + 1];
        __syncwarp();
        s.scores[h0][j] = scores.x * a.scale + mask0;
        s.scores[h0][j + 1] = scores.y * a.scale + mask1;
        s.scores[h1][j] = scores.z * a.scale + mask0;
        s.scores[h1][j + 1] = scores.w * a.scale + mask1;
        __syncthreads();
#pragma unroll
        for (int h = w; h < M; h += 4) {
            const float z = s.scores[h][lane];
            const float old = __shfl_sync(~0u, lane == 0 ? s.maximum[h] : 0.f, 0);
            float mx = fmaxf(z, old);
#pragma unroll
            for (int i = 16; i; i /= 2)
                mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, i));
            const float alpha = old == mx ? 1.f : __expf(old - mx);
            const float p = z == -CUDART_INF_F ? 0.f : __expf(z - mx);
            float sum = p;
#pragma unroll
            for (int i = 16; i; i /= 2)
                sum += __shfl_xor_sync(~0u, sum, i);
            s.p[h][lane] = T(p);
            if (!lane) {
                s.sum[h] = s.sum[h] * alpha + sum;
                s.maximum[h] = mx;
                s.alpha[h] = alpha;
            }
        }
        __syncthreads();
        const float a0 = s.alpha[h0], a1 = s.alpha[h1];
#pragma unroll
        for (int i = 0; i < V / 32; ++i) {
            acc[i].x *= a0;
            acc[i].y *= a0;
            acc[i].z *= a1;
            acc[i].w *= a1;
        }
#pragma unroll
        for (int d = 0; d < N; d += 16) {
            const uint4 p = load_q(&s.p[lane % 16][d + lane / 16 * 8]);
#pragma unroll
            for (int i = 0; i < V / 32; ++i) {
                const int u = d + lane % 16;
                const uint2 b = load_k<true>(&s.kv[u][col(u, i * 32 + w * 8)]);
                mma<T>(acc[i], p, b);
            }
        }
        __syncthreads();
    }
    // The sink is a zero-valued extra key. Include it exactly once.
    for (int b = 0; b < 2; ++b) {
        const int h = b ? h1 : h0, row = (head + h) * a.tokens + t;
        const float mx = s.maximum[h], sum = s.sum[h];
        const float sink = a.sinks[head + h], top = fmaxf(mx, sink);
        const float f = __expf(mx - top);
        const float scale = f / (sum * f + __expf(sink - top));
        const size_t offset = ((size_t)split * a.heads * a.tokens + row) * (V + 2);
#pragma unroll
        for (int i = 0; i < V / 32; ++i) {
            const int c = i * 32 + j;
            const float x = b ? acc[i].z : acc[i].x, y = b ? acc[i].w : acc[i].y;
            if (gridDim.z == 1) {
                ((T *)a.out)[row * V + c] = T(x * scale);
                ((T *)a.out)[row * V + c + 1] = T(y * scale);
            } else {
                a.partial[offset + c] = x;
                a.partial[offset + c + 1] = y;
            }
        }
        if (gridDim.z > 1 && j == 0) {
            a.partial[offset + V] = mx;
            a.partial[offset + V + 1] = sum;
        }
    }
#endif
}

template <class T> __global__ void merge(Params a, int splits) {
    int row = blockIdx.x / 4, c = (blockIdx.x % 4 * 64 + threadIdx.x) * 2;
    const int stride = a.heads * a.tokens * (V + 2);
    const float *p = a.partial + row * (V + 2);
    const float sink = a.sinks[row / a.tokens];
    // Each warp cooperatively reads one (maximum, denominator) pair per split.
    const int lane = threadIdx.x % 32;
    float top = lane < splits ? p[lane * stride + V] : -CUDART_INF_F;
    float den = lane < splits ? p[lane * stride + V + 1] : 0.f;
    const float mx = top;
    top = fmaxf(top, sink);
#pragma unroll
    for (int i = 16; i; i /= 2)
        top = fmaxf(top, __shfl_xor_sync(~0u, top, i));
    const float weight = __expf(mx - top);
    float sum = weight * den;
#pragma unroll
    for (int i = 16; i; i /= 2)
        sum += __shfl_xor_sync(~0u, sum, i);
    sum += __expf(sink - top);
    float x = 0, y = 0;
    for (int i = 0; i < splits; ++i, p += stride) {
        const float w = __shfl_sync(~0u, weight, i);
        x += p[c] * w;
        y += p[c + 1] * w;
    }
    ((T *)a.out)[row * V + c] = T(x / sum);
    ((T *)a.out)[row * V + c + 1] = T(y / sum);
}

template <class T> int run(Params a, int splits, cudaStream_t stream) {
    auto err = cudaFuncSetAttribute(latent<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    sizeof(Tile<T>));
    if (err != cudaSuccess)
        return err;
    latent<T><<<dim3(a.tokens, a.heads / M, splits), Threads, sizeof(Tile<T>), stream>>>(a);
    if (splits > 1)
        merge<T><<<a.heads * a.tokens * 4, 64, 0, stream>>>(a, splits);
    return cudaGetLastError();
}
} // namespace

extern "C" int latent_attention(const void *q, const void *k, const void *v, const unsigned *slots,
                                const unsigned *ids, const float *sinks, void *out, float *scratch,
                                int heads, int tokens, int rows, int stride, int start, int count,
                                int window, float scale, int splits, int dtype, int64_t stream) {
    const Params args{q,     k,      v,    slots,  ids,   sinks, out,    scratch,
                      heads, tokens, rows, stride, start, count, window, scale};
    return dtype ? run<__nv_bfloat16>(args, splits, (cudaStream_t)stream)
                 : run<half>(args, splits, (cudaStream_t)stream);
}

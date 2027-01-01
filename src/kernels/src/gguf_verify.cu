#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
// A warp reads the 16 output channels of one 32-input group at a time.
// IQ3_S signed odd levels have a lossless four-bit representation.
// Q4_K adds one offset per group. Keep all scales in float.
struct alignas(16) OddBlock {
    float d;
    unsigned char scale[8];
    uint4 q[8];
};
struct Q4K {
    half d, dmin;
    unsigned char scale[12], q[128];
};
static_assert(sizeof(OddBlock) == 144 && sizeof(Q4K) == 144);
template <int Format> struct Tile;
template <> struct Tile<1> {
    uint2 q[32];
    float d[16];
};
template <> struct Tile<0> {
    uint2 q[32];
    float d[16], b[16];
};

template <> struct Tile<2> {
    uint2 q[32];
    float d[16];
};
template <> struct Tile<3> {
    uint2 q[32];
    float d[16], b[16];
};
static_assert(sizeof(Tile<0>) == 384 && sizeof(Tile<1>) == 320 && sizeof(Tile<2>) == 320 &&
              sizeof(Tile<3>) == 384);

// Let the existing GGUF decoder perform the codebook lookups. Replacing
// the superblock scale with one makes every decoded level exact in half.
// The original weight (including its scale) is never modified.
__global__ void normalize_blocks(const unsigned char *src, unsigned char *dst, size_t blocks,
                                 int bytes) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= blocks * bytes)
        return;
    int j = i % bytes;
    dst[i] = j == 0 ? 0 : j == 1 ? 0x3c : src[i];
}

template <int Format>
__global__ void prepare_codebook(const unsigned char *raw, const half *unpacked,
                                 Tile<Format> *tiles, int groups, int neurons) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= neurons * groups)
        return;
    int r = i / groups, g = i % groups, s = g % 8;
    const unsigned char *w = raw + size_t(i / 8) * (Format == 2 ? 98 : 82);
    auto &dst = tiles[(r / 16) * groups + g];
    float d = __half2float(*reinterpret_cast<const half *>(w));
    float scale[2];
    if constexpr (Format == 2) {
        scale[0] = scale[1] = 0.25f + 0.5f * (w[69 + 4 * s] >> 4);
    } else {
        scale[0] = 0.125f + 0.25f * (w[74 + s] & 15);
        scale[1] = 0.125f + 0.25f * (w[74 + s] >> 4);
        dst.b[r % 16] = d * scale[1];
    }
    dst.d[r % 16] = d * scale[0];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        // Four adjacent nibbles select four signed int8 levels for one
        // register. The second register holds the same lanes at K + 16.
        unsigned bits = 0;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            float v = __half2float(unpacked[size_t(i) * 32 + 4 * j + (l % 4) + (l / 4) * 16]);
            int level = __float2int_rn(v / scale[l / 4]);
            unsigned code;
            if constexpr (Format == 2) {
                // IQ3_XXS magnitudes are 4,12,20,28,36,44,52,62.
                code = (abs(level) >> 3) | (level < 0 ? 8 : 0);
            } else {
                // IQ2_S uses signed 8,25,43.
                code = (abs(level) >> 4) | (level < 0 ? 4 : 0);
            }
            bits |= code << (4 * l);
        }
        int lane = (r % 8) * 4 + j;
        reinterpret_cast<unsigned *>(dst.q)[2 * lane + (r % 16) / 8] = bits;
    }
}

__global__ void prepare_verify(const void *raw, void *tiles, int groups, int neurons, int iq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= neurons * groups)
        return;
    int r = i / groups, g = i % groups;
    int blk = i / 8, s = g % 8;
    int t = (r / 16) * groups + g;
    int lane = (r % 8) * 4;
    int halfrow = (r % 16) / 8;
    if (iq) {
        const auto &w = static_cast<const OddBlock *>(raw)[blk];
        auto &dst = static_cast<Tile<1> *>(tiles)[t];
        dst.d[r % 16] = w.d * w.scale[s];
#pragma unroll
        for (int j = 0; j < 4; j++)
            reinterpret_cast<unsigned *>(dst.q)[2 * (lane + j) + halfrow] =
                reinterpret_cast<const unsigned *>(&w.q[s])[j];
    } else {
        const auto &w = static_cast<const Q4K *>(raw)[blk];
        auto &dst = static_cast<Tile<0> *>(tiles)[t];
        int d = s < 4 ? w.scale[s] & 63 : (w.scale[s + 4] & 15) | ((w.scale[s - 4] >> 6) << 4);
        int b = s < 4 ? w.scale[s + 4] & 63 : (w.scale[s + 4] >> 4) | ((w.scale[s] >> 6) << 4);
        dst.d[r % 16] = __half2float(w.d) * d;
        dst.b[r % 16] = __half2float(w.dmin) * b;
        const unsigned *q = reinterpret_cast<const unsigned *>(w.q + 32 * (s / 2));
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned lo = (q[j] >> (4 * (s & 1))) & 0x0f0f0f0fu;
            unsigned hi = (q[j + 4] >> (4 * (s & 1))) & 0x0f0f0f0fu;
            reinterpret_cast<unsigned *>(dst.q)[2 * (lane + j) + halfrow] = lo | (hi << 4);
        }
    }
}

struct alignas(16) Activations {
    int8_t x[16][32];
    float d[16], sum[16];
};
__global__ void quant_verify(const float *x, Activations *a, int m, int groups, int iq) {
    int g = blockIdx.x, t = threadIdx.y, l = threadIdx.x;
    float v = t < m ? x[(t * groups + g) * 32 + l] : 0.0f;
    float mx = fabsf(v), sum = v;
    for (int step = 16; step; step >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, step));
        sum += __shfl_xor_sync(0xffffffff, sum, step);
    }
    float d = mx / 127.f;
    a[g].x[t][l] = mx == 0.f ? 0 : int(roundf(v / d));
    if (!l) {
        a[g].d[t] = iq ? __half2float(__float2half(d)) : d;
        a[g].sum[t] = sum;
    }
}
template <bool IQ> __device__ __forceinline__ unsigned expand(unsigned x) {
    unsigned v = x & 0x0f0f0f0fu;
    if constexpr (IQ)
        return (v * 2 + 0x71717171u) ^ 0x80808080u;
    return v;
}
template <int Format> __device__ __forceinline__ unsigned lookup(unsigned indices) {
    if constexpr (Format == 3) {
        return __byte_perm(0x002b1908u, 0x00d5e7f8u, indices);
    } else {
        unsigned mag = __byte_perm(0x1c140c04u, 0x3e342c24u, indices);
        unsigned sign = __byte_perm(0, 0xffffffffu, indices >> 1);
        return (mag ^ sign) + (sign & 0x01010101u);
    }
}

template <int Format, int N>
__device__ __forceinline__ void verify_dot(const Tile<Format> *weights, const Activations *a,
                                           float *y, int m, int n, int groups) {
#if __CUDA_ARCH__ >= 800
    constexpr int WARPS = 8;
    int lane = threadIdx.x, warp = threadIdx.y;
    int row = lane >> 2, col = (lane & 3) * 2;
    float acc[N][4] = {};
#pragma unroll 2
    for (int g = warp; g < groups; g += WARPS) {
        const auto &w = weights[blockIdx.x * groups + g];
        auto v = w.q[lane];
        unsigned a0, a1, a2, a3;
        if constexpr (Format < 2) {
            a0 = expand<Format == 1>(v.x);
            a1 = expand<Format == 1>(v.y);
            a2 = expand<Format == 1>(v.x >> 4);
            a3 = expand<Format == 1>(v.y >> 4);
        } else {
            a0 = lookup<Format>(v.x);
            a1 = lookup<Format>(v.y);
            a2 = lookup<Format>(v.x >> 16);
            a3 = lookup<Format>(v.y >> 16);
        }
#pragma unroll
        for (int j = 0; j < N; j++) {
            const int *x = reinterpret_cast<const int *>(a[g].x[8 * j + row]) + (lane & 3);
            int z[4] = {};
            int z1[4] = {};
            if constexpr (Format == 3) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                             "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                             : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3])
                             : "r"(a0), "r"(a1), "r"(x[0]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                             "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                             : "+r"(z1[0]), "+r"(z1[1]), "+r"(z1[2]), "+r"(z1[3])
                             : "r"(a2), "r"(a3), "r"(x[4]));
            } else
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                             "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                             : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x[0]), "r"(x[4]));
#pragma unroll
            for (int h = 0; h < 4; h++) {
                int r = row + (h / 2) * 8, c = 8 * j + col + (h % 2);
                float val = float(z[h]) * (w.d[r] * a[g].d[c]);
                if constexpr (Format == 3)
                    val += float(z1[h]) * (w.b[r] * a[g].d[c]);
                if constexpr (Format == 0)
                    val -= w.b[r] * a[g].sum[c];
                acc[j][h] += val;
            }
        }
    }
    __shared__ float part[WARPS][N][4][32];
#pragma unroll
    for (int j = 0; j < N; j++) {
#pragma unroll
        for (int h = 0; h < 4; h++)
            part[warp][j][h][lane] = acc[j][h];
    }
    __syncthreads();
    int j = warp / 4, h = warp % 4;
    if (j < N && (8 * j + col + (h % 2)) < m) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < WARPS; k++)
            s += part[k][j][h][lane];
        y[(8 * j + col + (h % 2)) * n + blockIdx.x * 16 + row + (h / 2) * 8] = s;
    }
#endif
}
template <int Format>
__global__ void run_verify(const void *w, const Activations *a, float *y, int m, int n,
                           int groups) {
    auto p = static_cast<const Tile<Format> *>(w);
    if (m <= 8)
        verify_dot<Format, 1>(p, a, y, m, n, groups);
    else
        verify_dot<Format, 2>(p, a, y, m, n, groups);
}
static_assert(sizeof(Activations) == 640);
} // namespace

extern "C" int gguf_pack_iq3_s(const void *, void *, size_t, cudaStream_t);
extern "C" int gguf_unpack_f16_cuda(const void *, void *, size_t, int, cudaStream_t);

extern "C" int gguf_verify_pack(const void *raw, void *tiles, void *scratch, int n, int groups,
                                int format, cudaStream_t stream) {
    const size_t blocks = size_t(n) * groups / 8;
    const size_t grid = (blocks * 8 + 255) / 256;
    if (format == 1) {
        int status = gguf_pack_iq3_s(raw, scratch, blocks, stream);
        if (status)
            return status;
        raw = scratch;
    } else if (format == 2 || format == 3) {
        int bytes = format == 2 ? 98 : 82;
        auto src = static_cast<const unsigned char *>(raw);
        auto tmp = static_cast<unsigned char *>(scratch);
        auto unpacked = reinterpret_cast<half *>(tmp + 128 * blocks);
        normalize_blocks<<<(blocks * bytes + 255) / 256, 256, 0, stream>>>(src, tmp, blocks, bytes);
        int status =
            gguf_unpack_f16_cuda(tmp, unpacked, blocks * 256, format == 2 ? 8 : 13, stream);
        if (status)
            return status;
        if (format == 2)
            prepare_codebook<2>
                <<<grid, 256, 0, stream>>>(src, unpacked, static_cast<Tile<2> *>(tiles), groups, n);
        else
            prepare_codebook<3>
                <<<grid, 256, 0, stream>>>(src, unpacked, static_cast<Tile<3> *>(tiles), groups, n);
        return cudaGetLastError();
    } else if (format != 0)
        return cudaErrorInvalidValue;
    prepare_verify<<<grid, 256, 0, stream>>>(raw, tiles, groups, n, format);
    return cudaGetLastError();
}

extern "C" int gguf_verify_forward(const float *x, const void *tiles, void *scratch, float *y,
                                   int m, int n, int groups, int format, cudaStream_t stream) {
    auto a = static_cast<Activations *>(scratch);
    quant_verify<<<groups, dim3(32, m <= 8 ? 8 : 16), 0, stream>>>(x, a, m, groups, format);
    switch (format) {
#define RUN(f)                                                                                     \
    case f:                                                                                        \
        run_verify<f><<<n / 16, dim3(32, 8), 0, stream>>>(tiles, a, y, m, n, groups);              \
        break
        RUN(0);
        RUN(1);
        RUN(2);
        RUN(3);
#undef RUN
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

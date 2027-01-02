// DeepSeek V4.1 decode, verification and prompt kernels. Dimensions are checked by the Rust loader.
// The entire launch sequence is capturable, including MoE routing and misses.
#include "gguf/gguf.cuh"
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cublas_v2.h>

extern "C" int gguf_unpack_expert_cuda(const void *, const uint32_t *, void *, size_t, int, cudaStream_t);
extern "C" int gguf_extended_strided_experts_cuda(int, const uint8_t *, const float *, float *,
        const uint32_t *, const uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t, size_t, bool, int64_t);
extern "C" int gguf_extended_unpack_expert_cuda(int, const uint8_t *, const uint32_t *,
        void *, size_t, int64_t);
#include <type_traits>
#include <algorithm>

extern "C" void expert_lru_ensure_partial(const uint32_t *, int, uint32_t *, uint32_t *, uint32_t *,
                                          uint32_t *, int, int, uint32_t *, uint32_t *, uint32_t *,
                                          uint32_t *, unsigned long long *, int64_t);
extern "C" void expert_gather_banks(const uint8_t *const *, uint8_t *const *, const unsigned long long *, int,
                                    const uint32_t *, const uint32_t *, const uint32_t *, int, int64_t);

namespace ds41 {
constexpr int D = 5120, F = 2304, E = 384, K = 6, H = 64, V = 129280;
static bool extended_expert_format(int kind) {
    return kind == 34 || kind == 35 || (kind >= 39 && kind <= 43) || kind == 143;
}
struct Matrix {
    const void *data;
    int type;
};
struct Layer {
    const float *af, *ab, *as, *ff, *fb, *fs, *an, *fn, *qn, *kn, *sink, *bias, *cn, *eg_gate, *ikn;
    Matrix iq, ik, iw, qa, qb, kv, oa, ob, router, sg, su, sd, ck, cg, eg_kv, gate, up, down;
    const uint8_t *host[3];
    unsigned long long bytes[3];
    int slots, resident, engram_kind;
};
struct alignas(16) Cache {
    uint32_t slot[E], expert[E], age[E], tick, miss[K], dst[K], count;
    unsigned long long stats[2];
};
struct State {
    float h[4 * D], pre[4];
};
// Keep float4 operands 16-byte aligned, including after the HC partials.
// Physical blocks are owned by xInfer's block manager. Store every
// activation needed for an exact continuation, including the first half
// of a ratio-two compressor pair. No sequence-scoped state is replayed.
// FP8 times a power of two and E2M1 times E4M3 both fit exactly in
// BF16. Only store values *after* model rounding. The unfinished
// compressor pair still needs its original FP32 values.
using Stored = __nv_bfloat16;
struct alignas(16) SharedKeys {
    // Model-native E2M1, low nibble first. KV uses one E4M3
    // scale per 16 values. Index scales are powers of two per warp.
    uint8_t values[256], scales[32], index[64], exponent[4];
};
static_assert(sizeof(SharedKeys) == 368);
struct alignas(16) History {
    // Followed by one 512-element window row per target layer.
    SharedKeys keys[4];
    float pair[3][2][512];
};
// Up to 16 rows route together. Cache metadata belongs to the stream
// owner. The scratch IDs only live until the next expert group.
struct Routes {
    uint32_t ids[16 * K], slots[16 * K], miss[16 * K], dst[16 * K], count;
};
// Sort only the route indices. The activations stay in their original
// workspaces and each down projection writes to its original top-k position.
// This preserves both the Q8 reduction order and the final weighted sum.
constexpr int MaxRoutes = 64 * K;
struct RouteList {
    uint32_t ids[MaxRoutes], source[MaxRoutes];
    uint32_t jobs[16 * K], njobs;
    uint32_t wide[16 * K / 8], nwide;
};
// Each Q5_K group has a scale and a minimum for 32 weights. Pack the
// activation sums once so an integer MMA can apply both corrections.
struct alignas(16) QuantTile {
    int q[2][128];
    int sum[32];
    float d[32];
};
constexpr int MaxContext = 1024 * 1024;
constexpr int LocalScores = 128 * 1024, RankTile = 32;
// DeepSeek V4.1 Flash's second-level indexers reuse the block shortlist
// computed by the last compressor, including the newest (possibly partial) block.
constexpr int CandidateSource = 20, CandidateBlocks = 2048, BlockWidth = 8;
constexpr int CandidateSpan = CandidateBlocks * BlockWidth;
struct Work {
    State state;
    int pos, token;
    alignas(16) uint8_t rows[24 * 272];
    History *pool;
    SharedKeys *long_keys;
    float *long_scores;
    size_t ring, stride;
    uint32_t pages[MaxContext / 64];
    int expert_offset;
    alignas(16) float iq[4096], ik[128], iw[32], draft_rank[V / 8], latent[512];
    int pick[512];
    alignas(16) int candidates[CandidateBlocks];
    float x[D], y[D], mix[8 * 25], a[24], f[24], qr[1280], q[H * 512], kv[512], out[H * 512], z[8192];
    // After indexing and before MoE these projections are dead. The
    // split decode kernel needs scratch separate from its selected rows.
    union {
        struct {
            float ck[512], cg[512], eg[6144], eg_kv[5 * D];
            alignas(16) float gate[(K + 1) * F], up[(K + 1) * F], down[(K + 1) * D];
        };
        float partial[3 * H * 514];
    };
    float scores[E], weights[K];
    uint32_t ids[K], slots[K];
    block_q8_1 q8[H * 512 / 32];
    // Vocabulary projection runs after all layers. During prefill this
    // storage can hold a transposed panel of 32 Q8 activations.
    union {
        // Ranking ends before the next projection or attention reduction.
        // The draft Markov scores must remain separate from vocabulary logits.
        float rank[LocalScores];
        Stored selected[512][512];
        float logits[V];
        QuantTile panel[256];
    };
    // Only cache owners have a prefix of Cache records. Work arrays
    // stay contiguous for batched kernels, independent of model depth.
    __host__ __device__ Cache &cache(int i) const {
        return reinterpret_cast<Cache *>(const_cast<Work *>(this))[-1 - i];
    }
    alignas(16) float taps[3 * D];
    int chain[6];
    float confidence[5];
    Routes routes;
    RouteList grouped;
};

// The z dimension indexes contiguous position workspaces. A single
// position uses the same kernels, including when its workspace is standalone.
template <class T> __device__ __forceinline__ T *position(T *field, unsigned r = blockIdx.z) {
    using Byte = typename std::conditional<std::is_const<T>::value, const char, char>::type;
    return reinterpret_cast<T *>(reinterpret_cast<Byte *>(field) + sizeof(Work) * r);
}

__device__ __forceinline__ int physical(Work *w, int p) {
    return w->pages[p >> 6] * 64 + (p & 63);
}
__device__ __forceinline__ History &at(Work *w, int p) {
    size_t slot = w->long_keys ? unsigned(p) % unsigned(w->ring) : physical(w, p);
    return *reinterpret_cast<History *>(reinterpret_cast<char *>(w->pool) + slot * w->stride);
}
__device__ __forceinline__ Stored *window_row(Work *w, int p, int layer) {
    return reinterpret_cast<Stored *>(&at(w, p) + 1) + layer * 512;
}
// Sources 0..2 produce one row per pair. Source 3 produces both.
// Each pair is contained within a physical 64-token scheduler page.
__host__ __device__ constexpr size_t key_slot(size_t index, int src) {
    return (index / 2) * 5 + src + (src == 3 ? index % 2 : 0);
}
__device__ __forceinline__ SharedKeys &keys(Work *w, int p, int src) {
    int index = physical(w, p);
    return w->long_keys ? w->long_keys[key_slot(index, src)] : at(w, p).keys[src];
}
static_assert(offsetof(Work, x) % 16 == 0 && offsetof(Work, qr) % 16 == 0 && offsetof(Work, eg) % 16 == 0 &&
              offsetof(Work, iq) % 16 == 0 && offsetof(SharedKeys, index) % 16 == 0 &&
              offsetof(Work, gate) % 16 == 0);
__device__ float fp8(uint8_t x) {
    __nv_fp8_e4m3 v;
    v.__x = x;
    return float(v);
}
__device__ float scale(uint8_t s) { return __uint_as_float(s ? unsigned(s) << 23 : 0x00400000u); }
__device__ float fp4(int v) {
    // Twice the E2M1 magnitudes in two registers. PRMT selects one byte.
    int twice = __byte_perm(0x03020100, 0x0c080604, v & 7) & 255;
    return (v & 8 ? -.5f : .5f) * twice;
}
__device__ float round4(float x) {
    float a = fabsf(x);
    return copysignf(a <= .25f    ? 0
                     : a < .75f   ? .5f
                     : a <= 1.25f ? 1
                     : a < 1.75f  ? 1.5f
                     : a <= 2.5f  ? 2
                     : a < 3.5f   ? 3
                     : a <= 5     ? 4
                                  : 6,
                     x);
}
__device__ float round8(float x) {
    float a = warp_reduce_max(fabsf(x));
    float s = exp2f(ceilf(log2f(fmaxf(a, 1.e-4f) / 448.f)));
    return float(__nv_fp8_e4m3(x / s)) * s;
}
__device__ float kquant(const void *p, int type, int i) {
    int g = i % 256 / 32, j = i % 32;
    uint8_t sc, m;
    if (type == 13) {
        auto &b = ((const block_q5_K *)p)[i / 256];
        get_scale_min_k4(g, b.scales, sc, m);
        int q = ((b.qs[g / 2 * 32 + j] >> (4 * (g % 2))) & 15) | ((b.qh[j] >> g & 1) << 4);
        return __low2float(b.dm) * sc * q - __high2float(b.dm) * m;
    }
    if (type == 12) {
        auto &b = ((const block_q4_K *)p)[i / 256];
        get_scale_min_k4(g, b.scales, sc, m);
        return __low2float(b.dm) * sc * ((b.qs[g / 2 * 32 + j] >> (4 * (g % 2))) & 15) -
               __high2float(b.dm) * m;
    }
    if (type == 14) {
        auto &b = ((const block_q6_K *)p)[i / 256];
        int l = g % 4;
        int q = ((b.ql[g / 4 * 64 + l % 2 * 32 + j] >> (4 * (l / 2))) & 15) |
                ((b.qh[g / 4 * 32 + j] >> (2 * l) & 3) << 4);
        return __half2float(b.d) * b.scales[i % 256 / 16] * (q - 32);
    }
    auto &b = ((const block_q8_0 *)p)[i / 32];
    return __half2float(b.d) * b.qs[j];
}
// Expand only dense matrices on load. MoE banks always keep their native format.
__global__ void unpack(const uint8_t *p, const uint8_t *sc, int type, int cols, void *dst, bool f32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = type == 0 ? reinterpret_cast<const float *>(p)[i]
              : type == 30    ? __uint_as_float(unsigned(((const uint16_t *)p)[i]) << 16)
              : type == 100 ? fp8(p[i]) * scale(sc[(i / cols / 32) * (cols / 32) + (i % cols) / 32])
                            : kquant(p, type, i);
    if (f32)
        ((float *)dst)[i] = v;
    else
        ((half *)dst)[i] = __float2half(v);
}
__global__ void embed(Work *w, Matrix mat) {
    w += blockIdx.z;
    int j = blockIdx.x * 256 + threadIdx.x, i = w->token * D + j;
    float x = mat.type == 1 ? __half2float(((const half *)mat.data)[i]) : kquant(mat.data, mat.type, i);
    for (int c = 0; c < 4; c++)
        w->state.h[c * D + j] = x;
    if (j < 4)
        w->state.pre[j] = (j == 0);
}

template <int N, int C, int Groups = 1>
__global__ void gemv(const half *__restrict__ mat, const float *__restrict__ x, float *y) {
    x = position(x);
    y = position(y);
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    const uint4 *a = (const uint4 *)(mat + row * C);
    auto b = (const float4 *)(x + row / (N / Groups) * C);
    float acc = 0;
#pragma unroll 4
    for (int i = threadIdx.x; i < C / 8; i += 32) {
        uint4 vec = a[i];
        auto v = (const half2 *)&vec;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float4 s = b[2 * i + j];
            float2 lo = __half22float2(v[2 * j]), hi = __half22float2(v[2 * j + 1]);
            acc += lo.x * s.x + lo.y * s.y + hi.x * s.z + hi.y * s.w;
        }
    }
    acc = warp_reduce_sum(acc);
    if (!threadIdx.x)
        y[row] = acc;
}

// One warp per output row. All six selected experts are in the same grid.
// No host readback, sorting, or materialization of dequantized expert weights.
template <int N, int C, int Groups, class Block, int QK, int Lanes, int Step, vec_dot_q_cuda_t dot>
__global__ void qmv(const Block *mat, const block_q8_1 *x, float *y, const uint32_t *ids) {
    x = position(x);
    y = position(y);
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int e = ids ? position(ids)[blockIdx.y] : 0;
    if constexpr (C == F || (N == F && C == D)) {
        if (e < 0) {
            if (!threadIdx.x) y[blockIdx.y * N + row] = 0;
            return;
        }
    }
    mat += (size_t(e) * N + row) * (C / QK);
    x += ((C == F ? blockIdx.y : 0) + row / (N / Groups)) * (C / 32);
    // Adjacent lanes use 36-byte-stride Q8 blocks. A shared copy
    // turns those scattered global loads into conflict-free bank reads.
    if constexpr (C == F || (N == F && C == D)) {
        static_assert(sizeof(block_q8_1) == 9 * sizeof(int));
        __shared__ int tile[C / 32 * 9];
        for (int i = threadIdx.y * 32 + threadIdx.x; i < C / 32 * 9; i += blockDim.y * 32)
            tile[i] = reinterpret_cast<const int *>(x)[i];
        __syncthreads();
        x = reinterpret_cast<const block_q8_1 *>(tile);
    }
    float sum = 0;
#pragma unroll 2
    for (int i = threadIdx.x / Lanes; i < C / QK; i += 32 / Lanes)
        sum += dot(mat + i, x + i * (QK / 32), Step * (threadIdx.x % Lanes));
    sum = warp_reduce_sum(sum);
    if (!threadIdx.x)
        y[blockIdx.y * N + row] = sum;
}

// Original safetensors: low nibble first, one E8M0 scale per 32 weights.
// Each expert's codes and scales are adjacent in its staging slot.
template <int N, int C>
__global__ void mx4(const uint8_t *mat, const float *x, float *y, const uint32_t *ids) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    x = position(x);
    y = position(y);
    mat += size_t(position(ids)[blockIdx.y]) * (N * C / 2 + N * C / 32);
    if (C == F)
        x += blockIdx.y * C;
    float sum = 0;
    for (int i = threadIdx.x * 8; i < C; i += 256) {
        unsigned u = ((const unsigned *)mat)[(row * C + i) / 8];
        float s = scale(mat[N * C / 2 + (row * C + i) / 32]);
        float t = 0;
#pragma unroll
        for (int l = 0; l < 8; l++)
            t += fp4(u >> (l * 4)) * x[i + l];
        sum += s * t;
    }
    sum = warp_reduce_sum(sum);
    if (!threadIdx.x)
        y[blockIdx.y * N + row] = sum;
}

__global__ void pack_rows(const float *x, block_q8_1 *out, int c) {
    quantize_q8_1_row(position(x), position(out), c, c);
}

// In the dense projections the same packed column block contributes
// to multiple positions. Keep one independent accumulator per position,
// using the exact qmv reduction order. Adjacent CTAs share weights in L2.
template <int N, int C, int Groups, class Block, int QK, int Lanes, int Step, vec_dot_q_cuda_t dot, int Rows>
__global__ void dense_rows(const Block *__restrict__ mat, const block_q8_1 *__restrict__ x,
                           float *__restrict__ y) {
    int row = blockIdx.z * blockDim.y + threadIdx.y;
    mat += row * (C / QK);
    x += row / (N / Groups) * (C / 32);
    float sum[Rows] = {};
#pragma unroll 2
    for (int i = threadIdx.x / Lanes; i < C / QK; i += 32 / Lanes) {
#pragma unroll
        for (int j = 0; j < Rows; ++j)
            sum[j] += dot(mat + i, position(x, blockIdx.x * Rows + j) + i * (QK / 32),
                          Step * (threadIdx.x % Lanes));
    }
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
        float v = warp_reduce_sum(sum[j]);
        if (!threadIdx.x)
            position(y, blockIdx.x * Rows + j)[row] = v;
    }
}

static_assert(sizeof(QuantTile) * 256 <= sizeof(Work::logits));
__device__ QuantTile *quant_scratch(Work *w, int group, int half_tile) {
    return w[2 * group + half_tile].panel;
}
template <int C> __global__ void transpose_q8(Work *w) {
    int t = threadIdx.x, r = t / 8, j = t % 8;
    int group = blockIdx.y, b = blockIdx.z;
    const auto &x = w[b * 32 + r].q8[group * (C / 32) + blockIdx.x];
    auto &p = quant_scratch(w, group, b)[blockIdx.x];
    int v = ((const int *)x.qs)[j];
    p.q[j / 4][r * 4 + j % 4] = v;
    int a = ggml_cuda_dp4a(0x01010101, v, 0);
#pragma unroll
    for (int k = 4; k; k >>= 1)
        a += __shfl_xor_sync(~0u, a, k);
    if (!j) {
        p.sum[r] = a;
        p.d[r] = __low2float(x.ds);
    }
}

template <int N, int C, int Groups>
__global__ void q5_mma(const block_q5_K *__restrict__ mat, Work *w, float *y) {
    int lane = threadIdx.x, i = lane / 4, j = lane % 4;
    int row = (blockIdx.x * blockDim.y + threadIdx.y) * 16;
    const QuantTile *x = quant_scratch(w, row / (N / Groups), blockIdx.z);
    float acc[4][4] = {};
#pragma unroll 1
    for (int b = 0; b < C / 256; b++) {
        const block_q5_K *a = mat + (row + i) * (C / 256) + b;
        unsigned hi[2][2];
        float2 scale[2];
#pragma unroll
        for (int z = 0; z < 2; z++) {
            const auto &q = a[z * 8 * (C / 256)];
            scale[z] = __half22float2(q.dm);
            hi[z][0] = ((const int *)q.qh)[j];
            hi[z][1] = ((const int *)q.qh)[j + 4];
        }
#pragma unroll 1
        for (int g = 0; g < 8; g++) {
            int v[4];
            float ds[2], dm[2];
#pragma unroll
            for (int z = 0; z < 2; z++) {
                const auto &q = a[z * 8 * (C / 256)];
                uint8_t sc, m;
                get_scale_min_k4(g, q.scales, sc, m);
                ds[z] = scale[z].x * sc;
                dm[z] = scale[z].y * m;
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    int l = ((const int *)q.qs)[(g / 2) * 8 + j + k * 4];
                    v[z + 2 * k] =
                        ((l >> ((g % 2) * 4)) & 0x0f0f0f0f) | (((hi[z][k] >> g) << 4) & 0x10101010);
                }
            }
            const auto &p = x[b * 8 + g];
#pragma unroll
            for (int panel = 0; panel < 4; panel++) {
                int l = panel * 32 + lane;
                int dot[4];
#if __CUDA_ARCH__ >= 800
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                    : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                    : "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(p.q[0][l]), "r"(p.q[1][l]), "r"(0));
#else
                // Builds for pre-Ampere devices use the warp dot product path.
                asm("trap;");
#endif
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    int r = panel * 8 + 2 * j + k % 2;
                    acc[panel][k] += p.d[r] * (dot[k] * ds[k / 2] - p.sum[r] * dm[k / 2]);
                }
            }
        }
    }
#pragma unroll
    for (int panel = 0; panel < 4; panel++)
#pragma unroll
        for (int k = 0; k < 4; k++)
            position(y, 32 * blockIdx.z + panel * 8 + 2 * j + k % 2)[row + i + 8 * (k / 2)] = acc[panel][k];
}

struct PromptScratch;
struct PromptOps {
    PromptScratch *scratch;
    cublasHandle_t blas;
    int status;
};
static int prompt_dense(cudaStream_t, PromptOps &, Matrix, const float *, float *, int, int, int, int);

template <int N, int C, int Groups = 1>
void mv(cudaStream_t stream, Matrix m, const float *x, float *y, Work *w, const uint32_t *ids = nullptr,
        bool reuse = false, int n = 1, PromptOps *ops = nullptr) {
    if (ops && !ids) {
        if (ops->status) return;
        if ((m.type == 8 || m.type == 13) && C <= 8192 && N / Groups <= H * 512) {
            ops->status = prompt_dense(stream, *ops, m, x, y, n, N, C, Groups);
            return;
        }
        // Other dense formats may need their own activation pack.
        reuse = false;
    }
    dim3 grid(N / 4, ids ? K : 1, n), block(32, 4);
    if (m.type == 1)
        return gemv<N, C, Groups><<<grid, block, 0, stream>>>((const half *)m.data, x, y);
    if (m.type == 101)
        return mx4<N, C><<<grid, block, 0, stream>>>((const uint8_t *)m.data, x, y, ids);
    if (ids) {
        grid.x = N / 8;
        block.y = 8;
    }
    // Preserve the Q8 activation cache even if this expert bank uses a
    // direct packed dot, since the next mixed-format bank may reuse it.
    if (!reuse)
        pack_rows<<<dim3(C / 256, ids && C == F ? K : Groups, n), 256, 0, stream>>>(x, w->q8, C);
    if (ids && extended_expert_format(m.type)) {
        gguf_extended_strided_experts_cuda(m.type, static_cast<const uint8_t *>(m.data), x, y,
            ids, nullptr, C, N, K, K, n, sizeof(Work), C != F, (int64_t)stream);
        return;
    }
    if (!ids && n == 5 && m.type == 13) {
        if constexpr (N == V)
            return dense_rows<N, C, Groups, block_q5_K, 256, 16, 2, vec_dot_q5_K_q8_1, 5>
                <<<dim3(1, 1, N / 4), block, 0, stream>>>((const block_q5_K *)m.data, w->q8, y);
    }
    if (!ids && n == 6) {
        if (m.type == 13)
            return dense_rows<N, C, Groups, block_q5_K, 256, 16, 2, vec_dot_q5_K_q8_1, 6>
                <<<dim3(1, 1, N / 4), block, 0, stream>>>((const block_q5_K *)m.data, w->q8, y);
        if (m.type == 8)
            return dense_rows<N, C, Groups, block_q8_0, 32, 4, 2, vec_dot_q8_0_q8_1, 6>
                <<<dim3(1, 1, N / 4), block, 0, stream>>>((const block_q8_0 *)m.data, w->q8, y);
    }
    if (!ids && n >= 4) {
        if (m.type == 13) {
#ifndef NO_BF16_KERNEL
            if constexpr (N >= 1024 && C >= 1280 && C <= 8192 && (N / Groups) % 16 == 0 && Groups <= 32) {
                if (n == 64) {
                    transpose_q8<C><<<dim3(C / 32, Groups, 2), 256, 0, stream>>>(w);
                    constexpr int warps = 1;
                    return q5_mma<N, C, Groups><<<dim3(N / (16 * warps), 1, 2), dim3(32, warps), 0, stream>>>(
                        (const block_q5_K *)m.data, w, y);
                }
            }
#endif
            if (n % 4 == 0)
                return dense_rows<N, C, Groups, block_q5_K, 256, 16, 2, vec_dot_q5_K_q8_1, 4>
                    <<<dim3(n / 4, 1, N / 4), block, 0, stream>>>((const block_q5_K *)m.data, w->q8, y);
            if (n % 3 == 0)
                return dense_rows<N, C, Groups, block_q5_K, 256, 16, 2, vec_dot_q5_K_q8_1, 3>
                    <<<dim3(n / 3, 1, N / 4), block, 0, stream>>>((const block_q5_K *)m.data, w->q8, y);
        }
        if (m.type == 8 && n % 4 == 0)
            return dense_rows<N, C, Groups, block_q8_0, 32, 4, 2, vec_dot_q8_0_q8_1, 4>
                <<<dim3(n / 4, 1, N / 4), block, 0, stream>>>((const block_q8_0 *)m.data, w->q8, y);
    }
#define DOT(T, B, Q, L, S)                                                                                   \
    case T:                                                                                                  \
        qmv<N, C, Groups, block_##B, Q, L, S, vec_dot_##B##_q8_1>                                            \
            <<<grid, block, 0, stream>>>((const block_##B *)m.data, w->q8, y, ids);                          \
        break
    // Only instantiate routed bank formats for the two expert shapes.
    if constexpr ((C == D && N == F) || (C == F && N == D)) {
        switch (m.type) {
            DOT(10, q2_K, 256, 16, 1);
            DOT(11, q3_K, 256, 16, 1);
            DOT(16, iq2_xxs, 256, 8, 1);
            DOT(17, iq2_xs, 256, 8, 1);
            DOT(18, iq3_xxs, 256, 8, 1);
            DOT(19, iq1_s, 256, 8, 1);
            DOT(20, iq4_nl, 32, 4, 1);
            DOT(21, iq3_s, 256, 8, 1);
            DOT(22, iq2_s, 256, 8, 1);
            DOT(23, iq4_xs, 256, 8, 1);
            DOT(29, iq1_m, 256, 8, 1);
        }
    }
    switch (m.type) {
        DOT(12, q4_K, 256, 16, 2);
        DOT(13, q5_K, 256, 16, 2);
        DOT(14, q6_K, 256, 32, 1);
        DOT(8, q8_0, 32, 4, 2);
    }
#undef DOT
}

__device__ float reduce(float v) {
    __shared__ float warp[32];
    int t = threadIdx.x;
    v = warp_reduce_sum(v);
    if (t % 32 == 0)
        warp[t / 32] = v;
    __syncthreads();
    v = warp_reduce_sum(t % 32 < blockDim.x / 32 ? warp[t % 32] : 0);
    __syncthreads();
    return v;
}

// A 24-row HC projection underfills Hopper. Split the dot products
// eight ways, and run the independent lagged pre-mix in the same grid.
__global__ void project_hc(const float *h, const float *mat, float *mix, const float *pre,
                           const float *norm_w, float *x) {
    h = position(h);
    mix = position(mix);
    pre = position(pre);
    x = position(x);
    int t = threadIdx.x, row = blockIdx.x % 25, part = blockIdx.x / 25;
    if (blockIdx.x == 200) {
        float v[10], sum = 0;
#pragma unroll
        for (int k = 0; k < 10; k++) {
            int j = t + 512 * k;
            float a = 0;
            for (int l = 0; l < 4; l++)
                a += pre[l] * h[j + l * D];
            v[k] = a;
            sum += a * a;
        }
        float inv = rsqrtf(reduce(sum) / D + 1.e-20f);
#pragma unroll
        for (int k = 0; k < 10; k++)
            x[t + 512 * k] = v[k] * inv * norm_w[t + 512 * k];
        return;
    }
    float dot = 0;
#pragma unroll
    for (int k = 0; k < 5; k++) {
        int j = t + 512 * (part + 8 * k);
        dot += h[j] * (row == 24 ? h[j] : mat[row * 4 * D + j]);
    }
    dot = reduce(dot);
    if (!t)
        mix[blockIdx.x] = dot;
}
__device__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
__global__ void sinkhorn(const float *mix, const float *bias, const float *s, float *out) {
    mix = position(mix);
    out = position(out);
    int t = threadIdx.x;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 8; i++)
        sum += mix[25 * i + t % 25];
    float mag = __shfl_sync(~0u, sum, 24);
    float v = sum * rsqrtf(mag / (4 * D) + 1.e-20f) * s[min(t / 4, 2)] + bias[t % 24];
    if (t < 4)
        out[t] = sigmoid(v) + 1.e-6f;
    if (t >= 4 && t < 8)
        out[t] = 2 * sigmoid(v);
    float peak = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, 2));
    v = __expf(v - peak);
#pragma unroll 4
    for (int i = 0; i < 20; i++) {
        float r = v + __shfl_xor_sync(~0u, v, 1);
        r += __shfl_xor_sync(~0u, r, 2);
        v = i == 0 ? v / r + 1.e-6f : v / (r + 1.e-6f);
        // The matrix starts at lane 8, so use explicit column indices.
        int b = 8 + t % 4;
        float c = __shfl_sync(~0u, v, b) + __shfl_sync(~0u, v, b + 4) + __shfl_sync(~0u, v, b + 8) +
                  __shfl_sync(~0u, v, b + 12);
        v /= c + 1.e-6f;
    }
    if (t >= 8 && t < 24)
        out[t] = v;
}
template <int N>
__global__ void norm(const float *x, const float *weight, float *y, const float *pre = nullptr) {
    x = position(x);
    y = position(y);
    if (pre) pre = position(pre);
    constexpr int B = N < 512 ? N : 512;
    float val[(N + B - 1) / B], sum = 0;
    for (int j = threadIdx.x; j < N; j += B) {
        float v = pre ? 0 : x[j];
        if (pre)
            for (int l = 0; l < 4; l++)
                v += pre[l] * x[j + l * N];
        val[j / B] = v;
        sum += v * v;
    }
    float inv = rsqrtf(reduce(sum) / N + 1.e-20f);
    for (int j = threadIdx.x; j < N; j += B)
        y[j] = val[j / B] * inv * weight[j];
}
template <int Routed = K> __global__ void post(Work *w, const float *mix, bool moe) {
    w = position(w);
    mix = position(mix);
    int j = blockIdx.x * 256 + threadIdx.x;
    float v = moe ? w->down[Routed * D + j] : w->y[j];
    if (moe)
        for (int i = 0; i < Routed; i++)
            v += w->down[i * D + j] * w->weights[i];
    float h[4];
    for (int l = 0; l < 4; l++)
        h[l] = w->state.h[l * D + j];
    for (int l = 0; l < 4; l++) {
        float x = mix[4 + l] * v;
        for (int k = 0; k < 4; k++)
            x += mix[8 + 4 * k + l] * h[k];
        w->state.h[l * D + j] = x;
    }
    if (moe && j < 4)
        w->state.pre[j] = mix[j];
}

__global__ void unpack_rows(Work *w, int kind) {
    w += blockIdx.z;
    int j = threadIdx.x;
    const auto *row = w->rows + 272 * blockIdx.x;
    float value;
    if (kind == 20) {
        const auto &b = reinterpret_cast<const block_iq4_nl *>(row)[j / 32];
        const unsigned q = (b.qs[j % 16] >> ((j & 16) ? 4 : 0)) & 15;
        value = __half2float(b.d) * kvalues_iq4nl_cu[q];
    } else if (kind == 8) {
        const auto &b = reinterpret_cast<const block_q8_0 *>(row)[j / 32];
        value = __half2float(b.d) * b.qs[j % 32];
    } else {
        value = fp8(row[j]) * scale(row[256 + j / 32]);
    }
    w->eg[blockIdx.x * 256 + j] = value;
}
__global__ void inject(Work *w, const float *weight) {
    w += blockIdx.z;
    int base = blockIdx.x * D;
    float a = 0, b = 0, dot = 0;
    for (int j = threadIdx.x; j < D; j += 512) {
        float q = w->state.h[base + j], k = w->eg_kv[base + j];
        a += q * q;
        b += k * k;
        dot += q * k * weight[base + j];
    }
    a = reduce(a);
    b = reduce(b);
    dot = reduce(dot);
    float z = dot * rsqrtf(a / D + 1.e-20f) * rsqrtf(b / D + 1.e-20f) * rsqrtf(float(D));
    float gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(z), 1.e-6f)), z));
    for (int j = threadIdx.x; j < D; j += 512)
        w->state.h[base + j] += gate * w->eg_kv[4 * D + j];
}

__device__ float rotate(float v, int j, int pos, bool yarn) {
    if (j < 0)
        return v;
    int k = j / 2;
    float f = powf(yarn ? 160000.f : 10000.f, -k / 32.f);
    if (yarn) {
        float lo = floorf(32 * logf(65536.f / (32 * 6.2831853f)) / logf(160000.f));
        float hi = ceilf(32 * logf(65536.f / 6.2831853f) / logf(160000.f));
        float ramp = __saturatef((k - lo) / (hi - lo));
        f *= 1 - ramp * 0.9375f;
    }
    float other = __shfl_xor_sync(~0u, v, 1);
    float s, c;
    __sincosf(pos * f, &s, &c);
    return v * c + (j % 2 ? other : -other) * s;
}
__global__ void window(Work *w, int layer, bool yarn, const float *weight) {
    w += blockIdx.z;
    int j = threadIdx.x;
    float v = w->kv[j];
    float inv = rsqrtf(reduce(v * v) / 512 + 1.e-20f);
    window_row(w, w->pos, layer)[j] = round8(rotate(v * inv * weight[j], j - 448, w->pos, yarn));
}
__global__ void compress(Work *w, int layer, int ratio, const float *weight, int parity = -1) {
    w += blockIdx.z;
    if (parity >= 0 && (w->pos & 1) != parity)
        return;
    int j = threadIdx.x;
    float v = w->ck[j];
    if (ratio == 2) {
        auto &pair = at(w, w->pos & ~1).pair[(layer - 2) / 6];
        if (!(w->pos & 1)) {
            pair[0][j] = v;
            pair[1][j] = w->cg[j];
            return;
        }
        v += (pair[0][j] - v) * sigmoid(pair[1][j] - w->cg[j]);
    }
    float inv = rsqrtf(reduce(v * v) / 512 + 1.e-20f);
    w->latent[j] = v * inv * weight[j];
}
// Encode the exact same ties and signed zeros as round4. Both lanes
// participate in the shuffle before the even lane writes the two codes.
__device__ void store_pair(uint8_t *dst, int j, float x) {
    float v = round4(x);
    unsigned bits = __float_as_uint(v);
    unsigned mag = bits & 0x7fffffff;
    // Normal E2M1 starts at 1.0 (code 2). The only nonzero
    // subnormal is 0.5 (code 1).
    unsigned code = (bits >> 31) * 8 + (mag >= 0x3f800000 ? (mag >> 22) - 252 : unsigned(mag != 0));
    unsigned other = __shfl_xor_sync(~0u, code, 1);
    if (!(j & 1)) dst[j / 2] = code | (other << 4);
}
__global__ void write_kv(Work *w, int src, int ratio, bool indexed, const float *weight) {
    w += blockIdx.z;
    if ((w->pos + 1) % ratio)
        return;
    int j = threadIdx.x, p = w->pos + 1 - ratio;
    float x = rotate(w->latent[j], j - 448, p, true);
    float a = fabsf(x);
    for (int m = 8; m; m >>= 1)
        a = fmaxf(a, __shfl_xor_sync(~0u, a, m));
    float s = float(__nv_fp8_e4m3(fmaxf(a / 6.f, 1.f / 512)));
    auto &row = keys(w, w->pos, src);
    store_pair(row.values, j, x / s);
    if (!(j % 16)) row.scales[j / 16] = __nv_fp8_e4m3(s).__x;
    if (indexed) {
        x = j < 128 ? w->ik[j] : 0;
        float inv = rsqrtf(reduce(x * x) / 128 + 1.e-20f);
        if (j < 128) {
            x = rotate(x * inv * weight[j], j - 64, p, true);
            s = exp2f(ceilf(log2f(fmaxf(1.e-30f, warp_reduce_max(fabsf(x)) / 6))));
            store_pair(row.index, j, x / s);
            if (!(j % 32)) row.exponent[j / 32] = __float_as_uint(s) >> 23;
        }
    }
}
__global__ void index_query(Work *w) {
    w += blockIdx.z;
    int j = blockIdx.x * 128 + threadIdx.x;
    float x = rotate(w->iq[j], int(threadIdx.x) - 64, w->pos, true);
    float s = exp2f(ceilf(log2f(fmaxf(1.e-30f, warp_reduce_max(fabsf(x)) / 6))));
    w->iq[j] = s * round4(x / s);
}
// Candidate blocks are stored in chronological order, so only the final
// block can be short. Never score an unwritten key or a future draft row.
__device__ __forceinline__ int candidate_count(int n) {
    return CandidateSpan - BlockWidth + (n - 1) % BlockWidth + 1;
}
__device__ __forceinline__ int key_index(const int *blocks, int i) {
    return blocks ? blocks[i / BlockWidth] * BlockWidth + i % BlockWidth : i;
}
__global__ void rank_keys(Work *w, int src, int ratio, bool restrict_keys) {
    w += blockIdx.z;
    int i = blockIdx.x * 4 + threadIdx.y;
    int n = (w->pos + 1) / ratio;
    const int *blocks = restrict_keys && n > CandidateSpan ? w->candidates : nullptr;
    if (blocks) n = candidate_count(n);
    float *rank = n <= LocalScores ? w->rank : w->long_scores + size_t(blockIdx.z) * MaxContext;
    for (; i < n && n > 512; i += gridDim.x * 4) {
        int j = threadIdx.x * 4;
        const auto &row = keys(w, (key_index(blocks, i) + 1) * ratio - 1, src);
        unsigned codes = row.index[j / 2] | (row.index[j / 2 + 1] << 8);
        float s = scale(row.exponent[j / 32]);
        float4 k = make_float4(s * fp4(codes), s * fp4(codes >> 4), s * fp4(codes >> 8), s * fp4(codes >> 12));
        float sum = 0;
        for (int h = 0; h < 32; h++) {
            float4 q = *(float4 *)&w->iq[h * 128 + j];
            sum += fmaxf(warp_reduce_sum(k.x * q.x + k.y * q.y + k.z * q.z + k.w * q.w), 0.f) * w->iw[h];
        }
        if (!j)
            rank[i] = sum;
    }
}
__device__ __forceinline__ unsigned score_key(float x) {
    unsigned bits = __float_as_uint(x);
    return bits ^ (bits >> 31 ? ~0u : 0x80000000u);
}
// Select by score and emit absolute positions in history order, breaking
// ties by position. One CTA of 512 threads owns each query.
__device__ void select_top(const float *rank, int n, int count, int *pick, const int *blocks) {
    int t = threadIdx.x;
    unsigned prefix = 0;
    int left = count;
    if (n <= 16384) {
        unsigned key[32];
        for (int i = t; i < n; i += 512)
            key[i / 512] = score_key(rank[i]);
        for (unsigned b = 1u << 31; b; b >>= 1) {
            int cnt = 0;
            for (int i = t; i < n; i += 512)
                cnt += ((key[i / 512] & -b) == (prefix | b));
            int total = int(reduce(float(cnt)));
            if (total >= left)
                prefix |= b;
            else
                left -= total;
        }
    } else {
        __shared__ unsigned hist[256], threshold;
        __shared__ int remaining;
        unsigned mask = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (t < 256)
                hist[t] = 0;
            __syncthreads();
            for (int i = t; i < n; i += 512) {
                unsigned k = score_key(rank[i]);
                if ((k & mask) == prefix)
                    atomicAdd(hist + ((k >> shift) & 255), 1u);
            }
            __syncthreads();
            if (!t) {
                int bin = 255;
                while (bin > 0 && int(hist[bin]) < left)
                    left -= int(hist[bin--]);
                threshold = prefix | (unsigned(bin) << shift);
                remaining = left;
            }
            __syncthreads();
            prefix = threshold;
            left = remaining;
            mask |= 255u << shift;
        }
    }
    // Two counts packed per warp. At most 512 values per tile, so neither
    // half carries into the other. Running totals are kept as full ints.
    __shared__ int counts[16];
    int used = 0, eq = 0, lane = t % 32;
    for (int base = 0; base < n; base += 512) {
        int i = base + t;
        unsigned k = i < n ? score_key(rank[i]) : 0;
        unsigned gt = __ballot_sync(~0u, i < n && k > prefix);
        unsigned tie = __ballot_sync(~0u, i < n && k == prefix);
        if (!lane)
            counts[t / 32] = __popc(gt) + (__popc(tie) << 16);
        __syncthreads();
        unsigned prior = (1u << lane) - 1;
        int before = __popc(gt & prior) + (__popc(tie & prior) << 16);
        int total = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int c = counts[j];
            if (j < t / 32)
                before += c;
            total += c;
        }
        int ties = eq + (before >> 16);
        int idx = used + (before & 65535) + min(left, ties);
        if (i < n && (k > prefix || (k == prefix && ties < left)))
            pick[idx] = key_index(blocks, i);
        used += total & 65535;
        eq += total >> 16;
        __syncthreads();
        if (used + min(left, eq) == count)
            break;
    }
}

__global__ void top512(Work *w, int ratio, bool restrict_keys) {
    w += blockIdx.z;
    int n = (w->pos + 1) / ratio;
    if (n <= 512) return;
    const int *blocks = restrict_keys && n > CandidateSpan ? w->candidates : nullptr;
    if (blocks) n = candidate_count(n);
    float *rank = n <= LocalScores ? w->rank : w->long_scores + size_t(blockIdx.z) * MaxContext;
    select_top(rank, n, 512, w->pick, blocks);
}

__global__ void shortlist(Work *w) {
    w += blockIdx.z;
    int n = w->pos + 1;
    if (n <= CandidateSpan) return;
    // Before q_b, q is free for the shorter rows. On long rows the full
    // scores are external and the local ranking array fits 1M / 8 maxima.
    static_assert(LocalScores >= MaxContext / BlockWidth && H * 512 >= LocalScores / BlockWidth);
    const float *scores = n <= LocalScores ? w->rank : w->long_scores + size_t(blockIdx.z) * MaxContext;
    float *maxima = n <= LocalScores ? w->q : w->rank;
    int last = (n - 1) / BlockWidth;
    for (int b = threadIdx.x; b < last; b += blockDim.x) {
        float best = scores[b * BlockWidth];
        #pragma unroll
        for (int j = 1; j < BlockWidth; ++j)
            best = fmaxf(best, scores[b * BlockWidth + j]);
        maxima[b] = best;
    }
    if (!threadIdx.x) maxima[last] = CUDART_INF_F;
    __syncthreads();
    select_top(maxima, last + 1, CandidateBlocks, w->candidates, nullptr);
}

// Decode only selected rows, once per query, sharing them across all
// heads and both attention passes. Reuse the local ranking workspace.
__global__ void unpack_selected(Work *w, int src, int ratio, bool short_only = false) {
    w += blockIdx.z;
    int n = (w->pos + 1) / ratio;
    int i = blockIdx.x * 4 + threadIdx.y;
    if (short_only && n > 512) return;
    if (i >= min(n, 512)) return;
    int k = n > 512 ? w->pick[i] : i;
    const auto &row = keys(w, (k + 1) * ratio - 1, src);
    int lane = threadIdx.x;
#pragma unroll
    for (int j = lane; j < 256; j += 32) {
        int codes = row.values[j];
        float s = fp8(row.scales[j / 8]);
        w->selected[i][2 * j] = s * fp4(codes);
        w->selected[i][2 * j + 1] = s * fp4(codes >> 4);
    }
}
__device__ const Stored *key(Work *w, int layer, int src, int i, int win, int n) {
    if (i < win)
        return window_row(w, w->pos - ((w->pos - i) & 127), layer);
    return w->selected[i - win];
}
__global__ void query(Work *w, bool yarn) {
    w += blockIdx.z;
    int j = blockIdx.x * 512 + threadIdx.x;
    w->q[j] = rotate(w->q[j], j % 512 - 448, w->pos, yarn);
}
// DSpark queries see the committed window plus all five rows of the noise block.
// Draft KV never overwrites the verified context.
__device__ __forceinline__ float *draft_kv(float *history, Work *w, int p, int layer) {
    // Only the previous 128 positions are read. As for the target, an
    // uncached single sequence may reuse slots after the last active wave.
    size_t slot = w->long_keys ? unsigned(p) % unsigned(w->ring) : physical(w, p);
    return history + (slot * 3 + layer) * 512;
}
template <bool Draft = false>
__global__ void attention(Work *w, int layer, int src, int ratio, const float *sink, Work *block = nullptr,
                          float *history = nullptr) {
    w += blockIdx.z;
    int h = blockIdx.x, t = threadIdx.x;
    int win = min(128, w->pos + 1), n = ratio ? (w->pos + 1) / ratio : 0;
    if constexpr (Draft)
        win = min(128, block->pos);
    int len = win + (Draft ? 5 : min(512, n));
    auto read = [&](int i) {
        if constexpr (Draft) {
            return i < win ? draft_kv(history, block, block->pos - win + i, layer) : block[i - win].kv;
        } else {
            return key(w, layer, src, i, win, n);
        }
    };
    __shared__ float scores[640];
    float q[16];
    for (int j = 0; j < 16; j++)
        q[j] = w->q[h * 512 + j * 32 + t % 32];
    for (int i = t / 32; i < len; i += 16) {
        auto k = read(i);
        float dot = 0;
        for (int j = 0; j < 16; j++)
            dot += q[j] * float(k[j * 32 + t % 32]);
        dot = warp_reduce_sum(dot);
        if (t % 32 == 0)
            scores[i] = dot * 0.044194173824f;
    }
    __syncthreads();
    __shared__ float maxs[16];
    float a = t < len ? scores[t] : -INFINITY;
    float b = t + 512 < len ? scores[t + 512] : -INFINITY;
    float m = warp_reduce_max(fmaxf(a, b));
    if (t % 32 == 0)
        maxs[t / 32] = m;
    __syncthreads();
    m = warp_reduce_max(t % 32 < 16 ? maxs[t % 32] : sink[h]);
    a = __expf(a - m);
    b = __expf(b - m);
    float den = reduce(a + b) + __expf(sink[h] - m);
    if (t < len)
        scores[t] = a / den;
    if (t + 512 < len)
        scores[t + 512] = b / den;
    __syncthreads();
    float v = 0;
#pragma unroll 4
    for (int i = 0; i < len; i++)
        v += scores[i] * float(read(i)[t]);
    w->out[h * 512 + t] = round8(rotate(v, t - 448, -w->pos, ratio != 0));
}

// Decode has just 64 heads. Partition the paged KV rows to keep SMs
// busy and merge each partition's unnormalized softmax with the sink.
constexpr int Parts = 3, PartRows = 224, PartStride = 514;
static_assert(Parts * H * PartStride <= V);
__global__ void decode_partial(Work *w, int layer, int src, int ratio) {
    w += blockIdx.z;
    int h = blockIdx.x, t = threadIdx.x;
    int win = min(128, w->pos + 1), n = ratio ? (w->pos + 1) / ratio : 0;
    int first = blockIdx.y * PartRows;
    int len = min(PartRows, win + min(512, n) - first);
    float *dst = w->partial + (h * Parts + blockIdx.y) * PartStride;
    if (len <= 0) {
        if (t == 0) dst[512] = -INFINITY;
        return;
    }
    __shared__ const Stored *ptrs[PartRows];
    __shared__ float scores[PartRows], maxs[16];
    if (t < len) ptrs[t] = key(w, layer, src, first + t, win, n);
    float q[16];
#pragma unroll
    for (int j = 0; j < 16; j++)
        q[j] = w->q[h * 512 + j * 32 + t % 32];
    __syncthreads();
#pragma unroll 2
    for (int i = t / 32; i < len; i += 16) {
        float dot = 0;
        const Stored *k = ptrs[i];
#pragma unroll
        for (int j = 0; j < 16; ++j) dot += q[j] * float(k[j * 32 + t % 32]);
        dot = warp_reduce_sum(dot);
        if (!(t % 32)) scores[i] = dot * 0.044194173824f;
    }
    __syncthreads();
    float a = t < len ? scores[t] : -INFINITY;
    float m = warp_reduce_max(a);
    if (!(t % 32)) maxs[t / 32] = m;
    __syncthreads();
    m = warp_reduce_max(t % 32 < 16 ? maxs[t % 32] : -INFINITY);
    float p = __expf(a - m);
    if (t < len) scores[t] = p;
    float sum = reduce(p);
    if (!t) {
        dst[512] = m;
        dst[513] = sum;
    }
    __syncthreads();
    float v = 0;
#pragma unroll 16
    for (int i = 0; i < len; i++) v += scores[i] * float(ptrs[i][t]);
    dst[t] = v;
}
__global__ void decode_merge(Work *w, int ratio, const float *sink) {
    w += blockIdx.z;
    int h = blockIdx.x, t = threadIdx.x;
    const float *src = w->partial + h * Parts * PartStride;
    float m = sink[h];
#pragma unroll
    for (int b = 0; b < Parts; ++b) m = fmaxf(m, src[b * PartStride + 512]);
    float den = __expf(sink[h] - m), v = 0;
#pragma unroll
    for (int b = 0; b < Parts; ++b) {
        const float *p = src + b * PartStride;
        if (p[512] != -INFINITY) {
            float a = __expf(p[512] - m);
            den += a * p[513];
            v += a * p[t];
        }
    }
    w->out[h * 512 + t] = round8(rotate(v / den, t - 448, -w->pos, ratio != 0));
}

// Prefill has enough independent heads to share each scattered KV read.
// Preserve the scalar query reduction and value accumulation order.
template <int Heads>
__global__ void prefill_heads(Work *w, int layer, int src, int ratio, const float *sink) {
    w += blockIdx.z;
    int h = blockIdx.x * Heads, t = threadIdx.x;
    int win = min(128, w->pos + 1), n = ratio ? (w->pos + 1) / ratio : 0;
    int len = win + min(512, n);
    __shared__ const Stored *ptrs[640];
    __shared__ float scores[Heads][640], maxs[16];
    for (int i = t; i < len; i += 512)
        ptrs[i] = key(w, layer, src, i, win, n);
    float q[Heads][16];
#pragma unroll
    for (int a = 0; a < Heads; ++a)
#pragma unroll
        for (int j = 0; j < 16; ++j)
            q[a][j] = w->q[(h + a) * 512 + j * 32 + t % 32];
    __syncthreads();
    for (int i = t / 32; i < len; i += 16) {
        float dot[Heads] = {};
        const Stored *k = ptrs[i];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = k[j * 32 + t % 32];
#pragma unroll
            for (int a = 0; a < Heads; ++a)
                dot[a] += q[a][j] * v;
        }
#pragma unroll
        for (int a = 0; a < Heads; ++a) {
            float d = warp_reduce_sum(dot[a]);
            if (!(t % 32))
                scores[a][i] = d * 0.044194173824f;
        }
    }
    __syncthreads();
#pragma unroll
    for (int a = 0; a < Heads; ++a) {
        float x = t < len ? scores[a][t] : -INFINITY;
        float y = t + 512 < len ? scores[a][t + 512] : -INFINITY;
        float m = warp_reduce_max(fmaxf(x, y));
        if (!(t % 32))
            maxs[t / 32] = m;
        __syncthreads();
        m = warp_reduce_max(t % 32 < 16 ? maxs[t % 32] : sink[h + a]);
        x = __expf(x - m);
        y = __expf(y - m);
        float den = reduce(x + y) + __expf(sink[h + a] - m);
        if (t < len)
            scores[a][t] = x / den;
        if (t + 512 < len)
            scores[a][t + 512] = y / den;
    }
    __syncthreads();
    float v[Heads] = {};
#pragma unroll 8
    for (int i = 0; i < len; ++i) {
        float u = ptrs[i][t];
#pragma unroll
        for (int a = 0; a < Heads; ++a)
            v[a] += scores[a][i] * u;
    }
#pragma unroll
    for (int a = 0; a < Heads; ++a)
        w->out[(h + a) * 512 + t] = round8(rotate(v[a], t - 448, -w->pos, ratio != 0));
}

__global__ void router_dot(const half *mat, const float *x, float *scores) {
    x = position(x);
    scores = position(scores);
    int row = blockIdx.x;
    auto weights = (const half2 *)(mat + row * D);
    float dot = 0;
#pragma unroll
    for (int i = threadIdx.x; i < D / 2; i += 256) {
        float2 q = __half22float2(weights[i]);
        float2 v = ((const float2 *)x)[i];
        dot += q.x * v.x + q.y * v.y;
    }
    dot = reduce(dot);
    if (!threadIdx.x)
        scores[row] = dot;
}
template <int Experts = E, int Routed = K> __global__ void route(Work *w, const float *bias) {
    w += blockIdx.z;
    __shared__ float val[512];
    __shared__ int id[512];
    int t = threadIdx.x;
    float r = t < Experts ? w->scores[t] : 0;
    float raw = sqrtf(r > 20 ? r : log1pf(__expf(r)));
    float v = t < Experts ? raw + bias[t] : -INFINITY;
    for (int i = 0; i < Routed; i++) {
        val[t] = v;
        id[t] = t;
        __syncthreads();
        for (int s = 256; s; s >>= 1) {
            if (t < s && val[t + s] > val[t]) {
                val[t] = val[t + s];
                id[t] = id[t + s];
            }
            __syncthreads();
        }
        if (t == id[0]) {
            w->ids[i] = t;
            w->weights[i] = raw;
            v = -INFINITY;
        }
        __syncthreads();
    }
    if (!t) {
        float sum = 1.e-20f;
        for (int i = 0; i < Routed; i++)
            sum += w->weights[i];
        for (int i = 0; i < Routed; i++)
            w->weights[i] *= 1.5f / sum;
    }
}
__global__ void swiglu(float *gate, const float *up) {
    gate = position(gate);
    up = position(up);
    int i = blockIdx.x * 256 + threadIdx.x;
    float g = fminf(10, gate[i]);
    gate[i] = g * sigmoid(g) * fminf(10, fmaxf(-10, up[i]));
}
void hc(cudaStream_t s, Work *w, const Layer &l, bool ffn, int n = 1) {
    project_hc<<<dim3(201, 1, n), 512, 0, s>>>(w->state.h, ffn ? l.ff : l.af, w->mix,
                                               ffn ? w->a : w->state.pre, ffn ? l.fn : l.an, w->x);
    sinkhorn<<<dim3(1, 1, n), 32, 0, s>>>(w->mix, ffn ? l.fb : l.ab, ffn ? l.fs : l.as, ffn ? w->f : w->a);
}
void apply_experts(cudaStream_t s, Work *w, const Layer &l, const uint32_t *ids) {
    mv<F, D>(s, l.gate, w->x, w->gate, w, ids);
    mv<F, D>(s, l.up, w->x, w->up, w, ids, true);
    mv<F, D>(s, l.sg, w->x, w->gate + K * F, w, nullptr, l.gate.type != 101);
    mv<F, D>(s, l.su, w->x, w->up + K * F, w, nullptr, l.gate.type != 101);
    swiglu<<<(K + 1) * F / 256, 256, 0, s>>>(w->gate, w->up);
    mv<D, F>(s, l.down, w->gate, w->down, w, ids);
    mv<D, F>(s, l.sd, w->gate + K * F, w->down + K * D, w);
    post<<<D / 256, 256, 0, s>>>(w, w->f, true);
}

// A file-backed cache has no mapped host banks. The Rust loader fills
// only the missed slots between the routing graph and the expert graph.
extern "C" int ds41_misses(cudaStream_t s, Work *w, int layer, uint32_t *out) {
    auto &c = w->cache(layer);
    static_assert(offsetof(Cache, count) - offsetof(Cache, miss) == 2 * K * sizeof(uint32_t));
    return cudaMemcpyAsync(out, c.miss, (2 * K + 1) * sizeof(uint32_t), cudaMemcpyDeviceToHost, s);
}
extern "C" void ds41_apply_experts(cudaStream_t s, Work *w, const Layer *l) {
    apply_experts(s, w, *l, w->slots);
}

// Small caches have fewer slots than the number of routes in a handful
// of tokens. Combine recency with a decaying reference count. Each lane
// owns one slot and all six experts of this token are protected together.
// The router emits six distinct IDs. No stream synchronization is needed.
__global__ void small_cache(Work *w, int layer, int slots) {
    auto &c = w->cache(layer);
    // Only age[0..slots) is live for a cache of <=32 slots. Keep the
    // decode clock and byte counters in the otherwise unused suffix.
    static_assert((E - 33) * sizeof(uint32_t) >= E);
    uint8_t *freq = reinterpret_cast<uint8_t *>(c.age + 33);
    const int lane = threadIdx.x;
    // Broadcast before lane zero advances either counter.
    const uint32_t tick = __shfl_sync(~0u, lane ? 0u : c.tick + 1, 0);
    const uint32_t clock = __shfl_sync(~0u, lane ? 0u : c.age[32] + 1, 0);
    const unsigned selected = lane < K ? w->ids[lane] : 0;
    const unsigned old = lane < slots ? c.expert[lane] : ~0u;
    const unsigned slot = lane < K ? c.slot[selected] : ~0u;
    const unsigned misses = __ballot_sync(~0u, lane < K && slot == ~0u);
    if (!(clock & 31)) {
        for (int e = lane; e < E; e += 32) freq[e] >>= 1;
        __syncwarp();
    }
    if (lane < K) {
        ++freq[selected];
        if (slot != ~0u) {
            w->slots[lane] = slot + w->expert_offset;
            c.age[slot] = tick;
        }
    }
    if (!lane) {
        c.tick = tick;
        c.age[32] = clock;
        c.count = __popc(misses);
        c.stats[0] += K;
        c.stats[1] += __popc(misses);
    }
    if (!misses) return;
    __syncwarp();
    unsigned score = ~0u;
    if (lane < slots && c.age[lane] != tick) {
        unsigned age = min(128u, tick - c.age[lane]);
        unsigned value = old == ~0u ? 0 : 128 - age + 4u * freq[old];
        score = value * 32 + lane;
    }
    unsigned pending = misses;
    for (int j = 0; pending; ++j, pending &= pending - 1) {
        unsigned route = __ffs(pending) - 1;
        unsigned expert = __shfl_sync(~0u, selected, route);
#if __CUDA_ARCH__ >= 800
        unsigned best = __reduce_min_sync(~0u, score);
#else
        unsigned best = score;
        for (int i = 16; i; i >>= 1)
            best = min(best, __shfl_xor_sync(~0u, best, i));
#endif
        if (score == best) {
            if (old != ~0u) c.slot[old] = ~0u;
            c.slot[expert] = lane;
            c.expert[lane] = expert;
            c.age[lane] = tick;
            w->slots[route] = lane + w->expert_offset;
            c.miss[j] = expert;
            c.dst[j] = lane + w->expert_offset;
            score = ~0u;
        }
    }
}

// Streams share immutable experts. Each stream owns a disjoint set of
// replacement slots so concurrent routes cannot evict each other's weights.
__global__ void translate_slots(Work *w, int i, int keep) {
    int t = threadIdx.x;
    auto &c = w->cache(i);
    if (t < K && w->slots[t] >= keep)
        w->slots[t] += w->expert_offset;
    if (t < c.count)
        c.dst[t] += w->expert_offset;
}
void moe(cudaStream_t s, Work *w, const Layer &l, int i, Work *cache) {
    if (l.router.type == 1)
        router_dot<<<E, 256, 0, s>>>((const half *)l.router.data, w->x, w->scores);
    else
        mv<E, D>(s, l.router, w->x, w->scores, w);
    route<<<1, 512, 0, s>>>(w, l.bias);
    const uint32_t *ids = w->ids;
    if (l.slots < E) {
        auto &c = cache->cache(i);
        if (l.slots <= 32 && l.resident == 0 && l.host[0] && w == cache) {
            small_cache<<<1, 32, 0, s>>>(w, i, l.slots);
        } else {
            expert_lru_ensure_partial(w->ids, K, c.slot, c.expert, c.age, &c.tick, l.slots, l.resident, w->slots,
                                      c.miss, c.dst, &c.count, c.stats, (int64_t)s);
            if (w == cache && l.resident + K <= l.slots && l.slots < E)
                translate_slots<<<1, 32, 0, s>>>(w, i, l.resident);
        }
        if (!l.host[0])
            return;
        uint8_t *dst[] = {(uint8_t *)l.gate.data, (uint8_t *)l.up.data, (uint8_t *)l.down.data};
        expert_gather_banks(l.host, dst, l.bytes, 3, c.miss, c.dst, &c.count, K, (int64_t)s);
        ids = w->slots;
    }
    apply_experts(s, w, l, ids);
}

__global__ void group_routes(Work *w, RouteList *list, int n) {
    __shared__ int offsets[512], keys[512];
    int t = threadIdx.x, e = t < n * K ? w[t / K].ids[t % K] : E;
    offsets[t] = 0;
    keys[t] = e;
    __syncthreads();
    atomicAdd(offsets + e, 1);
    // Row order decides which routes get MMA vs dot products. Preserve
    // it across replays even when warps issue their atomics out of order.
    int local = 0;
    for (int j = 0; j < t; ++j) local += keys[j] == e;
    __syncthreads();
    for (int s = 1; s < 512; s *= 2) {
        int v = t >= s ? offsets[t - s] : 0;
        __syncthreads();
        offsets[t] += v;
        __syncthreads();
    }
    if (t < n * K) {
        int dest = (e ? offsets[e - 1] : 0) + local;
        list->ids[dest] = e;
        list->source[dest] = t;
    }
}

// The cache transaction protects at most 96 consecutive routes. Runs of
// equal IDs share weight reads. Use a warp ballot to compact job starts.
__global__ void route_jobs(RouteList *list, int start, int count) {
    int t = threadIdx.x;
    const auto *ids = list->ids + start;
    __shared__ int prefix[4];
    if (!t)
        list->nwide = 0;
    int run_start = t;
    bool first = t < count;
    if (first) {
        int i = t;
        while (i > 0 && ids[i - 1] == ids[t])
            --i;
        run_start = i;
        first = (t - i) % 4 == 0;
    }
    unsigned mask = __ballot_sync(~0u, first);
    int lane = t % 32, warp = t / 32;
    if (!lane)
        prefix[warp] = __popc(mask);
    __syncthreads();
    if (!t)
        list->njobs = prefix[0] + prefix[1] + prefix[2] + prefix[3];
    if (first) {
        int j = __popc(mask & ((1u << lane) - 1));
        for (int i = 0; i < warp; ++i)
            j += prefix[i];
        int k = 1;
        while (k < 4 && t + k < count && ids[t + k] == ids[t])
            ++k;
        // Keep the original two four-row jobs for non-IQ1 projections.
        int base = t - ((t - run_start) % 8);
        bool wide = base + 7 < count && ids[base + 7] == ids[t];
        if (wide && t == base)
            list->wide[atomicAdd(&list->nwide, 1u)] = base;
        list->jobs[j] = (wide ? 0x80000000u : 0) | (k << 16) | t;
    }
}

__global__ void routed_glu(Work *w, const uint32_t *src) {
    int id = src[blockIdx.z];
    Work *r = w + id / K;
    int k = id % K;
    int j = blockIdx.x * 256 + threadIdx.x;
    float *g = r->gate + k * F;
    float v = fminf(10, g[j]);
    g[j] = v * sigmoid(v) * fminf(10, fmaxf(-10, r->up[k * F + j]));
    quantize_q8_1_row(g, r->q8 + D / 32 + k * (F / 32), F, F);
}

template <int N, int C, class Block, vec_dot_q_cuda_t dot, int Rows>
__device__ __forceinline__ void expert_group(const Block *__restrict__ mat, Work *w, float *y,
                                             const uint32_t *src, int row) {
    const block_q8_1 *xs[Rows];
    float sums[Rows] = {};
    int index[Rows];
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
        int id = index[j] = src[j];
        xs[j] = w[id / K].q8 + (C == F ? D / 32 + id % K * (F / 32) : 0);
    }
    constexpr int lanes = std::is_same_v<Block, block_q4_K> || std::is_same_v<Block, block_q5_K> ? 16 : 8;
#pragma unroll 1
    for (int i = threadIdx.x / lanes; i < C / 256; i += 32 / lanes) {
#pragma unroll
        for (int j = 0; j < Rows; ++j)
            sums[j] += dot(mat + i, xs[j] + 8 * i, (threadIdx.x % lanes) * (lanes / 8));
    }
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
        float v = warp_reduce_sum(sums[j]);
        int id = index[j];
        if (!threadIdx.x)
            position(y, id / K)[id % K * N + row] = v;
    }
}

template <int N, int C, class Block, vec_dot_q_cuda_t dot>
__global__ void grouped_iq(const Block *__restrict__ bank, Work *w, float *y, const RouteList *list,
                           const uint32_t *slots, int start) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    for (int job = blockIdx.y; job < list->njobs; job += gridDim.y) {
        const uint32_t entry = list->jobs[job];
#ifndef NO_BF16_KERNEL
        if constexpr (std::is_same_v<Block, block_iq1_s> || std::is_same_v<Block, block_iq1_m>) {
            if (entry & 0x80000000u)
                continue;
        }
#endif
        int v = entry & 0x7fffffffu, t = v & 65535;
        const Block *mat = bank + (size_t(slots[t]) * N + row) * (C / 256);
        const uint32_t *src = list->source + start + t;
        switch (v >> 16) {
        case 4:
            expert_group<N, C, Block, dot, 4>(mat, w, y, src, row);
            break;
        case 3:
            expert_group<N, C, Block, dot, 3>(mat, w, y, src, row);
            break;
        case 2:
            expert_group<N, C, Block, dot, 2>(mat, w, y, src, row);
            break;
        case 1:
            expert_group<N, C, Block, dot, 1>(mat, w, y, src, row);
            break;
        }
    }
}

#ifndef NO_BF16_KERNEL
// A warp handles 16 output channels of one cached expert across eight
// routes. IQ1_S has one scale per 32 weights, IQ1_M one per 16. Match
// the MMA K dimension to that scale boundary and accumulate in FP32.
template <int N, int C, class Block>
__global__ void iq1_expert_mma(const Block *__restrict__ bank, Work *w, float *y, const RouteList *list,
                               const uint32_t *slots, int start) {
    if (blockIdx.y >= list->nwide)
        return;
    const int job = list->wide[blockIdx.y];
    const uint32_t *src = list->source + start + job;
    const int lane = threadIdx.x, i = lane / 4, j = lane % 4;
    const int row = blockIdx.x * 16 + i;
    const int id = src[i];
    const auto *x = w[id / K].q8 + (C == F ? D / 32 + (id % K) * (F / 32) : 0);
    const auto *mat = bank + (size_t(slots[job]) * N + row) * (C / 256);
    constexpr bool small = std::is_same_v<Block, block_iq1_s>;
    float acc[4] = {};
#pragma unroll 1
    for (int k = 0; k < C / 32; ++k) {
        const auto &q = x[k];
        const int *u = reinterpret_cast<const int *>(q.qs);
        float sx = __low2float(q.ds);
        float dx[2] = {__shfl_sync(~0u, sx, j * 8), __shfl_sync(~0u, sx, j * 8 + 4)};
#pragma unroll
        for (int part = 0; part < (small ? 1 : 2); ++part) {
            int a[4], dot[4];
            float d[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                auto &b = mat[h * 8 * (C / 256) + k / 8];
                int t = (k % 8) * 4 + (small ? j : 2 * part + j / 2);
                int2 v = iq1_unpack8(b, t, d[h]);
                if constexpr (small) {
                    a[h] = v.x;
                    a[h + 2] = v.y;
                } else {
                    a[h] = (j % 2 == 0) ? v.x : v.y;
                }
            }
            if constexpr (small) {
                // Q8 groups follow the same 8-byte permutation as A.
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                    : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(u[2 * j]), "r"(u[2 * j + 1]), "r"(0));
            } else {
                asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
                    : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                    : "r"(a[0]), "r"(a[1]), "r"(u[4 * part + j]), "r"(0));
            }
#pragma unroll
            for (int h = 0; h < 4; h++)
                acc[h] += dot[h] * d[h / 2] * dx[h % 2];
        }
    }
#pragma unroll
    for (int h = 0; h < 4; h++) {
        int target = src[2 * j + h % 2];
        position(y, target / K)[(target % K) * N + row + 8 * (h / 2)] = acc[h];
    }
}
#endif

template <int N, int C>
void group_mv(cudaStream_t s, Matrix m, Work *w, float *y, RouteList *list, const uint32_t *slots,
              int start, int count) {
    if (extended_expert_format(m.type)) {
        const float *x = C == F ? w->gate : w->x;
        gguf_extended_strided_experts_cuda(m.type, static_cast<const uint8_t *>(m.data), x, y,
            slots, list->source + start, C, N, K, count, 1, sizeof(Work), C != F, (int64_t)s);
        return;
    }
    dim3 grid(N / 4, 16), block(32, 4);
#ifndef NO_BF16_KERNEL
    const dim3 tiles(N / 16, 16 * K / 8);
    if (m.type == 19)
        iq1_expert_mma<N, C><<<tiles, 32, 0, s>>>((const block_iq1_s *)m.data, w, y, list, slots, start);
    if (m.type == 29)
        iq1_expert_mma<N, C><<<tiles, 32, 0, s>>>((const block_iq1_m *)m.data, w, y, list, slots, start);
#endif
#define GROUP(T, B)                                                                                          \
    case T:                                                                                                  \
        grouped_iq<N, C, block_##B, vec_dot_##B##_q8_1>                                                      \
            <<<grid, block, 0, s>>>((const block_##B *)m.data, w, y, list, slots, start);                    \
        break
    switch (m.type) {
        GROUP(12, q4_K);
        GROUP(13, q5_K);
        GROUP(17, iq2_xs);
        GROUP(18, iq3_xxs);
        GROUP(21, iq3_s);
        GROUP(19, iq1_s);
        GROUP(29, iq1_m);
        GROUP(16, iq2_xxs);
        GROUP(22, iq2_s);
    }
#undef GROUP
}

bool group_format(int kind) {
    return kind == 19 || kind == 29 || kind == 16 || kind == 22 || extended_expert_format(kind);
}
void grouped_moe(cudaStream_t s, Work *w, const Layer &l, int i, Work *owner, int n) {
    auto *list = &w->grouped;
    group_routes<<<1, 512, 0, s>>>(w, list, n);
    if (l.su.type == 1 && l.sg.type == 1)
        pack_rows<<<dim3(D / 256, 1, n), 256, 0, s>>>(w->x, w->q8, D);
    // Shared expert is not routed. Its down projection runs after the groups.
    swiglu<<<dim3(F / 256, 1, n), 256, 0, s>>>(w->gate + K * F, w->up + K * F);
    int capacity = l.slots == E ? 16 * K : std::min(16 * K, l.slots - l.resident);
    for (int start = 0; start < n * K; start += capacity) {
        int count = std::min(capacity, n * K - start);
        auto &a = w->routes;
        const uint32_t *ids = list->ids + start;
        route_jobs<<<1, 128, 0, s>>>(list, start, count);
        if (l.slots < E) {
            auto &c = owner->cache(i);
            expert_lru_ensure_partial(ids, count, c.slot, c.expert, c.age, &c.tick, l.slots, l.resident,
                                      a.slots, a.miss, a.dst, &a.count, c.stats, (int64_t)s);
            uint8_t *dst[] = {(uint8_t *)l.gate.data, (uint8_t *)l.up.data, (uint8_t *)l.down.data};
            expert_gather_banks(l.host, dst, l.bytes, 3, a.miss, a.dst, &a.count, count, (int64_t)s);
            ids = a.slots;
        }
        group_mv<F, D>(s, l.gate, w, w->gate, list, ids, start, count);
        group_mv<F, D>(s, l.up, w, w->up, list, ids, start, count);
        routed_glu<<<dim3(F / 256, 1, count), 256, 0, s>>>(w, list->source + start);
        group_mv<D, F>(s, l.down, w, w->down, list, ids, start, count);
    }
}

template<int TopK> __global__ void collect_routes(Work *w, int n) {
    int i = threadIdx.x;
    if (i < n * TopK)
        w->routes.ids[i] = w[i / TopK].ids[i % TopK];
}
template<int TopK> __global__ void distribute_routes(Work *w, int n) {
    int i = threadIdx.x;
    if (i < n * TopK)
        w[i / TopK].slots[i % TopK] = w->routes.slots[i];
}

// One cache transaction for a group of rows. The group never requires
// more replacement slots than the layer owns, even for disjoint routes.
void router_shared(cudaStream_t s, Work *w, const Layer &l, int n, PromptOps *ops = nullptr) {
    if (l.router.type == 1)
        router_dot<<<dim3(E, 1, n), 256, 0, s>>>((const half *)l.router.data, w->x, w->scores);
    else
        mv<E, D>(s, l.router, w->x, w->scores, w, nullptr, false, n, ops);
    route<<<dim3(1, 1, n), 512, 0, s>>>(w, l.bias);
    mv<F, D>(s, l.sg, w->x, w->gate + K * F, w, nullptr, false, n, ops);
    mv<F, D>(s, l.su, w->x, w->up + K * F, w, nullptr, l.sg.type != 1, n, ops);
}
void batch_moe(cudaStream_t s, Work *w, const Layer &l, int i, Work *owner, int n) {
    router_shared(s, w, l, n);
    if (n >= 16 && group_format(l.gate.type) && group_format(l.up.type) && group_format(l.down.type)) {
        grouped_moe(s, w, l, i, owner, n);
        mv<D, F>(s, l.sd, w->gate + K * F, w->down + K * D, w, nullptr, false, n);
        post<<<dim3(D / 256, 1, n), 256, 0, s>>>(w, w->f, true);
        return;
    }
    int capacity = l.slots == E ? n : std::min(16, (l.slots - l.resident) / K);
    for (int start = 0; start < n; start += capacity) {
        int count = std::min(n - start, capacity);
        Work *r = w + start;
        const uint32_t *ids = r->ids;
        if (l.slots < E) {
            auto &c = owner->cache(i);
            auto &a = r->routes;
            collect_routes<K><<<1, 128, 0, s>>>(r, count);
            expert_lru_ensure_partial(a.ids, count * K, c.slot, c.expert, c.age, &c.tick, l.slots, l.resident,
                                      a.slots, a.miss, a.dst, &a.count, c.stats, (int64_t)s);
            uint8_t *dst[] = {(uint8_t *)l.gate.data, (uint8_t *)l.up.data, (uint8_t *)l.down.data};
            expert_gather_banks(l.host, dst, l.bytes, 3, a.miss, a.dst, &a.count, count * K, (int64_t)s);
            distribute_routes<K><<<1, 128, 0, s>>>(r, count);
            ids = r->slots;
        }
        mv<F, D>(s, l.gate, r->x, r->gate, r, ids, false, count);
        mv<F, D>(s, l.up, r->x, r->up, r, ids, true, count);
        swiglu<<<dim3((K + 1) * F / 256, 1, count), 256, 0, s>>>(r->gate, r->up);
        mv<D, F>(s, l.down, r->gate, r->down, r, ids, false, count);
    }
    mv<D, F>(s, l.sd, w->gate + K * F, w->down + K * D, w, nullptr, false, n);
    post<<<dim3(D / 256, 1, n), 256, 0, s>>>(w, w->f, true);
}

// Boundary rows of layers after the final compressor supply local KV to the next tile but
// need neither a query nor residuals for the next layer. The shared
// compressor and index have already been populated by layer 20.
extern "C" int ds41_window_only(cudaStream_t s, Work *w, const Layer *layer, int i, int n,
                                PromptScratch *scratch, cublasHandle_t blas) {
    PromptOps ops{scratch, blas, 0};
    const Layer &l = *layer;
    hc(s, w, l, false, n);
    mv<512, D>(s, l.kv, w->x, w->kv, w, nullptr, false, n, scratch ? &ops : nullptr);
    if (ops.status) return ops.status;
    window<<<dim3(1, 1, n), 512, 0, s>>>(w, i, true, l.kn);
    return cudaGetLastError();
}

void before_moe(cudaStream_t s, Work *w, const Layer *layer, int i, bool indexed, int n,
                PromptOps *ops = nullptr, int max_length = MaxContext) {
    const Layer &l = *layer;
    if (l.eg_gate) {
        unpack_rows<<<dim3(24, 1, n), 256, 0, s>>>(w, l.engram_kind);
        mv<5 * D, 6144>(s, l.eg_kv, w->eg, w->eg_kv, w, nullptr, false, n, ops);
        inject<<<dim3(4, 1, n), 512, 0, s>>>(w, l.eg_gate);
    }
    hc(s, w, l, false, n);
    int ratio = i < 2 ? 0 : i < 20 ? 2 : 1;
    int src = i < 8 ? 0 : i < 14 ? 1 : i < 20 ? 2 : 3;
    mv<1280, D>(s, l.qa, w->x, w->qr, w, nullptr, false, n, ops);
    norm<1280><<<dim3(1, 1, n), 512, 0, s>>>(w->qr, l.qn, w->qr);
    mv<512, D>(s, l.kv, w->x, w->kv, w, nullptr, l.qa.type != 1, n, ops);
    window<<<dim3(1, 1, n), 512, 0, s>>>(w, i, ratio != 0, l.kn);
    if (l.cn) {
        mv<512, D>(s, l.ck, w->x, w->ck, w, nullptr, false, n, ops);
        if (ratio == 2)
            mv<512, D>(s, l.cg, w->x, w->cg, w, nullptr, false, n, ops);
        // A pair may straddle a chunk. Store every even half before
        // any odd half reads it, including across physical pages.
        if (ratio == 2 && n > 1)
            compress<<<dim3(1, 1, n), 512, 0, s>>>(w, i, ratio, l.cn, 0);
        compress<<<dim3(1, 1, n), 512, 0, s>>>(w, i, ratio, l.cn, ratio == 2 && n > 1 ? 1 : -1);
        if (indexed)
            mv<128, 512>(s, l.ik, w->latent, w->ik, w, nullptr, false, n, ops);
        write_kv<<<dim3(1, 1, n), 512, 0, s>>>(w, src, ratio, indexed, l.ikn);
    }
    // All rows are visible without ranking until the first query with
    // more than 512 compressed keys. Keep writing the index for later waves.
    const bool rerank = ratio && indexed && l.iq.data && max_length / ratio > 512;
    if (rerank) {
        mv<4096, 1280>(s, l.iq, w->qr, w->iq, w, nullptr, false, n, ops);
        mv<32, D>(s, l.iw, w->x, w->iw, w, nullptr, false, n, ops);
        index_query<<<dim3(32, 1, n), 128, 0, s>>>(w);
        // Bound the long-context ranking scratch independently of prefill
        // width. A stream finishes selecting each tile before reusing it.
        // Short prompts rank entirely in each Work's local score array.
        // Submit them in one launch even on a long-context server.
        bool restrict_keys = i > CandidateSource;
        int width = restrict_keys ? std::min(max_length, CandidateSpan) : max_length / ratio;
        int tile = width <= LocalScores ? n : RankTile;
        int blocks = std::min(512, (width + 3) / 4);
        for (int r = 0; r < n; r += tile) {
            int rows = std::min(tile, n - r);
            rank_keys<<<dim3(blocks, 1, rows), dim3(32, 4), 0, s>>>(w + r, src, ratio, restrict_keys);
            top512<<<dim3(1, 1, rows), 512, 0, s>>>(w + r, ratio, restrict_keys);
            if (i == CandidateSource && max_length > CandidateSpan)
                shortlist<<<dim3(1, 1, rows), 512, 0, s>>>(w + r);
        }
    }
    mv<H * 512, 1280>(s, l.qb, w->qr, w->q, w, nullptr, false, n, ops);
    query<<<dim3(H, 1, n), 512, 0, s>>>(w, ratio != 0);
    // A compressor changes the keys, and an indexer changes their selection.
    // Between those layers every head sees the same rows. The 64-row Q5
    // path can overwrite selected with its activation panel, so refresh it.
    if (ratio && (l.cn || rerank || n == 64))
        unpack_selected<<<dim3(128, 1, n), dim3(32, 4), 0, s>>>(w, src, ratio);
    if (n == 1 && ratio) {
        decode_partial<<<dim3(H, Parts), 512, 0, s>>>(w, i, src, ratio);
        decode_merge<<<H, 512, 0, s>>>(w, ratio, l.sink);
    } else if (n >= 6)
        prefill_heads<4><<<dim3(H / 4, 1, n), 512, 0, s>>>(w, i, src, ratio, l.sink);
    else
        prefill_heads<1><<<dim3(H, 1, n), 512, 0, s>>>(w, i, src, ratio, l.sink);
    mv<8192, 4096, 8>(s, l.oa, w->out, w->z, w, nullptr, false, n, ops);
    mv<D, 8192>(s, l.ob, w->z, w->y, w, nullptr, false, n, ops);
    post<<<dim3(D / 256, 1, n), 256, 0, s>>>(w, w->a, false);
    hc(s, w, l, true, n);
}
extern "C" void ds41_layers(cudaStream_t s, Work *w, const Layer *layer, int i, bool indexed, Work *cache,
                            int n) {
    before_moe(s, w, layer, i, indexed, n);
    const Layer &l = *layer;
    if (n == 1)
        moe(s, w, l, i, cache);
    else
        batch_moe(s, w, l, i, cache, n);
}

// Hybrid decode only. Protect all current hits before admitting a limited
// number of hot misses. The remaining routes execute in host memory.
// The frequency history survives compact prefill overwriting the cache.
__global__ void hybrid_routes(Work *w, Cache *c, int n, int slots, uint32_t *frequency) {
    int t = threadIdx.x;
    auto &a = w->routes;
    const unsigned tick = c->tick + 1;
    if (!(tick & 31) && t < E) frequency[t] >>= 1;
    __syncthreads();
    if (t < n * K) {
        unsigned e = w[t / K].ids[t % K];
        a.ids[t] = e;
        atomicAdd(frequency + e, 1u);
        unsigned slot = c->slot[e];
        if (slot != ~0u) atomicExch(c->age + slot, tick);
    }
    __syncthreads();
    if (!t) {
        c->tick = tick;
        c->stats[0] += n * K;
        a.count = 0;
        unsigned misses = 0;
        for (int r = 0; r < n * K; ++r) {
            unsigned e = a.ids[r];
            if (c->slot[e] == ~0u) ++misses;
        }
        c->stats[1] += misses;
        for (int promote = 0; promote < 3; ++promote) {
            unsigned best = 0, e = ~0u;
            for (int r = 0; r < n * K; ++r) {
                unsigned id = a.ids[r];
                if (c->slot[id] == ~0u && frequency[id] > best) {
                    e = id;
                    best = frequency[id];
                }
            }
            if (e == ~0u) break;
            unsigned victim = ~0u, low = ~0u;
            for (int s = 0; s < slots; ++s) {
                unsigned old = c->expert[s];
                if (old == ~0u) { victim = s; break; }
                if (c->age[s] == tick) continue;
                unsigned value = frequency[old];
                if (value < low) { low = value; victim = s; }
            }
            if (victim == ~0u) break;
            unsigned old = c->expert[victim];
            if (old != ~0u) {
                if (best <= low + 1) break;
                c->slot[old] = ~0u;
            }
            c->expert[victim] = e;
            c->slot[e] = victim;
            c->age[victim] = tick;
            a.miss[promote] = e;
            a.dst[promote] = victim;
            ++a.count;
        }
    }
    __syncthreads();
    if (t < n * K) {
        unsigned e = a.ids[t], slot = c->slot[e];
        w[t / K].slots[t % K] = slot;
        a.ids[t] = slot == ~0u ? e : ~0u;
    }
}

__global__ void merge_host(Work *w, const float *out) {
    int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    if (w[t / K].slots[t % K] == ~0u)
        w[t / K].down[t % K * D + j] = out[t * D + j];
}
struct HostBranch {
    cudaStream_t other;
    cudaEvent_t begin, end;
};
extern "C" int ds41_branch_init(HostBranch *b) {
    auto rc = cudaStreamCreateWithFlags(&b->other, cudaStreamNonBlocking);
    if (!rc) rc = cudaEventCreateWithFlags(&b->begin, cudaEventDisableTiming);
    if (!rc) rc = cudaEventCreateWithFlags(&b->end, cudaEventDisableTiming);
    return rc;
}
extern "C" void ds41_branch_free(HostBranch *b) {
    if (b->begin) cudaEventDestroy(b->begin);
    if (b->end) cudaEventDestroy(b->end);
    if (b->other) cudaStreamDestroy(b->other);
}
extern "C" int ds41_iq_tables(void *iq1, void *xxs, void *iq2) {
    auto rc = cudaMemcpyFromSymbol(iq1, iq1s_grid_cu, sizeof(iq1s_grid_cu));
    if (!rc) rc = cudaMemcpyFromSymbol(xxs, iq2xxs_grid_cu, sizeof(iq2xxs_grid_cu));
    if (!rc) rc = cudaMemcpyFromSymbol(iq2, iq2s_grid_cu, sizeof(iq2s_grid_cu));
    return rc;
}
struct TargetCpu {
    float *input, *output;
    uint32_t *ids, *freq;
    cudaHostFn_t run;
    HostBranch branch;
};
extern "C" int ds41_hybrid(cudaStream_t s, Work *w, const Layer *layer, int i, bool indexed, Work *owner,
                            int n, const TargetCpu *cpu, void *job) {
    const auto &l = *layer;
    before_moe(s, w, layer, i, indexed, n);
    router_shared(s, w, l, n);
    auto &a = w->routes;
    hybrid_routes<<<1, E, 0, s>>>(w, &owner->cache(i), n, l.slots, cpu->freq + i * E);
    auto &b = cpu->branch;
    auto rc = cudaEventRecord(b.begin, s);
    if (!rc) rc = cudaStreamWaitEvent(b.other, b.begin);
    if (!rc) rc = cudaMemcpy2DAsync(cpu->input, D * sizeof(float), w->x, sizeof(Work),
                                    D * sizeof(float), n, cudaMemcpyDeviceToHost, b.other);
    if (!rc) rc = cudaMemcpyAsync(cpu->ids, a.ids, n * K * sizeof(uint32_t), cudaMemcpyDeviceToHost, b.other);
    if (!rc) rc = cudaLaunchHostFunc(b.other, cpu->run, job);
    if (!rc) rc = cudaEventRecord(b.end, b.other);
    if (rc) return rc;
    uint8_t *dst[] = {(uint8_t *)l.gate.data, (uint8_t *)l.up.data, (uint8_t *)l.down.data};
    expert_gather_banks(l.host, dst, l.bytes, 3, a.miss, a.dst, &a.count, 3, (int64_t)s);
    mv<F, D>(s, l.gate, w->x, w->gate, w, w->slots, false, n);
    mv<F, D>(s, l.up, w->x, w->up, w, w->slots, true, n);
    swiglu<<<dim3((K + 1) * F / 256, 1, n), 256, 0, s>>>(w->gate, w->up);
    mv<D, F>(s, l.down, w->gate, w->down, w, w->slots, false, n);
    mv<D, F>(s, l.sd, w->gate + K * F, w->down + K * D, w, nullptr, false, n);
    rc = cudaStreamWaitEvent(s, b.end);
    if (rc) return rc;
    merge_host<<<dim3(D / 256, n * K), 256, 0, s>>>(w, cpu->output);
    post<<<dim3(D / 256, 1, n), 256, 0, s>>>(w, w->f, true);
    return 0;
}

#include "deepseek41_prefill.cuh"

extern "C" void ds41_layer(cudaStream_t s, Work *w, const Layer *l, int i, bool indexed, Work *cache) {
    ds41_layers(s, w, l, i, indexed, cache, 1);
}

// DSpark-3. The context stream is the arithmetic mean of the four trunk
// residuals entering each of the last three layers, before the delayed mix.
__global__ void tap(Work *w, int i) {
    w += blockIdx.z;
    int j = blockIdx.x * 256 + threadIdx.x;
    float *h = w->state.h + j;
    w->taps[i * D + j] = .25f * (h[0] + h[D] + h[2 * D] + h[3 * D]);
}
extern "C" void ds41_tap(cudaStream_t s, Work *w, int i) { tap<<<D / 256, 256, 0, s>>>(w, i); }
__global__ void draft_window(Work *w, float *history, int layer, const float *weight) {
    w += blockIdx.z;
    int j = threadIdx.x;
    float v = w->kv[j];
    v *= rsqrtf(reduce(v * v) / 512 + 1.e-20f);
    float *out = history ? draft_kv(history, w, w->pos, layer) : w->kv;
    out[j] = round8(rotate(v * weight[j], j - 448, w->pos, false));
}
// DSpark's positions use the same dense matrices. Load each FP16
// vector once and keep one accumulator per position with gemv's dot order.
template <int N, int C, int Groups, int Rows = 5>
__global__ void draft_dense(const half *__restrict__ mat, Work *block, int in, int out) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    const uint4 *a = (const uint4 *)(mat + row * C);
    int offset = row / (N / Groups) * C;
    float acc[Rows] = {};
#pragma unroll 2
    for (int i = threadIdx.x; i < C / 8; i += 32) {
        uint4 vec = a[i];
        auto v = (const half2 *)&vec;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float2 lo = __half22float2(v[2 * j]), hi = __half22float2(v[2 * j + 1]);
#pragma unroll
            for (int r = 0; r < Rows; r++) {
                auto x = (const float *)((const char *)(block + r) + in);
                float4 s = ((const float4 *)(x + offset))[2 * i + j];
                acc[r] += lo.x * s.x + lo.y * s.y + hi.x * s.z + hi.y * s.w;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float sum = warp_reduce_sum(acc[r]);
        auto y = (float *)((char *)(block + r) + out);
        if (!threadIdx.x)
            y[row] = sum;
    }
}

extern "C" void ds41_context(cudaStream_t s, Work *w, const Layer *layers, Matrix proj, const float *weight,
                             float *history, int n) {
    // Verification and eager prefill keep the captured residuals in
    // adjacent workspaces. Share the large context projection across six.
    for (int start = 0; start < n; start += 6) {
        int rows = std::min(n - start, 6);
        Work *r = w + start;
        if (rows == 6 && proj.type == 1)
            draft_dense<D, 3 * D, 1, 6><<<D / 4, dim3(32, 4), 0, s>>>(
                (const half *)proj.data, r, offsetof(Work, taps), offsetof(Work, y));
        else
            mv<D, 3 * D>(s, proj, r->taps, r->y, r, nullptr, false, rows);
    }
    norm<D><<<dim3(1, 1, n), 512, 0, s>>>(w->y, weight, w->x);
    for (int i = 0; i < 3; ++i) {
        mv<512, D>(s, layers[i].kv, w->x, w->kv, w, nullptr, false, n);
        draft_window<<<dim3(1, 1, n), 512, 0, s>>>(w, history, i, layers[i].kn);
    }
}
__global__ void draft_begin(Work *b) {
    b->chain[0] = b->token;
    if (threadIdx.x > 0 && threadIdx.x < 5) {
        b[threadIdx.x].token = 128799;
        b[threadIdx.x].pos = b->pos + threadIdx.x;
    }
}
__global__ void draft_hidden(Work *w) {
    w += blockIdx.z;
    int j = blockIdx.x * 256 + threadIdx.x;
    float sum = 0;
    for (int i = 0; i < 4; ++i)
        sum += w->state.pre[i] * w->state.h[i * D + j];
    w->y[j] = sum;
}
// Add the previous token's rank-256 transition scores. Select one candidate
// per thread block to keep the final reduction small.
__global__ void markov(Work *w, const int *previous, const half *emb, const half *head) {
    int row = blockIdx.x * 8 + threadIdx.x / 32;
    int t = threadIdx.x % 32;
    float v = 0;
    for (int j = t; j < 256; j += 32)
        v += __half2float(emb[*previous * 256 + j]) * __half2float(head[row * 256 + j]);
    v = warp_reduce_sum(v);
    __shared__ float scores[8];
    if (!t)
        scores[threadIdx.x / 32] = v + w->logits[row];
    __syncthreads();
    if (!threadIdx.x) {
        int top = 0;
        for (int j = 1; j < 8; ++j)
            if (scores[j] > scores[top])
                top = j;
        w->draft_rank[blockIdx.x] = scores[top];
        w->q[blockIdx.x] = float(row + top);
    }
}
__global__ void draft_pick(Work *w, int *chain, const half *emb, const float *weight, float *confidence) {
    int t = threadIdx.x, best = t;
    for (int i = t + 512; i < V / 8; i += 512)
        if (w->draft_rank[i] > w->draft_rank[best])
            best = i;
    __shared__ int ids[512];
    ids[t] = best;
    __syncthreads();
    for (int stride = 256; stride; stride /= 2) {
        if (t < stride) {
            int a = ids[t], b = ids[t + stride];
            if (w->draft_rank[b] > w->draft_rank[a] || (w->draft_rank[b] == w->draft_rank[a] && b < a))
                ids[t] = b;
        }
        __syncthreads();
    }
    float logit = t < 256 ? __half2float(emb[chain[0] * 256 + t]) * weight[D + t] : 0.f;
    for (int j = t; j < D; j += 512)
        logit += weight[j] * w->y[j];
    logit = reduce(logit);
    if (!t) {
        chain[1] = int(w->q[ids[0]]);
        *confidence = sigmoid(logit);
    }
}
template <int N, int C, int Groups = 1>
void draft_mv(cudaStream_t s, Matrix m, Work *block, int in, int out) {
    if (m.type == 1) {
        draft_dense<N, C, Groups><<<N / 4, dim3(32, 4), 0, s>>>((const half *)m.data, block, in, out);
    } else {
        for (int r = 0; r < 5; ++r) {
            auto base = (char *)(block + r);
            mv<N, C, Groups>(s, m, (const float *)(base + in), (float *)(base + out), block + r);
        }
    }
}

// Pinned graph inputs and outputs are shared across the three sequential
// layers. Host callbacks run only arithmetic and never call the CUDA API.
struct DraftCpu {
    void *input, *ids, *output;
    cudaHostFn_t run;
    void *jobs[3];
};
extern "C" int ds41_draft(cudaStream_t s, Work *block, float *history, const Layer *layers, Matrix embedding,
                           Matrix head, const float *weight, const half *transition, const half *projection,
                           const float *confidence, const DraftCpu *cpu) {
    draft_begin<<<1, 32, 0, s>>>(block);
    embed<<<dim3(D / 256, 1, 5), 256, 0, s>>>(block, embedding);
    for (int i = 0; i < 3; ++i) {
        const Layer &l = layers[i];
        hc(s, block, l, false, 5);
        draft_mv<512, D>(s, l.kv, block, offsetof(Work, x), offsetof(Work, kv));
        draft_mv<1280, D>(s, l.qa, block, offsetof(Work, x), offsetof(Work, qr));
        draft_window<<<dim3(1, 1, 5), 512, 0, s>>>(block, nullptr, i, l.kn);
        norm<1280><<<dim3(1, 1, 5), 512, 0, s>>>(block->qr, l.qn, block->qr);
        draft_mv<H * 512, 1280>(s, l.qb, block, offsetof(Work, qr), offsetof(Work, q));
        query<<<dim3(H, 1, 5), 512, 0, s>>>(block, false);
        attention<true><<<dim3(H, 1, 5), 512, 0, s>>>(block, i, 0, 0, l.sink, block, history);
        draft_mv<8192, 4096, 8>(s, l.oa, block, offsetof(Work, out), offsetof(Work, z));
        draft_mv<D, 8192>(s, l.ob, block, offsetof(Work, z), offsetof(Work, y));
        dim3 grid(F / 4, 3, 5), threads(32, 4);
        post<<<dim3(D / 256, 1, 5), 256, 0, s>>>(block, block->a, false);
        hc(s, block, l, true, 5);
        router_dot<<<dim3(128, 1, 5), 256, 0, s>>>((const half *)l.router.data, block->x, block->scores);
        route<128, 3><<<dim3(1, 1, 5), 512, 0, s>>>(block, l.bias);
        if (cpu) {
            auto rc = cudaMemcpy2DAsync(cpu->input, D * sizeof(float), block->x, sizeof(Work),
                                        D * sizeof(float), 5, cudaMemcpyDeviceToHost, s);
            if (rc) return rc;
            rc = cudaMemcpy2DAsync(cpu->ids, 3 * sizeof(uint32_t), block->ids, sizeof(Work),
                                   3 * sizeof(uint32_t), 5, cudaMemcpyDeviceToHost, s);
            if (rc) return rc;
            rc = cudaLaunchHostFunc(s, cpu->run, cpu->jobs[i]);
            if (rc) return rc;
        }
        const uint32_t *ids = block->ids;
        if (!cpu && l.host[0]) {
            auto &c = block->cache(i);
            auto &a = block->routes;
            collect_routes<3><<<1, 32, 0, s>>>(block, 5);
            expert_lru_ensure_partial(a.ids, 15, c.slot, c.expert, c.age, &c.tick, l.slots, 0,
                                      a.slots, a.miss, a.dst, &a.count, c.stats, (int64_t)s);
            uint8_t *dst[] = {(uint8_t *)l.gate.data, (uint8_t *)l.up.data, (uint8_t *)l.down.data};
            expert_gather_banks(l.host, dst, l.bytes, 3, a.miss, a.dst, &a.count, 15, (int64_t)s);
            distribute_routes<3><<<1, 32, 0, s>>>(block, 5);
            ids = block->slots;
        }
        if (!cpu) {
            mx4<F, D><<<grid, threads, 0, s>>>((const uint8_t *)l.gate.data, block->x, block->gate, ids);
            mx4<F, D><<<grid, threads, 0, s>>>((const uint8_t *)l.up.data, block->x, block->up, ids);
        }
        constexpr int shared_gate = offsetof(Work, gate) + 3 * F * sizeof(float);
        draft_mv<F, D>(s, l.sg, block, offsetof(Work, x), shared_gate);
        draft_mv<F, D>(s, l.su, block, offsetof(Work, x), offsetof(Work, up) + 3 * F * sizeof(float));
        if (cpu) {
            swiglu<<<dim3(F / 256, 1, 5), 256, 0, s>>>(block->gate + 3 * F, block->up + 3 * F);
            auto rc = cudaMemcpy2DAsync(block->down, sizeof(Work), cpu->output, 3 * D * sizeof(float),
                                        3 * D * sizeof(float), 5, cudaMemcpyHostToDevice, s);
            if (rc) return rc;
        } else {
            swiglu<<<dim3(4 * F / 256, 1, 5), 256, 0, s>>>(block->gate, block->up);
            mx4<D, F><<<dim3(D / 4, 3, 5), threads, 0, s>>>((const uint8_t *)l.down.data, block->gate,
                                                             block->down, ids);
        }
        draft_mv<D, F>(s, l.sd, block, shared_gate, offsetof(Work, down) + 3 * D * sizeof(float));
        post<3><<<dim3(D / 256, 1, 5), 256, 0, s>>>(block, block->f, true);
    }
    draft_hidden<<<dim3(D / 256, 1, 5), 256, 0, s>>>(block);
    norm<D><<<dim3(1, 1, 5), 512, 0, s>>>(block->y, weight, block->x);
    mv<V, D>(s, head, block->x, block->logits, block, nullptr, false, 5);
    // The rank-256 transition alone depends on the previous proposal.
    for (int r = 0; r < 5; ++r) {
        Work *w = block + r;
        markov<<<V / 8, 256, 0, s>>>(w, block->chain + r, transition, projection);
        draft_pick<<<1, 512, 0, s>>>(w, block->chain + r, transition, confidence, block->confidence + r);
    }
    return 0;
}
extern "C" int ds41_candidates(cudaStream_t s, Work *w, int *tokens, float *confidence) {
    auto err = cudaMemcpyAsync(tokens, w->chain + 1, 5 * sizeof(int), cudaMemcpyDeviceToHost, s);
    return err ? err
               : cudaMemcpyAsync(confidence, w->confidence, 5 * sizeof(float), cudaMemcpyDeviceToHost, s);
}

extern "C" void ds41_embed(cudaStream_t s, Work *w, Matrix emb, int n) {
    embed<<<dim3(D / 256, 1, n), 256, 0, s>>>(w, emb);
}
extern "C" void ds41_heads(cudaStream_t s, Work *w, const float *norm_w, Matrix head, int n) {
    norm<D><<<dim3(1, 1, n), 512, 0, s>>>(w->state.h, norm_w, w->x, w->state.pre);
    mv<V, D>(s, head, w->x, w->logits, w, nullptr, false, n);
}
extern "C" void ds41_head(cudaStream_t s, Work *w, const float *norm_w, Matrix head) {
    norm<D><<<1, 512, 0, s>>>(w->state.h, norm_w, w->x, w->state.pre);
    mv<V, D>(s, head, w->x, w->logits, w);
}
extern "C" void ds41_unpack(const uint8_t *src, const uint8_t *sc, int type, int cols, void *dst, bool f32,
                            int n) {
    unpack<<<n / 128, 128>>>(src, sc, type, cols, dst, f32);
}
extern "C" size_t ds41_layer_size() { return sizeof(Layer); }
extern "C" size_t ds41_work_size() { return sizeof(Work); }
extern "C" size_t ds41_cache_bytes(size_t layers) { return layers * sizeof(Cache); }
extern "C" int ds41_init(Work *w, int layers) {
    auto err = cudaMemset(&w->cache(layers - 1), 0, ds41_cache_bytes(layers) + sizeof(Work));
    for (int i = 0; i < layers && !err; i++)
        err = cudaMemset(w->cache(i).slot, 255, 2 * E * sizeof(uint32_t));
    return err;
}
extern "C" int ds41_seed(Work *w, int layer, int slots) {
    uint32_t initial[E];
    for (int i = 0; i < E; i++)
        initial[i] = i < slots ? i : ~0u;
    auto &c = w->cache(layer);
    auto err = cudaMemcpy(c.slot, initial, sizeof(initial), cudaMemcpyHostToDevice);
    return err ? err : cudaMemcpy(c.expert, initial, sizeof(initial), cudaMemcpyHostToDevice);
}
// Under a small memory cap, prefill and decode take turns owning the same
// allocation on one stream. Invalidate all overwritten weights before the
// first prompt write. The persistent recency clock and frequency table
// survive. Each prompt layer starts empty and reuses the same staging bank.
__global__ void start_prompt(Work *rows, Work *owner, int n, int overwritten, int layers) {
    int i = blockIdx.x, t = threadIdx.x;
    if (i < layers) {
        auto &src = owner->cache(i);
        auto &dst = rows->cache(i);
        if (t < E) {
            if (i < overwritten) src.slot[t] = src.expert[t] = ~0u;
            dst.slot[t] = dst.expert[t] = ~0u;
            dst.age[t] = 0;
        }
        if (!t) {
            dst.tick = 0;
            dst.stats[0] = dst.stats[1] = 0;
        }
    }
    int r = i * blockDim.x + t;
    if (r < n) {
        rows[r].pool = owner->pool;
        rows[r].long_keys = owner->long_keys;
        rows[r].long_scores = owner->long_scores;
        rows[r].ring = owner->ring;
        rows[r].stride = owner->stride;
        rows[r].expert_offset = 0;
    }
}
__global__ void finish_prompt(const Work *rows, Work *owner, int layers) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= layers) return;
    owner->cache(i).stats[0] += rows->cache(i).stats[0];
    owner->cache(i).stats[1] += rows->cache(i).stats[1];
}
extern "C" int ds41_prompt_cache_range(cudaStream_t s, Work *rows, Work *owner, int n, int overwritten, int layers) {
    if (n) start_prompt<<<std::max(layers, (n + 511) / 512), 512, 0, s>>>(rows, owner, n, overwritten, layers);
    else finish_prompt<<<(layers + 127) / 128, 128, 0, s>>>(rows, owner, layers);
    return cudaGetLastError();
}
size_t history_bytes(size_t layers) { return sizeof(History) + layers * 512 * sizeof(Stored); }
extern "C" size_t ds41_page_bytes(size_t layers) { return 64 * history_bytes(layers); }
extern "C" size_t ds41_ring_bytes(size_t pages, size_t tokens, size_t layers) {
    return tokens * history_bytes(layers) + pages * 32 * 5 * sizeof(SharedKeys);
}
extern "C" size_t ds41_score_bytes(size_t context) {
    return context > LocalScores ? size_t(RankTile) * MaxContext * sizeof(float) : 0;
}
extern "C" int ds41_bind(Work *w, History *pool, int offset, size_t ring, float *scores, size_t layers) {
    size_t stride = history_bytes(layers);
    struct { History *local; SharedKeys *keys; float *scores; size_t tokens, stride; } binding = {
        pool, ring ? reinterpret_cast<SharedKeys *>(reinterpret_cast<char *>(pool) + ring * stride) : nullptr, scores, ring, stride};
    static_assert(offsetof(Work, stride) == offsetof(Work, ring) + sizeof(size_t));
    static_assert(offsetof(Work, ring) == offsetof(Work, pool) + 3 * sizeof(pool));
    static_assert(offsetof(Work, long_scores) == offsetof(Work, pool) + 2 * sizeof(pool));
    static_assert(offsetof(Work, long_keys) == offsetof(Work, pool) + sizeof(pool));
    auto err = cudaMemcpy(&w->pool, &binding, sizeof(binding), cudaMemcpyHostToDevice);
    return err ? err : cudaMemcpy(&w->expert_offset, &offset, sizeof(offset), cudaMemcpyHostToDevice);
}
extern "C" int ds41_input(cudaStream_t s, Work *w, int p, int token, const uint32_t *pages) {
    if (unsigned(p) >= MaxContext)
        return cudaErrorInvalidValue;
    auto err = cudaMemcpyAsync(w->pages, pages, (1 + p / 64) * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
    if (err)
        return err;
    int args[] = {p, token};
    return cudaMemcpyAsync(&w->pos, args, sizeof(args), cudaMemcpyHostToDevice, s);
}
// Adjacent prompt and verification rows share one scheduler table. Upload
// it once. Kernel arguments own the token IDs until the stream consumes them.
struct InputIds { uint32_t id[512]; };
__global__ void spread_inputs(Work *w, int first, int base, InputIds ids) {
    int row = base + blockIdx.x;
    int pos = first + row;
    if (!threadIdx.x) {
        w[row].pos = pos;
        w[row].token = ids.id[blockIdx.x];
    }
    if (row) {
        for (int j = threadIdx.x; j <= pos / 64; j += blockDim.x)
            w[row].pages[j] = w[0].pages[j];
    }
}
extern "C" int ds41_inputs(cudaStream_t s, Work *w, int first, int count, const uint32_t *ids,
                            const uint32_t *pages) {
    if (unsigned(first) >= MaxContext || count <= 0 || count > MaxContext - first)
        return cudaErrorInvalidValue;
    auto err = cudaMemcpyAsync(w->pages, pages, ((first + count + 63) / 64) * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, s);
    if (err) return err;
    for (int base = 0; base < count; base += 512) {
        int n = std::min(512, count - base);
        InputIds batch{};
        std::copy_n(ids + base, n, batch.id);
        spread_inputs<<<n, 128, 0, s>>>(w, first, base, batch);
    }
    return cudaGetLastError();
}
// One launch per prompt tile replaces hundreds of tiny device copies.
// Pass indices as kernel arguments so the caller may immediately reuse
// its host scratch. A sentinel marks rows already uploaded to Work.
struct EngramSlots { uint32_t index[512]; };
__global__ void gather_engram(Work *w, const uint8_t *cache, EngramSlots slots) {
    unsigned slot = slots.index[blockIdx.x];
    if (slot == ~0u) return;
    constexpr size_t bytes = sizeof(Work::rows);
    static_assert(bytes % 16 == 0);
    auto dst = reinterpret_cast<uint4 *>(w[blockIdx.x].rows);
    auto src = reinterpret_cast<const uint4 *>(cache + size_t(slot) * bytes);
    for (int i = threadIdx.x; i < bytes / 16; i += blockDim.x)
        dst[i] = src[i];
}
extern "C" int ds41_gather_rows(cudaStream_t s, Work *w, const uint8_t *cache, const uint32_t *index, int n) {
    if (n <= 0 || n > 512) return cudaErrorInvalidValue;
    EngramSlots slots{};
    std::copy_n(index, n, slots.index);
    gather_engram<<<n, 128, 0, s>>>(w, cache, slots);
    return cudaGetLastError();
}
extern "C" int ds41_reuse_rows(cudaStream_t s, Work *w, const uint8_t *slot) {
    return cudaMemcpyAsync(w->rows, slot, sizeof(w->rows), cudaMemcpyDeviceToDevice, s);
}
extern "C" int ds41_rows(cudaStream_t s, Work *w, const uint8_t *src) {
    return cudaMemcpyAsync(w->rows, src, sizeof(w->rows), cudaMemcpyHostToDevice, s);
}
extern "C" int ds41_output(cudaStream_t s, Work *w, float *dst) {
    return cudaMemcpyAsync(dst, w->logits, sizeof(w->logits), cudaMemcpyDeviceToDevice, s);
}
// Stages after the last compressor need its packed key and the per-query
// block shortlist. Transport both as raw bits across pipeline boundaries.
constexpr size_t SharedBytes = sizeof(SharedKeys) + CandidateBlocks * sizeof(int);
__global__ void exchange_rows(Work *w, uint4 *data, bool send, bool shared) {
    constexpr int state = sizeof(State) / sizeof(uint4);
    constexpr int start = state + sizeof(SharedKeys) / sizeof(uint4);
    int width = state + (shared ? SharedBytes / sizeof(uint4) : 0);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    w += blockIdx.y;
    auto &remote = data[blockIdx.y * width + i];
    if (i >= start && w->pos < CandidateSpan) {
        if (send) remote = make_uint4(0, 0, 0, 0);
        return;
    }
    auto &local = i < state ? reinterpret_cast<uint4 *>(&w->state)[i]
                  : i < start ? reinterpret_cast<uint4 *>(&keys(w, w->pos, 3))[i - state]
                              : reinterpret_cast<uint4 *>(w->candidates)[i - start];
    if (send) remote = local;
    else local = remote;
}
extern "C" int ds41_exchange(cudaStream_t s, Work *w, float *data, bool send, int n, bool shared) {
    static_assert(sizeof(State) == (4 * D + 4) * sizeof(float));
    size_t bytes = sizeof(State) + (shared ? SharedBytes : 0);
    exchange_rows<<<dim3((bytes + 4095) / 4096, n), 256, 0, s>>>(w, reinterpret_cast<uint4 *>(data), send, shared);
    // Short prompts skip reranking. Reconstruct their selected rows once
    // after all keys in this wave are visible on the receiving device.
    if (shared && !send)
        unpack_selected<<<dim3(128, 1, n), dim3(32, 4), 0, s>>>(w, 3, 1, true);
    return cudaGetLastError();
}
// Sample just two totals on the caller's stream. The pinned result is
// consumed after the existing logits fence, never a per-layer CPU sync.
__global__ void sample_routes(const Work *w, unsigned long long *out, int layers) {
    int t = threadIdx.x;
    unsigned long long sum = 0;
    for (int i = t; i < layers; i += blockDim.x) sum += w->cache(i).stats[threadIdx.y];
    for (int step = 16; step; step >>= 1) sum += __shfl_down_sync(~0u, sum, step);
    __shared__ unsigned long long partial[2];
    if (t == 32) partial[threadIdx.y] = sum;
    __syncthreads();
    if (t == 0) out[threadIdx.y] = sum + partial[threadIdx.y];
}
extern "C" int ds41_route_sample(cudaStream_t s, const Work *w, unsigned long long *out, int layers) {
    sample_routes<<<1, dim3(64, 2), 0, s>>>(w, out, layers);
    return cudaGetLastError();
}
extern "C" int ds41_stats(Work *w, int layer, unsigned long long *out) {
    return cudaMemcpy(out, w->cache(layer).stats, 16, cudaMemcpyDeviceToHost);
}
} // namespace ds41

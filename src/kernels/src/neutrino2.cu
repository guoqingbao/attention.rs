// Neutrino-2, FERMV510. Rotate in FP32 and decode the selected experts
// inside the product, without staging their full matrices.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
namespace {
using bf = __nv_bfloat16;

template <int N> __global__ void rotate(const float *x, const float *s, const float *q, float *out) {
    constexpr int H = N / 9;
    __shared__ float a[N];
    int base = blockIdx.x * N, t = threadIdx.x;
#pragma unroll
    for (int i = t; i < N; i += H)
        a[i] = s[i] * x[base + i];
    for (int step = 1; step < H; step *= 2) {
        __syncthreads();
        int i = (t / step) * 2 * step + t % step;
#pragma unroll
        for (; i < N; i += 2 * H) {
            float u = a[i], v = a[i + step];
            a[i] = u + v;
            a[i + step] = u - v;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        float sum = 0;
#pragma unroll
        for (int k = 0; k < 9; ++k)
            sum += q[j * 9 + k] * a[k * H + t];
        out[base + j * H + t] = sum * rsqrtf(float(H));
    }
}

// Every tile is a circular MSB-first bit string. The first 16-bit windows
// straddle its end. Look up one vector of four weights per trellis state.
template <int N>
__global__ void expert(const float4 *x, const unsigned *ids, const uint8_t *bits, const uint2 *info,
                       const float *alpha, const float4 *lut, float *out) {
    constexpr int tiles = N / 576;
    int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    int index = blockIdx.y, e = ids[index];
    if (e >= 128) {
        if (!lane) out[index * 2304 + row] = 0;
        return;
    }
    const auto meta = info[e];
    int r = meta.y, bytes = 18 * r;
    bits += meta.x + row * tiles * bytes;
    x += (N == 2304 ? index / 8 : index) * (N / 4);
    float dot = 0;
    for (int i = lane; i < N / 4; i += 32) {
        int tile = i / 144, end = (i % 144 + 1) * r;
        const auto *p = bits + tile * bytes;
        int last = (end - 1) >> 3;
        unsigned window = (unsigned(p[last < 2 ? last + bytes - 2 : last - 2]) << 16) |
                          (unsigned(p[last ? last - 1 : bytes - 1]) << 8) | p[last];
        unsigned state = (window >> (8 * last + 8 - end)) & 65535;
        float4 w = lut[state], a = x[i];
        dot += a.x * w.x + a.y * w.y + a.z * w.z + a.w * w.w;
    }
    for (int i = 16; i; i /= 2)
        dot += __shfl_down_sync(0xffffffff, dot, i);
    if (!lane) out[index * 2304 + row] = dot * alpha[e * 2304 + row];
}

// Build a list of route indices, padded to G rows per expert. A single CTA
// suffices for a prefill microbatch. The host never reads back the counts.
template <int G> __global__ void route_groups(const unsigned *ids, int n, int *groups) {
    __shared__ int cursor[129];
    int t = threadIdx.x;
    if (t < 129) cursor[t] = 0;
    for (int i = t; i < n + 128 * G; i += blockDim.x)
        groups[i] = -1;
    __syncthreads();
    for (int i = t; i < n; i += blockDim.x)
        atomicAdd(&cursor[min(ids[i], 128u)], 1);
    __syncthreads();
    if (!t) {
        int sum = 0;
        for (int e = 0; e < 129; e++) {
            int count = cursor[e];
            cursor[e] = sum;
            sum += (count + G - 1) & ~(G - 1);
        }
    }
    __syncthreads();
    for (int i = t; i < n; i += blockDim.x)
        groups[atomicAdd(&cursor[min(ids[i], 128u)], 1)] = i;
}

// One warp decodes each row once and uses it for up to eight routed tokens.
// Keep the same per-lane accumulation order as the single-token path.
template <int N>
__global__ void grouped(const float4 *__restrict__ x, const unsigned *ids, const uint8_t *bits,
                        const uint2 *info, const float *alpha, const float4 *__restrict__ lut,
                        float *out, const int *groups) {
    constexpr int tiles = N / 576;
    int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    groups += 8 * blockIdx.y;
    if (groups[0] < 0) return;
    unsigned e = ids[groups[0]];
    if (e >= 128) {
        if (!lane)
            for (int j = 0; j < 8 && groups[j] >= 0; j++)
                out[groups[j] * 2304 + row] = 0;
        return;
    }
    uint2 meta = info[e];
    int r = meta.y, bytes = 18 * r;
    bits += meta.x + row * tiles * bytes;
    float dots[8] = {};
    int base[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int id = max(0, groups[j]);
        base[j] = (N == 2304 ? id / 8 : id) * (N / 4);
    }
#pragma unroll 1
    for (int i = lane; i < N / 4; i += 32) {
        int tile = i / 144, end = (i % 144 + 1) * r;
        const auto *p = bits + tile * bytes;
        int last = (end - 1) >> 3;
        unsigned window = (unsigned(p[last < 2 ? last + bytes - 2 : last - 2]) << 16) |
                          (unsigned(p[last ? last - 1 : bytes - 1]) << 8) | p[last];
        float4 w = lut[(window >> (8 * last + 8 - end)) & 65535];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float4 a = x[base[j] + i];
            dots[j] += a.x * w.x + a.y * w.y + a.z * w.z + a.w * w.w;
        }
    }
    float scale = alpha[e * 2304 + row];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        for (int i = 16; i; i /= 2)
            dots[j] += __shfl_down_sync(0xffffffff, dots[j], i);
        if (!lane && groups[j] >= 0) out[groups[j] * 2304 + row] = dots[j] * scale;
    }
}

// Split a scaled signed activation into two signed bytes. Each MMA
// accumulates one plane in int32. Recombine in FP32 to avoid overflow.
template <int N> __global__ void split_input(const float *x, uint2 *planes, float *scale) {
    __shared__ float peaks[8];
    int t = threadIdx.x, row = blockIdx.x;
    const float4 *v = reinterpret_cast<const float4 *>(x + row * N);
    float m = 0;
    for (int i = t; i < N / 4; i += 256) {
        float4 a = v[i];
        m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    }
    for (int j = 16; j; j /= 2)
        m = fmaxf(m, __shfl_down_sync(0xffffffff, m, j));
    if (t % 32 == 0) peaks[t / 32] = m;
    __syncthreads();
    m = 0;
#pragma unroll
    for (int i = 0; i < 8; i++)
        m = fmaxf(m, peaks[i]);
    if (!t) scale[row] = m / (32000.f * 36.f);
    float inv = m > 0 ? 32000.f / m : 0;
    for (int i = t; i < N / 4; i += 256) {
        float4 a = v[i];
        float vals[4] = {a.x, a.y, a.z, a.w};
        unsigned hi = 0, lo = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int z = __float2int_rn(vals[j] * inv);
            hi |= unsigned(((z + 128) >> 8) & 255) << (8 * j);
            lo |= unsigned(z & 255) << (8 * j);
        }
        planes[row * (N / 4) + i] = make_uint2(hi, lo);
    }
}
__device__ __forceinline__ void dot_i8(int *c, const unsigned *a, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// Each warp computes 16 output channels for 16 routes to the same expert.
// Trellis tiles have 144 states, exactly 18 k32 iterations.
template <int N>
__global__ void grouped_mma(const uint2 *__restrict__ x, const float *scale, const unsigned *ids,
                            const uint8_t *__restrict__ bits, const uint2 *info, const float *alpha,
                            const unsigned *__restrict__ lut, float *out, const int *groups) {
    int lane = threadIdx.x % 32, row = (blockIdx.x * 4 + threadIdx.x / 32) * 16 + lane / 4;
    groups += 16 * blockIdx.y;
    if (groups[0] < 0) return;
    unsigned e = ids[groups[0]];
    if (e >= 128) {
        for (int j = lane % 4; j < 16; j += 4)
            if (groups[j] >= 0) {
                out[groups[j] * 2304 + row] = 0;
                out[groups[j] * 2304 + row + 8] = 0;
            }
        return;
    }
    uint2 meta = info[e];
    int r = meta.y, bytes = 18 * r, stride = bytes * (N / 576);
    bits += meta.x + row * stride;
    int c[2][2][4] = {};
    int off[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int id = max(groups[lane / 4 + 8 * j], 0);
        off[j] = (N == 2304 ? id / 8 : id) * (N / 4) + lane % 4;
    }
    for (int tile = 0; tile < N / 576; tile++) {
#pragma unroll 2
        for (int k = 0; k < 18; k++) {
            unsigned a[4];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int end = (k * 8 + lane % 4 + 1 + 4 * j) * r;
                int last = (end - 1) >> 3;
                int i0 = last < 2 ? last + bytes - 2 : last - 2, i1 = last ? last - 1 : bytes - 1;
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const uint8_t *p = bits + tile * bytes + h * 8 * stride;
                    unsigned word = (unsigned(p[i0]) << 16) | (unsigned(p[i1]) << 8) | p[last];
                    a[2 * j + h] = lut[(word >> (last * 8 + 8 - end)) & 65535];
                }
            }
#pragma unroll
            for (int j = 0; j < 2; j++) {
                int i = off[j] + 144 * tile + k * 8;
                uint2 b = x[i], d = x[i + 4];
                dot_i8(c[j][0], a, b.x, d.x);
                dot_i8(c[j][1], a, b.y, d.y);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int id = groups[j * 8 + (lane % 4) * 2 + i % 2], o = row + (i / 2) * 8;
            if (id >= 0) {
                float dot = float(c[j][0][i]) * 256.f + float(c[j][1][i]);
                out[id * 2304 + o] = dot * scale[N == 2304 ? id / 8 : id] * alpha[e * 2304 + o];
            }
        }
    }
}

__global__ void situ(const float *in, const float *weights, float *out) {
    int i = blockIdx.x * 128 + threadIdx.x;
    int j = i / 1152;
    float g = in[i + j * 1152], u = in[i + (j + 1) * 1152];
    float sum = 1.e-20f;
#pragma unroll
    for (int k = 0; k < 8; k++)
        sum += weights[(j / 8) * 8 + k];
    out[i] =
        (weights[j] * 8.f / sum) * 4.f * tanhf(g * 0.25f) / (1.f + expf(-g)) * 25.f * tanhf(u * 0.04f);
}

// K and V share a launch. A head owns all three lags of each channel.
// In decode the four warps also compute the four input-dependent taps.
// Longer prompts use GEMM for taps to reuse the matrix across tokens.
__global__ void kv_conv(const bf *k, const bf *v, const float4 *kw, const float4 *vw, const float *kx,
                        const float *vx, const float *kd, const float *vd, float *history, float *ko,
                        float *vo, int n) {
    int head = blockIdx.x % 8, t = threadIdx.x, i = head * 128 + t;
    bool value = blockIdx.x >= 8;
    const bf *x = value ? v : k;
    float *out = value ? vo : ko;
    const float *dynamic = value ? vd : kd;
    __shared__ float taps[4];
    if (dynamic && n == 1) {
        int warp = t / 32;
        const float *w = dynamic + (head * 4 + warp) * 2304;
        const float *input = value ? vx : kx;
        float dot = 0;
        for (int j = t % 32; j < 2304; j += 32)
            dot += w[j] * input[j];
        for (int s = 16; s; s /= 2)
            dot += __shfl_down_sync(0xffffffff, dot, s);
        if (t % 32 == 0) taps[warp] = dot;
        __syncthreads();
    }
    history += value ? 3 * 1024 : 0;
    float a = history[i], b = history[1024 + i], c = history[2048 + i];
    float4 w = (value ? vw : kw)[i];
    for (int j = 0; j < n; j++) {
        float y = __bfloat162float(x[j * 1024 + i]);
        float z = y + a * w.x + b * w.y + c * w.z + y * w.w;
        if (dynamic) {
            const float *u = n == 1 ? taps : dynamic + j * 32 + head * 4;
            z += a * u[3] + b * u[2] + c * u[1] + y * u[0];
        }
        out[j * 1024 + i] = z * (dynamic ? 1.f / 3.f : 0.4472135955f);
        a = b;
        b = c;
        c = y;
    }
    history[i] = a;
    history[1024 + i] = b;
    history[2048 + i] = c;
}

// Post-attention consumes BF16 directly. Post-MLP sums eight weighted
// expert rows before applying the taps and residual in the same thread.
template <bool MoE>
__global__ void post_conv(const void *x, const float4 *w, float *history, const float *residual,
                          float *out, int n) {
    int i = blockIdx.x * 128 + threadIdx.x;
    history += 3 * (2048 + (MoE ? 2304 : 0));
    float a = history[i], b = history[2304 + i], c = history[4608 + i];
    float4 coef = w[i];
    for (int j = 0; j < n; j++) {
        float y = 0;
        if (MoE) {
#pragma unroll
            for (int r = 0; r < 8; r++)
                y += static_cast<const float *>(x)[(j * 8 + r) * 2304 + i];
        } else
            y = __bfloat162float(static_cast<const bf *>(x)[j * 2304 + i]);
        float z = y + a * coef.x + b * coef.y + c * coef.z + y * coef.w;
        out[j * 2304 + i] = (residual ? residual[j * 2304 + i] : 0.f) + z * 0.4472135955f;
        a = b;
        b = c;
        c = y;
    }
    history[i] = a;
    history[2304 + i] = b;
    history[4608 + i] = c;
}

__global__ void softcap(const bf *logits, float *out, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = 30.f * tanhf(__bfloat162float(logits[i]) / 30.f);
}

// Graph replay stages the current length and table into fixed device
// buffers. The warmup length is zero. Bound reads even for malformed tables.
struct PageInfo {
    const unsigned *length;
    unsigned blocks;
    __device__ int position(int start) const {
        return length ? int(max(1u, min(*length, unsigned(start + 1)))) - 1 : start;
    }
    __device__ unsigned page(unsigned id) const { return id < blocks ? id : 0; }
};
struct Q8 {
    half d;
    int8_t values[32];
};
static_assert(sizeof(Q8) == 34);
__device__ float read_kv(const bf *x, size_t i) { return __bfloat162float(x[i]); }
__device__ float read_kv(const Q8 *x, size_t i) {
    return float(x[i / 32].values[i % 32]) * __half2float(x[i / 32].d);
}
__device__ void write_kv(bf *cache, size_t i, float x) { cache[i] = __float2bfloat16(x); }
__device__ void write_kv(Q8 *cache, size_t i, float x) {
    float m = fabsf(x);
    for (int j = 16; j; j /= 2)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, j));
    if (i % 32 == 0) cache[i / 32].d = __float2half(m / 127.f);
    cache[i / 32].values[i % 32] = m > 0.f ? __float2int_rn(x * (127.f / m)) : 0;
}
template <class T>
__global__ void append(const float *k, const float *v, T *kc, T *vc, const unsigned *pages, int bs,
                       int start, PageInfo info) {
    int t = blockIdx.x, p = info.position(start) + t;
    size_t slot = size_t(info.page(pages[p / bs])) * bs + p % bs;
    for (int i = threadIdx.x; i < 1024; i += 256) {
        write_kv(kc, slot * 1024 + i, k[t * 1024 + i]);
        write_kv(vc, slot * 1024 + i, v[t * 1024 + i]);
    }
}

// One CTA per query and head. Initialize the online softmax accumulator
// with the query-dependent sink (a zero value), exactly once.
template <class T>
__global__ void attention(const float *q, const float *rel, const float *table, const float *sink,
                          const bf *qrg, const T *k, const T *v, const unsigned *pages, int bs,
                          int start, bool full, bf *out, float *partial, PageInfo info) {
    int t = blockIdx.x, h = blockIdx.y, p = info.position(start) + t, tid = threadIdx.x;
    int lane = tid % 8, j = tid / 8;
    int row = t * 24 + h;
    float tau = full ? 1.f + 0.1f * logf(fmaxf(1.f, float(p + 1) / 8192.f)) : 1.f;
    int first = full ? 0 : max(0, p - 1023);
    int begin = first + blockIdx.z * 128, end = partial ? min(p, begin + 127) : p;
    if (begin > p) return;
    float mx = blockIdx.z == 0 ? sink[row] : -INFINITY, den = blockIdx.z == 0 ? 1.f : 0.f, acc = 0;
    __shared__ float score[16], qq[128], rr[16];
    __shared__ size_t offsets[16];
    qq[tid] = q[row * 128 + tid] * tau * 0.08838834764831845f;
    if (tid < 16) rr[tid] = rel[row * 16 + tid] * tau;
    __syncthreads();
    for (int base = begin; base <= end; base += 16) {
        int pos = base + j;
        float z = 0;
        if (pos <= end) {
            size_t offset = (size_t(info.page(pages[pos / bs])) * bs + pos % bs) * 1024 + (h / 3) * 128;
            if (!lane) offsets[j] = offset;
#pragma unroll
            for (int i = lane; i < 128; i += 8)
                z += qq[i] * read_kv(k, offset + i);
            int lag = p - pos;
            if (lag < 1024) {
                z += rr[lane] * table[lane * 1024 + lag] + rr[lane + 8] * table[(lane + 8) * 1024 + lag];
            }
        }
        for (int i = 4; i; i /= 2)
            z += __shfl_down_sync(0xffffffff, z, i, 8);
        if (!lane) score[j] = pos <= end ? z : -INFINITY;
        __syncthreads();
        float m = mx;
#pragma unroll
        for (int i = 0; i < 16; i++)
            m = fmaxf(m, score[i]);
        float scale = expf(mx - m);
        den *= scale;
        acc *= scale;
        mx = m;
        for (int i = 0; i < min(end - base + 1, 16); i++) {
            float w = expf(score[i] - m);
            den += w;
            acc += w * read_kv(v, offsets[i] + tid);
        }
        __syncthreads();
    }
    if (partial) {
        float *tile = partial + (h * gridDim.z + blockIdx.z) * 132;
        tile[tid] = acc;
        if (!tid) {
            tile[128] = mx;
            tile[129] = den;
        }
        return;
    }
    float gate = __bfloat162float(qrg[t * 6528 + 3456 + h * 128 + tid]);
    out[row * 128 + tid] = __float2bfloat16((acc / den) / (1.f + expf(-gate)));
}
// Merge separately normalized KV partitions. Only partition zero includes
// the sink. The sigmoid gate is applied after the global normalization.
__global__ void merge(const float *partial, const bf *qrg, bf *out, int parts, PageInfo info) {
    int h = blockIdx.x, t = threadIdx.x;
    partial += h * parts * 132;
    if (info.length) parts = min(parts, int((max(1u, min(*info.length, 131072u)) + 127) / 128));
    float m = -INFINITY;
    for (int i = 0; i < parts; i++)
        m = fmaxf(m, partial[i * 132 + 128]);
    float sum = 0.f, acc = 0.f;
    for (int i = 0; i < parts; i++) {
        float w = expf(partial[i * 132 + 128] - m);
        acc += w * partial[i * 132 + t];
        sum += w * partial[i * 132 + 129];
    }
    float gate = __bfloat162float(qrg[3456 + h * 128 + t]);
    out[h * 128 + t] = __float2bfloat16((acc / sum) / (1.f + expf(-gate)));
}

} // namespace

extern "C" int n2_expert(const float *x, const unsigned *ids, const uint8_t *data, const uint2 *info,
                         const float *alpha, const float4 *lut, const float *sign, const float *q,
                         float *tmp, float *out, int *groups, const unsigned *ilut, uint2 *planes,
                         float *scale, int count, int d, cudaStream_t stream) {
    if (ilut) {
        route_groups<16><<<1, 256, 0, stream>>>(ids, count * 8, groups);
        dim3 tiles(36, (count + 1) / 2 + 128);
        if (d == 2304) {
            rotate<2304><<<count, 256, 0, stream>>>(x, sign, q, tmp);
            split_input<2304><<<count, 256, 0, stream>>>(tmp, planes, scale);
            grouped_mma<2304>
                <<<tiles, 128, 0, stream>>>(planes, scale, ids, data, info, alpha, ilut, out, groups);
        } else {
            rotate<1152><<<count * 8, 128, 0, stream>>>(x, sign, q, tmp);
            split_input<1152><<<count * 8, 256, 0, stream>>>(tmp, planes, scale);
            grouped_mma<1152>
                <<<tiles, 128, 0, stream>>>(planes, scale, ids, data, info, alpha, ilut, out, groups);
        }
        return cudaGetLastError();
    }
    dim3 grid(288, groups ? count + 128 : count * 8);
    if (groups) route_groups<8><<<1, 256, 0, stream>>>(ids, count * 8, groups);
    if (d == 2304) {
        rotate<2304><<<count, 256, 0, stream>>>(x, sign, q, tmp);
        if (groups)
            grouped<2304><<<grid, 256, 0, stream>>>((const float4 *)tmp, ids, data, info, alpha, lut,
                                                    out, groups);
        else
            expert<2304>
                <<<grid, 256, 0, stream>>>((const float4 *)tmp, ids, data, info, alpha, lut, out);
    } else {
        rotate<1152><<<count * 8, 128, 0, stream>>>(x, sign, q, tmp);
        if (groups)
            grouped<1152><<<grid, 256, 0, stream>>>((const float4 *)tmp, ids, data, info, alpha, lut,
                                                    out, groups);
        else
            expert<1152>
                <<<grid, 256, 0, stream>>>((const float4 *)tmp, ids, data, info, alpha, lut, out);
    }
    return cudaGetLastError();
}
extern "C" int n2_situ(const float *x, const float *weights, float *out, int n, cudaStream_t stream) {
    situ<<<n * 9, 128, 0, stream>>>(x, weights, out);
    return cudaGetLastError();
}
extern "C" int n2_kv_conv(const bf *k, const bf *v, const float4 *kw, const float4 *vw, const float *kx,
                          const float *vx, const float *kd, const float *vd, float *history, float *ko,
                          float *vo, int n, cudaStream_t stream) {
    kv_conv<<<16, 128, 0, stream>>>(k, v, kw, vw, kx, vx, kd, vd, history, ko, vo, n);
    return cudaGetLastError();
}
extern "C" int n2_post_conv(const void *x, const float4 *w, float *history, const float *residual,
                            float *out, int n, int moe, cudaStream_t stream) {
    if (moe)
        post_conv<true><<<18, 128, 0, stream>>>(x, w, history, residual, out, n);
    else
        post_conv<false><<<18, 128, 0, stream>>>(x, w, history, residual, out, n);
    return cudaGetLastError();
}
extern "C" int n2_softcap(const bf *x, float *out, int n, cudaStream_t stream) {
    softcap<<<(n + 255) / 256, 256, 0, stream>>>(x, out, n);
    return cudaGetLastError();
}
extern "C" int n2_attn(const float *q, const float *k, const float *v, const float *r,
                       const float *table, const float *sink, const bf *qrg, void *kc, void *vc,
                       const unsigned *pages, int bs, int start, int n, int full, int q8, float *partial,
                       int parts, const unsigned *length, unsigned blocks, bf *out,
                       cudaStream_t stream) {
    PageInfo info{length, blocks};
    dim3 grid(n, 24, parts);
    if (q8) {
        append<<<n, 256, 0, stream>>>(k, v, (Q8 *)kc, (Q8 *)vc, pages, bs, start, info);
        attention<<<grid, 128, 0, stream>>>(q, r, table, sink, qrg, (Q8 *)kc, (Q8 *)vc, pages, bs, start,
                                            full, out, partial, info);
    } else {
        append<<<n, 256, 0, stream>>>(k, v, (bf *)kc, (bf *)vc, pages, bs, start, info);
        attention<<<grid, 128, 0, stream>>>(q, r, table, sink, qrg, (bf *)kc, (bf *)vc, pages, bs, start,
                                            full, out, partial, info);
    }
    if (partial) merge<<<24, 128, 0, stream>>>(partial, qrg, out, parts, info);
    return cudaGetLastError();
}

namespace {
template <int T> __device__ float reduce_sum(float x) {
    __shared__ float partial[T / 32];
    int tid = threadIdx.x;
    for (int i = 16; i; i >>= 1)
        x += __shfl_down_sync(0xffffffff, x, i);
    if (!(tid % 32)) partial[tid / 32] = x;
    __syncthreads();
    x = tid % 32 < T / 32 ? partial[tid % 32] : 0.f;
    for (int i = T / 64; i; i >>= 1)
        x += __shfl_down_sync(0xffffffff, x, i);
    __syncthreads();
    return __shfl_sync(0xffffffff, x, 0);
}
struct Bank {
    const float *x[5];
};

// Normalize raw residuals, compute depth scores and mix in one CTA. Output
// is query-major so Q/K/V/MLP slices can be views without any copies.
__global__ void mix_depth(Bank bank, int count, const float *q, float *out) {
    int tid = threadIdx.x, t = blockIdx.x;
    q += blockIdx.y * 2304;
    out += (blockIdx.y * gridDim.x + t) * 2304;
    float norm[5], score[5], mx = -INFINITY;
    for (int b = 0; b < count; b++) {
        const float *x = bank.x[b] + t * 2304;
        float ss = 0, dot = 0;
#pragma unroll
        for (int j = tid; j < 2304; j += 256) {
            ss += x[j] * x[j];
            dot += x[j] * q[j];
        }
        norm[b] = rsqrtf(reduce_sum<256>(ss) / 2304.f + 1e-6f);
        score[b] = reduce_sum<256>(dot) * norm[b] / 48.f;
        mx = fmaxf(mx, score[b]);
    }
    float sum = 0;
    for (int b = 0; b < count; b++) {
        score[b] = expf(score[b] - mx);
        sum += score[b];
    }
    float y[9] = {};
    for (int b = 0; b < count; b++) {
        float w = score[b] * norm[b] / sum;
#pragma unroll
        for (int i = 0; i < 9; i++)
            y[i] += bank.x[b][t * 2304 + tid + i * 256] * w;
    }
#pragma unroll
    for (int i = 0; i < 9; i++)
        out[tid + i * 256] = y[i];
}

__global__ void prepare(const float *x, const float *msg, float *out) {
    int row = blockIdx.x;
    const float *a = (row % 2 ? msg : x) + (row / 2) * 2304;
    float ss = 0;
    for (int j = threadIdx.x; j < 2304; j += 256)
        ss += a[j] * a[j];
    float scale = rsqrtf(reduce_sum<256>(ss) / 2304.f + 1e-6f);
    for (int j = threadIdx.x; j < 2304; j += 256)
        out[row * 2304 + j] = a[j] * scale;
}

__global__ void control_norm(const float *x, const float *msg, const float *gate, const float *norm,
                             float *out) {
    int base = blockIdx.x * 2304, tid = threadIdx.x;
    float vals[9], ss = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int i = tid + 256 * j;
        float v = (1.f - tanhf(gate[2 * base + 2304 + i])) * x[base + i] +
                  tanhf(gate[2 * base + i]) * msg[base + i];
        vals[j] = v;
        ss += v * v;
    }
    float scale = rsqrtf(reduce_sum<256>(ss) / 2304.f + 1e-6f);
#pragma unroll
    for (int j = 0; j < 9; j++) {
        int i = tid + 256 * j;
        out[base + i] = vals[j] * scale * norm[i];
    }
}

// 24 Q, 8 K, 8 V and 24 relative heads per token.
__global__ void normalize_heads(const bf *qrg, const float *k, const float *v, const float *qs,
                                const float *rs, float *qo, float *ko, float *vo, float *ro) {
    int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const bool rel = h >= 40;
    const bool value = h >= 32 && h < 40;
    int width = rel ? 16 : 128;
    int head = h < 24 ? h : h < 32 ? h - 24 : h < 40 ? h - 32 : h - 40;
    int j = head * width + tid;
    int i = t * (rel ? 384 : h < 24 ? 3072 : 1024) + j;
    float x = 0;
    if (tid < width) {
        if (rel)
            x = __bfloat162float(qrg[t * 6528 + 3072 + j]) * rs[j];
        else if (h < 24)
            x = __bfloat162float(qrg[t * 6528 + j]) * qs[j];
        else
            x = value ? v[i] : k[i];
    }
    float ss = reduce_sum<128>(x * x);
    float scale = value ? rsqrtf(ss / 128.f + 1e-6f) : rsqrtf(fmaxf(1.f, ss / (rel ? 64.f : 512.f)));
    if (tid < width) (rel ? ro : h < 24 ? qo : value ? vo : ko)[i] = x * scale;
}
} // namespace
extern "C" int n2_mix(const float **states, int count, const float *q, float *out, int n, int nq,
                      cudaStream_t s) {
    Bank bank = {};
    for (int i = 0; i < count; i++)
        bank.x[i] = states[i];
    mix_depth<<<dim3(n, nq), 256, 0, s>>>(bank, count, q, out);
    return cudaGetLastError();
}
extern "C" int n2_control(const float *x, const float *msg, const float *gate, const float *norm,
                          float *out, int n, cudaStream_t s) {
    if (gate)
        control_norm<<<n, 256, 0, s>>>(x, msg, gate, norm, out);
    else
        prepare<<<2 * n, 256, 0, s>>>(x, msg, out);
    return cudaGetLastError();
}
extern "C" int n2_heads(const bf *qrg, const float *k, const float *v, const float *qs, const float *rs,
                        float *qo, float *ko, float *vo, float *ro, int n, cudaStream_t s) {
    normalize_heads<<<dim3(n, 64), 128, 0, s>>>(qrg, k, v, qs, rs, qo, ko, vo, ro);
    return cudaGetLastError();
}

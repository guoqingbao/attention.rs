// GGML Q8_0: one FP16 scale and 32 signed bytes, in physical page order.
#include <cfloat>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace {
struct Block {
    __half scale;
    int8_t data[32];
};
static_assert(sizeof(Block) == 34);

template <typename T>
__global__ void store_kv(const T *k, const T *v, Block *keys, Block *values, const int64_t *slots,
                         int64_t capacity, int width) {
    const int64_t slot = slots[blockIdx.x];
    if (slot < 0 || slot >= capacity)
        return;
    int i = (blockIdx.y / 2) * 256 + threadIdx.x;
    if (i >= width)
        return;
    const bool is_v = blockIdx.y & 1;
    const float x = float((is_v ? v : k)[int64_t(blockIdx.x) * width + i]);
    float amax = fabsf(x);
#pragma unroll
    for (int j = 16; j; j >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, j));
    auto &block = (is_v ? values : keys)[(slot * width + i) / 32];
    if (!(i & 31))
        block.scale = __float2half(amax / 127.f);
    block.data[i & 31] = amax > 0.f ? __float2int_rn(x * (127.f / amax)) : 0;
}

// Long prefill queries revisit the same pages many times. Expand the active
// page range once for this layer, then reuse the dense tensor-core kernel.
template <typename T>
__global__ void expand_kv(const Block *keys, const Block *values, T *k, T *v, const uint32_t *table,
                          const uint32_t *lengths, uint32_t *mapped, int stride, int pages, int bs,
                          int width, int capacity) {
    int seq = blockIdx.y;
    int page = blockIdx.x;
    int compact = seq * pages + page;
    if (!threadIdx.x && !blockIdx.z)
        mapped[compact] = compact;
    if (page * bs >= lengths[seq])
        return;
    unsigned physical = table[seq * stride + page];
    if (physical >= capacity)
        return;
    const Block *src = blockIdx.z ? values : keys;
    T *dst = blockIdx.z ? v : k;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const auto &b = src[(int64_t(physical) * width + i) / 32];
        dst[int64_t(compact) * width + i] = T(__half2float(b.scale) * float(b.data[i % 32]));
    }
}

// Decode and large prefill batches read the Q8_0 pages in place. Warps own
// disjoint token subsequences and combine their FP32 online softmax states.
template <typename T, int N>
__global__ void attend(const T *q, const Block *keys, const Block *values, const uint32_t *table,
                       const uint32_t *lengths, const uint32_t *cu, T *out, int seqs, int stride,
                       int pages, int bs, int heads, int kv, int dim, float scale, float cap,
                       int window) {
    int row = blockIdx.x, h = blockIdx.y;
    int seq = row, tail = 0;
    if (cu) {
        int lo = 0, hi = seqs;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (cu[mid + 1] <= row)
                lo = mid + 1;
            else
                hi = mid;
        }
        seq = lo;
        if (seq >= seqs)
            return;
        tail = cu[seq + 1] - row - 1;
    }
    int end = int(lengths[seq]) - tail;
    int begin = window > 0 ? max(0, end - window) : 0;
    int lane = threadIdx.x, warp = threadIdx.y;
    int blocks = dim / 32;
    int64_t base = (int64_t(row) * heads + h) * dim + lane;
    float query[N] = {}, acc[N] = {}, mx = -FLT_MAX, z = 0;
#pragma unroll
    for (int j = 0; j < N; j++)
        if (j < blocks)
            query[j] = float(q[base + j * 32]);
    for (int i = begin + warp; i < end; i += 4) {
        if (i / bs >= stride)
            break;
        unsigned page = table[seq * stride + i / bs];
        if (page >= pages)
            continue;
        int64_t ix = ((int64_t(page) * bs + i % bs) * kv + h / (heads / kv)) * blocks;
        float dot = 0;
#pragma unroll
        for (int j = 0; j < N; j++)
            if (j < blocks) {
                const auto &k = keys[ix + j];
                dot += query[j] * (__half2float(k.scale) * float(k.data[lane]));
            }
#pragma unroll
        for (int j = 16; j; j >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, j);
        dot *= scale;
        if (cap > 0)
            dot = cap * tanhf(dot / cap);
        float m = fmaxf(mx, dot), a = expf(mx - m), b = expf(dot - m);
        z = z * a + b;
        mx = m;
#pragma unroll
        for (int j = 0; j < N; j++)
            if (j < blocks) {
                const auto &v = values[ix + j];
                acc[j] = acc[j] * a + b * (__half2float(v.scale) * float(v.data[lane]));
            }
    }
    __shared__ float partial[4][N][32], mmax[4], sum[4];
#pragma unroll
    for (int j = 0; j < N; j++)
        partial[warp][j][lane] = acc[j];
    if (!lane) {
        mmax[warp] = mx;
        sum[warp] = z;
    }
    __syncthreads();
    if (!warp) {
        mx = fmaxf(fmaxf(mmax[0], mmax[1]), fmaxf(mmax[2], mmax[3]));
        z = 0;
#pragma unroll
        for (int j = 0; j < N; j++)
            acc[j] = 0;
#pragma unroll
        for (int w = 0; w < 4; w++) {
            float a = expf(mmax[w] - mx);
            z += sum[w] * a;
#pragma unroll
            for (int j = 0; j < N; j++)
                acc[j] += partial[w][j][lane] * a;
        }
#pragma unroll
        for (int j = 0; j < N; j++)
            if (j < blocks)
                out[base + j * 32] = T(z > 0 ? acc[j] / z : 0);
    }
}
} // namespace
#define DISPATCH()                                                                                     \
    if (dtype == 0)                                                                                    \
        launch(__nv_bfloat16{});                                                                       \
    else if (dtype == 1)                                                                               \
        launch(__half{});                                                                              \
    else                                                                                               \
        return cudaErrorInvalidValue;                                                                  \
    return cudaGetLastError()
extern "C" int q8_cache_store(const void *k, const void *v, void *keys, void *values,
                              const int64_t *slots, int64_t capacity, int tokens, int width, int dtype,
                              cudaStream_t stream) {
    auto launch = [&](auto t) {
        using T = decltype(t);
        store_kv<<<dim3(tokens, 2 * ((width + 255) / 256)), 256, 0, stream>>>(
            (const T *)k, (const T *)v, (Block *)keys, (Block *)values, slots, capacity, width);
    };
    DISPATCH();
}
extern "C" int q8_cache_expand(const void *keys, const void *values, void *k, void *v,
                               const uint32_t *table, const uint32_t *lengths, uint32_t *mapped,
                               int seqs, int stride, int pages, int bs, int width, int capacity,
                               int dtype, cudaStream_t stream) {
    auto launch = [&](auto t) {
        using T = decltype(t);
        expand_kv<<<dim3(pages, seqs, 2), 256, 0, stream>>>((const Block *)keys, (const Block *)values,
                                                            (T *)k, (T *)v, table, lengths, mapped,
                                                            stride, pages, bs, width, capacity);
    };
    DISPATCH();
}
extern "C" int q8_cache_attention(const void *q, const void *keys, const void *values,
                                  const uint32_t *table, const uint32_t *lengths, const uint32_t *cu,
                                  void *out, int rows, int seqs, int stride, int pages, int bs,
                                  int heads, int kv, int dim, float scale, float cap, int window,
                                  int dtype, cudaStream_t stream) {
    auto launch = [&](auto t) {
        using T = decltype(t);
        auto f = dim <= 128 ? attend<T, 4> : attend<T, 8>;
        f<<<dim3(rows, heads), dim3(32, 4), 0, stream>>>(
            (const T *)q, (const Block *)keys, (const Block *)values, table, lengths, cu, (T *)out,
            seqs, stride, pages, bs, heads, kv, dim, scale, cap, window);
    };
    DISPATCH();
}

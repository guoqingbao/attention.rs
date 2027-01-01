// Q8_0 GDN projections in MMA fragment order. Each tile holds 16 output
// channels and one 32-element quantization block per channel.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace {
using B = __nv_bfloat16;
struct BlockQ8 {
    __half scale;
    int8_t codes[32];
};
struct QkvzTile {
    uint2 codes[2][32];
    __half2 scales[8];
};
static_assert(sizeof(BlockQ8) == 34);
static_assert(sizeof(QkvzTile) == 16 * sizeof(BlockQ8));

// Matches ffi::GdnQ8Layout. All output widths are rank-local.
struct Layout {
    int hidden, key, value, heads;
    __host__ __device__ int width() const { return 2 * (key + value); }
    __host__ __device__ int tiles() const { return (width() + 15) / 16; }
};

// Map the local [Q,K,V,Z] rows back into the global GGUF. V and Z are
// grouped by repetition in the file and by key head in the projection.
__device__ int source_row(int r, Layout l, int key_heads, int rank, int world) {
    if (r >= l.width()) return 0; // unused lanes in the last tile
    if (r < 2 * l.key)
        return (r / l.key * world + rank) * l.key + r % l.key;
    r -= 2 * l.key;
    const int dim = l.value / l.heads, repeats = l.heads * world / key_heads;
    const int head = rank * l.heads + (r % l.value) / dim;
    const int src = head % repeats * key_heads + head / repeats;
    return (2 * l.key + r / l.value * l.value) * world + src * dim + r % dim;
}

__global__ void pack(const BlockQ8* w, QkvzTile* tiles, Layout l,
                     int key_heads, int rank, int world) {
    const int t = threadIdx.x, j = blockIdx.y * 8 + t / 32;
    if (j >= l.hidden / 16) return;
    const int g = t % 32 / 4, c = t % 4;
    const int r = 16 * blockIdx.x + g, blocks = l.hidden / 32;
    const BlockQ8& a = w[source_row(r, l, key_heads, rank, world) * blocks + j / 2];
    const BlockQ8& b = w[source_row(r + 8, l, key_heads, rank, world) * blocks + j / 2];
    const int k = j % 2 * 16 + c * 4;
    uint2 bytes;
    auto* codes = reinterpret_cast<int8_t*>(&bytes);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int i = k + e / 4 * 2 + e % 2;
        codes[e] = (e & 2) ? b.codes[i] : a.codes[i];
    }
    auto& tile = tiles[blockIdx.x * blocks + j / 2];
    tile.codes[j % 2][t % 32] = bytes;
    if (c == 0 && j % 2 == 0)
        tile.scales[g] = __halves2half2(a.scale, b.scale);
}

template<class T>
__device__ __forceinline__ uint4 fragment_q8(const QkvzTile* tiles, int j, int lane) {
    const auto& tile = tiles[j / 2];
    uint2 v = tile.codes[j % 2][lane];
    float2 scales = __half22float2(tile.scales[lane / 4]);
    uint4 z;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float val = float(reinterpret_cast<const int8_t*>(&v)[i]);
        reinterpret_cast<T*>(&z)[i] = T(val * ((i & 2) ? scales.y : scales.x));
    }
    return z;
}

template<class T>
__global__ void expand(const QkvzTile* tiles, uint2* w, Layout l) {
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y * 8 + threadIdx.x / 32;
    if (j >= l.hidden / 16) return;
    const uint4 a = fragment_q8<T>(tiles + blockIdx.x * (l.hidden / 32), j, lane);
    const int r = blockIdx.x * 16 + lane / 4;
    const int i = r * (l.hidden / 4) + j * 4 + lane % 4;
    if (r < l.width()) w[i] = make_uint2(a.x, a.z);
    if (r + 8 < l.width()) w[i + 8 * (l.hidden / 4)] = make_uint2(a.y, a.w);
}

template<class T>
__device__ __forceinline__ void mma(float (&d)[4], uint4 a, uint2 b) {
#if __CUDA_ARCH__ >= 800
    if constexpr (std::is_same_v<T, B>) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    }
#elif __CUDA_ARCH__ >= 750
    // Turing consumes the same FP16 fragments in two K=8 steps.
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(b.x));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.z), "r"(a.w), "r"(b.y));
#endif
}

template<class T>
__global__ void project(const uint2* x, const QkvzTile* tiles, const uint2* ba,
                        T* qkv, T* z, T* beta, T* alpha, int rows, Layout l) {
    const int lane = threadIdx.x, warp = threadIdx.y, g = lane / 4, c = lane % 4;
    const int stride = l.hidden / 4, ba_tiles = (2 * l.heads + 15) / 16;
    const int tile = int(blockIdx.x) - ba_tiles;
    const bool dense = tile < 0;
    const int col = (dense ? int(blockIdx.x) : tile) * 16 + g;
    x += (g < rows ? g : 0) * stride;
    float d[4] = {};
    if (dense) {
        // Stage BA cooperatively, then accumulate in K order in one warp.
        constexpr int stages = 16;
        __shared__ uint2 staged[3][stages][32];
        #pragma unroll 1
        for (int base = 0; base < l.hidden / 16; base += stages) {
            #pragma unroll
            for (int j = warp; j < stages; j += 4) {
                const int k = (base + j) * 4 + c;
                staged[0][j][lane] = col < 2 * l.heads && k < stride ? ba[col * stride + k] : uint2{};
                staged[1][j][lane] = col + 8 < 2 * l.heads && k < stride ? ba[(col + 8) * stride + k] : uint2{};
                staged[2][j][lane] = k < stride ? x[k] : uint2{};
            }
            __syncthreads();
            if (warp == 0) {
                #pragma unroll
                for (int j = 0; j < stages; ++j) {
                    const auto u = staged[0][j][lane], v = staged[1][j][lane];
                    mma<T>(d, make_uint4(u.x, v.x, u.y, v.y), staged[2][j][lane]);
                }
            }
            __syncthreads();
        }
        if (warp != 0) return;
    } else {
        tiles += tile * (l.hidden / 32);
        #pragma unroll 4
        for (int j = warp; j < l.hidden / 16; j += 4)
            mma<T>(d, fragment_q8<T>(tiles, j, lane), x[j * 4 + c]);
        __shared__ float4 sm[4][32];
        sm[warp][lane] = make_float4(d[0], d[1], d[2], d[3]);
        __syncthreads();
        if (warp != 0) return;
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            const auto p = sm[i][lane];
            d[0] += p.x; d[1] += p.y; d[2] += p.z; d[3] += p.w;
        }
    }
    const int split = dense ? l.heads : l.width() - l.value;
    const int second = dense ? l.heads : l.value;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = 2 * c + i % 2, channel = col + i / 2 * 8;
        if (r >= rows || channel >= split + second) continue;
        if (channel < split)
            (dense ? beta : qkv)[r * split + channel] = T(d[i]);
        else
            (dense ? alpha : z)[r * second + channel - split] = T(d[i]);
    }
}
} // namespace

extern "C" int gdn_q8_pack(const BlockQ8* w, QkvzTile* tiles, Layout l,
                           int key_heads, int rank, int world, cudaStream_t stream) {
    pack<<<dim3(l.tiles(), (l.hidden + 127) / 128), 256, 0, stream>>>(w, tiles, l, key_heads, rank, world);
    return cudaGetLastError();
}

extern "C" int gdn_q8_expand(const QkvzTile* tiles, uint2* out, Layout l, bool bf16, cudaStream_t stream) {
    const dim3 grid(l.tiles(), (l.hidden + 127) / 128);
    if (bf16) expand<B><<<grid, 256, 0, stream>>>(tiles, out, l);
    else expand<__half><<<grid, 256, 0, stream>>>(tiles, out, l);
    return cudaGetLastError();
}

extern "C" int gdn_q8_project(const uint2* x, const QkvzTile* tiles, const uint2* ba,
                              void* qkv, void* z, void* beta, void* alpha, int rows,
                              Layout l, bool bf16, cudaStream_t stream) {
    const int grid = l.tiles() + (2 * l.heads + 15) / 16;
    if (bf16)
        project<<<grid, dim3(32, 4), 0, stream>>>(x, tiles, ba, (B*)qkv, (B*)z, (B*)beta, (B*)alpha, rows, l);
    else
        project<<<grid, dim3(32, 4), 0, stream>>>(x, tiles, ba, (__half*)qkv, (__half*)z, (__half*)beta, (__half*)alpha, rows, l);
    return cudaGetLastError();
}

// One launch restores every GDN layer after a partial verification.
// Passing the addresses by value avoids a host-to-device pointer upload.
namespace {
struct GdnRestore {
    struct Layer {
        const B* conv;
        const float4* recurrent;
        float* conv_dst;
        float4* recurrent_dst;
    } layers[64];
};

__global__ void restore_gdn(GdnRestore batch) {
    const auto& layer = batch.layers[blockIdx.y];
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < 524288 / 4) {
        layer.recurrent_dst[i] = layer.recurrent[i];
    } else {
        const int j = i - 524288 / 4;
        layer.conv_dst[j] = __bfloat162float(layer.conv[j]);
    }
}
}

extern "C" int gdn_restore_rows(const void* const* ptrs, int count, cudaStream_t stream) {
    if (count <= 0 || count > 64) return cudaErrorInvalidValue;
    GdnRestore batch{};
    for (int i = 0; i < count; ++i) {
        batch.layers[i] = {
            static_cast<const B*>(ptrs[4*i]),
            static_cast<const float4*>(ptrs[4*i+1]),
            static_cast<float*>(const_cast<void*>(ptrs[4*i+2])),
            static_cast<float4*>(const_cast<void*>(ptrs[4*i+3]))
        };
    }
    restore_gdn<<<dim3((524288 / 4 + 24576) / 256, count), 256, 0, stream>>>(batch);
    return cudaGetLastError();
}

// Qwen4 35B QKVZ. Keep the original Q8_0 bytes in MMA fragment order.
// Verification reads them directly. Large prefills expand one layer for GEMM.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
using B = __nv_bfloat16;
struct BlockQ8 {
    __half scale;
    int8_t codes[32];
};
struct QkvzTile {
    uint2 codes[128][32];
    __half2 scales[64][8];
};
static_assert(sizeof(BlockQ8) == 34);
static_assert(sizeof(QkvzTile) == 16 * 64 * sizeof(BlockQ8));

// The checkpoint interleaves V and Z heads by repetition, not key head.
__device__ int source_row(int r) {
    if (r < 4096) return r;
    int h = (r % 4096) / 128;
    return r / 4096 * 4096 + (h % 2 * 16 + h / 2) * 128 + r % 128;
}

__global__ void pack(const BlockQ8* w, QkvzTile* tiles) {
    const int t = threadIdx.x, j = blockIdx.y * 8 + t / 32;
    const int g = t % 32 / 4, c = t % 4;
    const int r = source_row(16 * blockIdx.x + g);
    const BlockQ8& a = w[r * 64 + j / 2];
    const BlockQ8& b = w[(r + 8) * 64 + j / 2];
    const int k = j % 2 * 16 + c * 4;
    uint2 bytes;
    auto* codes = reinterpret_cast<int8_t*>(&bytes);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int i = k + e / 4 * 2 + e % 2;
        codes[e] = (e & 2) ? b.codes[i] : a.codes[i];
    }
    tiles[blockIdx.x].codes[j][t % 32] = bytes;
    if (c == 0 && j % 2 == 0)
        tiles[blockIdx.x].scales[j / 2][g] = __halves2half2(a.scale, b.scale);
}

__device__ __forceinline__ uint4 fragment_q8(const QkvzTile& tile, int j, int lane) {
    uint2 v = tile.codes[j][lane];
    float2 scales = __half22float2(tile.scales[j / 2][lane / 4]);
    uint4 z;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float val = float(reinterpret_cast<const int8_t*>(&v)[i]);
        reinterpret_cast<B*>(&z)[i] = __float2bfloat16(val * ((i & 2) ? scales.y : scales.x));
    }
    return z;
}

__global__ void expand(const QkvzTile* tiles, uint2* w) {
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y * 8 + threadIdx.x / 32;
    const uint4 a = fragment_q8(tiles[blockIdx.x], j, lane);
    const int i = (blockIdx.x * 16 + lane / 4) * 512 + j * 4 + lane % 4;
    w[i] = make_uint2(a.x, a.z);
    w[i + 8 * 512] = make_uint2(a.y, a.w);
}

// Four additional tiles handle the dense beta/alpha projection. They
// use one warp each to preserve the serial tensor-core accumulation order.
__global__ void project(const uint2* x, const QkvzTile* tiles, const uint2* ba,
                        B* qkv, B* z, B* beta, B* alpha, int rows) {
#if __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x, warp = threadIdx.y, g = lane / 4, c = lane % 4;
    // Pad the last batch to eight rows in registers.
    x += (g < rows ? g : 0) * 512;
    float d[4] = {};
    if (blockIdx.x < 4) {
        // Share the loads across all four warps, then accumulate in K order.
        constexpr int stages = 16;
        __shared__ uint2 staged[3][stages][32];
        ba += (blockIdx.x * 16 + g) * 512;
        #pragma unroll 1
        for (int base = 0; base < 128; base += stages) {
            #pragma unroll
            for (int j = warp; j < stages; j += 4) {
                const int k = (base + j) * 4 + c;
                staged[0][j][lane] = ba[k];
                staged[1][j][lane] = ba[k + 8 * 512];
                staged[2][j][lane] = x[k];
            }
            __syncthreads();
            if (warp == 0) {
                #pragma unroll
                for (int j = 0; j < stages; ++j) {
                    const auto u = staged[0][j][lane], v = staged[1][j][lane];
                    const auto a = make_uint4(u.x, v.x, u.y, v.y);
                    const auto b = staged[2][j][lane];
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
                }
            }
            __syncthreads();
        }
        if (warp != 0) return;
    } else {
        #pragma unroll 4
        for (int j = warp; j < 128; j += 4) {
            const auto a = fragment_q8(tiles[blockIdx.x - 4], j, lane);
            uint2 b = x[j * 4 + c];
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
        }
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
    int tile = blockIdx.x;
    B* out;
    int stride;
    if (tile < 4) {
        out = tile < 2 ? beta : alpha;
        stride = 32;
        tile %= 2;
    } else if (tile < 516) {
        out = qkv;
        stride = 8192;
        tile -= 4;
    } else {
        out = z;
        stride = 4096;
        tile -= 516;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = 2 * c + i % 2;
        if (r < rows) out[r * stride + tile * 16 + g + i / 2 * 8] = __float2bfloat16(d[i]);
    }
#endif
}
} // namespace

extern "C" int gdn_q8_pack(const BlockQ8* w, QkvzTile* tiles, cudaStream_t stream) {
    pack<<<dim3(768, 16), 256, 0, stream>>>(w, tiles);
    return cudaGetLastError();
}

extern "C" int gdn_q8_expand(const QkvzTile* tiles, uint2* out, cudaStream_t stream) {
    expand<<<dim3(768, 16), 256, 0, stream>>>(tiles, out);
    return cudaGetLastError();
}

extern "C" int gdn_q8_project(const uint2* x, const QkvzTile* tiles, const uint2* ba,
                              B* qkv, B* z, B* beta, B* alpha, int rows, cudaStream_t stream) {
    project<<<772, dim3(32, 4), 0, stream>>>(x, tiles, ba, qkv, z, beta, alpha, rows);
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

// Direct GGUF inference. The packed matrix never leaves its source format.
// Block layouts and scale conventions follow ggml-common.h / ggml-quants.c.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <math.h>
#include <stdint.h>

namespace {
using uchar = unsigned char;
using uint = unsigned int;
__device__ __constant__ float levels[16] = {0,1,2,3,4,6,8,12,-0.f,-1,-2,-3,-4,-6,-8,-12};
__device__ __constant__ uchar powers[5] = {1,3,9,27,81};

__device__ __forceinline__ float scale(const uchar *b) {
    return __half2float(__ushort_as_half(b[0] | (unsigned(b[1])<<8)));
}
__device__ __forceinline__ float e4m3(uchar x) {
    uint e = (x >> 3) & 15;
    return e ? (8 + (x & 7)) * __uint_as_float((e+117)<<23) : (x & 7) / 512.f;
}

template<int Format> __device__ __forceinline__ float value(const uchar *b, uint i) {
    if (Format == 41) return (b[2+i/8] >> (i%8) & 1) ? scale(b) : -scale(b);
    if (Format == 42) return scale(b) * (int(b[2+i/4] >> (2*(i%4)) & 3)-1);
    if (Format == 35) return scale(b+64) * (int(b[i/128*32+i%32] >> (2*(i/32%4)) & 3)-1);
    if (Format == 34 || Format == 143) {
        const uint group = Format == 34 ? 32 : 16;
        uint base = 0, stride = group;
        if (i >= 15*group/2) {
            i -= 15*group/2;
            base = 3*group/2;
            stride = group/8;
        } else if (i >= 5*group) {
            i -= 5*group;
            base = group;
            stride = group/2;
        }
        uchar code = b[base+i%stride] * powers[i/stride];
        return scale(b+(Format==34 ? 52 : 26)) * (int((code*3)>>8)-1);
    }
    if (Format == 39) {
        uint e = b[0];
        float d = __uint_as_float(e < 2 ? (0x00200000u << e) : ((e-1)<<23));
        return d * levels[b[1+i%16] >> (4*(i/16)) & 15];
    }
    if (Format == 40) {
        uchar e = b[i/16];
        float d = (e & 127) == 127 ? 0.f : 0.5f*e4m3(e);
        return d * levels[b[4+i/16*8+i%8] >> (4*(i/8%2)) & 15];
    }
    uchar x = b[i];
    return (x&127)==127 ? NAN : (x>=128 ? -e4m3(x) : e4m3(x));
}


template<int F, int K, int B>
__device__ __forceinline__ float load(const uchar *w, size_t i) {
    return value<F>(w + i/K*B, i%K);
}

// One warp per output. A lane owns a byte of Q2_0 or four adjacent
// values of another format. Unsorted indexed MoE uses a null order.
template<int F, int K, int B>
__global__ void mv(const uchar *w, const float *x, float *out,
                   const uint *order, const uint *ids, const float *gains,
                   uint k, uint n, uint m, uint count, uint repeat) {
    uint lane = threadIdx.x % 32;
    uint col = blockIdx.x*4 + threadIdx.x/32;
    if (col >= n) return;
    for (uint r=blockIdx.y; r<m; r+=gridDim.y) {
        uint token = order ? order[r] : r;
        uint expert = ids ? ids[r] : 0;
        if (token >= m || expert >= count) continue;
        const float *a = x + size_t(token/repeat)*k;
        const uchar *row = w + (size_t(expert)*n+col)*(k/K)*B;
        float acc = 0;
        for (uint j=lane*4; j<k; j+=128) {
            #pragma unroll
            for (int l=0; l<4; ++l)
                if (j+l<k) acc = fmaf(a[j+l], load<F,K,B>(row,j+l),acc);
        }
        #pragma unroll
        for (int delta=16; delta; delta/=2)
            acc += __shfl_down_sync(0xffffffffu,acc,delta);
        if (!lane) out[size_t(token)*n+col] = gains ? gains[token]*acc : acc;
    }
}

// 32x32 output tiles. Decode a 32x32 weight tile once into shared
// memory and reuse it across the prompt. Pad shared strides for columns.
template<int F, int K, int B>
__global__ void mm(const uchar *w, const float *x, float *out, uint k, uint n, uint m) {
    __shared__ float a[32][33], b[32][33];
    const uint tid=threadIdx.x, lane=tid%32;
    const uint ci=tid%16, ri=tid/16;
    const uint col=blockIdx.x*32;
    for (uint row=blockIdx.y*32; row<m; row+=gridDim.y*32) {
        float sum[2][2] = {};
        for (uint start=0; start<k; start+=32) {
            const uint j=start+lane;
            #pragma unroll
            for (uint l=tid/32; l<32; l+=8) {
                a[l][lane] = row+l<m && j<k ? x[size_t(row+l)*k+j] : 0.f;
                b[l][lane] = col+l<n && j<k ? load<F,K,B>(w,size_t(col+l)*k+j) : 0.f;
            }
            __syncthreads();
            #pragma unroll
            for (uint l=0; l<32; ++l) {
                #pragma unroll
                for (int i=0; i<2; ++i) {
                    #pragma unroll
                    for (int h=0; h<2; ++h)
                        sum[i][h] = fmaf(a[ri+i*16][l],b[ci+h*16][l],sum[i][h]);
                }
            }
            __syncthreads();
        }
        for (int i=0; i<2; ++i)
            for (int h=0; h<2; ++h)
                if (row+ri+i*16<m && col+ci+h*16<n)
                    out[size_t(row+ri+i*16)*n+col+ci+h*16]=sum[i][h];
    }
}

template<int F, int K, int B>
__global__ void gather(const uchar *w, const uint *ids, float *out, uint width, uint rows, uint count) {
    for (uint token=blockIdx.x; token<count; token+=gridDim.x) {
        uint row=min(ids[token],rows-1);
        for (uint i=threadIdx.x; i<width; i+=blockDim.x)
            out[size_t(token)*width+i]=load<F,K,B>(w,size_t(row)*width+i);
    }
}

template<int F, int K, int B>
int launch(const uchar *w, const float *x, float *out, const uint *order, const uint *ids,
           const float *gains, uint k, uint n, uint m, uint count, uint repeat, cudaStream_t stream) {
    if (!x) {
        gather<F,K,B><<<std::min<uint>(m,65535u),256,0,stream>>>(w,ids,out,k,n,m);
    } else if (m>=8 && !ids) {
        dim3 grid((n+31)/32,std::min<uint>((m+31)/32,65535u));
        mm<F,K,B><<<grid,256,0,stream>>>(w,x,out,k,n,m);
    } else {
        dim3 grid((n+3)/4,std::min<uint>(m,65535u));
        mv<F,K,B><<<grid,128,0,stream>>>(w,x,out,order,ids,gains,k,n,m,count,repeat);
    }
    return cudaGetLastError();
}
// DeepSeek keeps each token's activations, expert IDs, and outputs in a
// strided Work arena. A sorted prefill route contains the original flattened
// token/route number; the ID array then contains its physical cache slot.
// Preserve the original route order and never treat a missing slot as expert 0.
template<int F, int K, int B>
__global__ void strided_experts(const uchar *w, const float *x, float *out,
        const uint *ids, const uint *source, uint k, uint n, uint routes,
        size_t stride, bool broadcast) {
    const uint lane = threadIdx.x % 32;
    const uint col = blockIdx.x * 4 + threadIdx.x / 32;
    if (col >= n) return;
    const uint r = blockIdx.y;
    const uint id = source ? source[r] : blockIdx.z * routes + r;
    const uint token = id / routes, route = id % routes;
    const uint expert = source ? ids[r] :
        reinterpret_cast<const uint *>(reinterpret_cast<const uchar *>(ids) + size_t(token) * stride)[route];
    float *dst = reinterpret_cast<float *>(reinterpret_cast<uchar *>(out) + size_t(token) * stride)
        + size_t(route) * n + col;
    if (expert == ~0u) {
        if (!lane) *dst = 0.f;
        return;
    }
    const float *a = reinterpret_cast<const float *>(reinterpret_cast<const uchar *>(x) + size_t(token) * stride)
        + (broadcast ? 0 : size_t(route) * k);
    const uchar *row = w + (size_t(expert) * n + col) * (k / K) * B;
    float acc = 0.f;
    for (uint j = lane * 4; j < k; j += 128) {
        #pragma unroll
        for (int l = 0; l < 4; ++l)
            if (j + l < k) acc = fmaf(a[j+l], load<F,K,B>(row,j+l),acc);
    }
    #pragma unroll
    for (int delta = 16; delta; delta /= 2)
        acc += __shfl_down_sync(0xffffffffu, acc, delta);
    if (!lane) *dst = acc;
}

// Busy prompt experts use the existing FP16 cuBLAS workspace. Expand only
// the selected expert, never the checkpoint bank, and keep the slot on device.
template<int F, int K, int B>
__global__ void unpack_expert(const uchar *w, const uint *slot, half *out, size_t elements) {
    const uchar *base = w + size_t(*slot) * (elements / K) * B;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elements;
         i += size_t(gridDim.x) * blockDim.x)
        out[i] = __float2half_rn(load<F,K,B>(base, i));
}
} // namespace

// A single dispatch table keeps the contiguous and DeepSeek packed layouts
// synchronized. F8_E4M3 is stored as individual bytes in GGUF.
#define GGUF_EXTENDED_FORMATS(X) \
    X(34,256,54); X(35,256,66); X(39,32,17); X(40,64,36); \
    X(41,128,18); X(42,64,18); X(43,1,1); X(143,128,28)

extern "C" int gguf_extended_cuda(int format, const uchar *w, const float *x, float *out,
        const uint *order, const uint *ids, const float *gains, uint k, uint n, uint m,
        uint count, uint repeat, int64_t stream_) {
    if (!w || !out || !k || !m || !n || !repeat || (!x && !ids)) return cudaErrorInvalidValue;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
    switch (format) {
#define RUN(F,K,B) case F: return launch<F,K,B>(w,x,out,order,ids,gains,k,n,m,count,repeat,stream)
        GGUF_EXTENDED_FORMATS(RUN);
#undef RUN
        default: return cudaErrorInvalidValue;
    }
}


// The strided function is graph-capturable and uses no allocations or host
// reads. The caller has already validated the expert bank's format and width.
extern "C" int gguf_extended_strided_experts_cuda(int format, const uchar *w,
        const float *x, float *out, const uint *ids, const uint *source,
        uint k, uint n, uint routes, uint count, uint positions, size_t stride,
        bool broadcast, int64_t stream_) {
    if (!w || !x || !out || !ids || !k || !n || !routes || !count || !positions ||
        (source && positions != 1) || (!source && count != routes))
        return cudaErrorInvalidValue;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
    dim3 grid((n + 3) / 4, count, positions);
    switch (format) {
#define RUN(F,K,B) case F: \
        if (k % K) return cudaErrorInvalidValue; \
        strided_experts<F,K,B><<<grid,128,0,stream>>>(w,x,out,ids,source,k,n,routes,stride,broadcast); \
        break
        GGUF_EXTENDED_FORMATS(RUN);
#undef RUN
        default: return cudaErrorInvalidValue;
    }
    // DeepSeek's enclosing launches report CUDA errors. Do not clear them.
    return cudaPeekAtLastError();
}

extern "C" int gguf_extended_unpack_expert_cuda(int format, const uchar *w,
        const uint *slot, void *out, size_t elements, int64_t stream_) {
    if (!w || !slot || !out || !elements) return cudaErrorInvalidValue;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_);
    const uint blocks = static_cast<uint>(std::min<size_t>((elements - 1) / 256 + 1, 65535));
    switch (format) {
#define RUN(F,K,B) case F: \
        if (elements % K) return cudaErrorInvalidValue; \
        unpack_expert<F,K,B><<<blocks,256,0,stream>>>(w,slot,static_cast<half *>(out),elements); \
        break
        GGUF_EXTENDED_FORMATS(RUN);
#undef RUN
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
#undef GGUF_EXTENDED_FORMATS

// Single-vector projections with BF16 storage and FP32 logits. One warp
// streams a matrix row, widening the inputs in registers before multiplication.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
__global__ void matvec(const __nv_bfloat16 *x, const __nv_bfloat16 *w, float *y,
                       int rows, int width) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    w += (size_t)row * width;
    x += (size_t)blockIdx.y * width;
    float sum = 0.f;
    for (int i = 8 * lane; i < width; i += 256) {
        const uint4 a = *reinterpret_cast<const uint4 *>(x + i);
        const uint4 b = *reinterpret_cast<const uint4 *>(w + i);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum = fmaf(__bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(&a)[j]),
                       __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(&b)[j]), sum);
        }
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!lane) y[(size_t)blockIdx.y * rows + row] = sum;
}
} // namespace

extern "C" int bf16_matvec_f32(const void *x, const void *w, float *y, int batch,
                                int rows, int width, int64_t stream) {
    matvec<<<dim3((rows + 3) / 4, batch), 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16 *)x, (const __nv_bfloat16 *)w, y, rows, width);
    return cudaGetLastError();
}

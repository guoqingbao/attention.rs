// DeepSeek-V4 QAT: FP8 E4M3+UE8M0 act-quant on non-RoPE (nope) head dims.
// Matches official tilelang act_quant(inplace=True, scale_fmt=ue8m0, block=64).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

extern "C" int ds_copy_device_bytes(
    const void *src,
    void *dst,
    size_t bytes,
    size_t dst_byte_offset,
    int64_t stream_i64) {
  if (src == nullptr || dst == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (bytes == 0) return static_cast<int>(cudaSuccess);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_i64);
  return static_cast<int>(cudaMemcpyAsync(
      static_cast<unsigned char *>(dst) + dst_byte_offset,
      src,
      bytes,
      cudaMemcpyDeviceToDevice,
      stream));
}

static __device__ __forceinline__ float e8m0_to_float(unsigned char value) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  __nv_bfloat16_raw raw = __nv_cvt_e8m0_to_bf16raw(value);
  __nv_bfloat16 bf16_value(raw);
  return __bfloat162float(bf16_value);
#else
  // UE8M0 is an exponent-only format. CUDA's E8M0 intrinsics are not
  // declared by older toolkits for SM70/75/80, but the representation is
  // simple enough to decode without an architecture-specific instruction.
  // Zero and 0xff are the UE8M0 minimum/subnormal and NaN encodings.
  unsigned int bits = (value == 0)
                          ? 0x00400000u       // 2^-127
                          : (value == 0xff) ? 0x7fc00000u  // canonical NaN
                                             : (static_cast<unsigned int>(value) << 23);
  return __uint_as_float(bits);
#endif
}

static __device__ __forceinline__ unsigned char float_to_e8m0(float value) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  return __nv_cvt_float_to_e8m0(value, __NV_SATFINITE, cudaRoundPosInf);
#else
  // Match cudaRoundPosInf + __NV_SATFINITE: round the absolute value up to
  // the next power of two and clamp finite overflow to the largest encoding.
  unsigned int bits = __float_as_uint(value) & 0x7fffffffu;
  if (bits > 0x7f800000u) return 0xff;  // NaN
  if (bits == 0) return 0;              // zero maps to the minimum encoding
  if (bits >= 0x7f800000u) return 0xfe; // +Inf/finite overflow -> max finite

  unsigned int exponent = (bits >> 23) & 0xffu;
  unsigned int mantissa = bits & 0x007fffffu;
  if (exponent == 0) {
    // 0x00400000 is the float encoding of 2^-127, the smallest UE8M0
    // value. Values below it round up to that same encoding.
    return bits <= 0x00400000u ? 0 : 1;
  }
  if (mantissa != 0) ++exponent;
  return static_cast<unsigned char>(exponent >= 0xffu ? 0xfeu : exponent);
#endif
}

static __device__ __forceinline__ float fp8_e4m3_to_float(unsigned char value) {
  __half_raw raw = __nv_cvt_fp8_to_halfraw(value, __NV_E4M3);
  return __half2float(__half(raw));
}

static __device__ __forceinline__ unsigned char float_to_fp8_e4m3(float value) {
  return __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
}

__global__ void ds_fp8_act_quant_nope_bf16_kernel(
    const __nv_bfloat16 *__restrict__ input,
    __nv_bfloat16 *__restrict__ output,
    int seq_len,
    int local_heads,
    int head_dim,
    int rotary_dim,
    int block_size) {
  int token = blockIdx.x;
  int head = blockIdx.y;
  int group = blockIdx.z;
  int tid = threadIdx.x;
  int nope_dim = head_dim - rotary_dim;
  if (token >= seq_len || head >= local_heads || group * block_size >= nope_dim) return;

  int start = group * block_size;
  int end = min(start + block_size, nope_dim);
  int base = token * local_heads * head_dim + head * head_dim;

  extern __shared__ float scratch[];
  float amax = 0.0f;
  for (int dim = start + tid; dim < end; dim += blockDim.x) {
    amax = fmaxf(amax, fabsf(__bfloat162float(input[base + dim])));
  }
  scratch[tid] = amax;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
    }
    __syncthreads();
  }

  float scale_float = fmaxf(scratch[0], 1.0e-4f) * (1.0f / 448.0f);
  unsigned char scale_e8m0 = float_to_e8m0(scale_float);
  float scale = e8m0_to_float(scale_e8m0);
  for (int dim = start + tid; dim < end; dim += blockDim.x) {
    float value = __bfloat162float(input[base + dim]);
    // Guard zero / denormal UE8M0 scales — value/0 → Inf → NaN after *scale.
    float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    float clamped = fminf(fmaxf(value * inv_scale, -448.0f), 448.0f);
    // Match official tilelang act_quant inplace: Cast(FP8_E4M3) then dequant * scale.
    float quantized = (scale > 0.0f)
                          ? fp8_e4m3_to_float(float_to_fp8_e4m3(clamped)) * scale
                          : 0.0f;
    output[base + dim] = __float2bfloat16(quantized);
  }
}

extern "C" int ds_fp8_act_quant_nope_bf16(
    const void *input,
    void *output,
    int seq_len,
    int local_heads,
    int head_dim,
    int rotary_dim,
    int block_size,
    int64_t stream_i64) {
  if (input == nullptr || output == nullptr || seq_len <= 0 || local_heads <= 0 || head_dim <= 0 ||
      rotary_dim < 0 || rotary_dim >= head_dim || block_size <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  int nope_dim = head_dim - rotary_dim;
  if (nope_dim % block_size != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_i64);
  constexpr int threads = 128;
  dim3 grid(seq_len, local_heads, nope_dim / block_size);
  size_t shared_bytes = threads * sizeof(float);
  ds_fp8_act_quant_nope_bf16_kernel<<<grid, threads, shared_bytes, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(input),
      reinterpret_cast<__nv_bfloat16 *>(output),
      seq_len,
      local_heads,
      head_dim,
      rotary_dim,
      block_size);
  return static_cast<int>(cudaGetLastError());
}

__global__ void ds_write_kv_row_from_pos_kernel(
    __nv_bfloat16 *__restrict__ cache,
    const __nv_bfloat16 *__restrict__ token,
    const int64_t *__restrict__ positions,
    int window_size,
    int head_dim) {
  int dim = blockIdx.x * blockDim.x + threadIdx.x;
  if (dim >= head_dim) return;
  int start_pos = static_cast<int>(positions[0]);
  int slot = start_pos % window_size;
  cache[slot * head_dim + dim] = token[dim];
}

__global__ void ds_write_compressed_row_from_pos_kernel(
    __nv_bfloat16 *__restrict__ cache,
    const __nv_bfloat16 *__restrict__ row,
    const int64_t *__restrict__ positions,
    int window_size,
    int head_dim,
    int ratio) {
  int start_pos = static_cast<int>(positions[0]);
  if (((start_pos + 1) % ratio) != 0) return;
  int row_idx = start_pos / ratio;
  int dim = blockIdx.x * blockDim.x + threadIdx.x;
  if (dim >= head_dim) return;
  cache[(window_size + row_idx) * head_dim + dim] = row[dim];
}

__global__ void ds_write_indexer_row_from_pos_kernel(
    __nv_bfloat16 *__restrict__ cache,
    const __nv_bfloat16 *__restrict__ row,
    const int64_t *__restrict__ positions,
    int head_dim,
    int ratio) {
  int start_pos = static_cast<int>(positions[0]);
  if (((start_pos + 1) % ratio) != 0) return;
  int row_idx = start_pos / ratio;
  int dim = blockIdx.x * blockDim.x + threadIdx.x;
  if (dim >= head_dim) return;
  cache[row_idx * head_dim + dim] = row[dim];
}

extern "C" int ds_write_kv_row_from_pos(
    void *cache,
    const void *token,
    const void *positions,
    int window_size,
    int head_dim,
    int64_t stream_i64) {
  if (cache == nullptr || token == nullptr || positions == nullptr ||
      window_size <= 0 || head_dim <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_i64);
  constexpr int threads = 256;
  int blocks = (head_dim + threads - 1) / threads;
  ds_write_kv_row_from_pos_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 *>(cache),
      reinterpret_cast<const __nv_bfloat16 *>(token),
      reinterpret_cast<const int64_t *>(positions),
      window_size, head_dim);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_write_compressed_row_from_pos(
    void *cache,
    const void *row,
    const void *positions,
    int window_size,
    int head_dim,
    int ratio,
    int64_t stream_i64) {
  if (cache == nullptr || row == nullptr || positions == nullptr ||
      window_size <= 0 || head_dim <= 0 || ratio <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_i64);
  constexpr int threads = 256;
  int blocks = (head_dim + threads - 1) / threads;
  ds_write_compressed_row_from_pos_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 *>(cache),
      reinterpret_cast<const __nv_bfloat16 *>(row),
      reinterpret_cast<const int64_t *>(positions),
      window_size, head_dim, ratio);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int ds_write_indexer_row_from_pos(
    void *cache,
    const void *row,
    const void *positions,
    int head_dim,
    int ratio,
    int64_t stream_i64) {
  if (cache == nullptr || row == nullptr || positions == nullptr ||
      head_dim <= 0 || ratio <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_i64);
  constexpr int threads = 256;
  int blocks = (head_dim + threads - 1) / threads;
  ds_write_indexer_row_from_pos_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 *>(cache),
      reinterpret_cast<const __nv_bfloat16 *>(row),
      reinterpret_cast<const int64_t *>(positions),
      head_dim, ratio);
  return static_cast<int>(cudaGetLastError());
}

// One warp owns a 128-element W2 activation scale. The route weight
// belongs inside the BF16 rounding boundary, before dynamic FP8 quantization.
__global__ void ds_routed_swiglu_kernel(
    const __nv_bfloat16* gate_up, const float* routes, __nv_bfloat16* output,
    int groups_per_row, float limit) {
  int group = blockIdx.x;
  int row = group / groups_per_row;
  int col = (group % groups_per_row) * 128 + threadIdx.x;
  int width = groups_per_row * 128;
  const auto* gate = gate_up + row * 2 * width + col;
  float values[4];
  float amax = 1.e-4f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float g = fminf(__bfloat162float(gate[32 * i]), limit);
    float u = fminf(fmaxf(__bfloat162float(gate[width + 32 * i]), -limit), limit);
    float weighted = (g / (1.f + expf(-g))) * u * routes[row];
    values[i] = __bfloat162float(__float2bfloat16(weighted));
    amax = fmaxf(amax, fabsf(values[i]));
  }
  #pragma unroll
  for (int delta = 16; delta; delta >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta));
  float scale = e8m0_to_float(float_to_e8m0(amax * (1.f / 448.f)));
  float inv = scale > 0.f ? 1.f / scale : 0.f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float x = fminf(fmaxf(values[i] * inv, -448.f), 448.f);
    float y = scale > 0.f ? fp8_e4m3_to_float(float_to_fp8_e4m3(x)) * scale : 0.f;
    output[row * width + col + i * 32] = __float2bfloat16(y);
  }
}

extern "C" int ds_routed_swiglu(const __nv_bfloat16* gate_up, const float* routes,
    __nv_bfloat16* output, int rows, int width, float limit, cudaStream_t stream) {
  ds_routed_swiglu_kernel<<<rows * (width / 128), 32, 0, stream>>>(
      gate_up, routes, output, width / 128, limit);
  return cudaGetLastError();
}

// Shared experts leave activation quantization to the down projection.
__global__ void ds_clipped_swiglu_kernel(const __nv_bfloat16 *gate,
    const __nv_bfloat16 *up, __nv_bfloat16 *out, int count, float limit) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    float g = fminf(__bfloat162float(gate[i]), limit);
    float u = fminf(fmaxf(__bfloat162float(up[i]), -limit), limit);
    out[i] = __float2bfloat16((g / (1.f + expf(-g))) * u);
  }
}

extern "C" int ds_clipped_swiglu(const __nv_bfloat16 *gate,
    const __nv_bfloat16 *up, __nv_bfloat16 *out, int count, float limit, cudaStream_t stream) {
  ds_clipped_swiglu_kernel<<<(count + 127u) / 128, 128, 0, stream>>>(gate, up, out, count, limit);
  return cudaGetLastError();
}

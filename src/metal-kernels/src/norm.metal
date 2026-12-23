#include "metal_dtype.metal"
#include <metal_stdlib>

using namespace metal;

template <typename T>
inline float norm_to_float(T value) {
    return static_cast<float>(value);
}

template <>
inline float norm_to_float<float>(float value) {
    return value;
}

template <typename T, bool ADD, bool CANDLE>
kernel void add_rms_norm_kernel(
    const device T* x [[buffer(0)]],
    const device T* residual [[buffer(1)]],
    const device float* weight [[buffer(2)]],
    device T* output [[buffer(3)]],
    device T* sum_output [[buffer(4)]],
    constant int& rows [[buffer(5)]],
    constant int& dim [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 threads3 [[threads_per_threadgroup]],
    uint3 row3 [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    const uint row = row3.x;
    if (row >= static_cast<uint>(rows)) {
        return;
    }
    const uint threads = threads3.x;
    threadgroup float partial[CANDLE ? 1024 : 256];
    const uint base = row * static_cast<uint>(dim);
    float sumsq = 0.0f;
    for (uint i = tid; i < static_cast<uint>(dim); i += threads) {
        T sum = x[base + i];
        if (ADD) {
            sum = T(norm_to_float(sum) + norm_to_float(residual[base + i]));
            sum_output[base + i] = sum;
        }
        const float value = norm_to_float(sum);
        sumsq += value * value;
    }
    partial[tid] = sumsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Candle uses up to 1024 threads. Preserve its descending-stride
    // reduction tree, including the last five levels within a SIMD group.
    if (CANDLE) {
        for (uint stride = threads / 2; stride >= 32; stride >>= 1) {
            if (tid < stride) partial[tid] += partial[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < 32) {
            float total = partial[tid];
            for (uint stride = 16; stride > 0; stride >>= 1) {
                total += simd_shuffle_xor(total, stride);
            }
            if (tid == 0) partial[0] = total;
        }
    } else if (tid < 32) {
        float sums[8];
        for (uint i = 0; i < 8; ++i) sums[i] = partial[32 * i + tid];
        for (uint stride = 4; stride > 0; stride >>= 1) {
            for (uint i = 0; i < stride; ++i) sums[i] += sums[i + stride];
        }
        float total = sums[0];
        for (uint stride = 16; stride > 0; stride >>= 1) {
            total += simd_shuffle_xor(total, stride);
        }
        if (tid == 0) partial[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float variance = partial[0] / static_cast<float>(dim) + eps;
    const float scale = CANDLE ? 1.0f / sqrt(variance) : rsqrt(variance);
    for (uint i = tid; i < static_cast<uint>(dim); i += threads) {
        output[base + i] = T(norm_to_float(ADD ? sum_output[base + i] : x[base + i]) * scale * weight[i]);
    }
}

#define INSTANTIATE_NORM(type, name, prefix, add, candle) \
    template [[host_name(prefix #name)]] [[kernel]] \
    void add_rms_norm_kernel<type, add, candle>( \
        const device type* x [[buffer(0)]], \
        const device type* residual [[buffer(1)]], \
        const device float* weight [[buffer(2)]], \
        device type* output [[buffer(3)]], \
        device type* sum_output [[buffer(4)]], \
        constant int& rows [[buffer(5)]], \
        constant int& dim [[buffer(6)]], \
        constant float& eps [[buffer(7)]], \
        uint3 tid3 [[thread_position_in_threadgroup]], \
        uint3 threads3 [[threads_per_threadgroup]], \
        uint3 row3 [[threadgroup_position_in_grid]]);

#define INSTANTIATE_MIXED_NORM(type, name) \
    INSTANTIATE_NORM(type, name, "attention_add_rms_norm_", true, false) \
    INSTANTIATE_NORM(type, name, "candle_add_rms_norm_", true, true) \
    INSTANTIATE_NORM(type, name, "candle_rms_norm_", false, true)

INSTANTIATE_NORM(float, float, "attention_add_rms_norm_", true, false)
INSTANTIATE_MIXED_NORM(half, half)
#if defined(__HAVE_BFLOAT__)
INSTANTIATE_MIXED_NORM(bfloat, bfloat16_t)
#endif

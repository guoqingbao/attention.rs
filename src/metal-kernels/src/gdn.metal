#include "metal_dtype.metal"
#include <metal_stdlib>

using namespace metal;

static constant uint GDN_THREADS = 256;
static constant uint GDN_REC_THREADS = 32;

template <typename T>
inline float gdn_to_float(T x) {
    return static_cast<float>(x);
}

template <>
inline float gdn_to_float<float>(float x) {
    return x;
}

template <typename T>
inline T gdn_from_float(float x) {
    return static_cast<T>(x);
}

template <>
inline float gdn_from_float<float>(float x) {
    return x;
}

inline float gdn_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float gdn_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float gdn_softplus(float x) {
    return x <= 20.0f ? log(1.0f + exp(x)) : x;
}

template <typename T, uint KERNEL_SIZE>
kernel void causal_conv1d_fwd_varlen_kernel(
    const device T* x [[buffer(0)]],
    const device T* weight [[buffer(1)]],
    const device T* bias [[buffer(2)]],
    device float* conv_state [[buffer(3)]],
    device T* out [[buffer(4)]],
    device T* state_snapshots [[buffer(5)]],
    const device uint* cu_seqlens [[buffer(6)]],
    constant int& batch_size [[buffer(7)]],
    constant int& d_conv [[buffer(8)]],
    constant bool& activation_silu [[buffer(9)]],
    constant bool& has_bias [[buffer(10)]],
    constant uint& tokens [[buffer(11)]],
    constant uint& capacity [[buffer(12)]],
    constant bool& has_snapshots [[buffer(13)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint channel_idx = gid.x;
    const uint seq_idx = gid.y;
    if (seq_idx >= static_cast<uint>(batch_size) || channel_idx >= static_cast<uint>(d_conv)) {
        return;
    }

    // Verification passes one i64 slot in place of the packed u32 offsets.
    const bool verify = capacity > 0;
    const int64_t state_idx = verify ? *reinterpret_cast<const device int64_t*>(cu_seqlens) : int64_t(seq_idx);
    if (verify && (state_idx < 0 || state_idx >= int64_t(capacity))) return;
    const uint start = verify ? 0 : cu_seqlens[seq_idx];
    const uint end = verify ? tokens : cu_seqlens[seq_idx + 1];
    const uint seq_len = end - start;
    const device T* w_ptr = weight + channel_idx * KERNEL_SIZE;
    device float* state_ptr = conv_state + (uint(state_idx) * d_conv + channel_idx) * (KERNEL_SIZE - 1);

    float history[KERNEL_SIZE];
    for (uint i = 0; i < KERNEL_SIZE; ++i) {
        history[i] = 0.0f;
    }
    for (uint i = 0; i + 1 < KERNEL_SIZE; ++i) {
        history[i] = state_ptr[i];
    }

    float w_reg[KERNEL_SIZE];
    for (uint i = 0; i < KERNEL_SIZE; ++i) {
        w_reg[i] = gdn_to_float(w_ptr[i]);
    }
    const float bias_val = has_bias ? gdn_to_float(bias[channel_idx]) : 0.0f;

    for (uint t = 0; t < seq_len; ++t) {
        const float x_t = gdn_to_float(x[(start + t) * d_conv + channel_idx]);
        float sum = x_t * w_reg[KERNEL_SIZE - 1];
        for (uint i = 0; i + 1 < KERNEL_SIZE; ++i) {
            sum += history[i] * w_reg[i];
        }
        if (has_bias) {
            sum += bias_val;
        }
        if (activation_silu) {
            sum = gdn_silu(sum);
        }
        out[(start + t) * d_conv + channel_idx] = gdn_from_float<T>(sum);

        if (KERNEL_SIZE > 1) {
            for (uint i = 0; i + 2 < KERNEL_SIZE; ++i) {
                history[i] = history[i + 1];
            }
            history[KERNEL_SIZE - 2] = x_t;
        }

        if (has_snapshots) {
            device T* snapshot_ptr = state_snapshots +
                ((start + t) * d_conv + channel_idx) * (KERNEL_SIZE - 1);
            for (uint i = 0; i + 1 < KERNEL_SIZE; ++i) {
                snapshot_ptr[i] = gdn_from_float<T>(history[i]);
            }
        }
    }

    for (uint i = 0; i + 1 < KERNEL_SIZE; ++i) {
        state_ptr[i] = history[i];
    }
}

template <typename T, uint KERNEL_SIZE>
kernel void causal_conv1d_update_kernel(
    const device T* x [[buffer(0)]],
    const device T* weight [[buffer(1)]],
    const device T* bias [[buffer(2)]],
    device float* conv_state [[buffer(3)]],
    device T* out [[buffer(4)]],
    constant int& batch_size [[buffer(5)]],
    constant int& d_conv [[buffer(6)]],
    constant bool& activation_silu [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint channel_idx = gid.x;
    const uint batch_idx = gid.y;
    if (batch_idx >= static_cast<uint>(batch_size) || channel_idx >= static_cast<uint>(d_conv)) {
        return;
    }

    device float* state_ptr = conv_state + (batch_idx * d_conv + channel_idx) * (KERNEL_SIZE - 1);
    const device T* w_ptr = weight + channel_idx * KERNEL_SIZE;
    const float x_t = gdn_to_float(x[batch_idx * d_conv + channel_idx]);

    float sum = x_t * gdn_to_float(w_ptr[KERNEL_SIZE - 1]);
    float history[KERNEL_SIZE];
    for (uint i = 0; i < KERNEL_SIZE; ++i) {
        history[i] = 0.0f;
    }
    for (uint i = 0; i + 1 < KERNEL_SIZE; ++i) {
        history[i] = state_ptr[i];
        sum += history[i] * gdn_to_float(w_ptr[i]);
    }

    if (bias != nullptr) {
        sum += gdn_to_float(bias[channel_idx]);
    }
    if (activation_silu) {
        sum = gdn_silu(sum);
    }
    out[batch_idx * d_conv + channel_idx] = gdn_from_float<T>(sum);

    if (KERNEL_SIZE > 1) {
        for (uint i = 0; i + 2 < KERNEL_SIZE; ++i) {
            state_ptr[i] = history[i + 1];
        }
        state_ptr[KERNEL_SIZE - 2] = x_t;
    }
}

template <typename T, uint KERNEL_SIZE>
kernel void causal_conv1d_update_slots_kernel(
    const device T* x [[buffer(0)]],
    const device T* weight [[buffer(1)]],
    const device T* bias [[buffer(2)]],
    device float* conv_state [[buffer(3)]],
    const device int64_t* slots [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant int& batch_size [[buffer(6)]],
    constant int& d_conv [[buffer(7)]],
    constant bool& activation_silu [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint channel_idx = gid.x;
    const uint batch_idx = gid.y;
    if (batch_idx >= static_cast<uint>(batch_size) || channel_idx >= static_cast<uint>(d_conv)) {
        return;
    }

    const int64_t slot = slots[batch_idx];
    if (slot < 0) {
        return;
    }

    device float* state_ptr = conv_state + (static_cast<uint>(slot) * d_conv + channel_idx) * (KERNEL_SIZE - 1);
    const device T* w_ptr = weight + channel_idx * KERNEL_SIZE;
    const float x_t = gdn_to_float(x[batch_idx * d_conv + channel_idx]);

    float sum = x_t * gdn_to_float(w_ptr[KERNEL_SIZE - 1]);
    float history[KERNEL_SIZE];
    for (uint i = 0; i < KERNEL_SIZE; ++i) {
        history[i] = 0.0f;
    }
    for (uint i = 0; i + 1 < KERNEL_SIZE; ++i) {
        history[i] = state_ptr[i];
        sum += history[i] * gdn_to_float(w_ptr[i]);
    }

    if (bias != nullptr) {
        sum += gdn_to_float(bias[channel_idx]);
    }
    if (activation_silu) {
        sum = gdn_silu(sum);
    }
    out[batch_idx * d_conv + channel_idx] = gdn_from_float<T>(sum);

    if (KERNEL_SIZE > 1) {
        for (uint i = 0; i + 2 < KERNEL_SIZE; ++i) {
            state_ptr[i] = history[i + 1];
        }
        state_ptr[KERNEL_SIZE - 2] = x_t;
    }
}

template <typename T>
kernel void fused_gdn_gating_kernel(
    const device float* a_log [[buffer(0)]],
    const device T* a [[buffer(1)]],
    const device T* b [[buffer(2)]],
    const device float* dt_bias [[buffer(3)]],
    device float* g [[buffer(4)]],
    device float* beta [[buffer(5)]],
    constant int& total_elements [[buffer(6)]],
    constant int& num_heads [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= static_cast<uint>(total_elements)) {
        return;
    }
    const int h_idx = static_cast<int>(gid) % num_heads;
    const float a_val = gdn_to_float(a[gid]);
    const float b_val = gdn_to_float(b[gid]);
    const float alog_val = a_log[h_idx];
    const float dt_val = dt_bias[h_idx];
    g[gid] = -exp(alog_val) * gdn_softplus(a_val + dt_val);
    beta[gid] = gdn_sigmoid(b_val);
}

// Reproduce the descending-stride reduction for 64/128-wide heads.
// Each SIMD lane first handles indices spaced by 32, then the last
// five reduction levels communicate only within the SIMD group.
template <typename T>
inline float gdn_head_sumsq(const device T* row, uint lane, uint dim) {
    const float a = gdn_to_float(row[lane]);
    const float b = gdn_to_float(row[lane + 32]);
    float lo = fma(a, a, 0.0f);
    float hi = fma(b, b, 0.0f);
    if (dim == 128) {
        const float c = gdn_to_float(row[lane + 64]);
        const float d = gdn_to_float(row[lane + 96]);
        lo += fma(c, c, 0.0f);
        hi += fma(d, d, 0.0f);
    }
    float sum = lo + hi;
    for (uint stride = 16; stride > 0; stride >>= 1) {
        sum += simd_shuffle_xor(sum, stride);
    }
    return simd_broadcast(sum, 0);
}

template <typename T>
inline float gdn_sumsq(const device T* row, uint tid, uint dim, uint threads,
                       threadgroup float* partial) {
    if (threads == 32) return gdn_head_sumsq(row, tid, dim);

    float sum = 0.0f;
    for (uint i = tid; i < dim; i += threads) {
        const float v = gdn_to_float(row[i]);
        sum += v * v;
    }
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return partial[0];
}

// One SIMD group per head. Use the same reduction as l2_norm_last_dim,
// but read from the packed convolution output and compact V as we go.
template <typename T>
kernel void gdn_split_norm(
    const device T* x [[buffer(0)]], device T* q [[buffer(1)]],
    device T* k [[buffer(2)]], device T* v [[buffer(3)]],
    constant uint& keys [[buffer(4)]], constant uint& heads [[buffer(5)]],
    constant uint& dim [[buffer(6)]], constant float& eps [[buffer(7)]],
    uint lane [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
    uint token = row / heads, head = row % heads;
    const device T* src = x + row * dim;
    if (head >= 2 * keys) {
        uint dst = (token * (heads - 2 * keys) + head - 2 * keys) * dim;
        for (uint i = lane; i < dim; i += 32) v[dst+i] = src[i];
        return;
    }
    float inv = rsqrt(max(gdn_head_sumsq(src, lane, dim), 0.f) + eps);
    device T* dst = (head < keys ? q : k) + (token * keys + head % keys) * dim;
    for (uint i = lane; i < dim; i += 32)
        dst[i] = gdn_from_float<T>(gdn_to_float(src[i]) * inv);
}

#define INSTANTIATE_SPLIT_NORM(type) \
template [[host_name("gdn_split_norm_" #type)]] \
[[kernel]] void gdn_split_norm<type>( \
    const device type*, device type*, device type*, device type*, \
    constant uint&, constant uint&, constant uint&, constant float&, uint, uint);
INSTANTIATE_SPLIT_NORM(float)
INSTANTIATE_SPLIT_NORM(half)
INSTANTIATE_SPLIT_NORM(bfloat16_t)

template <typename T>
kernel void l2_norm_last_dim_kernel(
    const device T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    constant int& rows [[buffer(2)]],
    constant int& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 threads_per_threadgroup3 [[threads_per_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x;
    const uint threads_per_threadgroup = threads_per_threadgroup3.x;
    const uint row = tgid.x;
    if (row >= static_cast<uint>(rows)) {
        return;
    }

    const uint base = row * dim;
    threadgroup float partial[GDN_THREADS];
    const float total = gdn_sumsq(input + base, tid, dim, threads_per_threadgroup, partial);
    const float inv_norm = rsqrt(max(total, 0.0f) + eps);
    for (uint i = tid; i < static_cast<uint>(dim); i += threads_per_threadgroup) {
        output[base + i] = gdn_from_float<T>(gdn_to_float(input[base + i]) * inv_norm);
    }
}

template <typename T>
kernel void l2_norm_range_kernel(
    const device T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    constant int& tokens [[buffer(2)]],
    constant int& heads [[buffer(3)]],
    constant int& token_stride [[buffer(4)]],
    constant int& offset [[buffer(5)]],
    constant int& dim [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 threads3 [[threads_per_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    const uint threads = threads3.x;
    const uint row = tgid.x;
    if (row >= static_cast<uint>(tokens * heads)) {
        return;
    }
    const uint token = row / static_cast<uint>(heads);
    const uint head = row % static_cast<uint>(heads);
    const uint input_base = token * static_cast<uint>(token_stride)
        + static_cast<uint>(offset) + head * static_cast<uint>(dim);
    const uint output_base = row * static_cast<uint>(dim);

    threadgroup float partial[GDN_THREADS];
    const float total = gdn_sumsq(input + input_base, tid, dim, threads, partial);
    const float scale = rsqrt(max(total, 0.0f) + eps);
    for (uint i = tid; i < static_cast<uint>(dim); i += threads) {
        output[output_base + i] = gdn_from_float<T>(
            gdn_to_float(input[input_base + i]) * scale);
    }
}

template <typename T, typename W>
kernel void gated_rmsnorm_silu_mul_kernel(
    const device T* x [[buffer(0)]],
    const device T* z [[buffer(1)]],
    const device W* gamma [[buffer(2)]],
    const device W* bias [[buffer(3)]],
    device T* out [[buffer(4)]],
    constant int& rows [[buffer(5)]],
    constant int& value_dim [[buffer(6)]],
    constant int& group_size [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    constant bool& per_group_weights [[buffer(9)]],
    constant bool& has_bias [[buffer(10)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 threads_per_threadgroup3 [[threads_per_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x;
    const uint threads_per_threadgroup = threads_per_threadgroup3.x;
    const uint num_groups = static_cast<uint>(value_dim / group_size);
    const uint row_group = tgid.x;
    const uint row = row_group / num_groups;
    const uint group = row_group % num_groups;
    if (row >= static_cast<uint>(rows)) {
        return;
    }

    const uint group_offset = row * value_dim + group * group_size;
    threadgroup float partial[GDN_THREADS];
    const float total = gdn_sumsq(x + group_offset, tid, group_size, threads_per_threadgroup, partial);
    const float inv_rms = rsqrt(total / static_cast<float>(group_size) + eps);
    for (uint i = tid; i < static_cast<uint>(group_size); i += threads_per_threadgroup) {
        const uint wb_idx = per_group_weights ? i : group * group_size + i;
        float value = gdn_to_float(x[group_offset + i]) * inv_rms * gdn_to_float(gamma[wb_idx]);
        if (has_bias) {
            value += gdn_to_float(bias[wb_idx]);
        }
        out[group_offset + i] = gdn_from_float<T>(value * gdn_silu(gdn_to_float(z[group_offset + i])));
    }
}

// One SIMD group owns 32 adjacent columns of the [K,V] state. All
// lanes participate in broadcasts, even for a partial final tile. Keeping
// each column local preserves the original increasing-key FP32 dot order
// and removes cross-group synchronization between recurrent steps.
template <typename T, uint BK, bool LOG_DECAY, bool DECODE = false>
inline void gdn_columns(
    const device T* q, const device T* k, const device T* v,
    const device float* g, const device float* beta, device float* state,
    device T* out, device float* snapshots, uint count, uint qk_stride,
    uint v_stride, uint head_stride, uint width, float q_scale,
    uint col, uint lane
) {
    const bool valid = col < width;
    float s[BK];
    #pragma unroll
    for (uint j = 0; j < BK; ++j) {
        s[j] = valid ? state[j * width + col] : 0.0f;
    }
    for (uint t = 0; t < count; ++t) {
        float keys[BK / 32], queries[BK / 32];
        #pragma unroll
        for (uint i = 0; i < BK / 32; ++i) {
            const uint idx = t * qk_stride + i * 32 + lane;
            keys[i] = gdn_to_float(k[idx]);
            queries[i] = gdn_to_float(q[idx]) * q_scale;
        }
        const float gate = g[t * head_stride];
        const float decay = LOG_DECAY ? exp(gate) : gate;
        const float value = valid ? gdn_to_float(v[t * v_stride + col]) : 0.0f;
        float kv = 0.0f;
        #pragma unroll
        for (uint j = 0; j < BK; ++j) {
            s[j] *= decay;
            const float key = simd_broadcast(keys[j / 32], j % 32);
            // 64-wide decode and GQA prefill rounded the product
            // before accumulation. Other variants used a fused dot.
            if (BK == 64 && (LOG_DECAY || DECODE)) {
                kv += fma(s[j], key, 0.0f);
            } else {
                kv = fma(s[j], key, kv);
            }
        }
        const float delta = (value - kv) * beta[t * head_stride];
        float y = 0.0f;
        #pragma unroll
        for (uint j = 0; j < BK; ++j) {
            s[j] += simd_broadcast(keys[j / 32], j % 32) * delta;
            y = fma(s[j], simd_broadcast(queries[j / 32], j % 32), y);
        }
        if (valid) {
            out[t * v_stride + col] = gdn_from_float<T>(y);
            if (snapshots != nullptr) {
                device float* snapshot = snapshots + t * head_stride * BK * width;
                #pragma unroll
                for (uint j = 0; j < BK; ++j) snapshot[j * width + col] = s[j];
            }
        }
    }
    if (valid) {
        #pragma unroll
        for (uint j = 0; j < BK; ++j) state[j * width + col] = s[j];
    }
}

template <typename T, uint BK>
kernel void gated_delta_rule_recurrence_kernel(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    device float* state [[buffer(5)]],
    device T* out [[buffer(6)]],
    constant int& bh [[buffer(7)]],
    constant int& seq_len [[buffer(8)]],
    constant int& v_dim [[buffer(9)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x;
    const uint v_idx = tgid.x * GDN_REC_THREADS + tid;
    const uint bh_idx = tgid.y;
    if (bh_idx >= static_cast<uint>(bh)) {
        return;
    }

    const uint offset = bh_idx * seq_len;
    gdn_columns<T, BK, false>(
        q + offset * BK, k + offset * BK, v + offset * v_dim,
        g + offset, beta + offset, state + bh_idx * BK * v_dim,
        out + offset * v_dim, nullptr, seq_len, BK, v_dim, 1, v_dim, 1.0f, v_idx, tid);
}

template <typename T, uint BK>
kernel void gated_delta_rule_decode_slots_kernel(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    device float* state [[buffer(5)]],
    const device int64_t* slots [[buffer(6)]],
    device T* out [[buffer(7)]],
    constant int& batch [[buffer(8)]],
    constant int& heads [[buffer(9)]],
    constant int& k_dim [[buffer(10)]],
    constant int& v_dim [[buffer(11)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x;
    const uint v_idx = tgid.x * GDN_REC_THREADS + tid;
    const uint bh = tgid.y;
    if (bh >= static_cast<uint>(batch * heads)) {
        return;
    }

    const uint b = bh / heads;
    const uint h = bh % heads;
    const int64_t slot = slots[b];
    if (slot < 0) {
        return;
    }

    gdn_columns<T, BK, false, true>(
        q + bh * BK, k + bh * BK, v + bh * v_dim, g + bh, beta + bh,
        state + (static_cast<uint>(slot) * heads + h) * BK * v_dim,
        out + bh * v_dim, nullptr, 1, 0, 0, 0, v_dim, 1.0f, v_idx, tid);
}

// GQA decode specialization. Keeping q/k in their compact num_k_heads layout
// avoids materializing repeated heads, while decay exponentiation and q scaling
// are folded into the recurrence. State and all recurrence arithmetic stay F32.
template <typename T, uint BK>
kernel void gated_delta_rule_decode_slots_gqa_kernel(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    device float* state [[buffer(5)]],
    const device int64_t* slots [[buffer(6)]],
    device T* out [[buffer(7)]],
    constant int& batch [[buffer(8)]],
    constant int& num_v_heads [[buffer(9)]],
    constant int& num_k_heads [[buffer(10)]],
    constant int& k_dim [[buffer(11)]],
    constant int& v_dim [[buffer(12)]],
    constant float& q_scale [[buffer(13)]],
    constant int& v_offset [[buffer(14)]],
    constant int& v_row_stride [[buffer(15)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x;
    const uint v_idx = tgid.x * GDN_REC_THREADS + tid;
    const uint bh = tgid.y;
    if (bh >= static_cast<uint>(batch * num_v_heads)) {
        return;
    }

    const uint b = bh / num_v_heads;
    const uint v_head_idx = bh % num_v_heads;
    const uint kv_group_size = num_v_heads / num_k_heads;
    const uint k_head_idx = v_head_idx / kv_group_size;
    const int64_t slot = slots[b];
    if (slot < 0) {
        return;
    }

    const uint qk_base = (b * num_k_heads + k_head_idx) * BK;
    const uint v_base = b * v_row_stride + v_offset + v_head_idx * v_dim;
    gdn_columns<T, BK, true, true>(
        q + qk_base, k + qk_base, v + v_base, g + bh, beta + bh,
        state + (static_cast<uint>(slot) * num_v_heads + v_head_idx) * BK * v_dim,
        out + bh * v_dim, nullptr, 1, 0, 0, 0, v_dim, q_scale, v_idx, tid);
}

template <typename T, uint BK>
kernel void gated_delta_rule_recurrence_varlen_kernel(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    device float* state [[buffer(5)]],
    const device int64_t* slots [[buffer(6)]],
    device T* out [[buffer(7)]],
    device float* state_snapshots [[buffer(8)]],
    const device uint* cu_seqlens [[buffer(9)]],
    constant int& batch [[buffer(10)]],
    constant int& num_heads [[buffer(11)]],
    constant int& k_dim [[buffer(12)]],
    constant int& v_dim [[buffer(13)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x;
    const uint v_idx = tgid.x * GDN_REC_THREADS + tid;
    const uint seq_head = tgid.y;
    if (seq_head >= static_cast<uint>(batch * num_heads)) {
        return;
    }

    const uint seq_idx = seq_head / num_heads;
    const uint head_idx = seq_head % num_heads;
    const int64_t slot = slots[seq_idx];
    if (slot < 0) {
        return;
    }

    const uint start = cu_seqlens[seq_idx];
    const uint end = cu_seqlens[seq_idx + 1];
    const uint seq_len = end - start;
    if (seq_len == 0) {
        return;
    }

    const uint qk_base = (start * num_heads + head_idx) * BK;
    const uint head = start * num_heads + head_idx;
    gdn_columns<T, BK, false>(
        q + qk_base, k + qk_base, v + head * v_dim, g + head, beta + head,
        state + (static_cast<uint>(slot) * num_heads + head_idx) * BK * v_dim,
        out + head * v_dim, state_snapshots ? state_snapshots + head * BK * v_dim : nullptr,
        seq_len, num_heads * BK, num_heads * v_dim, num_heads, v_dim, 1.0f, v_idx, tid);
}

// GQA variant of varlen recurrence: q/k indexed by num_k_heads, v/g/beta/state/out by num_v_heads
template <typename T, uint BK, bool SCAN = false>
kernel void gated_delta_rule_recurrence_varlen_gqa_kernel(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    device float* state [[buffer(5)]],
    const device int64_t* slots [[buffer(6)]],
    device T* out [[buffer(7)]],
    device float* state_snapshots [[buffer(8)]],
    const device uint* cu_seqlens [[buffer(9)]],
    constant int& batch [[buffer(10)]],
    constant int& num_v_heads [[buffer(11)]],
    constant int& num_k_heads [[buffer(12)]],
    constant int& k_dim [[buffer(13)]],
    constant int& v_dim [[buffer(14)]],
    constant float& q_scale [[buffer(15)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint tid = tid3.x;
    const uint v_idx = tgid.x * GDN_REC_THREADS + tid;
    const uint seq_head = tgid.y;
    if (seq_head >= static_cast<uint>(batch * num_v_heads)) {
        return;
    }

    const uint seq_idx = seq_head / num_v_heads;
    const uint v_head_idx = seq_head % num_v_heads;
    const uint kv_group_size = num_v_heads / num_k_heads;
    const uint k_head_idx = v_head_idx / kv_group_size;
    const int64_t slot = slots[seq_idx];
    if (slot < 0) {
        return;
    }

    const uint start = cu_seqlens[seq_idx];
    const uint end = cu_seqlens[seq_idx + 1];
    const uint seq_len = end - start;
    if (seq_len == 0) {
        return;
    }

    const uint qk_base = (start * num_k_heads + k_head_idx) * BK;
    const uint head = start * num_v_heads + v_head_idx;
    if (SCAN) {
        // One SIMD group owns four value columns. Each lane keeps four rows
        // of the recurrent state in registers across the whole prompt chunk.
        // Only the two dot products need cross-lane communication per token.
        const uint col = tgid.x * 4;
        device float *mem = state + (uint(slot) * num_v_heads + v_head_idx) * BK * v_dim + col;
        float4 s[4];
#pragma unroll
        for (uint j = 0; j < 4; ++j)
            s[j] = *reinterpret_cast<device float4 *>(mem + (j * 32 + tid) * v_dim);
        for (uint t = 0; t < seq_len; ++t) {
            uint h = head + t * num_v_heads;
            uint r = qk_base + t * num_k_heads * BK + tid;
            const float decay = exp(g[h]);
            float4 pred = 0;
            float keys[4];
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                keys[j] = gdn_to_float(k[r + j*32]);
                s[j] *= decay;
                pred += keys[j] * s[j];
            }
            float4 update;
#pragma unroll
            for (uint d = 0; d < 4; ++d)
                update[d] = (gdn_to_float(v[h * v_dim + col + d]) - simd_sum(pred[d])) * beta[h];
            float4 y = 0;
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                s[j] += keys[j] * update;
                y += s[j] * (q_scale * gdn_to_float(q[r + j*32]));
            }
#pragma unroll
            for (uint d = 0; d < 4; ++d) {
                float result = simd_sum(y[d]);
                if (tid == d) out[h * v_dim + col + d] = gdn_from_float<T>(result);
            }
        }
#pragma unroll
        for (uint j = 0; j < 4; ++j)
            *reinterpret_cast<device float4 *>(mem + (j * 32 + tid) * v_dim) = s[j];
        return;
    }
    gdn_columns<T, BK, true>(
        q + qk_base, k + qk_base, v + head * v_dim, g + head, beta + head,
        state + (static_cast<uint>(slot) * num_v_heads + v_head_idx) * BK * v_dim,
        out + head * v_dim, state_snapshots ? state_snapshots + head * BK * v_dim : nullptr,
        seq_len, num_k_heads * BK, num_v_heads * v_dim, num_v_heads, v_dim, q_scale, v_idx, tid);
}

#define INSTANTIATE_SCAN(T) template [[host_name("gdn_scan_" #T "_k128")]] kernel decltype(gated_delta_rule_recurrence_varlen_gqa_kernel<T,128,true>) gated_delta_rule_recurrence_varlen_gqa_kernel<T,128,true>;
INSTANTIATE_SCAN(float)
INSTANTIATE_SCAN(bfloat16_t)

template <typename T>
kernel void mamba_scatter_rows_kernel(
    const device T* src [[buffer(0)]],
    device T* dst [[buffer(1)]],
    const device int64_t* slots [[buffer(2)]],
    constant int& num_rows [[buffer(3)]],
    constant int& row_elems [[buffer(4)]],
    constant int64_t& src_row_stride [[buffer(5)]],
    constant int64_t& dst_row_stride [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = static_cast<uint>(num_rows * row_elems);
    if (gid >= total) {
        return;
    }
    const uint row = gid / static_cast<uint>(row_elems);
    const uint elem = gid % static_cast<uint>(row_elems);
    const int64_t slot = slots[row];
    if (slot < 0) {
        return;
    }
    dst[static_cast<uint>(slot * dst_row_stride) + elem] = src[row * src_row_stride + elem];
}

#define INSTANTIATE_CONV_FWD(type, ksize) \
template [[host_name("gdn_causal_conv1d_fwd_" #type "_k" #ksize)]] \
[[kernel]] void causal_conv1d_fwd_varlen_kernel<type, ksize>( \
    const device type* x [[buffer(0)]], \
    const device type* weight [[buffer(1)]], \
    const device type* bias [[buffer(2)]], \
    device float* conv_state [[buffer(3)]], \
    device type* out [[buffer(4)]], \
    device type* state_snapshots [[buffer(5)]], \
    const device uint* cu_seqlens [[buffer(6)]], \
    constant int& batch_size [[buffer(7)]], \
    constant int& d_conv [[buffer(8)]], \
    constant bool& activation_silu [[buffer(9)]], \
    constant bool& has_bias [[buffer(10)]], \
    constant uint& tokens [[buffer(11)]], \
    constant uint& capacity [[buffer(12)]], \
    constant bool& has_snapshots [[buffer(13)]], \
    uint2 gid [[thread_position_in_grid]]);

#define INSTANTIATE_CONV_UPDATE(type, ksize) \
template [[host_name("gdn_causal_conv1d_update_" #type "_k" #ksize)]] \
[[kernel]] void causal_conv1d_update_kernel<type, ksize>( \
    const device type* x [[buffer(0)]], \
    const device type* weight [[buffer(1)]], \
    const device type* bias [[buffer(2)]], \
    device float* conv_state [[buffer(3)]], \
    device type* out [[buffer(4)]], \
    constant int& batch_size [[buffer(5)]], \
    constant int& d_conv [[buffer(6)]], \
    constant bool& activation_silu [[buffer(7)]], \
    uint2 gid [[thread_position_in_grid]]);

#define INSTANTIATE_CONV_UPDATE_SLOTS(type, ksize) \
template [[host_name("gdn_causal_conv1d_update_slots_" #type "_k" #ksize)]] \
[[kernel]] void causal_conv1d_update_slots_kernel<type, ksize>( \
    const device type* x [[buffer(0)]], \
    const device type* weight [[buffer(1)]], \
    const device type* bias [[buffer(2)]], \
    device float* conv_state [[buffer(3)]], \
    const device int64_t* slots [[buffer(4)]], \
    device type* out [[buffer(5)]], \
    constant int& batch_size [[buffer(6)]], \
    constant int& d_conv [[buffer(7)]], \
    constant bool& activation_silu [[buffer(8)]], \
    uint2 gid [[thread_position_in_grid]]);

#define INSTANTIATE_GATING(type, name) \
template [[host_name(name)]] \
[[kernel]] void fused_gdn_gating_kernel<type>( \
    const device float* a_log [[buffer(0)]], \
    const device type* a [[buffer(1)]], \
    const device type* b [[buffer(2)]], \
    const device float* dt_bias [[buffer(3)]], \
    device float* g [[buffer(4)]], \
    device float* beta [[buffer(5)]], \
    constant int& total_elements [[buffer(6)]], \
    constant int& num_heads [[buffer(7)]], \
    uint gid [[thread_position_in_grid]]);

#define INSTANTIATE_L2(type) \
template [[host_name("gdn_l2_norm_last_dim_" #type)]] \
[[kernel]] void l2_norm_last_dim_kernel<type>( \
    const device type* input [[buffer(0)]], \
    device type* output [[buffer(1)]], \
    constant int& rows [[buffer(2)]], \
    constant int& dim [[buffer(3)]], \
    constant float& eps [[buffer(4)]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint3 threads_per_threadgroup3 [[threads_per_threadgroup]], \
    uint3 tgid [[threadgroup_position_in_grid]]);

#define INSTANTIATE_L2_RANGE(type) \
template [[host_name("gdn_l2_norm_range_" #type)]] \
[[kernel]] void l2_norm_range_kernel<type>( \
    const device type* input [[buffer(0)]], \
    device type* output [[buffer(1)]], \
    constant int& tokens [[buffer(2)]], \
    constant int& heads [[buffer(3)]], \
    constant int& token_stride [[buffer(4)]], \
    constant int& offset [[buffer(5)]], \
    constant int& dim [[buffer(6)]], \
    constant float& eps [[buffer(7)]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint3 threads3 [[threads_per_threadgroup]], \
    uint3 tgid [[threadgroup_position_in_grid]]);

#define INSTANTIATE_RMSNORM(type, wtype, name) \
template [[host_name(name)]] \
[[kernel]] void gated_rmsnorm_silu_mul_kernel<type, wtype>( \
    const device type* x [[buffer(0)]], \
    const device type* z [[buffer(1)]], \
    const device wtype* gamma [[buffer(2)]], \
    const device wtype* bias [[buffer(3)]], \
    device type* out [[buffer(4)]], \
    constant int& rows [[buffer(5)]], \
    constant int& value_dim [[buffer(6)]], \
    constant int& group_size [[buffer(7)]], \
    constant float& eps [[buffer(8)]], \
    constant bool& per_group_weights [[buffer(9)]], \
    constant bool& has_bias [[buffer(10)]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint3 threads_per_threadgroup3 [[threads_per_threadgroup]], \
    uint3 tgid [[threadgroup_position_in_grid]]);

#define INSTANTIATE_RECURRENCE(type, bk) \
template [[host_name("gdn_gated_delta_rule_recurrence_" #type "_k" #bk)]] \
[[kernel]] void gated_delta_rule_recurrence_kernel<type, bk>( \
    const device type* q [[buffer(0)]], \
    const device type* k [[buffer(1)]], \
    const device type* v [[buffer(2)]], \
    const device float* g [[buffer(3)]], \
    const device float* beta [[buffer(4)]], \
    device float* state [[buffer(5)]], \
    device type* out [[buffer(6)]], \
    constant int& bh [[buffer(7)]], \
    constant int& seq_len [[buffer(8)]], \
    constant int& v_dim [[buffer(9)]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint3 tgid [[threadgroup_position_in_grid]]);

#define INSTANTIATE_DECODE(type, bk) \
template [[host_name("gdn_gated_delta_rule_decode_slots_" #type "_k" #bk)]] \
[[kernel]] void gated_delta_rule_decode_slots_kernel<type, bk>( \
    const device type* q [[buffer(0)]], \
    const device type* k [[buffer(1)]], \
    const device type* v [[buffer(2)]], \
    const device float* g [[buffer(3)]], \
    const device float* beta [[buffer(4)]], \
    device float* state [[buffer(5)]], \
    const device int64_t* slots [[buffer(6)]], \
    device type* out [[buffer(7)]], \
    constant int& batch [[buffer(8)]], \
    constant int& heads [[buffer(9)]], \
    constant int& k_dim [[buffer(10)]], \
    constant int& v_dim [[buffer(11)]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint3 tgid [[threadgroup_position_in_grid]]);

#define INSTANTIATE_VARLEN(type, bk) \
template [[host_name("gdn_gated_delta_rule_recurrence_varlen_" #type "_k" #bk)]] \
[[kernel]] void gated_delta_rule_recurrence_varlen_kernel<type, bk>( \
    const device type* q [[buffer(0)]], \
    const device type* k [[buffer(1)]], \
    const device type* v [[buffer(2)]], \
    const device float* g [[buffer(3)]], \
    const device float* beta [[buffer(4)]], \
    device float* state [[buffer(5)]], \
    const device int64_t* slots [[buffer(6)]], \
    device type* out [[buffer(7)]], \
    device float* state_snapshots [[buffer(8)]], \
    const device uint* cu_seqlens [[buffer(9)]], \
    constant int& batch [[buffer(10)]], \
    constant int& num_heads [[buffer(11)]], \
    constant int& k_dim [[buffer(12)]], \
    constant int& v_dim [[buffer(13)]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint3 tgid [[threadgroup_position_in_grid]]);

#define INSTANTIATE_SCATTER(type) \
template [[host_name("gdn_mamba_scatter_rows_" #type)]] \
[[kernel]] void mamba_scatter_rows_kernel<type>( \
    const device type* src [[buffer(0)]], \
    device type* dst [[buffer(1)]], \
    const device int64_t* slots [[buffer(2)]], \
    constant int& num_rows [[buffer(3)]], \
    constant int& row_elems [[buffer(4)]], \
    constant int64_t& src_row_stride [[buffer(5)]], \
    constant int64_t& dst_row_stride [[buffer(6)]], \
    uint gid [[thread_position_in_grid]]);

INSTANTIATE_CONV_FWD(float, 2)
INSTANTIATE_CONV_FWD(float, 3)
INSTANTIATE_CONV_FWD(float, 4)
INSTANTIATE_CONV_FWD(bfloat16_t, 2)
INSTANTIATE_CONV_FWD(bfloat16_t, 3)
INSTANTIATE_CONV_FWD(bfloat16_t, 4)

INSTANTIATE_CONV_UPDATE(float, 2)
INSTANTIATE_CONV_UPDATE(float, 3)
INSTANTIATE_CONV_UPDATE(float, 4)
INSTANTIATE_CONV_UPDATE(bfloat16_t, 2)
INSTANTIATE_CONV_UPDATE(bfloat16_t, 3)
INSTANTIATE_CONV_UPDATE(bfloat16_t, 4)

INSTANTIATE_CONV_UPDATE_SLOTS(float, 2)
INSTANTIATE_CONV_UPDATE_SLOTS(float, 3)
INSTANTIATE_CONV_UPDATE_SLOTS(float, 4)
INSTANTIATE_CONV_UPDATE_SLOTS(bfloat16_t, 2)
INSTANTIATE_CONV_UPDATE_SLOTS(bfloat16_t, 3)
INSTANTIATE_CONV_UPDATE_SLOTS(bfloat16_t, 4)

INSTANTIATE_GATING(float, "gdn_fused_gating_float")
INSTANTIATE_GATING(bfloat16_t, "gdn_fused_gating_bfloat16_t")

INSTANTIATE_L2(float)
INSTANTIATE_L2(half)
INSTANTIATE_L2(bfloat16_t)
INSTANTIATE_L2_RANGE(float)
INSTANTIATE_L2_RANGE(half)
INSTANTIATE_L2_RANGE(bfloat16_t)

INSTANTIATE_RMSNORM(float, float, "gdn_gated_rmsnorm_silu_mul_float")
INSTANTIATE_RMSNORM(half, half, "gdn_gated_rmsnorm_silu_mul_half")
INSTANTIATE_RMSNORM(bfloat16_t, bfloat16_t, "gdn_gated_rmsnorm_silu_mul_bfloat16_t")
INSTANTIATE_RMSNORM(half, float, "gdn_gated_rmsnorm_silu_mul_half_wf32")
INSTANTIATE_RMSNORM(bfloat16_t, float, "gdn_gated_rmsnorm_silu_mul_bfloat16_t_wf32")

INSTANTIATE_RECURRENCE(float, 64)
INSTANTIATE_RECURRENCE(float, 128)
INSTANTIATE_RECURRENCE(half, 64)
INSTANTIATE_RECURRENCE(half, 128)
INSTANTIATE_RECURRENCE(bfloat16_t, 64)
INSTANTIATE_RECURRENCE(bfloat16_t, 128)

INSTANTIATE_DECODE(float, 64)
INSTANTIATE_DECODE(float, 128)
INSTANTIATE_DECODE(half, 64)
INSTANTIATE_DECODE(half, 128)
INSTANTIATE_DECODE(bfloat16_t, 64)
INSTANTIATE_DECODE(bfloat16_t, 128)

INSTANTIATE_VARLEN(float, 64)
INSTANTIATE_VARLEN(float, 128)
INSTANTIATE_VARLEN(half, 64)
INSTANTIATE_VARLEN(half, 128)
INSTANTIATE_VARLEN(bfloat16_t, 64)
INSTANTIATE_VARLEN(bfloat16_t, 128)

#define INSTANTIATE_VARLEN_GQA(type, bk) \
template [[host_name("gdn_gated_delta_rule_recurrence_varlen_gqa_" #type "_k" #bk)]] \
[[kernel]] void gated_delta_rule_recurrence_varlen_gqa_kernel<type, bk>( \
    const device type* q [[buffer(0)]], \
    const device type* k [[buffer(1)]], \
    const device type* v [[buffer(2)]], \
    const device float* g [[buffer(3)]], \
    const device float* beta [[buffer(4)]], \
    device float* state [[buffer(5)]], \
    const device int64_t* slots [[buffer(6)]], \
    device type* out [[buffer(7)]], \
    device float* state_snapshots [[buffer(8)]], \
    const device uint* cu_seqlens [[buffer(9)]], \
    constant int& batch [[buffer(10)]], \
    constant int& num_v_heads [[buffer(11)]], \
    constant int& num_k_heads [[buffer(12)]], \
    constant int& k_dim [[buffer(13)]], \
    constant int& v_dim [[buffer(14)]], \
    constant float& q_scale [[buffer(15)]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint3 tgid [[threadgroup_position_in_grid]]);

#define INSTANTIATE_DECODE_GQA(type, bk) \
template [[host_name("gdn_gated_delta_rule_decode_slots_gqa_" #type "_k" #bk)]] \
[[kernel]] void gated_delta_rule_decode_slots_gqa_kernel<type, bk>( \
    const device type* q [[buffer(0)]], \
    const device type* k [[buffer(1)]], \
    const device type* v [[buffer(2)]], \
    const device float* g [[buffer(3)]], \
    const device float* beta [[buffer(4)]], \
    device float* state [[buffer(5)]], \
    const device int64_t* slots [[buffer(6)]], \
    device type* out [[buffer(7)]], \
    constant int& batch [[buffer(8)]], \
    constant int& num_v_heads [[buffer(9)]], \
    constant int& num_k_heads [[buffer(10)]], \
    constant int& k_dim [[buffer(11)]], \
    constant int& v_dim [[buffer(12)]], \
    constant float& q_scale [[buffer(13)]], \
    constant int& v_offset [[buffer(14)]], \
    constant int& v_row_stride [[buffer(15)]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint3 tgid [[threadgroup_position_in_grid]]);

INSTANTIATE_DECODE_GQA(float, 64)
INSTANTIATE_DECODE_GQA(float, 128)
INSTANTIATE_DECODE_GQA(half, 64)
INSTANTIATE_DECODE_GQA(half, 128)
INSTANTIATE_DECODE_GQA(bfloat16_t, 64)
INSTANTIATE_DECODE_GQA(bfloat16_t, 128)

INSTANTIATE_VARLEN_GQA(float, 64)
INSTANTIATE_VARLEN_GQA(float, 128)
INSTANTIATE_VARLEN_GQA(half, 64)
INSTANTIATE_VARLEN_GQA(half, 128)
INSTANTIATE_VARLEN_GQA(bfloat16_t, 64)
INSTANTIATE_VARLEN_GQA(bfloat16_t, 128)

INSTANTIATE_SCATTER(float)
INSTANTIATE_SCATTER(half)
INSTANTIATE_SCATTER(bfloat16_t)

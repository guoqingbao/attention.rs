#include "metal_dtype.metal"
#include <metal_stdlib>
using namespace metal;

// Type codes are uniform across a dispatch. Packed Q/K, norm weights
// and rotary tables can have different storage types for GGUF models.
inline float load_x(device const uchar *x, ulong i, uint ty) {
    if (ty == 0) return float(((device const half*)x)[i]);
    if (ty == 1) return float(((device const bfloat16_t*)x)[i]);
    return ((device const float*)x)[i];
}
inline void store_x(device uchar *x, ulong i, uint ty, float v) {
    if (ty == 0) ((device half*)x)[i] = half(v);
    else if (ty == 1) ((device bfloat16_t*)x)[i] = bfloat16_t(v);
    else ((device float*)x)[i] = v;
}
inline float rounded_x(float v, uint ty) {
    return ty == 0 ? float(half(v)) : ty == 1 ? float(bfloat16_t(v)) : v;
}
inline uint seq_for(uint row, device const uint *cu, uint n) {
    if (!cu) return row;
    uint lo = 0, hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) / 2;
        if (cu[mid + 1] <= row) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

struct GdnUnpack {
    uint stride, width, value, heads, ty;
};

inline void copy_element(device uchar *dst, uint i, device const uchar *src, uint j, uint ty) {
    if (ty == 2) ((device uint*)dst)[i] = ((device const uint*)src)[j];
    else ((device ushort*)dst)[i] = ((device const ushort*)src)[j];
}

// The optional map indexes the full Q8_0 result. BA is already rank-local.
kernel void q4_gdn_unpack(
    constant GdnUnpack& p [[buffer(0)]],
    device const uchar *src [[buffer(1)]], device const uchar *ba [[buffer(2)]],
    device const uint *order [[buffer(3)]],
    device uchar *qkv [[buffer(4)]], device uchar *z [[buffer(5)]],
    device uchar *beta [[buffer(6)]], device uchar *alpha [[buffer(7)]],
    uint2 id [[thread_position_in_grid]]) {
    uint col = id.x, row = id.y;
    if (col < p.width + p.value) {
        bool gate = col >= p.width;
        device uchar *dst = gate ? z : qkv;
        uint i = gate ? row*p.value + col-p.width : row*p.width + col;
        uint base = row*p.stride;
        if (order) store_x(dst, i, p.ty, ((device const float*)src)[base + order[col]]);
        else copy_element(dst, i, src, base + col, p.ty);
    }
    if (col < p.heads) {
        uint i = row*p.heads + col, j = row*2*p.heads + col;
        copy_element(beta, i, ba, j, p.ty);
        copy_element(alpha, i, ba, j + p.heads, p.ty);
    }
}

struct Index {
    uint rows, seqs, slots, heads, kv, dim, ratio, pairs, max_pos;
    uint interleaved, input_ty, norm_ty, rope_ty;
    float eps;
};
inline float pooled_key(device const uchar* x, uint row, uint d, constant Index& p) {
    float sum = 0;
    uint start = (row * (p.heads + p.kv) + p.heads) * p.dim;
    for (uint h = 0; h < p.kv; h++) sum += load_x(x, start + h*p.dim + d, p.input_ty);
    return sum / float(p.kv);
}

// Complete groups read the previous tail before the separate pending
// dispatch overwrites it. Each SIMD group normalizes one index head.
kernel void q4_prepare(
    constant Index& p [[buffer(0)]],
    device const uchar *x [[buffer(1)]], device const uchar *qw [[buffer(2)]],
    device const uchar *kw [[buffer(3)]], device const uchar *cosine [[buffer(4)]],
    device const uchar *sine [[buffer(5)]], device const long *pos [[buffer(6)]],
    device const uint *cu [[buffer(7)]], device const long *slots [[buffer(8)]],
    device const float *pending [[buffer(9)]], device uchar *q [[buffer(10)]],
    device uchar *groups [[buffer(11)]],
    uint2 id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = id.x, head = id.y;
    bool key = head == p.heads;
    device uchar *out = key ? groups : q;
    uint dst = (key ? row : row*p.heads+head)*p.dim;
    uint position = uint(pos[row]);
    bool valid = position < p.max_pos;
    uint seq = 0;
    if (key) {
        valid = valid && (position + 1) % p.ratio == 0;
        if (valid) {
            seq = seq_for(row, cu, p.seqs);
            valid = seq < p.seqs && ulong(slots[seq]) < p.slots;
        }
    }
    // Fill masked rows here so the host need not clear either output buffer.
    if (!valid) {
        for (uint d=lane; d<p.dim; d+=32) store_x(out,dst+d,p.rope_ty,0.f);
        return;
    }
    uint first = row, at = position, slot = 0;
    bool carry = false;
    if (key) {
        slot = uint(slots[seq]);
        uint start = cu ? cu[seq] : row;
        at = position + 1 - p.ratio;
        first = row + 1 - min(row + 1 - start, p.ratio);
        carry = row + 1 - start < p.ratio;
    }
    float val[4], ss = 0;
    for (uint d = lane; d < p.dim; d += 32) {
        float a = 0;
        if (key) {
            if (carry) a = pending[slot*p.dim+d];
            for (uint r = first; r <= row; ++r) a += pooled_key(x, r, d, p);
            a /= float(p.ratio);
        } else {
            a = load_x(x, (row*(p.heads+p.kv)+head)*p.dim+d, p.input_ty);
        }
        a = rounded_x(a,p.norm_ty);
        val[d/32] = a;
        ss = fma(a,a,ss);
    }
    for (uint mask=16; mask; mask>>=1) ss += simd_shuffle_xor(ss,mask);
    float scale = rsqrt(ss/float(p.dim)+p.eps);
    threadgroup float norm[128];
    for (uint d=lane; d<p.dim; d+=32) {
        float w = load_x(key ? kw : qw,d,p.norm_ty);
        norm[d] = rounded_x(val[d/32] * scale * w, p.norm_ty);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=lane; i<p.pairs; i+=32) {
        uint a = p.interleaved ? 2*i : i, b = a + (p.interleaved ? 1 : p.pairs);
        float c=load_x(cosine,at*p.pairs+i,p.rope_ty), s=load_x(sine,at*p.pairs+i,p.rope_ty);
        store_x(out,dst+a,p.rope_ty,norm[a]*c-norm[b]*s);
        store_x(out,dst+b,p.rope_ty,norm[b]*c+norm[a]*s);
    }
    for (uint d=2*p.pairs+lane; d<p.dim; d+=32) store_x(out,dst+d,p.rope_ty,norm[d]);
}

kernel void q4_pending(
    constant Index& p [[buffer(0)]], device const uchar *x [[buffer(1)]],
    device const long *pos [[buffer(2)]], device const uint *cu [[buffer(3)]],
    device const long *slots [[buffer(4)]], device float *pending [[buffer(5)]],
    device float *history [[buffer(6)]],
    uint seq [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    uint begin = cu ? cu[seq] : seq, end = cu ? cu[seq+1] : seq+1;
    if (begin >= end || end > p.rows || d >= p.dim || ulong(slots[seq]) >= p.slots) return;
    uint last = uint(pos[end-1]);
    if (last >= p.max_pos) return;
    uint rem = (last+1)%p.ratio, idx=uint(slots[seq])*p.dim+d;
    if (history) {
        // Sequence i owns [cu[i]+i, cu[i+1]+i] including its initial sum.
        float running = uint(pos[begin]) % p.ratio ? pending[idx] : 0.0f;
        history[(begin + seq) * p.dim + d] = running;
        for (uint row = begin; row < end; ++row) {
            running += pooled_key(x, row, d, p);
            if ((uint(pos[row]) + 1) % p.ratio == 0) running = 0.0f;
            history[(row + seq + 1) * p.dim + d] = running;
        }
        pending[idx] = running;
        return;
    }
    float sum = rem > end-begin ? pending[idx] : 0.0f;
    for (uint r=end-min(end-begin,rem); r<end; ++r) sum += pooled_key(x,r,d,p);
    pending[idx] = sum;
}

struct Pages {
    uint seqs, pages, blocks, groups, dim, ratio, ty, heads, start, cols, k_start;
};
inline uint physical_group(device const uint *table, uint seq, uint group, constant Pages& p) {
    uint page = group/p.groups;
    if (seq >= p.seqs || page >= p.pages) return UINT_MAX;
    uint block = table[seq*p.pages+page];
    return block < p.blocks ? block*p.groups+group%p.groups : UINT_MAX;
}
kernel void q4_store(
    constant Pages& p [[buffer(0)]], device const uchar *src [[buffer(1)]],
    device uchar *cache [[buffer(2)]], device const long *pos [[buffer(3)]],
    device const uint *cu [[buffer(4)]], device const uint *table [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    long pos_row = pos[row];
    if (pos_row < 0 || d >= p.dim) return;
    ulong end = ulong(pos_row) + 1ul;
    if (end % ulong(p.ratio)) return;
    uint group = physical_group(table, seq_for(row, cu, p.seqs), uint(end / ulong(p.ratio) - 1ul), p);
    if (group != UINT_MAX) store_x(cache, ulong(group) * p.dim + d, p.ty, load_x(src, ulong(row) * p.dim + d, p.ty));
}

// Bound scratch memory by scoring a (Q-tile x K-chunk) directly against
// physical pages. Masked columns write -INFINITY so they sort after real keys.
kernel void q4_scores(
    constant Pages& p [[buffer(0)]], device const uchar *q [[buffer(1)]],
    device const uchar *cache [[buffer(2)]], device const long *pos [[buffer(3)]],
    device const uint *cu [[buffer(4)]], device const uint *table [[buffer(5)]],
    device float *scores [[buffer(6)]],
    uint2 id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = p.start + id.y, col = id.x;
    uint global_col = p.k_start + col;
    uint group = physical_group(table, seq_for(row, cu, p.seqs), global_col, p);
    long pos_row = pos[row];
    ulong visible = pos_row < 0 ? 0ul : (ulong(pos_row) + 1ul) / ulong(p.ratio);
    float score = -INFINITY;
    if (group != UINT_MAX && ulong(global_col) < visible) {
        score = 0;
        for (uint h = 0; h < p.heads; ++h) {
            float dot = 0;
            for (uint d = lane; d < p.dim; d += 32)
                dot = fma(load_x(q, (ulong(row) * p.heads + h) * p.dim + d, p.ty),
                          load_x(cache, ulong(group) * p.dim + d, p.ty), dot);
            score += max(simd_sum(dot), 0.0f);
        }
        score *= rsqrt(float(p.dim));
    }
    if (!lane) scores[ulong(id.y) * p.cols + col] = score;
}

// Four adjacent groups share a physical page. Reuse each key across the four
// heads and each query across four keys, preserving the scalar reduction order.
template <typename T>
inline float4 q4_score4(device const T *q, device const T *k) {
    float4 keys[4];
    for (uint i = 0; i < 4; ++i) {
        device const T *v = k + i * 32;
        keys[i] = float4(float(v[0]), float(v[128]), float(v[256]), float(v[384]));
    }
    float4 scores = 0;
    for (uint h = 0; h < 4; ++h) {
        float4 dots = 0;
        for (uint i = 0; i < 4; ++i)
            dots = fma(float4(float(q[h * 128 + i * 32])), keys[i], dots);
        scores += max(simd_sum(dots), 0.0f);
    }
    return scores * rsqrt(128.0f);
}

kernel void q4_scores_4x128(
    constant Pages& p [[buffer(0)]], device const uchar *q [[buffer(1)]],
    device const uchar *cache [[buffer(2)]], device const long *pos [[buffer(3)]],
    device const uint *cu [[buffer(4)]], device const uint *table [[buffer(5)]],
    device float *scores [[buffer(6)]],
    uint2 id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row = p.start + id.y, col = id.x * 16 + sg * 4;
    if (col >= p.cols) return;
    uint global_col = p.k_start + col;
    long position = pos[row];
    ulong visible = position < 0 ? 0ul : (ulong(position) + 1ul) / ulong(p.ratio);
    float4 score = -INFINITY;
    if (global_col < visible) {
        uint group = physical_group(table, seq_for(row, cu, p.seqs), global_col, p);
        if (group != UINT_MAX) {
            ulong qi = ulong(row) * 512 + lane, ki = ulong(group) * 128 + lane;
            if (p.ty == 0)
                score = q4_score4((device const half*)q + qi, (device const half*)cache + ki);
            else if (p.ty == 1)
                score = q4_score4((device const bfloat16_t*)q + qi, (device const bfloat16_t*)cache + ki);
            else
                score = q4_score4((device const float*)q + qi, (device const float*)cache + ki);
        }
    }
    if (!lane) {
        for (uint i = 0; i < 4 && col + i < p.cols; ++i)
            scores[ulong(id.y) * p.cols + col + i] = global_col + i < visible ? score[i] : -INFINITY;
    }
}

inline uint q4_float_to_sortable(float f) {
    uint u = as_type<uint>(f);
    uint mask = (u >> 31) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

inline bool q4_topk_before_desc(float score_a, uint index_a, float score_b, uint index_b) {
    return score_a > score_b || (score_a == score_b && index_a < index_b);
}

// 32-bit radix top-k selection per row (256 threads/row, ~3 KiB threadgroup memory).
// Avoids O(N log^2 N) full-row arg_sort_last_dim and power-of-2 padding on long contexts.
kernel void q4_radix_topk(
    constant uint *p [[buffer(0)]],
    device const float *scores [[buffer(1)]],
    device uint *indices_out [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint k_len = p[0];
    const uint topk = p[1];
    device const float *row_scores = scores + ulong(row) * k_len;
    device uint *row_out = indices_out + ulong(row) * topk;

    threadgroup uint s_count[256];
    threadgroup uint s_equal_count[256];
    threadgroup uint s_equal_prefix[256];
    threadgroup uint s_greater_total;
    threadgroup uint s_equal_needed;
    threadgroup atomic_uint s_greater_cursor;

    uint prefix = 0;
    uint prefix_val = 0;
    uint remaining_k = topk;

    for (int bit = 31; bit >= 0 && remaining_k > 0; --bit) {
        const uint bit_mask = 1u << uint(bit);
        uint local_count = 0;
        for (uint i = tid; i < k_len; i += 256) {
            uint sv = q4_float_to_sortable(row_scores[i]);
            if ((sv & prefix) == prefix_val && (sv & bit_mask)) {
                local_count++;
            }
        }
        uint sg_sum = simd_sum(local_count);
        if (lane == 0) s_count[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            uint v = lane < 8 ? s_count[lane] : 0;
            v = simd_sum(v);
            if (lane == 0) s_count[0] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ones_count = s_count[0];
        if (ones_count >= remaining_k) {
            prefix |= bit_mask;
            prefix_val |= bit_mask;
        } else {
            remaining_k -= ones_count;
            prefix |= bit_mask;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint threshold = prefix_val;
    const uint per_thread = (k_len + 255) / 256;
    const uint begin = tid * per_thread;
    const uint end = min(k_len, begin + per_thread);
    uint local_greater = 0;
    uint local_equal = 0;
    for (uint i = begin; i < end; ++i) {
        uint sv = q4_float_to_sortable(row_scores[i]);
        local_greater += (sv > threshold) ? 1u : 0u;
        local_equal += (sv == threshold) ? 1u : 0u;
    }
    s_count[tid] = local_greater;
    s_equal_count[tid] = local_equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint greater_total = 0;
        uint equal_total = 0;
        for (uint t = 0; t < 256; ++t) {
            greater_total += s_count[t];
            s_equal_prefix[t] = equal_total;
            equal_total += s_equal_count[t];
        }
        s_greater_total = greater_total;
        s_equal_needed = topk > greater_total ? (topk - greater_total) : 0u;
        atomic_store_explicit(&s_greater_cursor, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_equal_rank = 0;
    for (uint i = begin; i < end; ++i) {
        uint sv = q4_float_to_sortable(row_scores[i]);
        if (sv > threshold) {
            uint out = atomic_fetch_add_explicit(&s_greater_cursor, 1u, memory_order_relaxed);
            if (out < s_greater_total) row_out[out] = i;
        } else if (sv == threshold) {
            uint tie_rank = s_equal_prefix[tid] + local_equal_rank++;
            if (tie_rank < s_equal_needed) {
                row_out[s_greater_total + tie_rank] = i;
            }
        }
    }
}

// In-place streaming top-k merge for K-chunked Metal QSA prefill.
// Merges `running_k` existing global (score, index) pairs with `local_k`
// candidates from the current K-chunk starting at `k_start` in threadgroup
// memory (sort_len <= 4096 -> <= 32 KiB), preserving descending-score and
// ascending-global-index tie-breaking.
kernel void q4_merge_topk_chunk(
    constant uint *p [[buffer(0)]],
    device const float *chunk_scores [[buffer(1)]],
    device const uint *local_indices [[buffer(2)]],
    device float *running_scores [[buffer(3)]],
    device uint *running_indices [[buffer(4)]],
    threadgroup uchar *smem_raw [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint k_len = p[0];
    const uint k_start = p[1];
    const uint topk = p[2];
    const uint running_k = p[3];
    const uint local_k = p[4];
    const uint sort_len = p[5];
    const bool has_local = p[6] != 0;

    device const float *row_chunk_scores = chunk_scores + ulong(row) * k_len;
    device const uint *row_local_indices = local_indices + ulong(row) * local_k;
    device float *row_run_scores = running_scores + ulong(row) * topk;
    device uint *row_run_indices = running_indices + ulong(row) * topk;

    threadgroup float *s_scores = reinterpret_cast<threadgroup float*>(smem_raw);
    threadgroup uint *s_indices = reinterpret_cast<threadgroup uint*>(s_scores + sort_len);

    const uint total_cand = running_k + local_k;
    for (uint i = tid; i < sort_len; i += 256) {
        if (i < running_k) {
            s_scores[i] = row_run_scores[i];
            s_indices[i] = row_run_indices[i];
        } else if (i < total_cand) {
            const uint j = i - running_k;
            const uint local_idx = has_local ? row_local_indices[j] : j;
            if (local_idx < k_len) {
                s_scores[i] = row_chunk_scores[local_idx];
                s_indices[i] = k_start + local_idx;
            } else {
                s_scores[i] = -INFINITY;
                s_indices[i] = 0xffffffffu;
            }
        } else {
            s_scores[i] = -INFINITY;
            s_indices[i] = 0xffffffffu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint width = 2; width <= sort_len; width <<= 1) {
        for (uint stride = width >> 1; stride > 0; stride >>= 1) {
            for (uint i = tid; i < sort_len; i += 256) {
                const uint partner = i ^ stride;
                if (partner > i) {
                    const bool ascending = (i & width) == 0;
                    const bool i_before = q4_topk_before_desc(
                        s_scores[i], s_indices[i],
                        s_scores[partner], s_indices[partner]);
                    const bool partner_before = q4_topk_before_desc(
                        s_scores[partner], s_indices[partner],
                        s_scores[i], s_indices[i]);
                    const bool swap = ascending
                        ? (!i_before && partner_before)
                        : (i_before && !partner_before);
                    if (swap) {
                        const float score = s_scores[i];
                        const uint index = s_indices[i];
                        s_scores[i] = s_scores[partner];
                        s_indices[i] = s_indices[partner];
                        s_scores[partner] = score;
                        s_indices[partner] = index;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = tid; i < topk; i += 256) {
        row_run_scores[i] = s_scores[i];
        row_run_indices[i] = s_indices[i];
    }
}

// Match Candle's 2048-wide reduction tree. Each of the 256 threads
// folds columns 1024, 512 and 256 apart before sharing partial sums.
inline float ple_sum(thread const float *x, threadgroup float *scratch, uint tid, float eps, bool rms) {
    #pragma clang fp contract(off) reassociate(off)
    scratch[tid] = ((x[0]+x[4])+(x[2]+x[6])) + ((x[1]+x[5])+(x[3]+x[7]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) scratch[tid] += scratch[tid+128];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) scratch[tid] += scratch[tid+64];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float total = simd_sum(scratch[tid] + scratch[tid+32]);
        // Store the denominator before division to avoid contracting to rsqrt.
        if (tid == 0) scratch[0] = rms ? sqrt(total/2048.f + eps) : total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float result = scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

// One threadgroup per (token, hyper-connection). Keep the model's
// intermediate rounding boundaries, including the products before summing.
kernel void q4_ple_gate(
    constant uint *p [[buffer(0)]], device const uchar *key [[buffer(1)]],
    device const uchar *value [[buffer(2)]], device const uchar *query [[buffer(3)]],
    device const uchar *wk [[buffer(4)]], device const uchar *wq [[buffer(5)]],
    device const uchar *wc [[buffer(6)]], device uchar *gated [[buffer(7)]],
    device uchar *conv [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off) reassociate(off)
    uint groups = p[0], ty = p[1];
    float eps = as_type<float>(p[2]);
    uint base = row*2048 + tid, norm = (row%groups)*2048 + tid;
    uint vbase = (row/groups)*2048 + tid;
    threadgroup float scratch[256];
    float k[8], q[8], a[8], b[8];
    for (uint i=0; i<8; ++i) {
        k[i] = load_x(key, base+i*256, ty);
        q[i] = load_x(query, base+i*256, ty);
        a[i] = k[i]*k[i];
        b[i] = q[i]*q[i];
    }
    float krms = ple_sum(a, scratch, tid, eps, true);
    float qrms = ple_sum(b, scratch, tid, eps, true);
    for (uint i=0; i<8; ++i) {
        uint w = norm+i*256;
        float kn = rounded_x((k[i]/krms)*(1.f+load_x(wk,w,ty)),ty);
        float qn = rounded_x((q[i]/qrms)*(1.f+load_x(wq,w,ty)),ty);
        a[i] = rounded_x(kn*qn,ty);
    }
    float dot = rounded_x(ple_sum(a, scratch, tid, eps, false),ty);
    float d = rounded_x(dot * 0.02209708691207961f,ty);
    float mag = rounded_x(sqrt(max(abs(d),1e-6f)),ty);
    float gate = rounded_x((1.f/(1.f+exp(-sign(d)*mag))),ty);
    for (uint i=0; i<8; ++i) {
        b[i] = rounded_x(gate*load_x(value,vbase+i*256,ty),ty);
        store_x(gated,base+i*256,ty,b[i]);
        a[i] = b[i]*b[i];
    }
    float rms = ple_sum(a, scratch, tid, eps, true);
    for (uint i=0; i<8; ++i)
        store_x(conv,base+i*256,ty,(b[i]/rms)*(1.f+load_x(wc,norm+i*256,ty)));
}

// Prefill and verification read the full window without mutating slot history.
kernel void q4_ple_short_conv(
    constant uint *p [[buffer(0)]], device const uchar *x [[buffer(1)]],
    device const float *weights [[buffer(2)]], device uchar *out [[buffer(3)]],
    uint2 id [[thread_position_in_grid]]) {
    #pragma clang fp contract(off) reassociate(off)
    uint width=p[0], taps=p[1], dilation=p[2], ty=p[3];
    if (id.x>=width) return;
    float acc = 0.f;
    for (uint t=0; t<taps; ++t)
        acc += load_x(x,(id.y+t*dilation)*width+id.x,ty)*weights[id.x*taps+t];
    float z = rounded_x(acc,ty);
    store_x(out,id.y*width+id.x,ty,z*(1.f/(1.f+exp(-z))));
}

kernel void q4_ple(
    constant uint *p [[buffer(0)]], device const uchar *x [[buffer(1)]],
    device const float *weights [[buffer(2)]], device uchar *state [[buffer(3)]],
    device const long *slots [[buffer(4)]], device uchar *out [[buffer(5)]],
    uint2 id [[thread_position_in_grid]]) {
    uint c=id.x, row=id.y, width=p[0], taps=p[1], dilation=p[2], len=p[3], ty=p[4];
    if(c>=width || ulong(slots[row])>=p[5]) return;
    uint base=uint(slots[row])*len*width+c, i=row*width+c;
    float val=load_x(x,i,ty);
    float sum=val*weights[c*taps+taps-1];
    for(uint t=0;t+1<taps;++t)
        sum=fma(load_x(state,base+t*dilation*width,ty),weights[c*taps+t],sum);
    sum=rounded_x(sum,ty);
    store_x(out,i,ty,sum/(1.0f+exp(-sum)));
    for(uint t=1;t<len;++t) store_x(state,base+(t-1)*width,ty,load_x(state,base+t*width,ty));
    if(len) store_x(state,base+(len-1)*width,ty,val);
}

// GGML Q8_0 block layout, 32 signed bytes preceded by an FP16 scale.
// Compute the integer values using the unrounded scale like GGML.
kernel void flash_store_q8_0(
    constant uint *p [[buffer(0)]], device const uchar *k [[buffer(1)]],
    device const uchar *v [[buffer(2)]], device uchar *kc [[buffer(3)]],
    device uchar *vc [[buffer(4)]], device const long *slots [[buffer(5)]],
    uint2 id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (ulong(slots[id.y])>=p[1]) return;
    uint src=(id.y*p[0]+id.x)*32+lane;
    ulong dst=(ulong(slots[id.y])*p[0]+id.x)*34;
    for (uint i=0; i<2; ++i) {
        float x=load_x(i ? v : k,src,p[2]);
        float scale=simd_max(abs(x))/127.0f;
        device uchar *block=(i ? vc : kc)+dst;
        if (!lane) *(device half*)block=half(scale);
        float value=scale>0 ? round(x*(1.0f/scale)) : 0;
        block[lane+2]=as_type<uchar>(char(clamp(value,-127.0f,127.0f)));
    }
}

inline float read_kv(device const uchar *data, ulong index, uint type) {
    if (type != 3) return load_x(data, index, type);
    device const uchar *block=data+(index/32)*34;
    return float(*(device const half*)block)*float(as_type<char>(block[2+index%32]));
}

struct Attention {
    uint heads, kv, dim, page_size, pages, blocks, seqs, topk, ratio;
    uint ty, cache_ty, window;
    float scale, cap;
    uint has_cu;
};

// Four independent online softmax accumulators. Consecutive lanes read
// adjacent dimensions of a single K/V head. No attention matrix or
// dequantized copy of the cache is materialized.
template<uint D, uint Cache>
kernel void flash_indexed_impl(
    constant Attention& p [[buffer(0)]],
    device const uchar *query [[buffer(1)]], device const uchar *keys [[buffer(2)]],
    device const uchar *values [[buffer(3)]], device const uint *table [[buffer(4)]],
    device const uint *lens [[buffer(5)]], device const uint *cu [[buffer(6)]],
    device const uint *selected [[buffer(7)]], device const uint *positions [[buffer(8)]],
    device uchar *out [[buffer(9)]], uint2 id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint dim = D ? D : p.dim;
    const uint cache_ty = D ? Cache : p.cache_ty;
    uint row=id.x, head=id.y, seq=p.has_cu ? seq_for(row,cu,p.seqs) : row;
    if(seq>=p.seqs) return;
    uint ctx=lens[seq], kh=head/(p.heads/p.kv);
    uint remaining=p.has_cu ? cu[seq+1]-row-1 : 0;
    if (ctx>ulong(p.pages)*p.page_size || remaining>ctx) return;
    uint end=p.topk ? min(ctx,positions[row]+1) : ctx-remaining;
    uint start=p.window && end>p.window ? end-p.window : 0;
    uint base=(row*p.heads+head)*dim;
    uint visible=end/p.ratio, count=min(visible,p.topk);
    uint total=p.topk ? count*p.ratio+end%p.ratio : end-start;
    float q[D ? D/32 : 8], acc[D ? D/32 : 8]={};
    for (uint j=0;j<dim/32;++j) q[j]=load_x(query,base+j*32+lane,p.ty);
    float mx=-INFINITY, sum=0;
    #pragma unroll 4
    for (uint i=sg; i<total; i+=4) {
        uint pos=start+i;
        if (p.topk) {
            if (i<count*p.ratio) {
                uint group=selected[row*p.topk+i/p.ratio];
                if (group>=visible) continue;
                pos=group*p.ratio+i%p.ratio;
            } else pos=visible*p.ratio+i-count*p.ratio;
        }
        if(pos<start || pos>=end || pos/p.page_size>=p.pages) continue;
        uint block=table[seq*p.pages+pos/p.page_size];
        if(block>=p.blocks) continue;
        ulong at=((ulong(block)*p.page_size+pos%p.page_size)*p.kv+kh)*dim+lane;
        float dot=0;
        for(uint j=0;j<dim/32;++j) dot=fma(q[j],read_kv(keys,at+j*32,cache_ty),dot);
        float score=simd_sum(dot)*p.scale;
        if(p.cap>0) score=p.cap*tanh(score/p.cap);
        float next=max(mx,score);
        float alpha=exp(mx-next), prob=exp(score-next);
        for(uint j=0;j<dim/32;++j)
            acc[j]=fma(prob,read_kv(values,at+j*32,cache_ty),alpha*acc[j]);
        sum=fma(alpha,sum,prob);
        mx=next;
    }
    threadgroup float partial[4*(D ? D : 256)], maxes[4], sums[4];
    if(!lane) { maxes[sg]=mx; sums[sg]=sum; }
    for(uint j=0;j<dim/32;++j) partial[sg*dim+32*j+lane]=acc[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    float m=max(max(maxes[0],maxes[1]),max(maxes[2],maxes[3]));
    float factor[4], denom=0;
    for (uint i=0;i<4;++i) {
        factor[i]=sums[i]>0 ? exp(maxes[i]-m) : 0;
        denom+=factor[i]*sums[i];
    }
    for(uint d=lane;d<dim;d+=32) {
        float y=0;
        for(uint i=0;i<4;++i) y+=partial[i*dim+d]*factor[i];
        store_x(out,base+d,p.ty,denom>0 ? y/denom : 0);
    }
}

typedef decltype(flash_indexed_impl<0,0>) indexed_t;
template [[host_name("flash_indexed")]] kernel indexed_t flash_indexed_impl<0,0>;
template [[host_name("flash_indexed_f16_128")]] kernel indexed_t flash_indexed_impl<128,0>;
template [[host_name("flash_indexed_bf16_128")]] kernel indexed_t flash_indexed_impl<128,1>;
template [[host_name("flash_indexed_f32_128")]] kernel indexed_t flash_indexed_impl<128,2>;
template [[host_name("flash_indexed_q8_128")]] kernel indexed_t flash_indexed_impl<128,3>;
template [[host_name("flash_indexed_f16_256")]] kernel indexed_t flash_indexed_impl<256,0>;
template [[host_name("flash_indexed_bf16_256")]] kernel indexed_t flash_indexed_impl<256,1>;
template [[host_name("flash_indexed_f32_256")]] kernel indexed_t flash_indexed_impl<256,2>;
template [[host_name("flash_indexed_q8_256")]] kernel indexed_t flash_indexed_impl<256,3>;

// Preserve the intermediate product rounding of broadcast_mul followed by add.
kernel void q4_hc_write(
    constant uint *p [[buffer(0)]], device const uchar *x [[buffer(1)]],
    device const uchar *block [[buffer(2)]], device const uchar *gate [[buffer(3)]],
    device uchar *out [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p[0]) return;
    uint branch = i/p[2], row = branch/p[1], ty = p[3];
    float product = load_x(block, row*p[2]+i%p[2], ty) * load_x(gate, branch, ty);
    store_x(out, i, ty, load_x(x,i,ty) + rounded_x(product,ty));
}

// Keep the RMS denominator in its own tensor. Metal can otherwise
// contract division by sqrt to a reciprocal sqrt with different rounding.
kernel void q4_gdn_sigmoid(
    constant uint *p [[buffer(0)]], device const uchar *x [[buffer(1)]],
    device const uchar *z [[buffer(2)]], device const uchar *w [[buffer(3)]],
    device const float *rms [[buffer(4)]], device uchar *out [[buffer(5)]],
    uint at [[thread_position_in_grid]]) {
    #pragma clang fp contract(off) reassociate(off)
    float gate=1.f/(1.f+exp(-load_x(z,at,p[1])));
    float v=load_x(x,at,p[0])/rms[at/128];
    v*=load_x(w,at%128,p[2]);
    store_x(out,at,p[0],v*gate);
}

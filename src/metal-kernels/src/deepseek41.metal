// DeepSeek V4.1 Flash. One position at a time, with scheduler-owned page IDs.
// The state contains four residual streams. The previous sublayer's pre-mix
// is consumed before applying the new post-mix.
#include "gguf_utils.metal"
namespace ds41 {
constant constexpr uint D = 5120;
constant constexpr uint B = 256;

inline float sum256(float x, uint t, threadgroup float *partial) {
    x = simd_sum(x);
    if (!(t % 32)) partial[t / 32] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = simd_sum(t % 32 < 8 ? partial[t % 32] : 0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}
inline float sigmoid(float x) { return 1.f / (1.f + exp(-x)); }
inline float rms(float ss, uint n) { return rsqrt(ss / n + 1.e-20f); }
inline uint slot(device const uint *pages, uint p) { return pages[p / 64] * 64 + p % 64; }

inline float scaled_fp8(uint b, uint sc) {
    uint a = b & 127, e = a >> 3;
    float v = ldexp(float((a & 7) + (e ? 8 : 0)), int(max(e, 1u)) - 10);
    float scale = as_type<float>(sc ? sc << 23 : 0x00400000u);
    return (b & 128 ? -v : v) * scale;
}

inline float unpack(device const uchar *w, uint kind, uint j) {
    switch (kind) {
    case 0:
        return ((device const float *)w)[j];
    case 1:
        return ((device const half *)w)[j];
    case 30:
        return as_type<float>(uint(((device const ushort *)w)[j]) << 16);
    case 8:
        return dequant_q8_0((device const block_q8_0 *)w + j / 32, j % 32);
    case 12:
        return dequant_q4_K((device const block_q4_K *)w + j / 256, j % 256);
    case 13:
        return dequant_q5_K((device const block_q5_K *)w + j / 256, j % 256);
    case 14:
        return dequant_q6_K((device const block_q6_K *)w + j / 256, j % 256);
    case 20: {
        device const auto &b = ((device const block_iq4_nl *)w)[j / 32];
        return float(b.d) * kvalues_iq4nl[(b.qs[j % 16] >> (j % 32 >= 16 ? 4 : 0)) & 15];
    }
    default: { // E4M3 row followed by eight E8M0 scales.
        return scaled_fp8(w[j], w[256 + j / 32]);
    }
    }
}

kernel void embed(device const uchar *w, device float *h, device float *pre, constant uint2 &p,
                  uint j [[thread_position_in_grid]]) {
    float v = unpack(w, p.x, p.y * D + j);
    for (uint l = 0; l < 4; ++l)
        h[l * D + j] = v;
    if (j < 4) pre[j] = j == 0;
}
kernel void rows(device const uchar *packet, device float *x, constant uint &kind,
                 uint j [[thread_position_in_grid]]) {
    x[j] = unpack(packet + 272 * (j / 256), kind, j % 256);
}
kernel void inject(device float *h, device const float *kv, device const float *weight,
                   uint t [[thread_index_in_threadgroup]], uint l [[threadgroup_position_in_grid]]) {
    threadgroup float partial[8];
    float a = 0, b = 0, c = 0;
    for (uint j = l * D + t; j < (l + 1) * D; j += B) {
        a += h[j] * h[j];
        b += kv[j] * kv[j];
        c += h[j] * kv[j] * weight[j];
    }
    a = sum256(a, t, partial);
    b = sum256(b, t, partial);
    c = sum256(c, t, partial);
    float z = c * rms(a, D) * rms(b, D) * rsqrt(float(D));
    float gate = sigmoid(copysign(sqrt(max(abs(z), 1.e-6f)), z));
    for (uint j = t; j < D; j += B)
        h[l * D + j] += gate * kv[4 * D + j];
}

kernel void dense(device const uchar *w, device const float *x, device float *y, constant uint4 &p,
                  uint t [[thread_index_in_simdgroup]], uint row [[threadgroup_position_in_grid]]) {
    float v = 0;
    uint off = row / p.z * p.y;
    for (uint j = t; j < p.y; j += 32)
        v += x[off + j] * unpack(w, p.x, row * p.y + j);
    v = simd_sum(v);
    if (!t) y[p.w + row] = v;
}

kernel void norm(device const float *h, device const float *weight, device const float *pre,
                 device float *out, constant uint2 &p, uint t [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    float v[20], ss = 0;
    for (uint j = t; j < p.x; j += B) {
        float a = 0;
        if (p.y) {
            for (uint l = 0; l < 4; l++)
                a += pre[l] * h[l * p.x + j];
        } else
            a = h[j];
        v[j / B] = a;
        ss += a * a;
    }
    float inv = rms(sum256(ss, t, partial), p.x);
    for (uint j = t; j < p.x; j += B)
        out[j] = v[j / B] * inv * weight[j];
}

kernel void project(device const float *h, device const float *w, device float *mix,
                    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    float dot = 0;
    for (uint j = t; j < 4 * D; j += B)
        dot += h[j] * (row == 24 ? h[j] : w[row * 4 * D + j]);
    dot = sum256(dot, t, partial);
    if (!t) mix[row] = dot;
}
kernel void sinkhorn(device float *mix, device const float *bias, device const float *s,
                     uint t [[thread_index_in_simdgroup]]) {
    float v = mix[t % 24] * rms(mix[24], 4 * D) * s[min(t / 4, 2u)] + bias[t % 24];
    float peak = max(v, simd_shuffle_xor(v, 1));
    peak = max(peak, simd_shuffle_xor(peak, 2));
    float a = exp(v - peak);
    for (uint i = 0; i < 20; ++i) {
        float row = a + simd_shuffle_xor(a, 1);
        row += simd_shuffle_xor(row, 2);
        a = i ? a / (row + 1.e-6f) : a / row + 1.e-6f;
        ushort b = 8 + t % 4;
        float col =
            simd_shuffle(a, b) + simd_shuffle(a, b + 4) + simd_shuffle(a, b + 8) + simd_shuffle(a, b + 12);
        a /= col + 1.e-6f;
    }
    if (t < 24) mix[t] = t < 4 ? sigmoid(v) + 1.e-6f : t < 8 ? 2 * sigmoid(v) : a;
}
kernel void post(device float *h, device const float *mix, device const float *y, device const float *routed,
                 device const float *weights, constant uint &count, uint j [[thread_position_in_grid]]) {
    float v = y[j];
    for (uint i = 0; i < count; i++)
        v += routed[i * D + j] * weights[i];
    float old[4];
    for (uint l = 0; l < 4; l++)
        old[l] = h[l * D + j];
    for (uint l = 0; l < 4; l++) {
        float x = mix[4 + l] * v;
        for (uint k = 0; k < 4; k++)
            x += old[k] * mix[8 + 4 * k + l];
        h[l * D + j] = x;
    }
}

// Emulate E4M3 and E2M1 rounding, including round-to-nearest-even ties.
inline float e4m3(float x) {
    float step = exp2(max(-9.f, floor(log2(max(abs(x), 1.f / 512))) - 3.f));
    return clamp(rint(x / step) * step, -448.f, 448.f);
}
inline float round8(float x) {
    float s = exp2(ceil(log2(max(simd_max(abs(x)), 1.e-4f) / 448.f)));
    return e4m3(x / s) * s;
}
inline float round4(float x, bool index) {
    float peak = abs(x);
    for (uint m = 8; m; m >>= 1)
        peak = max(peak, simd_shuffle_xor(peak, m));
    if (index) peak = max(peak, simd_shuffle_xor(peak, 16));
    float s = index ? exp2(ceil(log2(max(peak / 6, 1.e-30f)))) : e4m3(max(peak / 6, 1.f / 512));
    float a = abs(x / s);
    return copysign(s * (a <= .25f    ? 0.f
                         : a < .75f   ? .5f
                         : a <= 1.25f ? 1.f
                         : a < 1.75f  ? 1.5f
                         : a <= 2.5f  ? 2.f
                         : a < 3.5f   ? 3.f
                         : a <= 5     ? 4.f
                                      : 6.f),
                    x);
}
inline float rotate(float x, int j, int pos, bool yarn) {
    if (j < 0) return x;
    float k = j / 2;
    float f = pow(yarn ? 160000.f : 10000.f, -k / 32.f);
    if (yarn) {
        float lo = floor(32 * log(65536.f / (32 * 6.2831853f)) / log(160000.f));
        float hi = ceil(32 * log(65536.f / 6.2831853f) / log(160000.f));
        f *= 1.f - .9375f * saturate((k - lo) / (hi - lo));
    }
    float other = simd_shuffle_xor(x, 1);
    return x * cos(pos * f) + (j % 2 ? other : -other) * sin(pos * f);
}
// Modes: local key, compressed key, index key/query, attention query.
kernel void rope(device const float *x, device float *out, constant uint4 &p,
                 uint j [[thread_position_in_grid]]) {
    bool index = p.x == 2;
    float v = rotate(x[j], index ? int(j % 128) - 64 : int(j % 512) - 448, p.y, p.z != 0);
    out[p.w + j] = p.x == 0 ? round8(v) : p.x == 3 ? v : round4(v, index);
}

kernel void pair(device float *kv, device const float *gate, device float *history, constant uint2 &p,
                 uint j [[thread_position_in_grid]]) {
    device float *pair = history + 1024 * (p.x / 2);
    if (p.y)
        kv[j] += (pair[j] - kv[j]) * sigmoid(pair[512 + j] - gate[j]);
    else {
        pair[j] = kv[j];
        pair[512 + j] = gate[j];
    }
}
// The layer-20 shortlist contains logical blocks of eight keys, before
// translation through the request's physical page table.
constant constexpr uint BlockWidth = 8;
inline uint key_index(device const uint *blocks, uint i) {
    return blocks ? blocks[i / BlockWidth] * BlockWidth + i % BlockWidth : i;
}
kernel void rank(device const float *q, device const float *weights, device const float *keys,
                 device const uint *pages, device uint *scores, device const uint *blocks,
                 constant uint2 &p, uint i [[threadgroup_position_in_grid]],
                 uint t [[thread_index_in_simdgroup]]) {
    uint logical = key_index(p.y ? blocks : nullptr, i);
    uint k = slot(pages, (logical + 1) * p.x - 1) * 128;
    float v = 0;
    for (uint h = 0; h < 32; h++) {
        float dot = 0;
        for (uint j = t; j < 128; j += 32)
            dot += q[128 * h + j] * keys[k + j];
        v += max(simd_sum(dot), 0.f) * weights[h];
    }
    uint bits = as_type<uint>(v);
    if (!t) scores[i] = bits ^ (bits >> 31 ? ~0u : 0x80000000u);
}
// Select the threshold by binary radix counts. Resolve ties in logical
// order, using the same selection for individual keys and block maxima.
inline void select_top(device const uint *scores, device uint *pick, device const uint *blocks,
                       uint n, uint count, uint t, threadgroup uint *sums) {
    uint prefix = 0, left = count;
    for (uint b = 1u << 31; b; b >>= 1) {
        uint matches = 0;
        for (uint i = t; i < n; i += B)
            matches += ((scores[i] & (-b)) == (prefix | b));
        uint group_count = simd_sum(matches);
        if (!(t % 32)) sums[t / 32] = group_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint total = simd_sum(t % 32 < 8 ? sums[t % 32] : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (total >= left)
            prefix |= b;
        else
            left -= total;
    }
    // Scan two counts per tile (greater, equal) packed into one uint.
    // Only 256 lanes contribute, so neither half can overflow.
    uint used = 0, lane = t % 32;
    for (uint base = 0; base < n && used < count; base += B) {
        uint i = base + t;
        uint s = i < n ? scores[i] : 0;
        uint flags = i < n ? uint(s > prefix) + (uint(s == prefix) << 16) : 0;
        uint before = simd_prefix_exclusive_sum(flags);
        if (lane == 31) sums[t / 32] = before + flags;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint group = lane < 8 ? sums[lane] : 0;
        before += simd_shuffle(simd_prefix_exclusive_sum(group), t / 32);
        uint total = simd_sum(group);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint ties = before >> 16;
        if (flags && (s > prefix || ties < left))
            pick[used + (before & 65535) + min(ties, left)] = key_index(blocks, i);
        uint taken = min(left, total >> 16);
        used += (total & 65535) + taken;
        left -= taken;
    }
}

kernel void select(device const uint *scores, device uint *pick, device const uint *blocks,
                   constant uint2 &p, uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint sums[8];
    select_top(scores, pick, p.y ? blocks : nullptr, p.x, 512, t, sums);
}

kernel void shortlist(device const uint *scores, device uint *maxima, device uint *blocks,
                      constant uint2 &p, uint t [[thread_index_in_threadgroup]]) {
    uint last = (p.x - 1) / BlockWidth;
    for (uint b = t; b < last; b += B) {
        uint best = scores[b * BlockWidth];
        for (uint j = 1; j < BlockWidth; ++j)
            best = max(best, scores[b * BlockWidth + j]);
        maxima[b] = best;
    }
    // Pin the newest block, even when partially filled or low scoring.
    if (!t) maxima[last] = ~0u;
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint sums[8];
    select_top(maxima, blocks, nullptr, last + 1, p.y, t, sums);
}

kernel void attention(device const float *q, device const float *window, device const float *keys,
                      device const uint *pages, device const uint *pick, device const float *sink,
                      device float *out, constant uint4 &p, uint t [[thread_index_in_threadgroup]],
                      uint h [[threadgroup_position_in_grid]]) {
    // Draft rows attend to the committed prefix and all five proposal
    // positions, without publishing those temporary keys to the KV pool.
    uint pos = p.x, ratio = p.y;
    bool draft = p.z != 0;
    uint end = draft ? p.w : pos + 1;
    uint win = min(128u, end), n = draft ? 5 : (ratio ? (pos + 1) / ratio : 0);
    uint len = win + min(n, 512u);
    threadgroup uint offsets[640];
    threadgroup float scores[640], partial[8];
    for (uint i = t; i < len; i += B) {
        if (i < win)
            offsets[i] = slot(pages, end - win + i) * 512;
        else if (draft)
            offsets[i] = (i - win) * 512;
        else {
            uint logical = ((n > 512 ? pick[i - win] : i - win) + 1) * ratio - 1;
            offsets[i] = slot(pages, logical) * 512;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak = sink[h];
    for (uint i = t / 32; i < len; i += 8) {
        device const float *key = (i < win ? window : keys) + offsets[i];
        float dot = 0;
        for (uint j = t % 32; j < 512; j += 32)
            dot += q[512 * h + j] * key[j];
        dot = simd_sum(dot) * .044194173824f;
        if (!(t % 32)) scores[i] = dot;
        peak = max(peak, dot);
    }
    if (!(t % 32)) partial[t / 32] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = simd_max(partial[t % 8]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float den = 0;
    for (uint i = t; i < len; i += B) {
        scores[i] = exp(scores[i] - peak);
        den += scores[i];
    }
    den = sum256(den, t, partial) + exp(sink[h] - peak);
    float2 acc = 0;
    for (uint i = 0; i < len; i++) {
        device const float *k = (i < win ? window : keys) + offsets[i] + t;
        acc += float2(k[0], k[B]) * scores[i];
    }
    out[512 * h + t] = round8(acc.x / den);
    out[512 * h + t + B] = round8(rotate(acc.y / den, int(t + B) - 448, -int(pos), ratio != 0));
}

kernel void route(device const float *scores, device const float *bias, device uint *ids,
                  device float *weights, constant uint &n, uint t [[thread_index_in_threadgroup]]) {
    threadgroup float val[512];
    threadgroup uint id[512];
    float r = t < n ? scores[t] : 0.f;
    float raw = sqrt(r > 20 ? r : r < -10 ? exp(r) : log(1.f + exp(r)));
    float v = t < n ? raw + bias[t] : -INFINITY;
    uint count = n == 128 ? 3 : 6;
    for (uint i = 0; i < count; i++) {
        val[t] = v;
        id[t] = t;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 256; d; d >>= 1) {
            if (t < d && val[t + d] > val[t]) {
                val[t] = val[t + d];
                id[t] = id[t + d];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == id[0]) {
            ids[i] = t;
            weights[i] = raw;
            v = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    if (!t) {
        float sum = 1.e-20f;
        for (uint i = 0; i < count; i++)
            sum += weights[i];
        for (uint i = 0; i < count; i++)
            weights[i] *= 1.5f / sum;
    }
}
kernel void glu(device float *gate, device const float *up, uint j [[thread_position_in_grid]]) {
    float g = min(gate[j], 10.f);
    gate[j] = g * sigmoid(g) * clamp(up[j], -10.f, 10.f);
}

// DSpark-3 context input is the mean of the four incoming residuals
// immediately before each of target layers 37, 38 and 39.
kernel void tap(device const float *h, device float *taps, constant uint &layer,
                uint j [[thread_position_in_grid]]) {
    taps[layer * D + j] = .25f * (h[j] + h[D + j] + h[2 * D + j] + h[3 * D + j]);
}

kernel void hidden(device const float *h, device const float *pre, device float *y,
                   uint j [[thread_position_in_grid]]) {
    float v = 0;
    for (uint i = 0; i < 4; i++)
        v += h[i * D + j] * pre[i];
    y[j] = v;
}

// GGML MXFP4 stores one E8M0 scale then 16 split-half E2M1 codes.
// The original checkpoint stores adjacent nibbles and a separate scale plane.
constant float e2m1[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
kernel void draft_expert(device const uchar *bank, device const float *x, device const uint *ids,
                         device float *y, constant uint4 &p, uint t [[thread_index_in_simdgroup]],
                         uint job [[threadgroup_position_in_grid]]) {
    uint n = p.x, c = p.y, r = job / n, row = job % n;
    uint blocks = n * c / 32;
    device const uchar *w = bank + ids[r] * (blocks * 17);
    float sum = 0;
    for (uint j = t; j < c; j += 32) {
        uint b = (row * c + j) / 32;
        uint sc = p.z == 39 ? w[17 * b] : w[blocks * 16 + b];
        uint byte = p.z == 39 ? w[17 * b + 1 + t % 16] : w[16 * b + t / 2];
        uint code = byte >> (p.z == 39 ? 4 * (t / 16) : 4 * (t % 2));
        float scale = as_type<float>(sc ? sc << 23 : 0x00400000u);
        float weight = (code & 8 ? -scale : scale) * e2m1[code & 7];
        sum += weight * x[(p.w ? 0 : r * c) + j];
    }
    sum = simd_sum(sum);
    if (!t) y[job] = sum;
}

kernel void draft_fp8(device const uchar *w, device const float *x, device float *y, constant uint4 &p,
                      uint t [[thread_index_in_simdgroup]], uint row [[threadgroup_position_in_grid]]) {
    uint n = p.x, c = p.y;
    float sum = 0;
    for (uint j = t; j < c; j += 32) {
        uint sc = w[n * c + (row / 32) * (c / 32) + j / 32];
        sum += x[(row / p.z) * c + j] * scaled_fp8(w[row * c + j], sc);
    }
    sum = simd_sum(sum);
    if (!t) y[p.w + row] = sum;
}

// Original FP8 matrices use one E8M0 scale per 32x32 tile, after
// the entire codes plane. Each transition vector has 256 components.
inline float markov_value(device const uchar *w, uint kind, uint n, uint row, uint j) {
    if (kind == 100) return scaled_fp8(w[row * 256 + j], w[n * 256 + (row / 32) * 8 + j / 32]);
    return unpack(w, kind, row * 256 + j);
}

// Only the Markov transition depends on the previous proposal. Keep the
// chain on the GPU and reduce each vocabulary row in one SIMD group.
kernel void markov(device const uchar *emb, device const uchar *head, device const uint *chain,
                   device float *logits, constant uint4 &p, uint t [[thread_index_in_simdgroup]],
                   uint row [[threadgroup_position_in_grid]]) {
    float v = 0;
    for (uint j = t; j < 256; j += 32)
        v += markov_value(emb, p.x, p.w, chain[p.z], j) * markov_value(head, p.y, p.w, row, j);
    v = simd_sum(v);
    if (!t) logits[row] += v;
}
kernel void pick(device const float *logits, device const float *hidden, device const float *conf,
                 device const uchar *emb, device uint *chain, device float *confidence, constant uint4 &p,
                 uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint ids[256];
    threadgroup float partial[8];
    uint best = t;
    for (uint j = t + 256; j < p.z; j += 256)
        if (logits[j] > logits[best]) best = j;
    ids[t] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 128; d; d >>= 1) {
        if (t < d) {
            uint a = ids[t], b = ids[t + d];
            if (logits[b] > logits[a] || (logits[a] == logits[b] && b < a)) ids[t] = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float v = conf[D + t] * markov_value(emb, p.x, p.z, chain[p.y], t);
    for (uint j = t; j < D; j += 256)
        v += hidden[j] * conf[j];
    v = sum256(v, t, partial);
    if (!t) {
        chain[p.y + 1] = ids[0];
        confidence[p.y] = sigmoid(v);
    }
}
} // namespace ds41

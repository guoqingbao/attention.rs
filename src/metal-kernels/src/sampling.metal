#include <metal_stdlib>
using namespace metal;

// Each row has its own key. Counters depend on token position only, so a
// subset of a mixed batch produces the same draws as individual calls.
inline uint4 philox_draw(uint2 key, uint counter) {
    uint4 c = uint4(counter, 0, 0, 0);
    constexpr uint2 m = uint2(0xD2511F53u, 0xCD9E8D57u);
    #pragma unroll
    for (uint i = 0; i < 10; ++i) {
        uint2 hi = mulhi(c.xz, m);
        uint2 lo = c.xz * m;
        c = uint4(hi.y ^ c.y ^ key.x, lo.y, hi.x ^ c.w ^ key.y, lo.x);
        key += uint2(0x9E3779B9u, 0xBB67AE85u);
    }
    return c;
}

inline float4 gumbel(uint4 bits) {
    // At the upper tail, forming 1-q in float can round to exactly one.
    // Use the first two terms of -log(1-q) there to retain all 32 bits.
    float4 q = (float4(bits) + 0.5f) * 0x1p-32f;
    float4 u = (float4(~bits) + 0.5f) * 0x1p-32f;
    return -log(select(-log(u), q + 0.5f * q * q, q < 0.0005f));
}

struct Winner {
    float logit;
    float noise;
    uint token;
};

constexpr constant uint masked = 0xffffffffu;
constexpr constant uint invalid = 0xfffffffeu;

// Compare differences so even a very small temperature breaks logit ties.
// Keep the two components separate until the final comparison.
inline Winner better_draw(Winner a, Winner b, float temperature) {
    if (a.token == invalid || b.token == masked) return a;
    if (b.token == invalid || a.token == masked) return b;
    float gap = (b.logit - a.logit) / temperature;
    float threshold = a.noise - b.noise;
    return gap > threshold || (gap == threshold && b.token < a.token) ? b : a;
}

inline Winner best_draw(Winner w, float temperature, uint lane) {
    #pragma unroll
    for (uint delta = 16; delta; delta >>= 1) {
        Winner other = {simd_shuffle_down(w.logit, delta),
                        simd_shuffle_down(w.noise, delta),
                        simd_shuffle_down(w.token, delta)};
        if (lane < delta) w = better_draw(w, other, temperature);
    }
    return w;
}

// One SIMD group per 128 logits. The row descriptor contains the source
// row index, temperature bits and a 64-bit Philox key.
kernel void sample_full_tiles(
    device const float *logits [[buffer(0)]],
    device Winner *partials [[buffer(1)]],
    constant uint4 *rows [[buffer(2)]],
    constant uint &vocab [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint tile = group.x * 4 + simd;
    uint tiles = (vocab + 127) / 128;
    if (tile >= tiles) return;
    uint4 row = rows[group.y];
    float temperature = as_type<float>(row.y);
    float4 noise = gumbel(philox_draw(row.zw, tile * 32 + lane));
    Winner w = {0, 0, masked};
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint id = tile * 128 + i * 32 + lane;
        if (id >= vocab) continue;
        float x = logits[row.x * vocab + id];
        // Test the bits explicitly, even with Metal fast math enabled.
        uint bits = as_type<uint>(x);
        if (bits == 0xff800000u) continue;
        uint token = (bits & 0x7fffffffu) >= 0x7f800000u ? invalid : id;
        w = better_draw(w, Winner{x, noise[i], token}, temperature);
    }
    w = best_draw(w, temperature, lane);
    if (lane == 0) partials[group.y * tiles + tile] = w;
}

kernel void sample_full_finish(
    device const Winner *partials [[buffer(0)]],
    device uint *tokens [[buffer(1)]],
    constant uint4 *rows [[buffer(2)]],
    constant uint &tiles [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    float temperature = as_type<float>(rows[row].y);
    Winner w = {0, 0, masked};
    for (uint i = lane; i < tiles; i += 32)
        w = better_draw(w, partials[row * tiles + i], temperature);
    w = best_draw(w, temperature, lane);
    if (lane == 0) tokens[row] = w.token;
}

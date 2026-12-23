#include <metal_stdlib>
using namespace metal;

struct Candidate {
    float score;
    uint token;
};

// Lower token IDs win ties, including masked (-infinity) logits.
inline Candidate best_candidate(Candidate a, Candidate b) {
    return b.score > a.score || (b.score == a.score && b.token < a.token) ? b : a;
}

inline Candidate group_best(Candidate c) {
    float score = simd_max(c.score);
    uint token = simd_min(c.score == score ? c.token : 0xffffffffu);
    return {score, token};
}

// One SIMD group selects up to 64 winners from 256 adjacent logits.
// Each lane retains eight candidates, so no full-vocabulary sort is needed.
kernel void vocab_topk_tiles(
    device const float *logits [[buffer(0)]],
    device Candidate *out [[buffer(1)]],
    constant uint &vocab [[buffer(2)]],
    constant uint &k [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles = (vocab + 255) / 256;
    const uint tile = group.x * 4 + simd;
    if (tile >= tiles) return;
    const Candidate empty = {-INFINITY, 0xffffffffu};
    Candidate values[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        const uint token = tile * 256 + 32 * i + lane;
        values[i] = token < vocab ? Candidate{logits[group.y * vocab + token], token} : empty;
    }
    for (uint rank = 0; rank < k; ++rank) {
        Candidate local = empty;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) local = best_candidate(local, values[i]);
        Candidate winner = group_best(local);
        if (lane == 0) out[(group.y * tiles + tile) * k + rank] = winner;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            if (values[i].token == winner.token) values[i] = empty;
        }
    }
}

// Each lane owns one sorted list. Advance only the winning lane.
kernel void vocab_topk_merge(
    device const Candidate *in [[buffer(0)]],
    device Candidate *out [[buffer(1)]],
    device float *scores [[buffer(2)]],
    device uint *ids [[buffer(3)]],
    constant uint &lists [[buffer(4)]],
    constant uint &k [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint list = group.x * 32 + lane;
    const uint base = (group.y * lists + list) * k;
    const uint dst = (group.y * ((lists + 31) / 32) + group.x) * k;
    uint head = 0;
    Candidate local = list < lists ? in[base] : Candidate{-INFINITY, 0xffffffffu};
    for (uint rank = 0; rank < k; ++rank) {
        Candidate winner = group_best(local);
        if (lane == 0) {
            if (lists <= 32) {
                scores[dst + rank] = winner.score;
                ids[dst + rank] = winner.token;
            } else {
                out[dst + rank] = winner;
            }
        }
        if (rank + 1 < k && local.token == winner.token && list < lists) {
            local = in[base + ++head];
        }
    }
}

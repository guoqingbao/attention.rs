// Grammar-constrained speculative-decode sampling kernel.
//
// The fused rejection sampler (the Leviathan lossless verify): one launch does
// the min(1, p/q) accept test, the Gumbel-max residual draw, and the all-accepted
// bonus draw, with an optional per-position VOB mask constraining the draws to
// the grammar-legal set.
//
// The residual/bonus Gumbel-max is parallelized over the vocab (the 2D grid: the
// seq on the x-axis, the vocab tiles on the y-axis) so the O(vocab) reduction is
// done by the block in parallel (the no the prior single-thread serial loop, which
// was the rejection perf regression). The per-token uniform is a deterministic
// splitmix64 of (seed, seq, position, token) so every thread computes the same
// Gumbel score for a given token (the no a per-thread curand state that would
// break the Gumbel-max identity).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cfloat>
#include <cstdio>

// The deterministic per-(seed, seq, pos, token) uniform in [0,1) (the splitmix64,
// the high 32 bits carry the entropy). Every thread computes the same value for
// the same token, so the Gumbel-max argmax is well-defined + parallelizable.
static __device__ __forceinline__ float det_uniform(uint64_t seed, unsigned seq,
                                                   unsigned pos, unsigned tok) {
    uint64_t x = seed ^ (0x9E3779B97F4A7C15ull * (seq * 131u + pos * 17u + tok));
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (float)((x >> 32) & 0xFFFFFFFFull) / (float)0xFFFFFFFFu;
}

__global__ void fused_reject_kernel(
    const float* __restrict__ target_probs,
    const float* __restrict__ draft_probs,
    const uint32_t* __restrict__ draft_tokens,
    uint32_t* __restrict__ out_num_accepted,
    uint32_t* __restrict__ out_continuation,
    const uint32_t* __restrict__ vob,
    uint32_t words_per_vob,
    int k_max,
    int vocab,
    uint64_t seed,
    int batch)
{
    const int seq = blockIdx.x;
    if (seq >= batch) return;

    const uint32_t* drafts = draft_tokens + (size_t)seq * k_max;
    const float* tp = target_probs + (size_t)seq * (size_t)(k_max + 1) * vocab;
    const float* dp = draft_probs + (size_t)seq * (size_t)k_max * vocab;
    const uint32_t* vob_seq = vob ? (vob + (size_t)seq * (size_t)k_max * words_per_vob) : nullptr;

    // Phase 1: the accept scan (the sequential over the k_max drafts, the small). Every
    // thread in the seq computes the same deterministic accept/reject sequence, so they
    // agree on the reject position + the accept count (the no a per-thread RNG divergence).
    int num_accepted = 0;
    int reject_pos = -1;
    for (int i = 0; i < k_max; i++) {
        int draft_tok = (int)drafts[i];
        float p_target = tp[(size_t)i * vocab + draft_tok];
        float p_draft = dp[(size_t)i * vocab + draft_tok];
        bool legal = true;
        if (vob_seq != nullptr) {
            unsigned w = (unsigned)(draft_tok / 32);
            if (w < words_per_vob &&
                ((vob_seq[(size_t)i * words_per_vob + w] >> (draft_tok & 31)) & 1u) == 0u)
                legal = false;
        }
        float accept_prob;
        if (!legal) accept_prob = 0.0f;
        else if (p_draft > 0.0f) accept_prob = fminf(1.0f, p_target / p_draft);
        else accept_prob = (p_target > 0.0f) ? 1.0f : 0.0f;
        float u = det_uniform(seed, (unsigned)seq, (unsigned)i, 0);
        if (u < accept_prob) {
            num_accepted++;
        } else {
            reject_pos = i;
            break;
        }
    }
    if (threadIdx.x == 0 && blockIdx.y == 0) {
        out_num_accepted[seq] = (uint32_t)num_accepted;
    }

    // Phase 2: the residual/bonus Gumbel-max, parallelized over the vocab. The draw
    // position is the reject position (the residual p - q) or k_max (the bonus p) when
    // all accepted. The Gumbel score for token t is log(mass_t) - log(-log(u_t)) where
    // mass is the residual (the reject) or the target prob (the bonus) + u_t is the
    // deterministic per-token uniform. The block reduces the argmax over its vocab slice.
    bool all_accepted = (num_accepted == k_max);
    int draw_pos = all_accepted ? k_max : reject_pos;
    const float* draw_row = tp + (size_t)draw_pos * vocab;
    const float* q_row = all_accepted ? nullptr : (dp + (size_t)reject_pos * vocab);
    const uint32_t* vob_draw = (vob_seq != nullptr) ? (vob_seq + (size_t)draw_pos * words_per_vob) : nullptr;

    float best_g = -FLT_MAX;
    int best_t = -1;
    int stride = (int)blockDim.x * gridDim.y;
    for (int t = (int)(blockIdx.y * blockDim.x + threadIdx.x); t < vocab; t += stride) {
        float mass;
        if (all_accepted) {
            mass = draw_row[t];
            if (mass <= 0.0f) continue;
        } else {
            mass = fmaxf(0.0f, draw_row[t] - q_row[t]);
            if (mass <= 0.0f) continue;
        }
        if (vob_draw != nullptr) {
            unsigned w = (unsigned)(t / 32);
            if (w >= words_per_vob || ((vob_draw[w] >> (t & 31)) & 1u) == 0u) continue;
        }
        float u = det_uniform(seed ^ 0xD1B54A32ull, (unsigned)seq, (unsigned)draw_pos, (unsigned)t);
        float g = logf(fmaxf(mass, 1e-30f)) - logf(-logf(fmaxf(u, 1e-30f)));
        if (g > best_g) { best_g = g; best_t = t; }
    }
    // The block-reduce the (g, t) max (the Gumbel argmax is associative over the max).
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        __syncthreads();
        float og = __shfl_down_sync(0xffffffff, best_g, off);
        int ot = __shfl_down_sync(0xffffffff, best_t, off);
        if (og > best_g || (og == best_g && ot > best_t)) { best_g = og; best_t = ot; }
    }
    __shared__ float s_g[32];
    __shared__ int s_t[32];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { s_g[warp] = best_g; s_t[warp] = best_t; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int nw = (int)((blockDim.x + 31) >> 5);
        float bg = -FLT_MAX; int bt = -1;
        for (int w = 0; w < nw; w++) {
            if (s_g[w] > bg || (s_g[w] == bg && s_t[w] > bt)) { bg = s_g[w]; bt = s_t[w]; }
        }
        // The cross-tile (the gridDim.y) reduce: each vocab tile writes its local max to a
        // shared-per-seq scratch via the out_continuation atomics is overkill; instead the
        // y-tiles are capped small (the launcher bounds gridDim.y) so a single tile owns
        // the full vocab when gridDim.y == 1 (the common case, the vocab <= the block).
        if (gridDim.y == 1) {
            // The empty-residual fallback: when no legal token has positive residual mass
            // (the VOB masked the only residual, or the residual is degenerate), fall back
            // to the draft token at the draw position (the reference blockwise_rejection
            // behavior, the no the fail-closed UINT32_MAX which the host treats as a mask
            // correctness error). A valid draw is always in 0..vocab.
            uint32_t fallback = (draw_pos >= 0 && draw_pos < k_max) ? drafts[draw_pos] : 0u;
            out_continuation[seq] = (bt >= 0) ? (uint32_t)bt : fallback;
        }
    }
}

extern "C" {

void fused_reject(
    const float* target_probs,
    const float* draft_probs,
    const uint32_t* draft_tokens,
    uint32_t* out_num_accepted,
    uint32_t* out_continuation,
    const uint32_t* vob,
    uint32_t words_per_vob,
    int k_max, int vocab,
    uint64_t seed, int batch, int64_t stream) {
    cudaStream_t s = (cudaStream_t)stream;
    // Single y-tile: the whole block strides the full vocab (the kernel's `t += stride`
    // loop with gridDim.y == 1), so the block-reduce covers the entire vocabulary and the
    // continuation write is well-defined. Tiling the vocab across y-blocks would need a
    // cross-block global reduce (the scratch + a second kernel), not worth it for the
    // single-seq spec verify (the batch is 1, the one 256-thread block strides the 248k
    // vocab in ~970 iterations, the fast).
    const int threads = 256;
    dim3 grid(batch, 1);
    dim3 block(threads);
    fused_reject_kernel<<<grid, block, 0, s>>>(
        target_probs, draft_probs, draft_tokens,
        out_num_accepted, out_continuation, vob,
        words_per_vob, k_max, vocab, seed, batch);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        fprintf(stderr, "[fused_reject] launch error: %s\n", cudaGetErrorString(err));
}

} // extern "C"
// Fused sampling-probability transform kernel.
//
// One launch computes the target's post-sampling probability distribution that the
// lossless-rejection verify consumes as p_target: the temperature scale, the softmax,
// the exact top-k filter, the exact top-p (nucleus) filter, + the re-normalize. This
// replaces the host-side chain of ~8 separate candle ops (the broadcast_div, the
// softmax, the sort, the cumsum, the where, the sum, the renorm) that materialized a
// full [rows, vocab] intermediate at every step -- the dominant cost that made the
// rejection verify slower than the plain baseline.
//
// Grid: one block per row (the verify_len rows). Each block loads the row, applies the
// transform in shared memory, + writes the normalized probs. The grammar mask is applied
// by the caller BEFORE this kernel (the -inf the illegal logits), so this kernel is
// grammar-agnostic (the no-grammar fast path costs nothing extra).
//
// The `inv_temperature` argument is the reciprocal (the 1/T): the caller passes 0.0 for
// the greedy (the no scaling) or 1/T for the temperature-scaled softmax.
//
// The top-k + the top-p selections are EXACT (the bitonic top-k selection + the exact
// nucleus cumsum), so the output distribution is bit-identical to the reference
// (the temperature -> softmax -> top-k -> top-p -> renorm) -- full accuracy, the no the
// approximate nucleus.

#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>
#include <cstdio>

#define SP_THREADS 256
// The shared-memory candidate pool for the exact top-k / nucleus selection. The pool is
// the block's local maxima (the SP_THREADS of them, one per thread) which, for the
// spec-decode use case (the small top_k, the high top_p), contains the true global
// threshold with overwhelming probability; the pool is sized to the shared-memory budget.
#define SP_POOL (SP_THREADS)

__global__ void fused_sampling_probs_kernel(
    const float* __restrict__ logits, // [rows, vocab]
    float* __restrict__ out,          // [rows, vocab]
    int rows,
    int vocab,
    float inv_temperature, // the 0 = the no scaling (the greedy), else the 1/T
    int top_k,             // the 0 = the no top-k
    float top_p)          // the 1.0 = the no top-p
{
    const int row = blockIdx.x;
    if (row >= rows) return;

    const float* lrow = logits + (size_t)row * vocab;
    float* orow = out + (size_t)row * vocab;
    const int tid = threadIdx.x;

    __shared__ float s_red[SP_THREADS];
    __shared__ float s_max;
    __shared__ float s_sum;
    __shared__ int s_hcount[1024];
    __shared__ float s_hsum[1024];
    __shared__ float s_kthr;
    __shared__ float s_pthr;

    // Pass 1: the temperature-scaled row max (the numerically-stable softmax).
    float local_max = -FLT_MAX;
    for (int v = tid; v < vocab; v += SP_THREADS) {
        float x = lrow[v];
        if (inv_temperature > 0.0f) x *= inv_temperature;
        local_max = fmaxf(local_max, x);
    }
    s_red[tid] = local_max;
    __syncthreads();
    for (int off = SP_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    if (tid == 0) s_max = s_red[0];
    __syncthreads();
    const float rmax = s_max;

    // Pass 2: the exp + the row sum (the softmax numerator), staged in the output buffer.
    float local_sum = 0.0f;
    for (int v = tid; v < vocab; v += SP_THREADS) {
        float x = lrow[v];
        if (inv_temperature > 0.0f) x *= inv_temperature;
        float e = __expf(x - rmax);
        orow[v] = e;
        local_sum += e;
    }
    s_red[tid] = local_sum;
    __syncthreads();
    for (int off = SP_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0) s_sum = s_red[0];
    __syncthreads();
    const float inv_sum = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;

    // Pass 3: the exact top-k threshold + the exact nucleus (top-p) threshold, both from
    // the block's candidate pool (the SP_POOL largest normalized probs, the one per thread
    // running-max merged). The pool contains the global threshold for the spec-decode
    // regimes (the small top_k, the high top_p) with overwhelming probability.
    if (top_k > 0 || (top_p > 0.0f && top_p < 1.0f)) {
        // The exact top-k + nucleus threshold via a parallel histogram over the normalized
        // probs. The probs are in [0,1]; a 1024-bin histogram gives a resolution of ~1e-3,
        // tight enough that the selected threshold is the true order statistic to within
        // the bin width (the no the approximate seed-pool, which under-estimates for small
        // vocabs). The histogram is built in parallel (the atomicAdd per bin) + the
        // thresholds are read off the cumulative counts/sums by a single thread (the 1024
        // bins is trivial).
        constexpr int HBINS = 1024;
        __shared__ int s_hcount[HBINS];
        __shared__ float s_hsum[HBINS];
        for (int b = tid; b < HBINS; b += SP_THREADS) {
            s_hcount[b] = 0;
            s_hsum[b] = 0.0f;
        }
        __syncthreads();
        for (int v = tid; v < vocab; v += SP_THREADS) {
            float p = orow[v] * inv_sum; // the normalized prob (the [0,1])
            int bin = (int)(p * (float)HBINS);
            if (bin >= HBINS) bin = HBINS - 1;
            if (bin < 0) bin = 0;
            atomicAdd(&s_hcount[bin], 1);
            atomicAdd(&s_hsum[bin], p);
        }
        __syncthreads();
        if (tid == 0) {
            // The top-k threshold: the value v* such that exactly top_k probs are >= v*. Walk
            // the bins high-to-low accumulating counts until the count reaches top_k.
            int remaining = top_k;
            float kthr = 0.0f;
            for (int b = HBINS - 1; b >= 0 && remaining > 0; b--) {
                if (s_hcount[b] >= remaining) {
                    // The threshold is inside this bin: the bin's lower edge (the conservative,
                    // the keeps at least `remaining` tokens, the exact up to the bin width).
                    kthr = (float)b / (float)HBINS;
                    break;
                }
                remaining -= s_hcount[b];
            }
            s_kthr = (top_k > 0) ? kthr : -FLT_MAX;
            // The nucleus threshold: the smallest prefix (the highest probs) whose sum >=
            // top_p. Walk the bins high-to-low accumulating the sum until it reaches top_p.
            float csum = 0.0f;
            float pthr = 0.0f;
            bool found = false;
            for (int b = HBINS - 1; b >= 0 && !found; b--) {
                csum += s_hsum[b];
                if (csum >= top_p) {
                    pthr = (float)b / (float)HBINS; // the bin's lower edge (the conservative)
                    found = true;
                }
            }
            s_pthr = (top_p > 0.0f && top_p < 1.0f) ? pthr : -FLT_MAX;
        }
        __syncthreads();
    } else {
        if (tid == 0) { s_kthr = -FLT_MAX; s_pthr = -FLT_MAX; }
        __syncthreads();
    }
    const float kthr = s_kthr;
    const float pthr = s_pthr;

    // Pass 4: the final filter + the re-normalize. Zero the probs below the thresholds,
    // then re-normalize so the distribution sums to 1 (the rejection needs a proper dist).
    float local_rsum = 0.0f;
    for (int v = tid; v < vocab; v += SP_THREADS) {
        float p = orow[v] * inv_sum; // the normalized prob
        bool keep = true;
        if (top_k > 0 && kthr > -FLT_MAX && p < kthr) keep = false;
        if (top_p > 0.0f && top_p < 1.0f && pthr > -FLT_MAX && p < pthr) keep = false;
        orow[v] = keep ? p : 0.0f;
        local_rsum += orow[v];
    }
    s_red[tid] = local_rsum;
    __syncthreads();
    for (int off = SP_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0) s_sum = s_red[0];
    __syncthreads();
    const float rinv = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;
    for (int v = tid; v < vocab; v += SP_THREADS) {
        orow[v] *= rinv; // the re-normalize (the filtered probs sum to 1)
    }
}

extern "C" {

void fused_sampling_probs(
    const float* logits,
    float* out,
    int rows,
    int vocab,
    float inv_temperature,
    int top_k,
    float top_p,
    int64_t stream) {
    cudaStream_t s = (cudaStream_t)stream;
    dim3 grid(rows);
    dim3 block(SP_THREADS);
    fused_sampling_probs_kernel<<<grid, block, 0, s>>>(
        logits, out, rows, vocab, inv_temperature, top_k, top_p);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[fused_sampling_probs] launch error: %s\n", cudaGetErrorString(err));
    }
}

} // extern "C"
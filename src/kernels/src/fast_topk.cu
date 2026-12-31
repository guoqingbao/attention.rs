/**
 * Fast parallel top-k selection kernel using radix-based filtering.
 *
 * Selects the k largest values from an array, returning their indices.
 * Algorithm:
 *   1. For short arrays (len <= topk or len <= 4096): bitonic-sort approach
 *   2. For longer arrays: radix-based bucket filtering
 *      - Iteratively process bits from MSB to LSB
 *      - Count elements in each bucket (parallel histogram)
 *      - Determine threshold bucket and recurse on remaining bits
 *      - Final pass collects indices of qualifying elements
 *
 * This is a reusable primitive for:
 *   - DSA lightning indexer top-k selection
 *   - DeepSeek V4 compressed-KV indexer
 *   - MoE expert routing (top-k experts)
 *   - Any future sparse attention token selection
 *
 * Grid: (batch_size, 1, 1)  — one block per batch element
 * Block: 256 threads
 *
 * API:
 *   fast_topk_select(scores, indices_out, batch, seq_len, topk, stream)
 *     scores:      [batch, seq_len] F32 input
 *     indices_out: [batch, topk]    I32 output (indices of top-k elements)
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <float.h>
#include <stdint.h>

#define TOPK_WARP_SIZE 32
#define TOPK_NUM_THREADS 256

__device__ __forceinline__ int topk_warp_reduce_sum_int(int val) {
#pragma unroll
    for (int mask = TOPK_WARP_SIZE / 2; mask >= 1; mask >>= 1)
        val += __shfl_xor_sync(0xffffffff, val, mask);
    return val;
}

__device__ __forceinline__ float topk_warp_reduce_max(float val) {
#pragma unroll
    for (int mask = TOPK_WARP_SIZE / 2; mask >= 1; mask >>= 1)
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    return val;
}

__device__ __forceinline__ float topk_warp_reduce_min(float val) {
#pragma unroll
    for (int mask = TOPK_WARP_SIZE / 2; mask >= 1; mask >>= 1)
        val = fminf(val, __shfl_xor_sync(0xffffffff, val, mask));
    return val;
}

/* ------------------------------------------------------------------ */
/*  Bitonic-sort-based top-k for small arrays (len <= 4096)           */
/*  Uses shared memory to hold all scores, sorts in-place, returns    */
/*  the top-k indices.                                                 */
/* ------------------------------------------------------------------ */

__global__ void fast_topk_bitonic_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ indices_out,
    const int seq_len,
    const int topk) {

    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const float* batch_scores = scores + (int64_t)batch_idx * seq_len;
    int32_t* batch_out = indices_out + (int64_t)batch_idx * topk;

    extern __shared__ char smem_raw[];
    float* s_vals = reinterpret_cast<float*>(smem_raw);
    int* s_idxs = reinterpret_cast<int*>(s_vals + seq_len);

    // Load scores and indices into shared memory
    for (int i = tid; i < seq_len; i += TOPK_NUM_THREADS) {
        s_vals[i] = batch_scores[i];
        s_idxs[i] = i;
    }
    __syncthreads();

    // Partial bitonic sort: only need top-k, so sort first topk rounds
    // Use iterative argmax + invalidation (efficient when topk << seq_len)
    __shared__ float thread_best[TOPK_NUM_THREADS];
    __shared__ int thread_best_idx[TOPK_NUM_THREADS];

    for (int route = 0; route < topk; ++route) {
        float best = -FLT_MAX;
        int best_idx = -1;
        for (int i = tid; i < seq_len; i += TOPK_NUM_THREADS) {
            if (s_idxs[i] < 0) continue;
            float v = s_vals[i];
            if (best_idx < 0 || v > best || (v == best && i < best_idx)) {
                best = v;
                best_idx = i;
            }
        }
        thread_best[tid] = best;
        thread_best_idx[tid] = best_idx;
        __syncthreads();

        for (int stride = TOPK_NUM_THREADS / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float other = thread_best[tid + stride];
                int other_idx = thread_best_idx[tid + stride];
                if (other_idx >= 0 &&
                    (thread_best_idx[tid] < 0 || other > thread_best[tid] ||
                     (other == thread_best[tid] && other_idx < thread_best_idx[tid]))) {
                    thread_best[tid] = other;
                    thread_best_idx[tid] = other_idx;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            int idx = thread_best_idx[0];
            batch_out[route] = idx;
            if (idx >= 0) s_idxs[idx] = -1;
        }
        __syncthreads();
    }
}

/* ------------------------------------------------------------------ */
/*  Radix-based top-k for large arrays                                 */
/*  Uses iterative bit inspection to narrow down candidates.           */
/*                                                                     */
/*  Key insight: float32 can be compared as uint32 after XOR with      */
/*  sign bit (IEEE 754 lexicographic ordering trick). This allows      */
/*  radix operations on floating point values.                         */
/* ------------------------------------------------------------------ */

__device__ __forceinline__ uint32_t float_to_sortable(float f) {
    uint32_t u = __float_as_uint(f);
    // If negative (MSB=1), flip all bits; else flip only sign bit
    uint32_t mask = (u >> 31) ? 0xFFFFFFFF : 0x80000000;
    return u ^ mask;
}

__device__ __forceinline__ bool topk_before_desc(
    float score_a, int index_a, float score_b, int index_b) {
    return score_a > score_b || (score_a == score_b && index_a < index_b);
}

// Parallel exclusive prefix over a block. Scratch is reused between scans.
template<int Threads>
__device__ __forceinline__ int qsa_prefix(int x, int *warp_sums) {
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int scan = x;
#pragma unroll
    for (int s = 1; s < 32; s *= 2) {
        int other = __shfl_up_sync(0xffffffff, scan, s);
        if (lane >= s)
            scan += other;
    }
    if (lane == 31)
        warp_sums[warp] = scan;
    __syncthreads();
    int prev = lane < warp ? warp_sums[lane] : 0;
#pragma unroll
    for (int s = Threads / 64; s; s >>= 1)
        prev += __shfl_xor_sync(0xffffffff, prev, s);
    prev = __shfl_sync(0xffffffff, prev, 0);
    __syncthreads();
    return scan - x + prev;
}

// Find the 512th score a byte at a time. Local warp histograms keep
// contention bounded when many scores have the same exponent.
template<int Threads>
__global__ void qsa_select_512(const float *scores, int32_t *ids, int capacity, const int64_t *positions,
                               int ratio) {
    constexpr int Warps = Threads / 32;
    // Long decode tiles fit in registers. Stream larger contexts and
    // short rows to keep register usage low for those launches.
    constexpr bool cached = Threads == 512;
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid / 32;
    const int n = positions ? max(0, min(capacity, int((positions[row] + 1) / ratio))) : capacity;
    ids += int64_t(row) * 512;
    scores += int64_t(row) * capacity;
    if (n <= 512) {
        for (int i = tid; i < n; i += Threads)
            ids[i] = i;
        return;
    }
    __shared__ int hist[Warps][256], sums[Warps], rank, count, first_tie;
    __shared__ unsigned key;
    if (!tid) {
        rank = 512;
        key = 0;
        count = 0;
        first_tie = INT_MAX;
    }
    unsigned regs[32];
    if constexpr (cached) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int i = tid + j * Threads;
            regs[j] = i < n ? float_to_sortable(scores[i]) : 0;
        }
    }
    unsigned prefix = 0, mask = 0;
    int remaining = 512;
#pragma unroll
    for (int bit = 24; bit >= 0; bit -= 8) {
#pragma unroll
        for (int j = 0; j < 8; j++)
            hist[j * (Threads / 256) + tid / 256][tid % 256] = 0;
        __syncthreads();
        auto tally = [&](unsigned x) {
            if ((x & mask) == prefix)
                atomicAdd(&hist[warp][255 - ((x >> bit) & 255)], 1);
        };
        if constexpr (cached) {
            #pragma unroll
            for (int j = 0; j < 32; ++j)
                tally(regs[j]);
        } else {
            for (int i = tid; i < n; i += Threads)
                tally(float_to_sortable(scores[i]));
        }
        __syncthreads();
        int freq = 0;
#pragma unroll
        for (int j = 0; j < Warps; j++)
            freq += tid < 256 ? hist[j][tid] : 0;
        int before = qsa_prefix<Threads>(freq, sums);
        if (before < remaining && before + freq >= remaining) {
            key = prefix | ((255u - tid) << bit);
            rank = remaining - before;
        }
        __syncthreads();
        prefix = key;
        remaining = rank;
        mask |= 255u << bit;
    }
    // Above-threshold entries are sorted by the following kernel. Ties at
    // the boundary must be selected in ascending source-index order.
    if constexpr (cached) {
        int greater = 0;
        #pragma unroll
        for (int j = 0; j < 32; ++j)
            greater += regs[j] > prefix;
        int start = qsa_prefix<Threads>(greater, sums);
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int i = tid + j * Threads;
            if (regs[j] > prefix)
                ids[start++] = i;
            if (regs[j] == prefix && remaining == 1)
                atomicMin(&first_tie, i);
        }
        __syncthreads();
        if (remaining == 1) {
            if (!tid) ids[511] = first_tie;
            return;
        }
    }
    int len = (n + Threads - 1) / Threads, begin = tid * len, end = min(n, begin + len);
    int ties = 0;
    for (int i = begin; i < end; i++) {
        unsigned x = float_to_sortable(scores[i]);
        if (!cached && x > prefix)
            ids[atomicAdd(&count, 1)] = i;
        ties += x == prefix;
    }
    int offset = qsa_prefix<Threads>(ties, sums);
    for (int i = begin; i < end && offset < remaining; i++) {
        if (float_to_sortable(scores[i]) == prefix)
            ids[512 - remaining + offset++] = i;
    }
}

// QSA selects 512 groups. Keep one candidate per thread and exchange
// within warps for the five smallest strides of each bitonic merge.
__global__ void qsa_sort_512(const float* scores, int32_t* indices, int capacity,
                             const int64_t* positions, int ratio) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const int count = positions ? min(512, int((positions[row] + 1) / ratio)) : 512;
    indices += (int64_t)row * 512;
    int idx = tid < count ? indices[tid] : INT_MAX;
    float score = tid < count ? scores[(int64_t)row * capacity + idx] : -FLT_MAX;
    __shared__ float values[512];
    __shared__ int ids[512];
    #pragma unroll
    for (int width = 2; width <= 512; width *= 2) {
        #pragma unroll
        for (int stride = width / 2; stride; stride /= 2) {
            int peer;
            float other;
            if (stride < 32) {
                peer = __shfl_xor_sync(0xffffffff, idx, stride);
                other = __shfl_xor_sync(0xffffffff, score, stride);
            } else {
                __syncthreads();
                values[tid] = score;
                ids[tid] = idx;
                __syncthreads();
                peer = ids[tid ^ stride];
                other = values[tid ^ stride];
            }
            const bool first = bool(tid & width) == bool(tid & stride);
            if (topk_before_desc(other, peer, score, idx) == first) {
                idx = peer;
                score = other;
            }
        }
    }
    indices[tid] = idx;
}

__global__ void fast_topk_sort_selected_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ indices,
    const int seq_len,
    const int topk,
    const int sort_len,
    const int64_t* __restrict__ positions,
    const int compress_ratio) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row_scores = scores + (int64_t)row * seq_len;
    int32_t* row_indices = indices + (int64_t)row * topk;
    const int valid_topk = positions == nullptr
        ? topk
        : max(0, min(topk, (int)((positions[row] + 1) / compress_ratio)));

    extern __shared__ char smem_raw[];
    float* s_scores = reinterpret_cast<float*>(smem_raw);
    int* s_indices = reinterpret_cast<int*>(s_scores + sort_len);

    for (int i = tid; i < sort_len; i += blockDim.x) {
        const bool valid = i < valid_topk;
        const int index = valid ? row_indices[i] : -1;
        s_indices[i] = valid ? index : 0x7fffffff;
        s_scores[i] = valid && index >= 0 ? row_scores[index] : -FLT_MAX;
    }
    __syncthreads();

    // Bitonic sorting network. Its comparator matches the legacy selector:
    // higher score first, then lower group index for exact ties.
    // Padding already has the lowest priority, so only sort the smallest
    // power of two covering the live prefix.
    int live_len = 1;
    while (live_len < valid_topk) live_len <<= 1;
    for (int width = 2; width <= live_len; width <<= 1) {
        for (int stride = width >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < live_len; i += blockDim.x) {
                const int partner = i ^ stride;
                if (partner > i) {
                    const bool ascending = (i & width) == 0;
                    const bool i_before = topk_before_desc(
                        s_scores[i], s_indices[i],
                        s_scores[partner], s_indices[partner]);
                    const bool partner_before = topk_before_desc(
                        s_scores[partner], s_indices[partner],
                        s_scores[i], s_indices[i]);
                    const bool swap = ascending
                        ? (!i_before && partner_before)
                        : (i_before && !partner_before);
                    if (swap) {
                        const float score = s_scores[i];
                        const int index = s_indices[i];
                        s_scores[i] = s_scores[partner];
                        s_indices[i] = s_indices[partner];
                        s_scores[partner] = score;
                        s_indices[partner] = index;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < topk; i += blockDim.x)
        row_indices[i] = s_indices[i];
}

__global__ void fast_topk_radix_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ indices_out,
    const int seq_len,
    const int topk,
    const int64_t* __restrict__ positions,
    const int compress_ratio) {

    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const float* batch_scores = scores + (int64_t)batch_idx * seq_len;
    int32_t* batch_out = indices_out + (int64_t)batch_idx * topk;

    const int valid_len = positions == nullptr
        ? seq_len
        : max(0, min(seq_len, (int)((positions[batch_idx] + 1) / compress_ratio)));
    const int effective_topk = min(topk, valid_len);
    // All visible groups fit. The following sort still establishes the
    // same score order (including the index tie-break) as radix selection.
    if (positions && valid_len <= topk) {
        for (int i = tid; i < valid_len; i += TOPK_NUM_THREADS)
            batch_out[i] = i;
        return;
    }

    constexpr int NUM_WARPS = TOPK_NUM_THREADS / TOPK_WARP_SIZE;

    extern __shared__ char smem_raw[];
    int* s_count = reinterpret_cast<int*>(smem_raw);  // [TOPK_NUM_THREADS]
    int* s_equal_count = s_count + TOPK_NUM_THREADS;
    int* s_equal_prefix = s_equal_count + TOPK_NUM_THREADS;
    int* s_state = s_equal_prefix + TOPK_NUM_THREADS;

    // Radix select: find the threshold value (the k-th largest)
    // Process bits from MSB (bit 31) to LSB (bit 0)
    // At each level, count how many values have the current bit = 1
    // If count >= remaining_k: keep only those with bit=1, else keep bit=0 group

    uint32_t prefix = 0;       // accumulated prefix mask
    uint32_t prefix_val = 0;   // accumulated prefix value
    int remaining_k = effective_topk;

    for (int bit = 31; bit >= 0 && remaining_k > 0; --bit) {
        uint32_t bit_mask = 1u << bit;

        // Count elements matching current prefix that have this bit = 1
        int local_count = 0;
        for (int i = tid; i < valid_len; i += TOPK_NUM_THREADS) {
            uint32_t sv = float_to_sortable(batch_scores[i]);
            if ((sv & prefix) == prefix_val) {
                if (sv & bit_mask) local_count++;
            }
        }

        // Warp reduction
        local_count = topk_warp_reduce_sum_int(local_count);
        int warp = tid / TOPK_WARP_SIZE;
        int lane = tid % TOPK_WARP_SIZE;
        if (lane == 0) s_count[warp] = local_count;
        __syncthreads();

        // Final reduction across warps
        if (warp == 0) {
            int v = (lane < NUM_WARPS) ? s_count[lane] : 0;
            v = topk_warp_reduce_sum_int(v);
            if (lane == 0) s_count[0] = v;
        }
        __syncthreads();

        int ones_count = s_count[0];

        // Decision: if ones_count >= remaining_k, top-k all have this bit = 1
        if (ones_count >= remaining_k) {
            prefix |= bit_mask;
            prefix_val |= bit_mask;
        } else {
            // Top-k spans both groups; the ones_count elements with bit=1
            // are guaranteed to be in top-k. Reduce remaining_k.
            remaining_k -= ones_count;
            prefix |= bit_mask;
            // prefix_val bit stays 0
        }
        __syncthreads();
    }

    // Keep tie handling deterministic. The argmax path picks the lowest
    // index when scores tie; preserving that matters for QSA rows with many
    // zero scores. Above-threshold candidates can be emitted in any order,
    // while threshold ties are selected by ascending index.
    uint32_t threshold_sortable = prefix_val;
    const int per_thread = (valid_len + TOPK_NUM_THREADS - 1) / TOPK_NUM_THREADS;
    const int begin = tid * per_thread;
    const int end = min(valid_len, begin + per_thread);
    int local_greater = 0;
    int local_equal = 0;
    for (int i = begin; i < end; ++i) {
        uint32_t sv = float_to_sortable(batch_scores[i]);
        local_greater += sv > threshold_sortable;
        local_equal += sv == threshold_sortable;
    }
    s_count[tid] = local_greater;
    s_equal_count[tid] = local_equal;
    __syncthreads();

    if (tid == 0) {
        int greater_total = 0;
        int equal_total = 0;
        for (int t = 0; t < TOPK_NUM_THREADS; ++t) {
            greater_total += s_count[t];
            s_equal_prefix[t] = equal_total;
            equal_total += s_equal_count[t];
        }
        s_state[0] = greater_total;
        s_state[1] = effective_topk - greater_total;
        s_state[2] = 0;
    }
    __syncthreads();

    int local_equal_rank = 0;
    for (int i = begin; i < end; ++i) {
        const uint32_t sv = float_to_sortable(batch_scores[i]);
        if (sv > threshold_sortable) {
            const int out = atomicAdd(&s_state[2], 1);
            if (out < s_state[0]) batch_out[out] = i;
        } else if (sv == threshold_sortable) {
            const int tie_rank = s_equal_prefix[tid] + local_equal_rank++;
            if (tie_rank < s_state[1])
                batch_out[s_state[0] + tie_rank] = i;
        }
    }

    for (int i = effective_topk + tid; i < topk; i += TOPK_NUM_THREADS)
        batch_out[i] = 0;
}


/* ------------------------------------------------------------------ */
/*  C API                                                              */
/* ------------------------------------------------------------------ */

extern "C" {

cudaError_t fast_topk_select(
    const float* scores,     // [batch, seq_len] F32
    int32_t* indices_out,    // [batch, topk]    I32
    int batch,
    int seq_len,
    int topk,
    int64_t stream_) {

    if (batch <= 0 || seq_len <= 0 || topk <= 0)
        return cudaErrorInvalidValue;
    if (topk > seq_len) topk = seq_len;

    const cudaStream_t stream = (cudaStream_t)stream_;

    if (topk == 512) {
        if (seq_len > 4096 && seq_len <= 16384)
            qsa_select_512<512><<<batch, 512, 0, stream>>>(scores, indices_out, seq_len, nullptr, 1);
        else
            qsa_select_512<256><<<batch, 256, 0, stream>>>(scores, indices_out, seq_len, nullptr, 1);
        auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        qsa_sort_512<<<batch, 512, 0, stream>>>(scores, indices_out, seq_len, nullptr, 1);
        return cudaGetLastError();
    }

    // Repeated argmax is efficient only for small k. QSA requests up to 512
    // groups; rescanning the row once per selected group becomes the dominant
    // cost even when the score row is only a few thousand entries. Use the
    // radix threshold selector for those rows and keep argmax for small-k
    // callers (such as MoE routing).
    size_t bitonic_smem = seq_len * (sizeof(float) + sizeof(int)) +
                          2 * TOPK_NUM_THREADS * sizeof(float);
    if (topk < 64 && bitonic_smem <= 48 * 1024 && seq_len <= 4096) {
        dim3 grid(batch);
        dim3 block(TOPK_NUM_THREADS);
        fast_topk_bitonic_kernel<<<grid, block, bitonic_smem, stream>>>(
            scores, indices_out, seq_len, topk);
    } else {
        // Large arrays: radix-based selection
        size_t radix_smem =
            (3 * TOPK_NUM_THREADS + 4) * sizeof(int);
        dim3 grid(batch);
        dim3 block(TOPK_NUM_THREADS);
        fast_topk_radix_kernel<<<grid, block, radix_smem, stream>>>(
            scores, indices_out, seq_len, topk, nullptr, 1);
        cudaError_t radix_status = cudaGetLastError();
        if (radix_status != cudaSuccess) return radix_status;

        if (topk >= 64) {
            int sort_len = 1;
            while (sort_len < topk) sort_len <<= 1;
            const size_t sort_smem = sort_len * (sizeof(float) + sizeof(int));
            fast_topk_sort_selected_kernel<<<batch, TOPK_NUM_THREADS, sort_smem, stream>>>(
                scores, indices_out, seq_len, topk, sort_len, nullptr, 1);
        }
    }

    return cudaGetLastError();
}

cudaError_t fast_topk_select_with_positions(
    const float* scores,
    int32_t* indices_out,
    int batch,
    int max_seq_len,
    int topk,
    const int64_t* positions,
    int compress_ratio,
    int64_t stream_) {
    if (scores == nullptr || indices_out == nullptr || positions == nullptr ||
        batch <= 0 || max_seq_len <= 0 || topk <= 0 || compress_ratio <= 0)
        return cudaErrorInvalidValue;

    const cudaStream_t stream = (cudaStream_t)stream_;
    if (topk == 512 && max_seq_len >= 512) {
        if (max_seq_len > 4096 && max_seq_len <= 16384)
            qsa_select_512<512><<<batch, 512, 0, stream>>>(scores, indices_out, max_seq_len, positions, compress_ratio);
        else
            qsa_select_512<256><<<batch, 256, 0, stream>>>(scores, indices_out, max_seq_len, positions, compress_ratio);
        auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        qsa_sort_512<<<batch, 512, 0, stream>>>(scores, indices_out, max_seq_len, positions, compress_ratio);
        return cudaGetLastError();
    }
    const size_t radix_smem = (3 * TOPK_NUM_THREADS + 4) * sizeof(int);
    fast_topk_radix_kernel<<<batch, TOPK_NUM_THREADS, radix_smem, stream>>>(
        scores, indices_out, max_seq_len, topk, positions, compress_ratio);
    cudaError_t radix_status = cudaGetLastError();
    if (radix_status != cudaSuccess) return radix_status;

    int sort_len = 1;
    while (sort_len < topk) sort_len <<= 1;
    const size_t sort_smem = sort_len * (sizeof(float) + sizeof(int));
    fast_topk_sort_selected_kernel<<<batch, TOPK_NUM_THREADS, sort_smem, stream>>>(
        scores, indices_out, max_seq_len, topk, sort_len, positions,
        compress_ratio);
    return cudaGetLastError();
}

__global__ void dflash_select_candidates_kernel(
    const float* __restrict__ hidden,
    const float* __restrict__ unary_logits,
    const uint32_t* __restrict__ candidate_ids,
    const float* __restrict__ predecessor_codebook,
    const float* __restrict__ successor_codebook,
    const uint32_t* __restrict__ anchor_token,
    uint32_t* __restrict__ selected_tokens,
    const int sequence_len,
    const int rank,
    const int topk) {

    // DFlash2 checkpoints use topk=16 and rank=256. Mapping one group of
    // threads to each candidate keeps the whole K-way edge score in one
    // launch while retaining enough lanes to reduce the rank dimension.
    const int tid = threadIdx.x;
    const int lanes_per_candidate = blockDim.x / topk;
    if (topk <= 0 || topk > 32 || lanes_per_candidate <= 0)
        return;

    extern __shared__ float partial_dots[];
    __shared__ uint32_t previous_token;
    if (tid == 0)
        previous_token = anchor_token[0];
    __syncthreads();

    for (int position = 0; position < sequence_len; ++position) {
        // Adjacent lanes read the same codebook row. Keep the serial
        // order of each partial sum, and reduce candidates in parallel.
        const int candidate = tid / lanes_per_candidate;
        const int lane = tid % lanes_per_candidate;
        if (candidate < topk) {
            const uint32_t previous = previous_token;
            const uint32_t token = candidate_ids[position * topk + candidate];
            const float* h = hidden + (int64_t)position * rank;
            const float* p = predecessor_codebook + (int64_t)previous * rank;
            const float* s = successor_codebook + (int64_t)token * rank;
            float dot = 0.f;
            for (int r = lane; r < rank; r += lanes_per_candidate)
                dot += h[r] * p[r] * s[r];
            partial_dots[lane * topk + candidate] = dot;
        }
        __syncthreads();
        if (tid < 32) {
            float score = -FLT_MAX;
            if (tid < topk) {
                float edge = 0.f;
                for (int j = 0; j < lanes_per_candidate; ++j)
                    edge += partial_dots[j * topk + tid];
                score = unary_logits[position * topk + tid] + edge;
            }
            const float best = __shfl_sync(0xffffffff, topk_warp_reduce_max(score), 0);
            const int winner = __ffs(__ballot_sync(0xffffffff, score == best)) - 1;
            if (tid == 0) {
                const uint32_t selected = candidate_ids[position * topk + max(0, winner)];
                selected_tokens[position] = selected;
                previous_token = selected;
            }
        }
        __syncthreads();
    }
}

cudaError_t dflash_select_candidates(
    const float* hidden,                // [sequence_len, rank]
    const float* unary_logits,          // [sequence_len, topk]
    const uint32_t* candidate_ids,      // [sequence_len, topk]
    const float* predecessor_codebook,  // [vocab_size, rank]
    const float* successor_codebook,    // [vocab_size, rank]
    const uint32_t* anchor_token,
    uint32_t* selected_tokens,          // [sequence_len]
    int sequence_len,
    int rank,
    int topk,
    int64_t stream_) {

    if (hidden == nullptr || unary_logits == nullptr || candidate_ids == nullptr ||
        predecessor_codebook == nullptr || successor_codebook == nullptr ||
        anchor_token == nullptr || selected_tokens == nullptr ||
        sequence_len <= 0 || rank <= 0 || topk <= 0 || topk > 32 ||
        topk > 256)
        return cudaErrorInvalidValue;

    const int lanes_per_candidate = 256 / topk;
    if (lanes_per_candidate <= 0)
        return cudaErrorInvalidValue;

    const cudaStream_t stream = (cudaStream_t)stream_;
    const size_t shared_bytes = 256 * sizeof(float);
    dflash_select_candidates_kernel<<<1, 256, shared_bytes, stream>>>(
        hidden,
        unary_logits,
        candidate_ids,
        predecessor_codebook,
        successor_codebook,
        anchor_token,
        selected_tokens,
        sequence_len,
        rank,
        topk);
    return cudaGetLastError();
}

}  // extern "C"

template <typename scalar_t>
__device__ __forceinline__ float dflash_to_float(scalar_t value);

#ifndef NO_BF16_KERNEL
template <>
__device__ __forceinline__ float dflash_to_float<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}
#endif

template <>
__device__ __forceinline__ float dflash_to_float<__half>(__half value) {
    return __half2float(value);
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t dflash_from_float(float value);

#ifndef NO_BF16_KERNEL
template <>
__device__ __forceinline__ __nv_bfloat16 dflash_from_float<__nv_bfloat16>(float value) {
    return __float2bfloat16(value);
}
#endif

template <>
__device__ __forceinline__ __half dflash_from_float<__half>(float value) {
    return __float2half(value);
}

template <typename scalar_t>
__global__ void dflash_grouped_conv_kernel(
    const scalar_t* __restrict__ hidden,
    const scalar_t* __restrict__ delta,
    const scalar_t* __restrict__ base_kernel,
    scalar_t* __restrict__ output,
    int sequence_len,
    int hidden_size,
    int num_groups,
    int group_size,
    int taps,
    int block_size,
    int side) {

    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = sequence_len * hidden_size;
    if (index >= total)
        return;

    const int position = index / hidden_size;
    const int channel = index % hidden_size;
    const int group = channel / group_size;
    const int local_position = position % block_size;
    float value = 0.0f;

    for (int tap = 0; tap < taps; ++tap) {
        const float base = dflash_to_float(
            base_kernel[((side * taps + tap) * hidden_size) + channel]);
        const float dynamic = dflash_to_float(
            delta[(position * taps + tap) * num_groups + group]);
        if (tap == 0 || local_position >= tap) {
            const int source_position = position - tap;
            value += (base + dynamic) *
                dflash_to_float(hidden[source_position * hidden_size + channel]);
        }
    }
    output[index] = dflash_from_float<scalar_t>(value);
}

template <typename scalar_t>
cudaError_t dflash_grouped_conv_launch(
    const void* hidden,
    const void* delta,
    const void* base_kernel,
    void* output,
    int sequence_len,
    int hidden_size,
    int num_groups,
    int group_size,
    int taps,
    int block_size,
    int side,
    int64_t stream_) {

    if (hidden == nullptr || delta == nullptr || base_kernel == nullptr ||
        output == nullptr || sequence_len <= 0 || hidden_size <= 0 ||
        num_groups <= 0 || group_size <= 0 || taps <= 0 || block_size <= 0 ||
        side < 0 || side > 1 || num_groups * group_size != hidden_size)
        return cudaErrorInvalidValue;

    const int threads = 256;
    const int blocks = (sequence_len * hidden_size + threads - 1) / threads;
    dflash_grouped_conv_kernel<scalar_t><<<blocks, threads, 0, (cudaStream_t)stream_>>>(
        (const scalar_t*)hidden,
        (const scalar_t*)delta,
        (const scalar_t*)base_kernel,
        (scalar_t*)output,
        sequence_len,
        hidden_size,
        num_groups,
        group_size,
        taps,
        block_size,
        side);
    return cudaGetLastError();
}

extern "C" {

#ifndef NO_BF16_KERNEL
cudaError_t dflash_grouped_conv_bf16(
    const void* hidden,
    const void* delta,
    const void* base_kernel,
    void* output,
    int sequence_len,
    int hidden_size,
    int num_groups,
    int group_size,
    int taps,
    int block_size,
    int side,
    int64_t stream_) {
    return dflash_grouped_conv_launch<__nv_bfloat16>(
        hidden, delta, base_kernel, output, sequence_len, hidden_size,
        num_groups, group_size, taps, block_size, side, stream_);
}
#else
cudaError_t dflash_grouped_conv_bf16(
    const void*,
    const void*,
    const void*,
    void*,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int64_t) {
    return cudaErrorNotSupported;
}
#endif

cudaError_t dflash_grouped_conv_f16(
    const void* hidden,
    const void* delta,
    const void* base_kernel,
    void* output,
    int sequence_len,
    int hidden_size,
    int num_groups,
    int group_size,
    int taps,
    int block_size,
    int side,
    int64_t stream_) {
    return dflash_grouped_conv_launch<__half>(
        hidden, delta, base_kernel, output, sequence_len, hidden_size,
        num_groups, group_size, taps, block_size, side, stream_);
}

}  // extern "C"

#undef TOPK_WARP_SIZE
#undef TOPK_NUM_THREADS

// The Qwen4 DFlash2 graph uses a 2048-token window and eight draft rows.
// Keep the BF16 scale and mask rounding, and Candle's lane reduction order.
#ifndef NO_BF16_KERNEL
__global__ void dflash_masked_softmax(const __nv_bfloat16* scores, const __nv_bfloat16* bias,
                                      __nv_bfloat16* out, float scale) {
    constexpr int cols = 2056;
    const int row = blockIdx.x, lane = threadIdx.x;
    const int base = row * cols + lane;
    const int mask = (row % 8) * cols + lane;
    const float factor = __bfloat162float(__float2bfloat16(scale));
    float x[65], mx = -INFINITY;
    #pragma unroll
    for (int j = 0; j < 65; ++j) {
        x[j] = -INFINITY;
        if (32 * j + lane < cols) {
            auto scaled = __float2bfloat16(__bfloat162float(scores[base + 32*j]) * factor);
            x[j] = __bfloat162float(__hadd(scaled, bias[mask + 32*j]));
        }
        mx = fmaxf(mx, x[j]);
    }
    #pragma unroll
    for (int step = 16; step; step >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, step));
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 65; ++j) {
        x[j] = expf(x[j] - mx);
        sum += x[j];
    }
    #pragma unroll
    for (int step = 16; step; step >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, step);
    float inv = 1.f / sum;
    #pragma unroll
    for (int j = 0; j < 65; ++j)
        if (32*j + lane < cols)
            out[base + 32*j] = __float2bfloat16(x[j] * inv);
}
#endif

extern "C" int dflash_softmax_bf16(const void* scores, const void* bias, void* out,
                                    int rows, float scale, int64_t stream) {
#ifndef NO_BF16_KERNEL
    dflash_masked_softmax<<<rows, 32, 0, (cudaStream_t)stream>>>(
        static_cast<const __nv_bfloat16*>(scores), static_cast<const __nv_bfloat16*>(bias),
        static_cast<__nv_bfloat16*>(out), scale);
    return cudaGetLastError();
#else
    return cudaErrorNotSupported;
#endif
}

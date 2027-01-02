/**
 * @brief CUDA kernel for GPU-accelerated top-k/top-p sampling with softmax.
 * Copyright (c) 2025, Guoqing Bao.  All rights reserved.
 *
 * This kernel performs efficient sampling from logits by:
 *  - Stage A: Tiled local top-k extraction per vocabulary chunk
 *  - Stage B: Parallel top-k reduction, softmax, top-p filtering, and sampling
 * Uses Philox RNG for deterministic, reproducible sampling across runs.
 * Supports float32, float16, and bfloat16 input logits.
 *
 * This CUDA kernel is developed for xInfer (vLLM.rs) project:
 * https://github.com/guoqingbao/attention.rs/tree/main/src/kernels/src/gpu_sampling.cu
 *
 * @details
 * - Hierarchical selection followed by one sampling block per row.
 * - Supports top-k values of 32, 64, 128, or 256 via template instantiation.
 * - Uses CUB block radix sort for efficient in-block sorting.
 * - Temperature scaling and top-p (nucleus) sampling within top-k.
 * - Philox4x32-10 PRNG for reproducible sampling with (seed, token_pos) keys.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "gpu_sampling.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <math_constants.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// Helper to convert from input type to float
template<typename T>
__device__ __forceinline__ float to_float(T x);

template<>
__device__ __forceinline__ float to_float<float>(float x) { return x; }

template<>
__device__ __forceinline__ float to_float<__half>(__half x) { return __half2float(x); }

template<>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

static __device__ __forceinline__ uint4 philox4x32_10(uint2 key, uint4 ctr) {
  const uint32_t M0 = 0xD2511F53u;
  const uint32_t M1 = 0xCD9E8D57u;
  const uint32_t W0 = 0x9E3779B9u;
  const uint32_t W1 = 0xBB67AE85u;

  uint32_t k0 = key.x, k1 = key.y;
  #pragma unroll
  for (int r = 0; r < 10; ++r) {
    uint64_t p0 = (uint64_t)M0 * (uint64_t)ctr.x;
    uint64_t p1 = (uint64_t)M1 * (uint64_t)ctr.z;

    uint32_t hi0 = (uint32_t)(p0 >> 32);
    uint32_t lo0 = (uint32_t)(p0 & 0xffffffffu);
    uint32_t hi1 = (uint32_t)(p1 >> 32);
    uint32_t lo1 = (uint32_t)(p1 & 0xffffffffu);

    uint32_t nx = hi1 ^ ctr.y ^ k0;
    uint32_t ny = lo1;
    uint32_t nz = hi0 ^ ctr.w ^ k1;
    uint32_t nw = lo0;

    ctr = make_uint4(nx, ny, nz, nw);
    k0 += W0; k1 += W1;
  }
  return ctr;
}

static __device__ __forceinline__ float u01_from_u32(uint32_t x) {
  return ((float)x + 0.5f) * (1.0f / 4294967296.0f);
}

// Each pass reduces groups of 1024 to K. Subsequent passes carry the
// original vocabulary IDs, so no block has to serially merge a whole row.
// CUB's input is blocked. Keep it in vocabulary order for stable ties and
// request striped output so lane t holds rank t, not rank t * ITEMS.
constexpr int THREADS = 256;
constexpr int ITEMS = 4;
constexpr int CHUNK = THREADS * ITEMS;

template<int K, typename T>
__global__ void select_tiles(const T* values, const int* ids, int width,
                             float inv_temp, float* out_vals, int* out_ids) {
  const int base = blockIdx.x * CHUNK + threadIdx.x * ITEMS;
  const size_t row = (size_t)blockIdx.y * width;
  float v[ITEMS];
  int i[ITEMS];
  #pragma unroll
  for (int j = 0; j < ITEMS; ++j) {
    const int col = base + j;
    v[j] = col < width ? to_float(values[row + col]) * inv_temp : -CUDART_INF_F;
    i[j] = col < width ? (ids ? ids[row + col] : col) : -1;
  }
  using Sort = cub::BlockRadixSort<float, THREADS, ITEMS, int>;
  __shared__ typename Sort::TempStorage temp;
  Sort(temp).SortDescendingBlockedToStriped(v, i);
  if (threadIdx.x < K) {
    const size_t dst = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * K + threadIdx.x;
    out_vals[dst] = v[0];
    out_ids[dst] = i[0];
  }
}

template<int K>
__global__ void sample_sorted(const float* values, const int* ids,
                              float top_p, int top_k, uint64_t seed,
                              uint64_t token_pos, int* out_tokens) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float topv[K];
  __shared__ int topi[K];
  topv[tid] = values[b * K + tid];
  topi[tid] = ids[b * K + tid];
  __syncthreads();

  int k_eff = top_k > 0 ? (top_k < K ? top_k : K) : K;
  if (k_eff < 1) k_eff = 1;

  // Softmax over topK (stable). Use one thread (K is small) for robustness.
  __shared__ float probs[K];
  if (tid == 0) {
    float mx = topv[0];
    #pragma unroll
    for (int t = 1; t < K; ++t) {
      if (t < k_eff) {
        mx = fmaxf(mx, topv[t]);
      }
    }

    double sum_d = 0.0;
    #pragma unroll
    for (int t = 0; t < K; ++t) {
      if (t < k_eff) {
        float e = expf(topv[t] - mx);
        probs[t] = e;
        sum_d += (double)e;
      } else {
        probs[t] = 0.0f;
      }
    }
    float sum = fmaxf((float)sum_d, 1e-20f);
    #pragma unroll
    for (int t = 0; t < K; ++t) probs[t] /= sum;

    // top-p within top-k
    int cutoff = k_eff;
    if (top_p > 0.0f && top_p < 1.0f) {
      double cum = 0.0;
      for (int t = 0; t < K; ++t) {
        cum += (double)probs[t];
        if (cum >= (double)top_p) { cutoff = t + 1; break; }
      }
    }

    float psum = 0.0f;
    for (int t = 0; t < cutoff; ++t) psum += probs[t];
    psum = fmaxf(psum, 1e-20f);

    // Deterministic RNG: per (b, token_pos)
    uint2 key = make_uint2((uint32_t)(seed ^ (0x9E3779B97f4A7C15ULL + (uint64_t)b)),
                           (uint32_t)((seed >> 32) + 0xD1B54A32D192ED03ULL));
    uint4 ctr = make_uint4((uint32_t)token_pos, (uint32_t)(token_pos >> 32),
                           (uint32_t)b, 0x12345678u);
    uint4 r = philox4x32_10(key, ctr);
    float u = u01_from_u32(r.x);

    float acc = 0.0f;
    int picked = topi[0]; // fallback
    for (int t = 0; t < cutoff; ++t) {
      acc += probs[t] / psum;
      if (u <= acc) { picked = topi[t]; break; }
    }
    out_tokens[b] = picked;
  }
}

template<int K, typename T>
void gpu_topk_topp_sample(
    const T* logits_d,
    int* out_tokens_d,
    const SamplerParams& p,
    cudaStream_t stream
) {
  int tiles = (p.V + CHUNK - 1) / CHUNK;
  // Ping-pong between the first and second pass capacities. A single
  // stream-ordered allocation holds both values and indices.
  const size_t first = (size_t)p.B * tiles * K;
  const size_t second = tiles > 1 ? (size_t)p.B * ((tiles * K + CHUNK - 1) / CHUNK) * K : 0;
  float* scratch;
  CUDA_CHECK(cudaMallocAsync(&scratch, (first + second) * (sizeof(float) + sizeof(int)), stream));
  int* indices = reinterpret_cast<int*>(scratch + first + second);
  const float inv_temp = p.temperature > 1e-6f ? 1.f / p.temperature : 1e6f;
  select_tiles<K><<<dim3(tiles, p.B), THREADS, 0, stream>>>(
      logits_d, nullptr, p.V, inv_temp, scratch, indices);
  size_t src = 0;
  while (tiles > 1) {
    const int width = tiles * K;
    tiles = (width + CHUNK - 1) / CHUNK;
    const size_t dst = src == 0 ? first : 0;
    select_tiles<K><<<dim3(tiles, p.B), THREADS, 0, stream>>>(
        scratch + src, indices + src, width, 1.f, scratch + dst, indices + dst);
    src = dst;
  }
  sample_sorted<K><<<p.B, K, 0, stream>>>(scratch + src, indices + src,
      p.top_p, p.top_k, p.seed, p.token_pos, out_tokens_d);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaFreeAsync(scratch, stream));
}

// Explicit instantiations for float
template void gpu_topk_topp_sample<32, float>(const float*, int*, const SamplerParams&, cudaStream_t);
template void gpu_topk_topp_sample<64, float>(const float*, int*, const SamplerParams&, cudaStream_t);
template void gpu_topk_topp_sample<128, float>(const float*, int*, const SamplerParams&, cudaStream_t);
template void gpu_topk_topp_sample<256, float>(const float*, int*, const SamplerParams&, cudaStream_t);

// Explicit instantiations for __half (f16)
template void gpu_topk_topp_sample<32, __half>(const __half*, int*, const SamplerParams&, cudaStream_t);
template void gpu_topk_topp_sample<64, __half>(const __half*, int*, const SamplerParams&, cudaStream_t);
template void gpu_topk_topp_sample<128, __half>(const __half*, int*, const SamplerParams&, cudaStream_t);
template void gpu_topk_topp_sample<256, __half>(const __half*, int*, const SamplerParams&, cudaStream_t);

// Explicit instantiations for __nv_bfloat16 (bf16) - requires sm_80+
#ifndef NO_BF16_KERNEL
template void gpu_topk_topp_sample<32, __nv_bfloat16>(const __nv_bfloat16*, int*, const SamplerParams&, cudaStream_t);
template void gpu_topk_topp_sample<64, __nv_bfloat16>(const __nv_bfloat16*, int*, const SamplerParams&, cudaStream_t);
template void gpu_topk_topp_sample<128, __nv_bfloat16>(const __nv_bfloat16*, int*, const SamplerParams&, cudaStream_t);
template void gpu_topk_topp_sample<256, __nv_bfloat16>(const __nv_bfloat16*, int*, const SamplerParams&, cudaStream_t);
#endif


extern "C" void sampling_f32(
    const float* logits_d,
    int* out_tokens_d,
    int B,
    int V,
    int K,
    float temperature,
    float top_p,
    uint64_t seed,
    uint64_t token_pos,
    int64_t stream_ptr) 
{
    SamplerParams p;
    p.B = B;
    p.V = V;
    p.temperature = temperature;
    p.top_p = top_p;
    int k_eff = K <= 0 ? V : K;
    if (k_eff > V) k_eff = V;
    if (k_eff < 1) k_eff = 1;
    if (k_eff > 256) k_eff = 256;
    p.top_k = k_eff;
    p.seed = seed;
    p.token_pos = token_pos;

    cudaStream_t stream = (cudaStream_t)stream_ptr;

    if (k_eff <= 32) {
        gpu_topk_topp_sample<32, float>(logits_d, out_tokens_d, p, stream);
    } else if (k_eff <= 64) {
        gpu_topk_topp_sample<64, float>(logits_d, out_tokens_d, p, stream);
    } else if (k_eff <= 128) {
        gpu_topk_topp_sample<128, float>(logits_d, out_tokens_d, p, stream);
    } else {
        gpu_topk_topp_sample<256, float>(logits_d, out_tokens_d, p, stream);
    }
}

extern "C" void sampling_f16(
    const void* logits_d,
    int* out_tokens_d,
    int B,
    int V,
    int K,
    float temperature,
    float top_p,
    uint64_t seed,
    uint64_t token_pos,
    int64_t stream_ptr) 
{
    SamplerParams p;
    p.B = B;
    p.V = V;
    p.temperature = temperature;
    p.top_p = top_p;
    int k_eff = K <= 0 ? V : K;
    if (k_eff > V) k_eff = V;
    if (k_eff < 1) k_eff = 1;
    if (k_eff > 256) k_eff = 256;
    p.top_k = k_eff;
    p.seed = seed;
    p.token_pos = token_pos;

    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const __half* logits = reinterpret_cast<const __half*>(logits_d);

    if (k_eff <= 32) {
        gpu_topk_topp_sample<32, __half>(logits, out_tokens_d, p, stream);
    } else if (k_eff <= 64) {
        gpu_topk_topp_sample<64, __half>(logits, out_tokens_d, p, stream);
    } else if (k_eff <= 128) {
        gpu_topk_topp_sample<128, __half>(logits, out_tokens_d, p, stream);
    } else {
        gpu_topk_topp_sample<256, __half>(logits, out_tokens_d, p, stream);
    }
}

extern "C" void sampling_bf16(
    const void* logits_d,
    int* out_tokens_d,
    int B,
    int V,
    int K,
    float temperature,
    float top_p,
    uint64_t seed,
    uint64_t token_pos,
    int64_t stream_ptr) 
{
    SamplerParams p;
    p.B = B;
    p.V = V;
    p.temperature = temperature;
    p.top_p = top_p;
    int k_eff = K <= 0 ? V : K;
    if (k_eff > V) k_eff = V;
    if (k_eff < 1) k_eff = 1;
    if (k_eff > 256) k_eff = 256;
    p.top_k = k_eff;
    p.seed = seed;
    p.token_pos = token_pos;

    cudaStream_t stream = (cudaStream_t)stream_ptr;
  #ifndef NO_BF16_KERNEL
    const __nv_bfloat16* logits = reinterpret_cast<const __nv_bfloat16*>(logits_d);

    if (k_eff <= 32) {
        gpu_topk_topp_sample<32, __nv_bfloat16>(logits, out_tokens_d, p, stream);
    } else if (k_eff <= 64) {
        gpu_topk_topp_sample<64, __nv_bfloat16>(logits, out_tokens_d, p, stream);
    } else if (k_eff <= 128) {
        gpu_topk_topp_sample<128, __nv_bfloat16>(logits, out_tokens_d, p, stream);
    } else {
        gpu_topk_topp_sample<256, __nv_bfloat16>(logits, out_tokens_d, p, stream);
    }
  #endif
}

// Partition each of Candle's 1024 strided argmax lanes into 32 consecutive
// ranges. Merge in original order, retaining even the original tie-breaking
// tree (important for BF16 logits) and initial NaN behavior.
namespace {
struct GreedyCandidate { float value; int index; };
__global__ void greedy_partials(const float* logits, GreedyCandidate* partials, int vocab) {
    int row = blockIdx.y;
    int slot = blockIdx.x * 256 + threadIdx.x;
    int part = slot / 1024;
    int lane = slot % 1024;
    int span = ((vocab - 1) / 32768 + 1) * 1024;
    int first = part * span + lane;
    int end = min(vocab, (part + 1) * span);
    const float* src = logits + size_t(row) * vocab;
    GreedyCandidate best = {-INFINITY, first};
    for (int i = first; i < end; i += 1024) {
        float value = src[i];
        if (i == lane || value > best.value) best = {value, i};
    }
    partials[row * 32768 + slot] = best;
}

__global__ void greedy_finish(const GreedyCandidate* partials, unsigned* tokens) {
    __shared__ GreedyCandidate candidates[1024];
    int lane = threadIdx.x;
    const GreedyCandidate* row = partials + blockIdx.x * 32768;
    GreedyCandidate best = row[lane];
    #pragma unroll
    for (int i = 1; i < 32; ++i) {
        GreedyCandidate other = row[i * 1024 + lane];
        if (other.value > best.value) best = other;
    }
    candidates[lane] = best;
    for (int d = 512; d; d >>= 1) {
        __syncthreads();
        if (lane < d && candidates[lane + d].value > candidates[lane].value)
            candidates[lane] = candidates[lane + d];
    }
    if (!lane) tokens[blockIdx.x] = candidates[0].index;
}
}

extern "C" int greedy_argmax_f32(const float* logits, void* scratch, unsigned* tokens,
                                  int batch, int vocab, cudaStream_t stream) {
    auto* partials = static_cast<GreedyCandidate*>(scratch);
    greedy_partials<<<dim3(128, batch), 256, 0, stream>>>(logits, partials, vocab);
    greedy_finish<<<batch, 1024, 0, stream>>>(partials, tokens);
    return cudaGetLastError();
}

// Full-vocabulary categorical sampling by Gumbel-max. No softmax, candidate
// cutoff, or per-logit scratch. Keep the upper tail of the noise distribution
// even when converting the largest Philox values to float would round to 1.
namespace {
struct Draw {
    double score;
    int id;
};
static_assert(sizeof(Draw) == 16, "Rust allocates two u64s per partial draw");

__device__ __forceinline__ Draw better(Draw a, Draw b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}

__device__ __forceinline__ Draw warp_best(Draw best) {
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        Draw other = {__shfl_down_sync(0xffffffff, best.score, delta),
                      __shfl_down_sync(0xffffffff, best.id, delta)};
        best = better(best, other);
    }
    return best;
}

template<class T>
__global__ void draw_tiles(const T* logits, Draw* partials, int vocab, float temperature,
                           uint64_t seed, uint64_t step) {
    const int row = blockIdx.y;
    const uint2 key = make_uint2(uint32_t(seed), uint32_t(seed >> 32));
    const T* src = logits + size_t(row) * vocab;
    Draw best = {-CUDART_INF, -1};
    for (int tile = blockIdx.x; tile <= (vocab - 1) / CHUNK; tile += gridDim.x) {
        // Each draw depends on the logical tile, never on the launch geometry.
        uint4 rng = philox4x32_10(key, make_uint4(tile * THREADS + threadIdx.x,
                                  row, uint32_t(step), uint32_t(step >> 32)));
        const uint32_t bits[4] = {rng.x, rng.y, rng.z, rng.w};
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            int id = tile * CHUNK + j * THREADS + threadIdx.x;
            if (id >= vocab) continue;
            float logit = to_float(src[id]);
            // Negative infinity masks a token. Propagate invalid rows to Rust.
            if (logit == -CUDART_INF_F) continue;
            double u = (double(bits[j]) + 0.5) * 0x1p-32;
            float gumbel = -__logf(float(-log(u)));
            // Avoid dividing logits by a tiny temperature or losing noise on ties.
            double score = isnan(logit) ? CUDART_INF : double(logit) + double(temperature) * gumbel;
            best = better(best, {score, id});
        }
    }
    __shared__ Draw warps[THREADS / 32];
    best = warp_best(best);
    if (threadIdx.x % 32 == 0) warps[threadIdx.x / 32] = best;
    __syncthreads();
    if (threadIdx.x < 32) {
        best = warp_best(threadIdx.x < THREADS / 32 ? warps[threadIdx.x] : Draw{-CUDART_INF, -1});
        if (!threadIdx.x) partials[size_t(row) * gridDim.x + blockIdx.x] = best;
    }
}

__global__ void finish_draw(const Draw* partials, int parts, unsigned* tokens) {
    Draw best = {-CUDART_INF, -1};
    for (int i = threadIdx.x; i < parts; i += 32)
        best = better(best, partials[size_t(blockIdx.x) * parts + i]);
    best = warp_best(best);
    if (!threadIdx.x) tokens[blockIdx.x] = isfinite(best.score) ? unsigned(best.id) : ~0u;
}
} // namespace

extern "C" int sampling_full(const void* logits, int dtype, void* scratch, unsigned* tokens,
                              int batch, int vocab, int parts, float temperature,
                              uint64_t seed, uint64_t step, cudaStream_t stream) {
    auto* partials = static_cast<Draw*>(scratch);
    auto launch = [&](auto* input) {
        draw_tiles<<<dim3(parts, batch), THREADS, 0, stream>>>(
            input, partials, vocab, temperature, seed, step);
    };
    switch (dtype) {
        case 0: launch(static_cast<const float*>(logits)); break;
        case 1: launch(static_cast<const __half*>(logits)); break;
#ifndef NO_BF16_KERNEL
        case 2: launch(static_cast<const __nv_bfloat16*>(logits)); break;
#endif
        default: return cudaErrorInvalidValue;
    }
    cudaError_t rc = cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    finish_draw<<<batch, 32, 0, stream>>>(partials, parts, tokens);
    return cudaGetLastError();
}

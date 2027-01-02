// Included inside namespace ds41. This eager path sorts once per layer.
// Cache replacements and the attention tile size do not limit expert reuse.
constexpr int PromptMax = 8192, Busy = 64, Piece = 1024;

constexpr int StageExperts = 24;
struct Segments {
    int light, busy;
    int begin[E], count[E];
    int distinct, expert[E], rows[E];
};
struct PromptScratch {
    Segments segments;
    uint16_t keys[PromptMax * K];
    int offsets[E], staging[E];
    uint32_t ids[PromptMax * K], source[PromptMax * K], experts[E];
    alignas(16) half weight[D * 8192];
    half x[Piece * 8192], hidden[PromptMax * F];
    float out[Piece * H * 512];
};
static_assert(D >= 2 * F);

// Pack a panel of strided prompt activations into a contiguous half matrix.
// Use independent kernels for Q5 and Q8 so traces retain the projection type.
template<int Type>
__global__ void dense_gather(const float *x, half *panel, int cols) {
    int r = blockIdx.y, j = (blockIdx.x * 256 + threadIdx.x) * 2;
    if (j < cols) {
        const float2 v = *reinterpret_cast<const float2 *>(position(x, r) + j);
        *reinterpret_cast<half2 *>(panel + r * cols + j) = __float22half2_rn(v);
    }
}
template<int Type>
__global__ void dense_scatter(const float *panel, float *y, int cols) {
    int r = blockIdx.y, j = (blockIdx.x * 256 + threadIdx.x) * 2;
    if (j < cols)
        *reinterpret_cast<float2 *>(position(y, r) + j) = *reinterpret_cast<const float2 *>(panel + r * cols + j);
}
__global__ void unpack_q8_prompt(const block_q8_0 *w, half *dst) {
    int j = blockIdx.x * 256 + threadIdx.x;
    const auto &b = w[j / 32];
    dst[j] = __float2half(__half2float(b.d) * b.qs[j % 32]);
}

template<int Type>
static int project_dense(cudaStream_t s, PromptOps &ops, Matrix mat, const float *x, float *y,
                         int rows, int channels, int k, int groups) {
    auto *p = ops.scratch;
    const int cols = channels / groups;
    const float one = 1.f, zero = 0.f;
    // Slice the unusually large Engram projection along output channels.
    const int stripe = std::min(cols, (D * 8192 / k / 256) * 256);
    for (int g = 0; g < groups; ++g) {
        for (int start = 0; start < cols; start += stripe) {
            const int width = std::min(cols - start, stripe);
            const size_t offset = size_t(g * cols + start) * k;
            if constexpr (Type == 8) {
                unpack_q8_prompt<<<width * k / 256, 256, 0, s>>>(
                    static_cast<const block_q8_0 *>(mat.data) + offset / 32, p->weight);
            } else {
                auto *src = static_cast<const block_q5_K *>(mat.data) + offset / 256;
                if (int err = gguf_unpack_expert_cuda(src, nullptr, p->weight, size_t(width) * k, 4, s))
                    return err;
            }
            for (int r = 0; r < rows; r += Piece) {
                int m = std::min(Piece, rows - r);
                const auto *a = reinterpret_cast<const float *>(reinterpret_cast<const char *>(x) + size_t(r) * sizeof(Work));
                auto *b = reinterpret_cast<float *>(reinterpret_cast<char *>(y) + size_t(r) * sizeof(Work));
                dense_gather<Type><<<dim3((k + 511) / 512, m), 256, 0, s>>>(a + g * k, p->x, k);
                if (cublasGemmEx(ops.blas, CUBLAS_OP_T, CUBLAS_OP_N, width, m, k, &one, p->weight,
                                CUDA_R_16F, k, p->x, CUDA_R_16F, k, &zero, p->out, CUDA_R_32F, width,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT))
                    return cudaErrorLaunchFailure;
                dense_scatter<Type><<<dim3((width + 511) / 512, m), 256, 0, s>>>(p->out, b + g * cols + start, width);
            }
        }
    }
    return cudaGetLastError();
}

static int prompt_dense(cudaStream_t s, PromptOps &ops, Matrix mat, const float *x, float *y,
                        int rows, int channels, int k, int groups) {
    return mat.type == 8 ? project_dense<8>(s, ops, mat, x, y, rows, channels, k, groups)
                         : project_dense<13>(s, ops, mat, x, y, rows, channels, k, groups);
}



// Dense GGUF unpack ABI. A layer may mix quantizations between projections.
static int unpack_kind(int type) {
    switch (type) {
        case 12: return 1;  // Q4_K
        case 13: return 4;  // Q5_K
        case 16: return 6;  // IQ2_XXS
        case 17: return 7;  // IQ2_XS
        case 18: return 8;  // IQ3_XXS
        case 19: return 10; // IQ1_S
        case 21: return 12; // IQ3_S
        case 22: return 13; // IQ2_S
        case 29: return 14; // IQ1_M
        default: return extended_expert_format(type) ? type : -1;
    }
}

__global__ void sort_prompt(Work *w, PromptScratch *p, int n, unsigned long long *stats, bool stream = false) {
    __shared__ int counts[E];
    int t = threadIdx.x;
    if (t < E) counts[t] = 0;
    __syncthreads();
    for (int j = t; j < n * K; j += blockDim.x) {
        int e = w[j / K].ids[j % K];
        p->keys[j] = e;
        atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    if (t == 0) {
        if (stream) {
            // Preserve expert order so adjacent GGUF banks form one DMA.
            int size = 0;
            for (int e = 0; e < E; ++e) {
                if (!counts[e]) continue;
                p->segments.expert[size] = e;
                p->segments.rows[size] = counts[e];
                p->staging[e] = size++ % (2 * StageExperts);
            }
            p->segments.distinct = size;
            stats[0] += n * K;
            stats[1] += size;
        }
        int cursor = 0, busy = 0;
        for (int e = 0; e < E; ++e) {
            if (counts[e] >= Busy) continue;
            p->offsets[e] = cursor;
            cursor += counts[e];
        }
        p->segments.light = cursor;
        for (int e = 0; e < E; ++e) {
            if (counts[e] < Busy) continue;
            p->offsets[e] = cursor;
            p->experts[busy] = stream ? p->staging[e] : e;
            p->segments.begin[busy] = cursor;
            p->segments.count[busy++] = counts[e];
            cursor += counts[e];
        }
        p->segments.busy = busy;
        // LRU receives a single ID per busy expert. Count its other routes
        // as hits while retaining the actual number of physical misses.
        if (stats && !stream) stats[0] += n * K - p->segments.light - busy;
    }
}

// Keep each expert's rows in token order. An atomic scatter can send
// different rows to the MMA groups and their packed-dot tails on replay.
// The compact key array fits in L2 even for the largest scheduler chunk.
constexpr int ScatterThreads = 512;
__global__ void scatter_routes(PromptScratch *p, int n) {
    constexpr int Warps = ScatterThreads / 32;
    __shared__ int sizes[Warps];
    int e = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    int cursor = p->offsets[e];
    for (int first = 0; first < n * K; first += ScatterThreads) {
        int j = first + t;
        bool match = j < n * K && p->keys[j] == e;
        unsigned mask = __ballot_sync(~0u, match);
        if (!lane) sizes[warp] = __popc(mask);
        __syncthreads();
        int dest = cursor + __popc(mask & ((1u << lane) - 1));
#pragma unroll
        for (int i = 0; i < Warps; ++i) {
            int count = sizes[i];
            if (i < warp) dest += count;
            cursor += count;
        }
        __syncthreads();
        if (match) {
            p->ids[dest] = e;
            p->source[dest] = j;
        }
    }
}

__global__ void light_routes(RouteList *list, const PromptScratch *p, int start, int n, bool stream) {
    int t = threadIdx.x;
    if (t < n) {
        int e = p->ids[start + t];
        list->ids[t] = stream ? p->staging[e] : e;
        list->source[t] = p->source[start + t];
    }
}
__global__ void gather_prompt(const Work *w, const uint32_t *src, half *x) {
    int j = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    x[r * D + j] = __float2half(w[src[r] / K].x[j]);
}
__global__ void prompt_glu(const float *in, half *out) {
    int j = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    const float *row = in + r * (2 * F);
    float gate = fminf(10.f, row[j]);
    out[r * F + j] = __float2half(gate * sigmoid(gate) * fminf(10.f, fmaxf(-10.f, row[F + j])));
}
__global__ void scatter_prompt(Work *w, const uint32_t *src, const float *out) {
    int j = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y, id = src[r];
    w[id / K].down[(id % K) * D + j] = out[r * D + j];
}

static int busy_expert(cudaStream_t s, cublasHandle_t blas, Work *w, const Layer &l,
                       PromptScratch *p, const uint32_t *slot, const uint32_t *src, int n) {
    auto unpack = [&](Matrix m, half *dst) {
        if (extended_expert_format(m.type))
            return gguf_extended_unpack_expert_cuda(m.type, static_cast<const uint8_t *>(m.data),
                slot, dst, size_t(D) * F, (int64_t)s);
        return gguf_unpack_expert_cuda(m.data, slot, dst, size_t(D) * F, unpack_kind(m.type), s);
    };
    auto gemm = [&](const half *x, int rows, int cols, int k) {
        const float one = 1, zero = 0;
        return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, k, &one,
                            p->weight, CUDA_R_16F, k, x, CUDA_R_16F, k, &zero,
                            p->out, CUDA_R_32F, cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    };
    if (int err = unpack(l.gate, p->weight)) return err;
    if (int err = unpack(l.up, p->weight + D * F)) return err;
    for (int r = 0; r < n; r += Piece) {
        int m = std::min(Piece, n - r);
        gather_prompt<<<dim3(D / 256, m), 256, 0, s>>>(w, src + r, p->x);
        if (gemm(p->x, m, 2 * F, D)) return cudaErrorLaunchFailure;
        prompt_glu<<<dim3(F / 256, m), 256, 0, s>>>(p->out, p->hidden + r * F);
    }
    if (int err = unpack(l.down, p->weight)) return err;
    for (int r = 0; r < n; r += Piece) {
        int m = std::min(Piece, n - r);
        if (gemm(p->hidden + r * F, m, D, F)) return cudaErrorLaunchFailure;
        scatter_prompt<<<dim3(D / 256, m), 256, 0, s>>>(w, src + r, p->out);
    }
    return cudaGetLastError();
}

extern "C" size_t ds41_prompt_bytes() { return sizeof(PromptScratch); }
extern "C" int ds41_blas_new(cudaStream_t s, cublasHandle_t *handle) {
    if (cublasCreate(handle)) return cudaErrorInitializationError;
    if (cublasSetStream(*handle, s)) {
        cublasDestroy(*handle);
        return cudaErrorInvalidResourceHandle;
    }
    return 0;
}
extern "C" void ds41_blas_free(cublasHandle_t handle) { cublasDestroy(handle); }

// Only the compact prompt arena is disposable. The persistent decode
// cache uses the ordinary LRU path. Each half can be overwritten once
// the compute stream finishes the previous group in that half.
static cudaError_t copy_group(const Layer &l, const Segments &plan, int first, int end,
                              cudaStream_t copy) {
    uint8_t *dst[] = {(uint8_t *)l.gate.data, (uint8_t *)l.up.data, (uint8_t *)l.down.data};
    for (int j = first; j < end;) {
        int next = j + 1;
        while (next < end && plan.expert[next] == plan.expert[next - 1] + 1) ++next;
        for (int b = 0; b < 3; ++b) {
            size_t stride = l.bytes[b];
            auto err = cudaMemcpyAsync(dst[b] + (j % (2 * StageExperts)) * stride,
                                       l.host[b] + plan.expert[j] * stride, (next - j) * stride,
                                       cudaMemcpyDefault, copy);
            if (err) return err;
        }
        j = next;
    }
    return cudaSuccess;
}

extern "C" int ds41_prompt_layer(cudaStream_t s, Work *w, const Layer *layer, int i, bool indexed,
                                  Work *owner, int n, int max_length, PromptScratch *p, cublasHandle_t blas,
                                  const HostBranch *pipeline) {
    if (n < 64 || n > PromptMax || n % 64 || !p || !blas) return cudaErrorInvalidValue;
    const Layer &l = *layer;
    if (unpack_kind(l.gate.type) < 0 || unpack_kind(l.up.type) < 0 || unpack_kind(l.down.type) < 0) {
        for (int r = 0; r < n; r += 64)
            ds41_layers(s, w + r, layer, i, indexed, owner, 64);
        return cudaGetLastError();
    }
    PromptOps ops{p, blas, 0};
    before_moe(s, w, layer, i, indexed, n, &ops, max_length);
    router_shared(s, w, l, n, &ops);
    if (ops.status) return ops.status;
    sort_prompt<<<1, 512, 0, s>>>(w, p, n, l.slots == E ? nullptr : owner->cache(i).stats, pipeline != nullptr);
    scatter_routes<<<E, ScatterThreads, 0, s>>>(p, n);
    Segments plan;
    // Only the small segment table crosses to the CPU. We need its exact
    // dimensions for cuBLAS. Activations and cache slot IDs stay on device.
    if (auto err = cudaMemcpyAsync(&plan, &p->segments, sizeof(plan), cudaMemcpyDeviceToHost, s)) return err;
    if (auto err = cudaStreamSynchronize(s)) return err;
    if (plan.light)
        pack_rows<<<dim3(D / 256, 1, n), 256, 0, s>>>(w->x, w->q8, D);
    swiglu<<<dim3(F / 256, 1, n), 256, 0, s>>>(w->gate + K * F, w->up + K * F);
    const int capacity = l.slots == E ? 16 * K : std::min(16 * K, l.slots - l.resident);
    if (capacity < K) return cudaErrorInvalidValue;
    auto stage = [&](const uint32_t *ids, int count) -> const uint32_t * {
        if (l.slots == E) return ids;
        auto &c = owner->cache(i);
        auto &a = w->routes;
        expert_lru_ensure_partial(ids, count, c.slot, c.expert, c.age, &c.tick, l.slots, l.resident,
                                  a.slots, a.miss, a.dst, &a.count, c.stats, (int64_t)s);
        uint8_t *dst[] = {(uint8_t *)l.gate.data, (uint8_t *)l.up.data, (uint8_t *)l.down.data};
        expert_gather_banks(l.host, dst, l.bytes, 3, a.miss, a.dst, &a.count, count, (int64_t)s);
        return a.slots;
    };
    auto light = [&](int start, int count) {
        auto *list = &w->grouped;
        light_routes<<<1, 128, 0, s>>>(list, p, start, count, pipeline != nullptr);
        route_jobs<<<1, 128, 0, s>>>(list, 0, count);
        const uint32_t *slots = pipeline ? list->ids : stage(list->ids, count);
        group_mv<F, D>(s, l.gate, w, w->gate, list, slots, 0, count);
        group_mv<F, D>(s, l.up, w, w->up, list, slots, 0, count);
        routed_glu<<<dim3(F / 256, 1, count), 256, 0, s>>>(w, list->source);
        group_mv<D, F>(s, l.down, w, w->down, list, slots, 0, count);
    };
    auto busy = [&](int start, int count) {
        const uint32_t *slots = pipeline ? p->experts + start : stage(p->experts + start, count);
        for (int j = 0; j < count; ++j) {
            int e = start + j;
            if (int err = busy_expert(s, blas, w, l, p, slots + j, p->source + plan.begin[e], plan.count[e]))
                return err;
        }
        return 0;
    };
    if (pipeline) {
        if (l.slots < 2 * StageExperts || l.resident || !l.host[0]) return cudaErrorInvalidValue;
        auto &b = *pipeline;
        int row = 0, hot = 0;
        for (int j = 0; j < plan.distinct; j += StageExperts) {
            const int end = std::min(plan.distinct, j + StageExperts);
            // begin marks completion two groups back, end marks DMA ready.
            if (j >= 2 * StageExperts)
                if (auto err = cudaStreamWaitEvent(b.other, b.begin)) return err;
            if (auto err = copy_group(l, plan, j, end, b.other)) return err;
            if (auto err = cudaEventRecord(b.end, b.other)) return err;
            if (auto err = cudaEventRecord(b.begin, s)) return err;
            if (auto err = cudaStreamWaitEvent(s, b.end)) return err;
            int next = row, count = 0;
            for (int k = j; k < end; ++k) {
                if (plan.rows[k] >= Busy) ++count;
                else next += plan.rows[k];
            }
            for (; row < next;) {
                int nrow = std::min(capacity, next - row);
                light(row, nrow);
                row += nrow;
            }
            if (count) {
                if (int err = busy(hot, count)) return err;
                hot += count;
            }
        }
    } else {
        for (int j = 0; j < plan.light; j += capacity) light(j, std::min(capacity, plan.light - j));
        for (int j = 0; j < plan.busy; j += capacity)
            if (int err = busy(j, std::min(capacity, plan.busy - j))) return err;
    }
    mv<D, F>(s, l.sd, w->gate + K * F, w->down + K * D, w, nullptr, false, n, &ops);
    if (ops.status) return ops.status;
    post<<<dim3(D / 256, 1, n), 256, 0, s>>>(w, w->f, true);
    return cudaGetLastError();
}

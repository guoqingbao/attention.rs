// nvcc -std=c++20 -arch=sm_90 -O3 src/kernels/tests/deepseek41.cu src/kernels/src/gguf_gemm.cu src/kernels/src/gguf_extended.cu -lcublas -lcublasLt -o /tmp/ds41-test
#include "../src/deepseek41.cu"
#include "../src/expert_cache.cu"
#include <algorithm>
#include <cassert>
#include <numeric>
#include <vector>

using namespace ds41;
static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(e));
        exit(1);
    }
}

// The decoder stores cache records just before its contiguous workspaces.
constexpr int Layers = 40;
static void allocate(Work **w, size_t n) {
    Cache *base;
    check(cudaMallocManaged(&base, ds41_cache_bytes(Layers) + n * sizeof(Work)));
    *w = reinterpret_cast<Work *>(base + Layers);
}
static void release(Work *w) {
    check(cudaFree(reinterpret_cast<Cache *>(w) - Layers));
}
struct TestHistory : History {
    Stored window[Layers][512];
};

static void check_engram(Work *w) {
    for (int kind : {8, 20, 0}) {
        for (int r = 0; r < 24; ++r) {
            auto row = w->rows + r * 272;
            for (int i = 0; i < 8; ++i) {
                if (kind == 20) {
                    auto &b = reinterpret_cast<block_iq4_nl *>(row)[i];
                    b.d = float(i + r + 1);
                    memset(b.qs, 0xf8, sizeof(b.qs));
                } else if (kind == 8) {
                    auto &b = reinterpret_cast<block_q8_0 *>(row)[i];
                    b.d = float(i + r + 1);
                    memset(b.qs, -3, sizeof(b.qs));
                } else {
                    memset(row + 32 * i, 0x38, 32);
                    row[256 + i] = 127 + i;
                }
            }
        }
        unpack_rows<<<24, 256>>>(w, kind);
        check(cudaDeviceSynchronize());
        for (int r = 0; r < 24; ++r)
            for (int j = 0; j < 256; ++j) {
                int b = j / 32;
                float expected = kind == 0 ? float(1 << b) :
                    float(r + b + 1) * (kind == 8 ? -3.f : (j & 16) ? 113.f : 1.f);
                assert(w->eg[256 * r + j] == expected);
            }
    }
}

// Two packed down projections with distinct scales. Select nonmonotonic
// slots for all six experts and use different input vectors for each.
static void check_down(Work *w) {
    constexpr size_t elements = D * F;
    uint8_t *bank;
    check(cudaMallocManaged(&bank, 2 * elements / 32 * sizeof(block_q8_0)));
    for (int e = 0; e < K; ++e) {
        w->slots[e] = (e / 2 + 1) % 2;
        for (int j = 0; j < F; ++j)
            w->gate[e * F + j] = float(e + 1) * (j % 2 ? 63.f : 127.f) / 128;
    }
    for (int type : {8, 10, 16, 20, 101}) {
        for (int slot = 0; slot < 2; ++slot) {
            float d = (slot + 1) / 16.f;
            if (type == 101) {
                // Nibbles 2,10 give +1,-1, with a power-of-two scale.
                auto p = bank + slot * elements * 17 / 32;
                memset(p, 0xa2, elements / 2);
                memset(p + elements / 2, 123 + slot, elements / 32);
            } else if (type == 8 || type == 20) {
                for (size_t i = slot * elements / 32; i < (slot + 1) * elements / 32; i++) {
                    if (type == 8) {
                        auto &b = ((block_q8_0 *)bank)[i];
                        b.d = d;
                        memset(b.qs, 1, sizeof(b.qs));
                    } else {
                        auto &b = ((block_iq4_nl *)bank)[i];
                        b.d = d;
                        memset(b.qs, 0x88, sizeof(b.qs)); // IQ4 code 8 is +1.
                    }
                }
            } else {
                for (size_t i = slot * elements / 256; i < (slot + 1) * elements / 256; i++) {
                    if (type == 10) {
                        auto &b = ((block_q2_K *)bank)[i];
                        b.dm = __floats2half2_rn(d, d);
                        memset(b.scales, 0x12, sizeof(b.scales));
                        memset(b.qs, 0x55, sizeof(b.qs)); // 2 * 1 - 1
                    } else {
                        auto &b = ((block_iq2_xxs *)bank)[i];
                        b.d = d;
                        memset(b.qs, 0, sizeof(b.qs)); // First grid value 8, scale 1/8.
                    }
                }
            }
        }
        mv<D, F>(0, {bank, type}, w->gate, w->down, w, w->slots);
        check(cudaDeviceSynchronize());
        for (int e = 0; e < K; ++e) {
            float sum = (F / 2) * (127.f + (type == 101 ? -63.f : 63.f)) / 128;
            float expected = (w->slots[e] + 1) * (e + 1) * sum / 16;
            for (int j = 0; j < D; ++j)
                assert(w->down[e * D + j] == expected);
        }
    }
    check(cudaFree(bank));
}

// Match the scalar reference's accumulation order exactly. Each row and
// projection group sees distinct activations. All DSpark dense shapes fit
// in the scratch q/out/logits fields used by the test.
template <int N, int C, int Groups = 1> static void check_dense(half *mat, Work *b) {
    for (int r = 0; r < 5; ++r)
        gemv<N, C, Groups><<<N / 4, dim3(32, 4)>>>(mat, b[r].q, b[r].logits);
    draft_mv<N, C, Groups>(0, {mat, 1}, b, offsetof(Work, q), offsetof(Work, out));
    check(cudaDeviceSynchronize());
    for (int r = 0; r < 5; ++r)
        for (int i = 0; i < N; ++i)
            assert(b[r].logits[i] == b[r].out[i]);
}
__global__ void unpack_fp4(float *out) { out[threadIdx.x] = fp4(0xabc0 | threadIdx.x); }
static void check_draft() {
    Work *b;
    half *m;
    check(cudaMallocManaged(&b, 5 * sizeof(Work)));
    check(cudaMallocManaged(&m, H * 512 * 1280 * sizeof(half)));
    unpack_fp4<<<1, 16>>>(b->x);
    check(cudaDeviceSynchronize());
    float expected[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (int i = 0; i < 16; ++i)
        assert(b->x[i] == (i < 8 ? 1 : -1) * expected[i & 7]);
    for (int r = 0; r < 5; ++r)
        for (int i = 0; i < 32768; ++i)
            b[r].q[i] = float((r * 7 + i * 255) % 37 - 18) / 13;
    for (int i = 0; i < H * 512 * 1280; ++i)
        m[i] = float((i * 31) % 71 - 35) / 5;
    check_dense<32768, 1280>(m, b);
    check_dense<8192, 4096, 8>(m, b);
    check_dense<D, 8192>(m, b);
    check_dense<F, D>(m, b);
    check_dense<D, F>(m, b);
    check_dense<512, D>(m, b);
    check_dense<1280, D>(m, b);
    check(cudaFree(m));
    check(cudaFree(b));
}

// Compare tiled and scalar projections. MMA groups 32 integer products
// before scaling, so its floating-point reduction order differs.
static void check_tiles() {
    constexpr int N = 1024, C = 1280, groups = 2;
    Work *w;
    History *pages;
    block_q5_K *q5;
    block_q8_0 *q8;
    allocate(&w, 64);
    check(cudaMallocManaged(&pages, 128 * sizeof(TestHistory)));
    check(cudaMallocManaged(&q5, N * C / 256 * sizeof(block_q5_K)));
    check(cudaMallocManaged(&q8, N * C / 32 * sizeof(block_q8_0)));
    for (int j = 0; j < N * C / 256; ++j) {
        auto &b = q5[j];
        memset(&b, (j % 251) + 1, sizeof(b));
        b.dm = __floats2half2_rn(.0078125f, .015625f);
    }
    for (int j = 0; j < N * C / 32; ++j) {
        q8[j].d = 1.f / 64;
        memset(q8[j].qs, (j * 31) % 253, 32);
    }
    for (int i = 0; i < 64; ++i) {
        for (int j = 0; j < C * groups; ++j)
            w[i].x[j] = ((i * 33 + j * 71) % 101 - 50) / 41.f;
        w[i].pool = pages;
        w[i].stride = sizeof(TestHistory);
        w[i].long_keys = nullptr;
        w[i].pages[0] = 1;
        w[i].pages[1] = 0;
        w[i].pos = i + 32;
        for (int j = 0; j < 512; ++j) {
            w[i].ck[j] = (i + j) % 13;
            w[i].cg[j] = (i * j) % 7;
            w[i].kv[j] = 1;
        }
    }
    for (Matrix m : {Matrix{q5, 13}, Matrix{q8, 8}}) {
        for (int r = 0; r < 64; ++r)
            mv<N, C, groups>(0, m, w[r].x, w[r].y, w + r);
        for (int width : {6, 16, 64}) {
            mv<N, C, groups>(0, m, w->x, w->out, w, nullptr, false, width);
            check(cudaDeviceSynchronize());
            double err = 0, norm = 0;
            for (int r = 0; r < width; ++r)
                for (int j = 0; j < N; ++j) {
                    double x = w[r].y[j], y = w[r].out[j];
                    if (width != 64 || m.type != 13)
                        assert(x == y);
                    err += (x - y) * (x - y);
                    norm += x * x;
                }
            assert(norm > 0 && err < 1e-10 * norm);
        }
    }
    for (int r = 0; r < 64; ++r)
        compress<<<1, 512>>>(w + r, 2, 2, w->kv);
    check(cudaDeviceSynchronize());
    for (int r = 1; r < 64; r += 2)
        std::copy_n(w[r].latent, 512, w[r].y);
    check(cudaMemset(pages, 0, 128 * sizeof(TestHistory)));
    for (int parity = 0; parity < 2; ++parity)
        compress<<<dim3(1, 1, 64), 512>>>(w, 2, 2, w->kv, parity);
    check(cudaDeviceSynchronize());
    for (int r = 1; r < 64; r += 2)
        assert(std::equal(w[r].latent, w[r].latent + 512, w[r].y));
    check(cudaFree(pages));
    release(w);
    check(cudaFree(q5));
    check(cudaFree(q8));
}

// Check nonmonotonic routes, groups that straddle cache transactions, and
// distinct inputs for each down projection. Repeat with partial and full cache.
template <class Block, int Type> static void check_grouped_moe() {
    Work *w;
    Block *bank;
    constexpr int experts = 13, blocks = D * F / 256;
    allocate(&w, 64);
    check(cudaMallocManaged(&bank, experts * blocks * sizeof(Block)));
    for (int j = 0; j < experts * blocks; ++j) {
        memset(bank + j, (j * 71 + 19) % 251, sizeof(*bank));
        half scale = __float2half((j / blocks + 1) / 32768.f);
        if constexpr (Type == 19)
            bank[j].d = scale;
        else {
            uint16_t bits;
            memcpy(&bits, &scale, sizeof(bits));
            for (int h = 0; h < 4; h++)
                bank[j].scales[2 * h + 1] =
                    (bank[j].scales[2 * h + 1] & 15) | (((bits >> (4 * h)) & 15) << 4);
        }
    }
    Layer l = {};
    l.gate = l.up = l.down = {bank, Type};
    for (auto &bytes : l.bytes)
        bytes = blocks * sizeof(Block);
    for (int r = 0; r < 64; ++r) {
        for (int k = 0; k < K; ++k)
            w[r].ids[k] = (r * r + 3 * k) % experts;
        for (int j = 0; j < D; ++j)
            w[r].x[j] = ((r * 19 + j * 23) % 97 - 48) / 48.f;
        for (int j = 0; j < F; ++j)
            w[r].gate[K * F + j] = w[r].up[K * F + j] = 1;
    }
    for (int r = 0; r < 64; ++r) {
        auto *a = w + r;
        mv<F, D>(0, l.gate, a->x, a->gate, a, a->ids);
        mv<F, D>(0, l.up, a->x, a->up, a, a->ids, true);
        swiglu<<<K * F / 256, 256>>>(a->gate, a->up);
        mv<D, F>(0, l.down, a->gate, a->out, a, a->ids);
    }
    check(cudaDeviceSynchronize());
    for (int n : {16, 64}) {
        l.slots = n == 16 ? 17 : E;
        if (l.slots != E) {
            check(cudaMemset(&w->cache(0), 0, sizeof(Cache)));
            check((cudaError_t)ds41_seed(w, 0, l.slots));
        }
        pack_rows<<<dim3(D / 256, 1, n), 256>>>(w->x, w->q8, D);
        grouped_moe(0, w, l, 0, w, n);
        check(cudaDeviceSynchronize());
        if (n == 64)
            assert(w->grouped.nwide > 0);
        double err = 0, ref = 0;
        for (int r = 0; r < n; ++r) {
            for (int j = 0; j < K * D; ++j) {
                double a = w[r].down[j], b = w[r].out[j];
                err += (a - b) * (a - b);
                ref += b * b;
            }
        }
        printf("IQ type %d n=%d relative RMS %g\n", Type, n, sqrt(err / ref));
        // The gate is quantized again between the two projections.
        assert(ref > 0 && sqrt(err / ref) < 0.01);
    }
    release(w);
    check(cudaFree(bank));
}

constexpr int Ring = 8192 + 128;
static void check_prefill_attention() {
    Work *w;
    TestHistory *p;
    float *sink;
    allocate(&w, 64);
    check(cudaMallocManaged(&p, (Ring + 1536) * sizeof(TestHistory)));
    check(cudaMallocManaged(&sink, H * 4));
    for (int i = 0; i < H; i++)
        sink[i] = i * .01f;
    for (int r = 0; r < 64; r++) {
        w[r].pool = p;
        w[r].stride = sizeof(TestHistory);
        w[r].long_keys = nullptr;
        for (int j = 0; j < (Ring + 1536) / 64; j++)
            w[r].pages[j] = j;
        for (int j = 0; j < 512; j++)
            w[r].pick[j] = j * 2;
        for (int j = 0; j < 512 * H; j++)
            w[r].q[j] = ((r * 19 + j * 13) % 87 - 43) * .03f;
    }
    for (int i = 0; i < (Ring + 1536); i++) {
        for (int j = 0; j < 512; j++)
            p[i].window[20][j] = ((i * 17 + j * 19) % 71 - 35) * .02f;
        for (int j = 0; j < 256; j++)
            p[i].keys[3].values[j] = (i * 17 + j * 19) % 256;
        std::fill_n(p[i].keys[3].scales, 32, __nv_fp8_e4m3(.125f).__x);
    }
    // Simulate a 1024-row tile overwriting earlier turns of the ring.
    TestHistory *ring;
    check(cudaMallocManaged(&ring, ds41_ring_bytes((Ring + 1536) / 64, Ring, Layers)));
    auto long_keys = reinterpret_cast<SharedKeys *>(ring + Ring);
    for (int i = 0; i < (Ring + 1536); ++i)
        long_keys[key_slot(i, 3)] = p[i].keys[3];
    for (int len : {0, 256, 1280, 2048, 2496, Ring + 256}) {
        for (int i = 0; i < 64; i++)
            w[i].pos = len + i;
        unpack_selected<<<dim3(128, 1, 64), dim3(32, 4)>>>(w, 3, 1);
        attention<<<dim3(H, 1, 64), 512>>>(w, 20, 3, 1, sink);
        check(cudaDeviceSynchronize());
        std::vector<float> ref_heads(64 * H * 512);
        for (int i = 0; i < 64; i++)
            std::copy_n(w[i].out, H * 512, ref_heads.data() + i * H * 512);
        prefill_heads<4><<<dim3(H / 4, 1, 64), 512>>>(w, 20, 3, 1, sink);
        check(cudaDeviceSynchronize());
        for (int i = 0; i < 64; i++)
            for (int j = 0; j < H * 512; j++)
                assert(ref_heads[i * H * 512 + j] == w[i].out[j]);
        for (int i = 0; i < len + 1024; ++i)
            std::copy_n(p[i].window[20], 512, ring[i % Ring].window[20]);
        for (int r = 0; r < 64; ++r) {
            w[r].pool = ring;
            w[r].long_keys = long_keys;
            w[r].ring = Ring;
        }
        unpack_selected<<<dim3(128, 1, 64), dim3(32, 4)>>>(w, 3, 1);
        prefill_heads<4><<<dim3(H / 4, 1, 64), 512>>>(w, 20, 3, 1, sink);
        check(cudaDeviceSynchronize());
        for (int r = 0; r < 64; ++r)
            assert(std::equal(w[r].out, w[r].out + H * 512, ref_heads.data() + r * H * 512));
        std::vector<float> reference(w->out, w->out + H * 512);
        decode_partial<<<dim3(H, Parts), 512>>>(w, 20, 3, 1);
        decode_merge<<<H, 512>>>(w, 1, sink);
        check(cudaDeviceSynchronize());
        double err = 0, ref = 0;
        for (int j = 0; j < H * 512; ++j) {
            assert(std::isfinite(w->out[j]));
            double delta = w->out[j] - reference[j];
            err += delta * delta;
            ref += double(reference[j]) * reference[j];
        }
        // Partitioned softmax changes FP32 reduction order before FP8 rounding.
        printf("Split attention pos=%d relative RMS %g\n", len, sqrt(err / ref));
        assert(ref > 0 && sqrt(err / ref) < 0.005);
        for (int r = 0; r < 64; ++r) {
            w[r].pool = p;
            w[r].long_keys = nullptr;
        }
    }
    check(cudaFree(ring));
    puts("Rolling window and full shared KV agree");
    check(cudaFree(sink));
    release(w);
    check(cudaFree(p));
}

// Nonuniform counts and a partial final CTA exercise both the cached
// dot-product tail and the long runs passed to cuBLAS.
static void check_prompt_routes() {
    constexpr int rows = 320;
    Work *w;
    PromptScratch *p;
    allocate(&w, rows);
    check(cudaMallocManaged(&p, sizeof(PromptScratch)));
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < K; ++k)
            w[r].ids[k] = k == 0 ? 5 : 10 + (r * 17 + k * 13) % 123;
    for (int n : {64, 128, rows}) {
        sort_prompt<<<1, 512>>>(w, p, n, nullptr);
        scatter_routes<<<E, ScatterThreads>>>(p, n);
        check(cudaDeviceSynchronize());
        assert(p->segments.busy == 1 && p->segments.light == n * (K - 1));
        assert(p->experts[0] == 5 && p->segments.count[0] == n);
        std::vector<unsigned> order(n * K);
        std::iota(order.begin(), order.end(), 0);
        auto key = [=](int i) { return w[i / K].ids[i % K]; };
        auto rank = [&](int i) { return key(i) == 5 ? E : int(key(i)); };
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rank(a) < rank(b); });
        for (int j = 0; j < n * K; ++j) {
            assert(p->source[j] == order[j]);
            assert(p->ids[j] == key(order[j]));
        }
    }
    release(w);
    check(cudaFree(p));
    puts("Stable prompt route order passed");
}

static void check_small_cache() {
    Work *w;
    allocate(&w, 1);
    constexpr unsigned offset = 4;
    for (unsigned slots : {6u, 13u, 20u, 32u}) {
        assert(ds41_init(w, Layers) == 0);
        assert(ds41_seed(w, 0, slots) == 0);
        check(cudaDeviceSynchronize());
        w->expert_offset = offset;
        auto &c = w->cache(0);
        unsigned misses = 0;
        for (unsigned step = 0; step < 130; ++step) {
            unsigned expected[K], count = 0;
            for (int k = 0; k < K; ++k) {
                // All hits, partial hits, all misses, then reuse after decay.
                unsigned id = step % 4 == 0 ? k : (step % 4 == 1 && k < 3) ? k
                                          : 6 + ((step * 53 + k) % (E - 6));
                w->ids[k] = id;
                if (c.slot[id] == ~0u) expected[count++] = id;
            }
            small_cache<<<1, 32>>>(w, 0, slots);
            check(cudaDeviceSynchronize());
            misses += count;
            assert(c.count == count && c.stats[0] == (step + 1) * K && c.stats[1] == misses);
            for (int k = 0; k < K; ++k) {
                unsigned slot = w->slots[k] - offset;
                assert(slot < slots && c.expert[slot] == w->ids[k]);
            }
            for (unsigned j = 0; j < count; ++j) {
                assert(c.miss[j] == expected[j]);
                assert(c.dst[j] == c.slot[expected[j]] + offset);
            }
            for (unsigned i = 0; i < slots; ++i)
                assert(c.expert[i] < E && c.slot[c.expert[i]] == i);
            for (int e = 0; e < E; ++e)
                assert(c.slot[e] == ~0u || (c.slot[e] < slots && c.expert[c.slot[e]] == unsigned(e)));
        }
    }
    release(w);
    puts("Small expert cache hit, miss, replacement, decay and stream offset checks passed");
}

static void check_prompt_borrow() {
    Work *owner, *rows;
    allocate(&owner, 1);
    allocate(&rows, 3);
    assert(ds41_init(owner, Layers) == 0);
    assert(ds41_seed(owner, 39, 23) == 0);
    check(cudaMemset(rows, 0xab, 3 * sizeof(Work)));
    check(cudaDeviceSynchronize());
    auto &c = owner->cache(39);
    c.age[32] = 101;
    c.tick = 102;
    c.stats[0] = 18;
    c.stats[1] = 5;
    assert(ds41_seed(owner, 0, 23) == 0);
    assert(ds41_prompt_cache_range(0, rows, owner, 3, 39, Layers) == 0);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < 23; ++i) {
        assert(owner->cache(0).slot[i] == ~0u && owner->cache(0).expert[i] == ~0u);
        assert(c.slot[i] == unsigned(i) && c.expert[i] == unsigned(i));
    }
    assert(ds41_prompt_cache_range(0, rows, owner, 3, 40, Layers) == 0);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < E; ++i) {
        assert(c.slot[i] == ~0u && c.expert[i] == ~0u);
        assert(rows->cache(39).slot[i] == ~0u && rows->cache(39).age[i] == 0);
    }
    assert(!rows[2].pool && !rows[2].long_keys && !rows[2].expert_offset);
    assert(c.tick == 102 && c.age[32] == 101);
    rows->cache(39).stats[0] = 600;
    rows->cache(39).stats[1] = 300;
    assert(ds41_prompt_cache_range(0, rows, owner, 0, 0, Layers) == 0);
    check(cudaDeviceSynchronize());
    assert(c.stats[0] == 618 && c.stats[1] == 305);
    for (int j = 0; j < K; ++j) owner->ids[j] = j;
    small_cache<<<1, 32>>>(owner, 39, 23);
    check(cudaDeviceSynchronize());
    assert(c.count == K);
    for (int j = 0; j < K; ++j) assert(c.expert[owner->slots[j]] == unsigned(j));
    release(rows);
    release(owner);
    puts("Prompt borrow invalidates stale slots and preserves decode counters");
}

// A complete 1M history with reversed physical pages and known exact
// scores. Two simultaneous rows must not alias the stream's score scratch.
__global__ void seed_history(Work *w, int source, int ratio) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MaxContext / ratio) return;
    auto &row = keys(w, (i + 1) * ratio - 1, source);
    row.index[0] = (i >= MaxContext / ratio - 512 ? 4 : 2) | ((i < 512 ? 4 : 2) << 4);
    row.exponent[0] = 127;
    for (int j = 0; j < 256; ++j)
        row.values[j] = uint8_t(i + j);
    for (int j = 0; j < 32; ++j)
        row.scales[j] = __nv_fp8_e4m3(float((i + j) % 15)).__x;
}
__global__ void selected_history(Work *w, int src, int ratio) {
    w += blockIdx.z;
    int i = threadIdx.x;
    w->out[i] = float(key(w, 20, src, i + 128, 128, MaxContext / ratio)[0]);
}
// Make the last visible key (and any out-of-bounds tail) outrank all
// older keys. The second query reads the high nibble through iq[1].
__global__ void seed_rerank(Work *w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto &row = keys(w, i, 3);
    row.index[0] = (i >= n - 1 ? 7 : i % 43 == 0 ? 4 : 2) << 4;
}

// Use known layer-20 scores independent of the next indexer's query. Its
// highest-scoring keys include positions that the shortlist must exclude.
static void check_candidates(Work *w) {
    float *wire;
    check(cudaMalloc(&wire, sizeof(State) + SharedBytes));
    for (int n : {16384, 16385, 16391, 16392, 131072, 131073, 228524, 524291, MaxContext}) {
        w[0].pos = w[1].pos = n - 1;
        std::vector<float> scores(n);
        std::vector<int> blocks((n + 7) / 8);
        std::iota(blocks.begin(), blocks.end(), 0);
        for (int i = 0; i < n; ++i)
            scores[i] = i / 8 == blocks.back() ? -100.f : float((i * 31) % 997);
        float *dst = n > LocalScores ? w->long_scores : w->rank;
        check(cudaMemcpy(dst, scores.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        if (n > CandidateSpan) {
            const int newest = blocks.back();
            auto score = [&](int b) {
                const float *p = scores.data() + b * 8;
                return b == newest ? 1000.f : *std::max_element(p, p + 8);
            };
            std::stable_sort(blocks.begin(), blocks.end(), [&](int a, int b) { return score(a) > score(b); });
            blocks.resize(2048);
            std::sort(blocks.begin(), blocks.end());
            shortlist<<<1, 512>>>(w);
            check(cudaDeviceSynchronize());
            assert(std::equal(blocks.begin(), blocks.end(), w->candidates));
        }
        // Simulate a stage boundary after layer 20.
        seed_rerank<<<(n + 255) / 256, 256>>>(w, n);
        assert(ds41_exchange(nullptr, w, wire, true, 1, true) == 0);
        assert(ds41_exchange(nullptr, w + 1, wire, false, 1, true) == 0);
        rank_keys<<<512, dim3(32, 4)>>>(w + 1, 3, 1, true);
        top512<<<1, 512>>>(w + 1, 1, true);
        check(cudaDeviceSynchronize());
        std::vector<int> expected;
        for (int b : blocks)
            for (int i = b * 8; i < std::min(n, b * 8 + 8); ++i)
                expected.push_back(i);
        assert(expected.back() == n - 1);
        auto score = [n](int i) { return i == n - 1 ? 7 : i % 43 == 0 ? 4 : 2; };
        std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return score(a) > score(b); });
        std::sort(expected.begin(), expected.begin() + 512);
        assert(std::equal(expected.begin(), expected.begin() + 512, w[1].pick));
        if (n > CandidateSpan) {
            assert(std::equal(blocks.begin(), blocks.end(), w[1].candidates));
            // The newest block is pinned even when its maximum is smallest.
            // A partially filled block must not expose future positions.
            assert(expected.size() == CandidateSpan - 7 + (n - 1) % 8);
        }
    }
    check(cudaFree(wire));
    puts("Layer-20 shortlist, later reranking and pipeline exchange passed");
}

static void check_long_history() {
    Work *w;
    History *pool;
    float *scores;
    allocate(&w, 2);
    check(cudaMemset(w, 0, 2 * sizeof(Work)));
    check(cudaMalloc(&pool, ds41_ring_bytes(MaxContext / 64, Ring, Layers)));
    check(cudaMemset(pool, 0, ds41_ring_bytes(MaxContext / 64, Ring, Layers)));
    check(cudaMalloc(&scores, ds41_score_bytes(MaxContext)));
    std::vector<uint32_t> pages(MaxContext / 64);
    std::iota(pages.rbegin(), pages.rend(), 0);
    for (int r = 0; r < 2; ++r) {
        assert(ds41_bind(w + r, pool, 0, Ring, scores, Layers) == 0);
        assert(ds41_input(nullptr, w + r, MaxContext - 1, 0, pages.data()) == 0);
        check(cudaDeviceSynchronize());
        w[r].iq[r] = 1.f;
        w[r].iw[0] = 1.f;
    }
    for (int src = 0; src < 4; ++src) {
        int ratio = src == 3 ? 1 : 2;
        seed_history<<<MaxContext / 256, 256>>>(w, src, ratio);
        rank_keys<<<dim3(512, 1, 2), dim3(32, 4)>>>(w, src, ratio, false);
        top512<<<dim3(1, 1, 2), 512>>>(w, ratio, false);
        unpack_selected<<<dim3(128, 1, 2), dim3(32, 4)>>>(w, src, ratio);
        selected_history<<<dim3(1, 1, 2), 512>>>(w, src, ratio);
        check(cudaDeviceSynchronize());
        for (int r = 0; r < 2; ++r) {
            for (int i = 0; i < 512; ++i) {
                int expected = i + (r ? 0 : MaxContext / ratio - 512);
                assert(w[r].pick[i] == expected);
                const float e2m1[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
                for (int j = 0; j < 512; ++j) {
                    int code = (expected + j / 2) >> (4 * (j % 2));
                    float value = (code & 8 ? -1.f : 1.f) * e2m1[code & 7] * ((expected + j / 16) % 15);
                    float got = float(w[r].selected[i][j]);
                    assert(!memcmp(&value, &got, sizeof(float)));
                    if (j == 0) assert(w[r].out[i] == value);
                }
            }
        }
    }
    check_candidates(w);
    check(cudaFree(scores));
    check(cudaFree(pool));
    release(w);
    puts("1M reversed pages, all four sources and independent row scores passed");
}

// Exhaust every E2M1 midpoint, including both signs and adjacent values.
__global__ void check_pairs() {
    __shared__ uint8_t codes[256];
    int j = threadIdx.x;
    for (int sign = -1; sign <= 1; sign += 2) {
        float x = float(j) / 64 * sign;
        store_pair(codes, j, x);
        __syncthreads();
        float y = fp4(codes[j / 2] >> ((j & 1) * 4));
        assert(__float_as_uint(y) == __float_as_uint(round4(x)));
        __syncthreads();
    }
}

static void check_inputs() {
    constexpr int count = 513;
    Work *w;
    allocate(&w, count);
    std::vector<uint32_t> pages(MaxContext / 64), ids(count);
    std::iota(pages.rbegin(), pages.rend(), 0);
    std::iota(ids.begin(), ids.end(), 41);
    for (int start : {63, MaxContext - count}) {
        assert(ds41_inputs(nullptr, w, start, count, ids.data(), pages.data()) == 0);
        for (int r : {0, 1, 64, 511, 512}) {
            int fields[2];
            check(cudaMemcpy(fields, &w[r].pos, sizeof(fields), cudaMemcpyDeviceToHost));
            assert(fields[0] == start + r && fields[1] == int(ids[r]));
            std::vector<uint32_t> visible((start + r) / 64 + 1);
            check(cudaMemcpy(visible.data(), w[r].pages, visible.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            assert(std::equal(visible.begin(), visible.end(), pages.begin()));
        }
    }
    assert(ds41_inputs(nullptr, w, MaxContext - 1, 2, ids.data(), pages.data()) == cudaErrorInvalidValue);
    release(w);
}

int main() {
    check_inputs();
    check_pairs<<<1, 512>>>();
    check(cudaDeviceSynchronize());
    check_long_history();
    check_prompt_borrow();
    check_small_cache();
    check_prompt_routes();
    check_prefill_attention();
    check_grouped_moe<block_iq1_s, 19>();
    check_grouped_moe<block_iq1_m, 29>();
    check_tiles();
    check_draft();
    Work *w;
    allocate(&w, 1);
    check(cudaMallocManaged(&w->long_scores, MaxContext * sizeof(float)));
    for (int n : {513, 1024, 1031, 16127, 16384, 16385, 65536, 131071, 131072, 131073, 262144, 524287, 524288, 1048575, MaxContext}) {
        w->pos = n - 1;
        float *scores = n > LocalScores ? w->long_scores : w->rank;
        std::vector<int> reference(n);
        std::iota(reference.begin(), reference.end(), 0);
        for (int i : reference)
            scores[i] = n == 131071 ? 1.f : (i * 71 % 109) - 54;
        std::stable_sort(reference.begin(), reference.end(),
                         [&](int a, int b) { return scores[a] > scores[b]; });
        reference.resize(512);
        std::sort(reference.begin(), reference.end());
        top512<<<1, 512>>>(w, 1, false);
        check(cudaDeviceSynchronize());
        assert(std::equal(reference.begin(), reference.end(), w->pick));
    }

    std::vector<uint32_t> pages(MaxContext / 64);
    std::iota(pages.rbegin(), pages.rend(), 0);
    check(cudaMemset(w->pages, 0xff, sizeof(w->pages)));
    assert(ds41_input(nullptr, w, MaxContext - 1, 7, pages.data()) == cudaSuccess);
    check(cudaDeviceSynchronize());
    assert(std::equal(pages.begin(), pages.end(), w->pages));
    assert(ds41_input(nullptr, w, MaxContext, 7, pages.data()) == cudaErrorInvalidValue);

    check(cudaFree(w->long_scores));
    assert(sizeof(TestHistory) == history_bytes(Layers));
    assert(ds41_ring_bytes(MaxContext / 64, Ring, Layers) == Ring * sizeof(TestHistory) + size_t(MaxContext) * 920);
    for (size_t p = 0; p < MaxContext; p += 2) {
        size_t base = (p / 2) * 5;
        for (int i = 0; i < 3; ++i) assert(key_slot(p + 1, i) == base + i);
        assert(key_slot(p, 3) == base + 3 && key_slot(p + 1, 3) == base + 4);
    }
    // Model-native FP8 and scaled E2M1 values are exactly representable.
    for (int byte = 0; byte < 256; ++byte) {
        __nv_fp8_e4m3 value;
        value.__x = byte;
        float x = float(value);
        if (!std::isfinite(x)) continue;
        for (float factor : {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f}) {
            float v = x * factor, stored = float(Stored(v));
            assert(!memcmp(&v, &stored, sizeof(v)));
        }
    }
    uint8_t *slot;
    check(cudaMallocManaged(&slot, sizeof(w->rows)));
    for (size_t i=0;i<sizeof(w->rows);i++) slot[i] = (i * 59) & 255;
    assert(ds41_reuse_rows(nullptr,w,slot) == cudaSuccess);
    check(cudaDeviceSynchronize());
    assert(std::equal(slot, slot + sizeof(w->rows), w->rows));
    Work *targets;
    check(cudaMallocManaged(&targets, 3 * sizeof(Work)));
    check(cudaMemset(targets, 0xff, 3 * sizeof(Work)));
    uint32_t ids[] = {0,~0u,0};
    assert(ds41_gather_rows(nullptr,targets,slot,ids,3)==cudaSuccess);
    check(cudaDeviceSynchronize());
    for (int i : {0,2}) assert(std::equal(slot,slot+sizeof(w->rows),targets[i].rows));
    assert(targets[1].rows[0]==255);
    check(cudaFree(targets));
    check(cudaFree(slot));
    puts("1M stable ranking, page boundary and Engram packet copy passed");

    // Protect a prefix and cycle through enough misses to evict every dynamic slot.
    constexpr int keep = 159, slots = 255;
    auto &c = w->cache(0);
    assert(ds41_init(w, Layers) == 0);
    assert(ds41_seed(w, 0, slots) == 0);
    for (int i = 0; i < 200; i++) {
        for (int j = 0; j < K; j++)
            w->ids[j] = (i * 79 + j * 33) % E;
        expert_lru_ensure_partial(w->ids, K, c.slot, c.expert, c.age, &c.tick, slots, keep, w->slots, c.miss,
                                  c.dst, &c.count, c.stats, 0);
        check(cudaDeviceSynchronize());
        for (int j = 0; j < K; j++) {
            assert(w->slots[j] < slots);
            assert(c.expert[w->slots[j]] == w->ids[j]);
        }
        for (unsigned j = 0; j < c.count; j++) {
            assert(c.dst[j] >= keep && c.dst[j] < slots);
            assert(c.miss[j] + keep == c.expert[c.dst[j]]);
        }
        for (int j = 0; j < keep; j++)
            assert(c.slot[j] == j);
    }
    check_engram(w);
    check_down(w);
    release(w);
    puts(
        "V4.1 Engram rows, multi-head prefill, grouped experts, tiled projections, paged pairs, draft projections, FP4, top-512, packed projections and expert cache checks passed");
}

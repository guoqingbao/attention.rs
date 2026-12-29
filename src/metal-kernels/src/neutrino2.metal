// FERMV510. Keep the checkpoint's packed expert streams and rotate the
// activations instead of materializing 128 dense matrices per projection.
#include "metal_dtype.metal"
using bf = bfloat16_t;

kernel void n2_rotate(device const float *x, device const float *signs,
                      device const float *q, device float *out,
                      uint row [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]],
                      uint h [[threads_per_threadgroup]]) {
    threadgroup float a[2304];
    uint base = row * 9 * h;
    for (uint i = t; i < 9*h; i += h)
        a[i] = signs[i] * x[base + i];
    for (uint step = 1; step < h; step *= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint i = (t / step) * 2 * step + t % step;
        for (; i < 9*h; i += 2*h) {
            float u = a[i], v = a[i+step];
            a[i] = u+v;
            a[i+step] = u-v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 9; ++j) {
        float sum = 0;
        for (uint k = 0; k < 9; ++k)
            sum += q[j*9+k] * a[k*h+t];
        out[base+j*h+t] = sum * rsqrt(float(h));
    }
}

// Bucket routes on device. Each expert's range starts on a multiple of
// four. The extra bucket keeps out-of-range IDs away from real experts.
kernel void n2_routes(device const uint *ids, device int *routes, constant uint &n,
                      uint t [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint cursor[129];
    if (t < 129) atomic_store_explicit(cursor+t, 0, memory_order_relaxed);
    for (uint i=t; i<n+4*129; i+=256) routes[i] = -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=t; i<n; i+=256)
        atomic_fetch_add_explicit(cursor+min(ids[i],128u), 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!t) {
        uint offset = 0;
        for (uint e=0; e<129; ++e) {
            uint count = atomic_load_explicit(cursor+e, memory_order_relaxed);
            atomic_store_explicit(cursor+e, offset, memory_order_relaxed);
            offset += (count+3)&~3u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i=t; i<n; i+=256) {
        uint j = atomic_fetch_add_explicit(cursor+min(ids[i],128u), 1, memory_order_relaxed);
        routes[j] = i;
    }
}

// One SIMD group per output row. Reuse each decoded float4 for up to
// four inputs during prefill. Decode skips the route table entirely.
template<uint G>
kernel void n2_expert_impl(device const float4 *x, device const uint *ids,
                           device const uchar *bits, device const uint2 *info,
                           device const float *alpha, device const float4 *lut,
                           device float *out, device const int *routes, constant uint &width,
                           uint2 group [[threadgroup_position_in_grid]],
                           uint warp [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.x*4+warp;
    int route[G];
    for (uint j=0; j<G; ++j)
        route[j] = G==1 ? int(group.y) : routes[group.y*G+j];
    if (route[0]<0) return;
    uint e = ids[route[0]];
    if (e >= 128) {
        if (!lane)
            for (uint j=0; j<G; ++j)
                if (route[j]>=0) out[route[j]*2304+row] = 0;
        return;
    }
    uint2 meta = info[e];
    uint rate = meta.y, bytes = 18*rate;
    bits += meta.x + row*(width/576)*bytes;
    float sum[G] = {};
    uint base[G];
    for (uint j=0; j<G; ++j) {
        uint index = max(0,route[j]);
        base[j] = (width == 2304 ? index/8 : index)*(width/4);
    }
    // The 16-bit state wraps within a 144-code tile, never into the next row.
    for (uint i=lane; i<width/4; i+=32) {
        device const uchar *p = bits + (i/144)*bytes;
        uint end = (i%144+1)*rate, last = (end-1)/8;
        uint window = (uint(p[last < 2 ? last+bytes-2 : last-2]) << 16) |
                      (uint(p[last ? last-1 : bytes-1]) << 8) | p[last];
        uint state = (window >> (8*last+8-end)) & 65535;
        float4 w = lut[state];
        for (uint j=0; j<G; ++j)
            sum[j] += dot(x[base[j]+i],w);
    }
    for (uint j=0; j<G; ++j) {
        float y = simd_sum(sum[j]);
        if (!lane && route[j]>=0) out[route[j]*2304+row] = y*alpha[e*2304+row];
    }
}

template [[host_name("n2_expert")]] kernel decltype(n2_expert_impl<1>) n2_expert_impl<1>;
template [[host_name("n2_grouped")]] kernel decltype(n2_expert_impl<4>) n2_expert_impl<4>;

// Bias changes which experts win, never the weights used by SiTU.
kernel void n2_topk(device const float *x, device const float *bias,
                    device float *weights, device uint *ids, constant uint &biased,
                    uint row [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    float score[4], prob[4];
    for (uint i=0; i<4; ++i) {
        uint e = i*32+lane;
        prob[i] = 1.f/(1.f+exp(-x[row*128+e]));
        score[i] = prob[i] + (biased ? bias[e] : 0.f);
    }
    for (uint k=0; k<8; ++k) {
        uint j = 0;
        for (uint i=1; i<4; ++i)
            if (score[i] > score[j]) j = i;
        float best = simd_max(score[j]);
        uint winner = simd_min(score[j] == best ? j*32+lane : 128u);
        if (winner == j*32+lane) {
            weights[row*8+k] = prob[j];
            ids[row*8+k] = winner;
            score[j] = -INFINITY;
        }
    }
}

kernel void n2_situ(device const float *x, device const float *w, device float *out,
                    uint i [[thread_position_in_grid]]) {
    uint j = i/1152;
    float g = x[i+j*1152], u = x[i+(j+1)*1152];
    float sum = 1.e-20f;
    for (uint k=0; k<8; ++k) sum += w[(j/8)*8+k];
    out[i] = (w[j]*8.f/sum) * 4.f*tanh(g*0.25f)/(1.f+exp(-g)) * 25.f*tanh(u*0.04f);
}

// One thread owns a channel and its three previous inputs. Each visit has
// a distinct slice of history. Dynamic taps run in reverse temporal order.
kernel void n2_kv_conv(device const bf *k, device const bf *v,
                       device const float4 *kw, device const float4 *vw,
                       device const float4 *kd, device const float4 *vd,
                       device float *hist, device float *ko, device float *vo,
                       constant uint2 &args, uint tid [[thread_position_in_grid]]) {
    uint i = tid%1024;
    bool value = tid >= 1024;
    device const bf *x = value ? v : k;
    device float *out = value ? vo : ko;
    device const float4 *taps = value ? vd : kd;
    float4 w = (value ? vw : kw)[i];
    hist += value ? 3072 : 0;
    float3 prev(hist[i],hist[1024+i],hist[2048+i]);
    for (uint j=0; j<args.x; ++j) {
        float y = float(x[j*1024+i]);
        float4 xs(prev,y);
        float z = y + dot(xs,w);
        if (args.y) z += dot(xs,taps[j*8+i/128].wzyx);
        out[j*1024+i] = z * (args.y ? 1.f/3.f : 0.4472135955f);
        prev = xs.yzw;
    }
    hist[i] = prev.x;
    hist[1024+i] = prev.y;
    hist[2048+i] = prev.z;
}

kernel void n2_post_conv(device const void *x, device const float4 *weight,
                         device float *hist, device const float *residual,
                         device float *out, constant uint *args,
                         uint i [[thread_position_in_grid]]) {
    bool moe = args[1];
    hist += 3*(2048+(moe ? 2304 : 0));
    float3 prev(hist[i],hist[2304+i],hist[4608+i]);
    float4 w = weight[i];
    for (uint j=0; j<args[0]; ++j) {
        float y = 0;
        if (moe) {
            for (uint r=0; r<8; ++r)
                y += ((device const float *)x)[(j*8+r)*2304+i];
        } else {
            y = float(((device const bf *)x)[j*2304+i]);
        }
        float4 xs(prev,y);
        float z = y + dot(xs,w);
        out[j*2304+i] = (args[2] ? residual[j*2304+i] : 0.f) + z*0.4472135955f;
        prev = xs.yzw;
    }
    hist[i] = prev.x;
    hist[2304+i] = prev.y;
    hist[4608+i] = prev.z;
}

kernel void n2_softcap(device const bf *x, device float *out, constant uint &n,
                      uint i [[thread_position_in_grid]]) {
    if (i<n) out[i] = 30.f*tanh(float(x[i])/30.f);
}

// All lanes need the reduction. Exchange eight SIMD sums via threadgroup
// memory, then broadcast the total within each group.
template<typename T>
inline T n2_sum(T v, uint t, threadgroup T *scratch) {
    T partial = simd_sum(v);
    uint lane = t%32;
    if (!lane) scratch[t/32] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    T sum = simd_sum(lane < 8 ? scratch[lane] : T(0));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

kernel void n2_mix(device const float *x0, device const float *x1,
                   device const float *x2, device const float *x3,
                   device const float *x4, device const float *q, device float *out,
                   constant uint2 &args, uint2 group [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]]) {
    device const float *bank[] = {x0,x1,x2,x3,x4};
    threadgroup float2 scratch[8];
    uint count = args.x, base = group.x * 2304;
    q += group.y * 2304;
    out += (group.y * args.y + group.x) * 2304;
    float norm[5], score[5], mx = -INFINITY;
    for (uint b=0; b<count; ++b) {
        float2 pair(0);
        for (uint j=tid; j<2304; j+=256) {
            float x = bank[b][base+j];
            pair += float2(x*x,x*q[j]);
        }
        pair = n2_sum(pair,tid,scratch);
        norm[b] = rsqrt(pair.x/2304.f+1.e-6f);
        score[b] = pair.y*norm[b]/48.f;
        mx = max(mx,score[b]);
    }
    float den = 0;
    for (uint b=0; b<count; ++b) {
        score[b] = exp(score[b]-mx);
        den += score[b];
    }
    float y[9] = {};
    for (uint b=0; b<count; ++b) {
        float w = score[b]*norm[b]/den;
        for (uint i=0; i<9; ++i)
            y[i] += bank[b][base+tid+256*i]*w;
    }
    for (uint i=0; i<9; ++i) out[tid+256*i] = y[i];
}

kernel void n2_prepare(device const float *x, device const float *msg, device float *out,
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    device const float *a = (row%2 ? msg : x) + (row/2)*2304;
    float ss = 0;
    for (uint j=tid; j<2304; j+=256) ss += a[j]*a[j];
    float scale = rsqrt(n2_sum(ss,tid,scratch)/2304.f + 1.e-6f);
    for (uint j=tid; j<2304; j+=256) out[row*2304+j] = a[j]*scale;
}

kernel void n2_control(device const float *x, device const float *msg, device const float *gate,
                       device const float *norm, device float *out,
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    uint base = row*2304;
    float vals[9], ss = 0;
    for (uint j=0; j<9; ++j) {
        uint i = tid+256*j;
        float v = (1.f-tanh(gate[2*base+2304+i]))*x[base+i] + tanh(gate[2*base+i])*msg[base+i];
        vals[j] = v;
        ss += v*v;
    }
    float scale = rsqrt(n2_sum(ss,tid,scratch)/2304.f + 1.e-6f);
    for (uint j=0; j<9; ++j) {
        uint i = tid+256*j;
        out[base+i] = vals[j]*scale*norm[i];
    }
}

// 24 query heads, 8 keys, 8 values and 24 narrow relative projections.
kernel void n2_heads(device const bf *qrg, device const float *k, device const float *v,
                     device const float *qs, device const float *rs, device float *qo,
                     device float *ko, device float *vo, device float *ro,
                     uint2 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint t = group.x, h = group.y;
    if (h >= 40) {
        uint j = (h-40)*16+lane;
        float a = lane < 16 ? float(qrg[t*6528+3072+j])*rs[j] : 0.f;
        float scale = rsqrt(max(1.f,simd_sum(a*a)/64.f));
        if (lane < 16) ro[t*384+j] = a*scale;
        return;
    }
    uint j = (h<24 ? h : h%8)*128 + 4*lane;
    uint base = t*(h<24 ? 3072 : 1024)+j;
    float4 a;
    for (uint i=0; i<4; ++i)
        a[i] = h<24 ? float(qrg[t*6528+j+i])*qs[j+i] : (h<32 ? k : v)[base+i];
    float ss = simd_sum(dot(a,a));
    float scale = h>=32 ? rsqrt(ss/128.f+1.e-6f) : rsqrt(max(1.f,ss/512.f));
    device float *dst = h<24 ? qo : (h<32 ? ko : vo);
    for (uint i=0; i<4; ++i) dst[base+i] = a[i]*scale;
}

// KV is token-major with 8 heads of 128 values. Each Q8_0 group occupies
// 34 bytes. Avoid vector loads that assume a wider alignment than two.
struct N2Q8 {
    half scale;
    char values[32];
};
static_assert(sizeof(N2Q8) == 34, "Q8_0 stride");

inline void n2_write(device void *cache, ulong i, float x, bool q8) {
    if (q8) {
        device N2Q8 &block = ((device N2Q8 *)cache)[i/32];
        float m = simd_max(abs(x));
        if (i%32 == 0) block.scale = half(m/127.f);
        block.values[i%32] = m > 0.f ? char(rint(x*(127.f/m))) : 0;
    } else {
        ((device bf *)cache)[i] = bf(x);
    }
}

inline float4 n2_read(device const void *cache, ulong i, bool q8) {
    float4 x;
    if (q8) {
        device const N2Q8 &block = ((device const N2Q8 *)cache)[i/32];
        for (uint j=0; j<4; ++j) x[j] = float(block.values[i%32+j]);
        x *= float(block.scale);
    } else {
        for (uint j=0; j<4; ++j) x[j] = float(((device const bf *)cache)[i+j]);
    }
    return x;
}

kernel void n2_append(device const float *k, device const float *v,
                      device void *kc, device void *vc, device const uint *pages,
                      constant uint4 &args, uint t [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    uint bs = args.x, pos = args.y+t;
    ulong slot = ulong(pages[pos/bs])*bs + pos%bs;
    for (uint i=tid; i<1024; i+=256) {
        n2_write(kc,slot*1024+i,k[t*1024+i],args.z);
        n2_write(vc,slot*1024+i,v[t*1024+i],args.z);
    }
}

// A SIMD group owns one query head. Decode splits the context across
// groups, counting the zero-valued sink only in partition zero.
kernel void n2_attention(device const float *q, device const float *rel,
                         device const float *table, device const float *sink,
                         device const bf *qrg, device const void *k, device const void *v,
                         device const uint *pages, device bf *out, device float *partial,
                         constant uint4 &args, uint3 group [[threadgroup_position_in_grid]],
                         uint3 grid [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint t = group.x, h = group.y, row = t*24+h;
    uint bs = args.x, p = args.y+t;
    bool full = args.w, split = grid.z>1;
    uint begin = (full ? 0u : max(1023u,p)-1023) + group.z*128;
    uint end = split ? min(p,begin+127) : p;
    float tau = full ? 1.f + 0.1f*log(max(1.f,float(p+1)/8192.f)) : 1.f;
    float4 query;
    for (uint j=0; j<4; ++j) query[j] = q[row*128+4*lane+j]*(tau*0.08838834764831845f);
    float r = lane<16 ? rel[row*16+lane]*tau : 0.f;
    float mx = group.z ? -INFINITY : sink[row], den = group.z ? 0.f : 1.f;
    float4 acc(0);
    for (uint pos=begin; pos<=end; ++pos) {
        ulong offset = (ulong(pages[pos/bs])*bs+pos%bs)*1024 + (h/3)*128 + lane*4;
        float z = dot(query,n2_read(k,offset,args.z));
        uint lag = p-pos;
        if (lag<1024 && lane<16) z += r*table[lane*1024+lag];
        z = simd_sum(z);
        float m = max(mx,z), scale = exp(mx-m), w = exp(z-m);
        acc = acc*scale + w*n2_read(v,offset,args.z);
        den = den*scale+w;
        mx = m;
    }
    if (split) {
        partial += (h*grid.z+group.z)*132;
        for (uint j=0; j<4; ++j) partial[4*lane+j] = acc[j];
        if (!lane) {
            partial[128] = mx;
            partial[129] = den;
        }
    } else {
        for (uint j=0; j<4; ++j) {
            uint i = lane*4+j;
            float gate = float(qrg[t*6528+3456+h*128+i]);
            out[row*128+i] = bf((acc[j]/den)/(1.f+exp(-gate)));
        }
    }
}

kernel void n2_merge(device const float *partial, device const bf *qrg, device bf *out,
                     constant uint &parts, uint h [[threadgroup_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]]) {
    partial += h*parts*132;
    float m = -INFINITY;
    for (uint i=0; i<parts; ++i) m = max(m,partial[i*132+128]);
    float sum = 0, acc = 0;
    for (uint i=0; i<parts; ++i) {
        float w = exp(partial[i*132+128]-m);
        acc += w*partial[i*132+t];
        sum += w*partial[i*132+129];
    }
    float gate = float(qrg[3456+h*128+t]);
    out[h*128+t] = bf((acc/sum)/(1.f+exp(-gate)));
}

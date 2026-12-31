#include "gguf_utils.metal"
#include "metal_dtype.metal"

// The host has already gathered the requested rows in token order.
// Each thread expands four consecutive values directly into the activation dtype.
inline float row_value(device const block_q8_0 &b, uint j) {
    return dequant_q8_0(&b, j);
}

inline float row_value(device const block_iq4_nl &b, uint j) {
    const uchar packed = b.qs[j % 16];
    const uint code = j < 16 ? packed & 15 : packed >> 4;
    return float(b.d) * float(kvalues_iq4nl[code]);
}

template<typename Block, typename T>
kernel void unpack_rows(device const Block *src [[buffer(0)]],
                        device T *dst [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    const uint j = (i % 8) * 4;
    #pragma unroll
    for (uint k = 0; k < 4; ++k) {
        dst[4 * i + k] = T(row_value(src[i / 8], j + k));
    }
}

#define ROWS(F, T, NAME) \
    template [[host_name("unpack_rows_" #F "_" #NAME)]] kernel void unpack_rows<block_##F, T>(device const block_##F *, device T *, uint);
ROWS(q8_0, float, f32)
ROWS(q8_0, half, f16)
ROWS(q8_0, bfloat16_t, bf16)
ROWS(iq4_nl, float, f32)
ROWS(iq4_nl, half, f16)
ROWS(iq4_nl, bfloat16_t, bf16)

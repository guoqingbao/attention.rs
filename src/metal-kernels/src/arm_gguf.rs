//! Single-vector projections over packed GGUF rows on Apple silicon.
//! Only eight weights at a time are expanded. Activations stay in f32.
use candle_core::{
    quantized::GgmlDType::{self, *},
    Result,
};
use std::arch::aarch64::*;

include!(concat!(env!("OUT_DIR"), "/iq_tables.rs"));

pub fn supports(ty: GgmlDType) -> bool {
    matches!(ty, IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S | Q2K | Q3K)
}

/// Project one vector into a contiguous, possibly unaligned range of output rows.
pub fn gemv(ty: GgmlDType, weights: &[u8], x: &[f32], out: &mut [f32]) -> Result<()> {
    if !supports(ty) || x.is_empty() || x.len() % 256 != 0 {
        candle_core::bail!(
            "unsupported Arm GGUF projection {ty:?} with {} columns",
            x.len()
        )
    }
    let stride = x.len() / 256 * ty.type_size();
    if out.len().checked_mul(stride) != Some(weights.len()) {
        candle_core::bail!("invalid Arm GGUF row count or truncated weights")
    }
    // SAFETY: NEON is part of the macOS arm64 ABI.
    unsafe {
        match ty {
            Q2K => project::<84>(Q2K, weights, x, out, stride),
            Q3K => project::<110>(Q3K, weights, x, out, stride),
            IQ2_XXS => project::<66>(IQ2_XXS, weights, x, out, stride),
            IQ2_XS => project::<74>(IQ2_XS, weights, x, out, stride),
            IQ2_S => project::<82>(IQ2_S, weights, x, out, stride),
            IQ3_XXS => project::<98>(IQ3_XXS, weights, x, out, stride),
            IQ3_S => project::<110>(IQ3_S, weights, x, out, stride),
            _ => unreachable!(),
        }
    }
    Ok(())
}

#[inline]
fn scale(b: &[u8]) -> f32 {
    half::f16::from_le_bytes([b[0], b[1]]).to_f32()
}

#[inline]
fn nibble(b: u8, i: usize) -> u8 {
    (b >> (4 * (i & 1))) & 15
}

// Each group contains eight weights. IQ2 uses one eight-byte codebook entry,
// IQ3 uses two four-byte entries. The XXS layouts pack four seven-bit sign
// indices and a four-bit scale into the same word.
#[inline(always)]
fn iq_group(ty: GgmlDType, q: &[u8], i: usize) -> (u64, u8, f32) {
    let group = i / 4;
    let lane = i % 4;
    let iq2 = |s: u8| (2 * s + 1) as f32 * 0.125;
    match ty {
        IQ2_XXS | IQ3_XXS => {
            let off = if ty == IQ2_XXS {
                group * 8 + 4
            } else {
                64 + group * 4
            };
            let word = u32::from_le_bytes(q[off..off + 4].try_into().unwrap());
            let signs = KSIGNS_IQ2XS[((word >> (7 * lane)) & 127) as usize];
            let d = iq2((word >> 28) as u8);
            if ty == IQ2_XXS {
                (IQ2XXS_GRID[q[group * 8 + lane] as usize], signs, d)
            } else {
                let grid = |j: usize| IQ3XXS_GRID[q[j] as usize] as u64;
                (grid(2 * i) | grid(2 * i + 1) << 32, signs, 2. * d)
            }
        }
        IQ2_XS => {
            let v = u16::from_le_bytes([q[2 * i], q[2 * i + 1]]) as usize;
            (
                IQ2XS_GRID[v & 511],
                KSIGNS_IQ2XS[v >> 9],
                iq2(nibble(q[64 + group], i / 2)),
            )
        }
        IQ2_S => {
            let hi = (q[64 + group] >> (2 * lane)) & 3;
            let idx = q[i] as usize | (hi as usize) << 8;
            (IQ2S_GRID[idx], q[32 + i], iq2(nibble(q[72 + group], i / 2)))
        }
        IQ3_S => {
            let grid = |j: usize| {
                let hi = (q[64 + group] >> (j % 8)) & 1;
                IQ3S_GRID[q[j] as usize | (hi as usize) << 8] as u64
            };
            let d = 1 + 2 * nibble(q[104 + group / 2], group);
            (grid(2 * i) | grid(2 * i + 1) << 32, q[72 + i], d as f32)
        }
        _ => unreachable!(),
    }
}

#[target_feature(enable = "neon")]
fn project<const BYTES: usize>(
    ty: GgmlDType,
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    stride: usize,
) {
    for (row, y) in weights.chunks_exact(stride).zip(out) {
        let mut lo = vdupq_n_f32(0.);
        let mut hi = lo;
        for (b, xb) in row.chunks_exact(BYTES).zip(x.chunks_exact(256)) {
            let d = match ty {
                Q2K => scale(&b[80..]),
                Q3K => scale(&b[108..]),
                _ => scale(b),
            };
            for i in 0..32 {
                let a = &xb[i * 8..][..8];
                let (v, mul, bias) = if matches!(ty, Q2K | Q3K) {
                    // Two 128-weight halves, each with four bit planes of 32.
                    let j = i / 2;
                    let off = 32 * (i / 16) + 8 * (i % 4);
                    let plane = (i / 4) % 4;
                    let qs = if ty == Q2K { &b[16..] } else { &b[32..] };
                    let bits = vcreate_u8(u64::from_le_bytes(qs[off..off + 8].try_into().unwrap()));
                    let low = vand_u8(vshl_u8(bits, vdup_n_s8(-2 * plane as i8)), vdup_n_u8(3));
                    if ty == Q2K {
                        let sc = b[j];
                        (
                            low,
                            d * (sc & 15) as f32,
                            -scale(&b[82..]) * (sc >> 4) as f32,
                        )
                    } else {
                        let mask = 8 * (i % 4);
                        let bits =
                            vcreate_u8(u64::from_le_bytes(b[mask..mask + 8].try_into().unwrap()));
                        let high = vtst_u8(bits, vdup_n_u8(1 << (i / 4)));
                        let sc = nibble(b[96 + j % 8], j / 8)
                            | ((b[104 + j % 4] >> (2 * (j / 4))) & 3) << 4;
                        (
                            vsub_u8(low, vbic_u8(vdup_n_u8(4), high)),
                            d * (sc as f32 - 32.),
                            0.,
                        )
                    }
                } else {
                    let (grid, signs, factor) = iq_group(ty, &b[2..], i);
                    let neg = vtst_u8(vdup_n_u8(signs), vcreate_u8(0x8040201008040201));
                    (vsub_u8(veor_u8(vcreate_u8(grid), neg), neg), d * factor, 0.)
                };
                let w = vmovl_s8(vreinterpret_s8_u8(v));
                let unpack = |v| vfmaq_n_f32(vdupq_n_f32(bias), vcvtq_f32_s32(vmovl_s16(v)), mul);
                // SAFETY: chunks_exact(8) supplies both unaligned four-lane loads.
                unsafe {
                    lo = vfmaq_f32(lo, unpack(vget_low_s16(w)), vld1q_f32(a.as_ptr()));
                    hi = vfmaq_f32(hi, unpack(vget_high_s16(w)), vld1q_f32(a.as_ptr().add(4)));
                }
            }
        }
        *y = vaddvq_f32(vaddq_f32(lo, hi));
    }
}

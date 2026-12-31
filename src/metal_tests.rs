use crate::{fp8_linear::fp8_matmul_fallback, moe};
use candle_core::quantized::{ggml_file::qtensor_from_ggml, GgmlDType::*};
use candle_core::{DType, Device, Result, Tensor};

#[test]
fn metal_moe_scatter_and_weight_by_original_route() -> Result<()> {
    let dev = Device::new_metal(0)?;
    // Three tokens, two routes each, sorted by expert. Expert 1 is unused.
    let sorted = Tensor::from_slice(&[4u32, 0, 3, 2, 1, 5], 6, &dev)?;
    let ids = Tensor::from_slice(&[0u32, 0, 2, 2, 3, 3], 6, &dev)?;
    let by_route = [0usize, 3, 2, 2, 0, 3];
    let (n, k) = (33, 32);
    let dense: Vec<f32> = (0..4 * n * k)
        .map(|i| (1 << (i / (n * k))) as f32)
        .collect();
    let quant: Vec<u8> = (0..4 * n * k)
        .map(|i| 0x38 + 8 * (i / (n * k)) as u8)
        .collect();
    let fp8 = Tensor::from_vec(quant, (4, n, k), &dev)?;
    let scales = Tensor::ones((4, 2, 1), DType::F32, &dev)?;
    let mut packed = vec![1u8; 4 * n * 34];
    for (i, block) in packed.chunks_exact_mut(34).enumerate() {
        block[..2].copy_from_slice(&half::f16::from_f32(dense[i * k]).to_le_bytes());
    }
    let gguf = qtensor_from_ggml(Q8_0, &packed, vec![4, n, k], &dev)?;
    for dtype in [DType::F16, DType::BF16] {
        let w = Tensor::from_slice(&dense, (4, n, k), &dev)?.to_dtype(dtype)?;
        for prefill in [false, true] {
            for down in [false, true] {
                let rows = if down { 6 } else { 3 };
                let values: Vec<f32> = (0..rows * k).map(|i| (1 + i / k) as f32).collect();
                let input = Tensor::from_vec(values, (rows, k), &dev)?.to_dtype(dtype)?;
                let tw = down
                    .then(|| {
                        Tensor::from_slice(&[0.125f32, 0.25, 0.375, 0.5, 0.625, 0.75], (3, 2), &dev)
                    })
                    .transpose()?;
                let outputs = [
                    moe::moe_gemm(&input, &w, &tw, &sorted, &ids, 2, prefill)?,
                    moe::moe_gemm_fp8(
                        &input, &fp8, &scales, &tw, &sorted, &ids, 2, 32, 32, prefill,
                    )?,
                    moe::moe_gemm_gguf(&input, &gguf, &tw, &sorted, &ids, 2, prefill, dtype)?,
                ];
                for (op, out) in outputs.iter().enumerate() {
                    for (route, row) in out
                        .to_dtype(DType::F32)?
                        .to_vec2::<f32>()?
                        .iter()
                        .enumerate()
                    {
                        let x = if down { route + 1 } else { route / 2 + 1 };
                        let weight = if down { (route + 1) as f32 / 8. } else { 1. };
                        let expected = (k * x * (1 << by_route[route])) as f32 * weight;
                        assert!(row.iter().all(|&y| y==expected), "op {op}, route {route}, down {down}, prefill {prefill}: {} vs {expected}",row[0]);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn gguf_k_blocks_match_cpu_dequantization() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let ids = Tensor::zeros(1, DType::U32, &dev)?;
    let (n, k) = (7, 512);
    let x: Vec<f32> = (0..k).map(|i| (i % 7) as f32 - 3.).collect();
    let input = Tensor::from_slice(&x, (1, k), &dev)?.to_dtype(DType::F16)?;
    for (fmt, offset, count) in [
        (Q8_0, 0, 1),
        (Q2K, 80, 2),
        (Q3K, 108, 1),
        (Q4K, 0, 2),
        (Q5K, 0, 2),
        (Q6K, 208, 1),
        (IQ4_XS, 0, 1),
    ] {
        // Power-of-two half scales and small integer inputs make every
        // intermediate exactly representable, including the final F32 sum.
        let mut bytes: Vec<u8> = (0..n * k / fmt.block_size() * fmt.type_size())
            .map(|i| (i * 73 + i / 3) as u8)
            .collect();
        for block in bytes.chunks_exact_mut(fmt.type_size()) {
            for i in 0..count {
                block[offset + 2 * i..offset + 2 * i + 2]
                    .copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes());
            }
        }
        let cpu = qtensor_from_ggml(fmt, &bytes, vec![1, n, k], &Device::Cpu)?
            .dequantize(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let w = qtensor_from_ggml(fmt, &bytes, vec![1, n, k], &dev)?;
        let output = moe::moe_gemm_gguf(&input, &w, &None, &ids, &ids, 1, false, DType::F16)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (row, &actual) in cpu.chunks_exact(k).zip(&output) {
            let expected: f64 = row
                .iter()
                .zip(&x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            assert_eq!(f64::from(actual), expected, "{fmt:?}");
        }
    }
    Ok(())
}

#[test]
fn gguf_iq_packed_indices() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let ids = Tensor::zeros(1, DType::U32, &dev)?;
    for (fmt, col, expected) in [
        (IQ4_NL, 16, 113.0),
        (IQ2_S, 16, -5.375),
        (IQ1_S, 1, 0.125),
        (IQ1_M, 1, 0.125),
    ] {
        let k = fmt.block_size();
        let mut bytes = vec![0u8; fmt.type_size()];
        bytes[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
        match fmt {
            IQ4_NL => bytes[2] = 0xf0, // high nibble of byte zero is column 16
            IQ2_S => {
                bytes[2 + 2] = 1; // grid 1 starts with 43, multiplier 0.125
                bytes[2 + 32 + 2] = 1; // negate column 16
            }
            IQ1_S => bytes[2] = 2, // grid 0x00000101, low nibble 1 - 0.875
            IQ1_M => {
                bytes[0] = 2;
                bytes[1] = 0;
                // The top nibbles of four scale words encode half 1.0.
                bytes[53] = 0xc0;
                bytes[55] = 0x30;
            }
            _ => unreachable!(),
        }
        let mut x = vec![0f32; k];
        x[col] = 1.;
        let input = Tensor::from_vec(x, (1, k), &dev)?.to_dtype(DType::F16)?;
        let w = qtensor_from_ggml(fmt, &bytes, vec![1, 1, k], &dev)?;
        let actual = moe::moe_gemm_gguf(&input, &w, &None, &ids, &ids, 1, false, DType::F16)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(actual, [expected], "{fmt:?}");
    }
    Ok(())
}

#[test]
fn fp8_scales_follow_each_row_and_partial_k_block() -> Result<()> {
    let dev = Device::new_metal(0)?;
    for m in [1, 9, 33] {
        let (n, k) = (35, 39);
        let input = Tensor::ones((m, k), DType::F16, &dev)?;
        let w = Tensor::from_vec(vec![0x38u8; n * k], (n, k), &dev)?;
        let scales = Tensor::from_vec(
            (0..n * 5).map(|i| (1 + i % 8) as f32).collect(),
            (n, 5),
            &dev,
        )?;
        let output = fp8_matmul_fallback(&input, &w, &scales, &[1, 8])?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        // The same scale layout applies to routed FP8 weights.
        let routes = Tensor::arange(0u32, m as u32, &dev)?;
        let experts = Tensor::zeros(m, DType::U32, &dev)?;
        let routed = moe::moe_gemm_fp8(
            &input,
            &w.unsqueeze(0)?,
            &scales.unsqueeze(0)?,
            &None,
            &routes,
            &experts,
            1,
            1,
            8,
            m > 1,
        )?
        .to_dtype(DType::F32)?
        .to_vec2::<f32>()?;
        assert_eq!(output, routed);
        for row in output {
            for (j, actual) in row.into_iter().enumerate() {
                let expected: usize = (0..k).map(|i| 1 + (j * 5 + i / 8) % 8).sum();
                assert_eq!(actual, expected as f32, "m={m}, j={j}");
            }
        }
    }
    Ok(())
}

#[test]
fn fp8_finite_e4m3_values_and_bf16_range() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let encoded: Vec<u8> = (0u8..=255)
        .map(|v| if v & 127 == 127 { 0 } else { v })
        .collect();
    let expected: Vec<f32> = encoded
        .iter()
        .map(|&v| {
            let e = i32::from(v >> 3 & 15);
            let mant = f32::from(v & 7) / 8.;
            let magnitude = if e == 0 {
                mant / 64.
            } else {
                (1. + mant) * 2f32.powi(e - 7)
            };
            if v & 128 != 0 {
                -magnitude
            } else {
                magnitude
            }
        })
        .collect();
    let w = Tensor::from_vec(
        encoded
            .into_iter()
            .flat_map(|v| std::iter::repeat_n(v, 32))
            .collect(),
        (256, 32),
        &dev,
    )?;
    let scales = Tensor::ones((8, 1), DType::F32, &dev)?;
    for m in [1, 16, 32] {
        let x = Tensor::ones((m, 32), DType::F16, &dev)?;
        let out = fp8_matmul_fallback(&x, &w, &scales, &[32, 32])?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        for row in out {
            for (actual, &val) in row.iter().zip(&expected) {
                assert_eq!(*actual, val * 32.);
            }
        }
        let x = Tensor::from_vec(vec![131072f32; m * 32], (m, 32), &dev)?.to_dtype(DType::BF16)?;
        let out = fp8_matmul_fallback(&x, &w, &scales, &[32, 32])?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        assert_eq!(out[0][0x38], 131072. * 32.);
    }
    Ok(())
}

#[test]
fn fp8_exponent_scales_are_bytes() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let w = Tensor::from_vec(vec![0x38u8; 2 * 64], (2, 64), &dev)?;
    let scales = Tensor::from_raw_buffer(&[126, 127, 128, 129], DType::F8E8M0, &[2, 2], &dev)?;
    for m in [1, 16, 33] {
        let x = Tensor::ones((m, 64), DType::F16, &dev)?;
        let out = fp8_matmul_fallback(&x, &w, &scales, &[1, 32])?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        for row in out {
            assert_eq!(row, [48., 192.]);
        }
    }
    Ok(())
}

#[test]
fn dense_expert_tiles_cross_route_and_weight_boundaries() -> Result<()> {
    let dev = Device::new_metal(0)?;
    // Exercise both tile heights with sparse experts and a partial K tile.
    for m in [29, 103] {
        let (experts, n, k) = (6, 35, 37);
        let mut expert: Vec<u32> = vec![0; m];
        expert[5..m - 3].fill(3);
        expert[m - 3..].fill(5);
        let ids = Tensor::from_slice(&expert, m, &dev)?;
        let routes = Tensor::from_vec((0..m as u32).rev().collect(), m, &dev)?;
        let x = Tensor::from_vec(
            (0..m * k)
                .map(|i| {
                    if i % k == k - 1 {
                        (1 + i / k) as f32
                    } else {
                        0.
                    }
                })
                .collect(),
            (m, k),
            &dev,
        )?
        .to_dtype(DType::F16)?;
        let w = Tensor::from_vec(
            (0..experts * n * k)
                .map(|i| (i / (n * k) + 1) as f32)
                .collect(),
            (experts, n, k),
            &dev,
        )?
        .to_dtype(DType::F16)?;
        let out = moe::moe_gemm(&x, &w, &None, &routes, &ids, 1, true)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        for (i, row) in out.iter().enumerate() {
            let expected = (1 + expert[m - 1 - i]) as f32 * (i + 1) as f32;
            assert!(row.iter().all(|&v| v == expected), "m={m} row {i}");
        }
    }
    Ok(())
}

#[test]
fn mixed_norm_matches_candle_activation_casts() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let mut state = 42u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state as i32) as f32 / 1.7e9
    };
    for dtype in [DType::F16, DType::BF16] {
        for dim in [
            32, 64, 128, 192, 256, 1024, 1536, 2048, 2560, 3584, 4096, 5120, 8192,
        ] {
            let values =
                Tensor::from_vec((0..257 * dim).map(|_| random()).collect(), (257, dim), &dev)?
                    .to_dtype(dtype)?;
            let x = values.narrow(0, 1, 128)?;
            let r = values.narrow(0, 129, 128)?;
            let w = Tensor::from_vec((0..dim).map(|_| random()).collect(), dim, &dev)?;
            for residual in [Some(&r), None] {
                let sum = if let Some(r) = residual {
                    (&x + r)?
                } else {
                    x.clone()
                };
                let expected = candle_nn::ops::rms_norm(&sum.to_dtype(DType::F32)?, &w, 1e-6)?
                    .to_dtype(dtype)?;
                let (out, actual_sum) = crate::norm::rms_norm_mixed_metal(&x, residual, &w, 1e-6)?;
                let bits = |t: &Tensor| -> Result<Vec<u32>> {
                    Ok(t.to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?
                        .into_iter()
                        .map(f32::to_bits)
                        .collect())
                };
                if let Some(actual_sum) = actual_sum {
                    assert!(bits(&actual_sum)? == bits(&sum)?);
                }
                let wrong = bits(&out)?
                    .into_iter()
                    .zip(bits(&expected)?)
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    wrong,
                    0,
                    "{dtype:?}, {dim}, residual={}",
                    residual.is_some()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn vocab_topk_preserves_ties_offsets_and_multistage_merges() -> Result<()> {
    let dev = Device::new_metal(0)?;
    for (vocab, k) in [(3, 3), (257, 1), (8193, 32), (248320, 20), (262145, 64)] {
        let values: Vec<f32> = (0..vocab * 3)
            .map(|i| {
                if i < vocab {
                    1000.
                } else if i == 2 * vocab - 1 {
                    30.
                } else if i < vocab * 2 {
                    (i % 23) as f32
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();
        let logits = Tensor::from_slice(&values, (3, vocab), &dev)?.narrow(0, 1, 2)?;
        let (scores, ids) = crate::topk::vocab_topk(&logits, k)?;
        let ids = ids.to_vec2::<u32>()?;
        let scores = scores.to_vec2::<f32>()?;
        for (i, row) in values[vocab..].chunks_exact(vocab).enumerate() {
            let mut expected: Vec<_> = (0..vocab).collect();
            expected.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            for rank in 0..k {
                assert_eq!(ids[i][rank] as usize, expected[rank]);
                assert_eq!(scores[i][rank], row[expected[rank]]);
            }
        }
    }
    Ok(())
}

#[test]
fn gdn_column_updates_match_scalar_reference() -> Result<()> {
    use crate::gdn::{gated_delta_rule_decode_slots_gqa, gated_delta_rule_recurrence_varlen_gqa};
    let dev = Device::new_metal(0)?;
    let mut seed = 42u32;
    let mut random = |len| -> Vec<f32> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32) as f32 / 2.1e10
            })
            .collect()
    };
    // Width 37 ends with five active lanes. Every lane must continue
    // providing Q/K values, including the last lane of the SIMD group.
    for dim in [64, 128] {
        let (tokens, heads, width) = (5, 2, 37);
        let queries = random(tokens * dim);
        let keys = random(tokens * dim);
        let values = random(tokens * heads * width);
        let mut reference = random(heads * dim * width);
        let init = || Tensor::from_slice(&reference, (1, heads, dim, width), &dev);
        let mut prefill = init()?;
        let mut decode = init()?;
        let q = Tensor::from_slice(&queries, (tokens, 1, dim), &dev)?;
        let k = Tensor::from_slice(&keys, (tokens, 1, dim), &dev)?;
        let v = Tensor::from_slice(&values, (tokens, heads, width), &dev)?;
        // A zero log gate removes transcendental rounding from the oracle.
        let g = Tensor::zeros((tokens, heads), DType::F32, &dev)?;
        let beta = Tensor::full(0.5f32, (tokens, heads), &dev)?;
        let slot = Tensor::new(&[0i64], &dev)?;
        let cu = Tensor::new(&[0u32, tokens as u32], &dev)?;
        let snap = Tensor::zeros((tokens, heads, dim, width), DType::F32, &dev)?;
        let out = gated_delta_rule_recurrence_varlen_gqa(
            &q,
            &k,
            &v,
            &g,
            &beta,
            &mut prefill,
            &slot,
            &cu,
            0.125,
            Some(&snap),
        )?;
        let flat = |t: &Tensor| t.flatten_all()?.to_vec1::<f32>();
        for t in 0..tokens {
            let step = gated_delta_rule_decode_slots_gqa(
                &q.narrow(0, t, 1)?,
                &k.narrow(0, t, 1)?,
                &v.narrow(0, t, 1)?,
                &g.narrow(0, t, 1)?,
                &beta.narrow(0, t, 1)?,
                &mut decode,
                &slot,
                0.125,
            )?;
            let mut expected = vec![0f32; heads * width];
            for h in 0..heads {
                for col in 0..width {
                    let at = |j: usize| (h * dim + j) * width + col;
                    let mut kv = 0f32;
                    for j in 0..dim {
                        let key = keys[t * dim + j];
                        let s = reference[at(j)];
                        kv = if dim == 64 {
                            kv + s * key
                        } else {
                            s.mul_add(key, kv)
                        };
                    }
                    let delta = (values[(t * heads + h) * width + col] - kv) * 0.5;
                    let mut y = 0f32;
                    for j in 0..dim {
                        let s = &mut reference[at(j)];
                        *s = keys[t * dim + j].mul_add(delta, *s);
                        y = s.mul_add(queries[t * dim + j] * 0.125, y);
                    }
                    expected[h * width + col] = y;
                }
            }
            assert_eq!(flat(&step)?, expected);
            assert_eq!(flat(&out.get(t)?)?, expected);
            assert!(flat(&snap.get(t)?)? == reference);
            assert!(flat(&decode)? == reference);
        }
        assert!(flat(&prefill)? == reference);
    }
    Ok(())
}

#[test]
fn gdn_packed_normalization_and_inactive_slots() -> Result<()> {
    use crate::gdn::*;
    let dev = Device::new_metal(0)?;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        for d in [64, 96, 128] {
            let stride = 4 * d;
            let x = Tensor::from_vec(
                (0..stride * 3).map(|i| (i % 17) as f32 - 8.).collect(),
                (3, stride),
                &dev,
            )?
            .to_dtype(dtype)?;
            let norm = l2_norm_range(&x, d, 1, stride, d, 1e-6)?.unwrap();
            let compact = x.narrow(1, d, d)?.contiguous()?.reshape((3, 1, d))?;
            let standard = l2_norm_last_dim(&compact, 1e-6)?;
            let flat = |x: &Tensor| x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
            assert_eq!(flat(&norm)?, flat(&standard)?);
            if d == 96 {
                continue;
            }
            let g = Tensor::zeros((3, 2), dtype, &dev)?;
            let beta = Tensor::full(0.5f32, (3, 2), &dev)?.to_dtype(dtype)?;
            let slots = Tensor::new(&[1i64, -1, 0], &dev)?;
            let state = || Tensor::zeros((3, 2, d, d), DType::F32, &dev);
            let mut a = state()?;
            let mut b = state()?;
            let packed = gated_delta_rule_decode_slots_gqa_strided_v(
                &norm,
                &norm,
                &x,
                2 * d,
                stride,
                &g,
                &beta,
                &mut a,
                &slots,
                0.125,
            )?
            .unwrap();
            let v = x
                .narrow(1, 2 * d, 2 * d)?
                .contiguous()?
                .reshape((3, 2, d))?;
            let expected = gated_delta_rule_decode_slots_gqa(
                &norm, &norm, &v, &g, &beta, &mut b, &slots, 0.125,
            )?;
            // Packed decode and one-token prefill must also agree when
            // the caller supplies half-precision gates and a skipped slot.
            let mut prefill_state = state()?;
            let cu = Tensor::new(&[0u32, 1, 2, 3], &dev)?;
            let prefill = gated_delta_rule_recurrence_varlen_gqa(
                &norm,
                &norm,
                &v,
                &g,
                &beta,
                &mut prefill_state,
                &slots,
                &cu,
                0.125,
                None,
            )?;
            assert_eq!(flat(&prefill)?, flat(&expected)?);
            assert!(flat(&prefill_state)? == flat(&b)?);
            assert_eq!(flat(&packed)?, flat(&expected)?);
            assert!(flat(&a)? == flat(&b)?);
            assert!(flat(&packed.get(1)?)?.iter().all(|&v| v == 0.));
            assert!(flat(&a.get(2)?)?.iter().all(|&v| v == 0.));
        }
    }
    Ok(())
}

#[test]
fn gdn_scan_matches_snapshot_path_across_chunk_boundary() -> Result<()> {
    use crate::gdn::gated_delta_rule_recurrence_varlen_gqa as forward;
    let dev = Device::new_metal(0)?;
    for dtype in [DType::F32, DType::BF16] {
        let n = 97usize;
        let rand = |s: candle_core::Shape| Tensor::randn(0f32, 0.05, s, &dev)?.to_dtype(dtype);
        let q = rand((n, 1, 128).into())?;
        let k = rand((n, 1, 128).into())?;
        let v = rand((n, 2, 128).into())?;
        let g = Tensor::full(-0.01f32, (n, 2), &dev)?;
        let beta = Tensor::full(0.4f32, (n, 2), &dev)?;
        let slot = Tensor::new(&[1i64], &dev)?;
        let mut state = Tensor::zeros((2, 2, 128, 128), DType::F32, &dev)?;
        let mut reference = Tensor::zeros((2, 2, 128, 128), DType::F32, &dev)?;
        let snap = Tensor::zeros((n, 2, 128, 128), DType::F32, &dev)?;
        let offsets = Tensor::new(&[0u32, n as u32], &dev)?;
        let expected = forward(
            &q,
            &k,
            &v,
            &g,
            &beta,
            &mut reference,
            &slot,
            &offsets,
            0.125,
            Some(&snap),
        )?;
        let mut parts = Vec::new();
        for (start, len) in [(0, 49), (49, 48)] {
            let part = |x: &Tensor| x.narrow(0, start, len);
            let offsets = Tensor::new(&[0u32, len as u32], &dev)?;
            parts.push(forward(
                &part(&q)?,
                &part(&k)?,
                &part(&v)?,
                &part(&g)?,
                &part(&beta)?,
                &mut state,
                &slot,
                &offsets,
                0.125,
                None,
            )?);
        }
        for (actual, want, tol) in [
            (Tensor::cat(&parts, 0)?, expected, 1e-5),
            (state, reference, 1e-6),
        ] {
            let err = (actual.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(err < tol, "{dtype:?} max difference {err}");
        }
    }
    Ok(())
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn arm_gguf_gemv_matches_metal_rows() -> Result<()> {
    use metal_kernels::arm_gguf;
    let dev = Device::new_metal(0)?;
    let (rows, cols) = (7, 768);
    let ids = Tensor::arange(0u32, rows as u32, &dev)?;
    let x: Vec<f32> = (0..cols).map(|i| (i % 7) as f32 - 3.).collect();
    for ty in [IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2K, Q3K] {
        let mut bytes: Vec<_> = (0..1 + rows * cols / 256 * ty.type_size())
            .map(|i| (i * 73 + i / 3) as u8)
            .collect();
        // The CPU path also accepts odd shard offsets.
        let packed = &mut bytes[1..];
        for block in packed.chunks_exact_mut(ty.type_size()) {
            let off = match ty {
                Q2K => 80,
                Q3K => 108,
                _ => 0,
            };
            block[off..off + 2].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes());
            if ty == Q2K {
                block[82..84].copy_from_slice(&half::f16::from_f32(0.0625).to_le_bytes());
            }
        }
        let weight = qtensor_from_ggml(ty, packed, vec![rows, cols], &dev)?;
        let decoded = crate::gguf_embedding::get_rows(&weight, &ids)?.to_vec2::<f32>()?;
        let mut y = vec![0.; rows];
        arm_gguf::gemv(ty, packed, &x, &mut y)?;
        for (row, actual) in decoded.iter().zip(&y) {
            let expected: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
            assert_eq!(*actual, expected, "{ty:?}");
        }
        assert!(arm_gguf::gemv(ty, &packed[1..], &x, &mut y).is_err());
    }
    assert!(!arm_gguf::supports(Q4K));
    Ok(())
}

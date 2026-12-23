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

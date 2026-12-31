#![cfg(feature = "cuda")]

use attention_rs::gguf_linear::gguf_prefill;
use candle_core::{
    quantized::{ggml_file::qtensor_from_ggml, GgmlDType},
    Device, Result, Tensor,
};

// Odd numbers of superblocks force adjacent rows to alternate between
// 2-byte and 4-byte alignment. Include incomplete warp and batch tiles.
#[test]
fn packed_iq_matches_dequantized_dot_products() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let (rows, cols) = (13, 256 * 5);
    let mut state = 193u32;
    for ty in [GgmlDType::IQ2_S, GgmlDType::IQ3_S, GgmlDType::IQ3_XXS] {
        let mut bytes = vec![0u8; rows * cols / 256 * ty.type_size()];
        let mut expected_iq3s = Vec::new();
        for block in bytes.chunks_exact_mut(ty.type_size()) {
            block[..2].copy_from_slice(&half::f16::from_f32(1.0 / 1024.0).to_le_bytes());
            for b in &mut block[2..] {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (state >> 24) as u8;
            }
            if ty == GgmlDType::IQ3_S {
                // Fixed GGUF codewords exercise both index halves and all byte
                // positions without depending on the CUDA dequantizer's table.
                const CODES: [(usize, [i32; 4]); 6] = [
                    (4, [15, 1, 1, 1]),
                    (70, [15, 13, 7, 1]),
                    (255, [1, 5, 9, 5]),
                    (256, [7, 5, 9, 5]),
                    (480, [1, 5, 1, 15]),
                    (511, [1, 1, 15, 15]),
                ];
                block[66..74].fill(0);
                for i in 0..64 {
                    let (code, values) = CODES[block[2 + i] as usize % CODES.len()];
                    block[2 + i] = code as u8;
                    block[66 + i / 8] |= ((code >> 8) as u8) << (i % 8);
                    let scale = (block[106 + i / 16] >> (4 * ((i / 8) % 2))) & 15;
                    for (j, v) in values.into_iter().enumerate() {
                        let sign = (block[74 + i / 2] >> (4 * (i % 2) + j)) & 1;
                        let v = if sign == 1 { -v } else { v };
                        expected_iq3s.push(v as f32 * (2 * scale + 1) as f32 / 1024.);
                    }
                }
            }
        }
        let shape = vec![rows, cols];
        let weight = qtensor_from_ggml(ty, &bytes, shape, &dev)?;
        let reference = if ty == GgmlDType::IQ3_S {
            Tensor::from_vec(expected_iq3s, (rows, cols), &Device::Cpu)?
        } else {
            weight.dequantize(&dev)?.to_device(&Device::Cpu)?
        };
        for batch in [1, 8, 17, 65] {
            // Make Q8_1 activation quantization exact, with a scale of 1/128.
            let x = (0..batch * cols)
                .map(|i| {
                    if i % 32 == 0 {
                        127.0 / 128.0
                    } else {
                        ((i * 71 % 251) as f32 - 125.0) / 128.0
                    }
                })
                .collect::<Vec<_>>();
            let x = Tensor::from_vec(x, (batch, cols), &Device::Cpu)?;
            let expected = x.matmul(&reference.t()?)?;
            let actual = gguf_prefill(&x.to_device(&dev)?, &weight)?.to_device(&Device::Cpu)?;
            if ty == GgmlDType::IQ3_S {
                let tiles = attention_rs::gguf_linear::Iq3Tiles::new(&weight)?;
                let tiled = tiles
                    .forward(&x.to_device(&dev)?, true, false)?
                    .to_device(&Device::Cpu)?;
                let err = (&actual - tiled)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(err < 0.0001, "tile mismatch at {batch}: {err}");
            }
            let err = (expected - actual)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(err < 0.001, "{ty:?} batch {batch} max error {err}");
        }
    }
    Ok(())
}

#[test]
fn optional_fp8_prefill_handles_zero_scale_and_odd_batch() -> Result<()> {
    use attention_rs::gguf_linear::try_gguf_fp8_prefill;
    use candle_core::DType;
    let dev = Device::new_cuda(0)?;
    let (n, k) = (64, 512);
    let ty = GgmlDType::IQ3_S;
    let mut bytes = vec![0u8; n * k / 256 * ty.type_size()];
    for block in bytes.chunks_exact_mut(ty.type_size()) {
        block[..2].copy_from_slice(&half::f16::from_f32(0.03125).to_le_bytes());
    }
    let weight = qtensor_from_ggml(ty, &bytes, vec![n, k], &dev)?;
    let short = Tensor::ones((1, k), DType::F32, &dev)?;
    assert!(try_gguf_fp8_prefill(&short, &weight)?.is_none());
    let x = Tensor::ones((155, k), DType::F32, &dev)?;
    if let Some(y) = try_gguf_fp8_prefill(&x, &weight)? {
        let tiles = attention_rs::gguf_linear::Iq3Tiles::new(&weight)?;
        let tiled = tiles.forward(&x, true, true)?;
        let diff = (&y - tiled)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert_eq!(diff, 0.);
        let expected = gguf_prefill(&x, &weight)?;
        let err = (&expected - y)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(err < 0.05 * expected.abs()?.max_all()?.to_scalar::<f32>()?);
        let zero = try_gguf_fp8_prefill(&x.zeros_like()?, &weight)?.unwrap();
        assert_eq!(zero.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
    }
    Ok(())
}

#[test]
fn k_quant_prefill_preserves_scales_minima_and_high_bits() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    for ty in [GgmlDType::Q4K, GgmlDType::Q5K] {
        let mut bytes = vec![0u8; ty.type_size()];
        bytes[..2].copy_from_slice(&half::f16::from_f32(1.0 / 256.).to_le_bytes());
        bytes[2..4].copy_from_slice(&half::f16::from_f32(1.0 / 128.).to_le_bytes());
        // All eight 6-bit scales and minima are 63.
        bytes[4..16].fill(0xff);
        if ty == GgmlDType::Q5K {
            bytes[16..48].fill(0x55);
        }
        bytes[ty.type_size() - 128..].fill(0x37);
        let w = qtensor_from_ggml(ty, &bytes, vec![1, 256], &dev)?;
        // The identity matrix exposes every unpacked weight separately.
        let x = Tensor::eye(256, candle_core::DType::F32, &dev)?;
        let y = gguf_prefill(&x, &w)?.flatten_all()?.to_vec1::<f32>()?;
        for (i, v) in y.iter().enumerate() {
            let q = if i % 64 >= 32 {
                3
            } else if ty == GgmlDType::Q5K {
                23
            } else {
                7
            };
            assert_eq!(*v, (q - 2) as f32 * 63. / 256.);
        }
    }
    Ok(())
}

// The first IQ1 codeword is all -1. Q8_1 sums are deliberately nonzero
// so applying the IQ1 offset a second time produces a large, visible error.
#[test]
fn iq1_offset_is_applied_once() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    for ty in [GgmlDType::IQ1_S, GgmlDType::IQ1_M] {
        let mut raw = vec![0u8; ty.type_size() * 2];
        let scale = half::f16::from_f32(1.0 / 16.).to_bits();
        for (row, b) in raw.chunks_exact_mut(ty.type_size()).enumerate() {
            if ty == GgmlDType::IQ1_S {
                b[..2].copy_from_slice(&scale.to_le_bytes());
                for group in 0..8 {
                    b[35 + 2 * group] = (row as u8) << 7;
                }
            } else {
                b[32..48].fill(if row == 1 { 0x88 } else { 0 });
                for i in 0..4 {
                    b[49 + 2 * i] = (((scale >> (4 * i)) & 15) << 4) as u8;
                }
            }
        }
        let w = qtensor_from_ggml(ty, &raw, vec![2, 256], &dev)?;
        let x = Tensor::full(127f32 / 128., (1, 256), &dev)?.contiguous()?;
        let y = gguf_prefill(&x, &w)?.flatten_all()?.to_vec1::<f32>()?;
        for (got, weight) in y.iter().zip([-0.875, -1.125]) {
            assert!(
                (got - 256. * (127. / 128.) * weight / 16.).abs() < 1e-4,
                "{ty:?}: {got}"
            );
        }
    }
    Ok(())
}

#[test]
fn iq_grouped_moe_prefill_gate_and_down() -> Result<()> {
    use attention_rs::moe::moe_gemm_gguf;
    use candle_core::DType;
    let dev = Device::new_cuda(0)?;
    let (tokens, topk, experts, n, k) = (49usize, 2usize, 4usize, 48usize, 768usize);
    let count = tokens * topk;
    // One empty expert, a short segment, a partial output tile and odd block strides.
    let expert = |i: u32| {
        if i % 2 == 0 {
            0
        } else if i % 13 == 0 {
            2
        } else {
            3
        }
    };
    let mut order: Vec<u32> = (0..count as u32).collect();
    order.sort_by_key(|&id| expert(id));
    let ids = Tensor::from_vec(
        order.iter().map(|&id| expert(id) as u32).collect(),
        count,
        &dev,
    )?;
    let sorted = Tensor::from_vec(order, count, &dev)?;
    for ty in [
        GgmlDType::IQ1_S,
        GgmlDType::IQ1_M,
        GgmlDType::IQ2_XXS,
        GgmlDType::IQ2_XS,
        GgmlDType::IQ2_S,
        GgmlDType::IQ3_S,
        GgmlDType::IQ4_NL,
    ] {
        let mut bytes = vec![0u8; experts * n * k / ty.block_size() * ty.type_size()];
        for (index, b) in bytes.chunks_exact_mut(ty.type_size()).enumerate() {
            for (j, x) in b.iter_mut().enumerate() {
                *x = (index * 67 + j * 149 + index * j) as u8;
            }
            let scale = half::f16::from_f32((1 + index % 5) as f32 / 1024.).to_bits();
            if ty != GgmlDType::IQ1_M {
                b[..2].copy_from_slice(&scale.to_le_bytes());
            } else {
                for i in 0..4 {
                    b[49 + 2 * i] = (b[49 + 2 * i] & 15) | (((scale >> (4 * i)) as u8 & 15) << 4);
                }
            }
        }
        // The dense path unpacks the same superblocks for a cuBLAS GEMM.
        let dense = qtensor_from_ggml(ty, &bytes, vec![experts * n, k], &dev)?;
        let input = Tensor::eye(k, DType::F32, &dev)?;
        let expected = attention_rs::gguf_linear::gguf_matmul(&input, &dense)?;
        let got = gguf_prefill(&input, &dense)?;
        let err = (&got - &expected)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
        let norm = expected.sqr()?.sum_all()?.to_scalar::<f32>()?;
        assert!(err < 1e-6 * norm, "{ty:?} dense prefill mismatch");
        let w = qtensor_from_ggml(ty, &bytes, vec![experts, n, k], &dev)?;
        for down in [false, true] {
            let m = if down { count } else { tokens };
            let x = Tensor::from_vec(
                (0..m * k)
                    .map(|i| ((i * 73 % 255) as f32 - 127.) / 128.)
                    .collect(),
                (m, k),
                &dev,
            )?;
            let scales = down
                .then(|| Tensor::full(0.5f32, (tokens, topk), &dev))
                .transpose()?;
            for dt in [DType::F16, DType::BF16] {
                let run =
                    |prefill| moe_gemm_gguf(&x, &w, &scales, &sorted, &ids, topk, prefill, dt);
                let reference = run(false)?;
                let y = run(true)?;
                let norm = reference.sqr()?.sum_all()?.to_scalar::<f32>()?;
                let err = ((&y - &reference)?.sqr()?.sum_all()?.to_scalar::<f32>()? / norm).sqrt();
                assert!(err < 0.01, "{ty:?} {dt:?} down={down} relative RMS {err}");
            }
        }
    }
    Ok(())
}

#[test]
fn verification_tiles_match_packed_dot_products() -> Result<()> {
    use attention_rs::{gguf_linear::gguf_matmul, gguf_verify::VerifyTiles};
    let dev = Device::new_cuda(0)?;
    if attention_rs::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 80 {
        return Ok(());
    }
    let (n, k) = (48usize, 3 * 256);
    let mut state = 195u32;
    for ty in [
        GgmlDType::Q4K,
        GgmlDType::IQ3_S,
        GgmlDType::IQ3_XXS,
        GgmlDType::IQ2_S,
    ] {
        let mut raw = vec![0u8; n * k / 256 * ty.type_size()];
        for (index, block) in raw.chunks_exact_mut(ty.type_size()).enumerate() {
            for b in block.iter_mut() {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (state >> 24) as u8;
            }
            block[..2]
                .copy_from_slice(&half::f16::from_f32((index % 7) as f32 / 2048.).to_le_bytes());
            if ty == GgmlDType::Q4K {
                block[2..4].copy_from_slice(&half::f16::from_f32(0.003).to_le_bytes());
            }
        }
        let w = qtensor_from_ggml(ty, &raw, vec![n, k], &dev)?;
        let tiles = VerifyTiles::new(&w)?.unwrap();
        let mut input: Vec<f32> = (0..18 * k).map(|i| (i as f32 * 0.153).cos()).collect();
        input[k..k + 32].fill(0.);
        let full = Tensor::from_vec(input, (18, k), &dev)?;
        for m in [1, 2, 3, 4, 5, 8, 9, 16, 17] {
            let x = full.narrow(0, 1, m)?;
            let out = tiles.try_forward(&x)?;
            if m == 1 || m > 16 || (ty == GgmlDType::Q4K && m <= 4) {
                assert!(out.is_none());
                continue;
            }
            let actual = out.unwrap();
            let expected = gguf_matmul(&x, &w)?;
            let err = (&actual - &expected)?
                .sqr()?
                .sum_all()?
                .to_scalar::<f32>()?;
            let norm = expected.sqr()?.sum_all()?.to_scalar::<f32>()?;
            assert!(
                (err / norm).sqrt() < 2e-6,
                "{ty:?} m={m} error {err} norm {norm}"
            );
        }
    }
    Ok(())
}

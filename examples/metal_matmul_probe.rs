//! Time and capture outputs on real Metal hardware. Run on both revisions
//! with --release --features metal --example metal_matmul_probe -- out.bin.
//! The identity routing here isolates arithmetic. Unit tests cover permutation.
#[cfg(feature = "metal")]
mod support;

#[cfg(feature = "metal")]
fn main() -> candle_core::Result<()> {
    use attention_rs::{fp8_linear, moe, norm};
    use candle_core::quantized::{ggml_file::qtensor_from_ggml, GgmlDType::*};
    use candle_core::{DType, Device, Tensor};
    use std::io::{BufWriter, Write};
    let dev = Device::new_metal(0)?;
    let mut out = BufWriter::new(std::fs::File::create(
        std::env::args().nth(1).expect("output path"),
    )?);
    let mut seed = std::env::args()
        .nth(2)
        .map(|s| s.parse().expect("invalid seed"))
        .unwrap_or(42u32);
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut record = |label: &str,
                      iters,
                      run: &dyn Fn() -> candle_core::Result<Tensor>|
     -> candle_core::Result<()> {
        let tensor = support::measure(&dev, label, iters, run)?;
        for x in tensor
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?
        {
            assert!(x.is_finite(), "{label}");
            out.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    };
    for dtype in [DType::F16, DType::BF16] {
        let (experts, n, k) = (32, 512, 1024);
        let data = (0..experts * n * k)
            .map(|_| random() as i32 as f32 / 2.2e9)
            .collect();
        let w = Tensor::from_vec(data, (experts, n, k), &dev)?.to_dtype(dtype)?;
        let x = w.flatten_all()?.narrow(0, 0, 128 * k)?.reshape((128, k))?;
        let routes = Tensor::arange(0u32, 128, &dev)?;
        let ids = Tensor::from_vec((0..128u32).map(|i| i / 4).collect(), 128, &dev)?;
        let tw = Some(Tensor::from_vec(
            (0..128).map(|i| (i + 1) as f32 / 128.).collect(),
            128,
            &dev,
        )?);
        for m in [8, 128] {
            let input = x.narrow(0, 0, m)?;
            let sorted = routes.narrow(0, 0, m)?;
            let experts_ids = ids.narrow(0, 0, m)?;
            let iterations = if m == 8 { 16 } else { 3 };
            record(&format!("{dtype:?} dense m={m}"), iterations, &|| {
                moe::moe_gemm(&input, &w, &None, &sorted, &experts_ids, 1, m > 8)
            })?;
            for (fmt, offset, count) in [
                (Q8_0, 0, 1),
                (Q2K, 80, 2),
                (Q3K, 108, 1),
                (Q4K, 0, 2),
                (Q5K, 0, 2),
                (Q6K, 208, 1),
                (IQ4_XS, 0, 1),
                (IQ2_XXS, 0, 1),
                (IQ2_XS, 0, 1),
                (IQ3_XXS, 0, 1),
                (IQ3_S, 0, 1),
            ] {
                let mut packed: Vec<u8> = (0..experts * n * k / fmt.block_size() * fmt.type_size())
                    .map(|_| (random() >> 24) as u8)
                    .collect();
                for block in packed.chunks_exact_mut(fmt.type_size()) {
                    for i in 0..count {
                        block[offset + 2 * i + 1] = 0x14 + (block[offset + 2 * i + 1] & 7);
                    }
                }
                let weight = qtensor_from_ggml(fmt, &packed, vec![experts, n, k], &dev)?;
                record(&format!("{dtype:?} {fmt:?} m={m}"), iterations, &|| {
                    moe::moe_gemm_gguf(&input, &weight, &tw, &sorted, &experts_ids, 1, m > 8, dtype)
                })?;
            }
        }
        let bytes = (0..experts * n * k)
            .map(|_| (random() >> 24) as u8 & 0xfe)
            .collect();
        let fp8 = Tensor::from_vec(bytes, (experts, n, k), &dev)?;
        let scales = Tensor::from_vec(
            (0..experts * 4 * 8)
                .map(|i| 0.00001 * (1 + i) as f32)
                .collect(),
            (experts, 4, 8),
            &dev,
        )?;
        for m in [8, 128] {
            let input = x.narrow(0, 0, m)?;
            let sorted = routes.narrow(0, 0, m)?;
            let expert_ids = ids.narrow(0, 0, m)?;
            record(&format!("{dtype:?} FP8MoE m={m}"), 3, &|| {
                moe::moe_gemm_fp8(
                    &input,
                    &fp8,
                    &scales,
                    &tw,
                    &sorted,
                    &expert_ids,
                    1,
                    128,
                    128,
                    m > 8,
                )
            })?;
        }
        let bytes = (0..4096 * k)
            .map(|_| (random() >> 24) as u8 & 0xfe)
            .collect();
        let weight = Tensor::from_vec(bytes, (4096, k), &dev)?;
        let scale = Tensor::from_vec(
            (0..32 * 8).map(|i| 0.00003125 * (i + 1) as f32).collect(),
            (32, 8),
            &dev,
        )?;
        for m in [1, 16, 64] {
            let input = x.narrow(0, 0, m)?;
            record(&format!("{dtype:?} FP8 m={m}"), 8, &|| {
                fp8_linear::fp8_matmul_fallback(&input, &weight, &scale, &[128, 128])
            })?;
        }
        let norm_w = x.get(0)?.to_dtype(DType::F32)?;
        record(&format!("{dtype:?} RMSNorm"), 32, &|| {
            Ok(norm::add_rms_norm(&x, &x, &norm_w, 1e-5)?.0)
        })?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(not(feature = "metal"))]
fn main() {
    panic!("requires --features metal")
}

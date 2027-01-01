//! Compare Qwen4 GDN and speculative QSA against the unfused Metal paths.
//! cargo run --release --features metal --example metal_qwen4_verify
#[cfg(feature = "metal")]
mod support;

#[cfg(not(feature = "metal"))]
fn main() {
    eprintln!("enable --features metal");
}

#[cfg(feature = "metal")]
fn main() -> candle_core::Result<()> {
    use attention_rs::{gdn, qwen4};
    use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
    use candle_core::{DType, Device, Module, Result, Tensor};
    use std::sync::Arc;
    use support::measure;

    let dev = Device::new_metal(0)?;
    let dtype = DType::BF16;
    let diff = |a: &Tensor, b: &Tensor| (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?.abs();
    let exact = |a: &Tensor, b: &Tensor| -> Result<()> {
        assert_eq!(a.dims(), b.dims());
        assert_eq!(a.dtype(), b.dtype());
        assert_eq!(diff(a, b)?.max_all()?.to_scalar::<f32>()?, 0.);
        Ok(())
    };
    let w = Tensor::randn(0f32, 0.05, (12288, 2048), &Device::Cpu)?;
    let w = Arc::new(QTensor::quantize_on_device(&w, GgmlDType::Q8_0, &dev)?);
    let ba = Tensor::randn(0f32, 0.05, (64, 2048), &dev)?.to_dtype(dtype)?;
    let packed = gdn::GgufQkvz::new(w.clone(), ba.clone(), 16, 128, 0, 1)?;
    let ba = ba
        .reshape((2, 2, 16, 2048))?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((64, 2048))?;
    let cols = Tensor::arange(0u32, 12288, &dev)?;
    let vz = cols
        .narrow(0, 4096, 8192)?
        .reshape((2, 2, 16, 128))?
        .transpose(1, 2)?
        .contiguous()?
        .flatten_all()?;
    let order = Tensor::cat(&[cols.narrow(0, 0, 4096)?, vz], 0)?;
    let dense = w.dequantize(&dev)?.index_select(&order, 0)?;
    let mat = QMatMul::from_arc(w)?;
    let split = |x: &Tensor, ba: &Tensor| -> Result<[Tensor; 4]> {
        Ok([
            x.narrow(1, 0, 8192)?.contiguous()?,
            x.narrow(1, 8192, 4096)?.contiguous()?,
            ba.narrow(1, 0, 32)?.contiguous()?,
            ba.narrow(1, 32, 32)?.contiguous()?,
        ])
    };
    for n in [1, 4, 8, 64] {
        let iters = if n < 64 { 40 } else { 10 };
        println!("GDN BF16 rows={n}");
        let x = Tensor::randn(0f32, 0.5, (n, 2048), &dev)?.to_dtype(dtype)?;
        let eager = || {
            let y = mat
                .forward(&x.to_dtype(DType::F32)?)?
                .index_select(&order, 1)?
                .to_dtype(dtype)?;
            split(&y, &x.matmul(&ba.t()?)?)
        };
        let actual = packed.forward(&x)?;
        for (a, b) in actual.iter().zip(eager()?) {
            exact(a, &b)?;
        }
        let y = Tensor::cat(&actual[..2], 1)?;
        let ref32 = x.to_dtype(DType::F32)?.matmul(&dense.t()?)?;
        let delta = diff(&y, &ref32)?;
        let rms = |t: &Tensor| t.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>();
        println!(
            "Q8 vs dequantized FP32 max={:.6} relative RMS={:.6}",
            delta.max_all()?.to_scalar::<f32>()?,
            rms(&delta)? / rms(&ref32)?
        );
        measure(&dev, "Q8 eager", iters, || Ok(eager()?[0].clone()))?;
        measure(&dev, "Q8 fused", iters, || {
            Ok(packed.forward(&x)?[0].clone())
        })?;
        if n > 1 {
            let ba = x.matmul(&ba.t()?)?;
            let a = measure(&dev, "ordered split eager", 200, || {
                Ok(split(&y, &ba)?[0].clone())
            })?;
            let b = measure(&dev, "ordered split fused", 200, || {
                Ok(gdn::unpack_projected(&y, &ba, 4096)?[0].clone())
            })?;
            exact(&a, &b)?;
        }
    }

    // Start at a group boundary so the next timed iteration ignores the last tail.
    let w = Tensor::ones(128, dtype, &dev)?;
    let cos = Tensor::ones((32, 64), dtype, &dev)?;
    let sin = cos.zeros_like()?;
    let slots = Tensor::new(&[1i64], &dev)?;
    let pending = Tensor::zeros((2, 128), DType::F32, &dev)?;
    for n in [4, 8] {
        println!("QSA BF16 rows={n}, retain 3");
        let x = Tensor::randn(0f32, 0.5, (n, 17 * 128), &dev)?.to_dtype(dtype)?;
        let pos = Tensor::arange(8i64, 8 + n as i64, &dev)?;
        let cu = Tensor::new(&[0u32, n as u32], &dev)?;
        let prepare = |hist: Option<&Tensor>| {
            qwen4::qsa_prepare_packed_with_history(
                &x,
                &w,
                &w,
                &cos,
                &sin,
                &pos,
                Some(&cu),
                &slots,
                &pending,
                16,
                1,
                4,
                1e-6,
                false,
                hist,
            )
        };
        let a = measure(&dev, "prepare + replay", 200, || {
            let before = pending.index_select(&slots, 0)?;
            let keys = x
                .narrow(1, 16 * 128, 128)?
                .contiguous()?
                .to_dtype(DType::F32)?;
            prepare(None)?;
            let mut sum = before.zeros_like()?;
            for row in 0..3 {
                sum = (sum + keys.narrow(0, row, 1)?)?;
            }
            pending.slice_set(&sum, 0, 1)?;
            Ok(sum)
        })?;
        let workspace = Tensor::zeros((9, 128), DType::F32, &dev)?;
        for reuse in [false, true] {
            let label = if reuse {
                "prepare + reused history"
            } else {
                "prepare + history"
            };
            let b = measure(&dev, label, 200, || {
                let hist = if reuse {
                    workspace.narrow(0, 0, n + 1)?
                } else {
                    Tensor::zeros((n + 1, 128), DType::F32, &dev)?
                };
                prepare(Some(&hist))?;
                let sum = hist.narrow(0, 3, 1)?;
                pending.slice_set(&sum, 0, 1)?;
                Ok(sum)
            })?;
            exact(&a, &b)?;
            exact(&a, &pending.narrow(0, 1, 1)?)?;
        }
    }
    Ok(())
}

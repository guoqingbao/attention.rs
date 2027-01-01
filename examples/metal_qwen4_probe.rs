//! Compare the eager and fused PLE and GDN paths on identical Metal inputs.
//! cargo run --release --features metal --example metal_qwen4_probe
#[cfg(feature = "metal")]
mod support;

#[cfg(not(feature = "metal"))]
fn main() {
    eprintln!("enable --features metal");
}

#[cfg(feature = "metal")]
fn main() -> candle_core::Result<()> {
    use attention_rs::{gdn, qwen4};
    use candle_core::{DType, Device, Result, Tensor};
    use support::measure;

    let dev = Device::new_metal(0)?;
    let dtype = DType::BF16;
    let (groups, h) = (4, 2048);
    let c = groups * h;
    let eps = 1e-6;
    let random = |shape: &[usize]| Tensor::randn(0f32, 0.5, shape, &dev)?.to_dtype(dtype);
    let wk = random(&[groups, h])?;
    let wq = random(&[groups, h])?;
    let wc = random(&[groups, h])?;
    let weight = Tensor::randn(0f32, 0.5, (c, 4), &dev)?;
    for n in [1, 8, 128] {
        println!("{n} tokens");
        let iters = if n == 128 { 10 } else { 100 };
        let key = random(&[n, groups, h])?;
        let query = random(&[n, groups, h])?;
        let value = random(&[n, h])?;
        let floor = Tensor::new(1e-6f32, &dev)?;
        let eager = measure(&dev, "gate eager", iters, || {
            let norm = |x: &Tensor, w: &Tensor| -> Result<Tensor> {
                let x = x.to_dtype(DType::F32)?;
                let var = x.sqr()?.mean_keepdim(2)?;
                x.broadcast_div(&(var + eps)?.sqrt()?)?
                    .broadcast_mul(&(w.to_dtype(DType::F32)? + 1.)?)?
                    .to_dtype(dtype)
            };
            let kn = norm(&key, &wk)?.to_dtype(DType::F32)?;
            let qn = norm(&query, &wq)?.to_dtype(DType::F32)?;
            let dot = (kn * qn)?
                .to_dtype(dtype)?
                .to_dtype(DType::F32)?
                .sum_keepdim(2)?
                .to_dtype(dtype)?;
            let d = (dot.to_dtype(DType::F32)? / (h as f64).sqrt())?
                .to_dtype(dtype)?
                .to_dtype(DType::F32)?;
            let zeros = d.zeros_like()?;
            let sign =
                (d.gt(&zeros)?.to_dtype(DType::F32)? - d.lt(&zeros)?.to_dtype(DType::F32)?)?;
            let mag = d
                .abs()?
                .broadcast_maximum(&floor)?
                .sqrt()?
                .to_dtype(dtype)?;
            let g =
                candle_nn::ops::sigmoid(&(sign * mag.to_dtype(DType::F32)?)?)?.to_dtype(dtype)?;
            let gated = g
                .to_dtype(DType::F32)?
                .broadcast_mul(&value.unsqueeze(1)?.to_dtype(DType::F32)?)?
                .to_dtype(dtype)?;
            norm(&gated, &wc)?.reshape((n, c))
        })?;
        let fused = measure(&dev, "gate fused", iters, || {
            Ok(
                qwen4::try_ple_gate(&key, &value, &query, [&wk, &wq, &wc], eps as f32)?
                    .unwrap()
                    .1,
            )
        })?;
        check(&eager, &fused)?;
        let x = random(&[n + 9, c])?;
        let eager = measure(&dev, "conv eager", iters, || {
            let x = x.to_dtype(DType::F32)?;
            let tap = |i| {
                x.narrow(0, i * 3, n)?
                    .broadcast_mul(&weight.narrow(1, i, 1)?.reshape(c)?)
            };
            let mut acc = tap(0)?;
            for i in 1..4 {
                acc = (acc + tap(i)?)?;
            }
            let z = acc.to_dtype(dtype)?.to_dtype(DType::F32)?;
            (&z * candle_nn::ops::sigmoid(&z)?)?.to_dtype(dtype)
        })?;
        let fused = measure(&dev, "conv fused", iters, || {
            Ok(qwen4::try_ple_short_conv(&x, &weight, n, 3)?.unwrap())
        })?;
        check(&eager, &fused)?;
        if n > 1 {
            let x = random(&[n, 8192])?;
            let eager = measure(&dev, "split eager", iters, || {
                let norm = |offset| {
                    gdn::l2_norm_last_dim(&x.narrow(1, offset, 2048)?.reshape((n, 16, 128))?, 1e-6)
                };
                let q = norm(0)?;
                let _k = norm(2048)?;
                let _v = x.narrow(1, 4096, 4096)?.contiguous()?;
                Ok(q)
            })?;
            let fused = measure(&dev, "split fused", iters, || {
                Ok(gdn::try_split_norm(&x, 16, 32)?.unwrap().0)
            })?;
            check(&eager, &fused)?;
        }
    }
    fn check(a: &Tensor, b: &Tensor) -> Result<()> {
        let err = (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(err, 0.);
        Ok(())
    }
    Ok(())
}

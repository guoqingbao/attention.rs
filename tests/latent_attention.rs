#![cfg(feature = "cuda")]
use attention_rs::{mla::latent_attention, ops::bf16_matvec_f32};
use candle_core::{DType, Device, Result, Tensor};

#[test]
fn split_reduction_adds_sink_once() -> Result<()> {
    let dev = &Device::new_cuda(0)?;
    if attention_rs::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 80 {
        return Ok(());
    }
    // Zero scores give equal weight to each valid key and the zero-valued sink.
    // A group of invalid keys exercises a split with no valid rows.
    let ids = Tensor::from_vec(
        (0..67).map(|i| if i < 32 { u32::MAX } else { i }).collect(),
        (1, 67),
        dev,
    )?;
    let sink = Tensor::zeros(16, DType::F32, dev)?;
    for dt in [DType::F16, DType::BF16] {
        let q = Tensor::zeros((16, 1, 576), dt, dev)?;
        let k = Tensor::ones((67, 576), dt, dev)?;
        let out =
            latent_attention(&q, &k, None, &sink, 512, 0.0625, 66, None, Some(&ids))?.unwrap();
        assert_eq!(out.dims(), [16, 1, 512]);
        for x in out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()? {
            assert!((x - 35. / 36.).abs() < 0.002);
        }
    }
    Ok(())
}

#[test]
fn bf16_projection_preserves_f32_results() -> Result<()> {
    let dev = &Device::new_cuda(0)?;
    let x = Tensor::randn(0f32, 0.5, (3, 520), dev)?.to_dtype(DType::BF16)?;
    let w = Tensor::randn(0f32, 0.5, (123, 520), dev)?.to_dtype(DType::BF16)?;
    let y = bf16_matvec_f32(&x, &w)?;
    assert_eq!(y.dtype(), DType::F32);
    let reference = x
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .matmul(&w.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.t()?)?;
    let error = (y.to_device(&Device::Cpu)? - reference)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(error < 1e-4, "absolute error {error}");
    Ok(())
}

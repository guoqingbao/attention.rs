//! Metal projection tiles for GGUF prefill and short GGUF or BF16 verification blocks.
use crate::metal_kernels::{set_params, Kernels};
use candle_core::{
    backend::BackendStorage,
    quantized::{GgmlDType, QTensor},
    DType, MetalStorage, Result, Storage, Tensor,
};
use metal::{Buffer, MTLSize};

pub(crate) fn gguf_kernel(dtype: GgmlDType) -> Option<&'static str> {
    match dtype {
        GgmlDType::Q3K => Some("gguf_mm8_q3"),
        GgmlDType::Q4K => Some("gguf_mm8_q4"),
        GgmlDType::Q6K => Some("gguf_mm8_q6"),
        _ => None,
    }
}

pub(crate) const BF16_KERNEL: &str = "dflash_bf16_mm8";

pub fn try_gguf_projection(input: &Tensor, weight: &QTensor) -> Result<Option<Tensor>> {
    if input.rank() != 2 || input.dims()[0] < 64 {
        return try_gguf_mm8(input, weight);
    }
    if weight.shape().rank() != 2
        || input.dtype() != DType::F32
        || !input.device().same_device(&weight.device())
    {
        return Ok(None);
    }
    let shape = weight.shape().dims2()?;
    if shape.0 % 64 != 0 || input.dims()[0] > u32::MAX as usize / shape.0.max(shape.1).max(1) {
        return Ok(None);
    }
    let name = match weight.dtype() {
        GgmlDType::Q3K => "gguf_prompt_q3",
        GgmlDType::Q4K => "gguf_prompt_q4",
        GgmlDType::Q6K => "gguf_prompt_q6",
        _ => return Ok(None),
    };
    run(input, shape, (weight.metal_buffer()?, 0), name)
}

pub fn try_gguf_mm8(input: &Tensor, weight: &QTensor) -> Result<Option<Tensor>> {
    let Some(name) = gguf_kernel(weight.dtype()) else {
        return Ok(None);
    };
    if weight.shape().rank() != 2
        || !matches!(input.dims(), [2..=8, _])
        || input.dtype() != DType::F32
        || !input.device().same_device(&weight.device())
    {
        return Ok(None);
    }
    run(
        input,
        weight.shape().dims2()?,
        (weight.metal_buffer()?, 0),
        name,
    )
}

pub fn try_bf16_mm8(input: &Tensor, weight: &Tensor) -> Result<Option<Tensor>> {
    if !matches!(input.dims(), [8, _])
        || weight.rank() != 2
        || !weight.is_contiguous()
        || weight.dtype() != DType::BF16
        || input.dtype() != DType::BF16
        || !input.device().same_device(weight.device())
    {
        return Ok(None);
    }
    let (storage, layout) = weight.storage_and_layout();
    let Storage::Metal(w) = &*storage else {
        return Ok(None);
    };
    run(
        input,
        weight.dims2()?,
        (w.buffer(), layout.start_offset() * 2),
        BF16_KERNEL,
    )
}

pub(crate) fn geometry(n: usize) -> (MTLSize, MTLSize) {
    (MTLSize::new((n / 16) as u64, 1, 1), MTLSize::new(32, 1, 1))
}

fn run(
    input: &Tensor,
    (n, kw): (usize, usize),
    weights: (&Buffer, usize),
    name: &str,
) -> Result<Option<Tensor>> {
    let (m, k) = input.dims2()?;
    if k != kw
        || k == 0
        || k % 256 != 0
        || n == 0
        || n % 16 != 0
        || n > u32::MAX as usize / k
        || !input.is_contiguous()
    {
        return Ok(None);
    }
    let (storage, layout) = input.storage_and_layout();
    let Storage::Metal(x) = &*storage else {
        return Ok(None);
    };
    let dev = x.device();
    let dtype = input.dtype();
    let offset = layout.start_offset() * dtype.size_in_bytes();
    if offset % 16 != 0 || weights.1 % 16 != 0 {
        return Ok(None);
    }
    let pipeline = match Kernels::default().load_pipeline(dev.device(), name.to_owned()) {
        Ok(pipeline) => pipeline,
        Err(_) if name == BF16_KERNEL => return Ok(None),
        Err(e) => return Err(candle_core::Error::wrap(e)),
    };
    let out = dev.new_buffer(m * n, dtype, "mm8")?;
    let guard = dev.command_encoder()?;
    let encoder = guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    set_params!(
        encoder,
        (
            weights,
            (x.buffer(), offset),
            &*out,
            k as u32,
            n as u32,
            m as u32
        )
    );
    let (groups, threads) = if m >= 64 {
        (
            MTLSize::new((n / 64) as u64, m.div_ceil(64) as u64, 1),
            MTLSize::new(128, 1, 1),
        )
    } else {
        geometry(n)
    };
    encoder.dispatch_thread_groups(groups, threads);
    let out = MetalStorage::new(out, dev.clone(), m * n, dtype);
    Ok(Some(Tensor::from_storage(Storage::Metal(out), (m, n))?))
}

#[cfg(test)]
#[test]
fn metal_gguf_mm8_matches_candle() -> Result<()> {
    use candle_core::{quantized::QMatMul, Device, Module};
    use std::sync::Arc;
    let dev = Device::new_metal(0)?;
    for ty in [GgmlDType::Q3K, GgmlDType::Q4K, GgmlDType::Q6K] {
        let w = Tensor::randn(0f32, 0.05, (128, 2560), &Device::Cpu)?;
        let w = Arc::new(QTensor::quantize(&w.to_device(&dev)?, ty)?);
        let reference = QMatMul::from_arc(w.clone())?;
        let x = Tensor::randn(0f32, 1., (130, 2560), &dev)?;
        for rows in [1, 2, 3, 4, 7, 8, 9, 64, 129] {
            let block = x.narrow(0, 130 - rows, rows)?;
            let got = try_gguf_projection(&block, &w)?;
            if rows == 1 || rows == 9 {
                assert!(got.is_none());
                continue;
            }
            let want = reference.forward(&block)?;
            let max = (&got.unwrap() - &want)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert_eq!(max, 0.0, "{ty:?} m={rows}");
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn metal_bf16_mm8_matches_candle() -> Result<()> {
    let dev = candle_core::Device::new_metal(0)?;
    let x = Tensor::randn(0f32, 1., (8, 2560), &dev)?.to_dtype(DType::BF16)?;
    let w = Tensor::randn(0f32, 0.05, (128, 2560), &dev)?.to_dtype(DType::BF16)?;
    let y = try_bf16_mm8(&x, &w)?.unwrap();
    let reference = x.matmul(&w.t()?)?;
    assert_eq!(
        (&y - &reference)?
            .abs()?
            .to_dtype(DType::F32)?
            .max_all()?
            .to_scalar::<f32>()?,
        0.
    );
    Ok(())
}

#[test]
#[ignore = "GPU timing"]
fn bench_gguf_prompt_projection() -> Result<()> {
    use candle_core::{quantized::QMatMul, Device, Module};
    let dev = Device::new_metal(0)?;
    for ty in [GgmlDType::Q3K, GgmlDType::Q4K, GgmlDType::Q6K] {
        let w = Tensor::randn(0f32, 0.02, (4096, 2560), &Device::Cpu)?.to_device(&dev)?;
        let w = std::sync::Arc::new(QTensor::quantize(&w, ty)?);
        let reference = QMatMul::from_arc(w.clone())?;
        let x = Tensor::randn(0f32, 1., (2043, 2560), &dev)?;
        let a = try_gguf_projection(&x, &w)?.unwrap();
        let b = reference.forward(&x)?;
        let err = (a - b)?.abs()?.max_all()?.to_scalar::<f32>()?;
        eprintln!("{ty:?} max error={err}");
        assert_eq!(err, 0.);
        for new in [false, true, true, false] {
            dev.synchronize()?;
            let start = std::time::Instant::now();
            for _ in 0..6 {
                let y = if new {
                    try_gguf_projection(&x, &w)?.unwrap()
                } else {
                    reference.forward(&x)?
                };
                std::hint::black_box(y);
            }
            dev.synchronize()?;
            eprintln!("{ty:?} {new} time {:?}", start.elapsed() / 6);
        }
    }
    Ok(())
}

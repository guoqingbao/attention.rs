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
        GgmlDType::TQ1_0 => Some("gguf_mm8_tq1_0"),
        GgmlDType::TQ2_0 => Some("gguf_mm8_tq2_0"),
        GgmlDType::MXFP4 => Some("gguf_mm8_mxfp4"),
        GgmlDType::NVFP4 => Some("gguf_mm8_nvfp4"),
        GgmlDType::Q1_0 => Some("gguf_mm8_q1_0"),
        GgmlDType::Q2_0 => Some("gguf_mm8_q2_0"),
        GgmlDType::F8_E4M3 => Some("gguf_mm8_f8_e4m3"),
        GgmlDType::PTQ1_0 => Some("gguf_mm8_ptq1_0"),
        GgmlDType::Q3K => Some("gguf_mm8_q3"),
        GgmlDType::Q4K => Some("gguf_mm8_q4"),
        GgmlDType::Q6K => Some("gguf_mm8_q6"),
        _ => None,
    }
}

pub(crate) const BF16_KERNEL: &str = "dflash_bf16_mm8";

pub fn try_gguf_projection(input: &Tensor, weight: &QTensor) -> Result<Option<Tensor>> {
    if weight.dtype().is_extended_gguf() {
        return extended_projection(input, weight).map(Some);
    }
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

// The existing tiles require aligned K and complete output channel groups.
// Use the vector kernel for single tokens, odd output tails and short FP8 rows.
fn extended_projection(input: &Tensor, weight: &QTensor) -> Result<Tensor> {
    let (n, k) = weight.shape().dims2()?;
    let mut dims = input.dims().to_vec();
    if dims.pop() != Some(k)
        || k == 0
        || n == 0
        || input.elem_count() == 0
        || input.dtype() != DType::F32
        || !input.device().same_device(&weight.device())
        || k % weight.dtype().block_size() != 0
        || n > u32::MAX as usize / k
        || input.elem_count() / k > u32::MAX as usize / n.max(k)
        || weight.storage_size_in_bytes()
            < n * (k / weight.dtype().block_size()) * weight.dtype().type_size()
    {
        candle_core::bail!("invalid packed Metal projection")
    }
    let m = input.elem_count() / k;
    dims.push(n);
    let input = input.contiguous()?.reshape((m, k))?;
    let suffix = gguf_kernel(weight.dtype())
        .unwrap()
        .trim_start_matches("gguf_mm8_");
    let aligned = k % 32 == 0 && input.layout().start_offset() % 4 == 0;
    let op = if aligned && m > 8 && n % 64 == 0 {
        "prompt"
    } else if aligned && (2..=8).contains(&m) && n % 16 == 0 {
        "mm8"
    } else {
        "mv"
    };
    let name = format!("gguf_{op}_{suffix}");
    let result = run(&input, (n, k), (weight.metal_buffer()?, 0), &name)?
        .ok_or_else(|| candle_core::Error::Msg("unsupported packed projection layout".into()))?;
    result.reshape(dims)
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
    let vector = name.starts_with("gguf_mv_");
    if k != kw
        || k == 0
        || (!vector && k % 32 != 0)
        || n == 0
        || (!vector && n % 16 != 0)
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
    if !vector && (offset % 16 != 0 || weights.1 % 16 != 0) {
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
    let (groups, threads) = if vector {
        (
            MTLSize::new(n.div_ceil(4) as u64, m as u64, 1),
            MTLSize::new(128, 1, 1),
        )
    } else if name.starts_with("gguf_prompt_") {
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
fn metal_gguf_q4k_preserves_small_high_nibble_scales() -> Result<()> {
    use candle_core::{
        quantized::{ggml_file::qtensor_from_ggml, QMatMul},
        Device, Module,
    };
    let dev = Device::new_metal(0)?;
    // One active group of 32 high nibbles. The block scale is 279 * 2^-24.
    // Dividing it by 16 in half precision would round it to 272 * 2^-24.
    let mut block = [0u8; 144];
    block[..2].copy_from_slice(&0x0117u16.to_le_bytes());
    block[5] = 2;
    block[16..48].fill(0x80);
    let weight = std::sync::Arc::new(qtensor_from_ggml(
        GgmlDType::Q4K,
        &block.repeat(64),
        vec![64, 256],
        &dev,
    )?);
    let eager = QMatMul::from_arc(weight.clone())?;
    let expected = 32. * 8. * 2. * 279. / 16777216.;
    for m in [2, 64] {
        let x = Tensor::ones((m, 256), DType::F32, &dev)?;
        for out in [
            eager.forward(&x)?,
            try_gguf_projection(&x, &weight)?.unwrap(),
        ] {
            assert_eq!(out.flatten_all()?.to_vec1::<f32>()?, vec![expected; m * 64]);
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

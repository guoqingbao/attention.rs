//! Embedding lookup without expanding a GGUF vocabulary into a dense matrix.
use candle_core::{
    quantized::{GgmlDType, QTensor},
    DType, Device, Result, Storage, Tensor,
};

/// Formats with an on-device path. Keep CPU and unsupported formats on the
/// caller's dense fallback.
pub fn supported(device: &Device, dtype: GgmlDType, width: usize) -> bool {
    if width == 0 || width % dtype.block_size() != 0 {
        return false;
    }
    #[cfg(feature = "metal")]
    {
        device.is_metal() && metal_kernel(dtype).is_some()
    }
    #[cfg(feature = "cuda")]
    {
        use GgmlDType::*;
        device.is_cuda()
            && (crate::gguf_linear::is_iq_gguf_dtype(dtype)
                || matches!(
                    dtype,
                    F16 | BF16
                        | F32
                        | Q4_0
                        | Q4_1
                        | Q5_0
                        | Q5_1
                        | Q8_0
                        | Q2K
                        | Q3K
                        | Q4K
                        | Q5K
                        | Q6K
                        | Q8K
                ))
    }
}

/// Returns FP32 with shape [..ids.shape, embedding_width], like dequantize + embedding.
pub fn get_rows(table: &QTensor, ids: &Tensor) -> Result<Tensor> {
    let (rows, width) = table.shape().dims2()?;
    if rows == 0
        || rows > i32::MAX as usize
        || !supported(ids.device(), table.dtype(), width)
        || !ids.device().same_device(&table.device())
        || !matches!(ids.dtype(), DType::U32 | DType::I64 | DType::U8)
    {
        candle_core::bail!("Invalid packed GGUF table or token indices")
    }
    let mut shape = ids.dims().to_vec();
    shape.push(width);
    let n = ids.elem_count();
    if n == 0 {
        return Tensor::zeros(shape, DType::F32, ids.device());
    }
    let Some(count) = n.checked_mul(width).filter(|&v| v <= i32::MAX as usize) else {
        candle_core::bail!("GGUF embedding output is too large")
    };
    let ids = ids.flatten_all()?.to_dtype(DType::U32)?.contiguous()?;
    let stride = width / table.dtype().block_size() * table.dtype().type_size();
    if rows
        .checked_mul(stride)
        .is_none_or(|len| len > table.storage_size_in_bytes())
    {
        candle_core::bail!("GGUF embedding storage is smaller than its shape")
    }
    let storage = gather(table, &ids, rows, width, stride, count)?;
    Tensor::from_storage(storage, shape)?.to_dtype(DType::F32)
}

#[cfg(feature = "metal")]
fn metal_kernel(dtype: GgmlDType) -> Option<&'static str> {
    use GgmlDType::*;
    Some(match dtype {
        F16 => "kernel_get_rows_f16",
        BF16 => "kernel_get_rows_bf16",
        F32 => "kernel_get_rows_f32",
        Q4_0 => "kernel_get_rows_q4_0",
        Q4_1 => "kernel_get_rows_q4_1",
        Q5_0 => "kernel_get_rows_q5_0",
        Q5_1 => "kernel_get_rows_q5_1",
        Q8_0 => "kernel_get_rows_q8_0",
        Q2K => "kernel_get_rows_q2_K",
        Q3K => "kernel_get_rows_q3_K",
        Q4K => "kernel_get_rows_q4_K",
        Q5K => "kernel_get_rows_q5_K",
        Q6K => "kernel_get_rows_q6_K",
        IQ2_XXS => "kernel_get_rows_iq2_xxs",
        IQ2_XS => "kernel_get_rows_iq2_xs",
        IQ3_XXS => "kernel_get_rows_iq3_xxs",
        IQ3_S => "kernel_get_rows_iq3_s",
        IQ2_S => "kernel_get_rows_iq2_s",
        IQ1_S => "kernel_get_rows_iq1_s",
        IQ1_M => "kernel_get_rows_iq1_m",
        IQ4_NL => "kernel_get_rows_iq4_nl",
        IQ4_XS => "kernel_get_rows_iq4_xs",
        _ => return None,
    })
}

#[cfg(feature = "metal")]
fn gather(
    table: &QTensor,
    ids: &Tensor,
    rows: usize,
    width: usize,
    stride: usize,
    count: usize,
) -> Result<Storage> {
    use candle_core::MetalStorage;
    use candle_metal_kernels::{set_params, Source};
    use metal::MTLSize;
    let kernel = metal_kernel(table.dtype()).unwrap();
    let n = ids.elem_count();
    // The Metal kernel takes signed 32-bit indices and has no bounds check.
    // Match Metal index_select's clamp even for a single-token decode.
    let last = Tensor::new((rows - 1) as u32, ids.device())?.broadcast_as(n)?;
    let ids = ids.le(&last)?.where_cond(ids, &last)?;
    let (store, layout) = ids.storage_and_layout();
    let Storage::Metal(index) = &*store else {
        candle_core::bail!("Expected Metal indices")
    };
    let dev = ids.device().as_metal_device()?;
    let pipeline = dev
        .kernels()
        .load_pipeline(dev.device(), Source::Quantized, kernel)
        .map_err(candle_core::Error::wrap)?;
    let output = dev.new_buffer(count, DType::F32, "embedding")?;
    let guard = dev.command_encoder()?;
    let encoder = guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    // A single matrix and a flat vector of ids, with all strides in bytes.
    set_params!(
        encoder,
        (
            table.metal_buffer()?,
            (index.buffer(), layout.start_offset() * 4),
            output.as_ref(),
            width as i64,
            stride,
            rows * stride,
            n as i64,
            4usize,
            n * 4,
            width * 4,
            count * 4
        )
    );
    let threads = if table.dtype().block_size() == 1 {
        width
    } else {
        width / 16
    };
    encoder.dispatch_thread_groups(
        MTLSize::new(n as u64, 1, 1),
        MTLSize::new(threads.min(256) as u64, 1, 1),
    );
    let result = MetalStorage::new(output, dev.clone(), count, DType::F32);
    Ok(Storage::Metal(result))
}

#[cfg(feature = "cuda")]
fn gather(
    table: &QTensor,
    ids: &Tensor,
    rows: usize,
    _width: usize,
    stride: usize,
    count: usize,
) -> Result<Storage> {
    use candle_core::{cuda_backend::cudarc::driver::DevicePtr, quantized::cuda::QCudaStorage};
    let dev = ids.device().as_cuda_device()?;
    let (storage, layout) = ids.storage_and_layout();
    let Storage::Cuda(index) = &*storage else {
        candle_core::bail!("Expected CUDA indices")
    };
    let indices = index.as_cuda_slice::<u32>()?.slice(layout.start_offset()..);
    use candle_core::{cuda_backend::WrapErr, CudaStorage};
    let copy_rows = |dst: *mut u8| -> Result<()> {
        let status = unsafe {
            crate::kernels::ffi::gguf_gather_rows_cuda(
                table.device_ptr()?,
                *indices.device_ptr() as *const u32,
                dst,
                stride,
                rows as u32,
                ids.elem_count() as u32,
                *dev.cu_stream() as i64,
            )
        };
        if status != 0 {
            candle_core::bail!("GGUF embedding lookup failed with CUDA error {status}")
        }
        Ok(())
    };

    // Dense GGUF formats fall back to the CPU in QCudaStorage::dequantize.
    // Copy them in their native type, then cast the gathered rows on device.
    macro_rules! dense {
        ($ty:ty) => {{
            let output = unsafe { dev.alloc::<$ty>(count) }.w()?;
            copy_rows(*output.device_ptr() as *mut u8)?;
            CudaStorage::wrap_cuda_slice(output, dev.clone())
        }};
    }
    let output = match table.dtype() {
        GgmlDType::F16 => dense!(half::f16),
        GgmlDType::BF16 => dense!(half::bf16),
        GgmlDType::F32 => dense!(f32),
        dtype => {
            // Work stays on the current stream, including during graph capture.
            let packed = QCudaStorage::zeros(dev, count, dtype)?;
            copy_rows(packed.device_ptr()? as *mut u8)?;
            packed.dequantize(count)?
        }
    };
    Ok(Storage::Cuda(output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::ggml_file::qtensor_from_ggml;

    #[test]
    fn packed_rows_match_dense() -> Result<()> {
        use GgmlDType::*;
        #[cfg(feature = "metal")]
        let dev = Device::new_metal(0)?;
        #[cfg(feature = "cuda")]
        let dev = Device::new_cuda(0)?;
        let ids = Tensor::new(&[2u32, 0, 2, 1], &dev)?;

        let mut failures = Vec::new();
        for dtype in [
            F16,
            BF16,
            F32,
            Q4_0,
            Q4_1,
            Q5_0,
            Q5_1,
            Q8_0,
            Q2K,
            Q3K,
            Q4K,
            Q5K,
            Q6K,
            IQ2_XXS,
            IQ2_XS,
            IQ3_XXS,
            IQ3_S,
            IQ2_S,
            IQ1_S,
            IQ1_M,
            IQ4_NL,
            IQ4_XS,
            #[cfg(feature = "cuda")]
            Q8K,
        ] {
            let width = if dtype.block_size() == 32 { 96 } else { 512 };
            assert!(supported(&dev, dtype, width));
            // Keep scale bytes finite while exercising different blocks and rows.
            let bytes = (0..3 * width / dtype.block_size() * dtype.type_size())
                .map(|i| (0x28 + (i * 17 + i / 37) % 15) as u8)
                .collect::<Vec<_>>();
            let table = qtensor_from_ggml(dtype, &bytes, vec![3, width], &dev)?;
            // These five native IQ formats lack a dense Metal/CPU decoder.
            // Check stride and ordering against independently sliced blocks.
            #[cfg(feature = "metal")]
            if matches!(dtype, IQ3_S | IQ2_S | IQ1_S | IQ1_M | IQ4_NL) {
                let result = get_rows(&table, &ids)?.to_vec2::<f32>()?;
                let stride = bytes.len() / 3;
                let zero = Tensor::new(&[0u32], &dev)?;
                for (actual, row) in result.iter().zip([2, 0, 2, 1]) {
                    let isolated = qtensor_from_ggml(
                        dtype,
                        &bytes[row * stride..(row + 1) * stride],
                        vec![1, width],
                        &dev,
                    )?;
                    let expected = get_rows(&isolated, &zero)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    assert_eq!(actual, &expected, "{dtype:?}");
                }
                continue;
            }
            let expected = table
                .dequantize(&dev)?
                .index_select(&ids, 0)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let actual = get_rows(&table, &ids)?.flatten_all()?.to_vec1::<f32>()?;
            if dtype == Q6K {
                let invalid = Tensor::new(&[u32::MAX], &dev)?;
                let clamped = get_rows(&table, &invalid)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert_eq!(clamped, &actual[..width]);
                let empty = Tensor::zeros((0, 2), DType::U32, &dev)?;
                assert_eq!(get_rows(&table, &empty)?.dims(), &[0, 2, width]);
            }
            assert_eq!(expected.len(), actual.len());
            if let Some((i, (x, y))) = expected
                .iter()
                .zip(&actual)
                .enumerate()
                .find(|(_, (&x, &y))| !((x - y).abs() <= 1e-5 * (1. + x.abs())))
            {
                failures.push(format!("{dtype:?} [{i}] expected {x}, got {y}"));
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
        Ok(())
    }
}

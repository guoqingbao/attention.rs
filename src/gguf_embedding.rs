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
            && (dtype.is_extended_gguf()
                || crate::gguf_linear::is_iq_gguf_dtype(dtype)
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

/// Fill a fresh shared Metal buffer with selected host rows in their original
/// GGUF representation. The caller controls I/O, row caching and ordering.
/// Plain rows already in the requested dtype need no compute dispatch.
#[cfg(feature = "metal")]
pub fn from_host_rows(
    shape: (usize, usize),
    format: GgmlDType,
    output: DType,
    device: &Device,
    fill: impl FnOnce(&mut [u8]) -> Result<()>,
) -> Result<Tensor> {
    use candle_core::MetalStorage;
    use metal::{MTLResourceOptions, MTLSize};
    let dev = device.as_metal_device()?;
    let (rows, width) = shape;
    let (plain, name) = match format {
        GgmlDType::F32 => (Some(DType::F32), ""),
        GgmlDType::F16 => (Some(DType::F16), ""),
        GgmlDType::BF16 => (Some(DType::BF16), ""),
        GgmlDType::Q8_0 => (None, "q8_0"),
        GgmlDType::IQ4_NL => (None, "iq4_nl"),
        _ => candle_core::bail!("Unsupported host row format {format:?}"),
    };
    let suffix = match output {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        _ => candle_core::bail!("Unsupported host row output {output:?}"),
    };
    let max = dev.device().max_buffer_length() as usize;
    let Some(count) = rows.checked_mul(width).filter(|&n| {
        width > 0
            && width % format.block_size() == 0
            && n <= u32::MAX as usize
            && n <= max / output.size_in_bytes()
    }) else {
        candle_core::bail!("Invalid host embedding shape {shape:?}");
    };
    if count == 0 {
        return Tensor::zeros(shape, output, device);
    }
    let len = (count / format.block_size())
        .checked_mul(format.type_size())
        .filter(|&n| n <= max && n <= isize::MAX as usize)
        .ok_or_else(|| candle_core::Error::Msg("Host rows exceed Metal buffer limit".into()))?;
    let packed = dev
        .device()
        .new_buffer(len as u64, MTLResourceOptions::StorageModeShared);
    // SAFETY: fresh, zero-initialized CPU-visible allocation, exclusively owned
    // here until the callback returns. Metal command buffers retain their inputs.
    fill(unsafe { std::slice::from_raw_parts_mut(packed.contents().cast::<u8>(), len) })?;
    if let Some(dtype) = plain {
        let storage = MetalStorage::new(packed.into(), dev.clone(), count, dtype);
        return Tensor::from_storage(Storage::Metal(storage), shape)?.to_dtype(output);
    }
    let pipeline = crate::metal_kernels::Kernels::default()
        .load_pipeline(dev.device(), format!("unpack_rows_{name}_{suffix}"))
        .map_err(candle_core::Error::wrap)?;
    let dst = dev.new_buffer(count, output, "unpack_rows")?;
    let guard = dev.command_encoder()?;
    let encoder = guard.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(0, Some(&packed), 0);
    encoder.set_buffer(1, Some(&dst), 0);
    encoder.dispatch_threads(
        MTLSize::new((count / 4) as u64, 1, 1),
        MTLSize::new(128, 1, 1),
    );
    let storage = MetalStorage::new(dst, dev.clone(), count, output);
    Tensor::from_storage(Storage::Metal(storage), shape)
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
        TQ1_0 => "gguf_rows_tq1_0",
        TQ2_0 => "gguf_rows_tq2_0",
        MXFP4 => "gguf_rows_mxfp4",
        NVFP4 => "gguf_rows_nvfp4",
        Q1_0 => "gguf_rows_q1_0",
        Q2_0 => "gguf_rows_q2_0",
        F8_E4M3 => "gguf_rows_f8_e4m3",
        PTQ1_0 => "gguf_rows_ptq1_0",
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
    let pipeline = if table.dtype().is_extended_gguf() {
        crate::metal_kernels::Kernels::default()
            .load_pipeline(dev.device(), kernel.into())
            .map_err(candle_core::Error::wrap)?
    } else {
        dev.kernels()
            .load_pipeline(dev.device(), Source::Quantized, kernel)
            .map_err(candle_core::Error::wrap)?
    };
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
    let threads = if table.dtype().block_size() == 1 || table.dtype().is_extended_gguf() {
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
    width: usize,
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
    if table.dtype().is_extended_gguf() {
        let out = unsafe { dev.alloc::<f32>(count) }.w()?;
        let status = unsafe {
            crate::kernels::ffi::gguf_extended_cuda(
                table.dtype().to_u32() as i32,
                table.device_ptr()?,
                std::ptr::null(),
                *out.device_ptr() as *mut f32,
                std::ptr::null(),
                *indices.device_ptr() as *const u32,
                std::ptr::null(),
                width as u32,
                rows as u32,
                ids.elem_count() as u32,
                1,
                1,
                *dev.cu_stream() as i64,
            )
        };
        if status != 0 {
            candle_core::bail!("CUDA packed embedding lookup failed ({status})")
        }
        return Ok(Storage::Cuda(CudaStorage::wrap_cuda_slice(
            out,
            dev.clone(),
        )));
    }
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

    #[cfg(feature = "metal")]
    #[test]
    fn host_rows_match_reference_without_index_upload() -> Result<()> {
        use GgmlDType::*;
        let dev = Device::new_metal(0)?;
        for format in [Q8_0, IQ4_NL, BF16, F16, F32] {
            let mut bytes = vec![0u8; 3 * 128 / format.block_size() * format.type_size()];
            for (i, block) in bytes.chunks_mut(format.type_size()).enumerate() {
                block[0] = (i % 13) as u8;
                block[1] = 0x27 + (i % 9) as u8;
                for (j, q) in block[2..].iter_mut().enumerate() {
                    *q = if format == F32 {
                        0x3c
                    } else {
                        (i * 113 + j * 29) as u8
                    };
                }
            }
            let table = qtensor_from_ggml(format, &bytes, vec![3, 128], &dev)?;
            let ids = Tensor::new(&[0u32, 1, 2], &dev)?;
            let reference = get_rows(&table, &ids)?;
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let actual = from_host_rows((3, 128), format, dtype, &dev, |dst| {
                    dst.copy_from_slice(&bytes);
                    Ok(())
                })?;
                assert_eq!(actual.dtype(), dtype);
                let read = |t: Tensor| t.to_dtype(DType::F32)?.to_vec2::<f32>();
                assert_eq!(
                    read(actual)?,
                    read(reference.to_dtype(dtype)?)?,
                    "{format:?} {dtype:?}"
                );
            }
        }
        assert!(from_host_rows((1, 31), Q8_0, DType::F32, &dev, |_| unreachable!()).is_err());
        assert!(from_host_rows(
            (usize::MAX, 128),
            Q8_0,
            DType::F32,
            &dev,
            |_| unreachable!()
        )
        .is_err());
        Ok(())
    }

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
            // Candle can quantize Q8K but its GGML file reader rejects that tag.
            let table = if dtype == Q8K {
                let src = Tensor::arange(0u32, (3 * width) as u32, &Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .reshape((3, width))?;
                QTensor::quantize_on_device(&src, dtype, &dev)?
            } else {
                qtensor_from_ggml(dtype, &bytes, vec![3, width], &dev)?
            };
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

#[cfg(test)]
mod extended_tests {
    use super::*;
    use candle_core::quantized::{ggml_file::qtensor_from_ggml, GgmlDType::*};

    fn fixture(t: GgmlDType, count: usize) -> Vec<u8> {
        let mut bytes = vec![0; count / t.block_size() * t.type_size()];
        for (i, b) in bytes.chunks_exact_mut(t.type_size()).enumerate() {
            for (j, x) in b.iter_mut().enumerate() {
                *x = (i * 23 + j * 71 + i / 7) as u8;
            }
            let d = if i % 3 == 1 { [0, 0xb4] } else { [0, 0x38] };
            let len = b.len();
            match t {
                Q1_0 | Q2_0 => b[..2].copy_from_slice(&d),
                TQ1_0 | TQ2_0 | PTQ1_0 => b[len - 2..].copy_from_slice(&d),
                MXFP4 => b[0] = 124 + (i % 4) as u8,
                NVFP4 => b[..4].copy_from_slice(&[0x28, 0x30, 0x38, 0x40]),
                F8_E4M3 => b[0] &= 0xbf,
                _ => unreachable!(),
            }
        }
        bytes
    }

    #[test]
    fn extended_packed_inference() -> Result<()> {
        #[cfg(feature = "metal")]
        let dev = Device::new_metal(0)?;
        #[cfg(feature = "cuda")]
        let dev = Device::new_cuda(0)?;
        let n = 32;
        for t in [Q2_0, Q1_0, TQ1_0, TQ2_0, PTQ1_0, MXFP4, NVFP4, F8_E4M3] {
            // Include Muse's real inner dimension, multiple blocks and partial tiles.
            let k = if t == Q2_0 { 6656 } else { 512 };
            let raw = fixture(t, 2 * n * k);
            let cpu = qtensor_from_ggml(t, &raw, vec![2 * n, k], &Device::Cpu)?;
            let w = cpu.dequantize(&Device::Cpu)?.to_vec2::<f32>()?;
            let table = qtensor_from_ggml(t, &raw, vec![2 * n, k], &dev)?;
            let ids = Tensor::new(&[63u32, 0, 36, 63], &dev)?;
            let rows = get_rows(&table, &ids)?.to_vec2::<f32>()?;
            for (row, idx) in rows.iter().zip([63, 0, 36, 63]) {
                assert_eq!(*row, w[idx], "gather {t:?} row {idx}");
            }
            let dense = table;
            let experts = qtensor_from_ggml(t, &raw, vec![2, n, k], &dev)?;
            let x: Vec<f32> = (0..65 * k)
                .map(|i| ((i * 3 + i / k) % 7) as f32 - 3.)
                .collect();
            let dot = |r: usize, c: usize| -> f32 {
                x[r * k..][..k].iter().zip(&w[c]).map(|(a, b)| a * b).sum()
            };
            for m in [1, 4, 17, 65] {
                let input = Tensor::from_slice(&x[..m * k], (m, k), &dev)?;
                let out = crate::gguf_linear::gguf_matmul(&input, &dense)?.to_vec2::<f32>()?;
                for (r, row) in out.iter().enumerate() {
                    for (c, &val) in row.iter().enumerate() {
                        assert_eq!(val, dot(r, c), "{t:?} m={m} r={r} c={c}");
                    }
                }
            }
            // An odd channel count must never drop the last output tile.
            // Include a nonzero input offset and a partial FP8 input tile.
            let width = if t == F8_E4M3 { 37 } else { t.block_size() };
            let tail = qtensor_from_ggml(t, &raw, vec![35, width], &dev)?;
            let input = Tensor::from_slice(&x[..1 + 9 * width], 1 + 9 * width, &dev)?
                .narrow(0, 1, 9 * width)?
                .reshape((9, width))?;
            let out = crate::gguf_linear::gguf_matmul(&input, &tail)?.to_vec2::<f32>()?;
            let vals: Vec<_> = w.iter().flatten().copied().take(35 * width).collect();
            for (r, row) in out.iter().enumerate() {
                assert_eq!(row.len(), 35);
                for (c, &val) in row.iter().enumerate() {
                    let expected: f32 = (0..width)
                        .map(|i| x[1 + r * width + i] * vals[c * width + i])
                        .sum();
                    assert_eq!(val, expected, "tail {t:?} r={r} c={c}");
                }
            }
            let order = Tensor::new(&[1u32, 2, 3, 0], &dev)?;
            let ids = Tensor::new(&[0u32, 0, 1, 1], &dev)?;
            for weighted in [false, true] {
                let m = if weighted { 4 } else { 2 };
                let gains = [0.5f32, 0.25, 0.125, 1.];
                let tw = weighted.then(|| Tensor::new(&gains, &dev)).transpose()?;
                let input = Tensor::from_slice(&x[..m * k], (m, k), &dev)?;
                let out = crate::moe::moe_gemm_gguf(
                    &input,
                    &experts,
                    &tw,
                    &order,
                    &ids,
                    2,
                    weighted,
                    DType::F16,
                )?
                .to_vec2::<f32>()?;
                for (r, row) in out.iter().enumerate() {
                    for (c, &val) in row.iter().enumerate() {
                        let col = c + [1, 0, 0, 1][r] * n;
                        let expected = if weighted {
                            gains[r] * dot(r, col)
                        } else {
                            dot(r / 2, col)
                        };
                        assert_eq!(val, expected, "MoE {t:?} weighted={weighted} r={r} c={c}");
                    }
                }
            }
        }
        Ok(())
    }
}

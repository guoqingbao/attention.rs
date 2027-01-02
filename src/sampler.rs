use candle_core::{Result, Tensor};
#[cfg(feature = "cuda")]
use kernels::ffi;
#[cfg(feature = "cuda")]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "cuda")]
use candle_core::cuda_backend::{
    cudarc::driver::{CudaSlice, DevicePtr, DeviceSlice},
    DeviceId, WrapErr,
};

#[cfg(feature = "cuda")]
struct SamplingWorkspace {
    device: DeviceId,
    partials: CudaSlice<u64>,
    tokens: CudaSlice<u32>,
}

#[cfg(feature = "cuda")]
pub struct Sampler {
    token_pos: AtomicU64,
    workspace: parking_lot::Mutex<Option<SamplingWorkspace>>,
}

#[cfg(feature = "cuda")]
impl Sampler {
    pub fn new() -> Self {
        Self {
            token_pos: AtomicU64::new(0),
            workspace: parking_lot::Mutex::new(None),
        }
    }

    /// Sample all vocabulary entries with independent Philox draws per row.
    /// A negative infinity masks a token. Every row must have a finite candidate.
    pub fn sample_full_cuda(
        &self,
        logits: &Tensor,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>> {
        use candle_core::cuda_backend::CudaStorageSlice;
        let (batch, vocab) = logits.dims2()?;
        if !temperature.is_finite() || temperature <= 0. {
            candle_core::bail!("Full sampling needs a positive finite temperature");
        }
        if batch == 0 {
            return Ok(Vec::new());
        }
        if batch > 65535 || !(1..=i32::MAX as usize).contains(&vocab) {
            candle_core::bail!("Invalid sampling shape [{batch}, {vocab}]");
        }
        let dev = logits.device().as_cuda_device()?;
        dev.bind_to_thread().w()?;
        let logits = logits.contiguous()?;
        let (storage, layout) = logits.storage_and_layout();
        let candle_core::Storage::Cuda(storage) = &*storage else {
            candle_core::bail!("Sampler expects CUDA logits")
        };
        let offset = layout.start_offset();
        let (input, dtype) = match &storage.slice {
            CudaStorageSlice::F32(x) => (*x.slice(offset..).device_ptr(), 0),
            CudaStorageSlice::F16(x) => (*x.slice(offset..).device_ptr(), 1),
            CudaStorageSlice::BF16(x) => (*x.slice(offset..).device_ptr(), 2),
            _ => candle_core::bail!("Expected F32, F16 or BF16 logits"),
        };
        // Each tile consumes 256 x 4 logits. Oversized rows loop over tiles.
        // Two u64s store a partial score and ID including alignment padding.
        let parts = vocab.div_ceil(1024).min(128);
        let words = batch * parts * 2;
        let mut workspace = self.workspace.lock();
        if workspace.as_ref().is_none_or(|w| {
            w.device != dev.id() || w.partials.len() < words || w.tokens.len() < batch
        }) {
            *workspace = Some(SamplingWorkspace {
                device: dev.id(),
                partials: unsafe { dev.alloc(words) }.w()?,
                tokens: unsafe { dev.alloc(batch) }.w()?,
            });
        }
        let buffers = workspace.as_ref().unwrap();
        let step = self.token_pos.fetch_add(1, Ordering::Relaxed);
        // Hold the storage and workspace through the synchronous token copy.
        let rc = unsafe {
            ffi::sampling_full(
                input as *const _,
                dtype,
                *buffers.partials.device_ptr() as *mut _,
                *buffers.tokens.device_ptr() as *mut _,
                batch as i32,
                vocab as i32,
                parts as i32,
                temperature,
                seed,
                step,
                *dev.cu_stream() as i64,
            )
        };
        if rc != 0 {
            candle_core::bail!("Full sampling CUDA error: {rc}");
        }
        let ids = dev.dtoh_sync_copy(&buffers.tokens.slice(..batch)).w()?;
        if let Some(row) = ids.iter().position(|&id| id as usize >= vocab) {
            candle_core::bail!("Invalid or fully masked logits in sampling row {row}");
        }
        Ok(ids)
    }

    pub fn sample_cuda(
        &self,
        logits: &Tensor,
        k: usize,
        p: f32,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>> {
        if k == 0 && p == 1.0 {
            if temperature == 0. {
                return greedy_argmax(logits);
            }
            return self.sample_full_cuda(logits, temperature, seed);
        }
        let token_pos = self.token_pos.fetch_add(1, Ordering::Relaxed);
        use candle_core::cuda_backend::CudaStorageSlice;
        use candle_core::DType;

        let (b, v) = logits.dims2()?;
        let dev = logits.device().as_cuda_device()?;
        let dtype = logits.dtype();

        // 1. Ensure logits are contiguous and on GPU
        let logits = if !logits.is_contiguous() {
            logits.contiguous()?
        } else {
            logits.clone()
        };

        let storage = logits.storage_and_layout().0;
        let cuda_storage = match &*storage {
            candle_core::Storage::Cuda(s) => s,
            _ => candle_core::bail!("Sampler expects CUDA tensor"),
        };

        // 2. Alloc output buffer
        let out_tokens = unsafe { dev.alloc::<i32>(b) }.w()?;
        let out_ptr = out_tokens.device_ptr();
        let stream = *dev.cu_stream() as i64;
        let out_ptr = *out_ptr as *mut core::ffi::c_void;

        // 3. Get pointer and call appropriate FFI based on dtype
        match dtype {
            DType::F32 => {
                let logits_ptr = match &cuda_storage.slice {
                    CudaStorageSlice::F32(inp) => {
                        *inp.slice(logits.layout().start_offset()..).device_ptr() as *const f32
                    }
                    _ => candle_core::bail!("Dtype mismatch: expected F32 storage"),
                };
                unsafe {
                    ffi::sampling_f32(
                        logits_ptr,
                        out_ptr as *mut i32,
                        b as i32,
                        v as i32,
                        k as i32,
                        temperature,
                        p,
                        seed,
                        token_pos,
                        stream,
                    );
                }
            }
            DType::F16 => {
                let logits_ptr = match &cuda_storage.slice {
                    CudaStorageSlice::F16(inp) => {
                        *inp.slice(logits.layout().start_offset()..).device_ptr()
                            as *const core::ffi::c_void
                    }
                    _ => candle_core::bail!("Dtype mismatch: expected F16 storage"),
                };
                unsafe {
                    ffi::sampling_f16(
                        logits_ptr,
                        out_ptr as *mut i32,
                        b as i32,
                        v as i32,
                        k as i32,
                        temperature,
                        p,
                        seed,
                        token_pos,
                        stream,
                    );
                }
            }
            DType::BF16 => {
                let logits_ptr = match &cuda_storage.slice {
                    CudaStorageSlice::BF16(inp) => {
                        *inp.slice(logits.layout().start_offset()..).device_ptr()
                            as *const core::ffi::c_void
                    }
                    _ => candle_core::bail!("Dtype mismatch: expected BF16 storage"),
                };
                unsafe {
                    ffi::sampling_bf16(
                        logits_ptr,
                        out_ptr as *mut i32,
                        b as i32,
                        v as i32,
                        k as i32,
                        temperature,
                        p,
                        seed,
                        token_pos,
                        stream,
                    );
                }
            }
            _ => candle_core::bail!(
                "Sampler only supports F32, F16, and BF16 dtypes, got {:?}",
                dtype
            ),
        }

        // 4. Copy back to host
        let mut host_out = vec![0i32; b];
        dev.dtoh_sync_copy_into(&out_tokens, &mut host_out).w()?;

        Ok(host_out.into_iter().map(|x| x as u32).collect())
    }
}

/// Sample selected rows of a Metal logits matrix. Each draw supplies its
/// (source row, temperature, independent seed). Results follow draw order.
/// Reusing a seed replays the same noise, regardless of batch layout.
#[cfg(feature = "metal")]
pub fn sample_full_metal(logits: &Tensor, draws: &[(usize, f32, u64)]) -> Result<Vec<u32>> {
    use candle_core::{backend::BackendStorage, DType, Storage};
    let (batch, vocab) = logits.dims2()?;
    if !logits.device().is_metal()
        || !matches!(logits.dtype(), DType::F32 | DType::F16 | DType::BF16)
    {
        candle_core::bail!("Expected F32, F16 or BF16 Metal logits");
    }
    if draws.is_empty() {
        return Ok(Vec::new());
    }
    if vocab == 0 || vocab > i32::MAX as usize || logits.elem_count() > u32::MAX as usize {
        candle_core::bail!("Invalid sampling shape [{batch}, {vocab}]");
    }
    let mut rows = Vec::with_capacity(draws.len());
    for &(row, temperature, seed) in draws {
        if row >= batch || !temperature.is_finite() || temperature <= 0. {
            candle_core::bail!("Invalid sampling row {row} or temperature {temperature}");
        }
        rows.push([
            row as u32,
            temperature.to_bits(),
            seed as u32,
            (seed >> 32) as u32,
        ]);
    }
    let logits = logits.to_dtype(DType::F32)?.contiguous()?;
    let tokens = Tensor::zeros(rows.len(), DType::U32, logits.device())?;
    {
        let (input, layout) = logits.storage_and_layout();
        let (output, _) = tokens.storage_and_layout();
        let (Storage::Metal(input), Storage::Metal(output)) = (&*input, &*output) else {
            candle_core::bail!("Expected Metal buffers");
        };
        let dev = input.device();
        let words = metal_kernels::sample_full_scratch_words(rows.len(), vocab);
        let scratch = dev.new_buffer(words, DType::U32, "sample_full")?;
        let encoder = dev.command_encoder()?;
        metal_kernels::call_sample_full(
            dev.device(),
            encoder.as_ref(),
            (input.buffer(), layout.start_offset() * size_of::<f32>()),
            &scratch,
            output.buffer(),
            &rows,
            vocab as u32,
        )
        .map_err(candle_core::Error::wrap)?;
    }
    let ids = tokens.to_vec1::<u32>()?;
    if let Some(i) = ids.iter().position(|&id| id as usize >= vocab) {
        candle_core::bail!(
            "Invalid or fully masked logits in sampling row {}",
            draws[i].0
        );
    }
    Ok(ids)
}

/// Multi-block greedy sampling for small batches with large vocabularies.
/// Use the original reduction on unsupported layouts or devices.
#[cfg(feature = "cuda")]
pub fn greedy_argmax(logits: &Tensor) -> Result<Vec<u32>> {
    use candle_core::cuda_backend::{cudarc::driver::DevicePtr, WrapErr};
    use candle_core::{DType, Storage};
    let (batch, vocab) = logits.dims2()?;
    if !logits.device().is_cuda()
        || logits.dtype() != DType::F32
        || !logits.is_contiguous()
        || !(1..=8).contains(&batch)
        || !(32768..=i32::MAX as usize / 2).contains(&vocab)
    {
        return logits.argmax(1)?.to_vec1::<u32>();
    }
    let dev = logits.device().as_cuda_device()?;
    let (storage, layout) = logits.storage_and_layout();
    let Storage::Cuda(s) = &*storage else {
        candle_core::bail!("expected CUDA logits")
    };
    let input = s.as_cuda_slice::<f32>()?.slice(layout.start_offset()..);
    // 32 partitions of 1024 (score, index) pairs per row.
    let partials = unsafe { dev.alloc::<u64>(batch * 32 * 1024) }.w()?;
    let tokens = unsafe { dev.alloc::<u32>(batch) }.w()?;
    let rc = unsafe {
        ffi::greedy_argmax_f32(
            *input.device_ptr() as *const f32,
            *partials.device_ptr() as *mut core::ffi::c_void,
            *tokens.device_ptr() as *mut u32,
            batch as i32,
            vocab as i32,
            *dev.cu_stream() as i64,
        )
    };
    if rc != 0 {
        candle_core::bail!("greedy argmax CUDA error: {rc}");
    }
    dev.dtoh_sync_copy(&tokens).w()
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn greedy_reduction_matches_candle_ties_and_slices() -> Result<()> {
    let dev = candle_core::Device::new_cuda(0)?;
    for n in [32768, 131073, 248320] {
        let mut scores = vec![f32::NEG_INFINITY; 5 * n];
        scores[n + 1] = 4.;
        scores[n + 1026] = 4.;
        scores[2 * n - 1] = 4.;
        scores[3 * n - 1] = 1.;
        scores[3 * n] = f32::NAN;
        scores[4 * n - 1] = 4.;
        let x = Tensor::from_vec(scores, (5, n), &dev)?.narrow(0, 1, 4)?;
        assert_eq!(greedy_argmax(&x)?, x.argmax(1)?.to_vec1::<u32>()?);
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod full_sampling_tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn full_sampling_matches_probabilities_and_replays_seeds() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let rows = 16384;
        let logits = Tensor::from_slice(
            &[0f32, 2f32.ln(), 4f32.ln(), f32::NEG_INFINITY],
            (1, 4),
            &dev,
        )?
        .repeat((rows, 1))?;
        let sampler = Sampler::new();
        let replay = Sampler::new();
        for (temp, weights) in [(1., [1., 2., 4.]), (0.5, [1., 4., 16.])] {
            let ids = sampler.sample_full_cuda(&logits, temp, 42)?;
            assert_eq!(ids, replay.sample_cuda(&logits, 0, 1., temp, 42)?);
            let mut counts = [0; 3];
            for id in ids {
                counts[id as usize] += 1;
            }
            for (count, weight) in counts.into_iter().zip(weights) {
                let expected = weight / weights.iter().sum::<f64>();
                assert!((count as f64 / rows as f64 - expected).abs() < 0.02);
            }
        }
        let next = sampler.sample_full_cuda(&logits, 1., 42)?;
        assert_ne!(next, Sampler::new().sample_full_cuda(&logits, 1., 42)?);
        assert_ne!(next, replay.sample_full_cuda(&logits, 1., 43)?);
        Ok(())
    }

    #[test]
    fn full_sampling_handles_offsets_strides_and_long_rows() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let sampler = Sampler::new();
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for (batch, vocab) in [(1, 1), (6, 129280), (3, 151937), (1, 1025)] {
                let mut scores = vec![f32::NEG_INFINITY; (batch + 1) * vocab];
                let expected: Vec<u32> = (0..batch)
                    .map(|row| {
                        let id = vocab - 1 - row * 257;
                        scores[(row + 1) * vocab + id] = 0.;
                        id as u32
                    })
                    .collect();
                let view = Tensor::from_vec(scores, (batch + 1, vocab), &dev)?
                    .to_dtype(dtype)?
                    .narrow(0, 1, batch)?;
                let strided = view.t()?.contiguous()?.t()?;
                for logits in [&view, &strided] {
                    assert_eq!(sampler.sample_full_cuda(logits, 1., 123)?, expected);
                }
            }
        }
        // With equal scores across many tiles, the tail beyond top-256 must
        // remain available. This also exercises the final, partial tile.
        let flat = Tensor::zeros((128, 4097), DType::F32, &dev)?;
        let ids = sampler.sample_full_cuda(&flat, 1., 123)?;
        assert!(ids.iter().any(|&id| id >= 3072));
        assert!(ids.iter().any(|&id| id < 1024));
        Ok(())
    }

    #[test]
    fn full_sampling_rejects_invalid_rows_and_temperatures() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let sampler = Sampler::new();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let other = if bad == f32::NEG_INFINITY { bad } else { 0. };
            let logits = Tensor::from_slice(&[1., 0., other, bad], (2, 2), &dev)?;
            assert!(sampler.sample_full_cuda(&logits, 1., 0).is_err());
        }
        let valid = Tensor::zeros((1, 1), DType::F32, &dev)?;
        for temp in [0., -1., f32::INFINITY, f32::NAN] {
            assert!(sampler.sample_full_cuda(&valid, temp, 0).is_err());
        }
        assert_eq!(sampler.sample_full_cuda(&valid, 1., 0)?, [0]);
        Ok(())
    }
}

#[cfg(all(test, feature = "metal"))]
mod metal_tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn full_metal_distribution_and_replay() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let logits = Tensor::from_slice(
            &[0f32, 2f32.ln(), 4f32.ln(), f32::NEG_INFINITY],
            (1, 4),
            &dev,
        )?;
        let n = 16384;
        for (temperature, weights) in [(1., [1., 2., 4.]), (0.5, [1., 4., 16.])] {
            let draws: Vec<_> = (0..n).map(|seed| (0, temperature, seed << 32)).collect();
            let ids = sample_full_metal(&logits, &draws)?;
            assert_eq!(
                &ids[120..140],
                sample_full_metal(&logits, &draws[120..140])?
            );
            let mut counts = [0; 3];
            for id in ids {
                counts[id as usize] += 1;
            }
            for (count, weight) in counts.into_iter().zip(weights) {
                let expected = weight / weights.iter().sum::<f64>();
                assert!((count as f64 / n as f64 - expected).abs() < 0.02);
            }
        }
        // Large equal logits must still sample both tokens at low temperature.
        let ties = Tensor::full(1e6f32, (1, 2), &dev)?;
        let draws: Vec<_> = (0..1024).map(|seed| (0, 1e-6, seed)).collect();
        let sum: u32 = sample_full_metal(&ties, &draws)?.iter().sum();
        assert!((440..585).contains(&sum));
        Ok(())
    }

    #[test]
    fn full_metal_views_masks_and_tails() -> Result<()> {
        let dev = Device::new_metal(0)?;
        for vocab in [1, 129, 151937, 248320] {
            let mut data = vec![f32::NEG_INFINITY; vocab * 3];
            data[vocab] = 0.;
            data[3 * vocab - 1] = 0.;
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let view = Tensor::from_slice(&data, (3, vocab), &dev)?
                    .to_dtype(dtype)?
                    .narrow(0, 1, 2)?;
                for input in [view.clone(), view.t()?.contiguous()?.t()?] {
                    assert_eq!(
                        sample_full_metal(&input, &[(1, 0.8, 3), (0, 1., 4)])?,
                        [vocab as u32 - 1, 0]
                    );
                }
            }
        }
        let flat = Tensor::zeros((1, 4097), DType::F32, &dev)?;
        let draws: Vec<_> = (0..512).map(|seed| (0, 1., seed)).collect();
        let ids = sample_full_metal(&flat, &draws)?;
        assert!(ids.iter().any(|&id| id >= 3072));
        assert!(ids.iter().any(|&id| id < 1024));
        Ok(())
    }

    #[test]
    fn full_metal_invalid_inputs() -> Result<()> {
        let dev = Device::new_metal(0)?;
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut data = vec![0f32; 258];
            if bad == f32::NEG_INFINITY {
                data[129..].fill(bad);
            }
            data[257] = bad;
            let logits = Tensor::from_vec(data, (2, 129), &dev)?;
            assert!(sample_full_metal(&logits, &[(0, 1., 1), (1, 1., 2)]).is_err());
            assert!(sample_full_metal(&logits, &[(0, 1., 1)]).is_ok());
        }
        let logits = Tensor::zeros((1, 1), DType::F32, &dev)?;
        for temp in [0., -1., f32::INFINITY, f32::NAN] {
            assert!(sample_full_metal(&logits, &[(0, temp, 42)]).is_err());
        }
        assert!(sample_full_metal(&logits, &[(1, 1., 42)]).is_err());
        Ok(())
    }
}

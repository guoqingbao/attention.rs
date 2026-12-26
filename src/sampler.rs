use candle_core::{Result, Tensor};
#[cfg(feature = "cuda")]
use kernels::ffi;
#[cfg(feature = "metal")]
use metal;
use std::sync::atomic::{AtomicU64, Ordering};

pub struct Sampler {
    /// Internal token position counter, auto-incremented on each sample call.
    /// Wraps to 0 when approaching u32::MAX to avoid overflow.
    token_pos: AtomicU64,
}

impl Sampler {
    pub fn new() -> Self {
        Self {
            token_pos: AtomicU64::new(0),
        }
    }

    /// Increment token_pos and wrap to 0 if it reaches u32::MAX
    fn next_token_pos(&self) -> u64 {
        let current = self.token_pos.fetch_add(1, Ordering::Relaxed);
        // Wrap around when approaching u32::MAX
        if current >= u32::MAX as u64 {
            self.token_pos.store(0, Ordering::Relaxed);
            0
        } else {
            current
        }
    }

    /// Samples one token per row of `logits` (`[B, vocab]`) and copies the
    /// ids to the host, blocking until the GPU has produced them.
    #[cfg(feature = "cuda")]
    pub fn sample_cuda(
        &self,
        logits: &Tensor,
        k: usize,
        p: f32,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>> {
        use candle_core::cuda_backend::WrapErr;
        let (out_tokens, dev, b) = self.launch_cuda(logits, k, p, temperature, seed)?;
        let mut host_out = vec![0u32; b];
        dev.dtoh_sync_copy_into(&out_tokens, &mut host_out).w()?;
        Ok(host_out)
    }

    /// [`Self::sample_cuda`] without the readback: returns the sampled ids
    /// as a `[B]` U32 tensor still on the device, so a caller sampling
    /// several independent groups (one per sequence, each with its own seed
    /// and counter) can launch them all and read every id back in one
    /// transfer. Same kernels, seed and token position as `sample_cuda`, so
    /// the ids are identical.
    #[cfg(feature = "cuda")]
    pub fn sample_cuda_async(
        &self,
        logits: &Tensor,
        k: usize,
        p: f32,
        temperature: f32,
        seed: u64,
    ) -> Result<Tensor> {
        let (out_tokens, dev, b) = self.launch_cuda(logits, k, p, temperature, seed)?;
        let storage = candle_core::CudaStorage::wrap_cuda_slice(out_tokens, dev);
        Tensor::from_storage(candle_core::Storage::Cuda(storage), b)
    }

    #[cfg(feature = "cuda")]
    fn launch_cuda(
        &self,
        logits: &Tensor,
        k: usize,
        p: f32,
        temperature: f32,
        seed: u64,
    ) -> Result<(
        candle_core::cuda_backend::cudarc::driver::CudaSlice<u32>,
        candle_core::CudaDevice,
        usize,
    )> {
        let token_pos = self.next_token_pos();
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        use candle_core::cuda_backend::CudaStorageSlice;
        use candle_core::cuda_backend::WrapErr;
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
        // The kernels write non-negative i32 ids; u32 storage holds the same bits
        // and is a dtype candle tensors support.
        let out_tokens = unsafe { dev.alloc::<u32>(b) }.w()?;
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

        Ok((out_tokens, dev.clone(), b))
    }

    #[cfg(feature = "metal")]
    pub fn sample(&self, _: &Tensor, _: usize, _: f32, _: f32, _: u64) -> Result<Vec<u32>> {
        candle_core::bail!("Sampler requires CUDA or Metal device")
    }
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

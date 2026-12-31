//! Optional second layout for small-batch GGUF verification on Ampere and later.
//! The original matrix is still used for single-token decode and large prefill.
use crate::kernels::ffi;
use candle_core::{
    cuda_backend::{cudarc::driver::DevicePtr, WrapErr},
    quantized::{GgmlDType, QTensor},
    CudaStorage, DType, Result, Storage, Tensor,
};

#[derive(Clone, Debug)]
pub struct VerifyTiles {
    tiles: Tensor,
    n: usize,
    k: usize,
    iq: i32,
}

impl VerifyTiles {
    pub fn new(w: &QTensor) -> Result<Option<Self>> {
        if !w.device().is_cuda() {
            return Ok(None);
        }
        let (iq, stride, scratch_bytes) = match w.dtype() {
            GgmlDType::IQ3_S => (1i32, 320, 144),
            GgmlDType::Q4K => (0i32, 384, 0),
            GgmlDType::IQ3_XXS => (2, 320, 128 + 512),
            GgmlDType::IQ2_S => (3, 384, 128 + 512),
            _ => return Ok(None),
        };
        let (n, k) = w.shape().dims2()?;
        let device = w.device();
        let dev = device.as_cuda_device()?;
        if n == 0
            || k == 0
            || n % 16 != 0
            || k % 256 != 0
            || n.saturating_mul(k / 32) > i32::MAX as usize
            || n.max(k) > i32::MAX as usize / 16
            || crate::cuda_utils::sm_version(dev).unwrap_or(0) < 80
        {
            return Ok(None);
        }
        let groups = k / 32;
        let blocks = n * groups / 8;
        let len = n / 16 * groups * stride;
        // SAFETY: one thread per output row and group, with 16 rows per tile.
        // Packing and all consumers run on the same device stream.
        let tmp = unsafe { dev.alloc::<u8>((blocks * scratch_bytes).max(1)) }.w()?;
        let dst = unsafe { dev.alloc::<u8>(len) }.w()?;
        let status = unsafe {
            ffi::gguf_verify_pack(
                w.device_ptr()? as *const _,
                *dst.device_ptr() as *mut _,
                *tmp.device_ptr() as *mut _,
                n as i32,
                groups as i32,
                iq,
                *dev.cu_stream() as i64,
            )
        };
        if status != 0 {
            candle_core::bail!("GGUF verification packing failed with CUDA error {status}");
        }
        let storage = CudaStorage::wrap_cuda_slice(dst, dev.clone());
        let tiles = Tensor::from_storage(Storage::Cuda(storage), len)?;
        Ok(Some(Self { tiles, n, k, iq }))
    }

    pub fn try_forward(&self, x: &Tensor) -> Result<Option<Tensor>> {
        let (n, k, iq) = (self.n, self.k, self.iq);
        let m = x.elem_count() / k;
        if m <= 1
            || m > 16
            || (iq == 0 && m <= 4)
            || x.dim(candle_core::D::Minus1)? != k
            || !x.device().same_device(self.tiles.device())
        {
            return Ok(None);
        }
        let x = x.to_dtype(DType::F32)?.contiguous()?;
        let dev = x.device().as_cuda_device()?;
        let (xs, l) = x.storage_and_layout();
        let (ws, _) = self.tiles.storage_and_layout();
        let (Storage::Cuda(xs), Storage::Cuda(ws)) = (&*xs, &*ws) else {
            candle_core::bail!("expected CUDA tensors")
        };
        let src = xs
            .as_cuda_slice::<f32>()?
            .slice(l.start_offset()..l.start_offset() + m * k);
        let weights = ws.as_cuda_slice::<u8>()?;
        let groups = k / 32;
        // Each 32-column group has 16 padded rows of int8 and two f32 vectors.
        // The kernel writes only the m valid rows of each 16-column output tile.
        let buf = unsafe { dev.alloc::<u8>(groups * 640) }.w()?;
        let out = unsafe { dev.alloc::<f32>(m * n) }.w()?;
        let status = unsafe {
            ffi::gguf_verify_forward(
                *src.device_ptr() as *const _,
                *weights.device_ptr() as *const _,
                *buf.device_ptr() as *mut _,
                *out.device_ptr() as *mut _,
                m as i32,
                n as i32,
                groups as i32,
                iq,
                *dev.cu_stream() as i64,
            )
        };
        if status != 0 {
            candle_core::bail!("GGUF verification failed with CUDA error {status}");
        }
        let mut shape = x.dims().to_vec();
        *shape.last_mut().unwrap() = n;
        Ok(Some(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            shape,
        )?))
    }
}

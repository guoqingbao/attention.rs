//! CUDA dense matmul for GGUF weights. Small batches use packed Q8_1 dot
//! products. Large prompts can unpack one matrix at a time for tensor cores.
use candle_core::quantized::{GgmlDType, QTensor};
#[cfg(feature = "cuda")]
use candle_core::DType;
use candle_core::{Result, Tensor};

/// IQ GGUF dtypes (kept packed and run through the native `vec_dot` kernel).
///
/// Plain K-quants (Q8_0, Q2K, Q3K, Q4K, Q5K, Q6K) are intentionally excluded:
/// they are handled either by the dedicated small-M kernel or by Candle.
pub fn is_iq_gguf_dtype(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::IQ2_XXS
            | GgmlDType::IQ2_XS
            | GgmlDType::IQ3_XXS
            | GgmlDType::IQ1_S
            | GgmlDType::IQ4_NL
            | GgmlDType::IQ3_S
            | GgmlDType::IQ2_S
            | GgmlDType::IQ4_XS
            | GgmlDType::IQ1_M
    )
}

/// Dtypes handled by the dedicated small-M kernel (`gguf_gemm_multi`).
/// Q2K/Q3K are not implemented there yet; they stay on Candle for decode.
pub fn has_small_m_gguf_kernel(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::Q8_0 | GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K
    )
}

/// GGUF dtypes routed to [`gguf_matmul`] instead of Candle `QMatMul` for
/// decode-sized batches.
pub fn is_native_gguf_dtype(dtype: GgmlDType) -> bool {
    dtype.is_extended_gguf() || has_small_m_gguf_kernel(dtype) || is_iq_gguf_dtype(dtype)
}

#[cfg(feature = "cuda")]
fn gguf_dtype_code(dtype: GgmlDType) -> Result<i32> {
    Ok(match dtype {
        GgmlDType::Q8_0 => 0,
        GgmlDType::Q4K => 1,
        GgmlDType::Q2K => 2,
        GgmlDType::Q3K => 3,
        GgmlDType::Q5K => 4,
        GgmlDType::Q6K => 5,
        GgmlDType::IQ2_XXS => 6,
        GgmlDType::IQ2_XS => 7,
        GgmlDType::IQ3_XXS => 8,
        GgmlDType::IQ4_XS => 9,
        GgmlDType::IQ1_S => 10,
        GgmlDType::IQ4_NL => 11,
        GgmlDType::IQ3_S => 12,
        GgmlDType::IQ2_S => 13,
        GgmlDType::IQ1_M => 14,
        dtype => candle_core::bail!("unsupported native GGUF dtype {dtype:?}"),
    })
}

/// F32 activations `[..., K]` × packed IQ weight `[N, K]` → F32 `[..., N]`.
///
/// Activations must be F32. The kernel quantizes them to Q8_1 internally.
pub fn gguf_iq_matmul(input: &Tensor, weight: &QTensor) -> Result<Tensor> {
    if !is_iq_gguf_dtype(weight.dtype()) {
        candle_core::bail!(
            "gguf_iq_matmul only supports IQ GGUF dtypes, got {:?}",
            weight.dtype()
        );
    }
    gguf_matmul(input, weight)
}

/// GGUF formats with a vectorized half-precision unpacker for large batches.
pub fn has_gguf_prefill(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::IQ1_S
            | GgmlDType::IQ2_XXS
            | GgmlDType::IQ2_XS
            | GgmlDType::IQ1_M
            | GgmlDType::IQ3_S
            | GgmlDType::IQ2_S
            | GgmlDType::IQ3_XXS
            | GgmlDType::Q4K
            | GgmlDType::Q5K
    )
}

/// F32 activations `[..., K]` × packed GGUF weight `[N, K]` → F32 `[..., N]`.
///
/// Uses packed dot products with Q8_1 activations. For up to 32 rows on
/// CUDA, the small-M formats also accept contiguous BF16 activations and
/// widen to FP32 inside the quantizer.
pub fn gguf_matmul(input: &Tensor, weight: &QTensor) -> Result<Tensor> {
    gguf_matmul_impl(input, weight, false)
}

/// Unpack one matrix at a time for tensor cores with FP32 accumulation.
/// Use the packed path for short prompts and formats without an unpacker.
pub fn gguf_prefill(input: &Tensor, weight: &QTensor) -> Result<Tensor> {
    gguf_matmul_impl(input, weight, true)
}

fn gguf_matmul_impl(input: &Tensor, weight: &QTensor, prefill: bool) -> Result<Tensor> {
    if !is_native_gguf_dtype(weight.dtype()) {
        candle_core::bail!(
            "gguf_matmul only supports native GGUF dtypes, got {:?}",
            weight.dtype()
        );
    }
    #[cfg(feature = "cuda")]
    {
        let direct = !prefill
            && input.dtype() == DType::BF16
            && has_small_m_gguf_kernel(weight.dtype())
            && input.elem_count() <= 32 * input.dim(candle_core::D::Minus1)?;
        if (!direct && input.dtype() != DType::F32) || !input.device().same_device(&weight.device())
        {
            candle_core::bail!("GGUF matmul needs FP32 or supported small-batch BF16 activations on the weight device");
        }
        if weight.dtype().is_extended_gguf() {
            return extended_cuda(input, weight, None);
        }
        let (size_n, size_k) = weight.shape().dims2()?;
        let op = GgufIqMatMul {
            weight_ptr: weight.device_ptr()? as u64,
            size_n,
            size_k,
            dtype: gguf_dtype_code(weight.dtype())?,
        };
        if size_k == 0 || size_n == 0 || input.elem_count() == 0 {
            candle_core::bail!("empty GGUF matmul");
        }
        if prefill && has_gguf_prefill(weight.dtype()) && input.elem_count() / size_k > 32 {
            input.to_dtype(DType::F16)?.apply_op1_no_bwd(&op)
        } else {
            input.apply_op1_no_bwd(&op)
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = prefill;
        if weight.dtype().is_extended_gguf() {
            return crate::metal_mm8::try_gguf_projection(input, weight)?
                .ok_or_else(|| candle_core::Error::Msg("unsupported packed projection".into()));
        }
        candle_core::bail!("gguf_iq_matmul is only implemented on CUDA")
    }
}

#[cfg(feature = "cuda")]
struct GgufIqMatMul {
    weight_ptr: u64,
    size_n: usize,
    size_k: usize,
    dtype: i32,
}

#[cfg(feature = "cuda")]
impl GgufIqMatMul {
    // Keep only one expanded matrix alive for the duration of its GEMM.
    // Accumulating directly into F32 avoids a separate half-to-float pass.
    fn prefill(
        &self,
        x: &candle_core::CudaStorage,
        layout: &candle_core::Layout,
        m: usize,
        shape: candle_core::Shape,
    ) -> Result<(candle_core::CudaStorage, candle_core::Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::{
            cudarc::{
                cublas::{self, sys, CudaBlas},
                driver::DevicePtr,
            },
            WrapErr,
        };
        use std::cell::RefCell;
        let dev = x.device();
        let (n, k) = (self.size_n, self.size_k);
        let src = x.as_cuda_slice::<half::f16>()?;
        let src = src.slice(layout.start_offset()..layout.start_offset() + m * k);
        let w = unsafe { dev.alloc::<half::f16>(n * k) }.w()?;
        let out = unsafe { dev.alloc::<f32>(m * n) }.w()?;
        let status = unsafe {
            crate::kernels::ffi::gguf_unpack_f16_cuda(
                self.weight_ptr as *const _,
                *w.device_ptr() as *mut _,
                n * k,
                self.dtype,
                *dev.cu_stream() as i64,
            )
        };
        if status != 0 {
            candle_core::bail!("GGUF prefill unpack failed with CUDA error {status}");
        }
        thread_local! {
            static BLAS: RefCell<Option<(candle_core::cuda_backend::DeviceId, CudaBlas)>> = const {RefCell::new(None)};
        }
        BLAS.with(|slot| -> Result<()> {
            let mut slot = slot.borrow_mut();
            if slot.as_ref().map(|v| v.0) != Some(dev.id()) {
                *slot = Some((dev.id(), CudaBlas::new(dev.cuda_device()).w()?));
            }
            let blas = &slot.as_ref().unwrap().1;
            unsafe {
                cublas::result::gemm_ex(
                    *blas.handle(),
                    sys::cublasOperation_t::CUBLAS_OP_T,
                    sys::cublasOperation_t::CUBLAS_OP_N,
                    n as i32,
                    m as i32,
                    k as i32,
                    &1f32 as *const f32 as *const _,
                    *w.device_ptr() as *const _,
                    sys::cudaDataType_t::CUDA_R_16F,
                    k as i32,
                    *src.device_ptr() as *const _,
                    sys::cudaDataType_t::CUDA_R_16F,
                    k as i32,
                    &0f32 as *const f32 as *const _,
                    *out.device_ptr() as *mut _,
                    sys::cudaDataType_t::CUDA_R_32F,
                    n as i32,
                    sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
            }
            .w()
        })?;
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()),
            shape,
        ))
    }

    fn launch(
        &self,
        x: &candle_core::CudaStorage,
        x_l: &candle_core::Layout,
    ) -> Result<(candle_core::CudaStorage, candle_core::Shape)> {
        use crate::kernels::ffi::gguf_gemm;
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        use candle_core::cuda_backend::WrapErr;
        use candle_core::CudaStorage;

        if !x_l.is_contiguous() {
            candle_core::bail!("gguf_iq_matmul requires contiguous activations: {x_l:?}");
        }
        let x_dims = x_l.shape().dims();
        let Some(&size_k) = x_dims.last() else {
            candle_core::bail!("gguf_iq_matmul requires a rank-2-or-higher input");
        };
        if size_k != self.size_k {
            candle_core::bail!(
                "gguf_iq_matmul input/weight mismatch: input K={}, weight K={}",
                size_k,
                self.size_k
            );
        }
        let size_m = x_l.shape().elem_count() / size_k;
        let mut output_dims = x_dims.to_vec();
        *output_dims.last_mut().unwrap() = self.size_n;
        let output_shape = candle_core::Shape::from(output_dims);

        if x.dtype() == DType::F16 {
            return self.prefill(x, x_l, size_m, output_shape);
        }
        let range = x_l.start_offset()..x_l.start_offset() + x_l.shape().elem_count();
        let bf16 = x.dtype() == DType::BF16;
        let input_ptr = if bf16 {
            *x.as_cuda_slice::<half::bf16>()?.slice(range).device_ptr()
        } else {
            *x.as_cuda_slice::<f32>()?.slice(range).device_ptr()
        };
        let dev = x.device().clone();
        let output = unsafe { dev.alloc::<f32>(output_shape.elem_count()) }.w()?;
        let stream = *dev.cu_stream() as i64;
        let weight_ptr = self.weight_ptr as *const std::ffi::c_void;
        let output_ptr = *output.device_ptr() as *mut f32;

        unsafe {
            // Decode-sized batches use the multi-token kernel that unpacks each
            // weight subblock once; larger M keeps the tiled prefill kernel.
            let use_multi = size_m <= 32 && matches!(self.dtype, 0 | 1 | 4 | 5);
            if use_multi {
                crate::kernels::ffi::gguf_gemm_multi(
                    input_ptr as *const _,
                    bf16 as i32,
                    weight_ptr,
                    output_ptr,
                    size_m as i32,
                    self.size_n as i32,
                    size_k as i32,
                    self.dtype,
                    stream,
                );
            } else {
                gguf_gemm(
                    input_ptr as *const f32,
                    weight_ptr,
                    output_ptr,
                    size_m as i32,
                    self.size_n as i32,
                    size_k as i32,
                    self.dtype,
                    stream,
                );
            }
        }
        Ok((CudaStorage::wrap_cuda_slice(output, dev), output_shape))
    }
}

#[cfg(feature = "cuda")]
impl candle_core::CustomOp1 for GgufIqMatMul {
    fn name(&self) -> &'static str {
        "gguf_iq_matmul"
    }

    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
    ) -> Result<(candle_core::CpuStorage, candle_core::Shape)> {
        candle_core::bail!("gguf_iq_matmul is only implemented on CUDA")
    }

    fn cuda_fwd(
        &self,
        x: &candle_core::CudaStorage,
        x_l: &candle_core::Layout,
    ) -> Result<(candle_core::CudaStorage, candle_core::Shape)> {
        self.launch(x, x_l)
    }
}

/// Try dynamic, tensor-wise E4M3 prefill with FP32 accumulation. Both the
/// activations and weights incur FP8 rounding. Returns None when the shape,
/// hardware or cuBLASLt version requires a higher-precision fallback.
#[cfg(feature = "cuda")]
pub fn try_gguf_fp8_prefill(input: &Tensor, weight: &QTensor) -> Result<Option<Tensor>> {
    // IQ1 currently has a half-precision unpacker only.
    if matches!(
        weight.dtype(),
        GgmlDType::IQ1_S | GgmlDType::IQ1_M | GgmlDType::IQ2_XXS | GgmlDType::IQ2_XS
    ) || !has_gguf_prefill(weight.dtype())
        || !input.device().same_device(&weight.device())
    {
        return Ok(None);
    }
    let (size_n, size_k) = weight.shape().dims2()?;
    let op = GgufIqMatMul {
        weight_ptr: weight.device_ptr()? as u64,
        size_n,
        size_k,
        dtype: gguf_dtype_code(weight.dtype())?,
    };
    op.try_fp8(input)
}

#[cfg(feature = "cuda")]
impl GgufIqMatMul {
    fn try_fp8(&self, input: &Tensor) -> Result<Option<Tensor>> {
        use candle_core::cuda_backend::{cudarc::driver::DevicePtr, WrapErr};
        use candle_core::{CudaStorage, Storage};

        let (n, k) = (self.size_n, self.size_k);
        let mut shape = input.dims().to_vec();
        if k == 0
            || k % 256 != 0
            || n == 0
            || n % 16 != 0
            || shape.last() != Some(&k)
            || input.dtype() != DType::F32
        {
            return Ok(None);
        }
        let m = input.elem_count() / k;
        if m < 128 || n.max(m) > i32::MAX as usize / k {
            return Ok(None);
        }
        let dev = input.device().as_cuda_device()?;
        if crate::cuda_utils::sm_version(dev).unwrap_or(0) < 89 {
            return Ok(None);
        }
        let (storage, layout) = input.storage_and_layout();
        let Storage::Cuda(storage) = &*storage else {
            return Ok(None);
        };
        if !layout.is_contiguous() || layout.start_offset() % 4 != 0 {
            return Ok(None);
        }
        let src = storage.as_cuda_slice::<f32>()?;
        let src = src.slice(layout.start_offset()..layout.start_offset() + m * k);
        // Two byte matrices, a 256-byte aligned scale area and the GEMM workspace.
        const WORKSPACE: usize = 32 << 20;
        let scratch = unsafe { dev.alloc::<u8>((n + m) * k + 256 + WORKSPACE) }.w()?;
        let out = unsafe { dev.alloc::<f32>(m * n) }.w()?;
        let status = unsafe {
            crate::kernels::ffi::gguf_prefill_fp8(
                *src.device_ptr() as *const f32,
                self.weight_ptr as *const _,
                *out.device_ptr() as *mut f32,
                m as i32,
                n as i32,
                k as i32,
                self.dtype,
                *scratch.device_ptr() as *mut u8,
                WORKSPACE,
                *dev.cu_stream() as i64,
            )
        };
        match status {
            0 => {
                *shape.last_mut().unwrap() = n;
                let output = CudaStorage::wrap_cuda_slice(out, dev.clone());
                Ok(Some(Tensor::from_storage(Storage::Cuda(output), shape)?))
            }
            1 => Ok(None),
            _ => candle_core::bail!("GGUF FP8 prefill failed"),
        }
    }
}

/// A dense IQ3_S matrix reorganized once on load. This trades 144 bytes
/// per 256 weights (originally 110) for aligned loads without codebook
/// lookups. It owns the tiles, so callers can release the GGUF source.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub struct Iq3Tiles {
    tiles: Tensor,
    n: usize,
    k: usize,
}

#[cfg(feature = "cuda")]
impl Iq3Tiles {
    pub fn new(weight: &QTensor) -> Result<Self> {
        use candle_core::cuda_backend::{cudarc::driver::DevicePtr, WrapErr};
        use candle_core::{CudaStorage, Storage};

        let (n, k) = weight.shape().dims2()?;
        if weight.dtype() != GgmlDType::IQ3_S || n == 0 || k == 0 || k % 256 != 0 {
            candle_core::bail!("expected a nonempty IQ3_S matrix");
        }
        let device = weight.device();
        let dev = device.as_cuda_device()?;
        let blocks = n * (k / 256);
        let dst = unsafe { dev.alloc::<u8>(blocks * 144) }.w()?;
        let status = unsafe {
            crate::kernels::ffi::gguf_pack_iq3_s(
                weight.device_ptr()? as *const _,
                *dst.device_ptr() as *mut _,
                blocks,
                *dev.cu_stream() as i64,
            )
        };
        if status != 0 {
            candle_core::bail!("packing IQ3_S tiles failed with CUDA error {status}");
        }
        let storage = CudaStorage::wrap_cuda_slice(dst, dev.clone());
        let tiles = Tensor::from_storage(Storage::Cuda(storage), (blocks, 144))?;
        Ok(Self { tiles, n, k })
    }

    pub fn forward(&self, input: &Tensor, prefill: bool, fp8: bool) -> Result<Tensor> {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        if !input.device().same_device(self.tiles.device()) || input.elem_count() == 0 {
            candle_core::bail!("expected nonempty activations on the IQ3_S weight device");
        }
        let (storage, _) = self.tiles.storage_and_layout();
        let candle_core::Storage::Cuda(data) = &*storage else {
            candle_core::bail!("IQ3_S tiles require CUDA");
        };
        let op = GgufIqMatMul {
            weight_ptr: *data.as_cuda_slice::<u8>()?.device_ptr(),
            size_n: self.n,
            size_k: self.k,
            dtype: 15, // internal tile layout, never a GGUF file type
        };
        if prefill && input.elem_count() / self.k > 32 {
            if fp8 {
                if let Some(y) = op.try_fp8(input)? {
                    return Ok(y);
                }
            }
            input.to_dtype(DType::F16)?.apply_op1_no_bwd(&op)
        } else {
            input.to_dtype(DType::F32)?.apply_op1_no_bwd(&op)
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn extended_cuda(
    input: &Tensor,
    weight: &QTensor,
    routes: Option<(&Tensor, &Tensor, Option<&Tensor>, usize)>,
) -> Result<Tensor> {
    use candle_core::{
        cuda_backend::{cudarc::driver::DevicePtr, WrapErr},
        CudaStorage, Storage,
    };
    use std::ptr::null;
    let dev = input.device().as_cuda_device()?;
    let (count, n, k) = match weight.shape().dims() {
        &[n, k] if routes.is_none() => (1, n, k),
        &[count, n, k] if routes.is_some() => (count, n, k),
        _ => candle_core::bail!("invalid packed CUDA weight shape"),
    };
    let mut dims = input.dims().to_vec();
    if dims.pop() != Some(k)
        || k == 0
        || k % weight.dtype().block_size() != 0
        || !weight.device().same_device(input.device())
        || count
            .checked_mul(n)
            .and_then(|v| v.checked_mul(k / weight.dtype().block_size()))
            .is_none_or(|v| v > weight.storage_size_in_bytes() / weight.dtype().type_size())
    {
        candle_core::bail!("invalid packed CUDA projection")
    }
    let rows = input.elem_count() / k;
    let x = input.to_dtype(DType::F32)?.contiguous()?;
    let (order, ids, gains, repeat, m) = if let Some((order, ids, gains, topk)) = routes {
        let repeat = if gains.is_some() { 1 } else { topk };
        let m = rows.saturating_mul(repeat);
        if topk == 0
            || m % topk != 0
            || input.rank() != 2
            || [order, ids]
                .into_iter()
                .chain(gains)
                .any(|t| t.elem_count() != m || !t.device().same_device(input.device()))
        {
            candle_core::bail!("invalid GGUF CUDA expert assignments")
        }
        dims = vec![m];
        (
            Some(order.to_dtype(DType::U32)?.contiguous()?),
            Some(ids.to_dtype(DType::U32)?.contiguous()?),
            gains
                .map(|t| t.to_dtype(DType::F32)?.contiguous())
                .transpose()?,
            repeat,
            m,
        )
    } else {
        (None, None, None, 1, rows)
    };
    if [k, n, m, count, repeat]
        .iter()
        .any(|&v| v == 0 || v > i32::MAX as usize)
    {
        candle_core::bail!("invalid GGUF CUDA product dimensions")
    }
    dims.push(n);
    let out = if ids.is_some() {
        dev.alloc_zeros::<f32>(m * n, false).w()?
    } else {
        unsafe { dev.alloc::<f32>(m * n) }.w()?
    };
    // All owning tensors remain live through the launch on the current stream.
    macro_rules! ptr {
        ($tensor:expr,$ty:ty) => {{
            if let Some(t) = $tensor {
                let (storage, layout) = t.storage_and_layout();
                let Storage::Cuda(c) = &*storage else {
                    candle_core::bail!("expected CUDA input")
                };
                *c.as_cuda_slice::<$ty>()?
                    .slice(layout.start_offset()..)
                    .device_ptr() as *const $ty
            } else {
                null()
            }
        }};
    }
    let status = unsafe {
        crate::kernels::ffi::gguf_extended_cuda(
            weight.dtype().to_u32() as i32,
            weight.device_ptr()?,
            ptr!(Some(&x), f32),
            *out.device_ptr() as *mut f32,
            ptr!(order.as_ref(), u32),
            ptr!(ids.as_ref(), u32),
            ptr!(gains.as_ref(), f32),
            k as u32,
            n as u32,
            m as u32,
            count as u32,
            repeat as u32,
            *dev.cu_stream() as i64,
        )
    };
    if status != 0 {
        candle_core::bail!("CUDA packed GGUF product failed ({status})")
    }
    Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        dims,
    )
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn q6_k_decodes_each_signed_byte_independently() -> Result<()> {
    let dev = candle_core::Device::new_cuda(0)?;
    let weights = Tensor::rand(-0.5f32, 0.5, (17, 512), &dev)?;
    let packed = QTensor::quantize_on_device(&weights, GgmlDType::Q6K, &dev)?;
    let expected = packed.dequantize(&dev)?.t()?.contiguous()?;
    // One-hot inputs isolate every byte in the Q6_K block. Q8_1 can
    // represent these inputs exactly, including the all-zero subblocks.
    let identity = Tensor::eye(512, DType::F32, &dev)?;
    for start in (0..512).step_by(8) {
        let got = gguf_matmul(&identity.narrow(0, start, 8)?, &packed)?;
        let err = (got - expected.narrow(0, start, 8)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            err < 1e-6,
            "Q6_K rows {start}..{} max error {err}",
            start + 8
        );
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn small_batch_bf16_quantizes_like_explicit_fp32_cast() -> Result<()> {
    let dev = candle_core::Device::new_cuda(0)?;
    let weights = Tensor::rand(-0.5f32, 0.5, (17, 512), &dev)?;
    let x = Tensor::randn(0f32, 1., (33, 512), &dev)?.to_dtype(DType::BF16)?;
    for dtype in [
        GgmlDType::Q8_0,
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
    ] {
        let packed = QTensor::quantize_on_device(&weights, dtype, &dev)?;
        for m in [1, 3, 8, 16, 32] {
            let input = x.narrow(0, 1, m)?;
            let y = gguf_matmul(&input, &packed)?;
            let reference = gguf_matmul(&input.to_dtype(DType::F32)?, &packed)?;
            assert_eq!((y - reference)?.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn small_batch_q8_reads_both_payload_alignments() -> Result<()> {
    let dev = candle_core::Device::new_cuda(0)?;
    for k in [96, 512] {
        let w = Tensor::rand(-1f32, 1., (17, k), &dev)?;
        let w = QTensor::quantize_on_device(&w, GgmlDType::Q8_0, &dev)?;
        let expected = w.dequantize(&dev)?.t()?.contiguous()?;
        let eye = Tensor::eye(k, DType::BF16, &dev)?;
        for start in (0..k).step_by(8) {
            let y = gguf_matmul(&eye.narrow(0, start, 8)?, &w)?;
            let e = (y - expected.narrow(0, start, 8)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(e < 1e-6, "K={k} start={start} err={e}");
        }
    }
    Ok(())
}

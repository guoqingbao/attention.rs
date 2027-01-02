//! V4.1 Flash GGUF decoders for Metal and CUDA.
//! DeepSeek V4 CUDA kernels: Hyper-Connection, per-head RMSNorm, Compressor,
//! Indexer, sparse attention, and FP8 quantization helpers.

mod common;
#[cfg(feature = "cuda")]
pub mod decoder;
#[cfg(feature = "metal")]
#[path = "deepseek_v4/metal.rs"]
pub mod decoder;

#[cfg(feature = "cuda")]
use crate::kernels;
#[cfg(feature = "cuda")]
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
#[cfg(feature = "cuda")]
use candle_core::Storage;
use candle_core::{DType, Device, Result, Tensor};

#[cfg(feature = "cuda")]
fn get_cuda_ptr(t: &Tensor) -> Result<*const core::ffi::c_void> {
    let (s, l) = t.storage_and_layout();
    match (&*s, t.dtype()) {
        (Storage::Cuda(c), DType::U8 | DType::F8E8M0 | DType::F8E4M3) => Ok(*c
            .as_cuda_slice::<u8>()?
            .slice(l.start_offset()..)
            .device_ptr()
            as *const core::ffi::c_void),
        (Storage::Cuda(c), DType::BF16) => Ok(*c
            .as_cuda_slice::<half::bf16>()?
            .slice(l.start_offset()..)
            .device_ptr()
            as *const core::ffi::c_void),
        (Storage::Cuda(c), DType::F16) => Ok(*c
            .as_cuda_slice::<half::f16>()?
            .slice(l.start_offset()..)
            .device_ptr() as *const core::ffi::c_void),
        (Storage::Cuda(c), DType::F32) => Ok(*c
            .as_cuda_slice::<f32>()?
            .slice(l.start_offset()..)
            .device_ptr() as *const core::ffi::c_void),
        (Storage::Cuda(c), DType::I64) => Ok(*c
            .as_cuda_slice::<i64>()?
            .slice(l.start_offset()..)
            .device_ptr() as *const core::ffi::c_void),
        (Storage::Cuda(c), DType::U32) => Ok(*c
            .as_cuda_slice::<u32>()?
            .slice(l.start_offset()..)
            .device_ptr() as *const core::ffi::c_void),
        _ => candle_core::bail!(
            "ds_v4 get_cuda_ptr: unsupported dtype {:?} on {:?}",
            t.dtype(),
            t.device()
        ),
    }
}

#[cfg(feature = "cuda")]
fn get_cuda_mut_ptr(t: &Tensor) -> Result<*mut core::ffi::c_void> {
    Ok(get_cuda_ptr(t)? as *mut core::ffi::c_void)
}

#[cfg(feature = "cuda")]
fn get_cuda_stream(device: &Device) -> Result<i64> {
    match device {
        Device::Cuda(dev) => Ok(*dev.cu_stream() as i64),
        _ => candle_core::bail!("ds_v4: expected CUDA device"),
    }
}

/// Prewarm grow-only V4 scratch buffers and cuBLAS handles before graph capture.
#[cfg(feature = "cuda")]
pub fn prewarm_decode_scratch(
    device: &Device,
    hc_max_elements: usize,
    fp4_max_elems: usize,
) -> Result<()> {
    let stream = get_cuda_stream(device)?;
    unsafe {
        let ret = kernels::ffi::ds_v4_hc_prewarm(hc_max_elements as i32, stream);
        if ret != 0 {
            candle_core::bail!("ds_v4_hc_prewarm CUDA error: {}", ret);
        }
        let ret = kernels::ffi::ds_v4_indexer_fp4_prewarm(fp4_max_elems as i32, stream);
        if ret != 0 {
            candle_core::bail!("ds_v4_indexer_fp4_prewarm CUDA error: {}", ret);
        }
        let ret = kernels::ffi::ds_v4_compressor_prewarm(stream);
        if ret != 0 {
            candle_core::bail!("ds_v4_compressor_prewarm CUDA error: {}", ret);
        }
    }
    device.synchronize()?;
    Ok(())
}

#[cfg(not(feature = "cuda"))]
pub fn prewarm_decode_scratch(
    _device: &Device,
    _hc_max_elements: usize,
    _fp4_max_elems: usize,
) -> Result<()> {
    candle_core::bail!("prewarm_decode_scratch requires cuda feature")
}

/// Bounds-checked asynchronous device-to-device copy for contiguous tensors.
///
/// Candle's current `Tensor::copy_` passes the destination layout to the
/// source storage copy.  That is only safe when both tensors have identical
/// layouts, so V4 uses this primitive for cache rows and streamed expert
/// weights where the destination is intentionally larger than the source.
pub fn copy_contiguous_into(dst: &Tensor, src: &Tensor, dst_element_offset: usize) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        if dst.dtype() != src.dtype() {
            candle_core::bail!(
                "copy_contiguous_into dtype mismatch: {:?} vs {:?}",
                dst.dtype(),
                src.dtype()
            );
        }
        if !dst.is_contiguous() || !src.is_contiguous() {
            candle_core::bail!("copy_contiguous_into requires contiguous tensors");
        }
        if !dst.device().same_device(src.device()) {
            candle_core::bail!(
                "copy_contiguous_into requires tensors on the same device: {:?} vs {:?}",
                dst.device(),
                src.device()
            );
        }
        let end = dst_element_offset
            .checked_add(src.elem_count())
            .ok_or_else(|| candle_core::Error::Msg("copy offset overflow".into()))?;
        if end > dst.elem_count() {
            candle_core::bail!(
                "copy_contiguous_into range {}..{} exceeds destination elements {}",
                dst_element_offset,
                end,
                dst.elem_count()
            );
        }
        let element_bytes = dst.dtype().size_in_bytes();
        let stream = get_cuda_stream(dst.device())?;
        let ret = unsafe {
            kernels::ffi::ds_copy_device_bytes(
                get_cuda_ptr(src)?,
                get_cuda_mut_ptr(dst)?,
                src.elem_count() * element_bytes,
                dst_element_offset * element_bytes,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("copy_contiguous_into CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dst, src, dst_element_offset);
        candle_core::bail!("copy_contiguous_into requires cuda feature")
    }
}

/// Broadcast hidden states along HC dimension: [seq, dim] -> [seq, hc, dim]
pub fn hc_expand(x: &Tensor, hc: usize) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let (seq_len, dim) = (x.dim(0)?, x.dim(1)?);
        let out = Tensor::zeros((seq_len, hc, dim), x.dtype(), x.device())?;
        let stream = get_cuda_stream(x.device())?;
        unsafe {
            kernels::ffi::ds_v4_hc_expand(
                get_cuda_ptr(x)?,
                get_cuda_mut_ptr(&out)?,
                seq_len as i32,
                hc as i32,
                dim as i32,
                stream,
            );
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, hc);
        candle_core::bail!("hc_expand requires cuda feature")
    }
}

/// Compute mixing coefficients with the reference's pedantic F32 GEMM and
/// GPU-side RMS scaling.  The BF16 hidden state is promoted on-device; this
/// keeps the reduction precise without introducing a host synchronization.
///
/// x: [seq, hc*dim] BF16 (HC-expanded, flattened), hc_fn: [mix_hc, hc*dim] F32
/// Returns mixes: [seq, mix_hc] F32
pub fn hc_mixes(
    x: &Tensor,
    hc_fn: &Tensor,
    hc: usize,
    dim: usize,
    mix_hc: usize,
    eps: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let seq_len = x.dim(0)?;
        if x.dtype() != DType::BF16 || hc_fn.dtype() != DType::F32 {
            candle_core::bail!(
                "hc_mixes expects BF16 hidden/F32 weights, got {:?}/{:?}",
                x.dtype(),
                hc_fn.dtype()
            );
        }
        let mixes = Tensor::zeros((seq_len, mix_hc), DType::F32, x.device())?;
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_v4_hc_mixes(
                get_cuda_ptr(x)?,
                get_cuda_ptr(hc_fn)?,
                get_cuda_mut_ptr(&mixes)?,
                seq_len as i32,
                hc as i32,
                dim as i32,
                mix_hc as i32,
                eps,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("ds_v4_hc_mixes CUDA error: {}", ret);
        }
        Ok(mixes)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let (_, _, _, _, _, _) = (x, hc_fn, hc, dim, mix_hc, eps);
        candle_core::bail!("hc_mixes requires cuda feature")
    }
}

/// Fused sinkhorn + pre-output from mixes (hc=4 only).
///
/// x: [seq, hc, dim], mixes: [seq, mix_hc],
/// hc_scale: [3], hc_base: [mix_hc]
/// Returns (pre_out: [seq, dim], post: [seq, hc], comb: [seq, hc, hc])
pub fn hc_pre_from_mixes(
    x: &Tensor,
    mixes: &Tensor,
    hc_scale: &Tensor,
    hc_base: &Tensor,
    hc: usize,
    dim: usize,
    sinkhorn_iters: usize,
    eps: f32,
) -> Result<(Tensor, Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        let seq_len = x.dim(0)?;
        let post = Tensor::zeros((seq_len, hc), DType::F32, x.device())?;
        let comb = Tensor::zeros((seq_len, hc, hc), DType::F32, x.device())?;
        let out = Tensor::zeros((seq_len, dim), x.dtype(), x.device())?;
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_v4_hc_pre_from_mixes(
                get_cuda_ptr(x)?,
                get_cuda_ptr(mixes)?,
                get_cuda_ptr(hc_scale)?,
                get_cuda_ptr(hc_base)?,
                get_cuda_mut_ptr(&post)?,
                get_cuda_mut_ptr(&comb)?,
                get_cuda_mut_ptr(&out)?,
                seq_len as i32,
                hc as i32,
                dim as i32,
                sinkhorn_iters as i32,
                eps,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("ds_v4_hc_pre_from_mixes CUDA error: {}", ret);
        }
        Ok((out, post, comb))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let (_, _, _, _, _, _, _, _) = (x, mixes, hc_scale, hc_base, hc, dim, sinkhorn_iters, eps);
        candle_core::bail!("hc_pre_from_mixes requires cuda feature")
    }
}

/// Fused sinkhorn + pre-output + RMSNorm (hc=4 only).
///
/// x: [seq, hc, dim], mixes: [seq, mix_hc],
/// hc_scale: [3], hc_base: [mix_hc], norm_weight: [dim] F32
/// Returns (normed_out: [seq, dim], post: [seq, hc], comb: [seq, hc, hc])
pub fn hc_pre_norm_from_mixes(
    x: &Tensor,
    mixes: &Tensor,
    hc_scale: &Tensor,
    hc_base: &Tensor,
    norm_weight: &Tensor,
    hc: usize,
    dim: usize,
    sinkhorn_iters: usize,
    hc_eps: f32,
    norm_eps: f32,
) -> Result<(Tensor, Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        if norm_weight.dtype() != DType::F32 {
            candle_core::bail!(
                "hc_pre_norm_from_mixes expects F32 norm_weight, got {:?}",
                norm_weight.dtype()
            );
        }
        let seq_len = x.dim(0)?;
        let post = Tensor::zeros((seq_len, hc), DType::F32, x.device())?;
        let comb = Tensor::zeros((seq_len, hc, hc), DType::F32, x.device())?;
        let out = Tensor::zeros((seq_len, dim), x.dtype(), x.device())?;
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_v4_hc_pre_norm_from_mixes(
                get_cuda_ptr(x)?,
                get_cuda_ptr(mixes)?,
                get_cuda_ptr(hc_scale)?,
                get_cuda_ptr(hc_base)?,
                get_cuda_ptr(norm_weight)?,
                get_cuda_mut_ptr(&post)?,
                get_cuda_mut_ptr(&comb)?,
                get_cuda_mut_ptr(&out)?,
                seq_len as i32,
                hc as i32,
                dim as i32,
                sinkhorn_iters as i32,
                hc_eps,
                norm_eps,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("ds_v4_hc_pre_norm_from_mixes CUDA error: {}", ret);
        }
        Ok((out, post, comb))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let (_, _, _, _, _, _, _, _, _, _) = (
            x,
            mixes,
            hc_scale,
            hc_base,
            norm_weight,
            hc,
            dim,
            sinkhorn_iters,
            hc_eps,
            norm_eps,
        );
        candle_core::bail!("hc_pre_norm_from_mixes requires cuda feature")
    }
}

/// Weighted sum over HC branches: out[t,d] = sum_h(pre[t,h] * x[t,h,d])
///
/// x: [seq, hc, dim], pre: [seq, hc]
/// Returns: [seq, dim]
pub fn hc_pre_output(x: &Tensor, pre: &Tensor, hc: usize, dim: usize) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let seq_len = x.dim(0)?;
        let out = Tensor::zeros((seq_len, dim), x.dtype(), x.device())?;
        let stream = get_cuda_stream(x.device())?;
        unsafe {
            kernels::ffi::ds_v4_hc_pre_output(
                get_cuda_ptr(x)?,
                get_cuda_ptr(pre)?,
                get_cuda_mut_ptr(&out)?,
                seq_len as i32,
                hc as i32,
                dim as i32,
                stream,
            );
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let (_, _, _, _) = (x, pre, hc, dim);
        candle_core::bail!("hc_pre_output requires cuda feature")
    }
}

/// Compute HC head pre-mix gates (sigmoid).
///
/// mixes: [seq, hc], hc_scale: [1], hc_base: [hc]
/// Returns pre: [seq, hc]
pub fn hc_head_pre(
    mixes: &Tensor,
    hc_scale: &Tensor,
    hc_base: &Tensor,
    hc: usize,
    eps: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let seq_len = mixes.dim(0)?;
        let pre = Tensor::zeros((seq_len, hc), DType::F32, mixes.device())?;
        let stream = get_cuda_stream(mixes.device())?;
        unsafe {
            kernels::ffi::ds_v4_hc_head_pre(
                get_cuda_ptr(mixes)?,
                get_cuda_ptr(hc_scale)?,
                get_cuda_ptr(hc_base)?,
                get_cuda_mut_ptr(&pre)?,
                seq_len as i32,
                hc as i32,
                eps,
                stream,
            );
        }
        Ok(pre)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let (_, _, _, _, _) = (mixes, hc_scale, hc_base, hc, eps);
        candle_core::bail!("hc_head_pre requires cuda feature")
    }
}

/// HC post-mix: out[t,h,d] = post[t,h]*x[t,d] + sum_k(comb[t,k,h]*residual[t,k,d])
///
/// x: [seq, dim] (branch output), residual: [seq, hc, dim],
/// post: [seq, hc], comb: [seq, hc, hc]
/// Returns: [seq, hc, dim]
pub fn hc_post(
    x: &Tensor,
    residual: &Tensor,
    post: &Tensor,
    comb: &Tensor,
    hc: usize,
    dim: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        // Contiguous dense views are required: non-contiguous / aliased layouts
        // from upstream workspace reuse previously fed the CUDA kernels stale data.
        let x = x.contiguous()?;
        let residual = residual.contiguous()?;
        let post = post.contiguous()?;
        let comb = comb.contiguous()?;
        let seq_len = x.dim(0)?;
        // Both kernels write BF16 HC state so prefill/decode share one output dtype.
        let out = Tensor::zeros((seq_len, hc, dim), DType::BF16, x.device())?;
        let stream = get_cuda_stream(x.device())?;
        match x.dtype() {
            DType::F32 => {
                let ret = unsafe {
                    kernels::ffi::ds_v4_hc_post_f32_branch(
                        get_cuda_ptr(&x)?,
                        get_cuda_ptr(&residual)?,
                        get_cuda_ptr(&post)?,
                        get_cuda_ptr(&comb)?,
                        get_cuda_mut_ptr(&out)?,
                        seq_len as i32,
                        hc as i32,
                        dim as i32,
                        stream,
                    )
                };
                if ret != 0 {
                    candle_core::bail!("ds_v4_hc_post_f32_branch CUDA error: {}", ret);
                }
            }
            DType::BF16 => {
                let ret = unsafe {
                    kernels::ffi::ds_v4_hc_post(
                        get_cuda_ptr(&x)?,
                        get_cuda_ptr(&residual)?,
                        get_cuda_ptr(&post)?,
                        get_cuda_ptr(&comb)?,
                        get_cuda_mut_ptr(&out)?,
                        seq_len as i32,
                        hc as i32,
                        dim as i32,
                        stream,
                    )
                };
                if ret != 0 {
                    candle_core::bail!("ds_v4_hc_post CUDA error: {}", ret);
                }
            }
            dtype => candle_core::bail!("hc_post expects BF16 or F32 branch, got {dtype:?}"),
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let (_, _, _, _, _, _) = (x, residual, post, comb, hc, dim);
        candle_core::bail!("hc_post requires cuda feature")
    }
}

/// Official-formula HC post in Candle (no custom CUDA). Kept for tests /
/// reference comparisons; production uses the CUDA path above.
pub fn hc_post_reference(
    x: &Tensor,
    residual: &Tensor,
    post: &Tensor,
    comb: &Tensor,
    hc: usize,
    dim: usize,
) -> Result<Tensor> {
    let seq_len = x.dim(0)?;
    // Reproduce the official BF16 branch boundary before the post multiply.
    let x = match x.dtype() {
        DType::F32 => x.to_dtype(DType::BF16)?.to_dtype(DType::F32)?,
        DType::BF16 => x.to_dtype(DType::F32)?,
        dtype => candle_core::bail!("hc_post_reference expects BF16/F32 branch, got {dtype:?}"),
    };
    let residual = residual.to_dtype(DType::F32)?.reshape((seq_len, hc, dim))?;
    let post = post.to_dtype(DType::F32)?.reshape((seq_len, hc))?;
    let comb = comb.to_dtype(DType::F32)?.reshape((seq_len, hc, hc))?;

    // post_term: [seq, hc, 1] * [seq, 1, dim] -> [seq, hc, dim]
    let post_term = post
        .unsqueeze(candle_core::D::Minus1)?
        .broadcast_mul(&x.unsqueeze(1)?)?;
    // comb: [seq, h_in, h_out, 1] * residual: [seq, h_in, 1, dim]
    // -> sum over h_in => [seq, h_out, dim]
    let residual_sum = comb
        .unsqueeze(candle_core::D::Minus1)?
        .broadcast_mul(&residual.unsqueeze(2)?)?
        .sum(1)?;
    (post_term + residual_sum)?.to_dtype(DType::BF16)
}

/// HC post-mix after an FP32 collective, matching the reference V4 path: the
/// row-parallel branch is reduced in FP32, rounded once to BF16 at the branch
/// boundary, and the final HC state is stored as BF16.
pub fn hc_post_f32_branch(
    x: &Tensor,
    residual: &Tensor,
    post: &Tensor,
    comb: &Tensor,
    hc: usize,
    dim: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        if x.dtype() != DType::F32 {
            candle_core::bail!("hc_post_f32_branch expects F32 branch, got {:?}", x.dtype());
        }
        let x = x.contiguous()?;
        let residual = residual.contiguous()?;
        let post = post.contiguous()?;
        let comb = comb.contiguous()?;
        let seq_len = x.dim(0)?;
        let out = Tensor::zeros((seq_len, hc, dim), DType::BF16, x.device())?;
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_v4_hc_post_f32_branch(
                get_cuda_ptr(&x)?,
                get_cuda_ptr(&residual)?,
                get_cuda_ptr(&post)?,
                get_cuda_ptr(&comb)?,
                get_cuda_mut_ptr(&out)?,
                seq_len as i32,
                hc as i32,
                dim as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("ds_v4_hc_post_f32_branch CUDA error: {}", ret);
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, residual, post, comb, hc, dim);
        candle_core::bail!("hc_post_f32_branch requires cuda feature")
    }
}

/// Per-head RMSNorm: normalize each head independently.
///
/// x: [seq, num_heads, head_dim]
/// Returns: [seq, num_heads, head_dim]
/// ATen-order RMSNorm matching the official V4 golden.
/// x: [rows, dim] BF16, weight: [dim] F32.  All math in F32 with the same
/// (128,4) block reduce order as `torch.mean(-1)`, one BF16 round at the end.
pub fn rms_norm_v4(x: &Tensor, weight: &Tensor, dim: usize, eps: f32) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let x = if x.is_contiguous() {
            x.clone()
        } else {
            x.contiguous()?
        };
        let out = Tensor::zeros_like(&x)?;
        rms_norm_v4_launch(&x, weight, &out, dim, eps)?;
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weight, dim, eps);
        candle_core::bail!("rms_norm_v4 requires cuda feature")
    }
}

/// In-place ATen-order RMSNorm. Safe because the kernel fully reduces before writing.
/// `x` must be contiguous BF16 `[rows, dim]`; `weight` must be F32 `[dim]`.
pub fn rms_norm_v4_inplace(x: &Tensor, weight: &Tensor, dim: usize, eps: f32) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        if !x.is_contiguous() {
            candle_core::bail!("rms_norm_v4_inplace requires contiguous input");
        }
        if x.dtype() != DType::BF16 {
            candle_core::bail!(
                "rms_norm_v4_inplace expects BF16 input, got {:?}",
                x.dtype()
            );
        }
        rms_norm_v4_launch(x, weight, x, dim, eps)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weight, dim, eps);
        candle_core::bail!("rms_norm_v4_inplace requires cuda feature")
    }
}

#[cfg(feature = "cuda")]
fn rms_norm_v4_launch(
    x: &Tensor,
    weight: &Tensor,
    out: &Tensor,
    dim: usize,
    eps: f32,
) -> Result<()> {
    let rows = x.dim(0)?;
    if weight.dtype() != DType::F32 {
        candle_core::bail!("rms_norm_v4 expects F32 weight, got {:?}", weight.dtype());
    }
    let stream = get_cuda_stream(x.device())?;
    let ret = unsafe {
        kernels::ffi::ds_v4_rms_norm(
            get_cuda_ptr(x)?,
            get_cuda_ptr(weight)?,
            get_cuda_mut_ptr(out)?,
            rows as i32,
            dim as i32,
            eps,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("ds_v4_rms_norm CUDA error: {}", ret);
    }
    Ok(())
}

pub fn head_rms_norm(x: &Tensor, num_heads: usize, head_dim: usize, eps: f32) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let seq_len = x.dim(0)?;
        let out = Tensor::zeros_like(x)?;
        let stream = get_cuda_stream(x.device())?;
        unsafe {
            kernels::ffi::ds_v4_head_rms_norm(
                get_cuda_ptr(x)?,
                get_cuda_mut_ptr(&out)?,
                seq_len as i32,
                num_heads as i32,
                head_dim as i32,
                eps,
                stream,
            );
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let (_, _, _, _) = (x, num_heads, head_dim, eps);
        candle_core::bail!("head_rms_norm requires cuda feature")
    }
}

// ============================================================================
// Compressor kernels
// ============================================================================

#[cfg(feature = "cuda")]
fn rope_hidden_shape(x: &Tensor) -> Result<(usize, usize, usize)> {
    let dims = x.dims();
    if !(2..=3).contains(&dims.len()) {
        candle_core::bail!(
            "apply_rope_hidden expects [seq, head_dim] or [seq, heads, head_dim], got {:?}",
            dims
        );
    }
    let seq_len = dims[0];
    let head_dim = dims[dims.len() - 1];
    if seq_len == 0 || head_dim == 0 {
        candle_core::bail!(
            "apply_rope_hidden dimensions must be non-zero, got {:?}",
            dims
        );
    }
    let local_heads = x.elem_count() / (seq_len * head_dim);
    Ok((seq_len, local_heads, head_dim))
}

/// Apply RoPE in place to the final `rope_dim` values of every head.
///
/// `x` is contiguous BF16 `[seq, head_dim]` or `[seq, heads, head_dim]`.
/// `cos` and `sin` are contiguous F32 `[max_seq, rope_dim / 2]` tables.
pub fn apply_rope_hidden_inplace(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    start_pos: usize,
    rope_dim: usize,
    inverse: bool,
) -> Result<()> {
    apply_rope_hidden_strided_inplace(x, cos, sin, start_pos, 1, rope_dim, inverse)
}

/// Apply hidden-state RoPE using table rows `start_pos + token * position_stride`.
pub fn apply_rope_hidden_strided_inplace(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    start_pos: usize,
    position_stride: usize,
    rope_dim: usize,
    inverse: bool,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let (seq_len, local_heads, head_dim) = rope_hidden_shape(x)?;
        if x.dtype() != DType::BF16 || cos.dtype() != DType::F32 || sin.dtype() != DType::F32 {
            candle_core::bail!(
                "apply_rope_hidden expects x BF16 and cos/sin F32, got {:?}, {:?}, {:?}",
                x.dtype(),
                cos.dtype(),
                sin.dtype()
            );
        }
        if !x.is_contiguous() || !cos.is_contiguous() || !sin.is_contiguous() {
            candle_core::bail!("apply_rope_hidden expects contiguous tensors");
        }
        if rope_dim == 0 || rope_dim > head_dim || rope_dim % 2 != 0 {
            candle_core::bail!(
                "invalid rope_dim {rope_dim} for head_dim {head_dim}; it must be positive and even"
            );
        }
        if position_stride == 0 {
            candle_core::bail!("position_stride must be positive");
        }
        let last_pos = start_pos
            .checked_add((seq_len - 1).saturating_mul(position_stride))
            .ok_or_else(|| candle_core::Error::Msg("RoPE position overflow".to_string()))?;
        let required_freqs = (last_pos + 1)
            .checked_mul(rope_dim / 2)
            .ok_or_else(|| candle_core::Error::Msg("RoPE table size overflow".to_string()))?;
        if cos.elem_count() < required_freqs || sin.elem_count() < required_freqs {
            candle_core::bail!(
                "RoPE tables are too small: need {required_freqs} values, got cos={} sin={}",
                cos.elem_count(),
                sin.elem_count()
            );
        }
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_apply_rope_hidden_strided(
                get_cuda_mut_ptr(x)?,
                get_cuda_ptr(cos)? as *const f32,
                get_cuda_ptr(sin)? as *const f32,
                seq_len as i32,
                local_heads as i32,
                head_dim as i32,
                rope_dim as i32,
                start_pos as i32,
                position_stride as i32,
                if inverse { 1 } else { 0 },
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("apply_rope_hidden CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, cos, sin, start_pos, position_stride, rope_dim, inverse);
        candle_core::bail!("apply_rope_hidden requires cuda feature")
    }
}

/// CUDA-graph safe RoPE: reads per-token positions from a GPU `positions` buffer.
pub fn apply_rope_hidden_from_positions(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    positions: &Tensor,
    rope_dim: usize,
    position_offset: i64,
    inverse: bool,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let (seq_len, local_heads, head_dim) = rope_hidden_shape(x)?;
        if positions.dtype() != DType::I64 {
            candle_core::bail!(
                "apply_rope_hidden_from_positions expects I64 positions, got {:?}",
                positions.dtype()
            );
        }
        if positions.dim(0)? != seq_len {
            candle_core::bail!("positions length must match seq_len");
        }
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_apply_rope_hidden_from_pos(
                get_cuda_mut_ptr(x)?,
                get_cuda_ptr(cos)?,
                get_cuda_ptr(sin)?,
                get_cuda_ptr(positions)?,
                seq_len as i32,
                local_heads as i32,
                head_dim as i32,
                rope_dim as i32,
                position_offset as i32,
                if inverse { 1 } else { 0 },
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("apply_rope_hidden_from_pos CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, cos, sin, positions, rope_dim, position_offset, inverse);
        candle_core::bail!("apply_rope_hidden_from_positions requires cuda feature")
    }
}

/// BF16 -> F32 compressor projection using the reference cuBLAS GEMM path.
/// The output is row-major `[seq_len, out_dim]` and remains device-resident.
pub fn compressor_bf16_linear_f32(
    x: &Tensor,
    weight: &Tensor,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        if x.dtype() != DType::BF16 || weight.dtype() != DType::BF16 {
            candle_core::bail!(
                "compressor BF16 GEMM expects BF16 inputs, got {:?}/{:?}",
                x.dtype(),
                weight.dtype()
            );
        }
        if !x.is_contiguous() || !weight.is_contiguous() {
            candle_core::bail!("compressor BF16 GEMM expects contiguous inputs");
        }
        if x.elem_count() != seq_len * in_dim || weight.elem_count() != out_dim * in_dim {
            candle_core::bail!("invalid compressor projection dimensions");
        }
        crate::ops::try_linear_f32(
            &x.reshape((seq_len, in_dim))?,
            &weight.reshape((out_dim, in_dim))?,
        )?
        .ok_or_else(|| candle_core::Error::msg("unsupported compressor projection"))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weight, seq_len, in_dim, out_dim);
        candle_core::bail!("compressor_bf16_linear_f32 requires cuda feature")
    }
}

/// Non-overlap compressor prefill: cuBLAS projection + fused epilogue via CUDA.
///
/// x: [seq_len, hidden_dim] BF16
/// wkv: [head_dim, hidden_dim] BF16, wgate: [head_dim, hidden_dim] BF16
/// ape: [ratio, head_dim] F32, norm: [head_dim] BF16
/// Returns: (weighted: [compressed_len, head_dim] F32, out: [compressed_len, head_dim] BF16)
pub fn compressor_nonoverlap_prefill(
    x: &Tensor,
    wkv: &Tensor,
    wgate: &Tensor,
    ape: &Tensor,
    norm: &Tensor,
    seq_len: usize,
    _hidden_dim: usize,
    head_dim: usize,
    ratio: usize,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        let compressed_len = seq_len / ratio;
        // Short / unaligned prompts: no compressed rows yet. Callers should
        // usually guard with seq_len >= ratio; keep this defensive.
        if compressed_len == 0 || ratio <= 1 {
            let weighted = Tensor::zeros((0, head_dim), DType::F32, x.device())?;
            let out = Tensor::zeros((0, head_dim), DType::BF16, x.device())?;
            return Ok((weighted, out));
        }
        // Keep BF16 operands and accumulate into F32.  Converting both
        // operands to F32 before Candle's matmul selected the SM90 default
        // math mode (and potentially TF32); it is not the OpenInfer path.
        let scores = compressor_bf16_linear_f32(x, wgate, seq_len, _hidden_dim, head_dim)?;
        let values = compressor_bf16_linear_f32(x, wkv, seq_len, _hidden_dim, head_dim)?;

        let weighted = Tensor::zeros((compressed_len, head_dim), DType::F32, x.device())?;
        let out = Tensor::zeros((compressed_len, head_dim), DType::BF16, x.device())?;
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_compressor_nonoverlap_prefill_epilogue(
                get_cuda_ptr(&scores)? as *const f32,
                get_cuda_ptr(&values)? as *const f32,
                get_cuda_ptr(ape)? as *const f32,
                get_cuda_ptr(norm)?,
                get_cuda_mut_ptr(&weighted)? as *mut f32,
                get_cuda_mut_ptr(&out)?,
                seq_len as i32,
                head_dim as i32,
                ratio as i32,
                eps,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("compressor_nonoverlap_prefill_epilogue CUDA error: {}", ret);
        }
        Ok((weighted, out))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            wkv,
            wgate,
            ape,
            norm,
            seq_len,
            _hidden_dim,
            head_dim,
            ratio,
            eps,
        );
        candle_core::bail!("compressor_nonoverlap_prefill requires cuda feature")
    }
}

/// Overlap compressor prefill (ratio=4): cuBLAS projection + fused epilogue via CUDA.
///
/// Returns: (weighted: [compressed_len, head_dim] F32, out: [compressed_len, head_dim] BF16)
pub fn compressor_overlap_prefill(
    x: &Tensor,
    wkv: &Tensor,
    wgate: &Tensor,
    ape: &Tensor,
    norm: &Tensor,
    seq_len: usize,
    _hidden_dim: usize,
    head_dim: usize,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        let ratio = 4usize;
        let compressed_len = seq_len / ratio;
        if compressed_len == 0 {
            let weighted = Tensor::zeros((0, head_dim), DType::F32, x.device())?;
            let out = Tensor::zeros((0, head_dim), DType::BF16, x.device())?;
            return Ok((weighted, out));
        }
        // Overlap projections go to 2*head_dim and use BF16 operands with F32
        // accumulation, matching the reference layout and math mode.
        let scores = compressor_bf16_linear_f32(x, wgate, seq_len, _hidden_dim, 2 * head_dim)?;
        let values = compressor_bf16_linear_f32(x, wkv, seq_len, _hidden_dim, 2 * head_dim)?;

        let weighted = Tensor::zeros((compressed_len, head_dim), DType::F32, x.device())?;
        let out = Tensor::zeros((compressed_len, head_dim), DType::BF16, x.device())?;
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_compressor_overlap_prefill_epilogue(
                get_cuda_ptr(&scores)? as *const f32,
                get_cuda_ptr(&values)? as *const f32,
                get_cuda_ptr(ape)? as *const f32,
                get_cuda_ptr(norm)?,
                get_cuda_mut_ptr(&weighted)? as *mut f32,
                get_cuda_mut_ptr(&out)?,
                seq_len as i32,
                head_dim as i32,
                eps,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("compressor_overlap_prefill_epilogue CUDA error: {}", ret);
        }
        Ok((weighted, out))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            wkv,
            wgate,
            ape,
            norm,
            seq_len,
            _hidden_dim,
            head_dim,
            eps,
        );
        candle_core::bail!("compressor_overlap_prefill requires cuda feature")
    }
}

/// Non-overlap compressor decode-at: process single token and accumulate into KV/score state.
///
/// kv_state/score_state: mutable accumulation buffers (F32)
/// Returns: Option<(weighted, out)> — Some if a compressed token was emitted (start_pos+1 % ratio == 0)
pub fn compressor_nonoverlap_decode_at(
    x: &Tensor,
    wkv: &Tensor,
    wgate: &Tensor,
    ape: &Tensor,
    norm: &Tensor,
    kv_state: &Tensor,
    score_state: &Tensor,
    start_pos: usize,
    hidden_dim: usize,
    head_dim: usize,
    ratio: usize,
    state_offset: usize,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    #[cfg(feature = "cuda")]
    {
        let should_compress = (start_pos + 1) % ratio == 0;
        let weighted = should_compress
            .then(|| Tensor::zeros((1, head_dim), DType::F32, x.device()))
            .transpose()?;
        let out = should_compress
            .then(|| Tensor::zeros((1, head_dim), DType::BF16, x.device()))
            .transpose()?;
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_compressor_nonoverlap_decode_at(
                get_cuda_ptr(x)?,
                get_cuda_ptr(wkv)?,
                get_cuda_ptr(wgate)?,
                get_cuda_ptr(ape)? as *const f32,
                get_cuda_ptr(norm)?,
                get_cuda_mut_ptr(kv_state)? as *mut f32,
                get_cuda_mut_ptr(score_state)? as *mut f32,
                weighted
                    .as_ref()
                    .map(get_cuda_mut_ptr)
                    .transpose()?
                    .unwrap_or(std::ptr::null_mut()) as *mut f32,
                out.as_ref()
                    .map(get_cuda_mut_ptr)
                    .transpose()?
                    .unwrap_or(std::ptr::null_mut()),
                start_pos as i32,
                hidden_dim as i32,
                head_dim as i32,
                ratio as i32,
                state_offset as i32,
                eps,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("compressor_nonoverlap_decode_at CUDA error: {}", ret);
        }
        Ok(weighted.zip(out))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            wkv,
            wgate,
            ape,
            norm,
            kv_state,
            score_state,
            start_pos,
            hidden_dim,
            head_dim,
            ratio,
            state_offset,
            eps,
        );
        candle_core::bail!("compressor_nonoverlap_decode_at requires cuda feature")
    }
}

/// Overlap compressor decode-at with explicit state_offset.
pub fn compressor_overlap_decode_at(
    x: &Tensor,
    wkv: &Tensor,
    wgate: &Tensor,
    ape: &Tensor,
    norm: &Tensor,
    kv_state: &Tensor,
    score_state: &Tensor,
    start_pos: usize,
    hidden_dim: usize,
    head_dim: usize,
    state_offset: usize,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    #[cfg(feature = "cuda")]
    {
        let should_compress = (start_pos + 1) % 4 == 0;
        let weighted = should_compress
            .then(|| Tensor::zeros((1, head_dim), DType::F32, x.device()))
            .transpose()?;
        let out = should_compress
            .then(|| Tensor::zeros((1, head_dim), DType::BF16, x.device()))
            .transpose()?;
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_compressor_overlap_decode_at(
                get_cuda_ptr(x)?,
                get_cuda_ptr(wkv)?,
                get_cuda_ptr(wgate)?,
                get_cuda_ptr(ape)? as *const f32,
                get_cuda_ptr(norm)?,
                get_cuda_mut_ptr(kv_state)? as *mut f32,
                get_cuda_mut_ptr(score_state)? as *mut f32,
                weighted
                    .as_ref()
                    .map(get_cuda_mut_ptr)
                    .transpose()?
                    .unwrap_or(std::ptr::null_mut()) as *mut f32,
                out.as_ref()
                    .map(get_cuda_mut_ptr)
                    .transpose()?
                    .unwrap_or(std::ptr::null_mut()),
                start_pos as i32,
                hidden_dim as i32,
                head_dim as i32,
                state_offset as i32,
                eps,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("compressor_overlap_decode_at CUDA error: {}", ret);
        }
        Ok(weighted.zip(out))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            wkv,
            wgate,
            ape,
            norm,
            kv_state,
            score_state,
            start_pos,
            hidden_dim,
            head_dim,
            state_offset,
            eps,
        );
        candle_core::bail!("compressor_overlap_decode_at requires cuda feature")
    }
}

/// Graph-safe non-overlap compressor decode: fixed topology, position from GPU.
pub fn compressor_nonoverlap_decode_at_graph(
    x: &Tensor,
    wkv: &Tensor,
    wgate: &Tensor,
    ape: &Tensor,
    norm: &Tensor,
    kv_state: &Tensor,
    score_state: &Tensor,
    positions: &Tensor,
    weighted: &Tensor,
    out: &Tensor,
    hidden_dim: usize,
    head_dim: usize,
    ratio: usize,
    state_offset: usize,
    eps: f32,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_compressor_nonoverlap_decode_at_graph(
                get_cuda_ptr(x)?,
                get_cuda_ptr(wkv)?,
                get_cuda_ptr(wgate)?,
                get_cuda_ptr(ape)?,
                get_cuda_ptr(norm)?,
                get_cuda_mut_ptr(kv_state)? as *mut f32,
                get_cuda_mut_ptr(score_state)? as *mut f32,
                get_cuda_mut_ptr(weighted)? as *mut f32,
                get_cuda_mut_ptr(out)?,
                get_cuda_ptr(positions)?,
                hidden_dim as i32,
                head_dim as i32,
                ratio as i32,
                state_offset as i32,
                eps,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("compressor_nonoverlap_decode_at_graph CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            wkv,
            wgate,
            ape,
            norm,
            kv_state,
            score_state,
            positions,
            weighted,
            out,
            hidden_dim,
            head_dim,
            ratio,
            state_offset,
            eps,
        );
        candle_core::bail!("compressor_nonoverlap_decode_at_graph requires cuda feature")
    }
}

/// Graph-safe overlap compressor decode: fixed topology, position from GPU.
pub fn compressor_overlap_decode_at_graph(
    x: &Tensor,
    wkv: &Tensor,
    wgate: &Tensor,
    ape: &Tensor,
    norm: &Tensor,
    kv_state: &Tensor,
    score_state: &Tensor,
    positions: &Tensor,
    weighted: &Tensor,
    out: &Tensor,
    hidden_dim: usize,
    head_dim: usize,
    state_offset: usize,
    eps: f32,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_compressor_overlap_decode_at_graph(
                get_cuda_ptr(x)?,
                get_cuda_ptr(wkv)?,
                get_cuda_ptr(wgate)?,
                get_cuda_ptr(ape)?,
                get_cuda_ptr(norm)?,
                get_cuda_mut_ptr(kv_state)? as *mut f32,
                get_cuda_mut_ptr(score_state)? as *mut f32,
                get_cuda_mut_ptr(weighted)? as *mut f32,
                get_cuda_mut_ptr(out)?,
                get_cuda_ptr(positions)?,
                hidden_dim as i32,
                head_dim as i32,
                state_offset as i32,
                eps,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("compressor_overlap_decode_at_graph CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            wkv,
            wgate,
            ape,
            norm,
            kv_state,
            score_state,
            positions,
            weighted,
            out,
            hidden_dim,
            head_dim,
            state_offset,
            eps,
        );
        candle_core::bail!("compressor_overlap_decode_at_graph requires cuda feature")
    }
}

// ============================================================================
// Indexer kernels
// ============================================================================

/// Apply normalized Hadamard rotation and FP4 quantize-dequantize in place.
///
/// `x` is contiguous BF16 with `x.elem_count() == rows * groups * dim`.
/// OpenInfer's current indexer contract only supports `dim == 128`.
pub fn hadamard_fp4_quant_bf16_inplace(x: &Tensor, groups: usize, dim: usize) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        if x.dtype() != DType::BF16 {
            candle_core::bail!(
                "hadamard_fp4_quant_bf16_inplace expects BF16, got {:?}",
                x.dtype()
            );
        }
        if !x.is_contiguous() {
            candle_core::bail!("hadamard_fp4_quant_bf16_inplace expects a contiguous tensor");
        }
        if groups == 0 || dim != 128 || x.elem_count() % (groups * dim) != 0 {
            candle_core::bail!(
                "invalid Hadamard layout: elements={}, groups={}, dim={} (dim must be 128)",
                x.elem_count(),
                groups,
                dim
            );
        }
        let rows = x.elem_count() / (groups * dim);
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_hadamard_fp4_quant_bf16(
                get_cuda_mut_ptr(x)?,
                rows as i32,
                groups as i32,
                dim as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("hadamard_fp4_quant_bf16 CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, groups, dim);
        candle_core::bail!("hadamard_fp4_quant_bf16_inplace requires cuda feature")
    }
}

/// Official QAT: FP8 E4M3 + UE8M0 block scales on non-RoPE (nope) dims, in place.
///
/// Layout: BF16 `[seq_len, local_heads, head_dim]` or contiguous
/// `seq_len * local_heads * head_dim`. RoPE dims at the end stay untouched.
pub fn fp8_act_quant_nope_bf16_inplace(
    x: &Tensor,
    local_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    block_size: usize,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        if x.dtype() != DType::BF16 {
            candle_core::bail!("fp8_act_quant_nope expects BF16, got {:?}", x.dtype());
        }
        if !x.is_contiguous() {
            candle_core::bail!("fp8_act_quant_nope expects a contiguous tensor");
        }
        if local_heads == 0 || head_dim == 0 || rotary_dim >= head_dim {
            candle_core::bail!(
                "invalid fp8_act_quant_nope layout: heads={}, head_dim={}, rotary={}",
                local_heads,
                head_dim,
                rotary_dim
            );
        }
        let nope = head_dim - rotary_dim;
        if nope % block_size != 0 {
            candle_core::bail!(
                "fp8_act_quant_nope: nope_dim {nope} not divisible by block_size {block_size}"
            );
        }
        let elems = x.elem_count();
        if elems % (local_heads * head_dim) != 0 {
            candle_core::bail!(
                "fp8_act_quant_nope: elements {elems} not divisible by heads*dim={}",
                local_heads * head_dim
            );
        }
        let seq_len = elems / (local_heads * head_dim);
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_fp8_act_quant_nope_bf16(
                get_cuda_ptr(x)?,
                get_cuda_mut_ptr(x)?,
                seq_len as i32,
                local_heads as i32,
                head_dim as i32,
                rotary_dim as i32,
                block_size as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("fp8_act_quant_nope CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, local_heads, head_dim, rotary_dim, block_size);
        candle_core::bail!("fp8_act_quant_nope_bf16_inplace requires cuda feature")
    }
}

/// Apply the DeepSeek-V4 FP8 activation Q/DQ into distinct storage.
///
/// The routed and shared experts consume the same normalized activation.  An
/// in-place quantizer would therefore race the already-enqueued shared-expert
/// GEMM and permanently modify its caller's tensor.  This out-of-place form
/// fuses the copy with quantization for the common all-non-RoPE projection.
pub fn fp8_act_quant_nope_bf16(
    x: &Tensor,
    local_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    block_size: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        if x.dtype() != DType::BF16 {
            candle_core::bail!("fp8_act_quant_nope expects BF16, got {:?}", x.dtype());
        }
        let x = if x.is_contiguous() {
            x.clone()
        } else {
            x.contiguous()?
        };
        if local_heads == 0 || head_dim == 0 || rotary_dim >= head_dim {
            candle_core::bail!(
                "invalid fp8_act_quant_nope layout: heads={}, head_dim={}, rotary={}",
                local_heads,
                head_dim,
                rotary_dim
            );
        }
        let nope = head_dim - rotary_dim;
        if nope % block_size != 0 {
            candle_core::bail!(
                "fp8_act_quant_nope: nope_dim {nope} not divisible by block_size {block_size}"
            );
        }
        let elems = x.elem_count();
        if elems % (local_heads * head_dim) != 0 {
            candle_core::bail!(
                "fp8_act_quant_nope: elements {elems} not divisible by heads*dim={}",
                local_heads * head_dim
            );
        }
        let seq_len = elems / (local_heads * head_dim);
        // The kernel writes every non-rotary value and the copy below fills the tail.
        let output = unsafe { Tensor::empty_(x.shape(), DType::BF16, x.device()) }?;
        // Preserve the rotary tail when this helper is used on attention
        // tensors.  MoE passes rotary_dim=0, so that hot path has no copy.
        if rotary_dim != 0 {
            copy_contiguous_into(&output, &x, 0)?;
        }
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_fp8_act_quant_nope_bf16(
                get_cuda_ptr(&x)?,
                get_cuda_mut_ptr(&output)?,
                seq_len as i32,
                local_heads as i32,
                head_dim as i32,
                rotary_dim as i32,
                block_size as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("fp8_act_quant_nope CUDA error: {}", ret);
        }
        Ok(output)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, local_heads, head_dim, rotary_dim, block_size);
        candle_core::bail!("fp8_act_quant_nope_bf16 requires cuda feature")
    }
}

/// Compute indexer scores for prefill: dot product between Q and compressed KV.
///
/// q: [seq_len, local_heads*head_dim] BF16
/// kv: [compressed_len, head_dim] BF16 (shared across heads)
/// weights: [local_heads, head_dim] BF16 (indexer linear weights)
/// Returns: [seq_len, compressed_len] F32 scores
pub fn indexer_scores_prefill(
    q: &Tensor,
    kv: &Tensor,
    weights: &Tensor,
    seq_len: usize,
    local_heads: usize,
    head_dim: usize,
    compressed_len: usize,
    score_scale: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let scores = Tensor::zeros((seq_len, compressed_len), DType::F32, q.device())?;
        let stream = get_cuda_stream(q.device())?;
        let ret = unsafe {
            kernels::ffi::ds_indexer_scores_prefill(
                get_cuda_ptr(q)?,
                get_cuda_ptr(kv)?,
                get_cuda_ptr(weights)?,
                get_cuda_mut_ptr(&scores)? as *mut f32,
                seq_len as i32,
                local_heads as i32,
                head_dim as i32,
                compressed_len as i32,
                score_scale,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("indexer_scores_prefill CUDA error: {}", ret);
        }
        Ok(scores)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            kv,
            weights,
            seq_len,
            local_heads,
            head_dim,
            compressed_len,
            score_scale,
        );
        candle_core::bail!("indexer_scores_prefill requires cuda feature")
    }
}

pub fn indexer_scores_decode_into(
    q: &Tensor,
    kv: &Tensor,
    weights: &Tensor,
    local_heads: usize,
    head_dim: usize,
    compressed_len: usize,
    score_scale: f32,
    scores: &Tensor,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let stream = get_cuda_stream(q.device())?;
        let ret = unsafe {
            kernels::ffi::ds_indexer_scores_decode(
                get_cuda_ptr(q)?,
                get_cuda_ptr(kv)?,
                get_cuda_ptr(weights)?,
                get_cuda_mut_ptr(scores)? as *mut f32,
                local_heads as i32,
                head_dim as i32,
                compressed_len as i32,
                score_scale,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("indexer_scores_decode CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            kv,
            weights,
            local_heads,
            head_dim,
            compressed_len,
            score_scale,
            scores,
        );
        candle_core::bail!("indexer_scores_decode requires cuda feature")
    }
}

/// Compute indexer scores for decode (single token).
///
/// q: [1, local_heads*head_dim] BF16
/// kv: [compressed_len, head_dim] BF16
/// weights: [local_heads] BF16
/// Returns: [compressed_len] F32 scores
pub fn indexer_scores_decode(
    q: &Tensor,
    kv: &Tensor,
    weights: &Tensor,
    local_heads: usize,
    head_dim: usize,
    compressed_len: usize,
    score_scale: f32,
) -> Result<Tensor> {
    let scores = Tensor::zeros(compressed_len, DType::F32, q.device())?;
    indexer_scores_decode_into(
        q,
        kv,
        weights,
        local_heads,
        head_dim,
        compressed_len,
        score_scale,
        &scores,
    )?;
    Ok(scores)
}

/// Zero out indexer score slots beyond `(position + 1) / ratio` for graph decode.
/// Keeps launch dimensions fixed while matching eager `end_compressed` semantics.
pub fn indexer_mask_scores_by_position(
    scores: &Tensor,
    positions: &Tensor,
    ratio: usize,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let compressed_len = scores.elem_count();
        if compressed_len == 0 || ratio == 0 {
            return Ok(());
        }
        let stream = get_cuda_stream(scores.device())?;
        let ret = unsafe {
            kernels::ffi::ds_indexer_mask_scores_by_pos(
                get_cuda_mut_ptr(scores)? as *mut f32,
                compressed_len as i32,
                get_cuda_ptr(positions)? as *const i64,
                ratio as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("indexer_mask_scores_by_pos CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (scores, positions, ratio);
        candle_core::bail!("indexer_mask_scores_by_position requires cuda feature")
    }
}

/// Per-query causal mask for indexer scores during (possibly continued) prefill.
///
/// scores: [seq_len, compressed_len] F32, positions: [seq_len] I64 absolute.
/// Sets `scores[q, c] = -inf` for `c >= (positions[q] + 1) / ratio`.
pub fn indexer_mask_scores_prefill_by_pos(
    scores: &Tensor,
    positions: &Tensor,
    ratio: usize,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let (seq_len, compressed_len) = scores.dims2()?;
        if seq_len == 0 || compressed_len == 0 || ratio == 0 {
            return Ok(());
        }
        let stream = get_cuda_stream(scores.device())?;
        let ret = unsafe {
            kernels::ffi::ds_indexer_mask_scores_prefill_by_pos(
                get_cuda_mut_ptr(scores)? as *mut f32,
                seq_len as i32,
                compressed_len as i32,
                get_cuda_ptr(positions)? as *const i64,
                ratio as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("indexer_mask_scores_prefill_by_pos CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (scores, positions, ratio);
        candle_core::bail!("indexer_mask_scores_prefill_by_pos requires cuda feature")
    }
}

/// Top-k from indexer scores with per-query absolute positions (continued prefill).
pub fn indexer_topk_prefill_from_pos(
    scores: &Tensor,
    positions: &Tensor,
    seq_len: usize,
    compressed_len: usize,
    topk: usize,
    ratio: usize,
    offset: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let topk_idxs = Tensor::zeros((seq_len, topk), DType::U32, scores.device())?;
        let stream = get_cuda_stream(scores.device())?;
        let ret = unsafe {
            kernels::ffi::ds_indexer_topk_prefill_from_pos(
                get_cuda_ptr(scores)? as *const f32,
                get_cuda_mut_ptr(&topk_idxs)? as *mut i32,
                seq_len as i32,
                compressed_len as i32,
                topk as i32,
                get_cuda_ptr(positions)? as *const i64,
                ratio as i32,
                offset as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("indexer_topk_prefill_from_pos CUDA error: {}", ret);
        }
        Ok(topk_idxs)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            scores,
            positions,
            seq_len,
            compressed_len,
            topk,
            ratio,
            offset,
        );
        candle_core::bail!("indexer_topk_prefill_from_pos requires cuda feature")
    }
}

/// Per-query ring-buffer window indices for (possibly continued) prefill.
pub fn window_topk_indices_prefill_from_pos(
    positions: &Tensor,
    window_size: usize,
    seq_len: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let out = Tensor::zeros((seq_len, window_size), DType::U32, positions.device())?;
        let stream = get_cuda_stream(positions.device())?;
        let ret = unsafe {
            kernels::ffi::ds_window_topk_indices_prefill_from_pos(
                get_cuda_mut_ptr(&out)? as *mut i32,
                get_cuda_ptr(positions)? as *const i64,
                seq_len as i32,
                window_size as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("window_topk_indices_prefill_from_pos CUDA error: {}", ret);
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (positions, window_size, seq_len);
        candle_core::bail!("window_topk_indices_prefill_from_pos requires cuda feature")
    }
}

/// Chrono-gather window topk for continued prefill (vLLM layout).
///
/// Workspace KV is chronological with absolute position `gather_start` at index 0.
/// Returns `[seq_len, window_size]` I32 indices into that gather buffer (-1 pad).
pub fn window_topk_indices_chrono_from_pos(
    positions: &Tensor,
    window_size: usize,
    seq_len: usize,
    gather_start: usize,
    gather_len: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        if gather_len == 0 || window_size == 0 || seq_len == 0 {
            return Tensor::zeros(
                (seq_len, window_size.max(1)),
                DType::U32,
                positions.device(),
            );
        }
        let out = Tensor::zeros((seq_len, window_size), DType::U32, positions.device())?;
        let stream = get_cuda_stream(positions.device())?;
        let ret = unsafe {
            kernels::ffi::ds_window_topk_indices_chrono_from_pos(
                get_cuda_mut_ptr(&out)? as *mut i32,
                get_cuda_ptr(positions)? as *const i64,
                seq_len as i32,
                window_size as i32,
                gather_start as i32,
                gather_len as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("window_topk_indices_chrono_from_pos CUDA error: {}", ret);
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (positions, window_size, seq_len, gather_start, gather_len);
        candle_core::bail!("window_topk_indices_chrono_from_pos requires cuda feature")
    }
}

/// Per-query compressed-cache indices for (possibly continued) prefill.
pub fn compress_topk_indices_prefill_from_pos(
    positions: &Tensor,
    compressed: usize,
    offset: usize,
    ratio: usize,
    seq_len: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let out = Tensor::zeros((seq_len, compressed), DType::U32, positions.device())?;
        let stream = get_cuda_stream(positions.device())?;
        let ret = unsafe {
            kernels::ffi::ds_compress_topk_indices_prefill_from_pos(
                get_cuda_mut_ptr(&out)? as *mut i32,
                get_cuda_ptr(positions)? as *const i64,
                seq_len as i32,
                compressed as i32,
                offset as i32,
                ratio as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("compress_topk_indices_prefill_from_pos CUDA error: {}", ret);
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (positions, compressed, offset, ratio, seq_len);
        candle_core::bail!("compress_topk_indices_prefill_from_pos requires cuda feature")
    }
}

/// Batched ring-buffer write of prefill token KV rows.
pub fn write_window_rows_from_pos(
    cache: &Tensor,
    rows: &Tensor,
    positions: &Tensor,
    window_size: usize,
    head_dim: usize,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let seq_len = rows.dim(0)?;
        let stream = get_cuda_stream(cache.device())?;
        let ret = unsafe {
            kernels::ffi::ds_write_window_rows_from_pos(
                get_cuda_mut_ptr(cache)?,
                get_cuda_ptr(rows)?,
                get_cuda_ptr(positions)? as *const i64,
                seq_len as i32,
                window_size as i32,
                head_dim as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("write_window_rows_from_pos CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (cache, rows, positions, window_size, head_dim);
        candle_core::bail!("write_window_rows_from_pos requires cuda feature")
    }
}

/// Gather `n` chronological rows from a ring cache into a contiguous buffer.
///
/// `out[i] = cache[(start_abs + i) % window_size]`.
pub fn gather_ring_chrono(
    cache: &Tensor,
    start_abs: usize,
    n: usize,
    window_size: usize,
    head_dim: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        if n == 0 {
            return Tensor::zeros((0, head_dim), DType::BF16, cache.device());
        }
        let out = Tensor::zeros((n, head_dim), DType::BF16, cache.device())?;
        let stream = get_cuda_stream(cache.device())?;
        let ret = unsafe {
            kernels::ffi::ds_gather_ring_chrono(
                get_cuda_mut_ptr(&out)?,
                get_cuda_ptr(cache)?,
                start_abs as i32,
                n as i32,
                window_size as i32,
                head_dim as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("gather_ring_chrono CUDA error: {}", ret);
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (cache, start_abs, n, window_size, head_dim);
        candle_core::bail!("gather_ring_chrono requires cuda feature")
    }
}

/// Continued-prefill overlap (ratio=4) compressor epilogue.
pub fn compressor_overlap_prefill_cont(
    x: &Tensor,
    wkv: &Tensor,
    wgate: &Tensor,
    ape: &Tensor,
    norm: &Tensor,
    state_kv: &Tensor,
    state_scores: &Tensor,
    seq_len: usize,
    chunk_start: usize,
    head_dim: usize,
    bulk_rows: usize,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        let scores = compressor_bf16_linear_f32(x, wgate, seq_len, x.dim(1)?, 2 * head_dim)?;
        let values = compressor_bf16_linear_f32(x, wkv, seq_len, x.dim(1)?, 2 * head_dim)?;
        let weighted = Tensor::zeros((bulk_rows, head_dim), DType::F32, x.device())?;
        let out = Tensor::zeros((bulk_rows, head_dim), DType::BF16, x.device())?;
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_compressor_overlap_prefill_cont_epilogue(
                get_cuda_ptr(&scores)? as *const f32,
                get_cuda_ptr(&values)? as *const f32,
                get_cuda_ptr(ape)? as *const f32,
                get_cuda_ptr(norm)?,
                get_cuda_mut_ptr(&weighted)? as *mut f32,
                get_cuda_mut_ptr(&out)?,
                get_cuda_ptr(state_kv)? as *const f32,
                get_cuda_ptr(state_scores)? as *const f32,
                bulk_rows as i32,
                seq_len as i32,
                chunk_start as i32,
                head_dim as i32,
                eps,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("compressor_overlap_prefill_cont CUDA error: {}", ret);
        }
        Ok((weighted, out))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            wkv,
            wgate,
            ape,
            norm,
            state_kv,
            state_scores,
            seq_len,
            chunk_start,
            head_dim,
            bulk_rows,
            eps,
        );
        candle_core::bail!("compressor_overlap_prefill_cont requires cuda feature")
    }
}

/// Continued-prefill non-overlap (ratio>4) compressor epilogue.
pub fn compressor_nonoverlap_prefill_cont(
    x: &Tensor,
    wkv: &Tensor,
    wgate: &Tensor,
    ape: &Tensor,
    norm: &Tensor,
    state_kv: &Tensor,
    state_scores: &Tensor,
    seq_len: usize,
    chunk_start: usize,
    head_dim: usize,
    ratio: usize,
    bulk_rows: usize,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        let scores = compressor_bf16_linear_f32(x, wgate, seq_len, x.dim(1)?, head_dim)?;
        let values = compressor_bf16_linear_f32(x, wkv, seq_len, x.dim(1)?, head_dim)?;
        let weighted = Tensor::zeros((bulk_rows, head_dim), DType::F32, x.device())?;
        let out = Tensor::zeros((bulk_rows, head_dim), DType::BF16, x.device())?;
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_compressor_nonoverlap_prefill_cont_epilogue(
                get_cuda_ptr(&scores)? as *const f32,
                get_cuda_ptr(&values)? as *const f32,
                get_cuda_ptr(ape)? as *const f32,
                get_cuda_ptr(norm)?,
                get_cuda_mut_ptr(&weighted)? as *mut f32,
                get_cuda_mut_ptr(&out)?,
                get_cuda_ptr(state_kv)? as *const f32,
                get_cuda_ptr(state_scores)? as *const f32,
                bulk_rows as i32,
                seq_len as i32,
                chunk_start as i32,
                head_dim as i32,
                ratio as i32,
                eps,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("compressor_nonoverlap_prefill_cont CUDA error: {}", ret);
        }
        Ok((weighted, out))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            wkv,
            wgate,
            ape,
            norm,
            state_kv,
            state_scores,
            seq_len,
            chunk_start,
            head_dim,
            ratio,
            bulk_rows,
            eps,
        );
        candle_core::bail!("compressor_nonoverlap_prefill_cont requires cuda feature")
    }
}

/// Top-k selection from indexer scores (prefill).
///
/// scores: [seq_len, compressed_len] F32
/// Returns: [seq_len, topk] I32 indices into compressed KV
pub fn indexer_topk_prefill(
    scores: &Tensor,
    seq_len: usize,
    compressed_len: usize,
    topk: usize,
    ratio: usize,
    offset: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let topk_idxs = Tensor::zeros((seq_len, topk), DType::U32, scores.device())?;
        let stream = get_cuda_stream(scores.device())?;
        let ret = unsafe {
            kernels::ffi::ds_indexer_topk_prefill(
                get_cuda_ptr(scores)? as *const f32,
                get_cuda_mut_ptr(&topk_idxs)? as *mut i32,
                seq_len as i32,
                compressed_len as i32,
                topk as i32,
                ratio as i32,
                offset as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("indexer_topk_prefill CUDA error: {}", ret);
        }
        Ok(topk_idxs)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (scores, seq_len, compressed_len, topk, ratio, offset);
        candle_core::bail!("indexer_topk_prefill requires cuda feature")
    }
}

/// Top-k selection from indexer scores (decode, single token).
pub fn indexer_topk_decode_into(
    scores: &Tensor,
    compressed_len: usize,
    topk: usize,
    offset: usize,
    topk_idxs: &Tensor,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let stream = get_cuda_stream(scores.device())?;
        let ret = unsafe {
            kernels::ffi::ds_indexer_topk_decode(
                get_cuda_ptr(scores)? as *const f32,
                get_cuda_mut_ptr(topk_idxs)? as *mut i32,
                compressed_len as i32,
                topk as i32,
                offset as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("indexer_topk_decode CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (scores, compressed_len, topk, offset, topk_idxs);
        candle_core::bail!("indexer_topk_decode requires cuda feature")
    }
}

/// Top-k selection from indexer scores (decode, single token).
///
/// scores: [compressed_len] F32
/// Returns: [topk] I32 indices
pub fn indexer_topk_decode(
    scores: &Tensor,
    compressed_len: usize,
    topk: usize,
    offset: usize,
) -> Result<Tensor> {
    let topk_idxs = Tensor::zeros(topk, DType::U32, scores.device())?;
    indexer_topk_decode_into(scores, compressed_len, topk, offset, &topk_idxs)?;
    Ok(topk_idxs)
}

/// Generate window-based top-k indices for prefill.
///
/// Returns: [seq_len, topk] I32 — sliding window indices into KV cache
pub fn window_topk_indices(
    seq_len: usize,
    window_size: usize,
    topk: usize,
    device: &Device,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let out = Tensor::zeros((seq_len, topk), DType::U32, device)?;
        let stream = get_cuda_stream(device)?;
        let ret = unsafe {
            kernels::ffi::ds_window_topk_indices(
                get_cuda_mut_ptr(&out)? as *mut i32,
                seq_len as i32,
                window_size as i32,
                topk as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("window_topk_indices CUDA error: {}", ret);
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (seq_len, window_size, topk, device);
        candle_core::bail!("window_topk_indices requires cuda feature")
    }
}

/// Generate the fixed-width ring-buffer indices for one decode token entirely
/// on the device, including `-1` padding before the window fills.
pub fn window_topk_indices_decode(
    start_pos: usize,
    window_size: usize,
    device: &Device,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let out = Tensor::zeros((1, window_size), DType::U32, device)?;
        let stream = get_cuda_stream(device)?;
        let ret = unsafe {
            kernels::ffi::ds_window_topk_indices_decode(
                get_cuda_mut_ptr(&out)? as *mut i32,
                start_pos as i32,
                window_size as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("window_topk_indices_decode CUDA error: {}", ret);
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (start_pos, window_size, device);
        candle_core::bail!("window_topk_indices_decode requires cuda feature")
    }
}

/// CUDA-graph safe window topk: reads `start_pos` from GPU `positions[0]`.
pub fn window_topk_indices_decode_from_pos_into(
    positions: &Tensor,
    window_size: usize,
    out: &Tensor,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let stream = get_cuda_stream(positions.device())?;
        let ret = unsafe {
            kernels::ffi::ds_window_topk_indices_decode_from_pos(
                get_cuda_mut_ptr(out)? as *mut i32,
                get_cuda_ptr(positions)?,
                window_size as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("window_topk_indices_decode_from_pos CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (positions, window_size, out);
        candle_core::bail!("window_topk_indices_decode_from_pos requires cuda feature")
    }
}

/// CUDA-graph safe window topk: reads `start_pos` from GPU `positions[0]`.
pub fn window_topk_indices_decode_from_pos(
    positions: &Tensor,
    window_size: usize,
) -> Result<Tensor> {
    let out = Tensor::zeros((1, window_size), DType::U32, positions.device())?;
    window_topk_indices_decode_from_pos_into(positions, window_size, &out)?;
    Ok(out)
}

/// Write one decode KV token into the sparse cache ring buffer using GPU position.
pub fn write_kv_row_from_pos(
    cache: &Tensor,
    token: &Tensor,
    positions: &Tensor,
    window_size: usize,
    head_dim: usize,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let stream = get_cuda_stream(cache.device())?;
        let ret = unsafe {
            kernels::ffi::ds_write_kv_row_from_pos(
                get_cuda_mut_ptr(cache)?,
                get_cuda_ptr(token)?,
                get_cuda_ptr(positions)?,
                window_size as i32,
                head_dim as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("ds_write_kv_row_from_pos CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (cache, token, positions, window_size, head_dim);
        candle_core::bail!("write_kv_row_from_pos requires cuda feature")
    }
}

/// Write compressed row into sparse cache when `(pos+1) % ratio == 0`.
pub fn write_compressed_row_from_pos(
    cache: &Tensor,
    row: &Tensor,
    positions: &Tensor,
    window_size: usize,
    head_dim: usize,
    ratio: usize,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let stream = get_cuda_stream(cache.device())?;
        let ret = unsafe {
            kernels::ffi::ds_write_compressed_row_from_pos(
                get_cuda_mut_ptr(cache)?,
                get_cuda_ptr(row)?,
                get_cuda_ptr(positions)?,
                window_size as i32,
                head_dim as i32,
                ratio as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("ds_write_compressed_row_from_pos CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (cache, row, positions, window_size, head_dim, ratio);
        candle_core::bail!("write_compressed_row_from_pos requires cuda feature")
    }
}

/// Write indexer compressed row at `pos // ratio` when on ratio boundary.
pub fn write_indexer_row_from_pos(
    cache: &Tensor,
    row: &Tensor,
    positions: &Tensor,
    head_dim: usize,
    ratio: usize,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let stream = get_cuda_stream(cache.device())?;
        let ret = unsafe {
            kernels::ffi::ds_write_indexer_row_from_pos(
                get_cuda_mut_ptr(cache)?,
                get_cuda_ptr(row)?,
                get_cuda_ptr(positions)?,
                head_dim as i32,
                ratio as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("ds_write_indexer_row_from_pos CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (cache, row, positions, head_dim, ratio);
        candle_core::bail!("write_indexer_row_from_pos requires cuda feature")
    }
}

/// Generate compressed block top-k indices for prefill.
///
/// Returns: [seq_len, compressed] I32
pub fn compress_topk_indices(
    seq_len: usize,
    compressed: usize,
    ratio: usize,
    offset: usize,
    device: &Device,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let out = Tensor::zeros((seq_len, compressed), DType::U32, device)?;
        let stream = get_cuda_stream(device)?;
        let ret = unsafe {
            kernels::ffi::ds_compress_topk_indices(
                get_cuda_mut_ptr(&out)? as *mut i32,
                seq_len as i32,
                compressed as i32,
                ratio as i32,
                offset as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("compress_topk_indices CUDA error: {}", ret);
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (seq_len, compressed, ratio, offset, device);
        candle_core::bail!("compress_topk_indices requires cuda feature")
    }
}

/// Generate contiguous compressed-cache indices for one decode token on GPU.
pub fn compress_topk_indices_decode(
    compressed: usize,
    offset: usize,
    device: &Device,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        let out = Tensor::zeros((1, compressed), DType::U32, device)?;
        let stream = get_cuda_stream(device)?;
        let ret = unsafe {
            kernels::ffi::ds_compress_topk_indices_decode(
                get_cuda_mut_ptr(&out)? as *mut i32,
                compressed as i32,
                offset as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("compress_topk_indices_decode CUDA error: {}", ret);
        }
        Ok(out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (compressed, offset, device);
        candle_core::bail!("compress_topk_indices_decode requires cuda feature")
    }
}

/// Graph-safe compressed topk indices with validity derived from GPU position.
pub fn compress_topk_indices_decode_from_pos_into(
    positions: &Tensor,
    compressed: usize,
    offset: usize,
    ratio: usize,
    out: &Tensor,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let stream = get_cuda_stream(positions.device())?;
        let ret = unsafe {
            kernels::ffi::ds_compress_topk_indices_decode_from_pos(
                get_cuda_mut_ptr(out)? as *mut i32,
                get_cuda_ptr(positions)?,
                compressed as i32,
                offset as i32,
                ratio as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("compress_topk_indices_decode_from_pos CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (positions, compressed, offset, ratio, out);
        candle_core::bail!("compress_topk_indices_decode_from_pos requires cuda feature")
    }
}

/// Graph-safe compressed topk indices with validity derived from GPU position.
pub fn compress_topk_indices_decode_from_pos(
    positions: &Tensor,
    compressed: usize,
    offset: usize,
    ratio: usize,
) -> Result<Tensor> {
    let out = Tensor::zeros((1, compressed), DType::U32, positions.device())?;
    compress_topk_indices_decode_from_pos_into(positions, compressed, offset, ratio, &out)?;
    Ok(out)
}

pub fn concat_topk_indices_into(
    a: &Tensor,
    b: &Tensor,
    seq_len: usize,
    a_topk: usize,
    b_topk: usize,
    out: &Tensor,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let stream = get_cuda_stream(a.device())?;
        let ret = unsafe {
            kernels::ffi::ds_concat_topk_indices(
                get_cuda_ptr(a)? as *const i32,
                get_cuda_ptr(b)? as *const i32,
                get_cuda_mut_ptr(out)? as *mut i32,
                seq_len as i32,
                a_topk as i32,
                b_topk as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("concat_topk_indices CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (a, b, seq_len, a_topk, b_topk, out);
        candle_core::bail!("concat_topk_indices requires cuda feature")
    }
}

/// Concatenate two top-k index arrays along the topk dimension.
///
/// a: [seq_len, a_topk] I32, b: [seq_len, b_topk] I32
/// Returns: [seq_len, a_topk + b_topk] I32
pub fn concat_topk_indices(
    a: &Tensor,
    b: &Tensor,
    seq_len: usize,
    a_topk: usize,
    b_topk: usize,
) -> Result<Tensor> {
    let out = Tensor::zeros((seq_len, a_topk + b_topk), DType::U32, a.device())?;
    concat_topk_indices_into(a, b, seq_len, a_topk, b_topk, &out)?;
    Ok(out)
}

// ============================================================================
// Attention utility kernels
// ============================================================================

/// Returns whether **both** FlashMLA (SM90) and FlashInfer SM120 sparse MLA
/// fast paths are enabled. The custom BF16 kernel is the default because it
/// is the precision reference for V4's request-isolated state. Set
/// `XINFER_ENABLE_FLASHMLA=1` (or `true`) to allow accelerated paths for
/// supported shapes; leave it unset for the BF16 fallback.
pub fn flash_sparse_mla_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("XINFER_ENABLE_FLASHMLA")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

/// Sparse indexed attention (works for both prefill and decode).
///
/// q: [seq_len, num_heads, head_dim] BF16
/// kv: [kv_len, head_dim] BF16 (shared across heads)
/// attn_sink: [num_heads] F32
/// topk_idxs: [seq_len, topk] I32 (-1 = invalid/skip)
/// Returns: [seq_len, num_heads, head_dim] BF16
///
/// Uses the precision-preserving custom BF16 kernel by default. FlashMLA
/// (SM90) and FlashInfer SM120 can be explicitly opted into with
/// `XINFER_ENABLE_FLASHMLA=1` when their workloads have been validated;
/// unsupported shapes fall back to BF16.
#[derive(Clone, Copy, Debug)]
pub struct FlashInferSm120Layout {
    /// Number of rows in the main SWA segment.
    pub window_len: usize,
    /// Unified-cache offset of the compressed segment. `None` is valid only
    /// when there is no compressed segment; the caller must still explicitly
    /// opt into the SM120 decode ABI.
    pub compressed_offset: Option<usize>,
}

pub fn sparse_attention_into(
    q: &Tensor,
    kv: &Tensor,
    attn_sink: &Tensor,
    topk_idxs: &Tensor,
    out: &Tensor,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    kv_len: usize,
    topk: usize,
    softmax_scale: f32,
) -> Result<()> {
    sparse_attention_into_with_sm120_layout(
        q,
        kv,
        attn_sink,
        topk_idxs,
        out,
        seq_len,
        num_heads,
        head_dim,
        kv_len,
        topk,
        softmax_scale,
        None,
    )
}

/// Sparse indexed attention with explicit permission and layout metadata for
/// the FlashInfer SM120 decode ABI.
///
/// SM120 is decode-only and expects a canonical `[128-row SWA | compressed]`
/// layout. Passing `None` keeps that path disabled while leaving the SM90
/// FlashMLA and BF16 paths unchanged.
pub fn sparse_attention_into_with_sm120_layout(
    q: &Tensor,
    kv: &Tensor,
    attn_sink: &Tensor,
    topk_idxs: &Tensor,
    out: &Tensor,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    kv_len: usize,
    topk: usize,
    softmax_scale: f32,
    sm120_layout: Option<FlashInferSm120Layout>,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let stream = get_cuda_stream(q.device())?;
        let flash_sparse_enabled = flash_sparse_mla_enabled();

        // Fast path: FlashMLA SM90 sparse (FP8 decode / BF16 prefill).
        // Prefill requires topk % 128 == 0; decode requires topk % 64 == 0.
        // Decode must not H2D/cat: only pass through when already aligned
        // (DSV4 decode topk = window + index_topk is typically 128+512=640).
        if flash_sparse_enabled
            && head_dim == 512
            && unsafe { kernels::ffi::flashmla_dsv4_supported(num_heads as i32) } != 0
        {
            let align = if seq_len > 1 { 128 } else { 64 };
            let aligned_topk = ((topk + align - 1) / align) * align;
            let flashmla_result = if aligned_topk == topk {
                sparse_attention_flashmla_into(
                    q,
                    kv,
                    attn_sink,
                    topk_idxs,
                    out,
                    seq_len,
                    num_heads,
                    kv_len,
                    topk,
                    softmax_scale,
                    stream,
                )
            } else if seq_len == 1 {
                // Decode under CUDA graph cannot allocate / H2D — fall back.
                Err(candle_core::Error::Msg(format!(
                    "flashmla decode topk {topk} not aligned to {align}"
                )))
            } else {
                // Prefill (eager): pad with -1 via H2D once.
                let fill =
                    Tensor::full(u32::MAX, (seq_len, aligned_topk - topk), topk_idxs.device())?;
                let fill = if topk_idxs.dtype() == DType::U32 {
                    fill
                } else {
                    fill.to_dtype(topk_idxs.dtype())?
                };
                let joined = Tensor::cat(&[topk_idxs, &fill], 1)?.contiguous()?;
                sparse_attention_flashmla_into(
                    q,
                    kv,
                    attn_sink,
                    &joined,
                    out,
                    seq_len,
                    num_heads,
                    kv_len,
                    aligned_topk,
                    softmax_scale,
                    stream,
                )
            };
            match flashmla_result {
                Ok(()) => return Ok(()),
                Err(_) => {
                    // Fall through to FlashInfer SM120 / BF16.
                }
            }
        }

        // FlashInfer SM120 sparse decode. The model-owned cache remains BF16;
        // this path packs the active rows into the kernel's FP8 footer layout
        // on-device and uses the fixed 128-entry SWA segment plus the
        // optional compressed segment.
        let sm120_layout_ok = sm120_layout.is_some_and(|layout| {
            layout.window_len == 128
                && layout
                    .compressed_offset
                    .map_or(true, |compressed_offset| compressed_offset == 128)
        });
        if flash_sparse_enabled
            && sm120_layout_ok
            && seq_len == 1
            && head_dim == 512
            && topk >= 128
            // The CUDA wrapper owns the runtime SM12x check.  Keeping a
            // second host-side capability probe here made a valid SM120
            // build look unsupported when CUDA reported a different minor
            // revision.  Only reject shapes for which this translation unit
            // has no compiled specialization; a real launch error is kept
            // below and reported to the caller.
            && unsafe { kernels::ffi::flashinfer_dsv4_sparse_sm120_compiled() } != 0
        {
            match sparse_attention_flashinfer_sm120_into(
                q,
                kv,
                attn_sink,
                topk_idxs,
                out,
                num_heads,
                kv_len,
                topk,
                128,
                softmax_scale,
                stream,
            ) {
                Ok(()) => return Ok(()),
                Err(_) => {
                    // Fall back to the precision-preserving BF16 kernel.
                }
            }
        }

        // Small grids benefit from splitting QK across keys. Bound the
        // stream-ordered workspace to 2 MiB and keep prefill allocation-free.
        let scores = if head_dim == 512
            && seq_len.saturating_mul(num_heads) <= 128
            && (64..=4096).contains(&topk)
        {
            Some(unsafe { Tensor::empty_((seq_len, num_heads, topk), DType::F32, q.device())? })
        } else {
            None
        };
        let scratch = match &scores {
            Some(t) => get_cuda_mut_ptr(t)?.cast::<f32>(),
            None => std::ptr::null_mut(),
        };
        let ret = unsafe {
            kernels::ffi::ds_sparse_attn_dispatch(
                get_cuda_ptr(q)?,
                get_cuda_ptr(kv)?,
                get_cuda_ptr(attn_sink)? as *const core::ffi::c_void,
                get_cuda_ptr(topk_idxs)? as *const i32,
                get_cuda_mut_ptr(out)?,
                scratch,
                seq_len as i32,
                num_heads as i32,
                head_dim as i32,
                kv_len as i32,
                topk as i32,
                softmax_scale,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("sparse_attention CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            kv,
            attn_sink,
            topk_idxs,
            out,
            seq_len,
            num_heads,
            head_dim,
            kv_len,
            topk,
            softmax_scale,
            sm120_layout,
        );
        candle_core::bail!("sparse_attention requires cuda feature")
    }
}

/// FlashMLA MODEL1 sparse FP8 only instantiates h_q ∈ {64, 128}. Match SGLang:
/// pad local TP heads up to 64 when they fit.
#[cfg(feature = "cuda")]
fn flashmla_padded_heads(num_heads: usize) -> Option<usize> {
    if num_heads == 0 {
        None
    } else if num_heads <= 64 {
        Some(64)
    } else if num_heads == 128 {
        Some(128)
    } else {
        None
    }
}

#[cfg(feature = "cuda")]
struct FlashMlaWs {
    tile_meta: Option<Tensor>,
    num_splits: Option<Tensor>,
    lse_accum: Option<Tensor>,
    o_accum: Option<Tensor>,
    lse: Option<Tensor>,
    kv_fp8: Option<Tensor>,
    topk_idxs_pad: Option<Tensor>,
    topk_fill: Option<Tensor>,
    max_logits: Option<Tensor>,
    q_pad: Option<Tensor>,
    out_pad: Option<Tensor>,
    sink_pad: Option<Tensor>,
    decode_kv_len: usize,
    decode_topk: usize,
    decode_pad_h: usize,
    logged: bool,
    prefill_logged: bool,
}

#[cfg(feature = "cuda")]
fn flashmla_ws() -> std::sync::MutexGuard<'static, Option<FlashMlaWs>> {
    use std::sync::Mutex;
    static WS: Mutex<Option<FlashMlaWs>> = Mutex::new(None);
    WS.lock().unwrap()
}

/// Pre-allocate FlashMLA decode workspaces for CUDA graph capture.
///
/// Must run **outside** stream capture. After this, decode (`seq_len==1`) must
/// not allocate, perform H2D/D2H, or synchronize.
#[cfg(feature = "cuda")]
pub fn prewarm_flashmla_decode(
    device: &Device,
    num_heads: usize,
    topk: usize,
    kv_len: usize,
) -> Result<()> {
    if !flash_sparse_mla_enabled() {
        return Ok(());
    }
    let pad_h = flashmla_padded_heads(num_heads).ok_or_else(|| {
        candle_core::Error::Msg(format!("flashmla unsupported local head count {num_heads}"))
    })?;
    let align = 64usize;
    let aligned_topk = ((topk.max(1) + align - 1) / align) * align;
    let page_block_size = ((kv_len.max(1) + 63) / 64 * 64).max(64);
    let bytes_per_token = unsafe { kernels::ffi::flashmla_dsv4_bytes_per_token() } as usize;
    let fp8_elems = page_block_size * bytes_per_token;

    let mut num_sm_parts: i32 = 0;
    let mut tile_bytes: usize = 0;
    let mut splits_bytes: usize = 0;
    let mut lse_accum_bytes: usize = 0;
    let mut o_accum_bytes: usize = 0;
    let ret = unsafe {
        kernels::ffi::flashmla_dsv4_decode_workspace_bytes(
            1,
            1,
            pad_h as i32,
            &mut num_sm_parts,
            &mut tile_bytes,
            &mut splits_bytes,
            &mut lse_accum_bytes,
            &mut o_accum_bytes,
        )
    };
    if ret != 0 || num_sm_parts <= 0 {
        candle_core::bail!("flashmla prewarm workspace query failed: {}", ret);
    }

    let mut guard = flashmla_ws();
    let ws = guard.get_or_insert_with(|| FlashMlaWs {
        tile_meta: None,
        num_splits: None,
        lse_accum: None,
        o_accum: None,
        lse: None,
        kv_fp8: None,
        topk_idxs_pad: None,
        topk_fill: None,
        max_logits: None,
        q_pad: None,
        out_pad: None,
        sink_pad: None,
        decode_kv_len: 0,
        decode_topk: 0,
        decode_pad_h: 0,
        logged: false,
        prefill_logged: false,
    });

    if ws.q_pad.as_ref().map(|t| t.elem_count()).unwrap_or(0) < pad_h * 512 {
        ws.q_pad = Some(Tensor::zeros((1, pad_h, 512), DType::BF16, device)?);
    }
    if ws.out_pad.as_ref().map(|t| t.elem_count()).unwrap_or(0) < pad_h * 512 {
        ws.out_pad = Some(Tensor::zeros((1, pad_h, 512), DType::BF16, device)?);
    }
    if ws.sink_pad.as_ref().map(|t| t.elem_count()).unwrap_or(0) < pad_h {
        ws.sink_pad = Some(Tensor::zeros((pad_h,), DType::F32, device)?);
    }
    if ws.kv_fp8.as_ref().map(|t| t.elem_count()).unwrap_or(0) < fp8_elems {
        ws.kv_fp8 = Some(Tensor::zeros((fp8_elems,), DType::U8, device)?);
    }
    if ws.lse.as_ref().map(|t| t.elem_count()).unwrap_or(0) < pad_h {
        ws.lse = Some(Tensor::zeros((1, 1, pad_h), DType::F32, device)?);
    }
    let tile_elems = tile_bytes / 4;
    if ws.tile_meta.as_ref().map(|t| t.elem_count()).unwrap_or(0) < tile_elems {
        ws.tile_meta = Some(Tensor::zeros((tile_elems,), DType::U32, device)?);
    }
    let split_elems = splits_bytes / 4;
    if ws.num_splits.as_ref().map(|t| t.elem_count()).unwrap_or(0) < split_elems {
        ws.num_splits = Some(Tensor::zeros((split_elems,), DType::U32, device)?);
    }
    let lse_acc_elems = lse_accum_bytes / 4;
    if ws.lse_accum.as_ref().map(|t| t.elem_count()).unwrap_or(0) < lse_acc_elems {
        ws.lse_accum = Some(Tensor::zeros((lse_acc_elems,), DType::F32, device)?);
    }
    let o_acc_elems = o_accum_bytes / 4;
    if ws.o_accum.as_ref().map(|t| t.elem_count()).unwrap_or(0) < o_acc_elems {
        ws.o_accum = Some(Tensor::zeros((o_acc_elems,), DType::F32, device)?);
    }
    if ws
        .topk_idxs_pad
        .as_ref()
        .map(|t| t.dim(1).unwrap_or(0))
        .unwrap_or(0)
        < aligned_topk
    {
        ws.topk_idxs_pad = Some(Tensor::zeros((1, aligned_topk), DType::U32, device)?);
    }
    if ws.topk_fill.as_ref().map(|t| t.elem_count()).unwrap_or(0) < aligned_topk {
        ws.topk_fill = Some(Tensor::full(u32::MAX, (aligned_topk,), device)?);
    }

    ws.decode_kv_len = kv_len.max(1);
    ws.decode_topk = aligned_topk;
    ws.decode_pad_h = pad_h;
    if !ws.logged {
        tracing::info!(
            "[FlashMLA] SM90 sparse decode prewarmed (local_heads={num_heads}, pad_heads={pad_h}, topk={aligned_topk}, kv_len={})",
            ws.decode_kv_len
        );
        ws.logged = true;
    }
    device.synchronize()?;
    Ok(())
}

#[cfg(not(feature = "cuda"))]
pub fn prewarm_flashmla_decode(
    _device: &Device,
    _num_heads: usize,
    _topk: usize,
    _kv_len: usize,
) -> Result<()> {
    Ok(())
}

#[cfg(feature = "cuda")]
fn flashinfer_sm120_num_splits(kernel_topk: usize) -> usize {
    (kernel_topk + 63) / 64
}

#[cfg(feature = "cuda")]
struct FlashInferSm120Ws {
    kv_fp8: Option<Tensor>,
    mid_out: Option<Tensor>,
    mid_lse: Option<Tensor>,
    out_lse: Option<Tensor>,
    topk_length: Option<Tensor>,
    extra_indices: Option<Tensor>,
    extra_topk_length: Option<Tensor>,
    decode_kv_len: usize,
    decode_kernel_topk: usize,
    decode_num_heads: usize,
    logged: bool,
    active_logged: bool,
}

#[cfg(feature = "cuda")]
fn flashinfer_sm120_ws() -> std::sync::MutexGuard<'static, Option<FlashInferSm120Ws>> {
    use std::sync::Mutex;
    static WS: Mutex<Option<FlashInferSm120Ws>> = Mutex::new(None);
    WS.lock().unwrap()
}

/// Pre-allocate FlashInfer SM120 sparse decode workspaces (grow-only).
///
/// Safe to call on non-SM120 builds/GPUs — no-ops when the kernel is unsupported.
#[cfg(feature = "cuda")]
pub fn prewarm_flashinfer_sm120_decode(
    device: &Device,
    num_heads: usize,
    topk: usize,
    kv_len: usize,
) -> Result<()> {
    if !flash_sparse_mla_enabled() {
        return Ok(());
    }
    // SM120 DSV4 uses the official two-segment ABI: fixed 128-token SWA
    // segment plus an optional compressed segment.  `topk` is the logical
    // combined width used by the model.
    if topk < 128 {
        return Ok(());
    }
    let kernel_topk = 128usize;
    if unsafe {
        kernels::ffi::flashinfer_dsv4_sparse_sm120_supported(num_heads as i32, kernel_topk as i32)
    } == 0
    {
        return Ok(());
    }

    let page_block_size = 64usize;
    let num_pages = (kv_len.max(1) + page_block_size - 1) / page_block_size;
    let bytes_per_token = unsafe { kernels::ffi::ds_fp8_kv_bytes_per_token() } as usize;
    let fp8_elems = num_pages * page_block_size * bytes_per_token;
    let num_splits =
        flashinfer_sm120_num_splits(kernel_topk) + flashinfer_sm120_num_splits(topk - 128);

    let mut guard = flashinfer_sm120_ws();
    let ws = guard.get_or_insert_with(|| FlashInferSm120Ws {
        kv_fp8: None,
        mid_out: None,
        mid_lse: None,
        out_lse: None,
        topk_length: None,
        extra_indices: None,
        extra_topk_length: None,
        decode_kv_len: 0,
        decode_kernel_topk: 0,
        decode_num_heads: 0,
        logged: false,
        active_logged: false,
    });

    if ws.kv_fp8.as_ref().map(|t| t.elem_count()).unwrap_or(0) < fp8_elems {
        ws.kv_fp8 = Some(Tensor::zeros((fp8_elems,), DType::U8, device)?);
    }
    let mid_ok = ws
        .mid_out
        .as_ref()
        .is_some_and(|t| t.dim(1).unwrap_or(0) == num_heads && t.dim(2).unwrap_or(0) == num_splits);
    if !mid_ok {
        ws.mid_out = Some(Tensor::zeros(
            (1, num_heads, num_splits, 512),
            DType::BF16,
            device,
        )?);
    }
    let mid_lse_ok = ws
        .mid_lse
        .as_ref()
        .is_some_and(|t| t.dim(1).unwrap_or(0) == num_heads && t.dim(2).unwrap_or(0) == num_splits);
    if !mid_lse_ok {
        ws.mid_lse = Some(Tensor::zeros(
            (1, num_heads, num_splits),
            DType::F32,
            device,
        )?);
    }
    if ws.out_lse.as_ref().map(|t| t.elem_count()).unwrap_or(0) < num_heads {
        ws.out_lse = Some(Tensor::zeros((1, num_heads), DType::F32, device)?);
    }
    if ws.topk_length.as_ref().map(|t| t.elem_count()).unwrap_or(0) < 1 {
        ws.topk_length = Some(Tensor::zeros((1,), DType::U32, device)?);
    }
    let extra_topk = topk - 128;
    if extra_topk > 0
        && ws
            .extra_indices
            .as_ref()
            .map(|t| t.dim(1).unwrap_or(0))
            .unwrap_or(0)
            < extra_topk
    {
        ws.extra_indices = Some(Tensor::zeros((1, extra_topk), DType::U32, device)?);
    }
    if extra_topk > 0
        && ws
            .extra_topk_length
            .as_ref()
            .map(|t| t.elem_count())
            .unwrap_or(0)
            < 1
    {
        ws.extra_topk_length = Some(Tensor::zeros((1,), DType::U32, device)?);
    }

    ws.decode_kv_len = kv_len.max(1);
    ws.decode_kernel_topk = kernel_topk;
    ws.decode_num_heads = num_heads;
    if !ws.logged {
        tracing::info!(
            "[FlashInfer] SM120 sparse decode prewarmed (local_heads={num_heads}, swa_topk=128, extra_topk={}, kv_len={})",
            extra_topk,
            ws.decode_kv_len
        );
        ws.logged = true;
    }
    device.synchronize()?;
    Ok(())
}

#[cfg(not(feature = "cuda"))]
pub fn prewarm_flashinfer_sm120_decode(
    _device: &Device,
    _num_heads: usize,
    _topk: usize,
    _kv_len: usize,
) -> Result<()> {
    Ok(())
}

/// True when FlashInfer SM120 sparse decode is available for this shape.
pub fn flashinfer_sm120_sparse_available(num_heads: usize, topk: usize) -> bool {
    #[cfg(feature = "cuda")]
    {
        if !flash_sparse_mla_enabled() || topk < 128 {
            return false;
        }
        unsafe { kernels::ffi::flashinfer_dsv4_sparse_sm120_supported(num_heads as i32, 128) != 0 }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (num_heads, topk);
        false
    }
}

/// FlashInfer SM120 decode path: FP8 FOOTER pages with page_block_size=64.
#[cfg(feature = "cuda")]
fn sparse_attention_flashinfer_sm120_into(
    q: &Tensor,
    kv: &Tensor,
    attn_sink: &Tensor,
    topk_idxs: &Tensor,
    out: &Tensor,
    num_heads: usize,
    kv_len: usize,
    topk: usize,
    _kernel_topk: usize,
    softmax_scale: f32,
    stream: i64,
) -> Result<()> {
    let device = q.device();
    const SWA_TOPK: usize = 128;
    if topk < SWA_TOPK {
        candle_core::bail!("FlashInfer SM120 DSV4 requires at least {SWA_TOPK} sparse entries");
    }
    let extra_topk = topk - SWA_TOPK;
    // FlashInfer's fixed 64-token footer pages hold the packed BF16 cache and
    // the compressed segment is a view into the same allocation.
    let page_block_size = 64usize;
    if page_block_size != 64 {
        candle_core::bail!("FlashInfer SM120 FP8 cache page size must be 64");
    }
    let bytes_per_token = unsafe { kernels::ffi::ds_fp8_kv_bytes_per_token() } as usize;
    let fp8_elems = kv_len.max(1).div_ceil(page_block_size) * page_block_size * bytes_per_token;

    // Official FlashInfer SM120 DSV4 ABI: two independent streams, SWA and
    // compressed.  Keep the fixed SWA specialization and let the launcher
    // split the compressed stream into 64-entry chunks.
    let launch_topk = SWA_TOPK;
    let num_splits =
        flashinfer_sm120_num_splits(SWA_TOPK) + flashinfer_sm120_num_splits(extra_topk);

    // Grow workspaces if needed (DSV4 CUDA graphs are disabled; still avoid per-step alloc churn).
    {
        let mut guard = flashinfer_sm120_ws();
        let ws = guard.get_or_insert_with(|| FlashInferSm120Ws {
            kv_fp8: None,
            mid_out: None,
            mid_lse: None,
            out_lse: None,
            topk_length: None,
            extra_indices: None,
            extra_topk_length: None,
            decode_kv_len: 0,
            decode_kernel_topk: 0,
            decode_num_heads: 0,
            logged: false,
            active_logged: false,
        });
        if ws.kv_fp8.as_ref().map(|t| t.elem_count()).unwrap_or(0) < fp8_elems {
            ws.kv_fp8 = Some(Tensor::zeros((fp8_elems,), DType::U8, device)?);
        }
        // mid_* strides are `num_splits` from the launch args — require exact match.
        let mid_ok = ws.mid_out.as_ref().is_some_and(|t| {
            t.dim(1).unwrap_or(0) == num_heads && t.dim(2).unwrap_or(0) == num_splits
        });
        if !mid_ok {
            ws.mid_out = Some(Tensor::zeros(
                (1, num_heads, num_splits, 512),
                DType::BF16,
                device,
            )?);
        }
        let mid_lse_ok = ws.mid_lse.as_ref().is_some_and(|t| {
            t.dim(1).unwrap_or(0) == num_heads && t.dim(2).unwrap_or(0) == num_splits
        });
        if !mid_lse_ok {
            ws.mid_lse = Some(Tensor::zeros(
                (1, num_heads, num_splits),
                DType::F32,
                device,
            )?);
        }
        if ws.out_lse.as_ref().map(|t| t.elem_count()).unwrap_or(0) < num_heads
            || ws
                .out_lse
                .as_ref()
                .map(|t| t.dim(1).unwrap_or(0))
                .unwrap_or(0)
                != num_heads
        {
            ws.out_lse = Some(Tensor::zeros((1, num_heads), DType::F32, device)?);
        }
        if ws.topk_length.as_ref().map(|t| t.elem_count()).unwrap_or(0) < 1 {
            ws.topk_length = Some(Tensor::zeros((1,), DType::U32, device)?);
        }
        if extra_topk > 0
            && ws
                .extra_indices
                .as_ref()
                .map(|t| t.dim(1).unwrap_or(0))
                .unwrap_or(0)
                < extra_topk
        {
            ws.extra_indices = Some(Tensor::zeros((1, extra_topk), DType::U32, device)?);
        }
        if extra_topk > 0
            && ws
                .extra_topk_length
                .as_ref()
                .map(|t| t.elem_count())
                .unwrap_or(0)
                < 1
        {
            ws.extra_topk_length = Some(Tensor::zeros((1,), DType::U32, device)?);
        }
        ws.decode_kv_len = ws.decode_kv_len.max(kv_len.max(1));
        ws.decode_kernel_topk = launch_topk;
        ws.decode_num_heads = num_heads;
    }

    let mut guard = flashinfer_sm120_ws();
    let ws = guard
        .as_mut()
        .ok_or_else(|| candle_core::Error::Msg("flashinfer sm120 workspace missing".into()))?;

    let kv_fp8 = ws.kv_fp8.as_ref().unwrap().narrow(0, 0, fp8_elems)?;
    let mid_out = ws.mid_out.as_ref().unwrap();
    let mid_lse = ws.mid_lse.as_ref().unwrap();
    let out_lse = ws.out_lse.as_ref().unwrap();
    let topk_length = ws.topk_length.as_ref().unwrap();
    let extra_indices = ws.extra_indices.as_ref();
    let extra_topk_length = ws.extra_topk_length.as_ref();

    // Pack BF16 KV into multi-page FOOTER layout (page_block_size=64).
    let kv_2d = kv.reshape((kv_len, 512))?.contiguous()?;
    let ret = unsafe {
        kernels::ffi::ds_fp8_kv_pack_footer(
            get_cuda_ptr(&kv_2d)?,
            get_cuda_mut_ptr(&kv_fp8)?,
            kv_len as i32,
            page_block_size as i32,
            512,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("ds_fp8_kv_pack_footer error: {}", ret);
    }

    // The first 128 entries index the SWA region directly.  The compressed
    // entries in the model's unified index row include the SWA base offset;
    // convert only that small index vector to the local extra-cache ABI.  No
    // KV bytes are copied or repacked.
    let indices = topk_idxs.narrow(1, 0, launch_topk)?.contiguous()?;
    let indices = if indices.dtype() == DType::U32 {
        indices
    } else {
        indices.to_dtype(DType::U32)?
    };
    let extra_indices = if extra_topk > 0 {
        let src = topk_idxs.narrow(1, launch_topk, extra_topk)?.contiguous()?;
        let src = if src.dtype() == DType::U32 {
            src
        } else {
            src.to_dtype(DType::U32)?
        };
        let dst = extra_indices.ok_or_else(|| {
            candle_core::Error::Msg("FlashInfer SM120 extra-index workspace missing".into())
        })?;
        let ret = unsafe {
            kernels::ffi::ds_sparse_indices_to_local(
                get_cuda_ptr(&src)? as *const core::ffi::c_void,
                get_cuda_mut_ptr(dst)? as *mut core::ffi::c_void,
                extra_topk as i32,
                launch_topk as i32,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("ds_sparse_indices_to_local CUDA error: {ret}");
        }
        Some(dst)
    } else {
        None
    };

    // Main and extra top-k lengths are separate in the SM120 ABI.
    let tl = Tensor::full(launch_topk as u32, (1,), device)?;
    copy_contiguous_into(topk_length, &tl, 0)?;
    if extra_topk > 0 {
        let extra_tl = Tensor::full(extra_topk as u32, (1,), device)?;
        copy_contiguous_into(
            extra_topk_length.ok_or_else(|| {
                candle_core::Error::Msg("FlashInfer SM120 extra-length workspace missing".into())
            })?,
            &extra_tl,
            0,
        )?;
    }

    // The compressed pool starts after the two 64-token SWA pages in the
    // same native FP8 allocation.  This is a pointer view, not a cache copy.
    let extra_kv = if extra_topk > 0 {
        let base = get_cuda_ptr(&kv_fp8)? as *const u8;
        let byte_offset = (launch_topk / page_block_size) * page_block_size * bytes_per_token;
        Some(unsafe { base.add(byte_offset) as *const core::ffi::c_void })
    } else {
        None
    };

    let q_in = q.reshape((1, num_heads, 512))?.contiguous()?;
    let sink = attn_sink
        .reshape((num_heads,))?
        .to_dtype(DType::F32)?
        .contiguous()?;
    let out_in = out.reshape((1, num_heads, 512))?;

    let ret = unsafe {
        kernels::ffi::flashinfer_dsv4_sparse_decode_sm120(
            get_cuda_ptr(&q_in)?,
            get_cuda_ptr(&kv_fp8)?,
            get_cuda_ptr(&indices)? as *const i32,
            get_cuda_ptr(topk_length)? as *const i32,
            get_cuda_ptr(&sink)? as *const f32,
            get_cuda_mut_ptr(&out_in)?,
            get_cuda_mut_ptr(out_lse)? as *mut f32,
            get_cuda_mut_ptr(mid_out)?,
            get_cuda_mut_ptr(mid_lse)? as *mut f32,
            extra_kv.unwrap_or(std::ptr::null()),
            extra_indices
                .map(|t| get_cuda_ptr(t).map(|p| p as *const i32))
                .transpose()?
                .unwrap_or(std::ptr::null()),
            extra_topk_length
                .map(|t| get_cuda_ptr(t).map(|p| p as *const i32))
                .transpose()?
                .unwrap_or(std::ptr::null()),
            1, // num_tokens
            num_heads as i32,
            launch_topk as i32,
            num_splits as i32,
            page_block_size as i32,
            extra_topk as i32,
            page_block_size as i32,
            -1, // chunks_per_block_override (auto)
            softmax_scale,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("flashinfer sm120 sparse decode error: {}", ret);
    }
    if !ws.active_logged {
        tracing::info!(
            "[FlashInfer] SM120 sparse decode active (local_heads={num_heads}, swa_topk=128, extra_topk={extra_topk}, kv_len={kv_len})"
        );
        ws.active_logged = true;
    }
    Ok(())
}

/// FlashMLA SM90 path: BF16 prefill via sparse_fwd; FP8 FOOTER decode via sparse_fp8.
///
/// Decode (`seq_len == 1`): grow-only workspaces (eager-safe). Optional
/// [`prewarm_flashmla_decode`] avoids first-token alloc; required for CUDA
/// graph capture.
#[cfg(feature = "cuda")]
fn sparse_attention_flashmla_into(
    q: &Tensor,
    kv: &Tensor,
    attn_sink: &Tensor,
    topk_idxs: &Tensor,
    out: &Tensor,
    seq_len: usize,
    num_heads: usize,
    kv_len: usize,
    topk: usize,
    softmax_scale: f32,
    stream: i64,
) -> Result<()> {
    let pad_h = flashmla_padded_heads(num_heads).ok_or_else(|| {
        candle_core::Error::Msg(format!("flashmla unsupported local head count {num_heads}"))
    })?;
    let device = q.device();
    let mut guard = flashmla_ws();
    let ws = guard.get_or_insert_with(|| FlashMlaWs {
        tile_meta: None,
        num_splits: None,
        lse_accum: None,
        o_accum: None,
        lse: None,
        kv_fp8: None,
        topk_idxs_pad: None,
        topk_fill: None,
        max_logits: None,
        q_pad: None,
        out_pad: None,
        sink_pad: None,
        decode_kv_len: 0,
        decode_topk: 0,
        decode_pad_h: 0,
        logged: false,
        prefill_logged: false,
    });

    // Prefill is outside CUDA graphs — grow-only alloc allowed.
    if seq_len > 1 {
        if topk == 0 || topk % 128 != 0 {
            candle_core::bail!("flashmla prefill requires topk % 128 == 0 (got {topk})");
        }
        let q_in = if pad_h == num_heads {
            q.contiguous()?
        } else {
            if ws
                .q_pad
                .as_ref()
                .map(|t| t.dim(0).unwrap_or(0))
                .unwrap_or(0)
                < seq_len
                || ws
                    .q_pad
                    .as_ref()
                    .map(|t| t.dim(1).unwrap_or(0))
                    .unwrap_or(0)
                    != pad_h
            {
                ws.q_pad = Some(Tensor::zeros((seq_len, pad_h, 512), q.dtype(), device)?);
            }
            let q_pad = ws
                .q_pad
                .as_ref()
                .unwrap()
                .narrow(0, 0, seq_len)?
                .contiguous()?;
            let q_src = q.reshape((seq_len, num_heads, 512))?.contiguous()?;
            for s in 0..seq_len {
                let src_row = q_src.narrow(0, s, 1)?.contiguous()?;
                copy_contiguous_into(&q_pad, &src_row, s * pad_h * 512)?;
            }
            q_pad
        };
        let sink_in = if pad_h == num_heads {
            attn_sink.to_dtype(DType::F32)?.contiguous()?
        } else {
            if ws.sink_pad.as_ref().map(|t| t.elem_count()).unwrap_or(0) < pad_h {
                ws.sink_pad = Some(Tensor::zeros((pad_h,), DType::F32, device)?);
            }
            let sink_pad = ws.sink_pad.as_ref().unwrap().clone();
            let sink_src = attn_sink
                .reshape((num_heads,))?
                .to_dtype(DType::F32)?
                .contiguous()?;
            copy_contiguous_into(&sink_pad, &sink_src, 0)?;
            sink_pad
        };
        let out_kernel = if pad_h == num_heads {
            out.clone()
        } else {
            if ws
                .out_pad
                .as_ref()
                .map(|t| t.dim(0).unwrap_or(0))
                .unwrap_or(0)
                < seq_len
                || ws
                    .out_pad
                    .as_ref()
                    .map(|t| t.dim(1).unwrap_or(0))
                    .unwrap_or(0)
                    != pad_h
            {
                ws.out_pad = Some(Tensor::zeros((seq_len, pad_h, 512), out.dtype(), device)?);
            }
            ws.out_pad
                .as_ref()
                .unwrap()
                .narrow(0, 0, seq_len)?
                .contiguous()?
        };

        let kv_3d = kv.reshape((kv_len, 1, 512))?.contiguous()?;
        let indices = topk_idxs.reshape((seq_len, 1, topk))?.contiguous()?;
        if ws.lse.as_ref().map(|t| t.dim(0).unwrap_or(0)).unwrap_or(0) < seq_len
            || ws.lse.as_ref().map(|t| t.dim(1).unwrap_or(0)).unwrap_or(0) < pad_h
        {
            ws.lse = Some(Tensor::zeros((seq_len, pad_h), DType::F32, device)?);
        }
        if ws
            .max_logits
            .as_ref()
            .map(|t| t.dim(0).unwrap_or(0))
            .unwrap_or(0)
            < seq_len
            || ws
                .max_logits
                .as_ref()
                .map(|t| t.dim(1).unwrap_or(0))
                .unwrap_or(0)
                < pad_h
        {
            ws.max_logits = Some(Tensor::zeros((seq_len, pad_h), DType::F32, device)?);
        }
        let lse = ws
            .lse
            .as_ref()
            .unwrap()
            .narrow(0, 0, seq_len)?
            .narrow(1, 0, pad_h)?;
        let max_logits = ws
            .max_logits
            .as_ref()
            .unwrap()
            .narrow(0, 0, seq_len)?
            .narrow(1, 0, pad_h)?;

        let ret = unsafe {
            kernels::ffi::flashmla_dsv4_sparse_prefill(
                get_cuda_ptr(&q_in)?,
                get_cuda_ptr(&kv_3d)?,
                get_cuda_ptr(&indices)? as *const i32,
                get_cuda_ptr(&sink_in)? as *const f32,
                std::ptr::null(),
                get_cuda_mut_ptr(&out_kernel)?,
                get_cuda_mut_ptr(&lse)? as *mut f32,
                get_cuda_mut_ptr(&max_logits)? as *mut f32,
                seq_len as i32,
                kv_len as i32,
                pad_h as i32,
                topk as i32,
                softmax_scale,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("flashmla sparse prefill error: {}", ret);
        }
        if !ws.prefill_logged {
            tracing::info!(
                "[FlashMLA] SM90 sparse prefill active (seq_len={seq_len}, local_heads={num_heads}, pad_heads={pad_h}, topk={topk})"
            );
            ws.prefill_logged = true;
        }
        if pad_h != num_heads {
            let out_view = out.reshape((seq_len, num_heads, 512))?;
            for s in 0..seq_len {
                let src_row = out_kernel
                    .narrow(0, s, 1)?
                    .narrow(1, 0, num_heads)?
                    .contiguous()?;
                copy_contiguous_into(&out_view, &src_row, s * num_heads * 512)?;
            }
        }
        return Ok(());
    }

    // Decode: grow-only workspaces (eager). After prewarm, sizes are stable
    // for CUDA graph capture (no first-touch alloc).
    if topk == 0 || topk % 64 != 0 {
        candle_core::bail!("flashmla decode requires topk % 64 == 0 (got {topk})");
    }

    let page_block_size = ((kv_len + 63) / 64 * 64).max(64);
    let bytes_per_token = unsafe { kernels::ffi::flashmla_dsv4_bytes_per_token() } as usize;
    let fp8_elems = page_block_size * bytes_per_token;

    let mut num_sm_parts: i32 = 0;
    let mut tile_bytes: usize = 0;
    let mut splits_bytes: usize = 0;
    let mut lse_accum_bytes: usize = 0;
    let mut o_accum_bytes: usize = 0;
    let ret = unsafe {
        kernels::ffi::flashmla_dsv4_decode_workspace_bytes(
            1,
            1,
            pad_h as i32,
            &mut num_sm_parts,
            &mut tile_bytes,
            &mut splits_bytes,
            &mut lse_accum_bytes,
            &mut o_accum_bytes,
        )
    };
    if ret != 0 || num_sm_parts <= 0 {
        candle_core::bail!("flashmla workspace query failed: {}", ret);
    }

    if ws.q_pad.as_ref().map(|t| t.elem_count()).unwrap_or(0) < pad_h * 512 {
        ws.q_pad = Some(Tensor::zeros((1, pad_h, 512), DType::BF16, device)?);
    }
    if ws.out_pad.as_ref().map(|t| t.elem_count()).unwrap_or(0) < pad_h * 512 {
        ws.out_pad = Some(Tensor::zeros((1, pad_h, 512), DType::BF16, device)?);
    }
    if ws.sink_pad.as_ref().map(|t| t.elem_count()).unwrap_or(0) < pad_h {
        ws.sink_pad = Some(Tensor::zeros((pad_h,), DType::F32, device)?);
    }
    if ws.kv_fp8.as_ref().map(|t| t.elem_count()).unwrap_or(0) < fp8_elems {
        ws.kv_fp8 = Some(Tensor::zeros((fp8_elems,), DType::U8, device)?);
    }
    if ws.lse.as_ref().map(|t| t.elem_count()).unwrap_or(0) < pad_h {
        ws.lse = Some(Tensor::zeros((1, 1, pad_h), DType::F32, device)?);
    }
    let tile_elems = tile_bytes / 4;
    if ws.tile_meta.as_ref().map(|t| t.elem_count()).unwrap_or(0) < tile_elems {
        ws.tile_meta = Some(Tensor::zeros((tile_elems,), DType::U32, device)?);
    }
    let split_elems = splits_bytes / 4;
    if ws.num_splits.as_ref().map(|t| t.elem_count()).unwrap_or(0) < split_elems {
        ws.num_splits = Some(Tensor::zeros((split_elems,), DType::U32, device)?);
    }
    let lse_acc_elems = lse_accum_bytes / 4;
    if ws.lse_accum.as_ref().map(|t| t.elem_count()).unwrap_or(0) < lse_acc_elems {
        ws.lse_accum = Some(Tensor::zeros((lse_acc_elems,), DType::F32, device)?);
    }
    let o_acc_elems = o_accum_bytes / 4;
    if ws.o_accum.as_ref().map(|t| t.elem_count()).unwrap_or(0) < o_acc_elems {
        ws.o_accum = Some(Tensor::zeros((o_acc_elems,), DType::F32, device)?);
    }
    if !ws.logged {
        tracing::info!(
            "[FlashMLA] SM90 sparse decode active (local_heads={num_heads}, pad_heads={pad_h}, topk={topk})"
        );
        ws.logged = true;
    }

    let q_pad = ws.q_pad.as_ref().unwrap();
    let q_src = q.reshape((num_heads, 512))?.contiguous()?;
    copy_contiguous_into(q_pad, &q_src, 0)?;

    let sink_pad = ws.sink_pad.as_ref().unwrap();
    let sink_src = attn_sink
        .reshape((num_heads,))?
        .to_dtype(DType::F32)?
        .contiguous()?;
    copy_contiguous_into(sink_pad, &sink_src, 0)?;

    let out_pad = ws.out_pad.as_ref().unwrap();
    let kv_fp8 = ws.kv_fp8.as_ref().unwrap().narrow(0, 0, fp8_elems)?;

    let ret = unsafe {
        kernels::ffi::ds_fp8_kv_pack_rows(
            get_cuda_ptr(kv)?,
            get_cuda_mut_ptr(&kv_fp8)?,
            kv_len as i32,
            page_block_size as i32,
            512,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("ds_fp8_kv_pack_rows error: {}", ret);
    }

    let tile_meta = ws
        .tile_meta
        .as_ref()
        .unwrap()
        .narrow(0, 0, tile_bytes / 4)?;
    let num_splits = ws
        .num_splits
        .as_ref()
        .unwrap()
        .narrow(0, 0, splits_bytes / 4)?;
    let lse_accum = ws
        .lse_accum
        .as_ref()
        .unwrap()
        .narrow(0, 0, lse_accum_bytes / 4)?;
    let o_accum = ws
        .o_accum
        .as_ref()
        .unwrap()
        .narrow(0, 0, o_accum_bytes / 4)?;
    let lse = ws.lse.as_ref().unwrap();

    let q4 = q_pad.reshape((1, 1, pad_h, 512))?;
    let idx = topk_idxs.reshape((1, 1, topk))?.contiguous()?;
    let out4 = out_pad.reshape((1, 1, pad_h, 512))?;

    let ret = unsafe {
        kernels::ffi::flashmla_dsv4_sparse_decode(
            get_cuda_ptr(&q4)?,
            get_cuda_ptr(&kv_fp8)?,
            get_cuda_ptr(&idx)? as *const i32,
            std::ptr::null(),
            get_cuda_ptr(sink_pad)? as *const f32,
            get_cuda_mut_ptr(&out4)?,
            get_cuda_mut_ptr(lse)? as *mut f32,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            get_cuda_mut_ptr(&tile_meta)? as *mut i32,
            get_cuda_mut_ptr(&num_splits)? as *mut i32,
            get_cuda_mut_ptr(&lse_accum)? as *mut f32,
            get_cuda_mut_ptr(&o_accum)? as *mut f32,
            1,
            1,
            pad_h as i32,
            topk as i32,
            1,
            page_block_size as i32,
            0,
            0,
            0,
            num_sm_parts,
            softmax_scale,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("flashmla sparse decode error: {}", ret);
    }

    if pad_h != num_heads {
        let src = out_pad.narrow(1, 0, num_heads)?.contiguous()?;
        copy_contiguous_into(out, &src.reshape(out.dims())?, 0)?;
    } else {
        copy_contiguous_into(out, out_pad, 0)?;
    }
    Ok(())
}

/// Sparse indexed attention (works for both prefill and decode).
pub fn sparse_attention(
    q: &Tensor,
    kv: &Tensor,
    attn_sink: &Tensor,
    topk_idxs: &Tensor,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    kv_len: usize,
    topk: usize,
    softmax_scale: f32,
) -> Result<Tensor> {
    let out = Tensor::zeros((seq_len, num_heads, head_dim), DType::BF16, q.device())?;
    sparse_attention_into(
        q,
        kv,
        attn_sink,
        topk_idxs,
        &out,
        seq_len,
        num_heads,
        head_dim,
        kv_len,
        topk,
        softmax_scale,
    )?;
    Ok(out)
}

/// True when FlashMLA SM90 sparse path is available for this head count.
pub fn flashmla_dsv4_sparse_available(num_heads: usize) -> bool {
    #[cfg(feature = "cuda")]
    {
        if !flash_sparse_mla_enabled() {
            return false;
        }
        unsafe { kernels::ffi::flashmla_dsv4_supported(num_heads as i32) != 0 }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = num_heads;
        false
    }
}

/// Pack BF16 KV rows `[N, 512]` into FlashMLA/FlashInfer FOOTER FP8 pages.
pub fn pack_fp8_kv_footer(
    src_bf16: &Tensor,
    dst_u8: &Tensor,
    num_tokens: usize,
    page_block_size: usize,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let stream = get_cuda_stream(src_bf16.device())?;
        let ret = unsafe {
            kernels::ffi::ds_fp8_kv_pack_footer(
                get_cuda_ptr(src_bf16)?,
                get_cuda_mut_ptr(dst_u8)?,
                num_tokens as i32,
                page_block_size as i32,
                512,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("pack_fp8_kv_footer CUDA error: {}", ret);
        }
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (src_bf16, dst_u8, num_tokens, page_block_size);
        candle_core::bail!("pack_fp8_kv_footer requires cuda feature")
    }
}

pub fn fp8_kv_bytes_per_token() -> usize {
    #[cfg(feature = "cuda")]
    {
        unsafe { kernels::ffi::ds_fp8_kv_bytes_per_token() as usize }
    }
    #[cfg(not(feature = "cuda"))]
    {
        584
    }
}

// ============================================================================
// Quantization utility kernels
// ============================================================================

/// Convert E8M0 scale bytes to F32 values.
///
/// E8M0 encodes a power-of-two scale: value = 2^(byte - 127).
/// This is a CPU/pure-Rust conversion suitable for small scale tensors
/// (e.g. model load time). The input must be a U8 tensor.
pub fn e8m0_scales_to_f32(scales: &Tensor) -> Result<Tensor> {
    let device = scales.device().clone();
    let shape = scales.shape().clone();
    let flat = scales.flatten_all()?.to_vec1::<u8>()?;
    let f32_vals: Vec<f32> = flat
        .iter()
        .map(|&byte| f32::from_bits((byte as u32) << 23))
        .collect();
    Tensor::from_vec(f32_vals, shape, &device)
}

// ============================================================================
// MoE hash-gate routing
// ============================================================================

/// Fused DeepSeek-V4 hash-gate routing (openinfer `deepseek_hash_gate_cuda`).
///
/// For each `(token, route)`:
/// 1. `expert = tid2eid[token_id, route]` (I64 table)
/// 2. `score = sqrt(softplus(dot(x[token], gate_weight[expert])))`
/// 3. L1-normalize scores across routes and multiply by `route_scale`
///
/// Inputs:
/// - `x`: BF16 `[seq, hidden]`
/// - `gate_weight`: BF16 `[n_experts, hidden]`
/// - `tid2eid`: I64 `[vocab, topk]`
/// - `token_ids`: U32 `[seq]`
///
/// Returns `(route_weights F32 [seq, topk], route_indices U32 [seq, topk])`.
pub fn hash_gate_route(
    x: &Tensor,
    gate_weight: &Tensor,
    tid2eid: &Tensor,
    token_ids: &Tensor,
    n_experts: usize,
    topk: usize,
    route_scale: f32,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        if x.dtype() != DType::BF16 {
            candle_core::bail!("hash_gate_route: x must be BF16, got {:?}", x.dtype());
        }
        if gate_weight.dtype() != DType::BF16 {
            candle_core::bail!(
                "hash_gate_route: gate_weight must be BF16, got {:?}",
                gate_weight.dtype()
            );
        }
        if tid2eid.dtype() != DType::I64 {
            candle_core::bail!(
                "hash_gate_route: tid2eid must be I64, got {:?}",
                tid2eid.dtype()
            );
        }
        let token_ids = if token_ids.dtype() != DType::U32 {
            token_ids.to_dtype(DType::U32)?
        } else {
            token_ids.clone()
        };
        let token_ids = token_ids.flatten_all()?.contiguous()?;
        let x = x.contiguous()?;
        let gate_weight = gate_weight.contiguous()?;
        let tid2eid = tid2eid.contiguous()?;

        let (seq_len, hidden_dim) = x.dims2()?;
        if token_ids.dim(0)? != seq_len {
            candle_core::bail!(
                "hash_gate_route: token_ids len {} != seq_len {}",
                token_ids.dim(0)?,
                seq_len
            );
        }
        let (gw_e, gw_h) = gate_weight.dims2()?;
        if gw_e != n_experts || gw_h != hidden_dim {
            candle_core::bail!(
                "hash_gate_route: gate_weight {:?} expected [{n_experts}, {hidden_dim}]",
                gate_weight.dims()
            );
        }
        if tid2eid.dim(1)? != topk {
            candle_core::bail!(
                "hash_gate_route: tid2eid topk {} != {topk}",
                tid2eid.dim(1)?
            );
        }
        let vocab_size = tid2eid.dim(0)?;

        let route_weights = Tensor::zeros((seq_len, topk), DType::F32, x.device())?;
        let route_indices = Tensor::zeros((seq_len, topk), DType::U32, x.device())?;
        let stream = get_cuda_stream(x.device())?;
        let ret = unsafe {
            kernels::ffi::ds_v4_hash_gate(
                get_cuda_ptr(&x)?,
                get_cuda_ptr(&gate_weight)?,
                get_cuda_ptr(&tid2eid)?,
                get_cuda_ptr(&token_ids)?,
                get_cuda_mut_ptr(&route_weights)?,
                get_cuda_mut_ptr(&route_indices)?,
                seq_len as i32,
                hidden_dim as i32,
                n_experts as i32,
                topk as i32,
                vocab_size as i32,
                route_scale,
                stream,
            )
        };
        if ret != 0 {
            candle_core::bail!("ds_v4_hash_gate CUDA error: {}", ret);
        }
        Ok((route_weights, route_indices))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            gate_weight,
            tid2eid,
            token_ids,
            n_experts,
            topk,
            route_scale,
        );
        candle_core::bail!("hash_gate_route requires cuda feature")
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    fn decode_indices_and_offset_copy_stay_on_device() -> Result<()> {
        let device = Device::new_cuda(0)?;

        let dst = Tensor::zeros(10, DType::U32, &device)?;
        let src = Tensor::from_vec(vec![11u32, 12, 13], 3, &device)?;
        copy_contiguous_into(&dst, &src, 4)?;
        assert_eq!(dst.to_vec1::<u32>()?, vec![0, 0, 0, 0, 11, 12, 13, 0, 0, 0]);

        let early = window_topk_indices_decode(2, 5, &device)?.flatten_all()?;
        assert_eq!(early.to_vec1::<u32>()?, vec![0, 1, 2, u32::MAX, u32::MAX]);

        let wrapped = window_topk_indices_decode(6, 5, &device)?.flatten_all()?;
        assert_eq!(wrapped.to_vec1::<u32>()?, vec![2, 3, 4, 0, 1]);

        let compressed = compress_topk_indices_decode(4, 5, &device)?.flatten_all()?;
        assert_eq!(compressed.to_vec1::<u32>()?, vec![5, 6, 7, 8]);

        let scores = Tensor::from_vec(vec![1.0f32, -2.0, 4.0, 4.0, 0.0, 3.0, 4.0], 7, &device)?;
        let selected = indexer_topk_decode(&scores, 7, 5, 128)?;
        // Descending score with the serial reference's first-index tie break.
        assert_eq!(selected.to_vec1::<u32>()?, vec![130, 131, 134, 133, 128]);

        let long_scores: Vec<f32> = (0..129).map(|v| v as f32).collect();
        let long_scores = Tensor::from_vec(long_scores, 129, &device)?;
        let selected = indexer_topk_decode(&long_scores, 129, 100, 7)?;
        let expected: Vec<u32> = (29..129).rev().map(|v| (v + 7) as u32).collect();
        assert_eq!(selected.to_vec1::<u32>()?, expected);
        Ok(())
    }

    #[test]
    fn sparse_attention_skips_padding_and_keeps_sink_in_denominator() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let head_dim = 512;
        let q = Tensor::zeros((1, 1, head_dim), DType::BF16, &device)?;
        let mut kv_values = vec![3.0f32; head_dim];
        kv_values.extend(std::iter::repeat_n(6.0f32, head_dim));
        let kv = Tensor::from_vec(kv_values, (2, head_dim), &device)?.to_dtype(DType::BF16)?;
        let sink = Tensor::zeros(1, DType::F32, &device)?;
        let indices = Tensor::from_vec(vec![0u32, u32::MAX, 1], (1, 3), &device)?;

        // q.k = 0 for both valid rows and sink = 0, so the output is
        // (3 + 6) / (2 valid rows + 1 sink) = 3. Padding contributes nothing.
        let out = sparse_attention(&q, &kv, &sink, &indices, 1, 1, head_dim, 2, 3, 1.0)?;
        for value in out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()? {
            assert_eq!(value, 3.0);
        }
        Ok(())
    }

    #[test]
    fn hc_post_f32_branch_restores_reference_bf16_boundary() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let hc = 4;
        let dim = 4;
        let x = Tensor::from_vec(vec![1.003f32, -2.007, 0.499, 7.031], (1, dim), &device)?;
        let residual = Tensor::zeros((1, hc, dim), DType::BF16, &device)?;
        let post = Tensor::ones((1, hc), DType::F32, &device)?;
        let comb = Tensor::zeros((1, hc, hc), DType::F32, &device)?;

        let out = hc_post_f32_branch(&x, &residual, &post, &comb, hc, dim)?;
        let expected = x
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?[0]
            .clone();
        let actual = out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        for branch in actual.chunks_exact(dim) {
            assert_eq!(branch, expected.as_slice());
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn sparse_attention_skips_holes_and_partial_warps() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let q = Tensor::zeros((2, 2, 512), DType::BF16, &dev)?;
    let kv = Tensor::from_vec(vec![1f32, 2., 4.], (3, 1), &dev)?
        .broadcast_as((3, 512))?
        .contiguous()?
        .to_dtype(DType::BF16)?;
    let sink = Tensor::zeros(2, DType::F32, &dev)?;
    let mut ids = vec![u32::MAX; 2 * 67];
    ids[0] = 0;
    ids[31] = 3; // out of bounds
    ids[32] = 1;
    ids[66] = 2;
    let ids = Tensor::from_vec(ids, (2, 67), &dev)?;
    let out = sparse_attention(&q, &kv, &sink, &ids, 2, 2, 512, 3, 67, 1.)?;
    let rows = out
        .to_dtype(DType::F32)?
        .flatten_from(1)?
        .to_vec2::<f32>()?;
    // Uniform weights on three selected values and a zero-valued sink.
    assert!(rows[0].iter().all(|&x| x == 1.75));
    assert!(rows[1].iter().all(|&x| x == 0.));
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn tiled_sparse_attention_matches_scalar_online_updates() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let q = Tensor::rand(-1f32, 1., (2, 3, 512), &dev)?.to_dtype(DType::BF16)?;
    // Starting one BF16 into the allocation forces the scalar fallback.
    let shifted = Tensor::rand(-2f32, 2., 1 + 41 * 512, &dev)?
        .to_dtype(DType::BF16)?
        .narrow(0, 1, 41 * 512)?
        .reshape((41, 512))?;
    let aligned = Tensor::from_vec(
        shifted.flatten_all()?.to_vec1::<half::bf16>()?,
        (41, 512),
        &dev,
    )?;
    let sink = Tensor::from_vec(vec![-0.25f32, 0., 1.5], 3, &dev)?;
    let indices: Vec<_> = (0..2 * 103)
        .map(|i| {
            if i % 7 == 0 || (32..64).contains(&i) {
                u32::MAX
            } else {
                (i * 23) % 43
            }
        })
        .collect();
    let indices = Tensor::from_vec(indices, (2, 103), &dev)?;
    let run = |kv| {
        sparse_attention(&q, kv, &sink, &indices, 2, 3, 512, 41, 103, 0.125)?
            .flatten_all()?
            .to_vec1::<half::bf16>()
    };
    assert_eq!(run(&aligned)?, run(&shifted)?);
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn decode_indexer_preserves_score_order() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let values = |n: usize, step: f32| -> Vec<_> {
        (0..n)
            .map(|i| half::bf16::from_f32((i as f32 * step).sin()))
            .collect()
    };
    for (heads, dim) in [
        (1, 128),
        (17, 128),
        (32, 128),
        (64, 128),
        (65, 128),
        (8, 64),
    ] {
        let q = values(heads * dim, 0.031);
        let kv = values(13 * dim, 0.019);
        let weights = values(heads, 0.11);
        let expected: Vec<_> = kv
            .chunks_exact(dim)
            .map(|k| {
                q.chunks_exact(dim)
                    .zip(&weights)
                    .fold(0f32, |sum, (head, w)| {
                        let dot = head
                            .iter()
                            .zip(k)
                            .fold(0f32, |a, (x, y)| x.to_f32().mul_add(y.to_f32(), a));
                        dot.max(0.).mul_add(w.to_f32(), sum)
                    })
                    * 0.125
            })
            .collect();
        let scores = indexer_scores_decode(
            &Tensor::from_vec(q, (1, heads * dim), &dev)?,
            &Tensor::from_vec(kv, (13, dim), &dev)?,
            &Tensor::from_vec(weights, heads, &dev)?,
            heads,
            dim,
            13,
            0.125,
        )?;
        assert_eq!(scores.to_vec1::<f32>()?, expected);
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn hc_gates_match_row_and_column_normalization() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let x = Tensor::ones((1, 4, 32), DType::BF16, &dev)?;
    let mix = Tensor::zeros((1, 24), DType::F32, &dev)?;
    let scale = Tensor::ones(3, DType::F32, &dev)?;
    let mut base = vec![0f32; 8];
    let logits: Vec<_> = (0..16).map(|i| ((i * 7) % 11) as f32 - 5.).collect();
    base.extend_from_slice(&logits);
    let base = Tensor::from_vec(base, 24, &dev)?;
    let eps = 1e-6;
    for iterations in [1, 20] {
        let (_, post, comb) = hc_pre_from_mixes(&x, &mix, &scale, &base, 4, 32, iterations, eps)?;
        assert_eq!(post.flatten_all()?.to_vec1::<f32>()?, vec![1.; 4]);
        let mut expected: Vec<_> = logits.iter().map(|v| v.exp()).collect();
        for iteration in 0..iterations {
            for row in expected.chunks_exact_mut(4) {
                let sum = row.iter().sum::<f32>();
                for x in row {
                    *x = if iteration == 0 {
                        *x / sum + eps
                    } else {
                        *x / (sum + eps)
                    };
                }
            }
            for column in 0..4 {
                let sum = expected[column..].iter().step_by(4).sum::<f32>();
                for x in expected[column..].iter_mut().step_by(4) {
                    *x /= sum + eps;
                }
            }
        }
        for (actual, expected) in comb.flatten_all()?.to_vec1::<f32>()?.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }
    Ok(())
}

/// Apply DeepSeek V4's clipped SwiGLU, route weighting and W2 FP8 activation QAT.
#[cfg(feature = "cuda")]
pub fn routed_swiglu(gate_up: &Tensor, routes: &Tensor, limit: f32) -> Result<Tensor> {
    let (tokens, topk, packed) = gate_up.dims3()?;
    if packed % 256 != 0
        || gate_up.elem_count() == 0
        || gate_up.elem_count() > i32::MAX as usize
        || gate_up.dtype() != DType::BF16
        || routes.dtype() != DType::F32
        || routes.dims() != [tokens, topk]
        || !routes.device().same_device(gate_up.device())
        || !gate_up.is_contiguous()
        || !routes.is_contiguous()
        || !limit.is_finite()
        || limit <= 0.
    {
        candle_core::bail!("invalid DeepSeek V4 routed SwiGLU layout or clipping limit");
    }
    let width = packed / 2;
    let stream = get_cuda_stream(gate_up.device())?;
    // Every warp initializes a complete 128-element activation block.
    let out = unsafe { Tensor::empty_((tokens, topk, width), DType::BF16, gate_up.device()) }?;
    let status = unsafe {
        kernels::ffi::ds_routed_swiglu(
            get_cuda_ptr(gate_up)?,
            get_cuda_ptr(routes)?,
            get_cuda_mut_ptr(&out)?,
            (tokens * topk) as i32,
            width as i32,
            limit,
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("DeepSeek V4 routed SwiGLU CUDA error: {status}");
    }
    Ok(out)
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn routed_swiglu_matches_quantized_candle() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let x = Tensor::rand(-16f32, 16., (4, 6, 2048), &dev)?.to_dtype(DType::BF16)?;
    let x = x.narrow(0, 1, 3)?;
    let weights = Tensor::from_vec([0f32, 0.15, 0.33, 0.7, 0.05, 1.].repeat(3), (3, 6), &dev)?;
    let xf = x.to_dtype(DType::F32)?;
    let g = xf.narrow(2, 0, 1024)?.minimum(10f32)?;
    let u = xf.narrow(2, 1024, 1024)?.clamp(-10f32, 10f32)?;
    let weighted = (candle_nn::ops::silu(&g)? * u)?.broadcast_mul(&weights.unsqueeze(2)?)?;
    let expected = fp8_act_quant_nope_bf16(&weighted.to_dtype(DType::BF16)?, 1, 1024, 0, 128)?;
    let got = routed_swiglu(&x, &weights, 10.)?;
    let diff = (expected.to_dtype(DType::F32)? - got.to_dtype(DType::F32)?)?;
    assert_eq!(diff.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
    assert!(routed_swiglu(&x, &weights, -1.).is_err());
    Ok(())
}

/// Decode score routing with selection-only bias and FP32 normalization.
/// Return None when the expert dimension needs a multi-block sort.
#[cfg(feature = "cuda")]
pub fn score_route(
    logits: &Tensor,
    bias: Option<&Tensor>,
    topk: usize,
    scale: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    let (tokens, experts) = logits.dims2()?;
    if experts > 1024 || topk > 32 {
        return Ok(None);
    }
    if tokens == 0
        || topk == 0
        || topk > experts
        || logits.elem_count() > i32::MAX as usize
        || logits.dtype() != DType::F32
        || !logits.is_contiguous()
        || bias.is_some_and(|b| {
            b.dims() != [experts]
                || b.dtype() != DType::F32
                || !b.is_contiguous()
                || !b.device().same_device(logits.device())
        })
    {
        candle_core::bail!("invalid DeepSeek V4 score routing layout");
    }
    let stream = get_cuda_stream(logits.device())?;
    let bias = bias
        .map(get_cuda_ptr)
        .transpose()?
        .unwrap_or(std::ptr::null());
    // The first topk lanes initialize one complete row of both outputs.
    let weights = unsafe { Tensor::empty_((tokens, topk), DType::F32, logits.device())? };
    let ids = unsafe { Tensor::empty_((tokens, topk), DType::U32, logits.device())? };
    let status = unsafe {
        kernels::ffi::ds_score_route(
            get_cuda_ptr(logits)?,
            bias,
            get_cuda_mut_ptr(&weights)?,
            get_cuda_mut_ptr(&ids)?,
            tokens as i32,
            experts as i32,
            topk as i32,
            scale,
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("DeepSeek V4 score routing CUDA error: {status}");
    }
    Ok(Some((weights, ids)))
}

/// Asymmetric clipping and SiLU in FP32 with one final BF16 rounding.
#[cfg(feature = "cuda")]
pub fn clipped_swiglu(gate: &Tensor, up: &Tensor, limit: f32) -> Result<Tensor> {
    let count = gate.elem_count();
    if count == 0
        || count > i32::MAX as usize
        || up.dims() != gate.dims()
        || !gate.device().same_device(up.device())
        || !limit.is_finite()
        || limit <= 0.
        || [gate, up]
            .iter()
            .any(|t| t.dtype() != DType::BF16 || !t.is_contiguous())
    {
        candle_core::bail!("invalid DeepSeek V4 clipped SwiGLU layout or limit");
    }
    let stream = get_cuda_stream(gate.device())?;
    // Each output has exactly one writer.
    let out = unsafe { Tensor::empty_(gate.shape(), DType::BF16, gate.device())? };
    let status = unsafe {
        kernels::ffi::ds_clipped_swiglu(
            get_cuda_ptr(gate)?,
            get_cuda_ptr(up)?,
            get_cuda_mut_ptr(&out)?,
            count as i32,
            limit,
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("DeepSeek V4 clipped SwiGLU CUDA error: {status}");
    }
    Ok(out)
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn clipped_swiglu_matches_shared_expert() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let x = Tensor::rand(-20f32, 20., (3, 513), &dev)?.to_dtype(DType::BF16)?;
    let gate = x.narrow(0, 1, 2)?;
    let up = x.narrow(0, 0, 2)?;
    let g = gate.to_dtype(DType::F32)?.minimum(10f32)?;
    let u = up.to_dtype(DType::F32)?.clamp(-10f32, 10f32)?;
    let expected = (candle_nn::ops::silu(&g)? * u)?.to_dtype(DType::BF16)?;
    let got = clipped_swiglu(&gate, &up, 10.)?;
    assert_eq!(
        expected.to_vec2::<half::bf16>()?,
        got.to_vec2::<half::bf16>()?
    );
    assert!(clipped_swiglu(&gate, &x, 10.).is_err());
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn score_route_matches_decode_sort_and_weights() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    for n in [7, 128, 256] {
        let x = Tensor::from_vec(
            (0..3 * n).map(|i| ((i * 43) % 17) as f32 - 8.).collect(),
            (3, n),
            &dev,
        )?;
        let bias = Tensor::rand(-1f32, 1., n, &dev)?;
        let pos = x.maximum(0f32)?;
        let tail = (x.minimum(&x.neg()?)?.exp()? + 1.)?.log()?;
        let scores = (pos + tail)?.sqrt()?;
        for b in [Some(&bias), None] {
            let choices = match b {
                Some(b) => scores.broadcast_add(b)?,
                None => scores.clone(),
            };
            let ids = choices
                .arg_sort_last_dim(false)?
                .narrow(1, 0, 6)?
                .contiguous()?;
            let selected = scores.gather(&ids, 1)?;
            let expected = (selected.broadcast_div(&selected.sum_keepdim(1)?)? * 1.5)?;
            let (weights, got) = score_route(&x, b, 6, 1.5)?.unwrap();
            assert_eq!(got.to_vec2::<u32>()?, ids.to_vec2::<u32>()?);
            assert_eq!(weights.to_vec2::<f32>()?, expected.to_vec2::<f32>()?);
        }
        assert!(score_route(&x, None, 0, 1.).is_err());
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn extended_strided_experts_and_busy_unpack_match_candle() -> anyhow::Result<()> {
    use candle_core::quantized::{ggml_file::qtensor_from_ggml, GgmlDType as G};
    use common::packed_expert_fixture;
    let dev = Device::new_cuda(0)?;
    let stream = get_cuda_stream(&dev)?;
    // Mimic independent fields of two Work rows with nontrivial padding.
    const POS: usize = 2;
    const ROUTES: usize = 2;
    const STRIDE: usize = 640;
    let (n, k, experts) = (5, 256, 3);
    let selected = [2u32, 0, 1, u32::MAX];
    let sorted = [1u32, 3, 0, 2];
    let mut ids = vec![u32::MAX; POS * STRIDE];
    for r in 0..POS {
        ids[r * STRIDE..r * STRIDE + ROUTES]
            .copy_from_slice(&selected[r * ROUTES..r * ROUTES + ROUTES]);
    }
    let ids = Tensor::from_vec(ids, POS * STRIDE, &dev)?;
    let order = Tensor::new(&sorted, &dev)?;
    let slots = Tensor::from_vec(
        sorted
            .iter()
            .map(|&r| selected[r as usize])
            .collect::<Vec<_>>(),
        sorted.len(),
        &dev,
    )?;
    let slot = Tensor::new(&[1u32], &dev)?;
    for ty in [
        G::TQ1_0,
        G::TQ2_0,
        G::MXFP4,
        G::NVFP4,
        G::Q1_0,
        G::Q2_0,
        G::F8_E4M3,
        G::PTQ1_0,
    ] {
        let bytes = packed_expert_fixture(ty, experts * n * k);
        let expected = qtensor_from_ggml(ty, &bytes, vec![experts * n, k], &Device::Cpu)?
            .dequantize(&Device::Cpu)?
            .to_vec2::<f32>()?;
        let packed = Tensor::from_vec(bytes.clone(), bytes.len(), &dev)?;
        let packed_ptr = get_cuda_ptr(&packed)?.cast();
        for broadcast in [true, false] {
            let x: Vec<f32> = (0..POS * STRIDE)
                .map(|i| ((3 * i + i / k) % 7) as f32 - 3.)
                .collect();
            let input = Tensor::from_vec(x.clone(), x.len(), &dev)?;
            for grouped in [false, true] {
                let output = Tensor::from_vec(vec![-1234f32; POS * STRIDE], POS * STRIDE, &dev)?;
                let (id_ptr, source_ptr, count, positions) = if grouped {
                    (
                        get_cuda_ptr(&slots)?.cast(),
                        get_cuda_ptr(&order)?.cast(),
                        POS * ROUTES,
                        1,
                    )
                } else {
                    (get_cuda_ptr(&ids)?.cast(), std::ptr::null(), ROUTES, POS)
                };
                let status = unsafe {
                    kernels::ffi::gguf_extended_strided_experts_cuda(
                        ty.to_u32() as i32,
                        packed_ptr,
                        get_cuda_ptr(&input)?.cast(),
                        get_cuda_mut_ptr(&output)?.cast(),
                        id_ptr,
                        source_ptr,
                        k as u32,
                        n as u32,
                        ROUTES as u32,
                        count as u32,
                        positions as u32,
                        STRIDE * size_of::<f32>(),
                        broadcast,
                        stream,
                    )
                };
                assert_eq!(status, 0, "{ty:?}");
                dev.synchronize()?;
                let output = output.to_vec1::<f32>()?;
                for (r, &expert) in selected.iter().enumerate() {
                    let token = r / ROUTES;
                    let route = r % ROUTES;
                    let start = token * STRIDE + if broadcast { 0 } else { route * k };
                    let a = &x[start..start + k];
                    for j in 0..n {
                        let val = output[token * STRIDE + route * n + j];
                        if expert == u32::MAX {
                            assert_eq!(val, 0.);
                        } else {
                            let b = &expected[expert as usize * n + j];
                            let sum: f32 = a.iter().zip(b).map(|(a, b)| a * b).sum();
                            let magnitude: f32 = a.iter().zip(b).map(|(a, b)| (a * b).abs()).sum();
                            assert!((val - sum).abs() <= 1e-5 * (1. + magnitude),
                                "{ty:?} grouped={grouped} broadcast={broadcast} {r}/{j}: {val} vs {sum}");
                        }
                    }
                    assert!(output[token * STRIDE + ROUTES * n..(token + 1) * STRIDE]
                        .iter()
                        .all(|&v| v == -1234.));
                }
            }
        }
        let unpacked = Tensor::zeros(n * k, DType::F16, &dev)?;
        let status = unsafe {
            kernels::ffi::gguf_extended_unpack_expert_cuda(
                ty.to_u32() as i32,
                packed_ptr,
                get_cuda_ptr(&slot)?.cast(),
                get_cuda_mut_ptr(&unpacked)?,
                n * k,
                stream,
            )
        };
        assert_eq!(status, 0, "{ty:?}");
        dev.synchronize()?;
        let actual = unpacked.to_vec1::<half::f16>()?;
        let reference: Vec<_> = expected[n..2 * n]
            .iter()
            .flatten()
            .map(|&v| half::f16::from_f32(v))
            .collect();
        assert_eq!(actual, reference, "{ty:?} busy expert");
    }
    Ok(())
}

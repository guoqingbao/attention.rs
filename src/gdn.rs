// GDN (Gated Delta Net) operations module
// Provides Rust interfaces for GDN CUDA and Metal kernels used in Qwen3.5's linear attention layers.

#[cfg_attr(feature = "metal", path = "gdn/verify_metal.rs")]
pub mod verify;

#[cfg(feature = "cuda")]
use candle_core as candle;
#[cfg(feature = "metal")]
use candle_core::backend::BackendStorage;
#[cfg(feature = "cuda")]
use candle_core::Device;
#[cfg(any(feature = "cuda", feature = "metal"))]
use candle_core::Storage;
use candle_core::{DType, Result, Tensor};
#[cfg(feature = "cuda")]
use half::{bf16, f16};
#[cfg(feature = "cuda")]
use kernels::ffi;
#[cfg(feature = "metal")]
use metal_kernels;
#[cfg(feature = "cuda")]
use std::ffi::{c_int, c_void};

#[cfg(feature = "cuda")]
fn cuda_full_write_output<S: Into<candle_core::Shape>>(
    shape: S,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    // Caller must launch a CUDA kernel that writes every element before this tensor is read.
    unsafe { Tensor::empty_(shape, dtype, device) }
}

#[cfg(feature = "cuda")]
fn get_cuda_const_ptr(t: &Tensor) -> Result<*const c_void> {
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    let (storage, layout) = t.storage_and_layout();
    let offset = layout.start_offset();
    match (&*storage, t.dtype()) {
        (Storage::Cuda(s), DType::F16) => {
            Ok(*s.as_cuda_slice::<f16>()?.slice(offset..).device_ptr() as *const c_void)
        }
        (Storage::Cuda(s), DType::BF16) => {
            Ok(*s.as_cuda_slice::<bf16>()?.slice(offset..).device_ptr() as *const c_void)
        }
        (Storage::Cuda(s), DType::F32) => {
            Ok(*s.as_cuda_slice::<f32>()?.slice(offset..).device_ptr() as *const c_void)
        }
        _ => candle_core::bail!("Expected CUDA tensor with f16/bf16/f32 dtype"),
    }
}

#[cfg(feature = "cuda")]
fn get_cuda_const_ptr_u32(t: &Tensor) -> Result<*const u32> {
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    let (storage, layout) = t.storage_and_layout();
    let offset = layout.start_offset();
    match &*storage {
        Storage::Cuda(s) => {
            Ok(*s.as_cuda_slice::<u32>()?.slice(offset..).device_ptr() as *const u32)
        }
        _ => candle_core::bail!("Expected CUDA u32 tensor"),
    }
}

#[cfg(feature = "cuda")]
fn get_cuda_const_ptr_i64(t: &Tensor) -> Result<*const i64> {
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    let (storage, layout) = t.storage_and_layout();
    let offset = layout.start_offset();
    match &*storage {
        Storage::Cuda(s) => {
            Ok(*s.as_cuda_slice::<i64>()?.slice(offset..).device_ptr() as *const i64)
        }
        _ => candle_core::bail!("Expected CUDA i64 tensor"),
    }
}

#[cfg(feature = "cuda")]
fn get_cuda_mut_ptr(t: &Tensor) -> Result<*mut c_void> {
    Ok(get_cuda_const_ptr(t)? as *mut c_void)
}

#[cfg(feature = "cuda")]
fn ensure_contiguous(t: &Tensor) -> Result<Tensor> {
    if t.is_contiguous() {
        Ok(t.clone())
    } else {
        t.contiguous()
    }
}

#[cfg(feature = "metal")]
fn ensure_f32_contiguous(t: &Tensor) -> Result<Tensor> {
    let t = if t.dtype() == DType::F32 {
        t.clone()
    } else {
        t.to_dtype(DType::F32)?
    };
    ensure_contiguous(&t)
}

#[cfg(feature = "cuda")]
fn ensure_f32_contiguous(t: &Tensor) -> Result<Tensor> {
    let t = if t.dtype() == DType::F32 {
        t.clone()
    } else {
        t.to_dtype(DType::F32)?
    };
    ensure_contiguous(&t)
}

#[cfg(feature = "cuda")]
fn exp_f32_contiguous(t: &Tensor) -> Result<Tensor> {
    ensure_f32_contiguous(t)?.exp()?.contiguous()
}

#[cfg(feature = "metal")]
#[derive(Clone)]
struct MetalTensorSlice {
    storage: candle_core::MetalStorage,
    offset_in_bytes: usize,
}

#[cfg(feature = "metal")]
fn ensure_contiguous(t: &Tensor) -> Result<Tensor> {
    if t.is_contiguous() {
        Ok(t.clone())
    } else {
        t.contiguous()
    }
}

#[cfg(feature = "metal")]
fn get_metal_slice(t: &Tensor) -> Result<MetalTensorSlice> {
    let (storage, layout) = t.storage_and_layout();
    match &*storage {
        Storage::Metal(s) => Ok(MetalTensorSlice {
            storage: s.clone(),
            offset_in_bytes: layout.start_offset() * t.dtype().size_in_bytes(),
        }),
        _ => candle_core::bail!("Expected Metal tensor"),
    }
}

#[cfg(feature = "metal")]
fn get_metal_slice_with_dtype_size(t: &Tensor, elem_size: usize) -> Result<MetalTensorSlice> {
    let (storage, layout) = t.storage_and_layout();
    match &*storage {
        Storage::Metal(s) => Ok(MetalTensorSlice {
            storage: s.clone(),
            offset_in_bytes: layout.start_offset() * elem_size,
        }),
        _ => candle_core::bail!("Expected Metal tensor"),
    }
}

#[cfg(feature = "metal")]
pub fn causal_conv1d_fwd(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    conv_state: &mut Tensor,
    state_snapshots: Option<&Tensor>,
    cu_seqlens: Option<&Tensor>,
    activation_silu: bool,
) -> Result<Tensor> {
    let cu_seqlens = cu_seqlens.ok_or_else(|| {
        candle_core::Error::msg("metal causal_conv1d_fwd requires cu_seqlens for prefill")
    })?;
    let x_c = ensure_contiguous(x)?;
    let weight_c = ensure_contiguous(weight)?;
    let bias_c = bias.map(ensure_contiguous).transpose()?;
    let cu_u32 = if cu_seqlens.dtype() == DType::U32 {
        ensure_contiguous(cu_seqlens)?
    } else {
        cu_seqlens.to_dtype(DType::U32)?.contiguous()?
    };
    if !conv_state.is_contiguous() {
        candle_core::bail!("metal causal_conv1d_fwd expects contiguous conv_state");
    }
    if x_c.dtype() != weight_c.dtype() {
        candle_core::bail!(
            "metal causal_conv1d_fwd dtype mismatch: x={:?}, weight={:?}",
            x_c.dtype(),
            weight_c.dtype(),
        );
    }
    if !matches!(x_c.dtype(), DType::BF16 | DType::F32) {
        candle_core::bail!(
            "metal causal_conv1d_fwd expects BF16 or F32 x/weight, got {:?}",
            x_c.dtype()
        );
    }
    if conv_state.dtype() != DType::F32 {
        candle_core::bail!(
            "metal causal_conv1d_fwd expects F32 conv_state, got {:?}",
            conv_state.dtype()
        );
    }

    let batch = conv_state.dim(0)?;

    let snap_c = state_snapshots.map(ensure_contiguous).transpose()?;
    if let Some(ref s) = snap_c {
        if s.dtype() != x_c.dtype() {
            candle_core::bail!(
                "metal causal_conv1d_fwd: state_snapshots dtype {:?} != x dtype {:?}",
                s.dtype(),
                x_c.dtype()
            );
        }
    }

    let cu_m = get_metal_slice(&cu_u32)?;
    launch_conv_fwd(
        &x_c,
        &weight_c,
        bias_c.as_ref(),
        conv_state,
        snap_c.as_ref(),
        metal_kernels::ConvSequences::Packed {
            offsets: cu_m.storage.buffer(),
            offset: cu_m.offset_in_bytes,
            batch: batch as i32,
        },
        activation_silu,
    )
}

#[cfg(feature = "metal")]
fn launch_conv_fwd(
    x_c: &Tensor,
    weight_c: &Tensor,
    bias: Option<&Tensor>,
    conv_state: &mut Tensor,
    snapshots: Option<&Tensor>,
    sequences: metal_kernels::ConvSequences<'_>,
    activation_silu: bool,
) -> Result<Tensor> {
    let (total_tokens, d_conv) = x_c.dims2()?;
    let kernel_size = weight_c.dim(2)?;
    let out = Tensor::zeros((total_tokens, d_conv), x_c.dtype(), x_c.device())?;
    let x_m = get_metal_slice(x_c)?;
    let weight_m = get_metal_slice(weight_c)?;
    let bias_m = bias.map(get_metal_slice).transpose()?;
    let state_m = get_metal_slice(conv_state)?;
    let out_m = get_metal_slice(&out)?;
    let snap_m = snapshots.map(get_metal_slice).transpose()?;
    let dev = x_m.storage.device();
    let encoder = dev.command_encoder()?;
    metal_kernels::call_gdn_causal_conv1d_fwd(
        dev.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        x_c.dtype(),
        x_m.storage.buffer(),
        x_m.offset_in_bytes,
        weight_m.storage.buffer(),
        weight_m.offset_in_bytes,
        bias_m
            .as_ref()
            .map(|b| (b.storage.buffer(), b.offset_in_bytes)),
        state_m.storage.buffer(),
        state_m.offset_in_bytes,
        out_m.storage.buffer(),
        out_m.offset_in_bytes,
        snap_m
            .as_ref()
            .map(|s| (s.storage.buffer(), s.offset_in_bytes)),
        sequences,
        d_conv as i32,
        kernel_size as i32,
        activation_silu,
    )
    .map_err(candle_core::Error::wrap)?;

    Ok(out)
}

#[cfg(feature = "metal")]
pub fn causal_conv1d_update(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    conv_state: &mut Tensor,
    activation_silu: bool,
) -> Result<Tensor> {
    let x_c = ensure_contiguous(x)?;
    let weight_c = ensure_contiguous(weight)?;
    let bias_c = bias.map(ensure_contiguous).transpose()?;
    if !conv_state.is_contiguous() {
        candle_core::bail!("metal causal_conv1d_update expects contiguous conv_state");
    }
    if x_c.dtype() != weight_c.dtype() {
        candle_core::bail!(
            "metal causal_conv1d_update dtype mismatch: x={:?}, weight={:?}",
            x_c.dtype(),
            weight_c.dtype(),
        );
    }
    if !matches!(x_c.dtype(), DType::BF16 | DType::F32) {
        candle_core::bail!(
            "metal causal_conv1d_update expects BF16 or F32 x/weight, got {:?}",
            x_c.dtype()
        );
    }
    if conv_state.dtype() != DType::F32 {
        candle_core::bail!(
            "metal causal_conv1d_update expects F32 conv_state, got {:?}",
            conv_state.dtype()
        );
    }

    let (batch, d_conv) = x_c.dims2()?;
    let kernel_size = weight_c.dim(2)?;
    let out = Tensor::zeros((batch, d_conv), x_c.dtype(), x_c.device())?;

    let x_m = get_metal_slice(&x_c)?;
    let weight_m = get_metal_slice(&weight_c)?;
    let bias_m = bias_c.as_ref().map(get_metal_slice).transpose()?;
    let state_m = get_metal_slice(conv_state)?;
    let out_m = get_metal_slice(&out)?;

    let dev = x_m.storage.device();
    let encoder = dev.command_encoder()?;
    metal_kernels::call_gdn_causal_conv1d_update(
        dev.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        x_c.dtype(),
        x_m.storage.buffer(),
        x_m.offset_in_bytes,
        weight_m.storage.buffer(),
        weight_m.offset_in_bytes,
        bias_m
            .as_ref()
            .map(|b| (b.storage.buffer(), b.offset_in_bytes)),
        state_m.storage.buffer(),
        state_m.offset_in_bytes,
        out_m.storage.buffer(),
        out_m.offset_in_bytes,
        batch as i32,
        d_conv as i32,
        kernel_size as i32,
        activation_silu,
    )
    .map_err(candle_core::Error::wrap)?;

    Ok(out)
}

#[cfg(feature = "metal")]
pub fn causal_conv1d_update_slots(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    conv_state: &mut Tensor,
    slots: &Tensor,
    activation_silu: bool,
) -> Result<Tensor> {
    let x_c = ensure_contiguous(x)?;
    let weight_c = ensure_contiguous(weight)?;
    let bias_c = bias.map(ensure_contiguous).transpose()?;
    let slots_c = if slots.dtype() == DType::I64 {
        ensure_contiguous(slots)?
    } else {
        candle_core::bail!("metal causal_conv1d_update_slots expects I64 slots");
    };
    if !conv_state.is_contiguous() {
        candle_core::bail!("metal causal_conv1d_update_slots expects contiguous conv_state");
    }
    if x_c.dtype() != weight_c.dtype() {
        candle_core::bail!(
            "metal causal_conv1d_update_slots dtype mismatch: x={:?}, weight={:?}",
            x_c.dtype(),
            weight_c.dtype(),
        );
    }
    if !matches!(x_c.dtype(), DType::BF16 | DType::F32) {
        candle_core::bail!(
            "metal causal_conv1d_update_slots expects BF16 or F32 x/weight, got {:?}",
            x_c.dtype()
        );
    }
    if conv_state.dtype() != DType::F32 {
        candle_core::bail!(
            "metal causal_conv1d_update_slots expects F32 conv_state, got {:?}",
            conv_state.dtype()
        );
    }

    let (batch, d_conv) = x_c.dims2()?;
    if slots_c.dim(0)? != batch {
        candle_core::bail!(
            "metal causal_conv1d_update_slots expects slots [batch], got {:?}",
            slots_c.shape()
        );
    }
    let kernel_size = weight_c.dim(2)?;
    let out = Tensor::zeros((batch, d_conv), x_c.dtype(), x_c.device())?;

    let x_m = get_metal_slice(&x_c)?;
    let weight_m = get_metal_slice(&weight_c)?;
    let bias_m = bias_c.as_ref().map(get_metal_slice).transpose()?;
    let state_m = get_metal_slice(conv_state)?;
    let slots_m = get_metal_slice_with_dtype_size(&slots_c, std::mem::size_of::<i64>())?;
    let out_m = get_metal_slice(&out)?;

    let dev = x_m.storage.device();
    let encoder = dev.command_encoder()?;
    metal_kernels::call_gdn_causal_conv1d_update_slots(
        dev.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        x_c.dtype(),
        x_m.storage.buffer(),
        x_m.offset_in_bytes,
        weight_m.storage.buffer(),
        weight_m.offset_in_bytes,
        bias_m
            .as_ref()
            .map(|b| (b.storage.buffer(), b.offset_in_bytes)),
        state_m.storage.buffer(),
        state_m.offset_in_bytes,
        slots_m.storage.buffer(),
        slots_m.offset_in_bytes,
        out_m.storage.buffer(),
        out_m.offset_in_bytes,
        batch as i32,
        d_conv as i32,
        kernel_size as i32,
        activation_silu,
    )
    .map_err(candle_core::Error::wrap)?;

    Ok(out)
}

#[cfg(feature = "metal")]
pub fn fused_gdn_gating(
    a_log: &Tensor,
    a: &Tensor,
    b: &Tensor,
    dt_bias: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let a_c = ensure_contiguous(a)?;
    let b_c = if b.dtype() == a_c.dtype() {
        ensure_contiguous(b)?
    } else {
        b.to_dtype(a_c.dtype())?.contiguous()?
    };
    if a_log.dtype() != DType::F32 {
        candle_core::bail!(
            "metal fused_gdn_gating expects F32 a_log, got {:?}",
            a_log.dtype()
        );
    }
    if dt_bias.dtype() != DType::F32 {
        candle_core::bail!(
            "metal fused_gdn_gating expects F32 dt_bias, got {:?}",
            dt_bias.dtype()
        );
    }
    let a_log_c = ensure_contiguous(a_log)?;
    let dt_c = ensure_contiguous(dt_bias)?;
    let (batch, seq_len, heads) = a_c.dims3()?;
    if b_c.shape() != a_c.shape() {
        candle_core::bail!(
            "metal fused_gdn_gating shape mismatch: a={:?}, b={:?}",
            a_c.shape(),
            b_c.shape()
        );
    }
    if dt_c.dim(0)? != heads || a_log_c.dim(0)? != heads {
        candle_core::bail!(
            "metal fused_gdn_gating expects head-sized a_log/dt_bias, got a_log={:?}, dt_bias={:?}, heads={heads}",
            a_log_c.shape(),
            dt_c.shape()
        );
    }
    let g = unsafe { Tensor::empty_(a_c.shape(), DType::F32, a_c.device())? };
    let beta = unsafe { Tensor::empty_(a_c.shape(), DType::F32, a_c.device())? };

    let a_log_m = get_metal_slice(&a_log_c)?;
    let a_m = get_metal_slice(&a_c)?;
    let b_m = get_metal_slice(&b_c)?;
    let dt_m = get_metal_slice(&dt_c)?;
    let g_m = get_metal_slice(&g)?;
    let beta_m = get_metal_slice(&beta)?;
    let dev = a_m.storage.device();
    let encoder = dev.command_encoder()?;
    metal_kernels::call_gdn_fused_gating(
        dev.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        a_c.dtype(),
        a_log_m.storage.buffer(),
        a_log_m.offset_in_bytes,
        a_m.storage.buffer(),
        a_m.offset_in_bytes,
        b_m.storage.buffer(),
        b_m.offset_in_bytes,
        dt_m.storage.buffer(),
        dt_m.offset_in_bytes,
        g_m.storage.buffer(),
        g_m.offset_in_bytes,
        beta_m.storage.buffer(),
        beta_m.offset_in_bytes,
        (batch * seq_len * heads) as i32,
        heads as i32,
    )
    .map_err(candle_core::Error::wrap)?;
    Ok((g, beta))
}

#[cfg(feature = "metal")]
pub fn gated_rmsnorm_silu_mul(
    x: &Tensor,
    z: &Tensor,
    norm_weight: &Tensor,
    norm_bias: Option<&Tensor>,
    eps: f64,
    group_size: usize,
) -> Result<Tensor> {
    let x_c = ensure_contiguous(x)?;
    let z_c = if z.dtype() == x_c.dtype() {
        ensure_contiguous(z)?
    } else {
        z.to_dtype(x_c.dtype())?.contiguous()?
    };
    let norm_weight_c = ensure_contiguous(norm_weight)?;
    let norm_bias_c = norm_bias.map(ensure_contiguous).transpose()?;

    let (rows, value_dim) = x_c.dims2()?;
    let (z_rows, z_dim) = z_c.dims2()?;
    if z_rows != rows || z_dim != value_dim {
        candle_core::bail!(
            "metal gated_rmsnorm_silu_mul shape mismatch: x={:?}, z={:?}",
            x_c.shape(),
            z_c.shape()
        );
    }
    if group_size == 0 || value_dim % group_size != 0 {
        candle_core::bail!(
            "metal gated_rmsnorm_silu_mul invalid group_size={} for value_dim={}",
            group_size,
            value_dim
        );
    }
    let weight_len = norm_weight_c.dim(0)?;
    let per_group_weights = if weight_len == group_size {
        true
    } else if weight_len == value_dim {
        false
    } else {
        candle_core::bail!(
            "metal gated_rmsnorm_silu_mul invalid weight shape {:?}",
            norm_weight_c.shape()
        );
    };
    if let Some(ref bias_c) = norm_bias_c {
        let expected = if per_group_weights {
            group_size
        } else {
            value_dim
        };
        if bias_c.dim(0)? != expected {
            candle_core::bail!(
                "metal gated_rmsnorm_silu_mul invalid bias shape {:?}, expected [{}]",
                bias_c.shape(),
                expected
            );
        }
    }
    if !(norm_weight_c.dtype() == x_c.dtype() || norm_weight_c.dtype() == DType::F32) {
        candle_core::bail!(
            "metal gated_rmsnorm_silu_mul unsupported weight dtype {:?} for input {:?}",
            norm_weight_c.dtype(),
            x_c.dtype()
        );
    }

    let out = unsafe { Tensor::empty_((rows, value_dim), x_c.dtype(), x_c.device())? };
    let x_m = get_metal_slice(&x_c)?;
    let z_m = get_metal_slice(&z_c)?;
    let w_m = get_metal_slice(&norm_weight_c)?;
    let b_m = norm_bias_c.as_ref().map(get_metal_slice).transpose()?;
    let out_m = get_metal_slice(&out)?;
    let dev = x_m.storage.device();
    let encoder = dev.command_encoder()?;
    metal_kernels::call_gdn_gated_rmsnorm_silu_mul(
        dev.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        x_c.dtype(),
        norm_weight_c.dtype(),
        x_m.storage.buffer(),
        x_m.offset_in_bytes,
        z_m.storage.buffer(),
        z_m.offset_in_bytes,
        w_m.storage.buffer(),
        w_m.offset_in_bytes,
        b_m.as_ref()
            .map(|b| (b.storage.buffer(), b.offset_in_bytes)),
        out_m.storage.buffer(),
        out_m.offset_in_bytes,
        rows as i32,
        value_dim as i32,
        group_size as i32,
        eps as f32,
        per_group_weights,
        norm_bias_c.is_some(),
    )
    .map_err(candle_core::Error::wrap)?;
    Ok(out)
}

/// Sigmoid-gated variant (Qwen4 `output_gate_type = "sigmoid"`).
/// Fuse the application of per-head weights and gate for Qwen4.
#[cfg(feature = "metal")]
pub fn gated_rmsnorm_sigmoid_mul(
    x: &Tensor,
    z: &Tensor,
    norm_weight: &Tensor,
    norm_bias: Option<&Tensor>,
    eps: f64,
    group_size: usize,
) -> Result<Tensor> {
    let x_c = ensure_contiguous(x)?;
    let (rows, value_dim) = x_c.dims2()?;
    if group_size == 0 || value_dim % group_size != 0 {
        candle_core::bail!(
            "metal gated_rmsnorm_sigmoid_mul invalid group_size={} for value_dim={}",
            group_size,
            value_dim
        );
    }
    if group_size == 128
        && norm_bias.is_none()
        && norm_weight.dims() == [128]
        && z.elem_count() == x_c.elem_count()
        && x_c.device().is_metal()
    {
        return crate::qwen4::metal::gdn_sigmoid(
            &x_c,
            &z.contiguous()?,
            &norm_weight.contiguous()?,
            eps,
        );
    }
    let num_groups = value_dim / group_size;
    let xg = x_c
        .to_dtype(DType::F32)?
        .reshape((rows, num_groups, group_size))?;
    let sumsq = xg.sqr()?.sum_keepdim(candle_core::D::Minus1)?;
    let inv_rms = ((sumsq / group_size as f64)? + eps)?.sqrt()?;
    let normed = xg.broadcast_div(&inv_rms)?;
    let weight_len = norm_weight.dim(0)?;
    let normed = if weight_len == group_size {
        normed.broadcast_mul(&norm_weight.to_dtype(DType::F32)?)?
    } else {
        let w = norm_weight
            .to_dtype(DType::F32)?
            .reshape((1, num_groups, group_size))?;
        normed.broadcast_mul(&w)?
    };
    let normed = if let Some(b) = norm_bias {
        if b.dim(0)? == group_size {
            normed.broadcast_add(&b.to_dtype(DType::F32)?)?
        } else {
            let b = b
                .to_dtype(DType::F32)?
                .reshape((1, num_groups, group_size))?;
            normed.broadcast_add(&b)?
        }
    } else {
        normed
    };
    let gate = candle_nn::ops::sigmoid(&z.to_dtype(DType::F32)?)?
        .reshape((rows, num_groups, group_size))?;
    (normed * gate)?
        .reshape((rows, value_dim))?
        .to_dtype(x_c.dtype())
}

/// Split a packed convolution into contiguous heads for prefill and verification.
#[cfg(feature = "metal")]
pub fn try_split_norm(
    x: &Tensor,
    key_heads: usize,
    value_heads: usize,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    let (n, width) = x.dims2()?;
    let heads = key_heads.saturating_mul(2).saturating_add(value_heads);
    if !x.device().is_metal()
        || !matches!(x.dtype(), DType::F32 | DType::BF16 | DType::F16)
        || !x.is_contiguous()
        || key_heads == 0
        || value_heads == 0
        || n == 0
        || width != heads.saturating_mul(128)
        || x.elem_count() > i32::MAX as usize
    {
        return Ok(None);
    }
    // Each SIMD group writes all 128 channels of one output head.
    let output = |h: usize| unsafe { Tensor::empty_((n, h, 128), x.dtype(), x.device()) };
    let (q, k, v) = (output(key_heads)?, output(key_heads)?, output(value_heads)?);
    let slices = [
        get_metal_slice(x)?,
        get_metal_slice(&q)?,
        get_metal_slice(&k)?,
        get_metal_slice(&v)?,
    ];
    let dev = slices[0].storage.device();
    let encoder = dev.command_encoder()?;
    metal_kernels::call_gdn_split_norm(
        dev.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        x.dtype(),
        slices
            .each_ref()
            .map(|s| (s.storage.buffer(), s.offset_in_bytes)),
        n as u32,
        key_heads as u32,
        heads as u32,
    )
    .map_err(candle_core::Error::wrap)?;
    Ok(Some((q, k, v)))
}

#[cfg(feature = "metal")]
pub fn l2_norm_last_dim(input: &Tensor, eps: f64) -> Result<Tensor> {
    let input_c = ensure_contiguous(input)?;
    let shape = input_c.shape();
    if shape.rank() < 2 {
        candle_core::bail!(
            "l2_norm_last_dim expects at least 2D input, got {:?}",
            shape
        );
    }
    let dim = shape.dims()[shape.rank() - 1];
    let rows = shape.elem_count() / dim;
    let output = unsafe { Tensor::empty_(shape, input_c.dtype(), input_c.device())? };
    let in_m = get_metal_slice(&input_c)?;
    let out_m = get_metal_slice(&output)?;
    let dev = in_m.storage.device();
    let encoder = dev.command_encoder()?;
    metal_kernels::call_gdn_l2_norm_last_dim(
        dev.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        input_c.dtype(),
        in_m.storage.buffer(),
        in_m.offset_in_bytes,
        out_m.storage.buffer(),
        out_m.offset_in_bytes,
        rows as i32,
        dim as i32,
        eps as f32,
    )
    .map_err(candle_core::Error::wrap)?;
    Ok(output)
}

#[cfg(feature = "metal")]
pub fn gated_delta_rule_recurrence(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let q_c = ensure_contiguous(q)?;
    let k_c = ensure_contiguous(k)?;
    let v_c = ensure_contiguous(v)?;
    let g_f32 = ensure_f32_contiguous(g)?.exp()?;
    let beta_f32 = ensure_f32_contiguous(beta)?;
    if state.dtype() != DType::F32 || !state.is_contiguous() {
        candle_core::bail!(
            "metal gated_delta_rule_recurrence expects contiguous F32 state, got {:?}",
            state.dtype()
        );
    }

    let (bh, seq_len, k_dim) = q_c.dims3()?;
    let v_dim = v_c.dim(2)?;
    let out = unsafe { Tensor::empty_((bh, seq_len, v_dim), q_c.dtype(), q_c.device())? };
    let q_m = get_metal_slice(&q_c)?;
    let k_m = get_metal_slice(&k_c)?;
    let v_m = get_metal_slice(&v_c)?;
    let g_m = get_metal_slice(&g_f32)?;
    let beta_m = get_metal_slice(&beta_f32)?;
    let state_m = get_metal_slice(state)?;
    let out_m = get_metal_slice(&out)?;
    let dev = q_m.storage.device();
    let encoder = dev.command_encoder()?;
    metal_kernels::call_gdn_gated_delta_rule_recurrence(
        dev.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        q_c.dtype(),
        q_m.storage.buffer(),
        q_m.offset_in_bytes,
        k_m.storage.buffer(),
        k_m.offset_in_bytes,
        v_m.storage.buffer(),
        v_m.offset_in_bytes,
        g_m.storage.buffer(),
        g_m.offset_in_bytes,
        beta_m.storage.buffer(),
        beta_m.offset_in_bytes,
        state_m.storage.buffer(),
        state_m.offset_in_bytes,
        out_m.storage.buffer(),
        out_m.offset_in_bytes,
        bh as i32,
        seq_len as i32,
        k_dim as i32,
        v_dim as i32,
    )
    .map_err(candle_core::Error::wrap)?;
    Ok(out)
}

#[cfg(feature = "metal")]
pub fn gated_delta_rule_decode_slots(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    slots: &Tensor,
) -> Result<Tensor> {
    let q_c = ensure_contiguous(q)?;
    let k_c = ensure_contiguous(k)?;
    let v_c = ensure_contiguous(v)?;
    let g_c = ensure_f32_contiguous(g)?.exp()?;
    let beta_c = ensure_f32_contiguous(beta)?;
    let slots_c = if slots.dtype() == DType::I64 {
        ensure_contiguous(slots)?
    } else {
        candle_core::bail!("metal gated_delta_rule_decode_slots expects I64 slots");
    };
    if state.dtype() != DType::F32 || !state.is_contiguous() {
        candle_core::bail!(
            "metal gated_delta_rule_decode_slots expects contiguous F32 state, got {:?}",
            state.dtype()
        );
    }

    let (batch, heads, k_dim) = q_c.dims3()?;
    let v_dim = v_c.dim(2)?;
    let out = Tensor::zeros((batch, heads, v_dim), q_c.dtype(), q_c.device())?;
    let q_m = get_metal_slice(&q_c)?;
    let k_m = get_metal_slice(&k_c)?;
    let v_m = get_metal_slice(&v_c)?;
    let g_m = get_metal_slice(&g_c)?;
    let beta_m = get_metal_slice(&beta_c)?;
    let state_m = get_metal_slice(state)?;
    let slots_m = get_metal_slice_with_dtype_size(&slots_c, std::mem::size_of::<i64>())?;
    let out_m = get_metal_slice(&out)?;
    let dev = q_m.storage.device();
    let encoder = dev.command_encoder()?;
    metal_kernels::call_gdn_gated_delta_rule_decode_slots(
        dev.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        q_c.dtype(),
        q_m.storage.buffer(),
        q_m.offset_in_bytes,
        k_m.storage.buffer(),
        k_m.offset_in_bytes,
        v_m.storage.buffer(),
        v_m.offset_in_bytes,
        g_m.storage.buffer(),
        g_m.offset_in_bytes,
        beta_m.storage.buffer(),
        beta_m.offset_in_bytes,
        state_m.storage.buffer(),
        state_m.offset_in_bytes,
        slots_m.storage.buffer(),
        slots_m.offset_in_bytes,
        out_m.storage.buffer(),
        out_m.offset_in_bytes,
        batch as i32,
        heads as i32,
        k_dim as i32,
        v_dim as i32,
    )
    .map_err(candle_core::Error::wrap)?;
    Ok(out)
}

#[cfg(feature = "metal")]
pub fn gated_delta_rule_decode_slots_gqa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    slots: &Tensor,
    q_scale: f32,
) -> Result<Tensor> {
    let q_c = ensure_contiguous(q)?;
    let k_c = ensure_contiguous(k)?;
    let v_c = ensure_contiguous(v)?;
    let g_c = ensure_f32_contiguous(g)?;
    let beta_c = ensure_f32_contiguous(beta)?;
    let slots_c = if slots.dtype() == DType::I64 {
        ensure_contiguous(slots)?
    } else {
        candle_core::bail!("metal gated_delta_rule_decode_slots_gqa expects I64 slots");
    };

    let (batch, num_k_heads, k_dim) = q_c.dims3()?;
    let num_v_heads = v_c.dim(1)?;
    let v_dim = v_c.dim(2)?;
    if num_k_heads == 0 || num_v_heads % num_k_heads != 0 {
        candle_core::bail!(
            "metal gated_delta_rule_decode_slots_gqa: num_v_heads {} not divisible by num_k_heads {}",
            num_v_heads,
            num_k_heads
        );
    }
    if state.dtype() != DType::F32 || !state.is_contiguous() {
        candle_core::bail!(
            "metal gated_delta_rule_decode_slots_gqa expects contiguous F32 state, got {:?}",
            state.dtype()
        );
    }

    let out = Tensor::zeros((batch, num_v_heads, v_dim), q_c.dtype(), q_c.device())?;
    let q_m = get_metal_slice(&q_c)?;
    let k_m = get_metal_slice(&k_c)?;
    let v_m = get_metal_slice(&v_c)?;
    let g_m = get_metal_slice(&g_c)?;
    let beta_m = get_metal_slice(&beta_c)?;
    let state_m = get_metal_slice(state)?;
    let slots_m = get_metal_slice_with_dtype_size(&slots_c, std::mem::size_of::<i64>())?;
    let out_m = get_metal_slice(&out)?;
    let dev = q_m.storage.device();
    let encoder = dev.command_encoder()?;
    metal_kernels::call_gdn_gated_delta_rule_decode_slots_gqa(
        dev.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        q_c.dtype(),
        q_m.storage.buffer(),
        q_m.offset_in_bytes,
        k_m.storage.buffer(),
        k_m.offset_in_bytes,
        v_m.storage.buffer(),
        v_m.offset_in_bytes,
        g_m.storage.buffer(),
        g_m.offset_in_bytes,
        beta_m.storage.buffer(),
        beta_m.offset_in_bytes,
        state_m.storage.buffer(),
        state_m.offset_in_bytes,
        slots_m.storage.buffer(),
        slots_m.offset_in_bytes,
        out_m.storage.buffer(),
        out_m.offset_in_bytes,
        batch as i32,
        num_v_heads as i32,
        num_k_heads as i32,
        k_dim as i32,
        v_dim as i32,
        q_scale,
    )
    .map_err(candle_core::Error::wrap)?;
    Ok(out)
}

#[cfg(feature = "metal")]
pub fn gated_delta_rule_recurrence_varlen(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    slots: &Tensor,
    cu_seqlens: &Tensor,
    state_snapshots: Option<&Tensor>,
) -> Result<Tensor> {
    let q_c = ensure_contiguous(q)?;
    let k_c = ensure_contiguous(k)?;
    let v_c = ensure_contiguous(v)?;
    let g_c = ensure_f32_contiguous(g)?.exp()?;
    let beta_c = ensure_f32_contiguous(beta)?;
    let slots_c = if slots.dtype() == DType::I64 {
        ensure_contiguous(slots)?
    } else {
        candle_core::bail!("metal gated_delta_rule_recurrence_varlen expects I64 slots");
    };
    let cu_u32 = if cu_seqlens.dtype() == DType::U32 {
        ensure_contiguous(cu_seqlens)?
    } else {
        cu_seqlens.to_dtype(DType::U32)?.contiguous()?
    };
    if state.dtype() != DType::F32 || !state.is_contiguous() {
        candle_core::bail!(
            "metal gated_delta_rule_recurrence_varlen expects contiguous F32 state, got {:?}",
            state.dtype()
        );
    }

    let (total_tokens, num_heads, k_dim) = q_c.dims3()?;
    let v_dim = v_c.dim(2)?;
    let batch = slots_c.dim(0)?;
    let out = Tensor::zeros((total_tokens, num_heads, v_dim), q_c.dtype(), q_c.device())?;

    if let Some(snap) = state_snapshots {
        if snap.dtype() != DType::F32 {
            candle_core::bail!(
                "metal gated_delta_rule_recurrence_varlen: state_snapshots must be F32, got {:?}",
                snap.dtype()
            );
        }
    }
    let snap_c = state_snapshots.map(ensure_contiguous).transpose()?;

    let q_m = get_metal_slice(&q_c)?;
    let k_m = get_metal_slice(&k_c)?;
    let v_m = get_metal_slice(&v_c)?;
    let g_m = get_metal_slice(&g_c)?;
    let beta_m = get_metal_slice(&beta_c)?;
    let state_m = get_metal_slice(state)?;
    let slots_m = get_metal_slice_with_dtype_size(&slots_c, std::mem::size_of::<i64>())?;
    let out_m = get_metal_slice(&out)?;
    let snap_m = snap_c.as_ref().map(get_metal_slice).transpose()?;
    let cu_m = get_metal_slice_with_dtype_size(&cu_u32, std::mem::size_of::<u32>())?;
    let dev = q_m.storage.device();
    let encoder = dev.command_encoder()?;
    metal_kernels::call_gdn_gated_delta_rule_recurrence_varlen(
        dev.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        q_c.dtype(),
        q_m.storage.buffer(),
        q_m.offset_in_bytes,
        k_m.storage.buffer(),
        k_m.offset_in_bytes,
        v_m.storage.buffer(),
        v_m.offset_in_bytes,
        g_m.storage.buffer(),
        g_m.offset_in_bytes,
        beta_m.storage.buffer(),
        beta_m.offset_in_bytes,
        state_m.storage.buffer(),
        state_m.offset_in_bytes,
        slots_m.storage.buffer(),
        slots_m.offset_in_bytes,
        out_m.storage.buffer(),
        out_m.offset_in_bytes,
        snap_m
            .as_ref()
            .map(|s| (s.storage.buffer(), s.offset_in_bytes)),
        cu_m.storage.buffer(),
        cu_m.offset_in_bytes,
        batch as i32,
        num_heads as i32,
        k_dim as i32,
        v_dim as i32,
    )
    .map_err(candle_core::Error::wrap)?;
    Ok(out)
}

/// GQA variant of varlen recurrence for Metal: q/k have num_k_heads, v/g/beta/state/out have num_v_heads.
/// Fuses q_scale multiplication into the kernel to avoid separate allocation.
#[cfg(feature = "metal")]
pub fn gated_delta_rule_recurrence_varlen_gqa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    slots: &Tensor,
    cu_seqlens: &Tensor,
    q_scale: f32,
    state_snapshots: Option<&Tensor>,
) -> Result<Tensor> {
    let q_c = ensure_contiguous(q)?;
    let k_c = ensure_contiguous(k)?;
    let v_c = ensure_contiguous(v)?;
    let g_c = ensure_f32_contiguous(g)?;
    let beta_c = ensure_f32_contiguous(beta)?;
    let slots_c = if slots.dtype() == DType::I64 {
        ensure_contiguous(slots)?
    } else {
        candle_core::bail!("metal gated_delta_rule_recurrence_varlen_gqa expects I64 slots");
    };
    let cu_u32 = if cu_seqlens.dtype() == DType::U32 {
        ensure_contiguous(cu_seqlens)?
    } else {
        cu_seqlens.to_dtype(DType::U32)?.contiguous()?
    };
    if state.dtype() != DType::F32 || !state.is_contiguous() {
        candle_core::bail!(
            "metal gated_delta_rule_recurrence_varlen_gqa expects contiguous F32 state, got {:?}",
            state.dtype()
        );
    }
    if let Some(snap) = state_snapshots {
        if snap.dtype() != DType::F32 {
            candle_core::bail!(
                "metal gated_delta_rule_recurrence_varlen_gqa: state_snapshots must be F32, got {:?}",
                snap.dtype()
            );
        }
    }
    let snap_c = state_snapshots.map(ensure_contiguous).transpose()?;

    let (total_tokens, num_k_heads, k_dim) = q_c.dims3()?;
    let num_v_heads = v_c.dim(1)?;
    let v_dim = v_c.dim(2)?;
    let batch = slots_c.dim(0)?;

    if num_k_heads == 0 || num_v_heads % num_k_heads != 0 {
        candle_core::bail!(
            "metal gated_delta_rule_recurrence_varlen_gqa: num_v_heads {} not divisible by num_k_heads {}",
            num_v_heads,
            num_k_heads
        );
    }

    let out = Tensor::zeros(
        (total_tokens, num_v_heads, v_dim),
        q_c.dtype(),
        q_c.device(),
    )?;

    let q_m = get_metal_slice(&q_c)?;
    let k_m = get_metal_slice(&k_c)?;
    let v_m = get_metal_slice(&v_c)?;
    let g_m = get_metal_slice(&g_c)?;
    let beta_m = get_metal_slice(&beta_c)?;
    let state_m = get_metal_slice(state)?;
    let slots_m = get_metal_slice_with_dtype_size(&slots_c, std::mem::size_of::<i64>())?;
    let out_m = get_metal_slice(&out)?;
    let snap_m = snap_c.as_ref().map(get_metal_slice).transpose()?;
    let cu_m = get_metal_slice_with_dtype_size(&cu_u32, std::mem::size_of::<u32>())?;
    let dev = q_m.storage.device();
    let encoder = dev.command_encoder()?;
    metal_kernels::call_gdn_gated_delta_rule_recurrence_varlen_gqa(
        dev.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        q_c.dtype(),
        q_m.storage.buffer(),
        q_m.offset_in_bytes,
        k_m.storage.buffer(),
        k_m.offset_in_bytes,
        v_m.storage.buffer(),
        v_m.offset_in_bytes,
        g_m.storage.buffer(),
        g_m.offset_in_bytes,
        beta_m.storage.buffer(),
        beta_m.offset_in_bytes,
        state_m.storage.buffer(),
        state_m.offset_in_bytes,
        slots_m.storage.buffer(),
        slots_m.offset_in_bytes,
        out_m.storage.buffer(),
        out_m.offset_in_bytes,
        snap_m
            .as_ref()
            .map(|s| (s.storage.buffer(), s.offset_in_bytes)),
        cu_m.storage.buffer(),
        cu_m.offset_in_bytes,
        batch as i32,
        num_v_heads as i32,
        num_k_heads as i32,
        k_dim as i32,
        v_dim as i32,
        q_scale,
        total_tokens,
    )
    .map_err(candle_core::Error::wrap)?;
    Ok(out)
}

/// Causal conv1d forward pass for variable-length sequences (prefill mode).
#[cfg(feature = "cuda")]
pub fn causal_conv1d_fwd(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    conv_state: &mut Tensor,
    state_snapshots: Option<&Tensor>,
    cu_seqlens: Option<&Tensor>,
    activation_silu: bool,
) -> Result<Tensor> {
    match (x.device(), x.dtype(), cu_seqlens) {
        (Device::Cuda(dev), DType::F16 | DType::BF16 | DType::F32, Some(cu)) => {
            let (total_tokens, d_conv) = x.dims2()?;
            let kernel_size = weight.dim(2)?;
            if kernel_size > 16 {
                candle_core::bail!(
                    "causal_conv1d_fwd only supports kernel_size <= 16 on CUDA, got {}",
                    kernel_size
                );
            }
            let batch = conv_state.dim(0)?;
            let out = cuda_full_write_output((total_tokens, d_conv), x.dtype(), x.device())?;
            let cu_u32 = if cu.dtype() == DType::U32 {
                cu.clone()
            } else {
                cu.to_dtype(DType::U32)?
            };

            let x_ptr = get_cuda_const_ptr(x)?;
            let weight_ptr = get_cuda_const_ptr(weight)?;
            let bias_ptr = if let Some(b) = bias {
                get_cuda_const_ptr(b)?
            } else {
                std::ptr::null()
            };
            let state_ptr = get_cuda_mut_ptr(conv_state)?;
            let out_ptr = get_cuda_mut_ptr(&out)?;
            let snapshots_ptr = if let Some(snapshots) = state_snapshots {
                if snapshots.dtype() != x.dtype() {
                    candle_core::bail!(
                        "causal_conv1d_fwd snapshot dtype mismatch: snapshots={:?}, x={:?}",
                        snapshots.dtype(),
                        x.dtype()
                    );
                }
                if snapshots.dims() != [total_tokens, d_conv, kernel_size.saturating_sub(1)] {
                    candle_core::bail!(
                        "causal_conv1d_fwd snapshot shape {:?} != expected [{}, {}, {}]",
                        snapshots.shape(),
                        total_tokens,
                        d_conv,
                        kernel_size.saturating_sub(1)
                    );
                }
                get_cuda_mut_ptr(snapshots)?
            } else {
                std::ptr::null_mut()
            };
            let cu_ptr = get_cuda_const_ptr_u32(&cu_u32)?;
            let stream = *dev.cu_stream() as i64;

            let state_f32_ptr = state_ptr as *mut f32;
            // Token-parallel vectorized path.  It returns non-zero when the
            // layout is unsupported (e.g. d_conv not divisible by the vector
            // width or kernel_size > 4), in which case the reference kernel
            // handles the call.
            let status = unsafe {
                match x.dtype() {
                    DType::F16 => ffi::causal_conv1d_fwd_parallel_f16(
                        x_ptr,
                        weight_ptr,
                        bias_ptr,
                        state_f32_ptr,
                        out_ptr,
                        snapshots_ptr,
                        cu_ptr,
                        batch as c_int,
                        d_conv as c_int,
                        kernel_size as c_int,
                        total_tokens as c_int,
                        activation_silu,
                        stream,
                    ),
                    DType::BF16 => ffi::causal_conv1d_fwd_parallel_bf16(
                        x_ptr,
                        weight_ptr,
                        bias_ptr,
                        state_f32_ptr,
                        out_ptr,
                        snapshots_ptr,
                        cu_ptr,
                        batch as c_int,
                        d_conv as c_int,
                        kernel_size as c_int,
                        total_tokens as c_int,
                        activation_silu,
                        stream,
                    ),
                    DType::F32 => ffi::causal_conv1d_fwd_parallel_f32(
                        x_ptr as *const f32,
                        weight_ptr as *const f32,
                        bias_ptr as *const f32,
                        state_f32_ptr,
                        out_ptr as *mut f32,
                        snapshots_ptr as *mut f32,
                        cu_ptr,
                        batch as c_int,
                        d_conv as c_int,
                        kernel_size as c_int,
                        total_tokens as c_int,
                        activation_silu,
                        stream,
                    ),
                    _ => unreachable!(),
                }
            };
            if status != 0 {
                unsafe {
                    match x.dtype() {
                        DType::F16 => ffi::causal_conv1d_fwd_f16(
                            x_ptr,
                            weight_ptr,
                            bias_ptr,
                            state_f32_ptr,
                            out_ptr,
                            snapshots_ptr,
                            cu_ptr,
                            batch as c_int,
                            d_conv as c_int,
                            kernel_size as c_int,
                            activation_silu,
                            stream,
                        ),
                        DType::BF16 => ffi::causal_conv1d_fwd_bf16(
                            x_ptr,
                            weight_ptr,
                            bias_ptr,
                            state_f32_ptr,
                            out_ptr,
                            snapshots_ptr,
                            cu_ptr,
                            batch as c_int,
                            d_conv as c_int,
                            kernel_size as c_int,
                            activation_silu,
                            stream,
                        ),
                        DType::F32 => ffi::causal_conv1d_fwd_f32(
                            x_ptr as *const f32,
                            weight_ptr as *const f32,
                            bias_ptr as *const f32,
                            state_f32_ptr,
                            out_ptr as *mut f32,
                            snapshots_ptr as *mut f32,
                            cu_ptr,
                            batch as c_int,
                            d_conv as c_int,
                            kernel_size as c_int,
                            activation_silu,
                            stream,
                        ),
                        _ => unreachable!(),
                    }
                }
            }
            Ok(out)
        }
        _ => {
            candle_core::bail!(
                "Invalid tensor device {:?} for causal_conv1d_fwd",
                x.device()
            );
        }
    }
}

/// Causal conv1d single-step update for decode mode.
#[cfg(feature = "cuda")]
pub fn causal_conv1d_update(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    conv_state: &mut Tensor,
    activation_silu: bool,
) -> Result<Tensor> {
    match (x.device(), x.dtype()) {
        (Device::Cuda(dev), DType::F16 | DType::BF16 | DType::F32) => {
            let (batch, d_conv) = x.dims2()?;
            let kernel_size = weight.dim(2)?;
            let out = cuda_full_write_output((batch, d_conv), x.dtype(), x.device())?;

            let x_ptr = get_cuda_const_ptr(x)?;
            let weight_ptr = get_cuda_const_ptr(weight)?;
            let bias_ptr = if let Some(b) = bias {
                get_cuda_const_ptr(b)?
            } else {
                std::ptr::null()
            };
            let state_ptr = get_cuda_mut_ptr(conv_state)?;
            let state_f32_ptr = state_ptr as *mut f32;
            let out_ptr = get_cuda_mut_ptr(&out)?;
            let stream = *dev.cu_stream() as i64;

            unsafe {
                match x.dtype() {
                    DType::F16 => ffi::causal_conv1d_update_f16(
                        x_ptr,
                        weight_ptr,
                        bias_ptr,
                        state_f32_ptr,
                        out_ptr,
                        batch as c_int,
                        d_conv as c_int,
                        kernel_size as c_int,
                        activation_silu,
                        stream,
                    ),
                    DType::BF16 => ffi::causal_conv1d_update_bf16(
                        x_ptr,
                        weight_ptr,
                        bias_ptr,
                        state_f32_ptr,
                        out_ptr,
                        batch as c_int,
                        d_conv as c_int,
                        kernel_size as c_int,
                        activation_silu,
                        stream,
                    ),
                    DType::F32 => ffi::causal_conv1d_update_f32(
                        x_ptr as *const f32,
                        weight_ptr as *const f32,
                        bias_ptr as *const f32,
                        state_f32_ptr,
                        out_ptr as *mut f32,
                        batch as c_int,
                        d_conv as c_int,
                        kernel_size as c_int,
                        activation_silu,
                        stream,
                    ),
                    _ => unreachable!(),
                }
            }
            Ok(out)
        }
        _ => {
            candle_core::bail!(
                "Invalid tensor device {:?} for causal_conv1d_update",
                x.device()
            );
        }
    }
}

/// Causal conv1d single-step update with slot-indexed global state.
#[cfg(feature = "cuda")]
pub fn causal_conv1d_update_slots(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    conv_state: &mut Tensor,
    slots: &Tensor,
    activation_silu: bool,
) -> Result<Tensor> {
    match (x.device(), x.dtype()) {
        (Device::Cuda(dev), DType::F16 | DType::BF16 | DType::F32) => {
            let x_c = x.contiguous()?;
            let weight_c = weight.contiguous()?;
            let bias_c = if let Some(b) = bias {
                Some(b.contiguous()?)
            } else {
                None
            };

            let (batch, d_conv) = x_c.dims2()?;
            let kernel_size = weight_c.dim(2)?;
            if slots.dtype() != DType::I64 || slots.dim(0)? != batch {
                candle_core::bail!(
                    "causal_conv1d_update_slots expects slots [batch] I64, got {:?} {:?}",
                    slots.shape(),
                    slots.dtype()
                );
            }
            let out = Tensor::zeros((batch, d_conv), x.dtype(), x.device())?;

            let x_ptr = get_cuda_const_ptr(&x_c)?;
            let weight_ptr = get_cuda_const_ptr(&weight_c)?;
            let bias_ptr = if let Some(ref b) = bias_c {
                get_cuda_const_ptr(b)?
            } else {
                std::ptr::null()
            };
            let state_ptr = get_cuda_mut_ptr(conv_state)?;
            let state_f32_ptr = state_ptr as *mut f32;
            let slots_ptr = get_cuda_const_ptr_i64(slots)?;
            let out_ptr = get_cuda_mut_ptr(&out)?;
            let stream = *dev.cu_stream() as i64;

            unsafe {
                match x.dtype() {
                    DType::F16 => ffi::causal_conv1d_update_slots_f16(
                        x_ptr,
                        weight_ptr,
                        bias_ptr,
                        state_f32_ptr,
                        slots_ptr,
                        out_ptr,
                        batch as c_int,
                        d_conv as c_int,
                        kernel_size as c_int,
                        activation_silu,
                        stream,
                    ),
                    DType::BF16 => ffi::causal_conv1d_update_slots_bf16(
                        x_ptr,
                        weight_ptr,
                        bias_ptr,
                        state_f32_ptr,
                        slots_ptr,
                        out_ptr,
                        batch as c_int,
                        d_conv as c_int,
                        kernel_size as c_int,
                        activation_silu,
                        stream,
                    ),
                    DType::F32 => ffi::causal_conv1d_update_slots_f32(
                        x_ptr as *const f32,
                        weight_ptr as *const f32,
                        bias_ptr as *const f32,
                        state_f32_ptr,
                        slots_ptr,
                        out_ptr as *mut f32,
                        batch as c_int,
                        d_conv as c_int,
                        kernel_size as c_int,
                        activation_silu,
                        stream,
                    ),
                    _ => unreachable!(),
                }
            }
            Ok(out)
        }
        _ => {
            candle_core::bail!(
                "Invalid tensor device {:?} for causal_conv1d_update_slots",
                x.device()
            );
        }
    }
}

/// Fused GDN gating computation.
/// g = -exp(A_log) * softplus(a + dt_bias)
/// beta = sigmoid(b)
#[cfg(feature = "cuda")]
pub fn fused_gdn_gating(
    a_log: &Tensor,
    a: &Tensor,
    b: &Tensor,
    dt_bias: &Tensor,
) -> Result<(Tensor, Tensor)> {
    match (a.device(), a.dtype()) {
        (Device::Cuda(dev), DType::F16 | DType::BF16 | DType::F32) => {
            let (batch, seq_len, heads) = a.dims3()?;
            let g = cuda_full_write_output(a.shape(), DType::F32, a.device())?;
            let beta = cuda_full_write_output(a.shape(), DType::F32, a.device())?;
            let a_log_f32 = ensure_f32_contiguous(a_log)?;
            let dt_f32 = ensure_f32_contiguous(dt_bias)?;

            let al_ptr = get_cuda_const_ptr(&a_log_f32)? as *const f32;
            let a_ptr = get_cuda_const_ptr(a)?;
            let b_ptr = get_cuda_const_ptr(b)?;
            let dt_ptr = get_cuda_const_ptr(&dt_f32)? as *const f32;
            let g_ptr = get_cuda_mut_ptr(&g)? as *mut f32;
            let beta_ptr = get_cuda_mut_ptr(&beta)? as *mut f32;
            let stream = *dev.cu_stream() as i64;

            unsafe {
                match a.dtype() {
                    DType::F16 => ffi::fused_gdn_gating_f16(
                        al_ptr,
                        a_ptr,
                        b_ptr,
                        dt_ptr,
                        g_ptr,
                        beta_ptr,
                        batch as c_int,
                        seq_len as c_int,
                        heads as c_int,
                        stream,
                    ),
                    DType::BF16 => ffi::fused_gdn_gating_bf16(
                        al_ptr,
                        a_ptr,
                        b_ptr,
                        dt_ptr,
                        g_ptr,
                        beta_ptr,
                        batch as c_int,
                        seq_len as c_int,
                        heads as c_int,
                        stream,
                    ),
                    DType::F32 => ffi::fused_gdn_gating_f32(
                        al_ptr,
                        a_ptr as *const f32,
                        b_ptr as *const f32,
                        dt_ptr,
                        g_ptr,
                        beta_ptr,
                        batch as c_int,
                        seq_len as c_int,
                        heads as c_int,
                        stream,
                    ),
                    _ => unreachable!(),
                }
            }
            Ok((g, beta))
        }
        _ => {
            candle_core::bail!(
                "Invalid tensor device {:?} for fused_gdn_gating",
                a.device()
            );
        }
    }
}

/// Fused gated RMSNorm:
/// out = RMSNorm(x; gamma, bias, eps) * SiLU(z)
/// - `x`: [rows, value_dim]
/// - `z`: [rows, value_dim]
/// - `norm_weight`: [value_dim] (full) or [group_size] (per-group/head)
/// - `norm_bias`: same rule as `norm_weight`
#[cfg(feature = "cuda")]
pub fn gated_rmsnorm_silu_mul(
    x: &Tensor,
    z: &Tensor,
    norm_weight: &Tensor,
    norm_bias: Option<&Tensor>,
    eps: f64,
    group_size: usize,
) -> Result<Tensor> {
    gated_rmsnorm_gate_mul_impl(x, z, norm_weight, norm_bias, eps, group_size, 0)
}

/// Sigmoid-gated variant (Qwen4 `output_gate_type = "sigmoid"`):
/// `out = rmsnorm(x) * gamma * sigmoid(z)`.
#[cfg(feature = "cuda")]
pub fn gated_rmsnorm_sigmoid_mul(
    x: &Tensor,
    z: &Tensor,
    norm_weight: &Tensor,
    norm_bias: Option<&Tensor>,
    eps: f64,
    group_size: usize,
) -> Result<Tensor> {
    gated_rmsnorm_gate_mul_impl(x, z, norm_weight, norm_bias, eps, group_size, 1)
}

#[cfg(feature = "cuda")]
fn gated_rmsnorm_gate_mul_impl(
    x: &Tensor,
    z: &Tensor,
    norm_weight: &Tensor,
    norm_bias: Option<&Tensor>,
    eps: f64,
    group_size: usize,
    act: i32,
) -> Result<Tensor> {
    match (x.device(), x.dtype()) {
        (Device::Cuda(dev), DType::F16 | DType::BF16 | DType::F32) => {
            let x_c = x.contiguous()?;
            let (rows, value_dim) = x_c.dims2()?;
            let z_c = if z.dtype() == x.dtype() {
                z.contiguous()?
            } else {
                z.to_dtype(x.dtype())?.contiguous()?
            };
            let (z_rows, z_dim) = z_c.dims2()?;
            if z_rows != rows || z_dim != value_dim {
                candle_core::bail!(
                    "gated_rmsnorm_silu_mul shape mismatch: x={:?}, z={:?}",
                    x.shape(),
                    z.shape()
                );
            }
            if group_size == 0 || value_dim % group_size != 0 {
                candle_core::bail!(
                    "gated_rmsnorm_silu_mul invalid group_size={} for value_dim={}",
                    group_size,
                    value_dim
                );
            }

            let weight_len = norm_weight.dim(0)?;
            let per_group_weights = if weight_len == group_size {
                true
            } else if weight_len == value_dim {
                false
            } else {
                candle_core::bail!(
                    "gated_rmsnorm_silu_mul invalid weight shape {:?}, expected [{group_size}] or [{value_dim}]",
                    norm_weight.shape()
                );
            };

            let bias = if let Some(b) = norm_bias {
                let b_len = b.dim(0)?;
                let expected = if per_group_weights {
                    group_size
                } else {
                    value_dim
                };
                if b_len != expected {
                    candle_core::bail!(
                        "gated_rmsnorm_silu_mul invalid bias shape {:?}, expected [{expected}]",
                        b.shape()
                    );
                }
                Some(b)
            } else {
                None
            };
            let out = cuda_full_write_output((rows, value_dim), x.dtype(), x.device())?;

            let x_ptr = get_cuda_const_ptr(&x_c)?;
            let z_ptr = get_cuda_const_ptr(&z_c)?;
            let w_ptr = get_cuda_const_ptr(&norm_weight)?;
            let b_ptr = if let Some(ref b) = bias {
                get_cuda_const_ptr(b)?
            } else {
                std::ptr::null()
            };
            let out_ptr = get_cuda_mut_ptr(&out)?;
            let stream = *dev.cu_stream() as i64;
            let eps = eps as f32;

            unsafe {
                match (x.dtype(), act) {
                    (DType::F16, 1) => {
                        if norm_weight.dtype() == DType::F32 {
                            ffi::gdn_gated_rmsnorm_sigmoid_mul_f16_wf32(
                                x_ptr,
                                z_ptr,
                                w_ptr as *const f32,
                                b_ptr as *const f32,
                                out_ptr,
                                rows as c_int,
                                value_dim as c_int,
                                group_size as c_int,
                                eps,
                                per_group_weights,
                                bias.is_some(),
                                stream,
                            )
                        } else {
                            ffi::gdn_gated_rmsnorm_sigmoid_mul_f16(
                                x_ptr,
                                z_ptr,
                                w_ptr,
                                b_ptr,
                                out_ptr,
                                rows as c_int,
                                value_dim as c_int,
                                group_size as c_int,
                                eps,
                                per_group_weights,
                                bias.is_some(),
                                stream,
                            )
                        }
                    }
                    (DType::BF16, 1) => {
                        if norm_weight.dtype() == DType::F32 {
                            ffi::gdn_gated_rmsnorm_sigmoid_mul_bf16_wf32(
                                x_ptr,
                                z_ptr,
                                w_ptr as *const f32,
                                b_ptr as *const f32,
                                out_ptr,
                                rows as c_int,
                                value_dim as c_int,
                                group_size as c_int,
                                eps,
                                per_group_weights,
                                bias.is_some(),
                                stream,
                            )
                        } else {
                            ffi::gdn_gated_rmsnorm_sigmoid_mul_bf16(
                                x_ptr,
                                z_ptr,
                                w_ptr,
                                b_ptr,
                                out_ptr,
                                rows as c_int,
                                value_dim as c_int,
                                group_size as c_int,
                                eps,
                                per_group_weights,
                                bias.is_some(),
                                stream,
                            )
                        }
                    }
                    (DType::F32, 1) => ffi::gdn_gated_rmsnorm_sigmoid_mul_f32(
                        x_ptr as *const f32,
                        z_ptr as *const f32,
                        w_ptr as *const f32,
                        b_ptr as *const f32,
                        out_ptr as *mut f32,
                        rows as c_int,
                        value_dim as c_int,
                        group_size as c_int,
                        eps,
                        per_group_weights,
                        bias.is_some(),
                        stream,
                    ),
                    (DType::F16, _) => {
                        if norm_weight.dtype() == DType::F32 {
                            ffi::gdn_gated_rmsnorm_silu_mul_f16_wf32(
                                x_ptr,
                                z_ptr,
                                w_ptr as *const f32,
                                b_ptr as *const f32,
                                out_ptr,
                                rows as c_int,
                                value_dim as c_int,
                                group_size as c_int,
                                eps,
                                per_group_weights,
                                bias.is_some(),
                                stream,
                            )
                        } else {
                            ffi::gdn_gated_rmsnorm_silu_mul_f16(
                                x_ptr,
                                z_ptr,
                                w_ptr,
                                b_ptr,
                                out_ptr,
                                rows as c_int,
                                value_dim as c_int,
                                group_size as c_int,
                                eps,
                                per_group_weights,
                                bias.is_some(),
                                stream,
                            )
                        }
                    }
                    (DType::BF16, _) => {
                        if norm_weight.dtype() == DType::F32 {
                            ffi::gdn_gated_rmsnorm_silu_mul_bf16_wf32(
                                x_ptr,
                                z_ptr,
                                w_ptr as *const f32,
                                b_ptr as *const f32,
                                out_ptr,
                                rows as c_int,
                                value_dim as c_int,
                                group_size as c_int,
                                eps,
                                per_group_weights,
                                bias.is_some(),
                                stream,
                            )
                        } else {
                            ffi::gdn_gated_rmsnorm_silu_mul_bf16(
                                x_ptr,
                                z_ptr,
                                w_ptr,
                                b_ptr,
                                out_ptr,
                                rows as c_int,
                                value_dim as c_int,
                                group_size as c_int,
                                eps,
                                per_group_weights,
                                bias.is_some(),
                                stream,
                            )
                        }
                    }
                    (DType::F32, _) => ffi::gdn_gated_rmsnorm_silu_mul_f32(
                        x_ptr as *const f32,
                        z_ptr as *const f32,
                        w_ptr as *const f32,
                        b_ptr as *const f32,
                        out_ptr as *mut f32,
                        rows as c_int,
                        value_dim as c_int,
                        group_size as c_int,
                        eps,
                        per_group_weights,
                        bias.is_some(),
                        stream,
                    ),
                    _ => unreachable!(),
                }
            }
            Ok(out)
        }
        _ => {
            candle_core::bail!(
                "Invalid tensor device {:?} for gated_rmsnorm_silu_mul",
                x.device()
            );
        }
    }
}

/// DeltaNet recurrent update over flattened batch-head (`BH`) dimension.
///
/// Shapes:
/// - `q`, `k`: `[bh, seq, k_dim]`
/// - `v`: `[bh, seq, v_dim]`
/// - `g`, `beta`: `[bh, seq]`
/// - CUDA `state`: `[bh, k_dim, v_dim]` (updated in place)
///
/// Note: this function expects caller-side q/k normalization to already be applied.
#[cfg(feature = "cuda")]
pub fn gated_delta_rule_recurrence(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    match q.device() {
        Device::Cuda(dev) => {
            let (bh, seq_len, k_dim) = q.dims3()?;
            let (bh_k, seq_len_k, k_dim_k) = k.dims3()?;
            let (bh_v, seq_len_v, v_dim) = v.dims3()?;
            let (bh_g, seq_len_g) = g.dims2()?;
            let (bh_b, seq_len_b) = beta.dims2()?;

            let original_shape = state.shape().clone();
            let (bh_s, k_dim_s, v_dim_s) = if original_shape.rank() == 4 {
                let (b, h, k, v) = state.dims4()?;
                (b * h, k, v)
            } else {
                state.dims3()?
            };

            if bh != bh_k
                || bh != bh_v
                || bh != bh_g
                || bh != bh_b
                || bh != bh_s
                || seq_len != seq_len_k
                || seq_len != seq_len_v
                || seq_len != seq_len_g
                || seq_len != seq_len_b
                || k_dim != k_dim_k
                || k_dim != k_dim_s
                || v_dim != v_dim_s
            {
                candle_core::bail!(
                    "gated_delta_rule_recurrence shape mismatch: \
                     q={:?}, k={:?}, v={:?}, g={:?}, beta={:?}, state={:?}",
                    q.shape(),
                    k.shape(),
                    v.shape(),
                    g.shape(),
                    beta.shape(),
                    state.shape(),
                );
            }

            let q_c = ensure_contiguous(q)?;
            let k_c = ensure_contiguous(k)?;
            let v_c = ensure_contiguous(v)?;

            if q_c.dtype() != k_c.dtype() || q_c.dtype() != v_c.dtype() {
                candle_core::bail!(
                    "gated_delta_rule_recurrence dtype mismatch: q={:?} k={:?} v={:?}",
                    q_c.dtype(),
                    k_c.dtype(),
                    v_c.dtype()
                );
            }

            let out_dtype = q_c.dtype();
            let decay_f32 = exp_f32_contiguous(g)?;
            let beta_f32 = ensure_f32_contiguous(beta)?;

            if state.dtype() != DType::F32 {
                candle_core::bail!(
                    "gated_delta_rule_recurrence expects F32 state, got {:?}",
                    state.dtype()
                );
            }
            if !state.is_contiguous() {
                candle_core::bail!("gated_delta_rule_recurrence expects contiguous state");
            }
            let state_ptr = get_cuda_mut_ptr(state)? as *mut f32;

            let out = cuda_full_write_output((bh, seq_len, v_dim), DType::F32, q_c.device())?;

            let q_ptr = get_cuda_const_ptr(&q_c)?;
            let k_ptr = get_cuda_const_ptr(&k_c)?;
            let v_ptr = get_cuda_const_ptr(&v_c)?;
            let g_ptr = get_cuda_const_ptr(&decay_f32)? as *const f32;
            let beta_ptr = get_cuda_const_ptr(&beta_f32)? as *const f32;
            let out_ptr = get_cuda_mut_ptr(&out)? as *mut f32;
            let stream = *dev.cu_stream() as i64;

            unsafe {
                match out_dtype {
                    DType::F32 => ffi::gated_delta_rule_recurrence(
                        q_ptr as *const f32,
                        k_ptr as *const f32,
                        v_ptr as *const f32,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        out_ptr,
                        bh as c_int,
                        seq_len as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        stream,
                    ),
                    DType::F16 => ffi::gated_delta_rule_recurrence_f16(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        out_ptr,
                        bh as c_int,
                        seq_len as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        stream,
                    ),
                    DType::BF16 => ffi::gated_delta_rule_recurrence_bf16(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        out_ptr,
                        bh as c_int,
                        seq_len as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        stream,
                    ),
                    dt => candle_core::bail!(
                        "gated_delta_rule_recurrence unsupported dtype: {:?}",
                        dt
                    ),
                }
            }

            out.to_dtype(out_dtype)
        }
        _ => {
            candle_core::bail!(
                "Invalid tensor device {:?} for gated_delta_rule_recurrence",
                q.device()
            );
        }
    }
}

/// One-step decode recurrence with slot-indexed global state.
#[cfg(feature = "cuda")]
pub fn gated_delta_rule_decode_slots(
    q: &Tensor,    // [batch, heads, k_dim], caller-scaled if needed (e.g. * 1/sqrt(k_dim))
    k: &Tensor,    // [batch, heads, k_dim]
    v: &Tensor,    // [batch, heads, v_dim]
    g: &Tensor,    // [batch, heads]
    beta: &Tensor, // [batch, heads]
    state: &mut Tensor, // CUDA: [max_batch, heads, k_dim, v_dim]
    slots: &Tensor, // [batch] i64
) -> Result<Tensor> {
    match q.device() {
        Device::Cuda(dev) => {
            let q_c = ensure_contiguous(q)?;
            let k_c = ensure_contiguous(k)?;
            let v_c = ensure_contiguous(v)?;
            let decay_c = exp_f32_contiguous(g)?;
            let beta_c = ensure_f32_contiguous(beta)?;

            let (bq, hq, kq) = q.dims3()?;
            let (bk, hk, kk) = k.dims3()?;
            let (bv, hv, v_dim) = v.dims3()?;
            let (bg, hg) = g.dims2()?;
            let (bb, hb) = beta.dims2()?;

            let batch = bq;
            let heads = hv;
            let k_dim = kq;

            if batch != bk
                || batch != bv
                || batch != bg
                || batch != bb
                || heads != hg
                || heads != hb
                || heads != hk
                || heads != hq
                || k_dim != kk
            {
                candle_core::bail!(
                    "gated_delta_rule_decode_slots shape mismatch: q={:?}, k={:?}, v={:?}, g={:?}, beta={:?}",
                    q.shape(),
                    k.shape(),
                    v.shape(),
                    g.shape(),
                    beta.shape()
                );
            }
            if slots.dtype() != DType::I64 || slots.dim(0)? != batch {
                candle_core::bail!(
                    "gated_delta_rule_decode_slots expects slots [batch] I64, got {:?} {:?}",
                    slots.shape(),
                    slots.dtype()
                );
            }

            if q.dtype() != k.dtype() || q.dtype() != v.dtype() {
                candle_core::bail!(
                    "gated_delta_rule_decode_slots dtype mismatch: q={:?} k={:?} v={:?}",
                    q.dtype(),
                    k.dtype(),
                    v.dtype()
                );
            }
            if g.dtype() != DType::F32 || beta.dtype() != DType::F32 {
                candle_core::bail!(
                    "gated_delta_rule_decode_slots expects F32 g/beta, got g={:?} beta={:?}",
                    g.dtype(),
                    beta.dtype()
                );
            }

            let slots_ptr = get_cuda_const_ptr_i64(slots)?;
            let stream = *dev.cu_stream() as i64;
            if q.dtype() == DType::F32 {
                if state.dtype() != DType::F32 {
                    candle_core::bail!(
                        "gated_delta_rule_decode_slots expects F32 state for F32 inputs, got {:?}",
                        state.dtype()
                    );
                }
                let out = Tensor::zeros((batch, heads, v_dim), DType::F32, q.device())?;
                let q_ptr = get_cuda_const_ptr(&q_c)? as *const f32;
                let k_ptr = get_cuda_const_ptr(&k_c)? as *const f32;
                let v_ptr = get_cuda_const_ptr(&v_c)? as *const f32;
                let g_ptr = get_cuda_const_ptr(&decay_c)? as *const f32;
                let beta_ptr = get_cuda_const_ptr(&beta_c)? as *const f32;
                let state_ptr = get_cuda_mut_ptr(state)? as *mut f32;
                let out_ptr = get_cuda_mut_ptr(&out)? as *mut f32;

                unsafe {
                    ffi::gated_delta_rule_decode_slots_f32(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        slots_ptr,
                        out_ptr,
                        batch as c_int,
                        heads as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        stream,
                    )
                }
                Ok(out)
            } else {
                if state.dtype() != DType::F32 {
                    candle_core::bail!(
                        "gated_delta_rule_decode_slots expects F32 recurrent state for {:?} inputs, got {:?}",
                        q.dtype(),
                        state.dtype()
                    );
                }
                if !state.is_contiguous() {
                    candle_core::bail!(
                        "gated_delta_rule_decode_slots expects contiguous recurrent state during CUDA execution"
                    );
                }
                // S3: use native-dtype kernel with FP32 state — no input casts needed
                let out = Tensor::zeros((batch, heads, v_dim), q.dtype(), q.device())?;
                let q_ptr = get_cuda_const_ptr(&q_c)?;
                let k_ptr = get_cuda_const_ptr(&k_c)?;
                let v_ptr = get_cuda_const_ptr(&v_c)?;
                let g_ptr = get_cuda_const_ptr(&decay_c)? as *const f32;
                let beta_ptr = get_cuda_const_ptr(&beta_c)? as *const f32;
                let state_ptr = get_cuda_mut_ptr(state)? as *mut f32;
                let out_ptr = get_cuda_mut_ptr(&out)?;

                match q.dtype() {
                    DType::F16 => unsafe {
                        ffi::gated_delta_rule_decode_slots_f16_state_f32(
                            q_ptr,
                            k_ptr,
                            v_ptr,
                            g_ptr,
                            beta_ptr,
                            state_ptr,
                            slots_ptr,
                            out_ptr as *mut c_void,
                            batch as c_int,
                            heads as c_int,
                            k_dim as c_int,
                            v_dim as c_int,
                            stream,
                        )
                    },
                    DType::BF16 => unsafe {
                        ffi::gated_delta_rule_decode_slots_bf16_state_f32(
                            q_ptr,
                            k_ptr,
                            v_ptr,
                            g_ptr,
                            beta_ptr,
                            state_ptr,
                            slots_ptr,
                            out_ptr as *mut c_void,
                            batch as c_int,
                            heads as c_int,
                            k_dim as c_int,
                            v_dim as c_int,
                            stream,
                        )
                    },
                    dt => candle_core::bail!(
                        "gated_delta_rule_decode_slots unsupported dtype: {:?}",
                        dt
                    ),
                }
                Ok(out)
            }
        }
        _ => {
            candle_core::bail!(
                "Invalid tensor device {:?} for gated_delta_rule_decode_slots",
                q.device()
            );
        }
    }
}

/// Fused L2 normalization over the last dimension.
/// Replaces the multi-op sequence: sumsq → sqrt → clamp → div.
/// input: [rows, dim] → output: [rows, dim] (each row normalized to unit L2 norm)
#[cfg(feature = "cuda")]
pub fn l2_norm_last_dim(input: &Tensor, eps: f64) -> Result<Tensor> {
    match input.device() {
        Device::Cuda(dev) => {
            let input_c = ensure_contiguous(input)?;
            let shape = input_c.shape();
            if shape.rank() < 2 {
                candle_core::bail!(
                    "l2_norm_last_dim expects at least 2D input, got {:?}",
                    shape
                );
            }
            let dim = shape.dims()[shape.rank() - 1];
            let rows = shape.elem_count() / dim;
            let output = cuda_full_write_output(shape, input.dtype(), input.device())?;
            let in_ptr = get_cuda_const_ptr(&input_c)?;
            let out_ptr = get_cuda_mut_ptr(&output)?;
            let stream = *dev.cu_stream() as i64;

            match input.dtype() {
                DType::F32 => unsafe {
                    ffi::l2_norm_last_dim_f32(
                        in_ptr as *const f32,
                        out_ptr as *mut f32,
                        rows as c_int,
                        dim as c_int,
                        eps as f32,
                        stream,
                    )
                },
                DType::F16 => unsafe {
                    ffi::l2_norm_last_dim_f16(
                        in_ptr,
                        out_ptr as *mut c_void,
                        rows as c_int,
                        dim as c_int,
                        eps as f32,
                        stream,
                    )
                },
                DType::BF16 => unsafe {
                    ffi::l2_norm_last_dim_bf16(
                        in_ptr,
                        out_ptr as *mut c_void,
                        rows as c_int,
                        dim as c_int,
                        eps as f32,
                        stream,
                    )
                },
                dt => candle_core::bail!("l2_norm_last_dim: unsupported dtype {:?}", dt),
            }
            Ok(output)
        }
        _ => {
            candle_core::bail!("Invalid tensor device!");
        }
    }
}

/// Batched variable-length recurrence: processes multiple sequences in one CUDA launch.
/// Accepts native dtype inputs (bf16/f16/f32) with FP32 state.
///
/// When k_dim=128, v_dim=128, and max sequence length > 4096, automatically dispatches
/// to the WY32 chunk-based kernel for significantly better throughput.
///
/// Shapes:
/// - `q`, `k`: `[total_tokens, num_heads, k_dim]`
/// - `v`: `[total_tokens, num_heads, v_dim]`
/// - `g`, `beta`: `[total_tokens, num_heads]`
/// - CUDA `state`: `[max_batch, num_heads, k_dim, v_dim]` (FP32, updated in place)
/// - `slots`: `[batch]` i64
/// - `cu_seqlens`: `[batch + 1]` u32
#[cfg(feature = "cuda")]
pub fn gated_delta_rule_recurrence_varlen(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    slots: &Tensor,
    cu_seqlens: &Tensor,
    state_snapshots: Option<&Tensor>,
) -> Result<Tensor> {
    match q.device() {
        Device::Cuda(dev) => {
            let q_c = ensure_contiguous(q)?;
            let k_c = ensure_contiguous(k)?;
            let v_c = ensure_contiguous(v)?;
            let decay_c = exp_f32_contiguous(g)?;
            let beta_c = ensure_f32_contiguous(beta)?;

            let (total_tokens, num_heads, k_dim) = q_c.dims3()?;
            let num_heads_v = v_c.dim(1)?;
            let v_dim = v_c.dim(2)?;
            let batch = slots.dim(0)?;

            if num_heads != num_heads_v {
                candle_core::bail!(
                    "gated_delta_rule_recurrence_varlen: q heads {} != v heads {}",
                    num_heads,
                    num_heads_v
                );
            }

            if state.dtype() != DType::F32 {
                candle_core::bail!(
                    "gated_delta_rule_recurrence_varlen expects FP32 state, got {:?}",
                    state.dtype()
                );
            }
            if cu_seqlens.dtype() != DType::U32 || cu_seqlens.dim(0)? != batch + 1 {
                candle_core::bail!(
                    "gated_delta_rule_recurrence_varlen expects cu_seqlens [batch+1] U32, got {:?} {:?}",
                    cu_seqlens.shape(),
                    cu_seqlens.dtype()
                );
            }

            let out = Tensor::zeros((total_tokens, num_heads, v_dim), q.dtype(), q.device())?;

            let q_ptr = get_cuda_const_ptr(&q_c)?;
            let k_ptr = get_cuda_const_ptr(&k_c)?;
            let v_ptr = get_cuda_const_ptr(&v_c)?;
            let g_ptr = get_cuda_const_ptr(&decay_c)? as *const f32;
            let beta_ptr = get_cuda_const_ptr(&beta_c)? as *const f32;
            let state_ptr = get_cuda_mut_ptr(state)? as *mut f32;
            let slots_ptr = get_cuda_const_ptr_i64(slots)?;
            let cu_ptr = get_cuda_const_ptr_u32(cu_seqlens)?;
            let out_ptr = get_cuda_mut_ptr(&out)?;
            let snapshots_ptr = if let Some(snapshots) = state_snapshots {
                if snapshots.dtype() != DType::F32 {
                    candle_core::bail!(
                        "gated_delta_rule_recurrence_varlen snapshot expects F32, got {:?}",
                        snapshots.dtype()
                    );
                }
                if snapshots.dims() != [total_tokens, num_heads, k_dim, v_dim] {
                    candle_core::bail!(
                        "gated_delta_rule_recurrence_varlen snapshot shape {:?} != expected [{}, {}, {}, {}]",
                        snapshots.shape(),
                        total_tokens,
                        num_heads,
                        k_dim,
                        v_dim
                    );
                }
                get_cuda_mut_ptr(snapshots)? as *mut f32
            } else {
                std::ptr::null_mut()
            };
            let stream = *dev.cu_stream() as i64;

            match q.dtype() {
                DType::F32 => unsafe {
                    ffi::gated_delta_rule_recurrence_varlen_f32(
                        q_ptr as *const f32,
                        k_ptr as *const f32,
                        v_ptr as *const f32,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        slots_ptr,
                        out_ptr as *mut f32,
                        snapshots_ptr,
                        cu_ptr,
                        batch as c_int,
                        num_heads as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        stream,
                    )
                },
                DType::F16 => unsafe {
                    ffi::gated_delta_rule_recurrence_varlen_f16(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        slots_ptr,
                        out_ptr as *mut c_void,
                        snapshots_ptr,
                        cu_ptr,
                        batch as c_int,
                        num_heads as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        stream,
                    )
                },
                DType::BF16 => unsafe {
                    ffi::gated_delta_rule_recurrence_varlen_bf16(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        slots_ptr,
                        out_ptr as *mut c_void,
                        snapshots_ptr,
                        cu_ptr,
                        batch as c_int,
                        num_heads as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        stream,
                    )
                },
                dt => candle_core::bail!(
                    "gated_delta_rule_recurrence_varlen unsupported dtype: {:?}",
                    dt
                ),
            }
            Ok(out)
        }
        _ => {
            candle_core::bail!(
                "Invalid tensor device {:?} for gated_delta_rule_recurrence_varlen",
                q.device()
            );
        }
    }
}

/// Split packed [Q,K,V,Z] and [B,A] projections without changing their bits.
#[cfg(feature = "cuda")]
pub fn try_unpack_projected(
    qkvz: &Tensor,
    ba: &Tensor,
    width: usize,
    z_width: usize,
    heads: usize,
) -> Result<Option<[Tensor; 4]>> {
    let (n, total) = qkvz.dims2()?;
    let dev = qkvz.device();
    if n < 2
        || !dev.is_cuda()
        || !dev.same_device(ba.device())
        || width == 0
        || z_width == 0
        || heads == 0
        || total > 1 << 24
        || heads > 2048
        || width.checked_add(z_width) != Some(total)
        || n.saturating_mul(total.max(2 * heads)) > i32::MAX as usize
        || ba.dims() != [n, 2 * heads]
        || (width | z_width | heads) % 8 != 0
        || [ba, qkvz].iter().any(|x| {
            !x.is_contiguous() || x.dtype() != DType::BF16 || x.layout().start_offset() % 8 != 0
        })
    {
        return Ok(None);
    }
    // All outputs are filled by disjoint vector stores on the current stream.
    unsafe {
        let alloc = |w: usize| Tensor::empty_((n, w), DType::BF16, dev);
        let outputs = [alloc(width)?, alloc(z_width)?, alloc(heads)?, alloc(heads)?];
        let rc = kernels::ffi::gdn_unpack_bf16(
            get_cuda_const_ptr(qkvz)?,
            get_cuda_const_ptr(ba)?,
            get_cuda_mut_ptr(&outputs[0])?,
            get_cuda_mut_ptr(&outputs[1])?,
            get_cuda_mut_ptr(&outputs[2])?,
            get_cuda_mut_ptr(&outputs[3])?,
            n as i32,
            width as i32,
            z_width as i32,
            heads as i32,
            *dev.as_cuda_device()?.cu_stream() as i64,
        );
        if rc != 0 {
            candle_core::bail!("GDN unpack failed: {rc}");
        }
        Ok(Some(outputs))
    }
}

/// Compensated tensor-core scan for a single complete sequence, without rollback snapshots.
/// The caller supplies normalized BF16 Q/K and FP32 log decays.
#[cfg(feature = "cuda")]
pub fn try_chunked_prefill(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    slot: &Tensor,
    scale: f32,
) -> Result<Option<Tensor>> {
    let (n, h, d) = v.dims3()?;
    let kh = q.dim(1)?;
    let capacity = state.dim(0)?;
    let dev = q.device();
    if n < 128
        || n % 16 != 0
        || n > 32768
        || d != 128
        || h == 0
        || h > 256
        || kh == 0
        || h % kh != 0
        || q.dims() != [n, kh, d]
        || k.dims() != q.dims()
        || slot.dims() != [1]
        || slot.dtype() != DType::I64
        || capacity == 0
        || capacity > i32::MAX as usize
        || state.dims() != [capacity, h, d, d]
        || state.dtype() != DType::F32
        || [g, beta]
            .iter()
            .any(|t| t.dtype() != DType::F32 || t.elem_count() != n * h)
        || [q, k, v]
            .iter()
            .any(|t| t.dtype() != DType::BF16 || t.layout().start_offset() % 2 != 0)
        || [q, k, v, g, beta, state, slot]
            .iter()
            .any(|t| !t.is_contiguous() || !dev.same_device(t.device()))
        || !dev.is_cuda()
        || crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 80
    {
        return Ok(None);
    }
    let out = v.zeros_like()?;
    // Each chunk/head prepares two 16x16 matrices and sixteen float4 factors.
    unsafe {
        let scratch = Tensor::empty_((n / 16, h, 576), DType::F32, dev)?;
        let rc = kernels::ffi::gdn_chunk_bf16(
            get_cuda_const_ptr(q)?,
            get_cuda_const_ptr(k)?,
            get_cuda_const_ptr(v)?,
            get_cuda_const_ptr(g)?,
            get_cuda_const_ptr(beta)?,
            get_cuda_mut_ptr(state)?,
            get_cuda_mut_ptr(&out)?,
            get_cuda_mut_ptr(&scratch)?,
            get_cuda_const_ptr_i64(slot)?,
            capacity as i32,
            n as i32,
            h as i32,
            kh as i32,
            scale,
            *dev.as_cuda_device()?.cu_stream() as i64,
        );
        if rc != 0 {
            candle_core::bail!("chunked GDN failed: {rc}");
        }
    }
    Ok(Some(out))
}

/// GQA variant: q/k have num_k_heads, v/g/beta/state/out have num_v_heads.
/// Fuses q_scale multiplication into the kernel to avoid separate allocation.
#[cfg(feature = "cuda")]
pub fn gated_delta_rule_recurrence_varlen_gqa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    slots: &Tensor,
    cu_seqlens: &Tensor,
    q_scale: f32,
    state_snapshots: Option<&Tensor>,
) -> Result<Tensor> {
    match q.device() {
        Device::Cuda(dev) => {
            let q_c = ensure_contiguous(q)?;
            let k_c = ensure_contiguous(k)?;
            let v_c = ensure_contiguous(v)?;
            let g_c = ensure_f32_contiguous(g)?;
            let beta_c = ensure_f32_contiguous(beta)?;

            let (total_tokens, num_k_heads, k_dim) = q_c.dims3()?;
            let num_v_heads = v_c.dim(1)?;
            let v_dim = v_c.dim(2)?;
            let batch = slots.dim(0)?;

            if num_v_heads % num_k_heads != 0 {
                candle_core::bail!(
                    "gated_delta_rule_recurrence_varlen_gqa: num_v_heads {} not divisible by num_k_heads {}",
                    num_v_heads,
                    num_k_heads
                );
            }

            if state.dtype() != DType::F32 {
                candle_core::bail!(
                    "gated_delta_rule_recurrence_varlen_gqa expects FP32 state, got {:?}",
                    state.dtype()
                );
            }

            let out = Tensor::zeros((total_tokens, num_v_heads, v_dim), q.dtype(), q.device())?;

            let q_ptr = get_cuda_const_ptr(&q_c)?;
            let k_ptr = get_cuda_const_ptr(&k_c)?;
            let v_ptr = get_cuda_const_ptr(&v_c)?;
            let g_ptr = get_cuda_const_ptr(&g_c)? as *const f32;
            let beta_ptr = get_cuda_const_ptr(&beta_c)? as *const f32;
            let state_ptr = get_cuda_mut_ptr(state)? as *mut f32;
            let slots_ptr = get_cuda_const_ptr_i64(slots)?;
            let cu_ptr = get_cuda_const_ptr_u32(cu_seqlens)?;
            let out_ptr = get_cuda_mut_ptr(&out)?;
            let snapshots_ptr = if let Some(snapshots) = state_snapshots {
                if snapshots.dtype() != DType::F32 {
                    candle_core::bail!(
                        "gated_delta_rule_recurrence_varlen_gqa snapshot expects F32, got {:?}",
                        snapshots.dtype()
                    );
                }
                if snapshots.dims() != [total_tokens, num_v_heads, k_dim, v_dim] {
                    candle_core::bail!(
                        "gated_delta_rule_recurrence_varlen_gqa snapshot shape {:?} != expected [{}, {}, {}, {}]",
                        snapshots.shape(),
                        total_tokens,
                        num_v_heads,
                        k_dim,
                        v_dim
                    );
                }
                get_cuda_mut_ptr(snapshots)? as *mut f32
            } else {
                std::ptr::null_mut()
            };
            let stream = *dev.cu_stream() as i64;

            match q.dtype() {
                DType::BF16 => unsafe {
                    ffi::gated_delta_rule_recurrence_varlen_gqa_bf16(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        slots_ptr,
                        out_ptr,
                        snapshots_ptr,
                        cu_ptr,
                        batch as c_int,
                        num_v_heads as c_int,
                        num_k_heads as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        q_scale,
                        stream,
                    )
                },
                DType::F16 => unsafe {
                    ffi::gated_delta_rule_recurrence_varlen_gqa_f16(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        slots_ptr,
                        out_ptr,
                        snapshots_ptr,
                        cu_ptr,
                        batch as c_int,
                        num_v_heads as c_int,
                        num_k_heads as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        q_scale,
                        stream,
                    )
                },
                DType::F32 => unsafe {
                    ffi::gated_delta_rule_recurrence_varlen_gqa_f32(
                        q_ptr as *const f32,
                        k_ptr as *const f32,
                        v_ptr as *const f32,
                        g_ptr as *const f32,
                        beta_ptr as *const f32,
                        state_ptr,
                        slots_ptr,
                        out_ptr as *mut f32,
                        snapshots_ptr,
                        cu_ptr,
                        batch as c_int,
                        num_v_heads as c_int,
                        num_k_heads as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        q_scale,
                        stream,
                    )
                },
                dt => candle_core::bail!(
                    "gated_delta_rule_recurrence_varlen_gqa: unsupported dtype {:?}",
                    dt
                ),
            }
            Ok(out)
        }
        _ => {
            candle_core::bail!("Invalid device for gated_delta_rule_recurrence_varlen_gqa");
        }
    }
}

/// FlashInfer SM90 persistent GDN prefill for GQA models.
/// Falls back to the regular recurrence kernel when FlashInfer is unavailable,
/// the GPU is not SM90, or parameters are unsupported (k_dim != v_dim, etc.).
///
/// Returns Ok(Some(output)) on success, Ok(None) when the kernel returned a
/// non-zero status (caller should fall back).
#[cfg(feature = "cuda")]
pub fn gated_delta_rule_prefill_flashinfer_gqa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    slots: &Tensor,
    cu_seqlens: &Tensor,
    q_scale: f32,
) -> Result<Option<Tensor>> {
    match q.device() {
        Device::Cuda(dev) => {
            let q_c = ensure_contiguous(q)?;
            let k_c = ensure_contiguous(k)?;
            let v_c = ensure_contiguous(v)?;
            let g_c = ensure_f32_contiguous(g)?;
            let beta_c = ensure_f32_contiguous(beta)?;

            let (total_tokens, num_k_heads, k_dim) = q_c.dims3()?;
            let num_v_heads = v_c.dim(1)?;
            let v_dim = v_c.dim(2)?;
            let batch = slots.dim(0)?;

            if num_v_heads % num_k_heads != 0 {
                candle_core::bail!(
                    "gated_delta_rule_prefill_flashinfer_gqa: num_v_heads {} not divisible by num_k_heads {}",
                    num_v_heads,
                    num_k_heads
                );
            }

            let out = Tensor::zeros((total_tokens, num_v_heads, v_dim), q.dtype(), q.device())?;

            let q_ptr = get_cuda_const_ptr(&q_c)?;
            let k_ptr = get_cuda_const_ptr(&k_c)?;
            let v_ptr = get_cuda_const_ptr(&v_c)?;
            let g_ptr = get_cuda_const_ptr(&g_c)? as *const f32;
            let beta_ptr = get_cuda_const_ptr(&beta_c)? as *const f32;
            let state_ptr = get_cuda_mut_ptr(state)? as *mut f32;
            let slots_ptr = get_cuda_const_ptr_i64(slots)?;
            let cu_ptr = get_cuda_const_ptr_u32(cu_seqlens)?;
            let out_ptr = get_cuda_mut_ptr(&out)?;
            let stream = *dev.cu_stream() as i64;

            let status = match q.dtype() {
                DType::BF16 => unsafe {
                    ffi::gated_delta_rule_prefill_persistent_varlen_gqa_bf16(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        slots_ptr,
                        out_ptr,
                        cu_ptr,
                        total_tokens as c_int,
                        batch as c_int,
                        num_v_heads as c_int,
                        num_k_heads as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        q_scale,
                        stream,
                    )
                },
                DType::F16 => unsafe {
                    ffi::gated_delta_rule_prefill_persistent_varlen_gqa_f16(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        slots_ptr,
                        out_ptr,
                        cu_ptr,
                        total_tokens as c_int,
                        batch as c_int,
                        num_v_heads as c_int,
                        num_k_heads as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        q_scale,
                        stream,
                    )
                },
                // F32 (GGUF GDN) and other dtypes are not supported by the
                // chunked kernel; report unavailable so the caller falls back
                // to the reference recurrence.
                _ => return Ok(None),
            };

            if status == 0 {
                Ok(Some(out))
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}

/// GQA decode: q/k have num_k_heads, v/g/beta/state/out have num_v_heads.
/// Fuses q_scale multiplication and exp(g) into the kernel.
/// State is FP32.
#[cfg(feature = "cuda")]
pub fn gated_delta_rule_decode_slots_gqa(
    q: &Tensor,         // [batch, num_k_heads, k_dim]
    k: &Tensor,         // [batch, num_k_heads, k_dim]
    v: &Tensor,         // [batch, num_v_heads, v_dim]
    g: &Tensor,         // [batch, num_v_heads] (log-space, NOT exp'd)
    beta: &Tensor,      // [batch, num_v_heads]
    state: &mut Tensor, // [max_batch, num_v_heads, k_dim, v_dim] FP32
    slots: &Tensor,     // [batch] i64
    q_scale: f32,
) -> Result<Tensor> {
    match q.device() {
        Device::Cuda(dev) => {
            let q_c = ensure_contiguous(q)?;
            let k_c = ensure_contiguous(k)?;
            let v_c = ensure_contiguous(v)?;
            let g_c = ensure_f32_contiguous(g)?;
            let beta_c = ensure_f32_contiguous(beta)?;

            let (batch, num_k_heads, k_dim) = q_c.dims3()?;
            let num_v_heads = v_c.dim(1)?;
            let v_dim = v_c.dim(2)?;

            if num_v_heads % num_k_heads != 0 {
                candle_core::bail!(
                    "gated_delta_rule_decode_slots_gqa: num_v_heads {} not divisible by num_k_heads {}",
                    num_v_heads,
                    num_k_heads
                );
            }
            if slots.dtype() != DType::I64 || slots.dim(0)? != batch {
                candle_core::bail!(
                    "gated_delta_rule_decode_slots_gqa expects slots [batch] I64, got {:?} {:?}",
                    slots.shape(),
                    slots.dtype()
                );
            }
            if state.dtype() != DType::F32 {
                candle_core::bail!(
                    "gated_delta_rule_decode_slots_gqa expects FP32 state, got {:?}",
                    state.dtype()
                );
            }
            if !state.is_contiguous() {
                candle_core::bail!("gated_delta_rule_decode_slots_gqa expects contiguous state");
            }

            let out = Tensor::zeros((batch, num_v_heads, v_dim), q.dtype(), q.device())?;

            let q_ptr = get_cuda_const_ptr(&q_c)?;
            let k_ptr = get_cuda_const_ptr(&k_c)?;
            let v_ptr = get_cuda_const_ptr(&v_c)?;
            let g_ptr = get_cuda_const_ptr(&g_c)? as *const f32;
            let beta_ptr = get_cuda_const_ptr(&beta_c)? as *const f32;
            let state_ptr = get_cuda_mut_ptr(state)? as *mut f32;
            let slots_ptr = get_cuda_const_ptr_i64(slots)?;
            let out_ptr = get_cuda_mut_ptr(&out)?;
            let stream = *dev.cu_stream() as i64;

            match q.dtype() {
                DType::BF16 => unsafe {
                    ffi::gated_delta_rule_decode_slots_gqa_bf16(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        slots_ptr,
                        out_ptr,
                        batch as c_int,
                        num_v_heads as c_int,
                        num_k_heads as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        q_scale,
                        stream,
                    )
                },
                DType::F16 => unsafe {
                    ffi::gated_delta_rule_decode_slots_gqa_f16(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        slots_ptr,
                        out_ptr,
                        batch as c_int,
                        num_v_heads as c_int,
                        num_k_heads as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        q_scale,
                        stream,
                    )
                },
                DType::F32 => unsafe {
                    ffi::gated_delta_rule_decode_slots_gqa_f32(
                        q_ptr as *const f32,
                        k_ptr as *const f32,
                        v_ptr as *const f32,
                        g_ptr,
                        beta_ptr,
                        state_ptr,
                        slots_ptr,
                        out_ptr as *mut f32,
                        batch as c_int,
                        num_v_heads as c_int,
                        num_k_heads as c_int,
                        k_dim as c_int,
                        v_dim as c_int,
                        q_scale,
                        stream,
                    )
                },
                dt => candle_core::bail!(
                    "gated_delta_rule_decode_slots_gqa: unsupported dtype {:?}",
                    dt
                ),
            }
            Ok(out)
        }
        _ => {
            candle_core::bail!("Invalid device for gated_delta_rule_decode_slots_gqa");
        }
    }
}

/// GDN decode on a packed convolution output.
///
/// `v_packed` is the packed `[batch, token_stride]` conv output and the value
/// head block starts at `v_offset` with `v_row_stride` elements per batch row.
/// This avoids narrowing/copying v into a compact tensor.  Returns `None` when
/// the layout is unsupported, so callers can
/// fall back to the generic path.
#[cfg(feature = "cuda")]
pub fn gated_delta_rule_decode_slots_gqa_strided_v(
    q: &Tensor,
    k: &Tensor,
    v_packed: &Tensor,
    v_offset: usize,
    v_row_stride: usize,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    slots: &Tensor,
    q_scale: f32,
) -> Result<Option<Tensor>> {
    let Device::Cuda(dev) = q.device() else {
        return Ok(None);
    };
    let q_c = ensure_contiguous(q)?;
    let k_c = ensure_contiguous(k)?;
    let v_c = if v_packed.is_contiguous() {
        v_packed.clone()
    } else {
        v_packed.contiguous()?
    };
    let g_c = ensure_f32_contiguous(g)?;
    let beta_c = ensure_f32_contiguous(beta)?;

    let (batch, num_k_heads, k_dim) = q_c.dims3()?;
    let v_dim = q_c.dim(2)?;
    if v_c.dims().len() != 2 || v_c.dim(0)? != batch {
        return Ok(None);
    }
    if v_row_stride > v_c.dim(1)? || v_offset + 1 > v_row_stride {
        return Ok(None);
    }
    let value_elems = v_row_stride - v_offset;
    if v_dim == 0 || value_elems == 0 || value_elems % v_dim != 0 {
        return Ok(None);
    }
    let num_v_heads = value_elems / v_dim;
    if num_v_heads % num_k_heads != 0 {
        return Ok(None);
    }
    if slots.dtype() != DType::I64 || slots.dim(0)? != batch {
        return Ok(None);
    }
    if state.dtype() != DType::F32 || !state.is_contiguous() {
        return Ok(None);
    }

    let out = Tensor::zeros((batch, num_v_heads, v_dim), q.dtype(), q.device())?;
    let q_ptr = get_cuda_const_ptr(&q_c)?;
    let k_ptr = get_cuda_const_ptr(&k_c)?;
    let v_ptr = get_cuda_const_ptr(&v_c)?;
    let g_ptr = get_cuda_const_ptr(&g_c)? as *const f32;
    let beta_ptr = get_cuda_const_ptr(&beta_c)? as *const f32;
    let state_ptr = get_cuda_mut_ptr(state)? as *mut f32;
    let slots_ptr = get_cuda_const_ptr_i64(slots)?;
    let out_ptr = get_cuda_mut_ptr(&out)?;
    let stream = *dev.cu_stream() as i64;

    let status = unsafe {
        match q.dtype() {
            DType::BF16 => ffi::gated_delta_rule_decode_slots_gqa_strided_bf16(
                q_ptr,
                k_ptr,
                v_ptr,
                g_ptr,
                beta_ptr,
                state_ptr,
                slots_ptr,
                out_ptr,
                batch as c_int,
                num_v_heads as c_int,
                num_k_heads as c_int,
                k_dim as c_int,
                v_dim as c_int,
                q_scale,
                v_offset as i64,
                v_row_stride as i64,
                stream,
            ),
            DType::F16 => ffi::gated_delta_rule_decode_slots_gqa_strided_f16(
                q_ptr,
                k_ptr,
                v_ptr,
                g_ptr,
                beta_ptr,
                state_ptr,
                slots_ptr,
                out_ptr,
                batch as c_int,
                num_v_heads as c_int,
                num_k_heads as c_int,
                k_dim as c_int,
                v_dim as c_int,
                q_scale,
                v_offset as i64,
                v_row_stride as i64,
                stream,
            ),
            DType::F32 => ffi::gated_delta_rule_decode_slots_gqa_strided_f32(
                q_ptr as *const f32,
                k_ptr as *const f32,
                v_ptr as *const f32,
                g_ptr,
                beta_ptr,
                state_ptr,
                slots_ptr,
                out_ptr as *mut f32,
                batch as c_int,
                num_v_heads as c_int,
                num_k_heads as c_int,
                k_dim as c_int,
                v_dim as c_int,
                q_scale,
                v_offset as i64,
                v_row_stride as i64,
                stream,
            ),
            _ => return Ok(None),
        }
    };
    if status == 0 {
        Ok(Some(out))
    } else {
        Ok(None)
    }
}

#[cfg(feature = "metal")]
pub fn gated_delta_rule_decode_slots_gqa_strided_v(
    q: &Tensor,
    k: &Tensor,
    v_packed: &Tensor,
    v_offset: usize,
    v_row_stride: usize,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    slots: &Tensor,
    q_scale: f32,
) -> Result<Option<Tensor>> {
    let candle_core::Device::Metal(device) = q.device() else {
        return Ok(None);
    };
    let q_c = ensure_contiguous(q)?;
    let k_c = ensure_contiguous(k)?;
    let v_c = ensure_contiguous(v_packed)?;
    let g_c = ensure_f32_contiguous(g)?;
    let beta_c = ensure_f32_contiguous(beta)?;
    let slots_c = ensure_contiguous(slots)?;
    let (batch, num_k_heads, k_dim) = q_c.dims3()?;
    if k_c.dims() != q_c.dims()
        || q_c.dtype() != k_c.dtype()
        || v_c.dtype() != q_c.dtype()
        || !matches!(q_c.dtype(), DType::F16 | DType::BF16 | DType::F32)
        || !matches!(k_dim, 64 | 128)
        || v_c.dims().len() != 2
        || v_c.dim(0)? != batch
        || v_row_stride > v_c.dim(1)?
        || v_offset >= v_row_stride
    {
        return Ok(None);
    }
    let v_dim = q_c.dim(2)?;
    let value_elems = v_row_stride - v_offset;
    if v_dim == 0 || value_elems == 0 || value_elems % v_dim != 0 {
        return Ok(None);
    }
    let num_v_heads = value_elems / v_dim;
    if num_k_heads == 0
        || num_v_heads % num_k_heads != 0
        || v_offset + num_v_heads * v_dim > v_row_stride
        || slots_c.dtype() != DType::I64
        || slots_c.dims() != [batch]
        || g_c.dims() != [batch, num_v_heads]
        || beta_c.dims() != [batch, num_v_heads]
        || state.dtype() != DType::F32
        || !state.is_contiguous()
        || state.dims().len() != 4
        || state.dim(1)? != num_v_heads
        || state.dim(2)? != k_dim
        || state.dim(3)? != v_dim
    {
        return Ok(None);
    }

    let output = Tensor::zeros((batch, num_v_heads, v_dim), q.dtype(), q.device())?;
    let q_m = get_metal_slice(&q_c)?;
    let k_m = get_metal_slice(&k_c)?;
    let v_m = get_metal_slice(&v_c)?;
    let g_m = get_metal_slice(&g_c)?;
    let beta_m = get_metal_slice(&beta_c)?;
    let state_m = get_metal_slice(state)?;
    let slots_m = get_metal_slice_with_dtype_size(&slots_c, std::mem::size_of::<i64>())?;
    let out_m = get_metal_slice(&output)?;
    let encoder = device.command_encoder()?;
    metal_kernels::call_gdn_gated_delta_rule_decode_slots_gqa_strided_v(
        device.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        q_c.dtype(),
        q_m.storage.buffer(),
        q_m.offset_in_bytes,
        k_m.storage.buffer(),
        k_m.offset_in_bytes,
        v_m.storage.buffer(),
        v_m.offset_in_bytes,
        g_m.storage.buffer(),
        g_m.offset_in_bytes,
        beta_m.storage.buffer(),
        beta_m.offset_in_bytes,
        state_m.storage.buffer(),
        state_m.offset_in_bytes,
        slots_m.storage.buffer(),
        slots_m.offset_in_bytes,
        out_m.storage.buffer(),
        out_m.offset_in_bytes,
        batch as i32,
        num_v_heads as i32,
        num_k_heads as i32,
        k_dim as i32,
        v_dim as i32,
        q_scale,
        v_offset as i32,
        v_row_stride as i32,
    )
    .map_err(candle_core::Error::wrap)?;
    Ok(Some(output))
}

/// Non-CUDA, non-Metal builds use the caller's generic GDN decode path.
#[cfg(all(not(feature = "cuda"), not(feature = "metal")))]
pub fn gated_delta_rule_decode_slots_gqa_strided_v(
    _q: &Tensor,
    _k: &Tensor,
    _v_packed: &Tensor,
    _v_offset: usize,
    _v_row_stride: usize,
    _g: &Tensor,
    _beta: &Tensor,
    _state: &mut Tensor,
    _slots: &Tensor,
    _q_scale: f32,
) -> Result<Option<Tensor>> {
    Ok(None)
}

/// L2-normalize heads from a strided slice of a packed `[tokens, stride]`
/// tensor into a compact `[tokens, heads, dim]` tensor.
///
/// Returns `None` for unsupported dims/devices so callers can fall back to
/// narrow + contiguous + `l2_norm_last_dim`.
#[cfg(feature = "cuda")]
pub fn l2_norm_range(
    input: &Tensor,
    offset: usize,
    heads: usize,
    token_stride: usize,
    dim: usize,
    eps: f32,
) -> Result<Option<Tensor>> {
    let Device::Cuda(dev) = input.device() else {
        return Ok(None);
    };
    let input_c = if input.is_contiguous() {
        input.clone()
    } else {
        input.contiguous()?
    };
    if input_c.dims().len() != 2 || heads == 0 || dim == 0 || dim > 256 {
        return Ok(None);
    }
    let tokens = input_c.dim(0)?;
    if token_stride > input_c.dim(1)? || offset + heads * dim > token_stride {
        return Ok(None);
    }
    let out = Tensor::zeros((tokens, heads, dim), input.dtype(), input.device())?;
    let in_ptr = get_cuda_const_ptr(&input_c)?;
    let out_ptr = get_cuda_mut_ptr(&out)?;
    let stream = *dev.cu_stream() as i64;
    let status = unsafe {
        match input.dtype() {
            DType::BF16 => ffi::l2_norm_range_bf16(
                in_ptr,
                out_ptr,
                tokens as c_int,
                heads as c_int,
                token_stride as c_int,
                offset as c_int,
                dim as c_int,
                eps,
                stream,
            ),
            DType::F16 => ffi::l2_norm_range_f16(
                in_ptr,
                out_ptr,
                tokens as c_int,
                heads as c_int,
                token_stride as c_int,
                offset as c_int,
                dim as c_int,
                eps,
                stream,
            ),
            DType::F32 => ffi::l2_norm_range_f32(
                in_ptr as *const f32,
                out_ptr as *mut f32,
                tokens as c_int,
                heads as c_int,
                token_stride as c_int,
                offset as c_int,
                dim as c_int,
                eps,
                stream,
            ),
            _ => return Ok(None),
        }
    };
    if status == 0 {
        Ok(Some(out))
    } else {
        Ok(None)
    }
}

#[cfg(feature = "metal")]
pub fn l2_norm_range(
    input: &Tensor,
    offset: usize,
    heads: usize,
    token_stride: usize,
    dim: usize,
    eps: f32,
) -> Result<Option<Tensor>> {
    if !matches!(input.device(), candle_core::Device::Metal(_)) {
        return Ok(None);
    }
    let input_c = ensure_contiguous(input)?;
    if input_c.dims().len() != 2
        || heads == 0
        || dim == 0
        || dim > 256
        || token_stride > input_c.dim(1)?
        || offset
            .checked_add(heads.saturating_mul(dim))
            .map_or(true, |end| end > token_stride)
        || !matches!(input_c.dtype(), DType::F16 | DType::BF16 | DType::F32)
    {
        return Ok(None);
    }
    let tokens = input_c.dim(0)?;
    let output = unsafe { Tensor::empty_((tokens, heads, dim), input.dtype(), input.device())? };
    let input_m = get_metal_slice(&input_c)?;
    let output_m = get_metal_slice(&output)?;
    let device = match input_c.device() {
        candle_core::Device::Metal(device) => device,
        _ => return Ok(None),
    };
    let encoder = device.command_encoder()?;
    metal_kernels::call_gdn_l2_norm_range(
        device.device(),
        encoder.as_ref(),
        metal_kernels::Kernels::default(),
        input_c.dtype(),
        input_m.storage.buffer(),
        input_m.offset_in_bytes,
        output_m.storage.buffer(),
        output_m.offset_in_bytes,
        tokens as i32,
        heads as i32,
        token_stride as i32,
        offset as i32,
        dim as i32,
        eps,
    )
    .map_err(candle_core::Error::wrap)?;
    Ok(Some(output))
}

/// Non-CUDA, non-Metal builds use narrow + contiguous + `l2_norm_last_dim`.
#[cfg(all(not(feature = "cuda"), not(feature = "metal")))]
pub fn l2_norm_range(
    _input: &Tensor,
    _offset: usize,
    _heads: usize,
    _token_stride: usize,
    _dim: usize,
    _eps: f32,
) -> Result<Option<Tensor>> {
    Ok(None)
}

#[cfg(all(test, any(feature = "cuda", feature = "metal")))]
#[test]
fn varlen_gqa_preserves_state_across_partial_tiles() -> candle_core::Result<()> {
    use candle_core::{DType, Device, Tensor};
    #[cfg(feature = "cuda")]
    let dev = Device::new_cuda(0)?;
    #[cfg(feature = "metal")]
    let dev = Device::new_metal(0)?;
    // With one-hot Q/K and beta=1/2, this recurrence halves the distance
    // to one at every step. The two sequences share no state.
    let mut data = vec![0f32; 14 * 128];
    for row in data.chunks_mut(128) {
        row[0] = 1.;
    }
    let q = Tensor::from_vec(data, (14, 1, 128), &dev)?;
    let v = Tensor::ones((14, 2, 13), DType::F32, &dev)?;
    let g = Tensor::zeros((14, 2), DType::F32, &dev)?;
    let beta = Tensor::full(0.5f32, (14, 2), &dev)?;
    let mut state = Tensor::zeros((2, 2, 128, 13), DType::F32, &dev)?;
    let snapshots = Tensor::zeros((14, 2, 128, 13), DType::F32, &dev)?;
    let slots = Tensor::new(&[1i64, 0], &dev)?;
    let cu = Tensor::new(&[0u32, 11, 14], &dev)?;
    let out = gated_delta_rule_recurrence_varlen_gqa(
        &q,
        &q,
        &v,
        &g,
        &beta,
        &mut state,
        &slots,
        &cu,
        1.,
        Some(&snapshots),
    )?;
    let expected = |step| 1f32 - 0.5f32.powi(step);
    for (i, row) in out.flatten_all()?.to_vec1::<f32>()?.chunks(26).enumerate() {
        let step = if i < 11 { i + 1 } else { i - 10 };
        assert!(row.iter().all(|&v| v == expected(step as i32)));
    }
    for (slot, last, steps) in [(1, 10, 11), (0, 13, 3)] {
        let final_state = state.get(slot)?;
        assert_eq!(final_state.max_all()?.to_scalar::<f32>()?, expected(steps));
        let diff = (final_state - snapshots.get(last)?)?;
        assert_eq!(diff.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
    }
    Ok(())
}

/// Split the convolution output and normalize Q and K in a single pass.
#[cfg(feature = "cuda")]
pub fn try_split_norm(
    x: &Tensor,
    key_heads: usize,
    value_heads: usize,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    let (n, width) = x.dims2()?;
    let heads = key_heads.saturating_mul(2).saturating_add(value_heads);
    if !x.device().is_cuda()
        || x.dtype() != DType::BF16
        || !x.is_contiguous()
        || key_heads == 0
        || value_heads == 0
        || n == 0
        || width != heads.saturating_mul(128)
        || x.elem_count() > i32::MAX as usize
    {
        return Ok(None);
    }
    let dev = x.device();
    let q = cuda_full_write_output((n, key_heads, 128), x.dtype(), dev)?;
    let k = cuda_full_write_output((n, key_heads, 128), x.dtype(), dev)?;
    let v = cuda_full_write_output((n, value_heads, 128), x.dtype(), dev)?;
    let rc = unsafe {
        ffi::gdn_split_norm_bf16(
            get_cuda_const_ptr(x)?,
            get_cuda_mut_ptr(&q)?,
            get_cuda_mut_ptr(&k)?,
            get_cuda_mut_ptr(&v)?,
            (n * heads) as i32,
            key_heads as i32,
            heads as i32,
            *dev.as_cuda_device()?.cu_stream() as i64,
        )
    };
    if rc != 0 {
        candle_core::bail!("GDN normalization failed: {rc}");
    }
    Ok(Some((q, k, v)))
}

#[cfg(all(test, any(feature = "cuda", feature = "metal")))]
#[test]
fn split_norm_matches_contiguous_heads() -> Result<()> {
    #[cfg(feature = "cuda")]
    let dev = Device::new_cuda(0)?;
    #[cfg(feature = "metal")]
    let dev = candle_core::Device::new_metal(0)?;
    for (n, dtype) in [
        (3, DType::BF16),
        (8, DType::BF16),
        (129, DType::BF16),
        #[cfg(feature = "metal")]
        (8, DType::F32),
        #[cfg(feature = "metal")]
        (1, DType::F16),
    ] {
        let x = Tensor::randn(0f32, 0.1, (n + 1, 8192), &dev)?
            .to_dtype(dtype)?
            .narrow(0, 1, n)?;
        let (q, k, v) = try_split_norm(&x, 16, 32)?.unwrap();
        let norm =
            |offset| l2_norm_last_dim(&x.narrow(1, offset, 2048)?.reshape((n, 16, 128))?, 1e-6);
        for (out, expected) in [
            (q, norm(0)?),
            (k, norm(2048)?),
            (v, x.narrow(1, 4096, 4096)?.reshape((n, 32, 128))?),
        ] {
            let diff = (out - expected)?
                .to_dtype(DType::F32)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert_eq!(diff, 0.);
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn compensated_scan_matches_serial_gqa_and_slot_state() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    if crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 80 {
        return Ok(());
    }
    let n = 1024;
    let rand = |shape| Tensor::rand(-1f32, 1., shape, &dev)?.to_dtype(DType::BF16);
    let q = l2_norm_last_dim(&rand((n, 2, 128))?, 1e-6)?;
    let k = l2_norm_last_dim(&rand((n, 2, 128))?, 1e-6)?;
    let v = rand((n, 4, 128))?;
    let slot = Tensor::new(&[1i64], &dev)?;
    let cu = Tensor::new(&[0u32, n as u32], &dev)?;
    let beta = Tensor::rand(0f32, 1., (n, 4), &dev)?;
    for decay in [0f32, 0.02, 2.] {
        let g = Tensor::full(-decay, (n, 4), &dev)?.contiguous()?;
        let mut state = Tensor::rand(-0.1f32, 0.1, (2, 4, 128, 128), &dev)?;
        let mut expected = state.copy()?;
        let serial = gated_delta_rule_recurrence_varlen_gqa(
            &q,
            &k,
            &v,
            &g,
            &beta,
            &mut expected,
            &slot,
            &cu,
            0.08838835,
            None,
        )?;
        let actual =
            try_chunked_prefill(&q, &k, &v, &g, &beta, &mut state, &slot, 0.08838835)?.unwrap();
        let err = (actual.to_dtype(DType::F32)? - serial.to_dtype(DType::F32)?)?.abs()?;
        let peak = err.max_all()?.to_scalar::<f32>()?;
        let mean = err.mean_all()?.to_scalar::<f32>()?;
        let drift = (expected - state)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            peak <= 0.002 && mean < 2e-6 && drift < 1e-4,
            "decay {decay}, peak {peak}, mean {mean}, state {drift}"
        );
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn unpack_projected_matches_strided_slices() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    for n in [2, 7, 128] {
        let random = |width| {
            Tensor::randn(0f32, 0.2, (n + 1, width), &dev)?
                .to_dtype(DType::BF16)?
                .narrow(0, 1, n)
        };
        let qkvz = random(12288)?;
        let ba = random(64)?;
        let [qkv, z, b, a] = try_unpack_projected(&qkvz, &ba, 8192, 4096, 32)?.unwrap();
        for (actual, expected) in [
            (qkv, qkvz.narrow(1, 0, 8192)?),
            (z, qkvz.narrow(1, 8192, 4096)?),
            (b, ba.narrow(1, 0, 32)?),
            (a, ba.narrow(1, 32, 32)?),
        ] {
            assert_eq!(
                (actual - expected)?
                    .to_dtype(DType::F32)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?,
                0.
            );
        }
    }
    Ok(())
}

/// Packed Qwen4 GDN QKVZ weights. The tile layout replaces the source
/// Q8_0 matrix, retaining every quant and scale without a resident BF16 copy.
#[cfg(feature = "cuda")]
pub struct Q8Qkvz(Tensor);

#[cfg(feature = "cuda")]
impl Q8Qkvz {
    pub fn new(weight: &candle_core::quantized::QTensor) -> Result<Self> {
        let dev = weight.device();
        if weight.dtype() != candle_core::quantized::GgmlDType::Q8_0
            || weight.shape().dims() != [12288, 2048]
            || crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 80
        {
            candle_core::bail!("packed QKVZ requires [12288,2048] Q8_0 on SM80+");
        }
        let tiles = cuda_full_write_output(12288 * 64 * 34, DType::U8, &dev)?;
        let rc = unsafe {
            ffi::gdn_q8_pack(
                weight.device_ptr()?.cast(),
                crate::qwen4::get_cuda_ptr_mut(&tiles)?,
                *dev.as_cuda_device()?.cu_stream() as i64,
            )
        };
        if rc != 0 {
            candle_core::bail!("GDN Q8_0 pack failed: {rc}");
        }
        Ok(Self(tiles))
    }

    fn expand(&self) -> Result<Tensor> {
        let dev = self.0.device();
        let w = cuda_full_write_output((12288, 2048), DType::BF16, dev)?;
        let rc = unsafe {
            ffi::gdn_q8_expand(
                crate::qwen4::get_cuda_ptr(&self.0)?,
                get_cuda_mut_ptr(&w)?,
                *dev.as_cuda_device()?.cu_stream() as i64,
            )
        };
        if rc != 0 {
            candle_core::bail!("GDN Q8_0 expansion failed: {rc}");
        }
        Ok(w)
    }

    pub fn forward(&self, x: &Tensor, ba: &Tensor) -> Result<[Tensor; 4]> {
        let dev = self.0.device();
        let (rows, k) = x.dims2()?;
        if k != 2048
            || ba.dims() != [64, 2048]
            || [x, ba]
                .iter()
                .any(|t| !dev.same_device(t.device()) || t.dtype() != DType::BF16)
        {
            candle_core::bail!(
                "GDN Q8_0 requires BF16 [tokens,2048] and [64,2048] on the weight device"
            );
        }
        if !(1..=8).contains(&rows)
            || [x, ba]
                .iter()
                .any(|t| !t.is_contiguous() || t.layout().start_offset() % 4 != 0)
        {
            let qkvz = x.matmul(&self.expand()?.t()?)?;
            let ba = x.matmul(&ba.t()?)?;
            if let Some(outputs) = try_unpack_projected(&qkvz, &ba, 8192, 4096, 32)? {
                return Ok(outputs);
            }
            return Ok([
                qkvz.narrow(1, 0, 8192)?.contiguous()?,
                qkvz.narrow(1, 8192, 4096)?.contiguous()?,
                ba.narrow(1, 0, 32)?.contiguous()?,
                ba.narrow(1, 32, 32)?.contiguous()?,
            ]);
        }
        let alloc = |w: usize| cuda_full_write_output((rows, w), DType::BF16, dev);
        let y = [alloc(8192)?, alloc(4096)?, alloc(32)?, alloc(32)?];
        let rc = unsafe {
            ffi::gdn_q8_project(
                get_cuda_const_ptr(x)?,
                crate::qwen4::get_cuda_ptr(&self.0)?,
                get_cuda_const_ptr(ba)?,
                get_cuda_mut_ptr(&y[0])?,
                get_cuda_mut_ptr(&y[1])?,
                get_cuda_mut_ptr(&y[2])?,
                get_cuda_mut_ptr(&y[3])?,
                rows as i32,
                *dev.as_cuda_device()?.cu_stream() as i64,
            )
        };
        if rc != 0 {
            candle_core::bail!("GDN Q8_0 projection failed: {rc}");
        }
        Ok(y)
    }
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn q8_qkvz_preserves_weights_and_bf16_projection() -> Result<()> {
    use candle_core::quantized::{GgmlDType, QTensor};
    let dev = Device::new_cuda(0)?;
    let w = Tensor::randn(0f32, 0.05, (12288, 2048), &dev)?;
    let w = QTensor::quantize_on_device(&w, GgmlDType::Q8_0, &dev)?;
    let packed = Q8Qkvz::new(&w)?;
    let dense = w.dequantize(&dev)?.to_dtype(DType::BF16)?;
    let restore = |offset| {
        dense
            .narrow(0, offset, 4096)?
            .reshape((2, 16, 128, 2048))?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((4096, 2048))
    };
    let expected = Tensor::cat(
        &[dense.narrow(0, 0, 4096)?, restore(4096)?, restore(8192)?],
        0,
    )?;
    assert_eq!(
        (packed.expand()? - &expected)?
            .to_dtype(DType::F32)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?,
        0.
    );
    for n in [1, 2, 3, 4, 5, 6, 7, 8, 11] {
        let x = Tensor::randn(0f32, 0.5, (n, 2048), &dev)?.to_dtype(DType::BF16)?;
        let ba = Tensor::randn(0f32, 0.05, (64, 2048), &dev)?.to_dtype(DType::BF16)?;
        let [qkv, z, b, a] = packed.forward(&x, &ba)?;
        let y = Tensor::cat(&[qkv, z], 1)?;
        let ba_diff = (Tensor::cat(&[b, a], 1)?.to_dtype(DType::F32)?
            - x.matmul(&ba.t()?)?.to_dtype(DType::F32)?)?
        .abs()?;
        assert!(ba_diff.max_all()?.to_scalar::<f32>()? <= 0.03125);
        let reference = x.matmul(&expected.t()?)?;
        let diff = (y.to_dtype(DType::F32)? - reference.to_dtype(DType::F32)?)?.abs()?;
        let max = diff.max_all()?.to_scalar::<f32>()?;
        let mean = diff.mean_all()?.to_scalar::<f32>()?;
        assert!(
            max <= 0.03125 && mean < 1e-5,
            "rows {n} max {max} mean {mean}"
        );
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn tiled_prefill_conv_matches_snapshot_path() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let x = Tensor::randn(0f32, 1., (512, 8192), &dev)?.to_dtype(DType::BF16)?;
    let w = Tensor::randn(0f32, 1., (8192, 1, 4), &dev)?.to_dtype(DType::BF16)?;
    let cu = Tensor::new(&[0u32, 512], &dev)?;
    let mut s = Tensor::randn(0f32, 1., (1, 8192, 3), &dev)?;
    let mut r = s.copy()?;
    let snapshots = Tensor::zeros((512, 8192, 3), DType::BF16, &dev)?;
    let actual = causal_conv1d_fwd(&x, &w, None, &mut s, None, Some(&cu), true)?;
    let reference = causal_conv1d_fwd(&x, &w, None, &mut r, Some(&snapshots), Some(&cu), true)?;
    for (a, b) in [(actual, reference), (s, r)] {
        assert_eq!(
            (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?,
            0.
        );
    }
    Ok(())
}

/// Gather the selected convolution and recurrent snapshots into a single
/// launch. Return false before touching the cache for other model layouts.
#[cfg(feature = "cuda")]
pub fn try_restore_rows(
    cache: &mut crate::mamba_cache::MambaCache,
    layers: &[(usize, &Tensor, &Tensor)],
    slot: usize,
    index: usize,
) -> Result<bool> {
    if cache.num_gdn_layers() != layers.len() || !(1..=64).contains(&layers.len()) {
        return Ok(false);
    }
    let dev = layers[0].1.device();
    if !dev.is_cuda() {
        return Ok(false);
    }
    let mut ptrs = Vec::with_capacity(layers.len() * 4);
    for (i, &(layer, conv, rec)) in layers.iter().enumerate() {
        if layer != i {
            return Ok(false);
        }
        let dst = cache.conv_state(layer);
        let state = cache.recurrent_state(layer);
        for (t, row, width, dtype) in [
            (conv, index, 24576, DType::BF16),
            (rec, index, 524288, DType::F32),
            (dst, slot, 24576, DType::F32),
            (state, slot, 524288, DType::F32),
        ] {
            let n = t.dim(0)?;
            if row >= n
                || t.elem_count() / n != width
                || t.dtype() != dtype
                || !t.is_contiguous()
                || !dev.same_device(t.device())
            {
                return Ok(false);
            }
            let base = crate::qwen4::get_cuda_ptr(t)?;
            if (base as usize) % 16 != 0 {
                return Ok(false);
            }
            ptrs.push(base.wrapping_byte_add(row * width * dtype.size_in_bytes()));
        }
    }
    let status = unsafe {
        crate::kernels::ffi::gdn_restore_rows(
            ptrs.as_ptr(),
            layers.len() as i32,
            crate::qwen4::get_cuda_stream(dev)?,
        )
    };
    if status != 0 {
        candle_core::bail!("GDN rollback launch failed: {status}");
    }
    Ok(true)
}

#[cfg(all(feature = "cuda", test))]
#[test]
fn restore_only_selected_slot_and_snapshot() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let mut cache = crate::mamba_cache::MambaCache::new(
        2,
        2,
        8192,
        4,
        32,
        128,
        128,
        DType::F32,
        DType::F32,
        &dev,
    )?;
    let conv = Tensor::randn(0f32, 1., (4, 8192, 3), &dev)?.to_dtype(DType::BF16)?;
    let rec = Tensor::randn(0f32, 1., (4, 32, 128, 128), &dev)?;
    let layers = [(0, &conv, &rec), (1, &conv, &rec)];
    assert!(!try_restore_rows(&mut cache, &layers, 1, 4)?);
    for row in [2, 0, 3] {
        assert!(try_restore_rows(&mut cache, &layers, 1, row)?);
        for i in 0..2 {
            for (dst, src) in [
                (cache.conv_state(i), &conv),
                (cache.recurrent_state(i), &rec),
            ] {
                assert_eq!(dst.get(0)?.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
                assert_eq!(
                    (dst.get(1)? - src.get(row)?.to_dtype(DType::F32)?)?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?,
                    0.
                );
            }
        }
    }
    Ok(())
}

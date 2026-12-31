//! Qwen4-Exp kernels: Gated Residual (Hyper-Connection) and QSA indexer.

#[cfg(feature = "metal")]
pub(crate) mod metal;
#[cfg(feature = "metal")]
pub use self::metal::{
    hc_write, ple_conv_update_slots, qsa_metal_workspace, qsa_paged_groups_metal, qsa_prepare_packed,
    qsa_sparse_attention,
};

#[cfg(feature = "cuda")]
use candle_core::{DType, Device};
use candle_core::{Result, Tensor};

#[cfg(feature = "cuda")]
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
#[cfg(feature = "cuda")]
use candle_core::Storage;

#[cfg(feature = "cuda")]
fn get_cuda_ptr(t: &Tensor) -> Result<*const std::ffi::c_void> {
    let (s, l) = t.storage_and_layout();
    match (&*s, t.dtype()) {
        (Storage::Cuda(c), DType::BF16) => Ok(*c
            .as_cuda_slice::<half::bf16>()?
            .slice(l.start_offset()..)
            .device_ptr() as *const std::ffi::c_void),
        (Storage::Cuda(c), DType::F16) => Ok(*c
            .as_cuda_slice::<half::f16>()?
            .slice(l.start_offset()..)
            .device_ptr() as *const std::ffi::c_void),
        (Storage::Cuda(c), DType::F32) => Ok(*c
            .as_cuda_slice::<f32>()?
            .slice(l.start_offset()..)
            .device_ptr() as *const std::ffi::c_void),
        (Storage::Cuda(c), DType::U8) => Ok(*c
            .as_cuda_slice::<u8>()?
            .slice(l.start_offset()..)
            .device_ptr() as *const std::ffi::c_void),
        (Storage::Cuda(c), DType::U32) => Ok(*c
            .as_cuda_slice::<u32>()?
            .slice(l.start_offset()..)
            .device_ptr() as *const std::ffi::c_void),
        _ => candle_core::bail!(
            "qwen4 get_cuda_ptr: unsupported dtype {:?} on {:?}",
            t.dtype(),
            t.device()
        ),
    }
}

#[cfg(feature = "cuda")]
fn get_cuda_i64_ptr(t: &Tensor) -> Result<*const i64> {
    let (s, l) = t.storage_and_layout();
    match (&*s, t.dtype()) {
        (Storage::Cuda(c), DType::I64) => Ok(*c
            .as_cuda_slice::<i64>()?
            .slice(l.start_offset()..)
            .device_ptr() as *const i64),
        _ => candle_core::bail!(
            "qwen4 expected a CUDA I64 tensor, got {:?} on {:?}",
            t.dtype(),
            t.device()
        ),
    }
}

/// Kernel dtype selector: 0 = BF16, 1 = F16, 2 = F32 (matches the extern "C" ABI).
#[cfg(feature = "cuda")]
fn dtype_code(dtype: DType) -> Result<i32> {
    match dtype {
        DType::BF16 => Ok(0),
        DType::F16 => Ok(1),
        DType::F32 => Ok(2),
        other => candle_core::bail!("qwen4 kernels: unsupported dtype {other:?}"),
    }
}

/// All kernel data operands must share one dtype (weights + activations).
#[cfg(feature = "cuda")]
fn check_same_dtype(op: &str, dtype: DType, tensors: &[&Tensor]) -> Result<()> {
    for t in tensors {
        if t.dtype() != dtype {
            candle_core::bail!(
                "qwen4 {op}: dtype mismatch, expected {dtype:?}, got {:?}",
                t.dtype()
            );
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn get_cuda_ptr_mut(t: &Tensor) -> Result<*mut std::ffi::c_void> {
    Ok(get_cuda_ptr(t)? as *mut std::ffi::c_void)
}

#[cfg(feature = "cuda")]
fn get_cuda_stream(device: &Device) -> Result<i64> {
    match device {
        Device::Cuda(dev) => Ok(*dev.cu_stream() as i64),
        _ => candle_core::bail!("qwen4 kernels require CUDA device"),
    }
}

/// Hyper-Connection read (Gated Residual pre-block).
#[cfg(feature = "cuda")]
pub fn hc_read(
    hyper_input: &Tensor,
    hc_norm_weight: &Tensor,
    mix_down_weight: &Tensor,
    mix_up_weight: &Tensor,
    inject_weight: Option<&Tensor>,
    hc: usize,
    hidden: usize,
    lowrank: usize,
    eps: f32,
) -> Result<(Tensor, Option<Tensor>, Tensor)> {
    let (seq_len, hc_hidden) = hyper_input.dims2()?;
    if hc_hidden != hc * hidden {
        candle_core::bail!(
            "hc_read: expected last dim {}, got {}",
            hc * hidden,
            hc_hidden
        );
    }
    let device = hyper_input.device();
    let dtype = hyper_input.dtype();
    check_same_dtype(
        "hc_read",
        dtype,
        &[hc_norm_weight, mix_down_weight, mix_up_weight],
    )?;
    if let Some(iw) = inject_weight {
        check_same_dtype("hc_read", dtype, &[iw])?;
    }
    let dcode = dtype_code(dtype)?;
    let mixed = Tensor::zeros((seq_len, hidden), dtype, device)?;
    let normed_scratch = Tensor::zeros((seq_len, hc_hidden), dtype, device)?;
    let inject = if inject_weight.is_some() {
        Some(Tensor::zeros((seq_len, hc), dtype, device)?)
    } else {
        None
    };
    let stream = get_cuda_stream(device)?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_hc_read(
            get_cuda_ptr(hyper_input)?,
            get_cuda_ptr(hc_norm_weight)?,
            get_cuda_ptr(mix_down_weight)?,
            get_cuda_ptr(mix_up_weight)?,
            inject_weight
                .map(get_cuda_ptr)
                .transpose()?
                .unwrap_or(std::ptr::null()),
            get_cuda_ptr_mut(&mixed)?,
            inject
                .as_ref()
                .map(get_cuda_ptr_mut)
                .transpose()?
                .unwrap_or(std::ptr::null_mut()),
            get_cuda_ptr_mut(&normed_scratch)?,
            seq_len as i32,
            hc as i32,
            hidden as i32,
            lowrank as i32,
            eps,
            dcode,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4_hc_read CUDA error: {}", ret);
    }
    Ok((mixed, inject, normed_scratch))
}

/// Grouped RMSNorm and gated residual read. The two dense projections use
/// cuBLAS so even single-token decode can distribute their rows across SMs.
/// Optional injection rows follow the low-rank rows of the down projection.
#[cfg(feature = "cuda")]
pub fn hc_read_grouped(
    input: &Tensor,
    norm_weight: &Tensor,
    packed_down: &Tensor,
    up: &Tensor,
    hc: usize,
    eps: f32,
) -> Result<(Tensor, Option<Tensor>)> {
    use crate::kernels::ffi;
    let (tokens, width) = input.dims2()?;
    let (up_rows, rank) = up.dims2()?;
    let (down_rows, down_cols) = packed_down.dims2()?;
    let dtype = input.dtype();
    let device = input.device();
    if hc == 0
        || width == 0
        || width % hc != 0
        || rank == 0
        || up_rows != width
        || down_cols != width
        || (down_rows != rank && down_rows != rank + hc)
        || norm_weight.dims() != [width]
        || !matches!(dtype, DType::F16 | DType::BF16)
        || tokens == 0
        || tokens.saturating_mul(width.max(down_rows)) > i32::MAX as usize
    {
        candle_core::bail!("invalid Qwen4 grouped hyper-connection dimensions or dtype");
    }
    check_same_dtype("hc_read_grouped", dtype, &[norm_weight, packed_down, up])?;
    for t in [input, norm_weight, packed_down, up] {
        if !device.same_device(t.device()) || !t.is_contiguous() {
            candle_core::bail!("hc_read_grouped requires contiguous inputs on one device");
        }
    }
    let code = dtype_code(dtype)?;
    let stream = get_cuda_stream(device)?;
    let hidden = width / hc;
    // Each checked launch writes its full output on this stream before
    // it is consumed. Avoid recording redundant memset nodes in the graph.
    let normed = unsafe { Tensor::empty_((tokens, width), dtype, device) }?;
    let check = |rc: i32| -> Result<()> {
        if rc != 0 {
            candle_core::bail!("Qwen4 grouped hyper-connection CUDA error: {rc}");
        }
        Ok(())
    };
    unsafe {
        check(ffi::qwen4_hc_group_norm(
            get_cuda_ptr(input)?,
            get_cuda_ptr(norm_weight)?,
            get_cuda_ptr_mut(&normed)?,
            tokens as i32,
            hc as i32,
            hidden as i32,
            eps,
            code,
            stream,
        ))?;
    }
    let down = unsafe { Tensor::empty_((tokens, rank), dtype, device) }?;
    let inject = (down_rows != rank)
        .then(|| unsafe { Tensor::empty_((tokens, hc), dtype, device) })
        .transpose()?;
    let mixed = unsafe { Tensor::empty_((tokens, hidden), dtype, device) }?;
    let inject_ptr = inject
        .as_ref()
        .map(get_cuda_ptr_mut)
        .transpose()?
        .unwrap_or(std::ptr::null_mut());
    if (tokens, hc, hidden, rank) == (1, 4, 2048, 256)
        && dtype == DType::BF16
        && packed_down.layout().start_offset() % 8 == 0
        && up.layout().start_offset() % 8 == 0
    {
        unsafe {
            check(ffi::qwen4_hc_decode(
                get_cuda_ptr(&normed)?,
                get_cuda_ptr(packed_down)?,
                get_cuda_ptr(up)?,
                get_cuda_ptr_mut(&down)?,
                inject_ptr,
                get_cuda_ptr_mut(&mixed)?,
                stream,
            ))?;
        }
        return Ok((mixed, inject));
    }
    let packed = normed.matmul(&packed_down.t()?)?;
    unsafe {
        check(ffi::qwen4_hc_activate(
            get_cuda_ptr(&packed)?,
            get_cuda_ptr_mut(&down)?,
            inject_ptr,
            tokens as i32,
            hc as i32,
            rank as i32,
            code,
            stream,
        ))?;
    }
    let logits = down.matmul(&up.t()?)?;
    unsafe {
        check(ffi::qwen4_hc_mix(
            get_cuda_ptr(&normed)?,
            get_cuda_ptr(&logits)?,
            get_cuda_ptr_mut(&mixed)?,
            tokens as i32,
            hc as i32,
            hidden as i32,
            code,
            stream,
        ))?;
    }
    Ok((mixed, inject))
}

/// Hyper-Connection write (Gated Residual post-block).
#[cfg(feature = "cuda")]
pub fn hc_write(
    hyper_input: &Tensor,
    block_out: &Tensor,
    inject_weights: &Tensor,
    hc: usize,
    hidden: usize,
) -> Result<Tensor> {
    let (seq_len, hc_hidden) = hyper_input.dims2()?;
    if hc_hidden != hc * hidden {
        candle_core::bail!(
            "hc_write: expected last dim {}, got {}",
            hc * hidden,
            hc_hidden
        );
    }
    let out = Tensor::zeros(
        (seq_len, hc_hidden),
        hyper_input.dtype(),
        hyper_input.device(),
    )?;
    check_same_dtype(
        "hc_write",
        hyper_input.dtype(),
        &[block_out, inject_weights],
    )?;
    let dcode = dtype_code(hyper_input.dtype())?;
    let stream = get_cuda_stream(hyper_input.device())?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_hc_write(
            get_cuda_ptr(hyper_input)?,
            get_cuda_ptr(block_out)?,
            get_cuda_ptr(inject_weights)?,
            get_cuda_ptr_mut(&out)?,
            seq_len as i32,
            hc as i32,
            hidden as i32,
            dcode,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4_hc_write CUDA error: {}", ret);
    }
    Ok(out)
}

/// Build QSA sparse attention additive mask [seq, kv_len].
#[cfg(feature = "cuda")]
pub fn qsa_indexer_mask(
    q: &Tensor,
    raw_keys: &Tensor,
    q_norm_weight: &Tensor,
    k_norm_weight: &Tensor,
    cos_table: &Tensor,
    sin_table: &Tensor,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    compress_ratio: usize,
    block_topk: usize,
    eps: f32,
) -> Result<Tensor> {
    let seq_len = q.dim(0)?;
    let kv_len = raw_keys.dim(0)?;
    if compress_ratio == 0 {
        candle_core::bail!("qwen4 qsa_indexer_mask: compress_ratio must be nonzero");
    }
    if n_heads == 0 || n_heads > 4 || head_dim == 0 || head_dim > 128 {
        candle_core::bail!(
            "qwen4 qsa_indexer_mask supports 1..=4 indexer heads and 1..=128 head dimensions, got n_heads={n_heads}, head_dim={head_dim}"
        );
    }
    if rotary_dim > head_dim || rotary_dim % 2 != 0 {
        candle_core::bail!(
            "qwen4 qsa_indexer_mask requires an even rotary_dim no larger than head_dim, got rotary_dim={rotary_dim}, head_dim={head_dim}"
        );
    }
    if q.dim(1)? != n_heads * head_dim
        || raw_keys.dim(1)? != head_dim
        || q_norm_weight.dim(0)? != head_dim
        || k_norm_weight.dim(0)? != head_dim
    {
        candle_core::bail!("qwen4 qsa_indexer_mask received inconsistent indexer tensor shapes");
    }
    // The CUDA kernel has fixed 512-entry scoring/selection buffers. Refuse
    // longer contexts instead of returning a mask with silently truncated
    // block scores. The final incomplete block is visible without scoring.
    let Some(max_exact_context) = 512usize
        .checked_mul(compress_ratio)
        .and_then(|n| n.checked_add(compress_ratio - 1))
    else {
        candle_core::bail!("qwen4 qsa_indexer_mask context limit overflow");
    };
    if kv_len > max_exact_context {
        candle_core::bail!(
            "qwen4 qsa_indexer_mask supports at most {max_exact_context} key tokens, got {kv_len}"
        );
    }
    let device = q.device();
    check_same_dtype(
        "qsa_indexer_mask",
        q.dtype(),
        &[raw_keys, q_norm_weight, k_norm_weight],
    )?;
    let dcode = dtype_code(q.dtype())?;
    // NOTE: must be a real dense allocation — `Tensor::full` is a zero-copy
    // broadcast view over a single scalar, so passing its pointer to the kernel
    // would write out of bounds. The kernel overwrites every element anyway.
    let mask = Tensor::zeros((seq_len, kv_len), DType::F32, device)?;
    let score_scale = 1.0 / (head_dim as f32).sqrt();
    let cos_f32 = cos_table.to_dtype(DType::F32)?;
    let sin_f32 = sin_table.to_dtype(DType::F32)?;
    let stream = get_cuda_stream(device)?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_indexer_mask(
            get_cuda_ptr(q)?,
            get_cuda_ptr(raw_keys)?,
            get_cuda_ptr(q_norm_weight)?,
            get_cuda_ptr(k_norm_weight)?,
            get_cuda_ptr(&cos_f32)?,
            get_cuda_ptr(&sin_f32)?,
            get_cuda_ptr_mut(&mask)?,
            seq_len as i32,
            kv_len as i32,
            n_heads as i32,
            head_dim as i32,
            rotary_dim as i32,
            compress_ratio as i32,
            block_topk as i32,
            score_scale,
            f32::NEG_INFINITY,
            eps,
            dcode,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4_qsa_indexer_mask CUDA error: {}", ret);
    }
    Ok(mask)
}

/// Store normalized, RoPE-applied QSA group keys in page-aligned side storage.
#[cfg(feature = "cuda")]
pub fn qsa_store_groups(groups: &Tensor, cache: &Tensor, destinations: &Tensor) -> Result<()> {
    let (count, head_dim) = groups.dims2()?;
    if count == 0 {
        return Ok(());
    }
    if groups.dtype() != cache.dtype() || destinations.dims1()? != count {
        candle_core::bail!("QSA group store shape or dtype mismatch");
    }
    if !groups.device().same_device(cache.device())
        || !groups.device().same_device(destinations.device())
    {
        candle_core::bail!("QSA group store tensors must share a device");
    }
    let dtype = dtype_code(groups.dtype())?;
    let groups = groups.contiguous()?;
    let destinations = if destinations.dtype() == DType::U32 {
        destinations.contiguous()?
    } else {
        destinations.to_dtype(DType::U32)?.contiguous()?
    };
    let stream = get_cuda_stream(groups.device())?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_store_groups(
            get_cuda_ptr(&groups)?,
            get_cuda_ptr_mut(cache)?,
            get_cuda_ptr(&destinations)? as *const i32,
            count as i32,
            head_dim as i32,
            dtype,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4_qsa_store_groups CUDA error: {}", ret);
    }
    Ok(())
}

/// Gather paged compressed keys into sequence-contiguous indexer storage.
#[cfg(feature = "cuda")]
pub fn qsa_gather_groups(cache: &Tensor, sources: &Tensor, head_dim: usize) -> Result<Tensor> {
    let count = sources.dim(0)?;
    if count == 0 {
        return Tensor::zeros((0, head_dim), cache.dtype(), cache.device());
    }
    if !matches!(cache.dtype(), DType::BF16 | DType::F16 | DType::F32) {
        candle_core::bail!(
            "QSA compressed cache has unsupported dtype {:?}",
            cache.dtype()
        );
    }
    let sources = if sources.dtype() == DType::U32 {
        sources.contiguous()?
    } else {
        sources.to_dtype(DType::U32)?.contiguous()?
    };
    let groups = Tensor::zeros((count, head_dim), cache.dtype(), cache.device())?;
    let dtype = dtype_code(cache.dtype())?;
    let stream = get_cuda_stream(cache.device())?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_gather_groups(
            get_cuda_ptr(cache)?,
            get_cuda_ptr_mut(&groups)?,
            get_cuda_ptr(&sources)? as *const i32,
            count as i32,
            head_dim as i32,
            dtype,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4_qsa_gather_groups CUDA error: {}", ret);
    }
    Ok(groups)
}

/// Fused, graph-capturable decode-time QSA scoring from paged compressed keys.
/// The fixed launch covers the page-table capacity, while the device position
/// masks groups beyond the live context. Eager and CUDA-graph decode use this
/// same path. Query row i uses position[i] and page table sequence_index + i.
#[cfg(feature = "cuda")]
pub fn qsa_select_decode_paged(
    query: &Tensor,
    cache: &Tensor,
    block_tables: &Tensor,
    position: &Tensor,
    sequence_index: usize,
    compress_ratio: usize,
    topk: usize,
) -> Result<Tensor> {
    let (rows, n_heads, head_dim) = query.dims3()?;
    let (num_blocks, groups_per_page, cache_head_dim) = cache.dims3()?;
    let (num_sequences, max_pages) = block_tables.dims2()?;
    let page_size = groups_per_page
        .checked_mul(compress_ratio)
        .ok_or_else(|| candle_core::Error::Msg("QSA page size overflow".into()))?;
    if rows == 0
        || rows > 65535
        || n_heads == 0
        || n_heads > 4
        || head_dim == 0
        || head_dim > 128
        || cache_head_dim != head_dim
        || compress_ratio == 0
        || rows > num_sequences.saturating_sub(sequence_index)
        || !block_tables.device().same_device(query.device())
        || position.dims() != [rows]
        || position.dtype() != DType::I64
        || !position.device().same_device(query.device())
    {
        candle_core::bail!("QSA paged decode selector received invalid dimensions");
    }
    if cache.dim(0)? != num_blocks || !query.device().same_device(cache.device()) {
        candle_core::bail!("QSA paged decode selector cache/device mismatch");
    }
    if query.dtype() != cache.dtype() {
        candle_core::bail!("QSA paged decode selector query/cache dtype mismatch");
    }
    if !matches!(cache.dtype(), DType::BF16 | DType::F16 | DType::F32) {
        candle_core::bail!(
            "QSA selector cache has unsupported dtype {:?}",
            cache.dtype()
        );
    }

    let group_capacity = groups_per_page
        .checked_mul(max_pages)
        .ok_or_else(|| candle_core::Error::Msg("QSA score capacity overflow".into()))?;
    let output_width = topk.min(group_capacity);
    if output_width == 0 {
        return Tensor::zeros((rows, 1), DType::U32, query.device());
    }

    let query = query.contiguous()?;
    let cache = cache.contiguous()?;
    let position = position.contiguous()?;
    let block_tables = if block_tables.dtype() == DType::U32 {
        block_tables.contiguous()?
    } else {
        block_tables.to_dtype(DType::U32)?.contiguous()?
    };
    let scores = Tensor::zeros((rows, group_capacity), DType::F32, query.device())?;
    let dtype = dtype_code(query.dtype())?;
    let stream = get_cuda_stream(query.device())?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_decode_scores(
            get_cuda_ptr(&query)?,
            get_cuda_ptr(&cache)?,
            get_cuda_ptr(&block_tables)? as *const i32,
            get_cuda_i64_ptr(&position)?,
            get_cuda_ptr_mut(&scores)? as *mut f32,
            rows as i32,
            group_capacity as i32,
            sequence_index as i32,
            max_pages as i32,
            page_size as i32,
            compress_ratio as i32,
            n_heads as i32,
            head_dim as i32,
            dtype,
            1.0 / (head_dim as f32).sqrt(),
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4 QSA paged decode scoring CUDA error: {}", ret);
    }
    qsa_select_topk_positions(&scores, output_width, &position, compress_ratio)
}

/// Prepare QSA queries and compressed keys from a single token-major
/// [Q heads | K heads] projection. Weights include the RMSNorm offset.
/// Pass cumulative query lengths for prefill, or None for one row per
/// decode slot. Both outputs follow the rotary tables' dtype.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn qsa_prepare_packed(
    packed: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    positions: &Tensor,
    cu_seqlens_q: Option<&Tensor>,
    slots: &Tensor,
    pending_accum: &Tensor,
    heads: usize,
    kv_heads: usize,
    compress_ratio: usize,
    eps: f32,
    interleaved: bool,
) -> Result<(Tensor, Tensor)> {
    let (rows, width) = packed.dims2()?;
    let dim = q_weight.dims1()?;
    let (max_pos, pairs) = cos.dims2()?;
    let sequences = slots.dims1()?;
    let (max_slots, state_dim) = pending_accum.dims2()?;
    let dev = packed.device();
    if rows == 0
        || rows > i32::MAX as usize
        || width > i32::MAX as usize
        || heads == 0
        || heads >= 65535
        || kv_heads == 0
        || !(1..=128).contains(&dim)
        || heads.checked_add(kv_heads).and_then(|n| n.checked_mul(dim)) != Some(width)
        || state_dim != dim
        || k_weight.dims() != [dim]
        || positions.dims() != [rows]
        || sequences == 0
        || sequences > rows
        || max_slots == 0
        || max_slots > i32::MAX as usize
        || compress_ratio == 0
        || compress_ratio > i32::MAX as usize
        || max_pos == 0
        || max_pos > i32::MAX as usize
        || pairs == 0
        || pairs > dim / 2
        || sin.dims() != cos.dims()
    {
        candle_core::bail!("invalid Qwen4 packed indexer dimensions");
    }
    if positions.dtype() != DType::I64
        || slots.dtype() != DType::I64
        || pending_accum.dtype() != DType::F32
        || k_weight.dtype() != q_weight.dtype()
        || sin.dtype() != cos.dtype()
        || (q_weight.dtype() != packed.dtype() && q_weight.dtype() != DType::F32)
        || (cos.dtype() != packed.dtype() && cos.dtype() != DType::F32)
    {
        candle_core::bail!(
            "invalid Qwen4 packed indexer dtypes: projection {:?}, norm {:?}, RoPE {:?}",
            packed.dtype(),
            q_weight.dtype(),
            cos.dtype()
        );
    }
    for t in [
        packed,
        q_weight,
        k_weight,
        cos,
        sin,
        positions,
        slots,
        pending_accum,
    ]
    .into_iter()
    .chain(cu_seqlens_q)
    {
        if !t.is_contiguous() || !dev.same_device(t.device()) {
            candle_core::bail!("Qwen4 packed indexer expects contiguous tensors on one device");
        }
    }
    let cu = match cu_seqlens_q {
        Some(t) if t.dtype() == DType::U32 && t.dims() == [sequences + 1] => {
            get_cuda_ptr(t)? as *const i32
        }
        None if sequences == rows => std::ptr::null(),
        _ => candle_core::bail!("Qwen4 packed indexer sequence offsets do not match slots"),
    };
    let stream = get_cuda_stream(dev)?;
    let input_dtype = dtype_code(packed.dtype())?;
    let norm_dtype = dtype_code(q_weight.dtype())?;
    let rope_dtype = dtype_code(cos.dtype())?;
    // Every warp writes its entire output, including incomplete and padded rows.
    let queries = unsafe { Tensor::empty_((rows, heads, dim), cos.dtype(), dev)? };
    let groups = unsafe { Tensor::empty_((rows, dim), cos.dtype(), dev)? };
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_prepare_packed(
            get_cuda_ptr(packed)?,
            get_cuda_ptr(q_weight)?,
            get_cuda_ptr(k_weight)?,
            get_cuda_ptr(cos)?,
            get_cuda_ptr(sin)?,
            get_cuda_i64_ptr(positions)?,
            cu,
            get_cuda_i64_ptr(slots)?,
            get_cuda_ptr_mut(pending_accum)? as *mut f32,
            get_cuda_ptr_mut(&queries)?,
            get_cuda_ptr_mut(&groups)?,
            rows as i32,
            sequences as i32,
            max_slots as i32,
            heads as i32,
            kv_heads as i32,
            dim as i32,
            compress_ratio as i32,
            (pairs * 2) as i32,
            max_pos as i32,
            eps,
            interleaved as i32,
            input_dtype,
            norm_dtype,
            rope_dtype,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("Qwen4 packed indexer CUDA error: {ret}");
    }
    Ok((queries, groups))
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
#[allow(clippy::too_many_arguments, unused_variables)]
pub fn qsa_prepare_packed(
    packed: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    positions: &Tensor,
    cu_seqlens_q: Option<&Tensor>,
    slots: &Tensor,
    pending_accum: &Tensor,
    heads: usize,
    kv_heads: usize,
    compress_ratio: usize,
    eps: f32,
    interleaved: bool,
) -> Result<(Tensor, Tensor)> {
    candle_core::bail!("Qwen4 packed indexer requires cuda feature")
}

/// Update graph-resident partial QSA index keys and produce one fixed-shape
/// pooled row per decode sequence. `pending_accum` is indexed by the stable
/// Mamba slot assigned to each sequence.
#[cfg(feature = "cuda")]
pub fn qsa_update_decode_pending(
    raw_keys: &Tensor,
    positions: &Tensor,
    slots: &Tensor,
    pending_accum: &Tensor,
    compress_ratio: usize,
) -> Result<(Tensor, Tensor)> {
    let (batch, head_dim) = raw_keys.dims2()?;
    if batch == 0
        || positions.dim(0)? != batch
        || slots.dim(0)? != batch
        || positions.dtype() != DType::I64
        || slots.dtype() != DType::I64
        || compress_ratio == 0
        || pending_accum.dtype() != DType::F32
    {
        candle_core::bail!("QSA graph pending-key update received invalid dimensions");
    }
    let (max_slots, accum_dim) = pending_accum.dims2()?;
    if accum_dim != head_dim || head_dim > 128 {
        candle_core::bail!("QSA graph pending accumulator shape mismatch");
    }
    let raw_keys = raw_keys.contiguous()?;
    let positions = positions.contiguous()?;
    let slots = slots.contiguous()?;
    let pooled = Tensor::zeros((batch, head_dim), raw_keys.dtype(), raw_keys.device())?;
    let group_positions = Tensor::zeros((batch,), DType::I64, raw_keys.device())?;
    let dtype = dtype_code(raw_keys.dtype())?;
    let stream = get_cuda_stream(raw_keys.device())?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_update_decode_pending(
            get_cuda_ptr(&raw_keys)?,
            get_cuda_i64_ptr(&positions)?,
            get_cuda_i64_ptr(&slots)?,
            get_cuda_ptr_mut(pending_accum)? as *mut f32,
            get_cuda_ptr_mut(&pooled)?,
            get_cuda_i64_ptr(&group_positions)? as *mut i64,
            batch as i32,
            max_slots as i32,
            head_dim as i32,
            compress_ratio as i32,
            dtype,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4 QSA pending-key update CUDA error: {}", ret);
    }
    Ok((pooled, group_positions))
}

/// Pool QSA prefill keys on the device and retain only the trailing partial
/// compression group in the per-slot accumulator.
#[cfg(feature = "cuda")]
pub fn qsa_update_prefill_pending(
    raw_keys: &Tensor,
    positions: &Tensor,
    cu_seqlens_q: &Tensor,
    slots: &Tensor,
    pending_accum: &Tensor,
    compress_ratio: usize,
) -> Result<(Tensor, Tensor)> {
    let (rows, head_dim) = raw_keys.dims2()?;
    let (max_slots, accum_dim) = pending_accum.dims2()?;
    let num_sequences = slots.dim(0)?;
    if rows == 0
        || positions.dim(0)? != rows
        || cu_seqlens_q.dim(0)? != num_sequences + 1
        || slots.dim(0)? != num_sequences
        || positions.dtype() != DType::I64
        || slots.dtype() != DType::I64
        || cu_seqlens_q.dtype() != DType::U32
        || pending_accum.dtype() != DType::F32
        || accum_dim != head_dim
        || head_dim > 128
        || compress_ratio == 0
        || !raw_keys.device().same_device(positions.device())
        || !raw_keys.device().same_device(cu_seqlens_q.device())
        || !raw_keys.device().same_device(slots.device())
        || !raw_keys.device().same_device(pending_accum.device())
    {
        candle_core::bail!("QSA prefill pending-key update received invalid dimensions");
    }
    let raw_keys = raw_keys.contiguous()?;
    let positions = positions.contiguous()?;
    let cu_seqlens_q = cu_seqlens_q.contiguous()?;
    let slots = slots.contiguous()?;
    let pooled = Tensor::zeros((rows, head_dim), raw_keys.dtype(), raw_keys.device())?;
    let group_positions = Tensor::zeros((rows,), DType::I64, raw_keys.device())?;
    let dtype = dtype_code(raw_keys.dtype())?;
    let stream = get_cuda_stream(raw_keys.device())?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_update_prefill_pending(
            get_cuda_ptr(&raw_keys)?,
            get_cuda_i64_ptr(&positions)?,
            get_cuda_ptr(&cu_seqlens_q)? as *const i32,
            get_cuda_i64_ptr(&slots)?,
            get_cuda_ptr_mut(pending_accum)? as *mut f32,
            get_cuda_ptr_mut(&pooled)?,
            get_cuda_i64_ptr(&group_positions)? as *mut i64,
            rows as i32,
            num_sequences as i32,
            max_slots as i32,
            head_dim as i32,
            compress_ratio as i32,
            dtype,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4 QSA prefill pending-key update CUDA error: {}", ret);
    }
    Ok((pooled, group_positions))
}

/// Store completed decode groups using the live paged block table. The row is
/// written only when its current position closes a compression group.
#[cfg(feature = "cuda")]
pub fn qsa_store_groups_paged(
    groups: &Tensor,
    cache: &Tensor,
    positions: &Tensor,
    block_tables: &Tensor,
    compress_ratio: usize,
) -> Result<()> {
    let (batch, head_dim) = groups.dims2()?;
    let (num_blocks, groups_per_page, cache_head_dim) = cache.dims3()?;
    let (num_sequences, max_pages) = block_tables.dims2()?;
    if batch == 0
        || batch > num_sequences
        || positions.dim(0)? != batch
        || positions.dtype() != DType::I64
        || cache_head_dim != head_dim
        || cache.dim(0)? != num_blocks
        || compress_ratio == 0
        || groups.dtype() != cache.dtype()
        || !groups.device().same_device(cache.device())
    {
        candle_core::bail!("QSA graph paged store received invalid dimensions");
    }
    let page_size = groups_per_page
        .checked_mul(compress_ratio)
        .ok_or_else(|| candle_core::Error::Msg("QSA page size overflow".into()))?;
    let groups = groups.contiguous()?;
    let positions = positions.contiguous()?;
    let cache = cache.contiguous()?;
    let block_tables = if block_tables.dtype() == DType::U32 {
        block_tables.contiguous()?
    } else {
        block_tables.to_dtype(DType::U32)?.contiguous()?
    };
    let dtype = dtype_code(groups.dtype())?;
    let stream = get_cuda_stream(groups.device())?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_store_groups_paged(
            get_cuda_ptr(&groups)?,
            get_cuda_ptr_mut(&cache)?,
            get_cuda_i64_ptr(&positions)?,
            get_cuda_ptr(&block_tables)? as *const i32,
            batch as i32,
            max_pages as i32,
            page_size as i32,
            compress_ratio as i32,
            head_dim as i32,
            dtype,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4 QSA graph paged store CUDA error: {}", ret);
    }
    Ok(())
}

/// Store completed prefill groups using device positions, query offsets, and
/// paged block tables.
#[cfg(feature = "cuda")]
pub fn qsa_store_groups_prefill_paged(
    groups: &Tensor,
    cache: &Tensor,
    positions: &Tensor,
    cu_seqlens_q: &Tensor,
    block_tables: &Tensor,
    compress_ratio: usize,
) -> Result<()> {
    let (rows, head_dim) = groups.dims2()?;
    let (num_blocks, groups_per_page, cache_head_dim) = cache.dims3()?;
    let (num_sequences, max_pages) = block_tables.dims2()?;
    if rows == 0
        || positions.dim(0)? != rows
        || cu_seqlens_q.dim(0)? != num_sequences + 1
        || positions.dtype() != DType::I64
        || cu_seqlens_q.dtype() != DType::U32
        || cache_head_dim != head_dim
        || cache.dim(0)? != num_blocks
        || compress_ratio == 0
        || groups.dtype() != cache.dtype()
        || !groups.device().same_device(cache.device())
        || !groups.device().same_device(positions.device())
        || !groups.device().same_device(cu_seqlens_q.device())
        || !groups.device().same_device(block_tables.device())
    {
        candle_core::bail!("QSA prefill paged store received invalid dimensions");
    }
    let page_size = groups_per_page
        .checked_mul(compress_ratio)
        .ok_or_else(|| candle_core::Error::Msg("QSA page size overflow".into()))?;
    let groups = groups.contiguous()?;
    let positions = positions.contiguous()?;
    let cu_seqlens_q = cu_seqlens_q.contiguous()?;
    let cache = cache.contiguous()?;
    let block_tables = if block_tables.dtype() == DType::U32 {
        block_tables.contiguous()?
    } else {
        block_tables.to_dtype(DType::U32)?.contiguous()?
    };
    let dtype = dtype_code(groups.dtype())?;
    let stream = get_cuda_stream(groups.device())?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_store_groups_prefill_paged(
            get_cuda_ptr(&groups)?,
            get_cuda_ptr_mut(&cache)?,
            get_cuda_i64_ptr(&positions)?,
            get_cuda_ptr(&cu_seqlens_q)? as *const i32,
            get_cuda_ptr(&block_tables)? as *const i32,
            rows as i32,
            num_sequences as i32,
            max_pages as i32,
            page_size as i32,
            compress_ratio as i32,
            head_dim as i32,
            dtype,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4 QSA prefill paged store CUDA error: {}", ret);
    }
    Ok(())
}

/// Mask future compressed groups in QSA index scores in-place.
#[cfg(feature = "cuda")]
pub fn qsa_mask_scores(scores: &Tensor, visible_groups: &Tensor) -> Result<()> {
    let (rows, groups) = scores.dims2()?;
    if scores.dtype() != DType::F32 || visible_groups.dim(0)? != rows {
        candle_core::bail!("QSA score-mask shape or dtype mismatch");
    }
    if !scores.is_contiguous() {
        candle_core::bail!("QSA score-mask expects contiguous scores");
    }
    let visible = if visible_groups.dtype() == DType::U32 {
        visible_groups.contiguous()?
    } else {
        visible_groups.to_dtype(DType::U32)?.contiguous()?
    };
    let stream = get_cuda_stream(scores.device())?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_mask_scores(
            get_cuda_ptr_mut(scores)? as *mut f32,
            get_cuda_ptr(&visible)? as *const i32,
            rows as i32,
            groups as i32,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4_qsa_mask_scores CUDA error: {}", ret);
    }
    Ok(())
}

/// Mask future groups using the query-position tensor directly.
#[cfg(feature = "cuda")]
pub fn qsa_mask_scores_positions(
    scores: &Tensor,
    positions: &Tensor,
    compress_ratio: usize,
) -> Result<()> {
    let (rows, groups) = scores.dims2()?;
    if scores.dtype() != DType::F32
        || positions.dim(0)? != rows
        || positions.dtype() != DType::I64
        || compress_ratio == 0
        || !scores.device().same_device(positions.device())
    {
        candle_core::bail!("QSA position score-mask shape or dtype mismatch");
    }
    if !scores.is_contiguous() {
        candle_core::bail!("QSA score-mask expects contiguous scores");
    }
    let positions = positions.contiguous()?;
    let stream = get_cuda_stream(scores.device())?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_mask_scores_positions(
            get_cuda_ptr_mut(scores)? as *mut f32,
            get_cuda_i64_ptr(&positions)?,
            rows as i32,
            groups as i32,
            compress_ratio as i32,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4_qsa_mask_scores_positions CUDA error: {}", ret);
    }
    Ok(())
}

/// Fused ReLU + head-sum + scaling + shifted causal masking for tiled QSA
/// prefill scoring. Accepts raw F32 dot products with shape
/// `[rows * n_heads, k_len]` or `[rows, n_heads, k_len]` and returns masked
/// `[rows, k_len]` F32 scores for the K-chunk starting at `k_start`.
#[cfg(feature = "cuda")]
pub fn qsa_relu_sum_mask_scores(
    raw_dots: &Tensor,
    positions: &Tensor,
    n_heads: usize,
    k_start: usize,
    compress_ratio: usize,
    score_scale: f32,
) -> Result<Tensor> {
    if n_heads == 0 || compress_ratio == 0 {
        candle_core::bail!("QSA fused scorer expects nonzero n_heads and compress_ratio");
    }
    let (rows, k_len) = match raw_dots.dims() {
        [m, k] if m % n_heads == 0 => (m / n_heads, *k),
        [r, h, k] if *h == n_heads => (*r, *k),
        other => candle_core::bail!(
            "QSA fused scorer expects [rows*n_heads, k_len] or [rows, n_heads, k_len], got {other:?} for n_heads={n_heads}"
        ),
    };
    if rows == 0
        || k_len == 0
        || rows > i32::MAX as usize
        || n_heads > i32::MAX as usize
        || k_len > i32::MAX as usize
        || k_start > i32::MAX as usize
        || compress_ratio > i32::MAX as usize
    {
        candle_core::bail!("QSA fused scorer received invalid or out-of-range dimensions");
    }
    if raw_dots.dtype() != DType::F32
        || positions.dims() != [rows]
        || positions.dtype() != DType::I64
        || !raw_dots.device().same_device(positions.device())
    {
        candle_core::bail!("QSA fused scorer shape, dtype, or device mismatch");
    }
    let raw_dots = raw_dots.contiguous()?;
    let positions = positions.contiguous()?;
    // The kernel writes every [rows, k_len] element unconditionally.
    let scores = unsafe { Tensor::empty_((rows, k_len), DType::F32, raw_dots.device()) }?;
    let stream = get_cuda_stream(raw_dots.device())?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_relu_sum_mask_scores(
            get_cuda_ptr(&raw_dots)? as *const f32,
            get_cuda_i64_ptr(&positions)?,
            get_cuda_ptr_mut(&scores)? as *mut f32,
            rows as i32,
            n_heads as i32,
            k_len as i32,
            k_start as i32,
            compress_ratio as i32,
            score_scale,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4_qsa_relu_sum_mask_scores CUDA error: {}", ret);
    }
    Ok(scores)
}

/// Merge K-chunk top-k candidates into running `(running_scores, running_indices)`
/// in-place, preserving exact descending-score / ascending-global-index ordering.
/// Pass `running_k = 0` on the first chunk to initialize the running buffers.
/// Pass `local_indices = None` when `k_len <= topk` to inspect every column of
/// `chunk_scores` directly without an intermediate top-k pass.
#[cfg(feature = "cuda")]
pub fn qsa_merge_topk_chunk(
    chunk_scores: &Tensor,
    local_indices: Option<&Tensor>,
    running_scores: &Tensor,
    running_indices: &Tensor,
    k_start: usize,
    running_k: usize,
) -> Result<()> {
    let (rows, k_len) = chunk_scores.dims2()?;
    let (run_rows, topk) = running_scores.dims2()?;
    if rows == 0
        || k_len == 0
        || topk == 0
        || run_rows != rows
        || running_indices.dims() != [rows, topk]
        || running_k > topk
        || rows > i32::MAX as usize
        || k_len > i32::MAX as usize
        || topk > i32::MAX as usize
    {
        candle_core::bail!("QSA top-k merge received invalid dimensions");
    }
    let Some(k_end) = k_start.checked_add(k_len) else {
        candle_core::bail!("QSA top-k merge k_start overflow");
    };
    if k_end >= u32::MAX as usize {
        candle_core::bail!("QSA top-k merge global group index exceeds u32 range");
    }
    if chunk_scores.dtype() != DType::F32
        || running_scores.dtype() != DType::F32
        || running_indices.dtype() != DType::U32
        || !chunk_scores.device().same_device(running_scores.device())
        || !chunk_scores.device().same_device(running_indices.device())
    {
        candle_core::bail!("QSA top-k merge dtype or device mismatch");
    }
    if !running_scores.is_contiguous() || !running_indices.is_contiguous() {
        candle_core::bail!("QSA top-k merge requires contiguous running_scores and running_indices");
    }
    let (local_idx_owned, local_k) = match local_indices {
        Some(idx) => {
            let (idx_rows, lk) = idx.dims2()?;
            if idx_rows != rows
                || lk == 0
                || idx.dtype() != DType::U32
                || !idx.device().same_device(chunk_scores.device())
            {
                candle_core::bail!("QSA top-k merge local_indices shape, dtype, or device mismatch");
            }
            (Some(idx.contiguous()?), lk)
        }
        None => (None, k_len),
    };
    let total_cand = running_k.saturating_add(local_k);
    if total_cand < topk || total_cand.next_power_of_two() > 4096 {
        candle_core::bail!(
            "QSA top-k merge candidate count {} out of supported range [{}..=4096]",
            total_cand,
            topk
        );
    }
    let chunk_scores = chunk_scores.contiguous()?;
    let local_ptr = match local_idx_owned.as_ref() {
        Some(idx) => get_cuda_ptr(idx)? as *const u32,
        None => std::ptr::null(),
    };
    let stream = get_cuda_stream(chunk_scores.device())?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_merge_topk_chunk(
            get_cuda_ptr(&chunk_scores)? as *const f32,
            local_ptr,
            get_cuda_ptr_mut(running_scores)? as *mut f32,
            get_cuda_ptr_mut(running_indices)? as *mut u32,
            rows as i32,
            k_len as i32,
            k_start as u32,
            topk as i32,
            running_k as i32,
            local_k as i32,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4_qsa_merge_topk_chunk CUDA error: {}", ret);
    }
    Ok(())
}

/// Select group IDs for each QSA query row. Scores are modified in-place by
/// `qsa_mask_scores` first so top-k cannot select future groups.
#[cfg(feature = "cuda")]
pub fn qsa_select_topk(scores: &Tensor, topk: usize) -> Result<Tensor> {
    let (rows, groups) = scores.dims2()?;
    if scores.dtype() != DType::F32 || topk == 0 || topk > groups {
        candle_core::bail!("QSA top-k expects F32 [rows, groups] scores and 0 < k <= groups");
    }
    let scores = scores.contiguous()?;
    let indices = Tensor::zeros((rows, topk), DType::U32, scores.device())?;
    let dev = scores.device().as_cuda_device()?;
    let stream = *dev.cu_stream() as i64;
    let ret = unsafe {
        crate::kernels::ffi::fast_topk_select(
            get_cuda_ptr(&scores)? as *const f32,
            get_cuda_ptr_mut(&indices)? as *mut i32,
            rows as i32,
            groups as i32,
            topk as i32,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4 QSA fast top-k CUDA error: {}", ret);
    }
    Ok(indices)
}

/// Select QSA groups using the live device position while preserving the
/// fixed output shape required by CUDA graph replay.
#[cfg(feature = "cuda")]
pub fn qsa_select_topk_positions(
    scores: &Tensor,
    topk: usize,
    positions: &Tensor,
    compress_ratio: usize,
) -> Result<Tensor> {
    let (rows, groups) = scores.dims2()?;
    if scores.dtype() != DType::F32
        || positions.dim(0)? != rows
        || positions.dtype() != DType::I64
        || topk == 0
        || topk > groups
        || compress_ratio == 0
        || !scores.device().same_device(positions.device())
    {
        candle_core::bail!("QSA position-aware top-k received invalid dimensions");
    }
    let scores = scores.contiguous()?;
    let positions = positions.contiguous()?;
    let indices = Tensor::zeros((rows, topk), DType::U32, scores.device())?;
    let dev = scores.device().as_cuda_device()?;
    let stream = *dev.cu_stream() as i64;
    let ret = unsafe {
        crate::kernels::ffi::fast_topk_select_with_positions(
            get_cuda_ptr(&scores)? as *const f32,
            get_cuda_ptr_mut(&indices)? as *mut i32,
            rows as i32,
            groups as i32,
            topk as i32,
            get_cuda_i64_ptr(&positions)?,
            compress_ratio as i32,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4 QSA position-aware top-k CUDA error: {}", ret);
    }
    Ok(indices)
}

/// Exact QSA sparse attention over the existing paged KV cache.
#[cfg(feature = "cuda")]
pub fn qsa_sparse_attention(
    query: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    selected_groups: &Tensor,
    positions: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    cu_seqlens_q: Option<&Tensor>,
    k_scales: Option<&Tensor>,
    v_scales: Option<&Tensor>,
    tq_v_absmax: Option<&Tensor>,
    tq_v_quant: Option<&Tensor>,
    num_kv_heads: usize,
    compress_ratio: usize,
    softmax_scale: f32,
    is_prefill: bool,
) -> Result<Tensor> {
    let (rows, num_heads, head_dim) = query.dims3()?;
    let (num_seqs, max_pages) = block_tables.dims2()?;
    let page_size = key_cache.dim(1)?;
    let topk = selected_groups.dim(1)?;
    if rows == 0 || num_seqs == 0 || topk == 0 || compress_ratio == 0 {
        candle_core::bail!("QSA sparse attention received empty or invalid dimensions");
    }
    if key_cache.dims().len() != 4 || value_cache.dims().len() != 4 {
        candle_core::bail!(
            "QSA sparse attention requires Flash KV pages [blocks, page, heads, dim]"
        );
    }
    if key_cache.dim(0)? != value_cache.dim(0)?
        || key_cache.dim(1)? != value_cache.dim(1)?
        || key_cache.dim(2)? != num_kv_heads
        || value_cache.dim(2)? != num_kv_heads
        || key_cache.dim(3)? != head_dim
        || value_cache.dim(3)? != head_dim
        || num_heads % num_kv_heads != 0
    {
        candle_core::bail!("QSA sparse attention KV cache shape mismatch");
    }
    let query = query.contiguous()?;
    let indices = if selected_groups.dtype() == DType::U32 {
        selected_groups.contiguous()?
    } else {
        selected_groups.to_dtype(DType::U32)?.contiguous()?
    };
    let positions = if positions.dtype() == DType::U32 {
        positions.contiguous()?
    } else {
        positions.to_dtype(DType::U32)?.contiguous()?
    };
    let block_tables = if block_tables.dtype() == DType::U32 {
        block_tables.contiguous()?
    } else {
        block_tables.to_dtype(DType::U32)?.contiguous()?
    };
    let context_lens = if context_lens.dtype() == DType::U32 {
        context_lens.contiguous()?
    } else {
        context_lens.to_dtype(DType::U32)?.contiguous()?
    };
    let cu_seqlens_q = cu_seqlens_q
        .map(|t| {
            if t.dtype() == DType::U32 {
                t.contiguous()
            } else {
                t.to_dtype(DType::U32)?.contiguous()
            }
        })
        .transpose()?;

    let query_dtype = dtype_code(query.dtype())?;
    let cache_dtype = match key_cache.dtype() {
        DType::BF16 => 0,
        DType::F16 => 1,
        DType::F32 => 2,
        DType::U8 | DType::F8E4M3 => 3,
        other => candle_core::bail!("QSA sparse attention unsupported KV cache dtype {other:?}"),
    };
    if value_cache.dtype() != key_cache.dtype() {
        candle_core::bail!("QSA sparse attention K/V cache dtypes differ");
    }
    let use_tq_v4 = !is_prefill && tq_v_absmax.is_some() && tq_v_quant.is_some();
    if tq_v_absmax.is_some() != tq_v_quant.is_some() {
        candle_core::bail!("QSA Turbo8 requires both V absmax and packed V tensors");
    }
    if use_tq_v4 {
        if cache_dtype != 3 {
            candle_core::bail!("QSA Turbo8 requires an FP8 K cache");
        }
        let absmax = tq_v_absmax.unwrap();
        let quant = tq_v_quant.unwrap();
        if absmax.dims() != [key_cache.dim(0)?, page_size, num_kv_heads]
            || absmax.dtype() != DType::F32
            || quant.dims() != [key_cache.dim(0)?, page_size, num_kv_heads, head_dim / 2]
            || quant.dtype() != DType::U8
        {
            candle_core::bail!("QSA Turbo8 V cache shape or dtype mismatch");
        }
    }
    let output = Tensor::zeros((rows, num_heads, head_dim), query.dtype(), query.device())?;
    // Decode has only one query row per request and otherwise launches very
    // few CTAs on large GPUs. Split its selected-token set across blocks and
    // merge the partial online-softmax states; prefill already has enough rows
    // to occupy the device and keeps a single exact pass per row/head.
    // Fewer CTAs are launched when a CTA shares a KV tile across a GQA group,
    // so use finer decode splits to keep enough SMs active. The ungrouped path
    // retains the larger split to amortize its independent KV loads.
    let split_size = if head_dim <= 256
        && num_heads % num_kv_heads == 0
        && num_heads / num_kv_heads > 1
        && num_heads / num_kv_heads <= 8
    {
        32usize
    } else {
        256usize
    };
    let selected_token_bound = topk
        .checked_mul(compress_ratio)
        .and_then(|n| n.checked_add(compress_ratio.saturating_sub(1)))
        .ok_or_else(|| candle_core::Error::Msg("QSA selected-token bound overflow".into()))?;
    let num_splits = if !is_prefill && head_dim <= 256 && selected_token_bound > split_size {
        selected_token_bound.div_ceil(split_size)
    } else {
        1
    };
    let partials = if num_splits > 1 {
        Some(Tensor::zeros(
            (rows, num_heads, num_splits, head_dim + 2),
            DType::F32,
            query.device(),
        )?)
    } else {
        None
    };
    let stream = get_cuda_stream(query.device())?;
    let cu_seqlens_ptr = cu_seqlens_q
        .as_ref()
        .map(get_cuda_ptr)
        .transpose()?
        .map(|p| p as *const i32)
        .unwrap_or(std::ptr::null());
    let k_scales_ptr = k_scales
        .map(get_cuda_ptr)
        .transpose()?
        .map(|p| p as *const f32)
        .unwrap_or(std::ptr::null());
    let v_scales_ptr = v_scales
        .map(get_cuda_ptr)
        .transpose()?
        .map(|p| p as *const f32)
        .unwrap_or(std::ptr::null());
    let tq_v_absmax_ptr = if use_tq_v4 {
        tq_v_absmax
            .map(get_cuda_ptr)
            .transpose()?
            .map(|p| p as *const f32)
            .unwrap_or(std::ptr::null())
    } else {
        std::ptr::null()
    };
    let tq_v_quant_ptr = if use_tq_v4 {
        tq_v_quant
            .map(get_cuda_ptr)
            .transpose()?
            .map(|p| p as *const u8)
            .unwrap_or(std::ptr::null())
    } else {
        std::ptr::null()
    };
    let partials_ptr = partials
        .as_ref()
        .map(get_cuda_ptr_mut)
        .transpose()?
        .map(|p| p as *mut f32)
        .unwrap_or(std::ptr::null_mut());
    let ret = unsafe {
        crate::kernels::ffi::qwen4_qsa_sparse_attention(
            get_cuda_ptr(&query)?,
            get_cuda_ptr(key_cache)?,
            get_cuda_ptr(value_cache)?,
            get_cuda_ptr(&block_tables)? as *const i32,
            get_cuda_ptr(&context_lens)? as *const i32,
            cu_seqlens_ptr,
            get_cuda_ptr(&positions)? as *const i32,
            get_cuda_ptr(&indices)? as *const i32,
            k_scales_ptr,
            v_scales_ptr,
            tq_v_absmax_ptr,
            tq_v_quant_ptr,
            get_cuda_ptr_mut(&output)?,
            partials_ptr,
            rows as i32,
            num_seqs as i32,
            num_heads as i32,
            num_kv_heads as i32,
            head_dim as i32,
            page_size as i32,
            max_pages as i32,
            topk as i32,
            compress_ratio as i32,
            query_dtype,
            cache_dtype,
            if is_prefill { 1 } else { 0 },
            num_splits as i32,
            split_size as i32,
            softmax_scale,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4 QSA sparse attention CUDA error: {}", ret);
    }
    Ok(output)
}

#[cfg(not(feature = "cuda"))]
pub fn qsa_store_groups(_groups: &Tensor, _cache: &Tensor, _destinations: &Tensor) -> Result<()> {
    candle_core::bail!("Qwen4 QSA cache operations require cuda feature")
}

#[cfg(not(feature = "cuda"))]
pub fn qsa_gather_groups(_cache: &Tensor, _sources: &Tensor, _head_dim: usize) -> Result<Tensor> {
    candle_core::bail!("Qwen4 QSA cache operations require cuda feature")
}

#[cfg(not(feature = "cuda"))]
pub fn qsa_select_decode_paged(
    _query: &Tensor,
    _cache: &Tensor,
    _block_tables: &Tensor,
    _position: &Tensor,
    _sequence_index: usize,
    _compress_ratio: usize,
    _topk: usize,
) -> Result<Tensor> {
    candle_core::bail!("Qwen4 QSA decode selection requires cuda feature")
}

#[cfg(not(feature = "cuda"))]
pub fn qsa_update_decode_pending(
    _raw_keys: &Tensor,
    _positions: &Tensor,
    _slots: &Tensor,
    _pending_accum: &Tensor,
    _compress_ratio: usize,
) -> Result<(Tensor, Tensor)> {
    candle_core::bail!("Qwen4 QSA decode selection requires cuda feature")
}

#[cfg(not(feature = "cuda"))]
pub fn qsa_update_prefill_pending(
    _raw_keys: &Tensor,
    _positions: &Tensor,
    _cu_seqlens_q: &Tensor,
    _slots: &Tensor,
    _pending_accum: &Tensor,
    _compress_ratio: usize,
) -> Result<(Tensor, Tensor)> {
    candle_core::bail!("Qwen4 QSA prefill selection requires cuda feature")
}

#[cfg(not(feature = "cuda"))]
pub fn qsa_store_groups_paged(
    _groups: &Tensor,
    _cache: &Tensor,
    _positions: &Tensor,
    _block_tables: &Tensor,
    _compress_ratio: usize,
) -> Result<()> {
    candle_core::bail!("Qwen4 QSA cache operations require cuda feature")
}

#[cfg(not(feature = "cuda"))]
pub fn qsa_store_groups_prefill_paged(
    _groups: &Tensor,
    _cache: &Tensor,
    _positions: &Tensor,
    _cu_seqlens_q: &Tensor,
    _block_tables: &Tensor,
    _compress_ratio: usize,
) -> Result<()> {
    candle_core::bail!("Qwen4 QSA cache operations require cuda feature")
}

#[cfg(not(feature = "cuda"))]
pub fn qsa_mask_scores(_scores: &Tensor, _visible_groups: &Tensor) -> Result<()> {
    candle_core::bail!("Qwen4 QSA selection requires cuda feature")
}

#[cfg(not(feature = "cuda"))]
pub fn qsa_mask_scores_positions(
    _scores: &Tensor,
    _positions: &Tensor,
    _compress_ratio: usize,
) -> Result<()> {
    candle_core::bail!("Qwen4 QSA selection requires cuda feature")
}

#[cfg(not(feature = "cuda"))]
pub fn qsa_relu_sum_mask_scores(
    _raw_dots: &Tensor,
    _positions: &Tensor,
    _n_heads: usize,
    _k_start: usize,
    _compress_ratio: usize,
    _score_scale: f32,
) -> Result<Tensor> {
    candle_core::bail!("Qwen4 QSA selection requires cuda feature")
}

#[cfg(not(feature = "cuda"))]
pub fn qsa_merge_topk_chunk(
    _chunk_scores: &Tensor,
    _local_indices: Option<&Tensor>,
    _running_scores: &Tensor,
    _running_indices: &Tensor,
    _k_start: usize,
    _running_k: usize,
) -> Result<()> {
    candle_core::bail!("Qwen4 QSA selection requires cuda feature")
}

#[cfg(not(feature = "cuda"))]
pub fn qsa_select_topk(_scores: &Tensor, _topk: usize) -> Result<Tensor> {
    candle_core::bail!("Qwen4 QSA selection requires cuda feature")
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
#[allow(clippy::too_many_arguments)]
pub fn qsa_sparse_attention(
    _query: &Tensor,
    _key_cache: &Tensor,
    _value_cache: &Tensor,
    _selected_groups: &Tensor,
    _positions: &Tensor,
    _block_tables: &Tensor,
    _context_lens: &Tensor,
    _cu_seqlens_q: Option<&Tensor>,
    _k_scales: Option<&Tensor>,
    _v_scales: Option<&Tensor>,
    _tq_v_absmax: Option<&Tensor>,
    _tq_v_quant: Option<&Tensor>,
    _num_kv_heads: usize,
    _compress_ratio: usize,
    _softmax_scale: f32,
    _is_prefill: bool,
) -> Result<Tensor> {
    candle_core::bail!("Qwen4 QSA sparse attention requires cuda feature")
}

/// Graph-safe single-token update for the Qwen4 PLE dilated causal conv.
/// `conv_state` is [capacity, (kernel_size - 1) * dilation, channels].
#[cfg(feature = "cuda")]
pub fn ple_conv_update_slots(
    input: &Tensor,
    weights: &Tensor,
    conv_state: &mut Tensor,
    slots: &Tensor,
    dilation: usize,
) -> Result<Tensor> {
    let (batch, channels) = input.dims2()?;
    let (weight_channels, kernel_size) = weights.dims2()?;
    let (capacity, state_len, state_channels) = conv_state.dims3()?;
    if input.dtype() != conv_state.dtype() {
        candle_core::bail!(
            "qwen4 PLE conv state dtype mismatch: input={:?}, state={:?}",
            input.dtype(),
            conv_state.dtype()
        );
    }
    if weights.dtype() != DType::F32
        || weight_channels != channels
        || state_channels != channels
        || slots.dim(0)? != batch
        || state_len != (kernel_size - 1) * dilation
        || slots.dtype() != DType::I64
        || !slots.device().same_device(input.device())
        || !weights.device().same_device(input.device())
        || !conv_state.device().same_device(input.device())
    {
        candle_core::bail!(
            "qwen4 PLE conv shape/device mismatch: input={:?}, weights={:?}, state={:?}, slots={:?}, capacity={capacity}",
            input.shape(),
            weights.shape(),
            conv_state.shape(),
            slots.shape()
        );
    }
    if batch == 0 {
        return Tensor::zeros_like(input);
    }
    let device = input.device();
    let dcode = dtype_code(input.dtype())?;
    let output = Tensor::zeros(input.shape(), input.dtype(), device)?;
    let input_c = input.contiguous()?;
    let weights_c = weights.contiguous()?;
    let slots_c = slots.contiguous()?;
    let stream = get_cuda_stream(device)?;
    let ret = unsafe {
        crate::kernels::ffi::qwen4_ple_conv_update_slots(
            get_cuda_ptr(&input_c)?,
            get_cuda_ptr(&weights_c)? as *const f32,
            get_cuda_ptr_mut(conv_state)?,
            get_cuda_i64_ptr(&slots_c)?,
            get_cuda_ptr_mut(&output)?,
            batch as i32,
            channels as i32,
            kernel_size as i32,
            dilation as i32,
            state_len as i32,
            dcode,
            stream,
        )
    };
    if ret != 0 {
        candle_core::bail!("qwen4_ple_conv_update_slots CUDA error: {ret}");
    }
    Ok(output)
}

#[cfg(not(feature = "cuda"))]
pub fn hc_read(
    _hyper_input: &Tensor,
    _hc_norm_weight: &Tensor,
    _mix_down_weight: &Tensor,
    _mix_up_weight: &Tensor,
    _inject_weight: Option<&Tensor>,
    _hc: usize,
    _hidden: usize,
    _lowrank: usize,
    _eps: f32,
) -> Result<(Tensor, Option<Tensor>, Tensor)> {
    candle_core::bail!("qwen4 hc_read requires cuda feature")
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
pub fn hc_write(
    _hyper_input: &Tensor,
    _block_out: &Tensor,
    _inject_weights: &Tensor,
    _hc: usize,
    _hidden: usize,
) -> Result<Tensor> {
    candle_core::bail!("qwen4 hc_write requires cuda feature")
}

#[cfg(not(feature = "cuda"))]
pub fn qsa_indexer_mask(
    _q: &Tensor,
    _raw_keys: &Tensor,
    _q_norm_weight: &Tensor,
    _k_norm_weight: &Tensor,
    _cos_table: &Tensor,
    _sin_table: &Tensor,
    _n_heads: usize,
    _head_dim: usize,
    _rotary_dim: usize,
    _compress_ratio: usize,
    _block_topk: usize,
    _eps: f32,
) -> Result<Tensor> {
    candle_core::bail!("qwen4 qsa_indexer_mask requires cuda feature")
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
pub fn ple_conv_update_slots(
    _input: &Tensor,
    _weights: &Tensor,
    _conv_state: &mut Tensor,
    _slots: &Tensor,
    _dilation: usize,
) -> Result<Tensor> {
    candle_core::bail!("qwen4 PLE conv requires cuda feature")
}

#[cfg(all(test, any(feature = "cuda", feature = "metal")))]
#[test]
fn sparse_gqa_skips_masked_groups_and_includes_tail() -> candle_core::Result<()> {
    use candle_core::{DType, Device, Tensor};
    #[cfg(feature = "metal")]
    let dev = Device::new_metal(0)?;
    #[cfg(feature = "cuda")]
    let dev = Device::new_cuda(0)?;
    let table = Tensor::new(&[[0u32, 1]], &dev)?;
    let lens = Tensor::new(&[23u32], &dev)?;
    let pos = Tensor::new(&[22u32], &dev)?;
    let cu = Tensor::new(&[0u32, 1], &dev)?;
    let groups = Tensor::new(
        &[[2u32, 1, 3, 0, u32::MAX, u32::MAX, u32::MAX, u32::MAX]],
        &dev,
    )?;
    for dim in [128, 256] {
        let q = Tensor::zeros((1, 8, dim), DType::F16, &dev)?;
        let k = Tensor::zeros((2, 16, 1, dim), DType::F16, &dev)?;
        let v = Tensor::arange(0u32, 32, &dev)?
            .to_dtype(DType::F16)?
            .reshape((2, 16, 1, 1))?
            .broadcast_as(k.shape())?
            .contiguous()?;
        for prefill in [true, false] {
            let out = qsa_sparse_attention(
                &q,
                &k,
                &v,
                &groups,
                &pos,
                &table,
                &lens,
                prefill.then_some(&cu),
                None,
                None,
                None,
                None,
                1,
                4,
                1.,
                prefill,
            )?;
            // Uniform scores over tokens 0..15 and the uncompressed tail 20..22.
            let error = (out.to_dtype(DType::F32)? - 183. / 19.)?;
            assert!(error.abs()?.max_all()?.to_scalar::<f32>()? < 0.005);
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn grouped_hc_matches_candle_read_and_write() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let sm = crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0);
    let (hc, hidden, rank) = (4, 2048, 256);
    let width = hc * hidden;
    for dtype in [DType::F16, DType::BF16] {
        if dtype == DType::BF16 && sm < 80 {
            continue;
        }
        let norm = Tensor::rand(-0.25f32, 0.25, width, &dev)?.to_dtype(dtype)?;
        let down = Tensor::rand(-0.01f32, 0.01, (rank + hc, width), &dev)?.to_dtype(dtype)?;
        let up = Tensor::rand(-0.1f32, 0.1, (width, rank), &dev)?.to_dtype(dtype)?;
        for (tokens, combine) in [(1, true), (1, false), (9, true), (3, false)] {
            let x = Tensor::rand(-2f32, 2., (tokens, width), &dev)?.to_dtype(dtype)?;
            let packed = down.narrow(0, 0, if combine { rank + hc } else { rank })?;
            let (mixed, gates) = hc_read_grouped(&x, &norm, &packed, &up, hc, 1e-6)?;
            let xf = x.to_dtype(DType::F32)?.reshape((tokens, hc, hidden))?;
            let rms = (xf.sqr()?.mean_keepdim(2)? + 1e-6)?.sqrt()?;
            let flat = xf
                .broadcast_div(&rms)?
                .flatten_from(1)?
                .broadcast_mul(&(norm.to_dtype(DType::F32)? + 1.)?)?
                .to_dtype(dtype)?;
            let dn = flat.matmul(&packed.narrow(0, 0, rank)?.t()?)?;
            let act = candle_nn::ops::silu(&(dn / hc as f64)?)?;
            let mask = candle_nn::ops::sigmoid(&act.matmul(&up.t()?)?)?;
            let expected = (&flat * mask)?.reshape((tokens, hc, hidden))?.mean(1)?;
            let check = |a: &Tensor, b: &Tensor| -> Result<()> {
                let diff = (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?;
                let err = diff.abs()?.max_all()?.to_scalar::<f32>()?;
                let tol = if dtype == DType::BF16 { 0.016 } else { 0.002 };
                assert!(err < tol, "{dtype:?} {tokens} rows: max error {err}");
                Ok(())
            };
            check(&mixed, &expected)?;
            if combine {
                let projection = flat.matmul(&packed.narrow(0, rank, hc)?.t()?)?;
                let reference = (candle_nn::ops::sigmoid(&(projection / hc as f64)?)? * 2.)?;
                let gates = gates.unwrap();
                check(&gates, &reference)?;
                let out = hc_write(&x, &mixed, &gates, hc, hidden)?;
                let delta = gates
                    .to_dtype(DType::F32)?
                    .unsqueeze(2)?
                    .broadcast_mul(&mixed.to_dtype(DType::F32)?.unsqueeze(1)?)?;
                check(&out, &(xf + delta)?.flatten_from(1)?.to_dtype(dtype)?)?;
            } else {
                assert!(gates.is_none());
            }
        }
    }
    Ok(())
}

/// Return None when the CUDA vectorized path cannot handle this layout.
/// A selected kernel's launch errors are propagated to the caller.
#[cfg(feature = "cuda")]
pub fn try_shared_decode(
    x: &Tensor,
    gate: &Tensor,
    up: &Tensor,
    down: &Tensor,
    router: &Tensor,
) -> Result<Option<Tensor>> {
    let device = x.device();
    let [1, hidden] = *x.dims() else {
        return Ok(None);
    };
    let intermediate = gate.dim(0)?;
    if !device.is_cuda()
        || [hidden, intermediate]
            .iter()
            .any(|&n| n == 0 || n % 8 != 0 || n > i32::MAX as usize / 2)
        || gate.dims() != [intermediate, hidden]
        || up.dims() != gate.dims()
        || down.dims() != [hidden, intermediate]
        || router.dims() != [1, hidden]
        || [x, gate, up, down, router].iter().any(|t| {
            t.dtype() != DType::BF16
                || !device.same_device(t.device())
                || !t.is_contiguous()
                || t.layout().start_offset() % 8 != 0
        })
    {
        return Ok(None);
    }
    let stream = get_cuda_stream(device)?;
    // Both kernels fully initialize their output before any consumer runs.
    let mid = unsafe { Tensor::empty_(intermediate + 1, DType::BF16, device) }?;
    let out = unsafe { Tensor::empty_((1, hidden), DType::BF16, device) }?;
    let rc = unsafe {
        crate::kernels::ffi::qwen4_shared_decode(
            get_cuda_ptr(x)?,
            get_cuda_ptr(gate)?,
            get_cuda_ptr(up)?,
            get_cuda_ptr(down)?,
            get_cuda_ptr(router)?,
            get_cuda_ptr_mut(&mid)?,
            get_cuda_ptr_mut(&out)?,
            hidden as i32,
            intermediate as i32,
            stream,
        )
    };
    if rc != 0 {
        candle_core::bail!("Qwen4 shared expert CUDA error: {rc}");
    }
    Ok(Some(out))
}

#[cfg(all(feature = "cuda", test))]
#[test]
fn shared_decode_matches_bf16_mlp() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    if crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 80 {
        return Ok(());
    }
    let weight = |n, k| Tensor::rand(-0.05f32, 0.05, (n, k), &dev)?.to_dtype(DType::BF16);
    for (h, n) in [
        (2048, 512),
        (1536, 384),
        (776, 200),
        (2048, 256),
        (1024, 512),
    ] {
        let gate = weight(n, h)?;
        let up = weight(n, h)?;
        let down = weight(h, n)?;
        let router = weight(1, h)?;
        let x = Tensor::rand(-1f32, 1., (1, h), &dev)?.to_dtype(DType::BF16)?;
        let mid = (candle_nn::ops::silu(&x.matmul(&gate.t()?)?)? * x.matmul(&up.t()?)?)?;
        let y = mid
            .matmul(&down.t()?)?
            .broadcast_mul(&candle_nn::ops::sigmoid(&x.matmul(&router.t()?)?)?)?;
        let out = try_shared_decode(&x, &gate, &up, &down, &router)?.unwrap();
        let err = (out.to_dtype(DType::F32)? - y.to_dtype(DType::F32)?)?;
        assert!(err.abs()?.max_all()?.to_scalar::<f32>()? < 0.01);
        assert!(try_shared_decode(&x, &gate, &up, &gate, &router)?.is_none());
        assert!(try_shared_decode(&x.repeat((2, 1))?, &gate, &up, &down, &router)?.is_none());
        assert!(try_shared_decode(&x.to_dtype(DType::F16)?, &gate, &up, &down, &router)?.is_none());
    }
    Ok(())
}

#[cfg(all(feature = "cuda", test))]
#[test]
fn qsa_tiled_fused_scoring_and_merge_matches_dense_topk() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let (rows, n_heads, head_dim, groups, compress_ratio) = (17usize, 4usize, 128usize, 600usize, 4usize);
    let q = Tensor::rand(-1.0f32, 1.0, (rows, n_heads, head_dim), &dev)?;
    let k = Tensor::rand(-1.0f32, 1.0, (groups, head_dim), &dev)?;
    // Cover rows with negative positions, fewer visible groups than topk,
    // exact topk visibility, partial chunks, and full visibility.
    let pos_vec: Vec<i64> = (0..rows)
        .map(|i| match i {
            0 => -2,              // negative position -> 0 visible groups
            1 => 7,               // 2 visible groups (< topk)
            2 => 63,              // 16 visible groups
            3 => 259,             // 65 visible groups
            _ => ((i * 150 + 50).min(groups * compress_ratio - 1)) as i64,
        })
        .collect();
    let positions = Tensor::from_vec(pos_vec, (rows,), &dev)?;
    let scale = 1.0 / (head_dim as f32).sqrt();

    // Dense reference (same float32 score_scale multiplication as the fused kernel)
    let dense_dots = q.reshape((rows * n_heads, head_dim))?.matmul(&k.t()?)?;
    let dense_scores = (dense_dots
        .relu()?
        .reshape((rows, n_heads, groups))?
        .sum(1)?
        * (scale as f64))?;
    qsa_mask_scores_positions(&dense_scores, &positions, compress_ratio)?;

    // Test both topk=16 (bitonic/small-k selector) and topk=64 (radix selector),
    // with tail chunks both > topk and < topk.
    for (topk, tile_ks) in [(16usize, [192usize, 196usize]), (64usize, [192usize, 190usize])] {
        let expected = qsa_select_topk(&dense_scores, topk)?.to_vec2::<u32>()?;
        for tile_k in tile_ks {
            let running_scores = Tensor::zeros((rows, topk), DType::F32, &dev)?;
            let running_indices = Tensor::zeros((rows, topk), DType::U32, &dev)?;
            for (chunk_idx, k_start) in (0..groups).step_by(tile_k).enumerate() {
                let k_len = tile_k.min(groups - k_start);
                let k_chunk_t = k.narrow(0, k_start, k_len)?.t()?;
                let q_tile = 7usize;
                for row_start in (0..rows).step_by(q_tile) {
                    let r = q_tile.min(rows - row_start);
                    let dots = q
                        .narrow(0, row_start, r)?
                        .reshape((r * n_heads, head_dim))?
                        .matmul(&k_chunk_t)?;
                    let pos_slice = positions.narrow(0, row_start, r)?;
                    let scores = qsa_relu_sum_mask_scores(
                        &dots,
                        &pos_slice,
                        n_heads,
                        k_start,
                        compress_ratio,
                        scale,
                    )?;
                    let local_idx = if k_len > topk {
                        Some(qsa_select_topk(&scores, topk)?)
                    } else {
                        None
                    };
                    qsa_merge_topk_chunk(
                        &scores,
                        local_idx.as_ref(),
                        &running_scores.narrow(0, row_start, r)?,
                        &running_indices.narrow(0, row_start, r)?,
                        k_start,
                        if chunk_idx == 0 { 0 } else { topk },
                    )?;
                }
            }
            let actual = running_indices.to_vec2::<u32>()?;
            assert_eq!(actual, expected, "mismatch for topk={topk} tile_k={tile_k}");
        }
    }
    Ok(())
}

//! CUDA paged Q8_0 cache. Storage uses one FP16 scale per 32 signed values.
//! Use the packed representation directly at decode and a bounded, layer-local
//! expansion for long prefills. Scratch never scales with the reserved KV pool.
use crate::qwen4::{dtype_code, get_cuda_i64_ptr, get_cuda_ptr, get_cuda_ptr_mut, get_cuda_stream};
use crate::{kernels::ffi, InputMetadata};
use candle_core::{DType, Result, Tensor};

pub(crate) fn is_packed(t: &Tensor, dim: usize) -> bool {
    dim != 0 && dim % 32 == 0 && t.dtype() == DType::U8 && t.dims().last() == Some(&(dim / 32 * 34))
}

/// Store the projected K and V rows as 34-byte Q8_0 blocks in physical slot order.
#[cfg(all(feature = "flash", feature = "cuda"))]
pub(crate) fn store(
    key: &Tensor,
    value: &Tensor,
    keys: &Tensor,
    values: &Tensor,
    slots: &Tensor,
) -> Result<()> {
    let (tokens, heads, dim) = key.dims3()?;
    let (pages, page_size, cache_heads, bytes) = keys.dims4()?;
    let device = key.device();
    if dim == 0
        || dim > 256
        || dim % 32 != 0
        || heads != cache_heads
        || bytes != dim / 32 * 34
        || pages > i32::MAX as usize
        || page_size * heads * dim > i32::MAX as usize
        || tokens == 0
        || tokens > i32::MAX as usize
        || !(1..=32767).contains(&heads)
        || pages == 0
        || page_size == 0
        || slots.dims() != [tokens]
        || slots.dtype() != DType::I64
        || key.dims() != value.dims()
        || keys.dims() != values.dims()
        || !matches!(key.dtype(), DType::BF16 | DType::F16)
        || value.dtype() != key.dtype()
        || [keys, values].iter().any(|t| {
            t.dtype() != DType::U8 || t.layout().start_offset() % 4 != 0 || !t.is_contiguous()
        })
        || [value, keys, values, slots]
            .iter()
            .any(|t| !device.same_device(t.device()))
    {
        candle_core::bail!("invalid projection or Q8_0 page layout");
    }
    let key = key.contiguous()?;
    let value = value.contiguous()?;
    let slots = slots.contiguous()?;
    let rc = unsafe {
        crate::kernels::ffi::q8_cache_store(
            get_cuda_ptr(&key)?,
            get_cuda_ptr(&value)?,
            get_cuda_ptr_mut(keys)?,
            get_cuda_ptr_mut(values)?,
            get_cuda_i64_ptr(&slots)?,
            (pages * page_size) as i64,
            tokens as i32,
            (heads * dim) as i32,
            dtype_code(key.dtype())?,
            get_cuda_stream(device)?,
        )
    };
    if rc != 0 {
        candle_core::bail!("Q8_0 cache write failed: {rc}");
    }
    Ok(())
}

fn metadata(meta: &InputMetadata, device: &candle_core::Device) -> Result<(Tensor, Tensor)> {
    let (Some(table), Some(lens)) = (&meta.block_tables, &meta.context_lens) else {
        candle_core::bail!("Q8_0 cache requires block tables and context lengths");
    };
    let (seqs, stride) = table.dims2()?;
    if !(1..=65535).contains(&seqs)
        || stride == 0
        || seqs * stride > i32::MAX as usize
        || lens.elem_count() != seqs
        || !device.same_device(table.device())
        || !device.same_device(lens.device())
    {
        candle_core::bail!("invalid Q8_0 page metadata");
    }
    Ok((
        table.to_dtype(DType::U32)?.contiguous()?,
        lens.to_dtype(DType::U32)?.contiguous()?,
    ))
}

pub(crate) fn expand(
    k: &Tensor,
    v: &Tensor,
    meta: &InputMetadata,
    dtype: DType,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    if !meta.is_prefill || meta.is_mtp_verify || meta.slot_mapping.elem_count() < 128 {
        return Ok(None);
    }
    let Some(host) = meta.context_lens_host.as_ref() else {
        return Ok(None);
    };
    let (table, lens) = metadata(meta, k.device())?;
    let (seqs, stride) = table.dims2()?;
    let (capacity, bs, kv, bytes) = k.dims4()?;
    let d = bytes / 34 * 32;
    let pages = (*host.iter().max().unwrap_or(&0) as usize).div_ceil(bs);
    if pages == 0
        || pages > stride
        || host.len() != seqs
        || (seqs * pages).saturating_mul(bs * kv * d) > 64 * 1024 * 1024
    {
        return Ok(None);
    }
    let dev = k.device();
    let shape = (seqs * pages, bs, kv, d);
    let keys = Tensor::zeros(shape, dtype, dev)?;
    let values = keys.zeros_like()?;
    let mapped = Tensor::zeros((seqs, pages), DType::U32, dev)?;
    let rc = unsafe {
        ffi::q8_cache_expand(
            get_cuda_ptr(k)?,
            get_cuda_ptr(v)?,
            get_cuda_ptr_mut(&keys)?,
            get_cuda_ptr_mut(&values)?,
            get_cuda_ptr(&table)?.cast(),
            get_cuda_ptr(&lens)?.cast(),
            get_cuda_ptr_mut(&mapped)?.cast(),
            seqs as i32,
            stride as i32,
            pages as i32,
            bs as i32,
            (bs * kv * d) as i32,
            capacity as i32,
            dtype_code(dtype)?,
            get_cuda_stream(dev)?,
        )
    };
    if rc != 0 {
        candle_core::bail!("Q8_0 expansion failed: {rc}");
    }
    Ok(Some((keys, values, mapped)))
}

pub(crate) fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    meta: &InputMetadata,
    scale: f32,
    cap: f32,
    window: Option<usize>,
) -> Result<Tensor> {
    let (rows, heads, d) = q.dims3()?;
    let (capacity, bs, kv, _) = k.dims4()?;
    let (table, lens) = metadata(meta, q.device())?;
    let (seqs, stride) = table.dims2()?;
    let q = q.contiguous()?;
    if !is_packed(k, d)
        || heads == 0
        || heads > 65535
        || heads % kv != 0
        || !q.device().same_device(k.device())
        || !matches!(q.dtype(), DType::BF16 | DType::F16)
        || rows != meta.slot_mapping.elem_count()
        || (!meta.is_prefill && seqs != rows)
        || stride * bs > i32::MAX as usize
    {
        candle_core::bail!("invalid Q8_0 query layout");
    }
    let cu = if meta.is_prefill {
        let cu = meta
            .cu_seqlens_q
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("Q8_0 prefill requires query offsets"))?;
        if cu.elem_count() != seqs + 1 || !q.device().same_device(cu.device()) {
            candle_core::bail!("invalid Q8_0 query offsets");
        }
        Some(cu.to_dtype(DType::U32)?.contiguous()?)
    } else {
        None
    };
    if matches!(d, 64 | 128 | 256) && q.dtype() == DType::BF16 {
        if let Some((keys, values, mapped)) = expand(k, v, meta, q.dtype())? {
            return crate::flash::flash_prefill(
                &q,
                &keys,
                &values,
                &mapped,
                &lens,
                heads,
                kv,
                d,
                scale,
                cap,
                window,
                None,
                None,
                cu.as_ref(),
                meta.max_seqlen_q,
            );
        }
    }
    let out = q.zeros_like()?;
    let rc = unsafe {
        ffi::q8_cache_attention(
            get_cuda_ptr(&q)?,
            get_cuda_ptr(k)?,
            get_cuda_ptr(v)?,
            get_cuda_ptr(&table)?.cast(),
            get_cuda_ptr(&lens)?.cast(),
            cu.as_ref()
                .map(get_cuda_ptr)
                .transpose()?
                .unwrap_or(std::ptr::null())
                .cast(),
            get_cuda_ptr_mut(&out)?,
            rows as i32,
            seqs as i32,
            stride as i32,
            capacity as i32,
            bs as i32,
            heads as i32,
            kv as i32,
            d as i32,
            scale,
            cap,
            window.unwrap_or(0) as i32,
            dtype_code(q.dtype())?,
            get_cuda_stream(q.device())?,
        )
    };
    if rc != 0 {
        candle_core::bail!("Q8_0 attention failed: {rc}");
    }
    Ok(out)
}

#[test]
fn packed_cache_applies_causal_and_sliding_masks() -> Result<()> {
    use candle_core::Device;
    let dev = Device::new_cuda(0)?;
    for dtype in [DType::BF16, DType::F16] {
        for d in [64, 128, 256] {
            let q = Tensor::zeros((128, 4, d), dtype, &dev)?;
            let k = Tensor::zeros((128, 2, d), dtype, &dev)?;
            let v = Tensor::arange(0u32, 128, &dev)?
                .to_dtype(dtype)?
                .reshape((128, 1, 1))?
                .broadcast_as((128, 2, d))?
                .contiguous()?;
            let keys = Tensor::zeros((2, 64, 2, d / 32 * 34), DType::U8, &dev)?;
            let values = keys.zeros_like()?;
            let slots = Tensor::from_vec((0..128i64).map(|i| i ^ 64).collect(), 128, &dev)?;
            store(&k, &v, &keys, &values, &slots)?;
            let mut meta = InputMetadata {
                is_prefill: true,
                is_mla: false,
                is_mtp_verify: false,
                sequence_ids: None,
                mamba_slot_mapping: None,
                slot_mapping: slots,
                block_tables: Some(Tensor::new(&[[1u32, 0]], &dev)?),
                block_tables_host: None,
                context_lens_host: Some(vec![128]),
                context_lens: Some(Tensor::new(&[128u32], &dev)?),
                cu_seqlens_q: Some(Tensor::new(&[0u32, 128], &dev)?),
                cu_seqlens_k: None,
                max_seqlen_q: 128,
                max_seqlen_k: 128,
                max_context_len: 128,
                seqlens: None,
                flashinfer_metadata: None,
            };
            let out = attention(&q, &keys, &values, &meta, 1., 0., None)?.to_dtype(DType::F32)?;
            let expected = (Tensor::arange(0u32, 128, &dev)?.to_dtype(DType::F32)? * 0.5)?
                .reshape((128, 1, 1))?;
            let err = out
                .broadcast_sub(&expected)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(err < 0.3, "{dtype:?} d={d} prefill error {err}");
            meta.is_prefill = false;
            meta.slot_mapping = meta.slot_mapping.narrow(0, 127, 1)?;
            let out = attention(
                &q.narrow(0, 127, 1)?,
                &keys,
                &values,
                &meta,
                1.,
                0.,
                Some(17),
            )?;
            let err = (out.to_dtype(DType::F32)? - 119.)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(err < 0.1, "{dtype:?} d={d} decode error {err}");
        }
    }
    Ok(())
}

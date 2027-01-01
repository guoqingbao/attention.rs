//! Paged Qwen4 selection and attention. Metadata stays on the GPU.
use ::metal::MTLSize;
use candle_core::{bail, DType, Device, Error, Result, Storage, Tensor};

fn ty(t: &Tensor) -> Result<u32> {
    match t.dtype() {
        DType::F16 => Ok(0),
        DType::BF16 => Ok(1),
        DType::F32 => Ok(2),
        d => bail!("unsupported Metal attention type {d:?}"),
    }
}

// Constants are scalar u32 words (including f32::to_bits for floats).
// Use the layout offset even for contiguous slices of the cache and workspace.
fn dispatch_with_smem(
    name: &str,
    params: &[u32],
    buffers: &[Option<&Tensor>],
    x: usize,
    y: usize,
    threads: usize,
    smem_bytes: usize,
) -> Result<()> {
    let device = buffers[0].unwrap().device();
    let Device::Metal(dev) = device else {
        bail!("{name} requires Metal")
    };
    if x == 0 || y == 0 {
        return Ok(());
    }
    for t in buffers.iter().flatten() {
        if !t.is_contiguous()
            || !device.same_device(t.device())
            || t.elem_count() > u32::MAX as usize
        {
            bail!("{name} requires contiguous tensors on one Metal device with 32-bit indices");
        }
    }
    let pipeline = metal_kernels::Kernels::default()
        .load_pipeline(dev.device(), name.to_owned())
        .map_err(Error::wrap)?;
    let enc = dev.command_encoder()?;
    let enc: &::metal::ComputeCommandEncoderRef = enc.as_ref();
    enc.set_compute_pipeline_state(&pipeline);
    metal_kernels::utils::set_param(enc, 0, params);
    for (i, buf) in buffers.iter().enumerate() {
        let index = (i + 1) as u64;
        if let Some(t) = buf {
            let (s, l) = t.storage_and_layout();
            let Storage::Metal(s) = &*s else {
                bail!("expected Metal buffer")
            };
            enc.set_buffer(
                index,
                Some(s.buffer()),
                (l.start_offset() * t.dtype().size_in_bytes()) as u64,
            );
        } else {
            enc.set_buffer(index, None, 0);
        }
    }
    if smem_bytes > 0 {
        enc.set_threadgroup_memory_length(0, smem_bytes as u64);
    }
    enc.dispatch_thread_groups(
        MTLSize::new(x as u64, y as u64, 1),
        MTLSize::new(threads as u64, 1, 1),
    );
    Ok(())
}

fn dispatch(
    name: &str,
    params: &[u32],
    buffers: &[Option<&Tensor>],
    x: usize,
    y: usize,
    threads: usize,
) -> Result<()> {
    dispatch_with_smem(name, params, buffers, x, y, threads, 0)
}

fn offsets(cu: Option<&Tensor>, rows: usize, seqs: usize) -> Result<()> {
    match cu {
        Some(t) if t.dtype() == DType::U32 && t.dims() == [seqs + 1] => Ok(()),
        None if seqs == rows => Ok(()),
        _ => bail!("invalid Qwen4 sequence offsets for {rows} rows and {seqs} sequences"),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_prepare_packed_with_history(
    x: &Tensor,
    qw: &Tensor,
    kw: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    pos: &Tensor,
    cu: Option<&Tensor>,
    slots: &Tensor,
    pending: &Tensor,
    heads: usize,
    kv: usize,
    ratio: usize,
    eps: f32,
    interleaved: bool,
    history: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let (rows, width) = x.dims2()?;
    let dim = qw.dims1()?;
    let (n, pairs) = cos.dims2()?;
    let seqs = slots.dims1()?;
    let (capacity, state_dim) = pending.dims2()?;
    offsets(cu, rows, seqs)?;
    if rows == 0
        || seqs == 0
        || heads == 0
        || kv == 0
        || !(1..=128).contains(&dim)
        || heads.checked_add(kv).and_then(|h| h.checked_mul(dim)) != Some(width)
        || state_dim != dim
        || capacity == 0
        || kw.dims() != [dim]
        || qw.dtype() != kw.dtype()
        || pairs == 0
        || pairs > dim / 2
        || sin.dims() != cos.dims()
        || sin.dtype() != cos.dtype()
        || pos.dims() != [rows]
        || pos.dtype() != DType::I64
        || slots.dtype() != DType::I64
        || pending.dtype() != DType::F32
        || !(1..=u32::MAX as usize).contains(&ratio)
    {
        bail!("invalid Qwen4 packed projection, rotary tables or sequence state");
    }
    if let Some(buffer) = history {
        if cu.is_none()
            || buffer.dims() != [rows + seqs, dim]
            || buffer.dtype() != DType::F32
            || !buffer.is_contiguous()
            || !x.device().same_device(buffer.device())
            || buffer.elem_count() > u32::MAX as usize
        {
            bail!("invalid Qwen4 verification prefix buffer");
        }
    }
    let p = [
        rows as u32,
        seqs as u32,
        capacity as u32,
        heads as u32,
        kv as u32,
        dim as u32,
        ratio as u32,
        pairs as u32,
        n as u32,
        interleaved as u32,
        ty(x)?,
        ty(qw)?,
        ty(cos)?,
        eps.to_bits(),
    ];
    // q4_prepare writes every query and group, including masked rows.
    let q = unsafe { Tensor::empty_((rows, heads, dim), cos.dtype(), x.device())? };
    let groups = unsafe { Tensor::empty_((rows, dim), cos.dtype(), x.device())? };
    dispatch(
        "q4_prepare",
        &p,
        &[
            Some(x),
            Some(qw),
            Some(kw),
            Some(cos),
            Some(sin),
            Some(pos),
            cu,
            Some(slots),
            Some(pending),
            Some(&q),
            Some(&groups),
        ],
        rows,
        heads + 1,
        32,
    )?;
    dispatch(
        "q4_pending",
        &p,
        &[Some(x), Some(pos), cu, Some(slots), Some(pending), history],
        seqs,
        1,
        128,
    )?;
    Ok((q, groups))
}

const K_TILE: usize = 8192;
const MAX_STREAMING_TOPK: usize = 2048;
const SCORE_TILE_ELEMS: usize = 2_097_152;
const SORT_TILE_ELEMS: usize = 1_048_576;

/// Return (fixed tile bytes, bytes per packed query row) for Metal QSA selection.
/// Both arguments count compressed groups. The paged index is budgeted separately.
pub fn qsa_metal_workspace(topk: usize, max_groups: usize) -> (u64, u64) {
    if topk == 0 || max_groups <= topk {
        return (0, 0);
    }
    if topk <= MAX_STREAMING_TOPK {
        // Allow two FP32 tiles for scores, local indices and allocator headroom.
        // The running FP32 scores and U32 indices span the whole packed batch.
        (8 * SCORE_TILE_ELEMS as u64, 8 * topk as u64)
    } else {
        // Full sort needs scores, sorted indices, four sort scratch buffers,
        // partitions and a compact copy. At least one whole row must fit.
        let elems = SORT_TILE_ELEMS.max(max_groups) as u64;
        (elems.saturating_mul(32), (topk as u64).saturating_mul(4))
    }
}

/// Store newly completed groups before querying the same page table.
/// None means every causal key fits the budget, so ordinary Flash Attention
/// can consume the KV pages. The index cache is still needed on later steps.
#[allow(clippy::too_many_arguments)]
pub fn qsa_paged_groups_metal(
    q: &Tensor,
    groups: &Tensor,
    cache: &Tensor,
    pos: &Tensor,
    cu: Option<&Tensor>,
    table: &Tensor,
    ratio: usize,
    budget: usize,
    max_context: usize,
) -> Result<Option<Tensor>> {
    let (rows, heads, d) = q.dims3()?;
    let (blocks, gpd, cd) = cache.dims3()?;
    let (seqs, pages) = table.dims2()?;
    offsets(cu, rows, seqs)?;
    if d != cd
        || !(1..=128).contains(&d)
        || rows == 0
        || heads == 0
        || gpd == 0
        || ratio == 0
        || budget < ratio
        || table.dtype() != DType::U32
        || pos.dtype() != DType::I64
        || pos.dims() != [rows]
        || groups.dims() != [rows, d]
        || groups.dtype() != q.dtype()
        || cache.dtype() != q.dtype()
        || max_context == 0
        || max_context > u32::MAX as usize
        || max_context > pages * gpd * ratio
    {
        bail!("invalid Qwen4 paged index or selection budget");
    }
    let cols = max_context / ratio;
    let mut p = [
        seqs as u32,
        pages as u32,
        blocks as u32,
        gpd as u32,
        d as u32,
        ratio as u32,
        ty(q)?,
        heads as u32,
        0,
        cols as u32,
        0,
    ];
    dispatch(
        "q4_store",
        &p,
        &[Some(groups), Some(cache), Some(pos), cu, Some(table)],
        rows,
        1,
        d,
    )?;
    let k = budget / ratio;
    if cols <= k {
        return Ok(None);
    }

    // Four SIMD groups each score four adjacent keys. Both the physical page
    // and the K tile must start on a four-key boundary.
    let (kernel, keys_per_group, threads) = if heads == 4 && d == 128 && gpd % 4 == 0 {
        ("q4_scores_4x128", 16, 128)
    } else {
        ("q4_scores", 1, 32)
    };
    let mut score_tile = |start: usize, n: usize, k_start: usize, k_len: usize| -> Result<Tensor> {
        p[8] = start as u32;
        p[9] = k_len as u32;
        p[10] = k_start as u32;
        // Both kernels write every score, including masked columns.
        let scores = unsafe { Tensor::empty_((n, k_len), DType::F32, q.device())? };
        dispatch(
            kernel,
            &p,
            &[
                Some(q),
                Some(cache),
                Some(pos),
                cu,
                Some(table),
                Some(&scores),
            ],
            k_len.div_ceil(keys_per_group),
            n,
            threads,
        )?;
        Ok(scores)
    };

    // 2D tiled streaming top-k using radix selection + in-place threadgroup
    // bitonic merge (up to topk=2048 -> 32 KiB threadgroup memory). Keeps
    // temporary score buffers bounded to ~8 MiB even at million-token contexts
    // and avoids O(N log^2 N) full-row arg_sort_last_dim.
    if k <= MAX_STREAMING_TOPK {
        // The first chunk has more than k keys and writes every output pair
        // without reading the running buffers (running_k = 0).
        let running_scores = unsafe { Tensor::empty_((rows, k), DType::F32, q.device())? };
        let running_indices = unsafe { Tensor::empty_((rows, k), DType::U32, q.device())? };
        for (chunk_idx, k_start) in (0..cols).step_by(K_TILE).enumerate() {
            let k_len = K_TILE.min(cols - k_start);
            let tile = (SCORE_TILE_ELEMS / k_len).clamp(1, rows.min(256));
            let running_k = if chunk_idx == 0 { 0 } else { k };
            for start in (0..rows).step_by(tile) {
                let n = tile.min(rows - start);
                let scores = score_tile(start, n, k_start, k_len)?;
                let local_indices = if k_len > k {
                    let local_idx = unsafe { Tensor::empty_((n, k), DType::U32, q.device())? };
                    dispatch(
                        "q4_radix_topk",
                        &[k_len as u32, k as u32],
                        &[Some(&scores), Some(&local_idx)],
                        n,
                        1,
                        256,
                    )?;
                    Some(local_idx)
                } else {
                    None
                };
                let local_k = local_indices.as_ref().map_or(k_len, |_| k);
                let sort_len = (running_k + local_k).next_power_of_two();
                let smem_bytes =
                    sort_len * (std::mem::size_of::<f32>() + std::mem::size_of::<u32>());
                let run_scores_slice = running_scores.narrow(0, start, n)?;
                let run_indices_slice = running_indices.narrow(0, start, n)?;
                let local_buf = local_indices.as_ref().unwrap_or(&run_indices_slice);
                dispatch_with_smem(
                    "q4_merge_topk_chunk",
                    &[
                        k_len as u32,
                        k_start as u32,
                        k as u32,
                        running_k as u32,
                        local_k as u32,
                        sort_len as u32,
                        u32::from(local_indices.is_some()),
                    ],
                    &[
                        Some(&scores),
                        Some(local_buf),
                        Some(&run_scores_slice),
                        Some(&run_indices_slice),
                    ],
                    n,
                    1,
                    256,
                    smem_bytes,
                )?;
            }
        }
        return Ok(Some(running_indices));
    }

    // Fallback for custom topk > 2048: limit the temporary score matrix to ~4 MiB.
    let tile = (SORT_TILE_ELEMS / cols).clamp(1, 256);
    // Copy each tile immediately. Keeping narrow views or recycled oversized
    // buffers until a final cat can retain a full sort buffer for every tile.
    let selected = unsafe { Tensor::empty_((rows, k), DType::U32, q.device())? };
    for start in (0..rows).step_by(tile) {
        let n = tile.min(rows - start);
        let scores = score_tile(start, n, 0, cols)?;
        let indices = scores
            .arg_sort_last_dim(false)?
            .narrow(1, 0, k)?
            .contiguous()?;
        selected.slice_set(&indices, 0, start)?;
    }
    Ok(Some(selected))
}

/// Gather local GGUF heads from Candle's F32 Q8_0 result, or split an
/// already ordered projection. The order is built once by GgufQkvz::new.
pub(crate) fn try_gdn_unpack(
    qkvz: &Tensor,
    ba: &Tensor,
    value: usize,
    order: Option<&Tensor>,
) -> Result<Option<[Tensor; 4]>> {
    let (rows, stride) = qkvz.dims2()?;
    let total = order.map_or(stride, Tensor::elem_count);
    let (ba_rows, channels) = ba.dims2()?;
    let heads = channels / 2;
    let src_dtype = if order.is_some() {
        DType::F32
    } else {
        ba.dtype()
    };
    let dev = ba.device();
    let Ok(kind) = ty(ba) else {
        return Ok(None);
    };
    // A single ordered row is already four contiguous views.
    if !dev.is_metal()
        || rows == 0
        || (order.is_none() && rows == 1)
        || heads == 0
        || value == 0
        || value >= total
        || total > stride
        || ba_rows != rows
        || channels % 2 != 0
        || qkvz.dtype() != src_dtype
        || order.is_some_and(|ids| ids.dtype() != DType::U32 || ids.dims() != [total])
        || [qkvz, ba].iter().any(|t| {
            !t.is_contiguous() || !dev.same_device(t.device()) || t.elem_count() > u32::MAX as usize
        })
    {
        return Ok(None);
    }
    let width = total - value;
    // The grid covers every local column of both projections for each row.
    let alloc = |w| unsafe { Tensor::empty_((rows, w), ba.dtype(), dev) };
    let out = [alloc(width)?, alloc(value)?, alloc(heads)?, alloc(heads)?];
    dispatch(
        "q4_gdn_unpack",
        &[
            stride as u32,
            width as u32,
            value as u32,
            heads as u32,
            kind,
        ],
        &[
            Some(qkvz),
            Some(ba),
            order,
            Some(&out[0]),
            Some(&out[1]),
            Some(&out[2]),
            Some(&out[3]),
        ],
        total.max(heads).div_ceil(256),
        rows,
        256,
    )?;
    Ok(Some(out))
}

/// Fuse the three grouped norms and gate for 2048-wide Qwen4 streams.
pub fn try_ple_gate(
    key: &Tensor,
    value: &Tensor,
    query: &Tensor,
    norms: [&Tensor; 3],
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    let (tokens, groups, width) = query.dims3()?;
    let device = query.device();
    let dtype = query.dtype();
    let Ok(kind) = ty(query) else {
        return Ok(None);
    };
    if !device.is_metal()
        || width != 2048
        || tokens == 0
        || groups == 0
        || query.elem_count() > u32::MAX as usize
        || key.dims() != query.dims()
        || value.dims() != [tokens, width]
        || norms.iter().any(|w| w.dims() != [groups, width])
        || [key, value, query]
            .into_iter()
            .chain(norms)
            .any(|x| x.dtype() != dtype || !x.is_contiguous() || !device.same_device(x.device()))
    {
        return Ok(None);
    }
    let shape = (tokens, groups * width);
    // Each group writes all 2048 outputs to both tensors before either is read.
    let gated = unsafe { Tensor::empty_(shape, dtype, device)? };
    let conv = unsafe { Tensor::empty_(shape, dtype, device)? };
    let [wk, wq, wc] = norms;
    dispatch(
        "q4_ple_gate",
        &[groups as u32, kind, eps.to_bits()],
        &[key, value, query, wk, wq, wc, &gated, &conv].map(Some),
        tokens * groups,
        1,
        256,
    )?;
    Ok(Some((gated, conv)))
}

/// Apply the dilated taps and SiLU without committing speculative history.
pub fn try_ple_short_conv(
    input: &Tensor,
    weight: &Tensor,
    rows: usize,
    dilation: usize,
) -> Result<Option<Tensor>> {
    let Ok((width, taps)) = weight.dims2() else {
        return Ok(None);
    };
    let Ok(kind) = ty(input) else {
        return Ok(None);
    };
    let device = input.device();
    if !device.is_metal()
        || [rows, width, taps, dilation]
            .iter()
            .any(|&n| n == 0 || n > u32::MAX as usize)
        || input.dims() != [rows + (taps - 1) * dilation, width]
        || input.elem_count() > u32::MAX as usize
        || !input.is_contiguous()
        || weight.dtype() != DType::F32
        || !weight.is_contiguous()
        || !device.same_device(weight.device())
    {
        return Ok(None);
    }
    // The grid covers every channel in each output row.
    let y = unsafe { Tensor::empty_((rows, width), input.dtype(), device)? };
    dispatch(
        "q4_ple_short_conv",
        &[width as u32, taps as u32, dilation as u32, kind],
        &[Some(input), Some(weight), Some(&y)],
        width.div_ceil(128),
        rows,
        128,
    )?;
    Ok(Some(y))
}

pub fn ple_conv_update_slots(
    input: &Tensor,
    weights: &Tensor,
    state: &mut Tensor,
    slots: &Tensor,
    dilation: usize,
) -> Result<Tensor> {
    let (batch, c) = input.dims2()?;
    let (wc, k) = weights.dims2()?;
    let (capacity, len, sc) = state.dims3()?;
    if k == 0
        || dilation == 0
        || (k - 1).checked_mul(dilation) != Some(len)
        || c != wc
        || c != sc
        || state.dtype() != input.dtype()
        || weights.dtype() != DType::F32
        || slots.dtype() != DType::I64
        || slots.dims() != [batch]
    {
        bail!("invalid Qwen4 PLE state or weights");
    }
    let x = input.contiguous()?;
    let w = weights.contiguous()?;
    let y = x.zeros_like()?;
    dispatch(
        "q4_ple",
        &[
            c as u32,
            k as u32,
            dilation as u32,
            len as u32,
            ty(input)?,
            capacity as u32,
        ],
        &[Some(&x), Some(&w), Some(state), Some(slots), Some(&y)],
        c.div_ceil(128),
        batch,
        128,
    )?;
    Ok(y)
}

pub(crate) fn cache_kind(k: &Tensor, v: &Tensor, kv: usize, d: usize) -> Result<u32> {
    let (blocks, page, h, width) = k.dims4()?;
    if blocks == 0
        || page == 0
        || kv == 0
        || kv != h
        || d == 0
        || d % 32 != 0
        || d > 256
        || v.dims() != k.dims()
        || v.dtype() != k.dtype()
        || !k.is_contiguous()
        || !v.is_contiguous()
    {
        bail!("invalid paged attention KV cache shape or type");
    }
    if k.dtype() == DType::U8 && width == d / 32 * 34 {
        return Ok(3);
    }
    if width != d {
        bail!("unexpected KV cache head width {width}");
    }
    ty(k)
}

#[cfg(feature = "metal-flash")]
pub(crate) fn store_q8_0(
    k: &Tensor,
    v: &Tensor,
    kc: &Tensor,
    vc: &Tensor,
    slots: &Tensor,
) -> Result<()> {
    let (rows, h, d) = k.dims3()?;
    if cache_kind(kc, vc, h, d)? != 3
        || v.dims() != k.dims()
        || k.dtype() != v.dtype()
        || slots.dtype() != DType::I64
        || slots.dims() != [rows]
    {
        bail!("invalid Q8_0 KV store");
    }
    dispatch(
        "flash_store_q8_0",
        &[
            (h * d / 32) as u32,
            (kc.dim(0)? * kc.dim(1)?) as u32,
            ty(k)?,
        ],
        &[Some(k), Some(v), Some(kc), Some(vc), Some(slots)],
        h * d / 32,
        rows,
        32,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn indexed(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    table: &Tensor,
    lens: &Tensor,
    cu: Option<&Tensor>,
    selection: Option<(&Tensor, &Tensor, usize)>,
    kv: usize,
    scale: f32,
    window: usize,
    cap: f32,
) -> Result<Tensor> {
    let (rows, heads, d) = q.dims3()?;
    let (seqs, pages) = table.dims2()?;
    let ct = cache_kind(k, v, kv, d)?;
    offsets(cu, rows, seqs)?;
    if heads == 0
        || heads % kv != 0
        || table.dtype() != DType::U32
        || lens.dtype() != DType::U32
        || lens.dims() != [seqs]
        || pages == 0
        || seqs == 0
    {
        bail!("invalid indexed attention metadata");
    }
    let (groups, positions, topk, ratio) = if let Some((groups, pos, ratio)) = selection {
        let (n, topk) = groups.dims2()?;
        if groups.dtype() != DType::U32
            || topk == 0
            || n != rows
            || pos.dims() != [rows]
            || !matches!(pos.dtype(), DType::U32 | DType::I64)
            || ratio == 0
            || k.dim(1)? % ratio != 0
        {
            bail!("invalid QSA group selection or positions");
        }
        (
            Some(groups.contiguous()?),
            Some(pos.to_dtype(DType::U32)?.contiguous()?),
            topk,
            ratio,
        )
    } else {
        (None, None, 0, 1)
    };
    let q = q.contiguous()?;
    let y = q.zeros_like()?;
    let p = [
        heads as u32,
        kv as u32,
        d as u32,
        k.dim(1)? as u32,
        pages as u32,
        k.dim(0)? as u32,
        seqs as u32,
        topk as u32,
        ratio as u32,
        ty(&q)?,
        ct,
        window as u32,
        scale.to_bits(),
        cap.to_bits(),
        u32::from(cu.is_some()),
    ];
    dispatch(
        match (d, ct) {
            (128, 0) => "flash_indexed_f16_128",
            (128, 1) => "flash_indexed_bf16_128",
            (128, 2) => "flash_indexed_f32_128",
            (128, 3) => "flash_indexed_q8_128",
            (256, 0) => "flash_indexed_f16_256",
            (256, 1) => "flash_indexed_bf16_256",
            (256, 2) => "flash_indexed_f32_256",
            (256, 3) => "flash_indexed_q8_256",
            _ => "flash_indexed",
        },
        &p,
        &[
            Some(&q),
            Some(k),
            Some(v),
            Some(table),
            Some(lens),
            // Metal requires bound buffers even when the kernel skips them.
            Some(cu.unwrap_or(lens)),
            Some(groups.as_ref().unwrap_or(lens)),
            Some(positions.as_ref().unwrap_or(lens)),
            Some(&y),
        ],
        rows,
        heads,
        128,
    )?;
    Ok(y)
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_sparse_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    groups: &Tensor,
    pos: &Tensor,
    table: &Tensor,
    lens: &Tensor,
    cu: Option<&Tensor>,
    ks: Option<&Tensor>,
    vs: Option<&Tensor>,
    abs: Option<&Tensor>,
    quant: Option<&Tensor>,
    kv: usize,
    ratio: usize,
    scale: f32,
    prefill: bool,
) -> Result<Tensor> {
    if ks.is_some() || vs.is_some() || abs.is_some() || quant.is_some() || prefill != cu.is_some() {
        bail!("Metal QSA expects native or Q8_0 KV pages and matching prefill offsets");
    }
    indexed(
        query,
        key,
        value,
        table,
        lens,
        cu,
        Some((groups, pos, ratio)),
        kv,
        scale,
        0,
        0.,
    )
}

pub fn hc_write(
    x: &Tensor,
    block: &Tensor,
    gate: &Tensor,
    hc: usize,
    hidden: usize,
) -> Result<Tensor> {
    let (rows, width) = x.dims2()?;
    if hc == 0
        || hidden == 0
        || hc.checked_mul(hidden) != Some(width)
        || block.dims() != [rows, hidden]
        || gate.dims() != [rows, hc]
        || x.dtype() != block.dtype()
        || x.dtype() != gate.dtype()
    {
        bail!("invalid hyper-connection residual or injection");
    }
    // One thread writes each residual element, including the last partial group.
    let out = unsafe { Tensor::empty_(x.shape(), x.dtype(), x.device())? };
    dispatch(
        "q4_hc_write",
        &[x.elem_count() as u32, hc as u32, hidden as u32, ty(x)?],
        &[
            Some(&x.contiguous()?),
            Some(&block.contiguous()?),
            Some(&gate.contiguous()?),
            Some(&out),
        ],
        x.elem_count().div_ceil(256),
        1,
        256,
    )?;
    Ok(out)
}

pub(crate) fn gdn_sigmoid(x: &Tensor, z: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    // The caller checks the head width and both input lengths. No padding.
    let out = unsafe { Tensor::empty_(x.shape(), x.dtype(), x.device())? };
    let xg = x.to_dtype(DType::F32)?.reshape(((), 128))?;
    let sum = xg.sqr()?.sum_keepdim(1)?;
    let rms = ((sum / 128.)? + eps)?.sqrt()?;
    dispatch(
        "q4_gdn_sigmoid",
        &[ty(x)?, ty(z)?, ty(w)?],
        &[Some(x), Some(z), Some(w), Some(&rms), Some(&out)],
        x.elem_count() / 128,
        1,
        128,
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fused_hc_and_gdn_match_candle() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let mut seed = 45u32;
        let mut data = |n| {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    seed as i32 as f32 / 1e9
                })
                .collect::<Vec<_>>()
        };
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let x = Tensor::from_vec(data(64 * 512), (64, 512), &dev)?.to_dtype(dtype)?;
            let z = Tensor::from_vec(data(64 * 512), (64, 512), &dev)?.to_dtype(dtype)?;
            let w = Tensor::from_vec(data(128), 128, &dev)?.to_dtype(dtype)?;
            let cpu = |t: &Tensor| t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
            if dtype != DType::F32 {
                let gate = z.narrow(1, 0, 4)?.contiguous()?;
                let b = z.narrow(1, 4, 128)?.contiguous()?;
                let add = b
                    .unsqueeze(1)?
                    .broadcast_mul(&gate.unsqueeze(2)?)?
                    .flatten_from(1)?;
                let y = hc_write(&x, &b, &gate, 4, 128)?;
                assert_eq!(cpu(&y)?, cpu(&(&x + add)?)?);
            }
            // A zero bias selects the original, unfused Candle implementation.
            let expected = crate::gdn::gated_rmsnorm_sigmoid_mul(
                &x,
                &z,
                &w,
                Some(&w.zeros_like()?),
                1e-6,
                128,
            )?;
            let y = crate::gdn::gated_rmsnorm_sigmoid_mul(&x, &z, &w, None, 1e-6, 128)?;
            let diff = cpu(&y)?
                .iter()
                .zip(cpu(&expected)?)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(diff, 0, "GDN dtype {dtype:?}");
        }
        Ok(())
    }

    #[test]
    fn packed_index_carries_tail_across_chunks() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let w = Tensor::ones(4, DType::F32, &dev)?;
        let cos = Tensor::zeros((8, 1), DType::F32, &dev)?;
        let sin = Tensor::ones((8, 1), DType::F32, &dev)?;
        let slots = Tensor::new(&[2i64, 0], &dev)?;
        let state = Tensor::zeros((3, 4), DType::F32, &dev)?;
        let x = Tensor::new(
            &[
                [1f32, 2., 3., 4., 1., 2., 0., 0.],
                [2., 3., 4., 5., 2., 1., 0., 0.],
                [1., 2., 3., 4., 0., 0., 1., 1.],
            ],
            &dev,
        )?;
        let pos = Tensor::new(&[0i64, 1, 0], &dev)?;
        let cu = Tensor::new(&[0u32, 2, 3], &dev)?;
        let (q, g) = crate::qwen4::qsa_prepare_packed(
            &x,
            &w,
            &w,
            &cos,
            &sin,
            &pos,
            Some(&cu),
            &slots,
            &state,
            1,
            1,
            2,
            0.,
            false,
        )?;
        assert_eq!(state.to_vec2::<f32>()?[0], [0., 0., 1., 1.]);
        let q = q.to_vec3::<f32>()?;
        for (a, b) in q[0][0].iter().zip([-2., 1., 3., 4.]) {
            assert!((a - b / 7.5f32.sqrt()).abs() < 1e-5);
        }
        let g = g.to_vec2::<f32>()?;
        assert!(g[0].iter().all(|&v| v == 0.));
        assert!((g[1][1] - 2f32.sqrt()).abs() < 1e-5);
        let (_, g) = crate::qwen4::qsa_prepare_packed(
            &x.narrow(0, 0, 2)?,
            &w,
            &w,
            &cos,
            &sin,
            &Tensor::new(&[2i64, 1], &dev)?,
            None,
            &slots,
            &state,
            1,
            1,
            2,
            0.,
            true,
        )?;
        let g = g.to_vec2::<f32>()?;
        for (a, b) in g[1].iter().zip([-1., 2., 1., 1.]) {
            assert!((a - b / 1.75f32.sqrt()).abs() < 1e-5);
        }
        assert_eq!(state.to_vec2::<f32>()?[2], [1., 2., 0., 0.]);
        Ok(())
    }

    #[test]
    fn masked_index_outputs_are_zero() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let pos = Tensor::new(&[2i64, 3, 4, -1], &dev)?;
        let slots = Tensor::new(&[0i64, -1, 1, 2], &dev)?;
        let pending = Tensor::zeros((3, 128), DType::F32, &dev)?;
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let x = Tensor::ones((4, 384), dtype, &dev)?;
            let w = Tensor::ones(128, dtype, &dev)?;
            let cos = Tensor::ones((4, 16), dtype, &dev)?;
            let (q, groups) = qsa_prepare_packed_with_history(
                &x,
                &w,
                &w,
                &cos,
                &cos.zeros_like()?,
                &pos,
                None,
                &slots,
                &pending,
                2,
                1,
                4,
                1e-6,
                false,
                None,
            )?;
            let zero = |t: Tensor| t.to_dtype(DType::F32)?.abs()?.max_all()?.to_scalar::<f32>();
            assert_eq!(zero(groups)?, 0.);
            assert_eq!(zero(q.narrow(0, 2, 2)?)?, 0.);
            assert!(zero(q.narrow(0, 0, 2)?)? > 0.9);
        }
        Ok(())
    }

    #[test]
    fn sparse_verify_matches_cpu_softmax_with_partial_groups() -> Result<()> {
        let dev = Device::new_metal(0)?;
        // Eight proposals, two query heads, one KV head. Skip the first
        // three groups, select 512, then include only the causal partial tail.
        let pages = Tensor::arange(0u32, 33, &dev)?.reshape((1, 33))?;
        let groups = Tensor::arange(3u32, 515, &dev)?
            .reshape((1, 512))?
            .repeat((8, 1))?;
        let pos = Tensor::arange(2064i64, 2072, &dev)?;
        let lens = Tensor::new(&[2072u32], &dev)?;
        let cu = Tensor::new(&[0u32, 8], &dev)?;
        for dtype in [DType::F16, DType::BF16] {
            let q = Tensor::rand(-1f32, 1., (8, 2, 256), &dev)?.to_dtype(dtype)?;
            let k = Tensor::rand(-1f32, 1., (33, 64, 1, 256), &dev)?.to_dtype(dtype)?;
            let v = Tensor::rand(-1f32, 1., k.shape(), &dev)?.to_dtype(dtype)?;
            let y = qsa_sparse_attention(
                &q,
                &k,
                &v,
                &groups,
                &pos,
                &pages,
                &lens,
                Some(&cu),
                None,
                None,
                None,
                None,
                1,
                4,
                0.0625,
                true,
            )?;
            let cpu = |t: &Tensor| t.to_dtype(DType::F32)?.reshape(((), 256))?.to_vec2::<f32>();
            let (k, v) = (cpu(&k)?, cpu(&v)?);
            let mut peak = 0f64;
            for (i, (q, y)) in cpu(&q)?.iter().zip(cpu(&y)?).enumerate() {
                let end = 2065 + i / 2;
                let mut sum = 0.;
                let mut out = [0f64; 256];
                for t in (12..2060).chain(end / 4 * 4..end) {
                    let dot = q
                        .iter()
                        .zip(&k[t])
                        .map(|(&a, &b)| a as f64 * b as f64)
                        .sum::<f64>();
                    let weight = (dot / 16.).exp();
                    sum += weight;
                    for (o, &val) in out.iter_mut().zip(&v[t]) {
                        *o += weight * val as f64;
                    }
                }
                for (value, actual) in out.iter().zip(y) {
                    assert!(actual.is_finite());
                    peak = peak.max((value / sum - actual as f64).abs());
                }
            }
            eprintln!("sparse verify {dtype:?} max absolute error {peak:.8}");
            assert!(
                peak < if dtype == DType::F16 {
                    0.000062
                } else {
                    0.00049
                }
            );
        }
        Ok(())
    }

    #[test]
    fn paged_selection_respects_prompt_boundaries() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let table = Tensor::new(&[[2u32, 0], [1, 0]], &dev)?;
        let cu = Tensor::new(&[0u32, 6, 8], &dev)?;
        let pos = Tensor::new(&[0i64, 1, 2, 3, 4, 5, 0, 1], &dev)?;
        let cache = Tensor::zeros((3, 2, 1), DType::F32, &dev)?;
        let q = Tensor::ones((8, 2, 1), DType::F32, &dev)?;
        let keys = Tensor::new(&[0f32, 1., 0., 3., 0., 2., 0., 9.], &dev)?.reshape((8, 1))?;
        assert!(
            qsa_paged_groups_metal(&q, &keys, &cache, &pos, Some(&cu), &table, 2, 6, 6)?.is_none()
        );
        assert_eq!(
            cache.flatten_all()?.to_vec1::<f32>()?,
            [2., 0., 9., 0., 1., 3.]
        );
        let ids = qsa_paged_groups_metal(&q, &keys, &cache, &pos, Some(&cu), &table, 2, 4, 6)?
            .unwrap()
            .to_vec2::<u32>()?;
        assert_eq!(ids[1][0], 0);
        assert_eq!(ids[3], [1, 0]);
        assert_eq!(ids[5], [1, 2]);
        assert_eq!(ids[7][0], 0);
        Ok(())
    }

    #[test]
    fn four_head_scores_match_scalar_across_tiles_and_pages() -> Result<()> {
        let dev = Device::new_metal(0)?;
        // Cross both tile boundaries and end in the middle of a four-key vector.
        let (rows, cols, groups) = (257usize, K_TILE + 3, 8usize);
        let pages = cols.div_ceil(groups);
        let cu = Tensor::new(&[0u32, 128, rows as u32], &dev)?;
        let positions = (0..rows)
            .map(|r| match r {
                0 => -1,
                256 => (cols * 4) as i64,
                _ => (4 * ((r * 97) % cols)) as i64,
            })
            .collect::<Vec<_>>();
        let pos = Tensor::from_vec(positions, rows, &dev)?;
        let table: Vec<u32> = (0..pages as u32).chain((0..pages as u32).rev()).collect();
        // One key per page forces the scalar kernel with identical physical keys.
        let scalar: Vec<u32> = table
            .iter()
            .flat_map(|&p| (0..groups as u32).map(move |g| p * groups as u32 + g))
            .collect();
        let table = Tensor::from_vec(table, (2, pages), &dev)?;
        let scalar = Tensor::from_vec(scalar, (2, pages * groups), &dev)?;
        let data = |n: usize| {
            (0..n)
                .map(|i| ((i * 17 + i / 131) % 23) as f32 - 11.)
                .collect::<Vec<_>>()
        };
        let q = Tensor::from_vec(data(rows * 512), (rows, 4, 128), &dev)?;
        let cache = Tensor::from_vec(data(pages * groups * 128), (pages, groups, 128), &dev)?;
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let q = q.to_dtype(dtype)?;
            let cache = cache.to_dtype(dtype)?;
            let keys = Tensor::zeros((rows, 128), dtype, &dev)?;
            let select = |cache: &Tensor, table: &Tensor| -> Result<Vec<Vec<u32>>> {
                qsa_paged_groups_metal(
                    &q,
                    &keys,
                    cache,
                    &pos,
                    Some(&cu),
                    table,
                    4,
                    2048,
                    cols * 4 + 1,
                )?
                .unwrap()
                .to_vec2()
            };
            let expected = select(&cache.reshape((pages * groups, 1, 128))?, &scalar)?;
            let actual = select(&cache, &table)?;
            for r in 0..rows {
                assert_eq!(actual[r], expected[r], "{dtype:?} row {r}");
            }
        }
        Ok(())
    }

    #[test]
    fn large_topk_copies_each_sort_tile_into_the_output() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let (rows, cols, k) = (257usize, 4097usize, MAX_STREAMING_TOPK + 1);
        let q = Tensor::ones((rows, 1, 1), DType::F32, &dev)?;
        let keys = Tensor::zeros((rows, 1), DType::F32, &dev)?;
        let cache = Tensor::arange(0u32, cols as u32, &dev)?
            .to_dtype(DType::F32)?
            .reshape((1, cols, 1))?;
        let pos = Tensor::from_vec(vec![(cols * 4 - 2) as i64; rows], rows, &dev)?;
        let cu = Tensor::new(&[0u32, rows as u32], &dev)?;
        let table = Tensor::new(&[[0u32]], &dev)?;
        let result = qsa_paged_groups_metal(
            &q,
            &keys,
            &cache,
            &pos,
            Some(&cu),
            &table,
            4,
            k * 4,
            cols * 4,
        )?
        .unwrap()
        .to_vec2::<u32>()?;
        let expected: Vec<_> = (0..cols as u32 - 1).rev().take(k).collect();
        for row in result {
            assert_eq!(row, expected);
        }
        Ok(())
    }

    #[test]
    fn paged_selection_streaming_long_context_matches_reference() -> Result<()> {
        let dev = Device::new_metal(0)?;
        // 16500 groups > 2 * K_TILE (8192) -> 3 K-chunks with final tail chunk
        // k_len = 116 < topk (512), exercising both radix top-k and direct-tail merge.
        let ratio = 4usize;
        let page_groups = 16usize;
        let total_groups = 16_500usize;
        let total_pages = total_groups.div_ceil(page_groups);
        let head_dim = 4usize;
        let heads = 2usize;
        let budget = 512 * ratio; // topk = 512
        let topk = budget / ratio;

        // Deterministic per-group keys with intentional score ties and unique peaks
        // scattered across all 3 K-chunks (including the short tail chunk).
        let mut cache_data = vec![0f32; total_pages * page_groups * head_dim];
        let mut key_score = vec![0f32; total_groups];
        for g in 0..total_groups {
            // Physical page permutation to verify page-table indirection
            let page = g / page_groups;
            let phys = total_pages - 1 - page;
            let within = g % page_groups;
            let v = if g % 97 == 0 {
                5.0 + (g as f32) * 1e-5
            } else if g % 31 == 0 {
                2.0 // exact tie across chunks!
            } else {
                ((g * 37) % 100) as f32 * 0.01
            };
            cache_data[(phys * page_groups + within) * head_dim] = v;
            key_score[g] = v;
        }
        let cache = Tensor::from_vec(
            cache_data,
            (total_pages, page_groups, head_dim),
            &dev,
        )?;
        let table_vec: Vec<u32> = (0..total_pages)
            .map(|p| (total_pages - 1 - p) as u32)
            .collect();
        let table = Tensor::from_vec(table_vec, (1, total_pages), &dev)?;

        // Query rows covering: negative pos, < topk visible, chunk-0 boundary,
        // chunk-1 boundary, and full 16,500-group visibility.
        let pos_vec: Vec<i64> = vec![
            -2,
            11,                                     // 3 visible groups (< topk)
            (8192 * ratio - 1) as i64,              // exact end of chunk 0
            (10_000 * ratio - 1) as i64,            // mid chunk 1
            (total_groups * ratio - 1) as i64,      // full context incl. tail chunk
        ];
        let rows = pos_vec.len();
        let pos = Tensor::from_vec(pos_vec.clone(), (rows,), &dev)?;
        let cu = Tensor::new(&[0u32, rows as u32], &dev)?;
        let mut q_data = vec![0f32; rows * heads * head_dim];
        for r in 0..rows {
            for h in 0..heads {
                q_data[(r * heads + h) * head_dim] = 1.0;
            }
        }
        let q = Tensor::from_vec(q_data, (rows, heads, head_dim), &dev)?;
        // Dummy groups tensor with pos values that don't overwrite cache (we only
        // care about selection here; re-write exact same key values at completed slots).
        let mut g_data = vec![0f32; rows * head_dim];
        for (r, &p) in pos_vec.iter().enumerate() {
            if p >= 0 && ((p + 1) as usize) % ratio == 0 {
                let g = ((p + 1) as usize) / ratio - 1;
                if g < total_groups {
                    g_data[r * head_dim] = key_score[g];
                }
            }
        }
        let groups_t = Tensor::from_vec(g_data, (rows, head_dim), &dev)?;

        let actual = qsa_paged_groups_metal(
            &q,
            &groups_t,
            &cache,
            &pos,
            Some(&cu),
            &table,
            ratio,
            budget,
            total_groups * ratio,
        )?
        .unwrap()
        .to_vec2::<u32>()?;

        // Exact CPU reference with identical (score desc, group asc) ordering.
        for (r, &p) in pos_vec.iter().enumerate() {
            let visible = if p < 0 {
                0usize
            } else {
                ((p + 1) as usize / ratio).min(total_groups)
            };
            let mut scored: Vec<(f32, u32)> = (0..total_groups)
                .map(|g| {
                    let s = if g < visible {
                        // heads * relu(1.0 * v) * rsqrt(head_dim)
                        (heads as f32) * key_score[g].max(0.0) / (head_dim as f32).sqrt()
                    } else {
                        f32::NEG_INFINITY
                    };
                    (s, g as u32)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let expected: Vec<u32> = scored.into_iter().take(topk).map(|(_, i)| i).collect();
            assert_eq!(actual[r], expected, "Metal streaming top-k mismatch on row {r} (pos={p})");
        }
        Ok(())
    }

    #[test]
    fn ple_dilated_history_uses_request_slots() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let mut state = Tensor::arange(0f32, 12., &dev)?.reshape((3, 4, 1))?;
        let w = Tensor::new(&[[1f32, 2., -1.]], &dev)?;
        let x = Tensor::new(&[[24f32], [3.], [5.]], &dev)?;
        let slots = Tensor::new(&[2i64, 0, -1], &dev)?;
        let y = ple_conv_update_slots(&x, &w, &mut state, &slots, 2)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (&a, b) in y.iter().zip([4f32, 1., 0.]) {
            assert!((a - b / (1. + (-b).exp())).abs() < 1e-5);
        }
        assert_eq!(
            state.flatten_all()?.to_vec1::<f32>()?,
            [1., 2., 3., 3., 4., 5., 6., 7., 9., 10., 11., 24.]
        );
        Ok(())
    }

    #[cfg(feature = "metal-flash")]
    #[test]
    fn q8_cache_matches_ggml_bytes_and_causal_gqa() -> Result<()> {
        use candle_core::quantized::{GgmlDType, QTensor};
        let dev = Device::new_metal(0)?;
        let slots = Tensor::new(&[4i64, 5, 0, 1, 2, 3, -1], &dev)?;
        let kc = Tensor::zeros((3, 2, 1, 34), DType::U8, &dev)?;
        let vc = kc.zeros_like()?;
        let mut decoded = vec![];
        let mut inputs = vec![];
        let mut packed = vec![];
        for seed in [5usize, 11] {
            let data = (0..7 * 32)
                .map(|i| {
                    if i < 32 {
                        0.
                    } else {
                        ((i * seed % 113) as f32 - 56.) / 64.
                    }
                })
                .collect::<Vec<_>>();
            let x = Tensor::from_vec(data, (7, 1, 32), &Device::Cpu)?;
            let qt = QTensor::quantize(&x, GgmlDType::Q8_0)?;
            packed.push(qt.data()?.into_owned());
            decoded.push(
                qt.dequantize(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
            );
            inputs.push(x.to_device(&dev)?);
        }
        store_q8_0(&inputs[0], &inputs[1], &kc, &vc, &slots)?;
        for (t, expected) in [&kc, &vc].iter().zip(packed) {
            let bytes = t.flatten_all()?.to_vec1::<u8>()?;
            for (phys, logical) in [2, 3, 4, 5, 0, 1].into_iter().enumerate() {
                assert_eq!(
                    &bytes[34 * phys..34 * (phys + 1)],
                    &expected[34 * logical..34 * (logical + 1)]
                );
            }
        }
        let table = Tensor::new(&[[2u32, 0], [1, 0]], &dev)?;
        let lens = Tensor::new(&[4u32, 2], &dev)?;
        let cu = Tensor::new(&[0u32, 2, 3], &dev)?;
        let q = inputs[1].narrow(0, 1, 6)?.reshape((3, 2, 32))?;
        let result = indexed(
            &q,
            &kc,
            &vc,
            &table,
            &lens,
            Some(&cu),
            None,
            1,
            0.125,
            0,
            0.,
        )?
        .to_vec3::<f32>()?;
        let query = q.to_vec3::<f32>()?;
        for (r, range) in [0..3, 0..4, 4..6].into_iter().enumerate() {
            for h in 0..2 {
                let prob = range
                    .clone()
                    .map(|i| {
                        let dot = (0..32)
                            .map(|j| query[r][h][j] * decoded[0][32 * i + j])
                            .sum::<f32>();
                        (dot * 0.125).exp()
                    })
                    .collect::<Vec<_>>();
                for j in 0..32 {
                    let expected = range
                        .clone()
                        .zip(&prob)
                        .map(|(i, p)| p * decoded[1][32 * i + j])
                        .sum::<f32>()
                        / prob.iter().sum::<f32>();
                    assert!((result[r][h][j] - expected).abs() < 2e-6);
                }
            }
        }
        let decode = Tensor::cat(&[q.narrow(0, 1, 1)?, q.narrow(0, 2, 1)?], 0)?;
        let groups = Tensor::new(&[[0u32, 1], [0, 1]], &dev)?;
        let pos = Tensor::new(&[3i64, 1], &dev)?;
        let y = indexed(
            &decode,
            &kc,
            &vc,
            &table,
            &lens,
            None,
            Some((&groups, &pos, 2)),
            1,
            0.125,
            0,
            0.,
        )?;
        assert_eq!(y.to_vec3::<f32>()?, &result[1..]);
        Ok(())
    }
}

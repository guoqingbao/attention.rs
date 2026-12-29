//! Metal dispatch for FERMV510. The public API checks layouts and sizes in
//! neutrino2.rs. Preserve view offsets, particularly for each visit's history.
use super::{check, Pages, Trellis};
use candle_core::{DType, Result, Storage, Tensor};
use metal::MTLSize;

fn launch(
    name: &str,
    tensors: &[&Tensor],
    params: &[u32],
    groups: (usize, usize, usize),
    threads: usize,
) -> Result<()> {
    let dev = tensors[0].device().as_metal_device()?;
    let pipeline = crate::metal_kernels::Kernels::default()
        .load_pipeline(dev.device(), name.to_owned())
        .map_err(candle_core::Error::wrap)?;
    let guard = dev.command_encoder()?;
    let enc = guard.as_ref();
    enc.set_compute_pipeline_state(&pipeline);
    for (i, t) in tensors.iter().enumerate() {
        let (storage, layout) = t.storage_and_layout();
        let Storage::Metal(s) = &*storage else {
            candle_core::bail!("Expected Metal buffer for {name}")
        };
        let offset = layout.start_offset() * t.dtype().size_in_bytes();
        enc.set_buffer(i as u64, Some(s.buffer()), offset as u64);
    }
    if !params.is_empty() {
        enc.set_bytes(
            tensors.len() as u64,
            std::mem::size_of_val(params) as u64,
            params.as_ptr().cast(),
        );
    }
    let (x, y, z) = groups;
    enc.dispatch_thread_groups(
        MTLSize::new(x as u64, y as u64, z as u64),
        MTLSize::new(threads as u64, 1, 1),
    );
    Ok(())
}

pub(super) fn expert(w: &Trellis, x: &Tensor, ids: &Tensor, d: usize, n: usize) -> Result<Tensor> {
    let tmp = unsafe { Tensor::empty_(x.shape(), DType::F32, x.device())? };
    let out = unsafe { Tensor::empty_((8 * n, 2304), DType::F32, x.device())? };
    launch(
        "n2_rotate",
        &[x, &w.rot.sign, &w.rot.q, &tmp],
        &[],
        (x.dim(0)?, 1, 1),
        d / 9,
    )?;
    // One padded group per expert plus a bucket for invalid route IDs.
    // No count readback or CPU synchronization on the prefill path.
    let (kernel, groups, routes) = if n >= 64 {
        let groups = 2 * n + 129;
        let routes = unsafe { Tensor::empty_((groups, 4), DType::U32, x.device())? };
        launch(
            "n2_routes",
            &[ids, &routes],
            &[(8 * n) as u32],
            (1, 1, 1),
            256,
        )?;
        ("n2_grouped", groups, routes)
    } else {
        ("n2_expert", 8 * n, ids.clone())
    };
    launch(
        kernel,
        &[&tmp, ids, &w.data, &w.info, &w.alpha, &w.lut, &out, &routes],
        &[d as u32],
        (2304 / 4, groups, 1),
        128,
    )?;
    Ok(out)
}

pub fn fused_sigmoid_topk(
    x: &Tensor,
    bias: Option<&Tensor>,
    topk: usize,
) -> Result<(Tensor, Tensor)> {
    let n = x.dim(0)?;
    if topk != 8 || !(1..=131072).contains(&n) {
        candle_core::bail!("Neutrino2 requires eight routes per token")
    }
    check(x, x, DType::F32, &[n, 128])?;
    if let Some(b) = bias {
        check(b, x, DType::F32, &[128])?;
    }
    let weights = unsafe { Tensor::empty_((n, 8), DType::F32, x.device())? };
    let ids = unsafe { Tensor::empty_((n, 8), DType::U32, x.device())? };
    launch(
        "n2_topk",
        &[x, bias.unwrap_or(x), &weights, &ids],
        &[bias.is_some() as u32],
        (n, 1, 1),
        32,
    )?;
    Ok((weights, ids))
}

pub(super) fn situ(x: &Tensor, weights: &Tensor, n: usize) -> Result<Tensor> {
    let out = unsafe { Tensor::empty_((n, 1152), DType::F32, x.device())? };
    launch("n2_situ", &[x, weights, &out], &[], (9 * n, 1, 1), 128)?;
    Ok(out)
}

pub(super) fn kv_conv(
    k: &Tensor,
    v: &Tensor,
    weights: &[Tensor],
    kd: Option<&Tensor>,
    vd: Option<&Tensor>,
    history: &Tensor,
    n: usize,
) -> Result<(Tensor, Tensor)> {
    let ko = unsafe { Tensor::empty_((n, 1024), DType::F32, k.device())? };
    let vo = unsafe { Tensor::empty_((n, 1024), DType::F32, k.device())? };
    launch(
        "n2_kv_conv",
        &[
            k,
            v,
            &weights[0],
            &weights[1],
            kd.unwrap_or(&weights[0]),
            vd.unwrap_or(&weights[1]),
            history,
            &ko,
            &vo,
        ],
        &[n as u32, kd.is_some() as u32],
        (16, 1, 1),
        128,
    )?;
    Ok((ko, vo))
}

pub(super) fn post_conv(
    x: &Tensor,
    weight: &Tensor,
    history: &Tensor,
    residual: Option<&Tensor>,
    moe: bool,
    n: usize,
) -> Result<Tensor> {
    let out = unsafe { Tensor::empty_((n, 2304), DType::F32, x.device())? };
    launch(
        "n2_post_conv",
        &[x, weight, history, residual.unwrap_or(weight), &out],
        &[n as u32, moe as u32, residual.is_some() as u32],
        (18, 1, 1),
        128,
    )?;
    Ok(out)
}

pub(super) fn softcap(x: &Tensor) -> Result<Tensor> {
    let out = unsafe { Tensor::empty_(x.shape(), DType::F32, x.device())? };
    let n = x.elem_count();
    launch(
        "n2_softcap",
        &[x, &out],
        &[n as u32],
        (n.div_ceil(256), 1, 1),
        256,
    )?;
    Ok(out)
}

pub(super) fn mix(
    blocks: &[Tensor],
    cur: &Tensor,
    query: &Tensor,
    n: usize,
    nq: usize,
) -> Result<Tensor> {
    let out = unsafe { Tensor::empty_((nq, n, 2304), DType::F32, cur.device())? };
    let mut args = [cur, cur, cur, cur, cur, query, &out];
    for (slot, t) in args.iter_mut().zip(blocks) {
        *slot = t;
    }
    launch(
        "n2_mix",
        &args,
        &[(blocks.len() + 1) as u32, n as u32],
        (n, nq, 1),
        256,
    )?;
    Ok(out)
}

pub(super) fn prepare(x: &Tensor, msg: &Tensor, n: usize) -> Result<Tensor> {
    let out = unsafe { Tensor::empty_((n, 4608), DType::F32, x.device())? };
    launch("n2_prepare", &[x, msg, &out], &[], (2 * n, 1, 1), 256)?;
    Ok(out)
}

pub(super) fn control(
    x: &Tensor,
    msg: &Tensor,
    gate: &Tensor,
    norm: &Tensor,
    n: usize,
) -> Result<Tensor> {
    let out = unsafe { Tensor::empty_(x.shape(), DType::F32, x.device())? };
    launch(
        "n2_control",
        &[x, msg, gate, norm, &out],
        &[],
        (n, 1, 1),
        256,
    )?;
    Ok(out)
}

pub(super) fn heads(
    qrg: &Tensor,
    k: &Tensor,
    v: &Tensor,
    qs: &Tensor,
    rs: &Tensor,
    n: usize,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    let alloc = |width: usize| unsafe { Tensor::empty_((n, width), DType::F32, qrg.device()) };
    let (qo, ko, vo, ro) = (alloc(3072)?, alloc(1024)?, alloc(1024)?, alloc(384)?);
    launch(
        "n2_heads",
        &[qrg, k, v, qs, rs, &qo, &ko, &vo, &ro],
        &[],
        (n, 64, 1),
        32,
    )?;
    Ok((qo, ko, vo, ro))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attention(
    p: &Pages,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    r: &Tensor,
    table: &Tensor,
    sink: &Tensor,
    qrg: &Tensor,
    cache: &(Tensor, Tensor),
    full: bool,
    q8: bool,
) -> Result<Tensor> {
    let args = [p.bs as u32, p.start as u32, q8 as u32, full as u32];
    launch(
        "n2_append",
        &[k, v, &cache.0, &cache.1, &p.indices],
        &args,
        (p.n, 1, 1),
        256,
    )?;
    let out = unsafe { Tensor::empty_((p.n, 3072), DType::BF16, q.device())? };
    let length = if full {
        p.start + p.n
    } else {
        (p.start + p.n).min(1024)
    };
    let parts = if p.n == 1 { length.div_ceil(128) } else { 1 };
    let partial = if parts > 1 {
        unsafe { Tensor::empty_((24, parts, 132), DType::F32, q.device())? }
    } else {
        out.clone()
    };
    launch(
        "n2_attention",
        &[
            q, r, table, sink, qrg, &cache.0, &cache.1, &p.indices, &out, &partial,
        ],
        &args,
        (p.n, 24, parts),
        32,
    )?;
    if parts > 1 {
        launch(
            "n2_merge",
            &[&partial, qrg, &out],
            &[parts as u32],
            (24, 1, 1),
            128,
        )?;
    }
    Ok(out)
}

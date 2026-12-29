//! FERMV510 GPU operations. Weights are shared across passes. History and
//! page ownership belong to the caller, independently for each visit.
#[cfg(feature = "cuda")]
use crate::mla::get_cuda_ptr as ptr;
use candle_core::{DType, Result, Tensor};
#[cfg(feature = "metal")]
#[path = "neutrino2_metal.rs"]
mod metal_ops;
#[cfg(feature = "metal")]
pub use metal_ops::fused_sigmoid_topk;
#[cfg(feature = "cuda")]
use std::ffi::c_void;
#[cfg(feature = "cuda")]
type P = *const c_void;
#[cfg(feature = "cuda")]
extern "C" {
    fn n2_expert(
        x: P,
        ids: P,
        data: P,
        info: P,
        alpha: P,
        lut: P,
        sign: P,
        q: P,
        tmp: P,
        out: P,
        groups: P,
        ilut: P,
        planes: P,
        scale: P,
        count: i32,
        d: i32,
        stream: i64,
    ) -> i32;
    fn n2_situ(x: P, weights: P, out: P, n: i32, stream: i64) -> i32;
    fn n2_kv_conv(
        k: P,
        v: P,
        kw: P,
        vw: P,
        kx: P,
        vx: P,
        kd: P,
        vd: P,
        history: P,
        ko: P,
        vo: P,
        n: i32,
        stream: i64,
    ) -> i32;
    fn n2_post_conv(
        x: P,
        w: P,
        history: P,
        residual: P,
        out: P,
        n: i32,
        moe: i32,
        stream: i64,
    ) -> i32;
    fn n2_softcap(x: P, out: P, n: i32, stream: i64) -> i32;
    fn n2_attn(
        q: P,
        k: P,
        v: P,
        r: P,
        table: P,
        sink: P,
        qrg: P,
        kc: P,
        vc: P,
        pages: P,
        bs: i32,
        start: i32,
        n: i32,
        full: i32,
        q8: i32,
        partial: P,
        parts: i32,
        length: P,
        blocks: u32,
        out: P,
        stream: i64,
    ) -> i32;
}

fn check(t: &Tensor, like: &Tensor, dt: DType, shape: &[usize]) -> Result<()> {
    ensure_supported(t.device())?;
    if !like.device().same_device(t.device())
        || t.dtype() != dt
        || !t.is_contiguous()
        || t.dims() != shape
        || t.layout().start_offset() % 4 != 0
    {
        candle_core::bail!(
            "Neutrino2 expects aligned contiguous GPU {dt:?} {shape:?}, got {:?} {:?}",
            t.dtype(),
            t.layout()
        )
    }
    Ok(())
}
#[cfg(feature = "cuda")]
fn stream(t: &Tensor) -> Result<i64> {
    Ok(*t.device().as_cuda_device()?.cu_stream() as i64)
}
#[cfg(feature = "cuda")]
fn done(code: i32, out: Tensor) -> Result<Tensor> {
    if code != 0 {
        candle_core::bail!("Neutrino2 CUDA launch failed with status {code}")
    }
    Ok(out)
}

#[derive(Clone)]
pub struct Rotation {
    sign: Tensor,
    q: Tensor,
}
impl Rotation {
    pub fn new(sign: Tensor, q: Tensor) -> Result<Self> {
        let d = sign.dims1()?;
        if !matches!(d, 1152 | 2304) {
            candle_core::bail!("Invalid expert width {d}")
        }
        check(&sign, &sign, DType::F32, &[d])?;
        check(&q, &sign, DType::F32, &[9, 9])?;
        Ok(Self { sign, q })
    }
}
#[derive(Clone)]
pub struct Trellis {
    data: Tensor,
    info: Tensor,
    alpha: Tensor,
    lut: Tensor,
    #[cfg(feature = "cuda")]
    int_lut: Option<Tensor>,
    rot: Rotation,
}
impl Trellis {
    /// Each index is a byte offset and bit rate in the original MSB-first stream.
    pub fn new(
        data: Tensor,
        index: &[(u32, u32)],
        alpha: Tensor,
        lut: Tensor,
        rot: Rotation,
    ) -> Result<Self> {
        let d = rot.sign.dims1()?;
        let bytes = data.dims1()?;
        if index.len() != 128
            || index.iter().any(|&(p, r)| {
                !(4..=8).contains(&r) || p as usize + 2304 * (d / 576) * 18 * r as usize > bytes
            })
        {
            candle_core::bail!("Invalid trellis expert offsets or rates")
        }
        check(&data, &rot.sign, DType::U8, &[bytes])?;
        check(&alpha, &data, DType::F32, &[128, 2304])?;
        check(&lut, &data, DType::F32, &[65536, 4])?;
        let info = Tensor::from_vec(
            index.iter().flat_map(|&(p, r)| [p, r]).collect(),
            (128, 2),
            data.device(),
        )?;
        Ok(Self {
            data,
            info,
            alpha,
            lut,
            #[cfg(feature = "cuda")]
            int_lut: None,
            rot,
        })
    }

    /// Each word holds four signed codebook components in units of 1/36.
    #[cfg(feature = "cuda")]
    pub fn with_int_lut(mut self, lut: Tensor) -> Result<Self> {
        check(&lut, &self.data, DType::U32, &[65536])?;
        if crate::cuda_utils::sm_version(&lut.device().as_cuda_device()?.cuda_device())
            .is_some_and(|sm| sm >= 80)
        {
            self.int_lut = Some(lut);
        }
        Ok(self)
    }

    /// Metal always accumulates FP32 products using the original lookup table.
    #[cfg(feature = "metal")]
    pub fn with_int_lut(self, lut: Tensor) -> Result<Self> {
        check(&lut, &self.data, DType::U32, &[65536])?;
        Ok(self)
    }

    pub fn forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        let d = self.rot.sign.dims1()?;
        let n = ids.dim(0)?;
        if !(1..=8191).contains(&n) {
            candle_core::bail!("Invalid trellis batch {n}")
        }
        check(ids, &self.data, DType::U32, &[n, 8])?;
        check(x, ids, DType::F32, &[if d == 2304 { n } else { 8 * n }, d])?;
        #[cfg(feature = "metal")]
        {
            metal_ops::expert(self, x, ids, d, n)
        }
        #[cfg(feature = "cuda")]
        // The rotation writes the entire temporary, then the GEMV overwrites all rows.
        unsafe {
            let tmp = Tensor::empty_(x.shape(), DType::F32, x.device())?;
            let out = Tensor::empty_((8 * n, 2304), DType::F32, x.device())?;
            let ilut = self.int_lut.as_ref().filter(|_| n >= 128);
            let (planes, scale) = if ilut.is_some() {
                let rows = x.dim(0)?;
                (
                    Some(Tensor::empty_((rows, d / 2), DType::U32, x.device())?),
                    Some(Tensor::empty_(rows, DType::F32, x.device())?),
                )
            } else {
                (None, None)
            };
            let groups = if ilut.is_some() {
                Some(Tensor::empty_(
                    (n.div_ceil(2) + 128, 16),
                    DType::U32,
                    x.device(),
                )?)
            } else if n >= 64 {
                Some(Tensor::empty_((n + 128, 8), DType::U32, x.device())?)
            } else {
                None
            };
            let status = n2_expert(
                ptr(x)?,
                ptr(ids)?,
                ptr(&self.data)?,
                ptr(&self.info)?,
                ptr(&self.alpha)?,
                ptr(&self.lut)?,
                ptr(&self.rot.sign)?,
                ptr(&self.rot.q)?,
                ptr(&tmp)?,
                ptr(&out)?,
                groups
                    .as_ref()
                    .map(ptr)
                    .transpose()?
                    .unwrap_or(std::ptr::null()),
                ilut.map(ptr).transpose()?.unwrap_or(std::ptr::null()),
                planes
                    .as_ref()
                    .map(ptr)
                    .transpose()?
                    .unwrap_or(std::ptr::null()),
                scale
                    .as_ref()
                    .map(ptr)
                    .transpose()?
                    .unwrap_or(std::ptr::null()),
                n as i32,
                d as i32,
                stream(x)?,
            );
            done(status, out)
        }
    }
}
pub fn situ(x: &Tensor, weights: &Tensor) -> Result<Tensor> {
    let n = x.dim(0)?;
    if !(1..=65535).contains(&n) {
        candle_core::bail!("Invalid SiTU batch")
    }
    check(x, x, DType::F32, &[n, 2304])?;
    check(weights, x, DType::F32, &[n / 8, 8])?;
    if n % 8 != 0 {
        candle_core::bail!("Invalid SiTU routing shape")
    }
    #[cfg(feature = "metal")]
    {
        metal_ops::situ(x, weights, n)
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let out = Tensor::empty_((n, 1152), DType::F32, x.device())?;
        done(
            n2_situ(ptr(x)?, ptr(weights)?, ptr(&out)?, n as i32, stream(x)?),
            out,
        )
    }
}
/// Apply both K/V convolutions and commit their histories for one visit.
pub fn kv_conv(
    k: &Tensor,
    v: &Tensor,
    weights: &[Tensor],
    dynamic: &[Tensor],
    kx: &Tensor,
    vx: &Tensor,
    history: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let n = k.dim(0)?;
    if !(1..=131072).contains(&n) || weights.len() < 2 || !matches!(dynamic.len(), 0 | 2) {
        candle_core::bail!("Invalid K/V convolution")
    }
    for t in [k, v] {
        check(t, k, DType::BF16, &[n, 1024])?;
    }
    for t in &weights[..2] {
        check(t, k, DType::F32, &[1024, 4])?;
    }
    check(history, k, DType::F32, &[3 * 6656])?;
    let taps = |input: &Tensor, i: usize| -> Result<Option<Tensor>> {
        if dynamic.is_empty() {
            return Ok(None);
        }
        check(input, k, DType::F32, &[n, 2304])?;
        check(&dynamic[i], k, DType::F32, &[32, 2304])?;
        Ok(Some(if cfg!(feature = "cuda") && n == 1 {
            dynamic[i].clone()
        } else {
            input.matmul(&dynamic[i].t()?)?
        }))
    };
    let kd = taps(kx, 0)?;
    let vd = taps(vx, 1)?;
    #[cfg(feature = "metal")]
    {
        metal_ops::kv_conv(k, v, weights, kd.as_ref(), vd.as_ref(), history, n)
    }
    #[cfg(feature = "cuda")]
    {
        let input_ptr = |x: &Tensor| {
            if n == 1 && !dynamic.is_empty() {
                ptr(x)
            } else {
                Ok(std::ptr::null())
            }
        };
        unsafe {
            let ko = Tensor::empty_((n, 1024), DType::F32, k.device())?;
            let vo = Tensor::empty_((n, 1024), DType::F32, k.device())?;
            let rc = n2_kv_conv(
                ptr(k)?,
                ptr(v)?,
                ptr(&weights[0])?,
                ptr(&weights[1])?,
                input_ptr(kx)?,
                input_ptr(vx)?,
                kd.as_ref()
                    .map(ptr)
                    .transpose()?
                    .unwrap_or(std::ptr::null()),
                vd.as_ref()
                    .map(ptr)
                    .transpose()?
                    .unwrap_or(std::ptr::null()),
                ptr(history)?,
                ptr(&ko)?,
                ptr(&vo)?,
                n as i32,
                stream(k)?,
            );
            Ok((done(rc, ko)?, vo))
        }
    }
}

/// Consume either a BF16 attention output projection or eight weighted FP32 expert rows.
pub fn post_conv(
    x: &Tensor,
    weight: &Tensor,
    history: &Tensor,
    residual: Option<&Tensor>,
    moe: bool,
) -> Result<Tensor> {
    let rows = x.dim(0)?;
    let n = if moe { rows / 8 } else { rows };
    if !(1..=131072).contains(&n) {
        candle_core::bail!("Invalid post convolution")
    }
    let (dt, rows) = if moe {
        (DType::F32, 8 * n)
    } else {
        (DType::BF16, n)
    };
    check(x, x, dt, &[rows, 2304])?;
    check(weight, x, DType::F32, &[2304, 4])?;
    check(history, x, DType::F32, &[3 * 6656])?;
    if let Some(t) = residual {
        check(t, x, DType::F32, &[n, 2304])?;
    }
    #[cfg(feature = "metal")]
    {
        metal_ops::post_conv(x, weight, history, residual, moe, n)
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let out = Tensor::empty_((n, 2304), DType::F32, x.device())?;
        done(
            n2_post_conv(
                ptr(x)?,
                ptr(weight)?,
                ptr(history)?,
                residual.map(ptr).transpose()?.unwrap_or(std::ptr::null()),
                ptr(&out)?,
                n as i32,
                moe as i32,
                stream(x)?,
            ),
            out,
        )
    }
}

pub fn softcap(x: &Tensor) -> Result<Tensor> {
    let count = x.elem_count();
    if !(1..=i32::MAX as usize - 255).contains(&count) {
        candle_core::bail!("Invalid logits size")
    }
    check(x, x, DType::BF16, x.dims())?;
    #[cfg(feature = "metal")]
    {
        metal_ops::softcap(x)
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let out = Tensor::empty_(x.shape(), DType::F32, x.device())?;
        done(
            n2_softcap(ptr(x)?, ptr(&out)?, count as i32, stream(x)?),
            out,
        )
    }
}

/// Validated once per sequence chunk and reused for every layer.
pub struct Pages {
    indices: Tensor,
    #[cfg(feature = "cuda")]
    length: Option<Tensor>,
    blocks: usize,
    bs: usize,
    start: usize,
    n: usize,
}
impl Pages {
    /// Graph dimensions depend on capacity. Kernels read the actual context
    /// length and block IDs from the runner's persistent replay buffers.
    #[cfg(feature = "cuda")]
    pub fn decode(
        cache: &Tensor,
        table: &Tensor,
        length: &Tensor,
        capacity: usize,
    ) -> Result<Self> {
        let (blocks, bs, _, _) = cache.dims4()?;
        if !(1..=131072).contains(&capacity)
            || bs == 0
            || bs > 131072
            || blocks == 0
            || blocks > u32::MAX as usize
        {
            candle_core::bail!("Invalid graph KV capacity")
        }
        check(table, cache, DType::U32, &[1, capacity.div_ceil(bs)])?;
        check(length, cache, DType::U32, &[1])?;
        Ok(Self {
            indices: table.clone(),
            length: Some(length.clone()),
            blocks,
            bs,
            start: capacity - 1,
            n: 1,
        })
    }

    pub fn new(cache: &Tensor, ids: &[u32], start: usize, n: usize) -> Result<Self> {
        let (blocks, bs, _, _) = cache.dims4()?;
        if bs == 0
            || bs > 131072
            || n == 0
            || start.saturating_add(n) > 131072
            || ids.len() < (start + n).div_ceil(bs)
            || ids.iter().any(|&b| b as usize >= blocks)
        {
            candle_core::bail!("Invalid Neutrino2 KV page range")
        }
        let indices = Tensor::from_slice(ids, ids.len(), cache.device())?;
        Ok(Self {
            indices,
            #[cfg(feature = "cuda")]
            length: None,
            blocks,
            bs,
            start,
            n,
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        r: &Tensor,
        table: &Tensor,
        sink: &Tensor,
        qrg: &Tensor,
        cache: &(Tensor, Tensor),
        full: bool,
    ) -> Result<Tensor> {
        let n = self.n;
        for (t, d) in [(q, 3072), (k, 1024), (v, 1024), (r, 384), (sink, 24)] {
            check(t, &self.indices, DType::F32, &[n, d])?;
        }
        check(qrg, q, DType::BF16, &[n, 6528])?;
        check(table, q, DType::F32, &[16, 1024])?;
        let q8 = cache.0.dtype() == DType::U8;
        let (dt, d) = if q8 {
            (DType::U8, 136)
        } else {
            (DType::BF16, 128)
        };
        for t in [&cache.0, &cache.1] {
            check(t, q, dt, &[self.blocks, self.bs, 8, d])?;
        }
        #[cfg(feature = "metal")]
        {
            metal_ops::attention(self, q, k, v, r, table, sink, qrg, cache, full, q8)
        }
        #[cfg(feature = "cuda")]
        unsafe {
            let length = if full {
                self.start + n
            } else {
                (self.start + n).min(1024)
            };
            let parts = if n == 1 { length.div_ceil(128) } else { 1 };
            let partial = if parts > 1 {
                Some(Tensor::empty_((24, parts, 132), DType::F32, q.device())?)
            } else {
                None
            };
            let out = Tensor::empty_((n, 3072), DType::BF16, q.device())?;
            done(
                n2_attn(
                    ptr(q)?,
                    ptr(k)?,
                    ptr(v)?,
                    ptr(r)?,
                    ptr(table)?,
                    ptr(sink)?,
                    ptr(qrg)?,
                    ptr(&cache.0)?,
                    ptr(&cache.1)?,
                    ptr(&self.indices)?,
                    self.bs as i32,
                    self.start as i32,
                    n as i32,
                    full as i32,
                    q8 as i32,
                    partial
                        .as_ref()
                        .map(ptr)
                        .transpose()?
                        .unwrap_or(std::ptr::null()),
                    parts as i32,
                    self.length
                        .as_ref()
                        .map(ptr)
                        .transpose()?
                        .unwrap_or(std::ptr::null()),
                    self.blocks as u32,
                    ptr(&out)?,
                    stream(q)?,
                ),
                out,
            )
        }
    }
}

#[cfg(feature = "cuda")]
pub use crate::topk::fused_sigmoid_topk;

pub fn ensure_supported(device: &candle_core::Device) -> Result<()> {
    #[cfg(feature = "cuda")]
    if !device.is_cuda() {
        candle_core::bail!("Neutrino2 requires a CUDA device with this attention.rs build")
    }
    #[cfg(feature = "metal")]
    if !device.is_metal() {
        candle_core::bail!("Neutrino2 requires a Metal device with this attention.rs build")
    }
    Ok(())
}

#[cfg(feature = "cuda")]
extern "C" {
    fn n2_mix(states: *const P, count: i32, q: P, out: P, n: i32, nq: i32, s: i64) -> i32;
    fn n2_control(x: P, msg: P, gate: P, norm: P, out: P, n: i32, s: i64) -> i32;
    fn n2_heads(q: P, k: P, v: P, qs: P, rs: P, qo: P, ko: P, vo: P, ro: P, n: i32, s: i64) -> i32;
}
pub fn mix(blocks: &[Tensor], cur: &Tensor, query: &Tensor) -> Result<Vec<Tensor>> {
    let n = cur.dim(0)?;
    let nq = query.dim(0)?;
    if !(1..=131072).contains(&n) || !(1..=4).contains(&nq) || blocks.len() > 4 {
        candle_core::bail!("Invalid Neutrino2 depth mix dimensions")
    }
    check(query, cur, DType::F32, &[nq, 2304])?;
    #[cfg(feature = "cuda")]
    let mut states = [std::ptr::null(); 5];
    for (_i, t) in blocks.iter().chain(std::iter::once(cur)).enumerate() {
        check(t, cur, DType::F32, &[n, 2304])?;
        #[cfg(feature = "cuda")]
        {
            states[_i] = ptr(t)?;
        }
    }
    #[cfg(feature = "metal")]
    let y = metal_ops::mix(blocks, cur, query, n, nq)?;
    #[cfg(feature = "cuda")]
    let y = unsafe {
        let out = Tensor::empty_((nq, n, 2304), DType::F32, cur.device())?;
        done(
            n2_mix(
                states.as_ptr(),
                (blocks.len() + 1) as i32,
                ptr(query)?,
                ptr(&out)?,
                n as i32,
                nq as i32,
                stream(cur)?,
            ),
            out,
        )?
    };
    (0..nq).map(|i| y.get(i)).collect()
}
/// RMS-normalize both inputs together, then combine the gain/forget projection
/// and the final weighted RMS normalization in the second kernel.
pub fn control(
    x: &Tensor,
    msg: &Tensor,
    down: &Tensor,
    gates: &Tensor,
    norm: &Tensor,
) -> Result<Tensor> {
    let n = x.dim(0)?;
    if !(1..=131072).contains(&n) {
        candle_core::bail!("Invalid message count")
    }
    for t in [x, msg] {
        check(t, x, DType::F32, &[n, 2304])?;
    }
    check(down, x, DType::F32, &[64, 4608])?;
    check(gates, x, DType::F32, &[4608, 64])?;
    check(norm, x, DType::F32, &[2304])?;
    #[cfg(feature = "metal")]
    let proj = metal_ops::prepare(x, msg, n)?;
    #[cfg(feature = "cuda")]
    let proj = unsafe {
        let z = Tensor::empty_((n, 4608), DType::F32, x.device())?;
        done(
            n2_control(
                ptr(x)?,
                ptr(msg)?,
                std::ptr::null(),
                std::ptr::null(),
                ptr(&z)?,
                n as i32,
                stream(x)?,
            ),
            z,
        )?
    };
    let y = proj.matmul(&down.t()?)?.matmul(&gates.t()?)?;
    #[cfg(feature = "metal")]
    {
        metal_ops::control(x, msg, &y, norm, n)
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let out = Tensor::empty_(x.shape(), DType::F32, x.device())?;
        done(
            n2_control(
                ptr(x)?,
                ptr(msg)?,
                ptr(&y)?,
                ptr(norm)?,
                ptr(&out)?,
                n as i32,
                stream(x)?,
            ),
            out,
        )
    }
}
/// Read Q and the relative projection directly from the packed BF16 GEMM.
/// The last 3072 columns are consumed in the attention epilogue.
pub fn normalize_heads(
    qrg: &Tensor,
    k: &Tensor,
    v: &Tensor,
    qs: &Tensor,
    rs: &Tensor,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    let n = qrg.dim(0)?;
    if !(1..=131072).contains(&n) {
        candle_core::bail!("Invalid Neutrino2 head batch")
    }
    check(qrg, k, DType::BF16, &[n, 6528])?;
    for (t, d) in [(k, 1024), (v, 1024)] {
        check(t, qrg, DType::F32, &[n, d])?;
    }
    check(qs, qrg, DType::F32, &[3072])?;
    check(rs, qrg, DType::F32, &[384])?;
    #[cfg(feature = "metal")]
    {
        metal_ops::heads(qrg, k, v, qs, rs, n)
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let alloc = |width: usize| Tensor::empty_((n, width), DType::F32, qrg.device());
        let (a, b, c, d) = (alloc(3072)?, alloc(1024)?, alloc(1024)?, alloc(384)?);
        let rc = n2_heads(
            ptr(qrg)?,
            ptr(k)?,
            ptr(v)?,
            ptr(qs)?,
            ptr(rs)?,
            ptr(&a)?,
            ptr(&b)?,
            ptr(&c)?,
            ptr(&d)?,
            n as i32,
            stream(qrg)?,
        );
        Ok((done(rc, a)?, b, c, d))
    }
}

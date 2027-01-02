//! Absorbed sparse MLA with causal group selection and an optional loop window.
#[cfg(feature = "cuda")]
use candle_core::{Result, Tensor};

/// Query [N,H,R+rope], history [past+N,R+rope], optional selected complete
/// group IDs [N,budget], optional second-visit history [old+N,R+rope].
/// The value is the first R channels of each history row.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &Tensor,
    kv: &Tensor,
    groups: Option<&Tensor>,
    local: Option<&Tensor>,
    rank: usize,
    budget: usize,
    group: usize,
    window: usize,
    scale: f32,
) -> Result<Tensor> {
    use crate::mla::get_cuda_ptr as ptr;
    use candle_core::DType;
    use std::ffi::c_void;
    let (n, h, d) = q.dims3()?;
    let (len, width) = kv.dims2()?;
    let (recent, rw) = local.map(Tensor::dims2).transpose()?.unwrap_or((n, d));
    let dt = q.dtype();
    let dev = q.device();
    if n == 0
        || h == 0
        || h > 65535
        || len < n
        || recent < n
        || len > i32::MAX as usize / 2
        || recent > i32::MAX as usize / 2
        || d != width
        || rw != d
        || rank == 0
        || rank > d
        || d > 576
        || budget == 0
        || budget > 2048
        || !matches!(group, 1 | 4)
        || budget * group > 2048
        || window > 128
        || (window > 0) != local.is_some()
        || !dev.is_cuda()
        || !matches!(dt, DType::BF16 | DType::F16)
        || [Some(q), Some(kv), local]
            .into_iter()
            .flatten()
            .any(|t| !t.is_contiguous() || t.dtype() != dt || !dev.same_device(t.device()))
        || (groups.is_none() && len / group > budget)
        || groups.is_some_and(|t| {
            t.dims() != [n, budget]
                || !t.is_contiguous()
                || t.dtype() != DType::U32
                || !dev.same_device(t.device())
        })
    {
        candle_core::bail!("Invalid GLM sparse MLA inputs")
    }
    extern "C" {
        fn glm_sparse_attention(
            q: *const c_void,
            kv: *const c_void,
            groups: *const c_void,
            local: *const c_void,
            out: *mut c_void,
            n: i32,
            h: i32,
            past: i32,
            d: i32,
            rank: i32,
            budget: i32,
            group: i32,
            window: i32,
            old: i32,
            scale: f32,
            bf16: i32,
            stream: i64,
        ) -> i32;
    }
    let opt = |t: Option<&Tensor>| {
        t.map(ptr)
            .transpose()
            .map(|p| p.unwrap_or(std::ptr::null()))
    };
    let stream = *dev.as_cuda_device()?.cu_stream() as i64;
    // SAFETY: validated extents above. Device IDs are range checked by
    // the kernel. Each CTA writes all value channels of one output row.
    unsafe {
        let out = Tensor::empty_((n, h, rank), dt, dev)?;
        let status = glm_sparse_attention(
            ptr(q)?,
            ptr(kv)?,
            opt(groups)?,
            opt(local)?,
            ptr(&out)?.cast_mut(),
            n as i32,
            h as i32,
            (len - n) as i32,
            d as i32,
            rank as i32,
            budget as i32,
            group as i32,
            window as i32,
            (recent - n) as i32,
            scale,
            (dt == DType::BF16) as i32,
            stream,
        );
        if status != 0 {
            candle_core::bail!("GLM sparse MLA launch failed: {status}")
        }
        Ok(out)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    #[test]
    fn groups_and_loop() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for (g, b, window, n, past, dt) in [
            (4, 0, 0, 8, 5, DType::BF16),
            (1, 64, 128, 4, 129, DType::F16),
            (4, 0, 0, 1, 2050, DType::BF16),
        ] {
            let d = 512 + b;
            let kv = Tensor::rand(-0.5f32, 0.5, (n + past, d), &dev)?.to_dtype(dt)?;
            let q = Tensor::rand(-0.5f32, 0.5, (n, 2, d), &dev)?.to_dtype(dt)?;
            let local = if window > 0 {
                Some(Tensor::rand(-0.5f32, 0.5, (n + window, d), &dev)?.to_dtype(dt)?)
            } else {
                None
            };
            let budget = if past > 2000 { 512 } else { 2 };
            let selected = Tensor::arange(0u32, budget as u32, &dev)?
                .unsqueeze(0)?
                .repeat((n, 1))?;
            let y = attention(
                &q,
                &kv,
                Some(&selected),
                local.as_ref(),
                512,
                budget,
                g,
                window,
                0.125,
            )?;
            for i in 0..n {
                let count = past + i + 1;
                let mut parts = vec![kv.narrow(0, 0, (count / g).min(budget) * g)?];
                if count % g > 0 {
                    parts.push(kv.narrow(0, count / g * g, count % g)?)
                }
                if let Some(local) = &local {
                    parts.push(local.narrow(0, i + 1, window)?)
                }
                let k = Tensor::cat(&parts, 0)?.to_dtype(DType::F32)?;
                let s = (q.get(i)?.to_dtype(DType::F32)?.matmul(&k.t()?)? * 0.125)?;
                let s = s.broadcast_sub(&s.max_keepdim(1)?)?.exp()?;
                let gold = s
                    .broadcast_div(&s.sum_keepdim(1)?)?
                    .matmul(&k)?
                    .narrow(1, 0, 512)?;
                let diff = (gold - y.get(i)?.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(diff < 0.003, "{diff}");
            }
        }
        Ok(())
    }
}

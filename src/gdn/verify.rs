//! Fused GDN verification for one BF16 sequence. Unsupported layouts
//! return None so the caller can use the packed prefill implementation.
use super::{get_cuda_const_ptr, get_cuda_const_ptr_i64, get_cuda_mut_ptr};
use candle_core::{DType, Result, Tensor};
use kernels::ffi;

/// Four-tap causal convolution with SiLU, per-token snapshots and in-place slot commit.
pub fn conv(
    x: &Tensor,
    w: &Tensor,
    state: &mut Tensor,
    slot: &Tensor,
    snap: &Tensor,
) -> Result<Option<Tensor>> {
    let (n, c) = x.dims2()?;
    let capacity = state.dim(0)?;
    if x.dtype() != DType::BF16
        || !x.device().is_cuda()
        || slot.dims() != [1]
        || n > 8
        || w.dims() != [c, 1, 4]
        || state.dims() != [capacity, c, 3]
        || state.dtype() != DType::F32
        || snap.dims() != [n, c, 3]
        || n == 0
        || c == 0
        || c > (i32::MAX as usize / 24)
        || capacity > i32::MAX as usize
        || w.dtype() != DType::BF16
        || snap.dtype() != DType::BF16
        || slot.dtype() != DType::I64
        || [x, w, state, slot, snap]
            .iter()
            .any(|t| !t.is_contiguous() || !t.device().same_device(x.device()))
    {
        return Ok(None);
    }
    let out = x.zeros_like()?;
    let stream = *x.device().as_cuda_device()?.cu_stream() as i64;
    // Shapes, types, and contiguity checked above. The kernel checks the
    // dynamic slot before accessing the carried state.
    unsafe {
        ffi::gdn_verify_conv_bf16(
            get_cuda_const_ptr(x)?,
            get_cuda_const_ptr(w)?,
            get_cuda_mut_ptr(state)?,
            get_cuda_const_ptr_i64(slot)?,
            get_cuda_mut_ptr(&out)?,
            get_cuda_mut_ptr(snap)?,
            n as i32,
            c as i32,
            capacity as i32,
            stream,
        );
    }
    Ok(Some(out))
}

/// Grouped-query recurrence with FP32 snapshots for every possible accepted prefix.
#[allow(clippy::too_many_arguments)]
pub fn delta(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    slot: &Tensor,
    scale: f32,
    snap: &Tensor,
) -> Result<Option<Tensor>> {
    let (n, h, d) = v.dims3()?;
    let kh = q.dim(1)?;
    let capacity = state.dim(0)?;
    if q.dtype() != DType::BF16
        || !q.device().is_cuda()
        || slot.dims() != [1]
        || n > 8
        || n == 0
        || h == 0
        || h > 65535
        || capacity > i32::MAX as usize
        || k.dtype() != DType::BF16
        || v.dtype() != DType::BF16
        || slot.dtype() != DType::I64
        || state.dtype() != DType::F32
        || snap.dtype() != DType::F32
        || [g, beta, state, slot, snap]
            .iter()
            .any(|t| !t.is_contiguous())
        || [k, v, g, beta, state, slot, snap]
            .iter()
            .any(|t| !t.device().same_device(q.device()))
        || d != 128
        || kh == 0
        || h % kh != 0
        || q.dims() != [n, kh, d]
        || k.dims() != q.dims()
        || g.elem_count() != n * h
        || beta.elem_count() != n * h
        || g.dtype() != DType::F32
        || beta.dtype() != DType::F32
        || state.dims() != [capacity, h, d, d]
        || snap.dims() != [n, h, d, d]
        || state.layout().start_offset() % 4 != 0
        || snap.layout().start_offset() % 4 != 0
    {
        return Ok(None);
    }
    let out = v.zeros_like()?;
    let (q, k, v) = (q.contiguous()?, k.contiguous()?, v.contiguous()?);
    let stream = *q.device().as_cuda_device()?.cu_stream() as i64;
    // Each warp covers four adjacent columns of the checked 128-wide
    // state. Both FP32 state buffers are aligned for float4 access.
    unsafe {
        ffi::gdn_verify_delta_bf16(
            get_cuda_const_ptr(&q)?,
            get_cuda_const_ptr(&k)?,
            get_cuda_const_ptr(&v)?,
            get_cuda_const_ptr(g)?,
            get_cuda_const_ptr(beta)?,
            get_cuda_mut_ptr(state)?,
            get_cuda_const_ptr_i64(slot)?,
            get_cuda_mut_ptr(&out)?,
            get_cuda_mut_ptr(snap)?,
            n as i32,
            h as i32,
            kh as i32,
            scale,
            capacity as i32,
            stream,
        );
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gdn;
    use candle_core::Device;

    fn compare(a: &Tensor, b: &Tensor) -> Result<()> {
        let diff = (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff <= 1e-6, "maximum difference {diff}");
        Ok(())
    }

    #[test]
    #[ignore = "requires an available CUDA GPU with BF16"]
    fn gdn_verify_matches_generic_outputs_and_every_snapshot() -> Result<()> {
        let device = &Device::new_cuda(0)?;
        let slot = Tensor::new(&[1i64], device)?;
        for n in [3usize, 5, 8] {
            let cu = Tensor::new(&[0, n as u32], device)?;
            let bf =
                |dims: &[usize]| Tensor::randn(0f32, 0.1f32, dims, device)?.to_dtype(DType::BF16);
            let x = bf(&[n, 8192])?;
            let w = bf(&[8192, 1, 4])?;
            let mut slots = Tensor::randn(0f32, 0.1f32, (2, 8192, 3), device)?;
            let mut reference = slots.narrow(0, 1, 1)?.force_contiguous()?;
            let history = Tensor::zeros((n, 8192, 3), DType::BF16, device)?;
            let expected_history = history.zeros_like()?;
            let expected = gdn::causal_conv1d_fwd(
                &x,
                &w,
                None,
                &mut reference,
                Some(&expected_history),
                Some(&cu),
                true,
            )?;
            let actual = conv(&x, &w, &mut slots, &slot, &history)?.expect("fast conv");
            compare(&actual, &expected)?;
            compare(&slots.narrow(0, 1, 1)?, &reference)?;
            compare(&history, &expected_history)?;

            let q = bf(&[n, 16, 128])?;
            let k = bf(&[n, 16, 128])?;
            let v = bf(&[n, 32, 128])?;
            let g = Tensor::rand(-0.5f32, 0f32, (n, 32), device)?;
            let beta = Tensor::rand(0f32, 1f32, (n, 32), device)?;
            let mut state = Tensor::randn(0f32, 0.1f32, (2, 32, 128, 128), device)?;
            let mut reference = state.copy()?;
            let history = Tensor::zeros((n, 32, 128, 128), DType::F32, device)?;
            let expected_history = history.zeros_like()?;
            let scale = 1. / 128f32.sqrt();
            let expected = gdn::gated_delta_rule_recurrence_varlen_gqa(
                &q,
                &k,
                &v,
                &g,
                &beta,
                &mut reference,
                &slot,
                &cu,
                scale,
                Some(&expected_history),
            )?;
            let actual = delta(&q, &k, &v, &g, &beta, &mut state, &slot, scale, &history)?
                .expect("fast delta");
            compare(&actual, &expected)?;
            compare(&state, &reference)?;
            compare(&history, &expected_history)?;
        }
        Ok(())
    }
}

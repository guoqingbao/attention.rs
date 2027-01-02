//! Kimi Delta Attention with per-key-channel log decay.
use candle_core::{DType, Result, Tensor};

/// Scan a single unpadded sequence. Inputs are F32 [tokens, heads, dim],
/// except beta [tokens, heads] and state [heads, value_dim, key_dim].
/// The caller normalizes Q/K and applies the query scale. Returns all
/// outputs and a fresh final state, leaving the initial state unchanged.
pub fn scan(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (n, h, d) = q.dims3()?;
    if n == 0
        || h == 0
        || d == 0
        || [k, v, g].iter().any(|x| x.dims() != q.dims())
        || beta.dims() != [n, h]
        || state.dims() != [h, d, d]
        || [q, k, v, g, beta, state]
            .iter()
            .any(|x| x.dtype() != DType::F32 || !x.device().same_device(q.device()))
    {
        candle_core::bail!("invalid KDA shapes, dtypes or devices");
    }
    #[cfg(feature = "cuda")]
    if q.device().is_cuda() && matches!(d, 64 | 128) && h <= 65535 && n <= i32::MAX as usize {
        use crate::mla::get_cuda_ptr as ptr;
        use std::ffi::c_void;
        extern "C" {
            fn kda_scan_f32(
                q: *const c_void,
                k: *const c_void,
                v: *const c_void,
                g: *const c_void,
                beta: *const c_void,
                state: *const c_void,
                out: *mut c_void,
                next: *mut c_void,
                n: i32,
                h: i32,
                d: i32,
                stream: i64,
            ) -> i32;
        }
        let (q, k, v, g, beta, state) = (
            q.contiguous()?,
            k.contiguous()?,
            v.contiguous()?,
            g.contiguous()?,
            beta.contiguous()?,
            state.contiguous()?,
        );
        let out = q.zeros_like()?;
        let next = state.zeros_like()?;
        let stream = *q.device().as_cuda_device()?.cu_stream() as i64;
        // SAFETY: checked device, dtype and extent above. The two outputs
        // have independent storage and all operations use the same stream.
        let code = unsafe {
            kda_scan_f32(
                ptr(&q)?,
                ptr(&k)?,
                ptr(&v)?,
                ptr(&g)?,
                ptr(&beta)?,
                ptr(&state)?,
                ptr(&out)?.cast_mut(),
                ptr(&next)?.cast_mut(),
                n as i32,
                h as i32,
                d as i32,
                stream,
            )
        };
        if code != 0 {
            candle_core::bail!("KDA launch failed with CUDA error {code}")
        }
        return Ok((out, next));
    }
    let mut s = state.clone();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let key = k.get(i)?.unsqueeze(1)?;
        s = s.broadcast_mul(&g.get(i)?.exp()?.unsqueeze(1)?)?;
        let pred = s.broadcast_mul(&key)?.sum(2)?;
        let delta = (v.get(i)? - pred)?.broadcast_mul(&beta.get(i)?.unsqueeze(1)?)?;
        s = (s + delta.unsqueeze(2)?.broadcast_mul(&key)?)?;
        out.push(s.broadcast_mul(&q.get(i)?.unsqueeze(1)?)?.sum(2)?);
    }
    Ok((Tensor::stack(&out, 0)?, s))
}

/// Packed input is [q,k,v,beta,f_a,g_a]. The low-rank up projections
/// f and gate are separate GEMM outputs. Returns output, history and state.
#[allow(clippy::too_many_arguments)]
pub fn forward(
    input: &Tensor,
    f: &Tensor,
    gate: &Tensor,
    hist: &Tensor,
    conv: &Tensor,
    rate: &Tensor,
    bias: &Tensor,
    norm: &Tensor,
    state: &Tensor,
    lower: f64,
    eps: f64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (h, d, k) = state.dims3()?;
    let (n, stride) = input.dims2()?;
    let w = h * d;
    let dt = input.dtype();
    let dev = input.device();
    if d != k
        || n == 0
        || h == 0
        || d == 0
        || stride != 3 * w + h + 2 * d
        || f.dims() != [n, w]
        || gate.dims() != [n, w]
        || hist.dims() != [3, 3 * w]
        || conv.dims() != [4, 3 * w]
        || rate.dims() != [h]
        || bias.dims() != [w]
        || norm.dims() != [d]
        || [input, f, gate, hist]
            .iter()
            .any(|t| !t.is_contiguous() || t.dtype() != dt || !dev.same_device(t.device()))
        || [conv, rate, bias, norm, state]
            .iter()
            .any(|t| !t.is_contiguous() || t.dtype() != DType::F32 || !dev.same_device(t.device()))
    {
        candle_core::bail!("invalid packed KDA inputs")
    }
    #[cfg(feature = "cuda")]
    if dev.is_cuda()
        && matches!(dt, DType::BF16 | DType::F16)
        && matches!(d, 64 | 128)
        && h <= 65535
        && n < i32::MAX as usize - 4
    {
        use crate::mla::get_cuda_ptr as ptr;
        use std::ffi::c_void;
        extern "C" {
            fn kda_fused(
                input: *const c_void,
                f: *const c_void,
                gate: *const c_void,
                hist: *const c_void,
                conv: *const c_void,
                rate: *const c_void,
                bias: *const c_void,
                norm: *const c_void,
                state: *const c_void,
                temp: *mut c_void,
                next: *mut c_void,
                memory: *mut c_void,
                out: *mut c_void,
                n: i32,
                h: i32,
                d: i32,
                bf16: i32,
                lower: f32,
                eps: f32,
                stream: i64,
            ) -> i32;
        }
        let stream = *dev.as_cuda_device()?.cu_stream() as i64;
        // SAFETY: contiguous shapes and device checked above. The kernels
        // write every element before use on this stream, including n=1,2.
        unsafe {
            let temp = Tensor::empty_((n, h, 5 * d + 1), DType::F32, dev)?;
            let next = Tensor::empty_(hist.shape(), dt, dev)?;
            let memory = Tensor::empty_(state.shape(), DType::F32, dev)?;
            let out = Tensor::empty_((n, w), dt, dev)?;
            let code = kda_fused(
                ptr(input)?,
                ptr(f)?,
                ptr(gate)?,
                ptr(hist)?,
                ptr(conv)?,
                ptr(rate)?,
                ptr(bias)?,
                ptr(norm)?,
                ptr(state)?,
                ptr(&temp)?.cast_mut(),
                ptr(&next)?.cast_mut(),
                ptr(&memory)?.cast_mut(),
                ptr(&out)?.cast_mut(),
                n as i32,
                h as i32,
                d as i32,
                (dt == DType::BF16) as i32,
                lower as f32,
                eps as f32,
                stream,
            );
            if code != 0 {
                candle_core::bail!("fused KDA failed with CUDA error {code}")
            }
            return Ok((out, next, memory));
        }
    }
    reference(
        input, f, gate, hist, conv, rate, bias, norm, state, lower, eps,
    )
}

#[allow(clippy::too_many_arguments)]
fn reference(
    input: &Tensor,
    f: &Tensor,
    gate: &Tensor,
    hist: &Tensor,
    conv: &Tensor,
    rate: &Tensor,
    bias: &Tensor,
    norm: &Tensor,
    state: &Tensor,
    lower: f64,
    eps: f64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (h, d, _) = state.dims3()?;
    let (n, w) = (input.dim(0)?, h * d);
    let all = Tensor::cat(&[hist, &input.narrow(1, 0, 3 * w)?], 0)?;
    let history = all.narrow(0, n, 3)?.copy()?;
    let raw = all.to_dtype(DType::F32)?;
    let term = |j| raw.narrow(0, j, n)?.broadcast_mul(&conv.get(j)?);
    let z = ((term(0)? + term(1)?)? + (term(2)? + term(3)?)?)?
        .silu()?
        .reshape((n, 3, h, d))?;
    let slice = |i| z.narrow(1, i, 1)?.squeeze(1)?.contiguous();
    let unit = |y: Tensor| y.broadcast_div(&(y.sqr()?.sum_keepdim(2)? + 1e-6)?.sqrt()?);
    let q = (unit(slice(0)?)? * (d as f64).sqrt().recip())?;
    let k = unit(slice(1)?)?;
    let sigmoid = |x: Tensor| (x.neg()?.exp()? + 1.)?.recip();
    let f = f
        .to_dtype(DType::F32)?
        .broadcast_add(bias)?
        .reshape((n, h, d))?;
    let decay = (sigmoid(f.broadcast_mul(&rate.reshape((1, h, 1))?)?)? * lower)?;
    let beta = sigmoid(input.narrow(1, 3 * w, h)?.to_dtype(DType::F32)?)?;
    let (y, memory) = scan(&q, &k, &slice(2)?, &decay, &beta, state)?;
    let y = y
        .broadcast_div(&(y.sqr()?.mean_keepdim(2)? + eps)?.sqrt()?)?
        .broadcast_mul(norm)?;
    let out =
        (y.reshape((n, w))? * sigmoid(gate.to_dtype(DType::F32)?)?)?.to_dtype(input.dtype())?;
    Ok((out, history, memory))
}
#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn channel_decay() -> Result<()> {
        let dev = &Device::Cpu;
        let q = Tensor::new(&[[[1f32, 1.]]], dev)?;
        let s = Tensor::new(&[[[1f32, 2.], [3., 4.]]], dev)?;
        let g = Tensor::new(&[[[0f32, 0.5f32.ln()]]], dev)?;
        let b = Tensor::zeros((1, 1), DType::F32, dev)?;
        let (y, _) = scan(&q, &q, &q, &g, &b, &s)?;
        assert_eq!(y.flatten_all()?.to_vec1::<f32>()?, [2., 5.]);
        assert!(scan(&q, &q, &q, &g, &q, &s).is_err());
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_prefill_and_decode() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for d in [64, 128] {
            let x = Tensor::rand(-0.1f32, 0.1, (11, 3, d), &Device::Cpu)?;
            let k = Tensor::rand(-0.15f32, 0.15, x.shape(), &Device::Cpu)?;
            let g = Tensor::rand(-1.0f32, 0., x.shape(), &Device::Cpu)?;
            let b = Tensor::rand(0f32, 1., (11, 3), &Device::Cpu)?;
            let s = Tensor::rand(-0.1f32, 0.1, (3, d, d), &Device::Cpu)?;
            let (expected, final_state) = scan(&x, &k, &x, &g, &b, &s)?;
            let mut state = s.to_device(&dev)?;
            let mut outputs = vec![];
            for (i, n) in [(0, 4), (4, 6), (10, 1)] {
                let part = |t: &Tensor| t.to_device(&dev)?.narrow(0, i, n);
                let (out, next) = scan(
                    &part(&x)?,
                    &part(&k)?,
                    &part(&x)?,
                    &part(&g)?,
                    &part(&b)?,
                    &state,
                )?;
                outputs.push(out);
                state = next;
            }
            for (a, e) in [(Tensor::cat(&outputs, 0)?, expected), (state, final_state)] {
                assert!(
                    (a.to_device(&Device::Cpu)? - e)?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?
                        < 1e-5
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn fused_matches_reference() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for dt in [DType::BF16, DType::F16] {
            for d in [64, 128] {
                for n in [1, 2, 3, 17] {
                    let h = 3;
                    let w = h * d;
                    let rand =
                        |s: Vec<usize>, ty| Tensor::rand(-0.5f32, 0.5, s, &dev)?.to_dtype(ty);
                    let x = rand(vec![n, 3 * w + h + 2 * d], dt)?;
                    let f = rand(vec![n, w], dt)?;
                    let g = rand(vec![n, w], dt)?;
                    let hist = rand(vec![3, 3 * w], dt)?;
                    let fp = DType::F32;
                    let conv = rand(vec![4, 3 * w], fp)?;
                    let rate = rand(vec![h], fp)?;
                    let bias = rand(vec![w], fp)?;
                    let norm = rand(vec![d], fp)?;
                    let state = rand(vec![h, d, d], fp)?;
                    let a = forward(
                        &x, &f, &g, &hist, &conv, &rate, &bias, &norm, &state, -5., 1e-5,
                    )?;
                    let b = reference(
                        &x, &f, &g, &hist, &conv, &rate, &bias, &norm, &state, -5., 1e-5,
                    )?;
                    for (y, z, tol) in [(a.0, b.0, 0.008), (a.1, b.1, 0.), (a.2, b.2, 1e-5)] {
                        let err = (y.to_dtype(fp)? - z.to_dtype(fp)?)?
                            .abs()?
                            .max_all()?
                            .to_scalar::<f32>()?;
                        assert!(err <= tol, "n={n} d={d} err={err}");
                    }
                }
            }
        }
        Ok(())
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "microbenchmark the projected GLM Flash KDA block on one GPU"]
    fn benchmark() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let (h, d) = (64, 128);
        let w = h * d;
        for n in [1, 128, 1024] {
            let rand = |s: Vec<usize>, ty| Tensor::rand(-0.5f32, 0.5, s, &dev)?.to_dtype(ty);
            let dt = DType::BF16;
            let x = rand(vec![n, 3 * w + h + 2 * d], dt)?;
            let f = rand(vec![n, w], dt)?;
            let g = rand(vec![n, w], dt)?;
            let hist = rand(vec![3, 3 * w], dt)?;
            let fp = DType::F32;
            let conv = rand(vec![4, 3 * w], fp)?;
            let rate = rand(vec![h], fp)?;
            let bias = rand(vec![w], fp)?;
            let norm = rand(vec![d], fp)?;
            let state = rand(vec![h, d, d], fp)?;
            for (name, op) in [
                (
                    "reference",
                    reference as fn(_, _, _, _, _, _, _, _, _, _, _) -> _,
                ),
                ("fused", forward),
            ] {
                let run = || {
                    op(
                        &x, &f, &g, &hist, &conv, &rate, &bias, &norm, &state, -5., 1e-5,
                    )
                };
                for _ in 0..5 {
                    run()?;
                }
                dev.synchronize()?;
                let reps = if n == 1 { 300 } else { 30 };
                let start = std::time::Instant::now();
                for _ in 0..reps {
                    run()?;
                }
                dev.synchronize()?;
                println!("n={n} {name} {:?}", start.elapsed() / reps);
            }
        }
        Ok(())
    }
}

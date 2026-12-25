//! Single-token independent hyper-connections. The pre and post gates do
//! not have a residual mixing matrix. A head only needs the pre gates.
use crate::{kernels::ffi, mla::get_cuda_ptr};
use candle_core::{DType, Result, Tensor};

fn dimensions(x: &Tensor) -> Result<(usize, usize)> {
    let (n, m, d) = x.dims3()?;
    if n != 1
        || m == 0
        || m > 65535
        || d == 0
        || d > (i32::MAX as usize - 256) / m
        || x.dtype() != DType::BF16
        || !x.is_contiguous()
        || !x.device().is_cuda()
    {
        candle_core::bail!("Expected contiguous CUDA BF16 hidden state [1, streams, width]")
    }
    Ok((m, d))
}

fn compatible(x: &Tensor, y: &Tensor, ty: DType) -> bool {
    y.is_contiguous() && x.device().same_device(y.device()) && y.dtype() == ty
}

/// Return the collapsed BF16 activation and scaled FP32 gates (pre, then post).
pub fn decode(
    x: &Tensor,
    weight: &Tensor,
    scale: &Tensor,
    bias: &Tensor,
    eps: f32,
    floor: f32,
    magnitude: f32,
) -> Result<(Tensor, Tensor)> {
    let (m, d) = dimensions(x)?;
    let rows = bias.dims1()?;
    if (rows != m && rows != 2 * m)
        || weight.dims() != [rows, m * d]
        || scale.dims() != [rows / m]
        || ![weight, scale, bias]
            .iter()
            .all(|y| compatible(x, y, DType::F32))
    {
        candle_core::bail!("Invalid independent hyper-connection weights")
    }
    let dev = x.device();
    let stream = *dev.as_cuda_device()?.cu_stream() as i64;
    // Both buffers are fully written on the input stream.
    let coeff = unsafe { Tensor::empty_((1, rows), DType::F32, dev)? };
    let y = unsafe { Tensor::empty_((1, d), DType::BF16, dev)? };
    let status = unsafe {
        ffi::ihc_decode(
            get_cuda_ptr(x)?,
            get_cuda_ptr(weight)?.cast(),
            get_cuda_ptr(scale)?.cast(),
            get_cuda_ptr(bias)?.cast(),
            get_cuda_ptr(&coeff)? as *mut f32,
            get_cuda_ptr(&y)? as *mut _,
            m as i32,
            d as i32,
            rows as i32,
            eps,
            floor,
            magnitude,
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("CUDA independent hyper-connection decode failed: {status}")
    }
    Ok((y, coeff))
}

/// Add the scaled branch to each residual stream without materializing FP32 activations.
pub fn merge(x: &Tensor, coeff: &Tensor, branch: &Tensor) -> Result<Tensor> {
    let (m, d) = dimensions(x)?;
    if coeff.dims() != [1, 2 * m]
        || branch.dims() != [1, d]
        || !compatible(x, coeff, DType::F32)
        || !compatible(x, branch, DType::BF16)
    {
        candle_core::bail!("Invalid independent hyper-connection merge inputs")
    }
    let stream = *x.device().as_cuda_device()?.cu_stream() as i64;
    let out = unsafe { Tensor::empty_((1, m, d), DType::BF16, x.device())? };
    let status = unsafe {
        ffi::ihc_merge(
            get_cuda_ptr(x)?,
            get_cuda_ptr(coeff)?.cast(),
            get_cuda_ptr(branch)?,
            get_cuda_ptr(&out)? as *mut _,
            m as i32,
            d as i32,
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("CUDA independent hyper-connection merge failed: {status}")
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn matches_independent_stream_gates() -> Result<()> {
        let dev = &Device::new_cuda(0)?;
        let check = |got: &Tensor, expected: &Tensor, limit: f32| -> Result<()> {
            let err = (got.to_dtype(DType::F32)? - expected)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(err < limit, "max error {err}");
            Ok(())
        };
        for (m, d) in [(3, 257), (4, 3072)] {
            let random = |n| Tensor::randn(0f32, 0.1, n, dev);
            let x = random(m * d)?.reshape((1, m, d))?.to_dtype(DType::BF16)?;
            let xf = x.to_dtype(DType::F32)?;
            let inv = (xf.sqr()?.mean_all()? + 1e-5)?.sqrt()?.recip()?;
            for groups in 1..=2 {
                let w = random(groups * m * m * d)?.reshape((groups * m, m * d))?;
                let scale = random(groups)?;
                let bias = random(groups * m)?;
                let (y, g) = decode(&x, &w, &scale, &bias, 1e-5, 0.003, 2.)?;
                let dot = xf.flatten_from(1)?.matmul(&w.t()?)?.broadcast_mul(&inv)?;
                let z = dot
                    .reshape((groups, m))?
                    .broadcast_mul(&scale.unsqueeze(1)?)?
                    .reshape((1, groups * m))?
                    .broadcast_add(&bias)?;
                let gates = candle_nn::ops::sigmoid(&z)?;
                let pre = (gates.narrow(1, 0, m)? + 0.003)?;
                check(&g.narrow(1, 0, m)?, &pre, 1e-5)?;
                check(&y, &xf.broadcast_mul(&pre.unsqueeze(2)?)?.sum(1)?, 0.004)?;
                if groups == 2 {
                    let post = ((gates.narrow(1, m, m)? * 2.)? + 0.003)?;
                    check(&g.narrow(1, m, m)?, &post, 1e-5)?;
                    let expected = (&xf
                        + post
                            .unsqueeze(2)?
                            .broadcast_mul(&y.to_dtype(DType::F32)?.unsqueeze(1)?)?)?;
                    check(&merge(&x, &g, &y)?, &expected, 0.005)?;
                } else {
                    assert!(merge(&x, &g, &y).is_err());
                }
            }
        }
        Ok(())
    }
}

//! Single-sequence speculative verification with an in-place convolution slot.
use super::get_metal_slice;
use candle_core::{DType, Result, Tensor};

pub fn conv(
    x: &Tensor,
    w: &Tensor,
    state: &mut Tensor,
    slot: &Tensor,
    snap: &Tensor,
) -> Result<Option<Tensor>> {
    let (n, c) = x.dims2()?;
    let capacity = state.dim(0)?;
    if !(1..=8).contains(&n)
        || c == 0
        || c > i32::MAX as usize / 24
        || capacity == 0
        || capacity > u32::MAX as usize / (3 * c)
        || !matches!(x.dtype(), DType::F32 | DType::BF16)
        || !x.device().is_metal()
        || w.dims() != [c, 1, 4]
        || w.dtype() != x.dtype()
        || state.dims() != [capacity, c, 3]
        || state.dtype() != DType::F32
        || slot.dtype() != DType::I64
        || slot.dims() != [1]
        || snap.dims() != [n, c, 3]
        || snap.dtype() != x.dtype()
        || [x, w, &*state, slot, snap]
            .iter()
            .any(|t| !t.is_contiguous() || !t.device().same_device(x.device()))
    {
        return Ok(None);
    }
    let slot = get_metal_slice(slot)?;
    super::launch_conv_fwd(
        x,
        w,
        None,
        state,
        Some(snap),
        metal_kernels::ConvSequences::Verify {
            slot: slot.storage.buffer(),
            offset: slot.offset_in_bytes,
            tokens: n as u32,
            capacity: capacity as u32,
        },
        true,
    )
    .map(Some)
}

#[test]
fn verify_conv_matches_packed_with_nonzero_slot() -> Result<()> {
    let dev = candle_core::Device::new_metal(0)?;
    for dtype in [DType::F32, DType::BF16] {
        let c = 512;
        let n = 8;
        let x = Tensor::randn(0f32, 0.5, (n, c), &dev)?.to_dtype(dtype)?;
        let w = Tensor::randn(0f32, 0.5, (c, 1, 4), &dev)?.to_dtype(dtype)?;
        // Metal storage clones can alias. Allocate the reference state separately.
        let first = Tensor::randn(0f32, 0.5, (1, c, 3), &dev)?;
        let mut packed = Tensor::randn(0f32, 0.5, (1, c, 3), &dev)?;
        let mut state = Tensor::cat(&[&first, &packed], 0)?;
        let slot = Tensor::new(&[1i64], &dev)?;
        let offsets = Tensor::new(&[0u32, n as u32], &dev)?;
        let snap = Tensor::zeros((n, c, 3), dtype, &dev)?;
        let reference = Tensor::zeros((n, c, 3), dtype, &dev)?;
        let expected = super::causal_conv1d_fwd(
            &x,
            &w,
            None,
            &mut packed,
            Some(&reference),
            Some(&offsets),
            true,
        )?;
        let y = conv(&x, &w, &mut state, &slot, &snap)?.unwrap();
        for (a, b) in [
            (y, expected),
            (snap, reference),
            (state.get(0)?, first.get(0)?),
            (state.get(1)?, packed.get(0)?),
        ] {
            assert_eq!(
                (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?,
                0.
            );
        }
    }
    Ok(())
}

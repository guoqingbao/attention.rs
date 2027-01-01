//! Packed GGUF [Q, K, V, Z] and [beta, alpha] projections.

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Module, Result, Tensor};
use std::sync::Arc;

#[cfg(feature = "cuda")]
use super::{cuda_full_write_output, ffi, get_cuda_const_ptr, get_cuda_mut_ptr};

enum Weight {
    Dense(Tensor),
    Quantized(QMatMul, Tensor),
    #[cfg(feature = "cuda")]
    Tiles(Tensor, ffi::GdnQ8Layout),
}

pub struct GgufQkvz {
    weight: Weight,
    ba: Tensor,
    value: usize,
}

impl GgufQkvz {
    /// The checkpoint groups V, Z, beta and alpha by repetition. Restore key
    /// head order before selecting the local heads of this tensor-parallel rank.
    pub fn new(
        weight: Arc<QTensor>,
        ba: Tensor,
        key_heads: usize,
        value_head_dim: usize,
        rank: usize,
        world: usize,
    ) -> Result<Self> {
        let dev = ba.device();
        let (rows, hidden) = weight.shape().dims2()?;
        let (ba_rows, cols) = ba.dims2()?;
        let heads = ba_rows / 2;
        let value = heads.saturating_mul(value_head_dim);
        if !dev.same_device(&weight.device())
            || hidden == 0
            || hidden != cols
            || rank >= world
            || key_heads == 0
            || key_heads % world != 0
            || ba_rows % 2 != 0
            || heads % key_heads != 0
            || value == 0
            || rows % 2 != 0
            || rows / 2 <= value
            || (rows / 2 - value) % key_heads != 0
            || rows > u32::MAX as usize
        {
            candle_core::bail!("invalid GDN QKVZ/BA weights or head partition");
        }
        let key = rows / 2 - value;
        let repeats = heads / key_heads;
        let local = heads / world;
        let head = |i: usize| {
            let h = rank * local + i;
            (h % repeats) * key_heads + h / repeats
        };
        let ba_order: Vec<_> = (0..2 * local)
            .map(|i| ((i / local) * heads + head(i % local)) as u32)
            .collect();
        let ba = ba.index_select(&Tensor::new(ba_order.as_slice(), dev)?, 0)?;
        let value_local = value / world;

        #[cfg(feature = "cuda")]
        if dev.is_cuda()
            && weight.dtype() == GgmlDType::Q8_0
            && matches!(ba.dtype(), DType::F16 | DType::BF16)
            && hidden % 32 == 0
            && hidden <= 65535 * 128
            && rows.saturating_mul(hidden) <= i32::MAX as usize
        {
            let cuda = dev.as_cuda_device()?;
            let sm = crate::cuda_utils::sm_version(cuda).unwrap_or(0);
            if sm >= 80 || (sm >= 75 && ba.dtype() == DType::F16) {
                let layout = ffi::GdnQ8Layout {
                    hidden: hidden as i32,
                    key: (key / world) as i32,
                    value: value_local as i32,
                    heads: local as i32,
                };
                let bytes = (rows / world).next_multiple_of(16) * (hidden / 32) * 34;
                let tiles = cuda_full_write_output(bytes, DType::U8, dev)?;
                let rc = unsafe {
                    ffi::gdn_q8_pack(
                        weight.device_ptr()?.cast(),
                        crate::qwen4::get_cuda_ptr_mut(&tiles)?,
                        layout,
                        key_heads as i32,
                        rank as i32,
                        world as i32,
                        *cuda.cu_stream() as i64,
                    )
                };
                if rc != 0 {
                    candle_core::bail!("GDN Q8_0 pack failed: {rc}");
                }
                return Ok(Self {
                    weight: Weight::Tiles(tiles, layout),
                    ba,
                    value: value_local,
                });
            }
        }
        let mut order = Vec::with_capacity(rows / world);
        for start in [0, key] {
            order.extend((0..key / world).map(|i| (start + rank * (key / world) + i) as u32));
        }
        for start in [2 * key, 2 * key + value] {
            for i in 0..local {
                let offset = start + head(i) * value_head_dim;
                order.extend((offset..offset + value_head_dim).map(|r| r as u32));
            }
        }
        let order = Tensor::new(order.as_slice(), dev)?;
        let weight = if dev.is_metal() && weight.dtype() == GgmlDType::Q8_0 {
            // Candle's Metal Q8_0 matvec and matmul consume the original
            // checkpoint. Reorder the projected columns, keeping weights packed.
            Weight::Quantized(QMatMul::from_arc(weight)?, order)
        } else {
            // Includes Volta FP16 GEMM. Restore the weights once at load time.
            let dense = weight.dequantize(dev)?.to_dtype(ba.dtype())?;
            Weight::Dense(dense.index_select(&order, 0)?)
        };
        Ok(Self {
            weight,
            ba,
            value: value_local,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<[Tensor; 4]> {
        let (_rows, hidden) = x.dims2()?;
        let ba = &self.ba;
        if hidden != ba.dim(1)? || !ba.device().same_device(x.device()) || x.dtype() != ba.dtype() {
            candle_core::bail!("GDN input must match the projection width, device and dtype");
        }
        let qkvz = match &self.weight {
            Weight::Dense(w) => x.matmul(&w.t()?)?,
            Weight::Quantized(w, order) => {
                let projected = w.forward(&x.to_dtype(DType::F32)?.contiguous()?)?;
                let ba = x.matmul(&ba.t()?)?;
                #[cfg(feature = "metal")]
                if let Some(y) =
                    crate::qwen4::metal::try_gdn_unpack(&projected, &ba, self.value, Some(order))?
                {
                    return Ok(y);
                }
                let local = projected.index_select(order, 1)?.to_dtype(x.dtype())?;
                return unpack_projected(&local, &ba, self.value);
            }
            #[cfg(feature = "cuda")]
            Weight::Tiles(tiles, layout) => {
                if (1..=8).contains(&_rows)
                    && [x, ba]
                        .iter()
                        .all(|t| t.is_contiguous() && t.layout().start_offset() % 4 == 0)
                {
                    return project(x, ba, tiles, *layout);
                }
                x.matmul(&expand(tiles, *layout, x.dtype())?.t()?)?
            }
        };
        unpack_projected(&qkvz, &x.matmul(&ba.t()?)?, self.value)
    }
}

/// Split the two contiguous projections without changing output precision.
pub fn unpack_projected(qkvz: &Tensor, ba: &Tensor, value: usize) -> Result<[Tensor; 4]> {
    let (rows, total) = qkvz.dims2()?;
    let (ba_rows, channels) = ba.dims2()?;
    if rows != ba_rows || value >= total || channels % 2 != 0 {
        candle_core::bail!("inconsistent packed GDN projections");
    }
    #[cfg(feature = "metal")]
    if let Some(y) = crate::qwen4::metal::try_gdn_unpack(qkvz, ba, value, None)? {
        return Ok(y);
    }
    let width = total - value;
    let heads = channels / 2;
    #[cfg(feature = "cuda")]
    if let Some(y) = super::try_unpack_projected(qkvz, ba, width, value, heads)? {
        return Ok(y);
    }
    Ok([
        qkvz.narrow(1, 0, width)?.contiguous()?,
        qkvz.narrow(1, width, value)?.contiguous()?,
        ba.narrow(1, 0, heads)?.contiguous()?,
        ba.narrow(1, heads, heads)?.contiguous()?,
    ])
}

#[cfg(feature = "cuda")]
fn expand(tiles: &Tensor, l: ffi::GdnQ8Layout, dtype: DType) -> Result<Tensor> {
    let dev = tiles.device();
    let shape = (2 * (l.key + l.value) as usize, l.hidden as usize);
    let w = cuda_full_write_output(shape, dtype, dev)?;
    let rc = unsafe {
        ffi::gdn_q8_expand(
            crate::qwen4::get_cuda_ptr(tiles)?,
            get_cuda_mut_ptr(&w)?,
            l,
            dtype == DType::BF16,
            *dev.as_cuda_device()?.cu_stream() as i64,
        )
    };
    if rc != 0 {
        candle_core::bail!("GDN Q8_0 expansion failed: {rc}");
    }
    Ok(w)
}

#[cfg(feature = "cuda")]
fn project(x: &Tensor, ba: &Tensor, tiles: &Tensor, l: ffi::GdnQ8Layout) -> Result<[Tensor; 4]> {
    let dev = x.device();
    let rows = x.dim(0)?;
    let alloc = |w: i32| cuda_full_write_output((rows, w as usize), x.dtype(), dev);
    let y = [
        alloc(2 * l.key + l.value)?,
        alloc(l.value)?,
        alloc(l.heads)?,
        alloc(l.heads)?,
    ];
    let rc = unsafe {
        ffi::gdn_q8_project(
            get_cuda_const_ptr(x)?,
            crate::qwen4::get_cuda_ptr(tiles)?,
            get_cuda_const_ptr(ba)?,
            get_cuda_mut_ptr(&y[0])?,
            get_cuda_mut_ptr(&y[1])?,
            get_cuda_mut_ptr(&y[2])?,
            get_cuda_mut_ptr(&y[3])?,
            rows as i32,
            l,
            x.dtype() == DType::BF16,
            *dev.as_cuda_device()?.cu_stream() as i64,
        )
    };
    if rc != 0 {
        candle_core::bail!("GDN Q8_0 projection failed: {rc}");
    }
    Ok(y)
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn q8_qkvz_preserves_weights_and_bf16_projection() -> Result<()> {
    use candle_core::quantized::{GgmlDType, QTensor};
    let dev = candle_core::Device::new_cuda(0)?;
    if crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 80 {
        return Ok(());
    }
    let w = Tensor::randn(0f32, 0.05, (12288, 2048), &dev)?;
    let w = Arc::new(QTensor::quantize_on_device(&w, GgmlDType::Q8_0, &dev)?);
    let ba = Tensor::randn(0f32, 0.05, (64, 2048), &dev)?.to_dtype(DType::BF16)?;
    let packed = GgufQkvz::new(w.clone(), ba.clone(), 16, 128, 0, 1)?;
    let ba = ba
        .reshape((2, 2, 16, 2048))?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((64, 2048))?;
    let Weight::Tiles(tiles, layout) = &packed.weight else {
        panic!("expected packed Q8_0")
    };
    let dense = w.dequantize(&dev)?.to_dtype(DType::BF16)?;
    let restore = |offset| {
        dense
            .narrow(0, offset, 4096)?
            .reshape((2, 16, 128, 2048))?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((4096, 2048))
    };
    let expected = Tensor::cat(
        &[dense.narrow(0, 0, 4096)?, restore(4096)?, restore(8192)?],
        0,
    )?;
    assert_eq!(
        (expand(tiles, *layout, DType::BF16)? - &expected)?
            .to_dtype(DType::F32)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?,
        0.
    );
    for n in [1, 2, 3, 4, 5, 6, 7, 8, 11] {
        let x = Tensor::randn(0f32, 0.5, (n, 2048), &dev)?.to_dtype(DType::BF16)?;
        let [qkv, z, b, a] = packed.forward(&x)?;
        let y = Tensor::cat(&[qkv, z], 1)?;
        let ba_diff = (Tensor::cat(&[b, a], 1)?.to_dtype(DType::F32)?
            - x.matmul(&ba.t()?)?.to_dtype(DType::F32)?)?
        .abs()?;
        assert!(ba_diff.max_all()?.to_scalar::<f32>()? <= 0.03125);
        let reference = x.matmul(&expected.t()?)?;
        let diff = (y.to_dtype(DType::F32)? - reference.to_dtype(DType::F32)?)?.abs()?;
        let max = diff.max_all()?.to_scalar::<f32>()?;
        let mean = diff.mean_all()?.to_scalar::<f32>()?;
        assert!(
            max <= 0.03125 && mean < 1e-5,
            "rows {n} max {max} mean {mean}"
        );
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn q8_qkvz_matches_rank_local_dense_slices() -> Result<()> {
    use candle_core::quantized::{GgmlDType, QTensor};
    let dev = candle_core::Device::new_cuda(0)?;
    let sm = crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0);
    // Exercise non-power-of-two groups, partial output tiles, and input
    // widths that end partway through a BA staging iteration.
    for (hidden, kh, vh, kd, vd, world) in [
        (96, 2, 6, 7, 9, 2),
        (256, 4, 4, 64, 32, 1),
        (1536, 8, 32, 128, 64, 2),
    ] {
        let (key, value, heads) = (kh * kd / world, vh * vd / world, vh / world);
        let w = Tensor::randn(0f32, 0.05, (2 * world * (key + value), hidden), &dev)?;
        let w = Arc::new(QTensor::quantize_on_device(&w, GgmlDType::Q8_0, &dev)?);
        for dtype in [DType::F16, DType::BF16] {
            if dtype == DType::BF16 && sm < 80 {
                continue;
            }
            let dense = w.dequantize(&dev)?.to_dtype(dtype)?;
            for rank in 0..world {
                let ba = Tensor::randn(0f32, 0.05, (2 * vh, hidden), &dev)?.to_dtype(dtype)?;
                let packed = GgufQkvz::new(w.clone(), ba.clone(), kh, vd, rank, world)?;
                let ba = ba
                    .reshape((2, vh / kh, kh, hidden))?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape((2, vh, hidden))?
                    .narrow(1, rank * heads, heads)?
                    .contiguous()?
                    .reshape((2 * heads, hidden))?;

                let restore = |offset| {
                    dense
                        .narrow(0, offset, world * value)?
                        .reshape((vh / kh, kh, vd, hidden))?
                        .transpose(0, 1)?
                        .contiguous()?
                        .reshape((world * value, hidden))?
                        .narrow(0, rank * value, value)
                };
                let expected = Tensor::cat(
                    &[
                        dense.narrow(0, rank * key, key)?,
                        dense.narrow(0, (world + rank) * key, key)?,
                        restore(2 * world * key)?,
                        restore(world * (2 * key + value))?,
                    ],
                    0,
                )?;
                let peak = |a: Tensor, b: Tensor| {
                    (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()
                };
                let restored = match &packed.weight {
                    Weight::Tiles(tiles, layout) => expand(tiles, *layout, dtype)?,
                    Weight::Dense(d) if sm < 75 => d.clone(),
                    _ => panic!("unexpected projection"),
                };
                assert_eq!(peak(restored, expected.clone())?, 0.);
                for n in [1, 3, 8, 9] {
                    let x = Tensor::randn(0f32, 0.5, (n, hidden), &dev)?.to_dtype(dtype)?;
                    let [qkv, z, b, a] = packed.forward(&x)?;
                    assert_eq!(qkv.dims(), [n, 2 * key + value]);
                    assert_eq!(z.dims(), [n, value]);
                    assert_eq!(b.dims(), [n, heads]);
                    assert_eq!(a.dims(), [n, heads]);
                    let err = peak(Tensor::cat(&[qkv, z], 1)?, x.matmul(&expected.t()?)?)?;
                    let ba_err = peak(Tensor::cat(&[b, a], 1)?, x.matmul(&ba.t()?)?)?;
                    let limit = if dtype == DType::F16 {
                        0.00391
                    } else {
                        0.03125
                    };
                    assert!(
                        err <= limit && ba_err <= limit,
                        "{dtype:?} rank {rank}, rows {n}, errors {err} {ba_err}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn q8_qkvz_backend_order_and_dense_fallback() -> Result<()> {
    use candle_core::Device;
    #[cfg(feature = "metal")]
    let dev = Device::new_metal(0)?;
    #[cfg(not(feature = "metal"))]
    let dev = Device::Cpu;
    // A one-hot input returns the first weight column. Its row IDs expose
    // swapped Q/K segments or interleaved V/Z and beta/alpha heads.
    let column = |rows: usize| -> Result<Tensor> {
        Tensor::arange(0u32, rows as u32, &Device::Cpu)?
            .to_dtype(DType::F32)?
            .reshape((rows, 1))?
            .broadcast_as((rows, 256))?
            .contiguous()
    };
    let src = column(48)?;
    let ba = column(8)?.to_device(&dev)?;
    let w = Arc::new(QTensor::quantize_on_device(&src, GgmlDType::Q8_0, &dev)?);
    let x = Tensor::eye(256, DType::F32, &Device::Cpu)?.narrow(0, 0, 1)?;
    for rank in 0..2 {
        let projection = GgufQkvz::new(w.clone(), ba.clone(), 2, 4, rank, 2)?;
        let channels = |start: usize| (start..start + 4).map(|v| v as f32);
        let values =
            |start: usize| channels(start + rank * 4).chain(channels(start + rank * 4 + 8));
        let expected = [
            channels(rank * 4)
                .chain(channels(8 + rank * 4))
                .chain(values(16))
                .collect::<Vec<_>>(),
            values(32).collect(),
            vec![rank as f32, (rank + 2) as f32],
            vec![(rank + 4) as f32, (rank + 6) as f32],
        ];
        for n in [1, 4, 9] {
            let input = x.broadcast_as((n, 256))?.contiguous()?.to_device(&dev)?;
            let result = projection.forward(&input)?;
            for (y, target) in result.iter().zip(&expected) {
                assert_eq!(y.dims(), [n, target.len()]);
                for row in y.to_vec2::<f32>()? {
                    for (a, b) in row.iter().zip(target) {
                        assert!((a - b).abs() < 0.05, "rank {rank}: {a} != {b}");
                    }
                }
            }
        }
    }
    assert!(GgufQkvz::new(w.clone(), ba.clone(), 2, 4, 0, 0).is_err());
    assert!(GgufQkvz::new(w.clone(), ba.clone(), 2, 4, 2, 2).is_err());
    assert!(GgufQkvz::new(w, ba, 3, 4, 0, 1).is_err());
    Ok(())
}

#[cfg(all(test, feature = "metal"))]
#[test]
fn metal_unpack_matches_gather_cast_and_slices() -> Result<()> {
    use crate::qwen4::metal::try_gdn_unpack;
    let dev = candle_core::Device::new_metal(0)?;
    // Nonzero buffer offsets, partial threadgroups and a rank-local selection.
    let src = Tensor::randn(0f32, 1., (9, 640), &dev)?.narrow(0, 1, 8)?;
    let ids: Vec<_> = (0..320u32).map(|i| (i * 67) % 640).collect();
    let order = Tensor::new(ids.as_slice(), &dev)?;
    for dtype in [DType::F16, DType::BF16, DType::F32] {
        let ba = Tensor::randn(0f32, 1., (9, 12), &dev)?
            .to_dtype(dtype)?
            .narrow(0, 1, 8)?;
        let ordered = src.index_select(&order, 1)?.to_dtype(dtype)?;
        for (x, map) in [(&src, Some(&order)), (&ordered, None)] {
            let actual = try_gdn_unpack(x, &ba, 96, map)?.unwrap();
            let expected = [
                ordered.narrow(1, 0, 224)?,
                ordered.narrow(1, 224, 96)?,
                ba.narrow(1, 0, 6)?,
                ba.narrow(1, 6, 6)?,
            ];
            for (y, reference) in actual.iter().zip(expected) {
                assert_eq!(y.dtype(), dtype);
                assert!(y.is_contiguous());
                assert_eq!(
                    y.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                    reference
                        .contiguous()?
                        .to_dtype(DType::F32)?
                        .to_vec2::<f32>()?
                );
            }
        }
    }
    Ok(())
}

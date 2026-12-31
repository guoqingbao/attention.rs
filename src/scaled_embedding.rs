//! Row lookup for checkpoint-native scaled weights. All indexing happens on
//! the weight device. Only the selected blocks are converted to floating point.
use candle_core::{DType, Module, Result, Tensor};

#[derive(Clone, Copy)]
pub enum Format {
    Nvfp4 { global: f32 },
    Mxfp4,
    Fp8 { block: [usize; 2], ue8m0: bool },
}

pub struct ScaledEmbedding {
    weights: Tensor,
    scales: Tensor,
    scale_rows: Option<Tensor>,
    #[cfg(feature = "cuda")]
    last_row: Tensor,
    values: Tensor,
    scale_values: Option<Tensor>,
    width: usize,
    block_width: usize,
    dtype: DType,
}

fn e4m3(byte: u8) -> f32 {
    let exp = (byte >> 3) & 15;
    let mant = (byte & 7) as f32;
    let sign = if byte & 128 == 0 { 1. } else { -1. };
    sign * match exp {
        0 => mant / 512.,
        15 if mant == 7. => f32::NAN,
        _ => (1. + mant / 8.) * 2f32.powi(exp as i32 - 7),
    }
}

impl ScaledEmbedding {
    pub fn new(weights: &Tensor, scales: &Tensor, format: Format, dtype: DType) -> Result<Self> {
        let (rows, cols) = weights.dims2()?;
        let dev = weights.device();
        let (by, bx, fp4, global, exponent) = match format {
            Format::Nvfp4 { global } => (1, 16, true, global, false),
            Format::Mxfp4 => (1, 32, true, 1., true),
            Format::Fp8 {
                block: [y, x],
                ue8m0,
            } => (y, x, false, 1., ue8m0),
        };
        let width = if fp4 { cols * 2 } else { cols };
        if rows == 0
            || rows > u32::MAX as usize
            || by == 0
            || bx == 0
            || width == 0
            || !dev.same_device(scales.device())
            || !matches!(weights.dtype(), DType::U8 | DType::F8E4M3)
            || scales.dims2()? != (rows.div_ceil(by), width.div_ceil(bx))
        {
            candle_core::bail!("invalid scaled embedding layout")
        }
        let scale_rows = if by == 1 {
            None
        } else {
            Some(Tensor::from_vec(
                (0..rows).map(|i| (i / by) as u32).collect(),
                rows,
                dev,
            )?)
        };
        // Index a whole byte at a time. FP4 stores the even column in the low nibble.
        let values = if fp4 {
            let lut = [
                0f32, 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
            ];
            let data = (0..256)
                .flat_map(|v| [lut[v & 15], lut[v >> 4]])
                .collect::<Vec<_>>();
            Tensor::from_vec(data, (256, 2), dev)?
        } else {
            Tensor::from_vec((0..=255).map(e4m3).collect(), (256, 1), dev)?
        };
        let scale_values = match scales.dtype() {
            DType::F32 if !fp4 => None,
            DType::U8 | DType::F8E4M3 | DType::F8E8M0 => {
                let data = (0..=255)
                    .map(|b| {
                        if exponent {
                            match b {
                                0 => f32::from_bits(1 << 22),
                                255 => f32::NAN,
                                _ => f32::from_bits((b as u32) << 23),
                            }
                        } else {
                            e4m3(b) * global
                        }
                    })
                    .collect::<Vec<_>>();
                Some(Tensor::from_vec(data, 256, dev)?)
            }
            other => candle_core::bail!("unsupported embedding scale type {other:?}"),
        };
        Ok(Self {
            weights: weights.clone(),
            scales: scales.clone(),
            scale_rows,
            #[cfg(feature = "cuda")]
            last_row: Tensor::new((rows - 1) as u32, dev)?,
            values,
            scale_values,
            width,
            block_width: bx,
            dtype,
        })
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn device(&self) -> &candle_core::Device {
        self.weights.device()
    }
    pub fn rows(&self) -> usize {
        self.weights.dims()[0]
    }
}

impl Module for ScaledEmbedding {
    fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        let mut shape = ids.dims().to_vec();
        shape.push(self.width);
        let n = ids.elem_count();
        if n == 0 {
            return Tensor::zeros(shape, self.dtype, self.device());
        }
        if !matches!(ids.dtype(), DType::U32 | DType::I64 | DType::U8)
            || !ids.device().same_device(self.device())
            || n > u32::MAX as usize / self.width
        {
            candle_core::bail!("invalid scaled embedding indices or output size")
        }
        let ids = ids.flatten_all()?.contiguous()?;
        // Metal index_select already clamps. CUDA requires explicit bounds.
        #[cfg(feature = "cuda")]
        let ids = {
            let ids = ids.to_dtype(DType::U32)?;
            let last = self.last_row.broadcast_as(n)?;
            ids.le(&last)?.where_cond(&ids, &last)?
        };
        let bytes = self.weights.index_select(&ids, 0)?.flatten_all()?;
        let values = self
            .values
            .index_select(&bytes, 0)?
            .reshape((n, self.width))?;
        let scale_ids = match &self.scale_rows {
            Some(map) => map.index_select(&ids, 0)?,
            None => ids,
        };
        let scales = self.scales.index_select(&scale_ids, 0)?;
        let groups = scales.dim(1)?;
        let scales = match &self.scale_values {
            Some(lut) => lut.index_select(&scales.flatten_all()?, 0)?,
            None => scales,
        };
        let values = values
            .pad_with_zeros(1, 0, groups * self.block_width - self.width)?
            .reshape((n * groups, self.block_width))?
            .broadcast_mul(&scales.reshape((n * groups, 1))?)?
            .reshape((n, groups * self.block_width))?
            .narrow(1, 0, self.width)?;
        values.reshape(shape)?.to_dtype(self.dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scaled_rows_match_reference() -> Result<()> {
        #[cfg(feature = "metal")]
        let dev = candle_core::Device::new_metal(0)?;
        #[cfg(feature = "cuda")]
        let dev = candle_core::Device::new_cuda(0)?;
        let ids = Tensor::new(&[[2u32, 0], [1, 2]], &dev)?;
        let weights = Tensor::from_vec(vec![0xba_u8; 3 * 16], (3, 16), &dev)?;
        for (format, scales, groups) in [
            (
                Format::Nvfp4 { global: 2. },
                vec![48u8, 48, 56, 56, 64, 64],
                2,
            ),
            (Format::Mxfp4, vec![127u8, 128, 129], 1),
        ] {
            let scales = Tensor::from_vec(scales, (3, groups), &dev)?;
            let e = ScaledEmbedding::new(&weights, &scales, format, DType::F16)?;
            let rows = e.forward(&ids)?;
            assert_eq!(rows.dims(), &[2, 2, 32]);
            let actual = rows.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            for (&scale, row) in [4., 1., 2., 4.].iter().zip(actual.chunks_exact(32)) {
                assert_eq!(row, [-scale, -1.5 * scale].repeat(16));
            }
        }
        let weights = Tensor::from_vec(vec![56u8, 64, 48].repeat(3), (3, 3), &dev)?;
        let scales = Tensor::new(&[[1f32, 2.], [4., 8.]], &dev)?;
        let e = ScaledEmbedding::new(
            &weights,
            &scales,
            Format::Fp8 {
                block: [2, 2],
                ue8m0: false,
            },
            DType::F32,
        )?;
        assert_eq!(
            e.forward(&ids)?.flatten_all()?.to_vec1::<f32>()?,
            [4., 8., 4., 1., 2., 1., 1., 2., 1., 4., 8., 4.]
        );
        Ok(())
    }
}

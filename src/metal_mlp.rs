//! Captured, fixed-shape SwiGLU. The immediate producer writes directly into
//! the input slot. The consumer owns its result, so no graph storage escapes.
use crate::metal_mm8::{geometry, gguf_kernel, BF16_KERNEL};
use candle_core::{
    metal_backend::graph::MetalGraph, quantized::QTensor, DType, MetalStorage, Result, Storage,
    Tensor,
};
use metal::{Buffer, MTLSize};
use std::sync::Arc;

pub enum Projection<'a> {
    Gguf(&'a QTensor),
    Dense(&'a Tensor),
}

impl Projection<'_> {
    fn supports(&self, x: &Tensor, n: usize, k: usize) -> bool {
        match self {
            Self::Gguf(w) => {
                x.dtype() == DType::F32
                    && w.shape().dims() == [n, k]
                    && w.device().same_device(x.device())
                    && gguf_kernel(w.dtype()).is_some()
            }
            Self::Dense(w) => {
                x.dtype() == DType::BF16
                    && x.dims()[0] == 8
                    && w.dtype() == x.dtype()
                    && w.dims() == [n, k]
                    && w.is_contiguous()
                    && w.layout().start_offset() == 0
                    && w.device().same_device(x.device())
            }
        }
    }

    fn encode(
        &self,
        graph: &mut MetalGraph,
        lib: &metal::Library,
        x: &Arc<Buffer>,
        out: &Arc<Buffer>,
        (m, n, k): (usize, usize, usize),
    ) -> Result<()> {
        let (w, name) = match self {
            Self::Gguf(w) if m == 1 => {
                if !w.dtype().is_extended_gguf() {
                    return graph.quantized_mv(w, x, out);
                }
                // Match eager single-token accumulation, including F32 inputs.
                let name = gguf_kernel(w.dtype())
                    .unwrap()
                    .replace("gguf_mm8_", "gguf_mv_");
                return graph.dispatch(
                    lib,
                    &name,
                    &[&w.metal_buffer_arc()?, x, out],
                    &[k as u64, n as u64, m as u64],
                    MTLSize::new(n.div_ceil(4) as u64, 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
            Self::Gguf(w) => (w.metal_buffer_arc()?, gguf_kernel(w.dtype()).unwrap()),
            Self::Dense(w) => {
                let (storage, _) = w.storage_and_layout();
                let Storage::Metal(s) = &*storage else {
                    candle_core::bail!("Expected Metal weights")
                };
                (s.buffer_arc(), BF16_KERNEL)
            }
        };
        let (groups, threads) = geometry(n);
        graph.dispatch(
            lib,
            name,
            &[&w, x, out],
            &[k as u64, n as u64, m as u64],
            groups,
            threads,
        )
    }
}

pub struct SwiGluGraph {
    graph: MetalGraph,
    input: Tensor,
    output: Tensor,
}

impl SwiGluGraph {
    pub fn capture(
        x: &Tensor,
        gate: Projection<'_>,
        down: Projection<'_>,
        width: usize,
    ) -> Result<Option<Self>> {
        let dev = x.device().as_metal_device()?;
        let (m, hidden) = x.dims2()?;
        if !MetalGraph::supported(dev)
            || !(1..=8).contains(&m)
            || [hidden, width].iter().any(|&d| d == 0 || d % 256 != 0)
            || width > u32::MAX as usize / hidden / 2
            || !gate.supports(x, width * 2, hidden)
            || !down.supports(x, hidden, width)
        {
            return Ok(None);
        }
        let dtype = x.dtype();
        let silu = if dtype == DType::F32 {
            "silu_and_mul_float_vec4"
        } else {
            "silu_and_mul_bfloat_vec4"
        };
        let lib = metal_kernels::Kernels::default()
            .load_library(dev.device())
            .map_err(candle_core::Error::wrap)?;
        let mut graph = MetalGraph::new(dev, 3)?;
        let input = dev.new_buffer(m * hidden, dtype, "MLP input")?;
        let packed = dev.new_buffer(m * width * 2, dtype, "MLP gate/up")?;
        let activated = dev.new_buffer(m * width, dtype, "MLP activation")?;
        let output = dev.new_buffer(m * hidden, dtype, "MLP output")?;
        gate.encode(&mut graph, &lib, &input, &packed, (m, width * 2, hidden))?;
        // The vec4 activation has no bounds check. Each group writes exactly 256 elements.
        graph.dispatch(
            &lib,
            silu,
            &[&packed, &activated],
            &[width as u64, (width / 4) as u64],
            MTLSize::new((m * width / 256) as u64, 1, 1),
            MTLSize::new(64, 1, 1),
        )?;
        down.encode(&mut graph, &lib, &activated, &output, (m, hidden, width))?;
        let slot = |b| {
            Tensor::from_storage(
                Storage::Metal(MetalStorage::new(b, dev.clone(), m * hidden, dtype)),
                (m, hidden),
            )
        };
        Ok(Some(Self {
            graph,
            input: slot(input)?,
            output: slot(output)?,
        }))
    }

    fn matches(&self, x: &Tensor) -> bool {
        x.dims() == self.input.dims()
            && x.dtype() == self.input.dtype()
            && x.device().same_device(self.input.device())
    }

    // A mutable receiver keeps submission of the producer, ICB and consumer
    // exclusive even if multiple threads share the layer.
    pub fn replay_residual(
        &mut self,
        x: &Tensor,
        residual: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor> {
        if !self.matches(x)
            || !self.matches(residual)
            || !x.is_contiguous()
            || weight.dims() != [x.dim(1)?]
            || weight.dtype() != DType::F32
            || !weight.is_contiguous()
            || !weight.device().same_device(x.device())
        {
            candle_core::bail!("Incompatible residual RMSNorm graph inputs")
        }
        let (_, sum) = crate::norm::rms_norm_metal_impl(
            x,
            Some(residual),
            weight,
            eps,
            true,
            Some(&self.input),
        )?;
        self.graph.replay()?;
        sum + &self.output
    }

    pub fn replay_convolution(
        &mut self,
        x: &Tensor,
        first: &Tensor,
        second: &Tensor,
        kernel: &Tensor,
        block: usize,
    ) -> Result<Tensor> {
        if !self.matches(x)
            || x.dtype() != DType::BF16
            || [first, second, kernel]
                .iter()
                .any(|t| !x.device().same_device(t.device()))
        {
            candle_core::bail!("Incompatible DFlash2 graph inputs")
        }
        crate::topk::dflash_grouped_conv_metal(
            x,
            first,
            kernel,
            block,
            0,
            DType::BF16,
            Some(&self.input),
        )?;
        self.graph.replay()?;
        crate::topk::dflash_grouped_conv(&self.output, second, kernel, block, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal_mm8::{try_bf16_mm8, try_gguf_mm8};
    use crate::silu_and_mul::silu_and_mul;
    use candle_core::{
        quantized::{GgmlDType, QMatMul},
        Device, Module,
    };

    fn check(pairs: Vec<(Tensor, Tensor)>) -> Result<()> {
        // Compare only after subsequent replays to catch aliased outputs.
        for (actual, expected) in pairs {
            let delta = (actual.to_dtype(DType::F32)? - expected.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert_eq!(delta, 0.);
        }
        Ok(())
    }

    #[test]
    fn graph_replay_matches_eager_residual() -> Result<()> {
        let dev = Device::new_metal(0)?;
        if !MetalGraph::supported(dev.as_metal_device()?) {
            return Ok(());
        }
        let random = |n, k| Tensor::randn(0f32, 0.1, (n, k), &Device::Cpu)?.to_device(&dev);
        let q = |n, k, ty| {
            Ok::<_, candle_core::Error>(Arc::new(QTensor::quantize(&random(n, k)?, ty)?))
        };
        let gate = q(1536, 512, GgmlDType::Q3K)?;
        let down = q(512, 768, GgmlDType::Q6K)?;
        let weight = Tensor::randn(1f32, 0.1, 512, &dev)?;
        let project = |x: &Tensor, w: &Arc<QTensor>| -> Result<Tensor> {
            if x.dim(0)? == 1 {
                QMatMul::from_arc(w.clone())?.forward(x)
            } else {
                Ok(try_gguf_mm8(x, w)?.unwrap())
            }
        };
        let mut pairs = Vec::new();
        for rows in [1, 3, 5, 8] {
            let mut graph = SwiGluGraph::capture(
                &random(rows, 512)?,
                Projection::Gguf(&gate),
                Projection::Gguf(&down),
                768,
            )?
            .unwrap();
            for _ in 0..3 {
                let x = random(rows + 1, 512)?.narrow(0, 1, rows)?;
                let residual = random(rows, 512)?;
                let y = graph.replay_residual(&x, &residual, &weight, 1e-6)?;
                let sum = (&x + residual)?;
                let norm = candle_nn::ops::rms_norm(&sum, &weight, 1e-6)?;
                let activated = silu_and_mul(&project(&norm, &gate)?, 768)?;
                pairs.push((y, (sum + project(&activated, &down)?)?));
            }
        }
        check(pairs)
    }

    #[test]
    fn graph_replay_matches_eager_q2_0() -> Result<()> {
        let dev = Device::new_metal(0)?;
        if !MetalGraph::supported(dev.as_metal_device()?) {
            return Ok(());
        }
        let matrix = |rows: usize| {
            let mut data = vec![0; rows * 4 * 18];
            for (i, block) in data.chunks_exact_mut(18).enumerate() {
                block[..2].copy_from_slice(&[0, 0x28]);
                for (j, b) in block[2..].iter_mut().enumerate() {
                    *b = (i * 31 + j * 17) as u8;
                }
            }
            candle_core::quantized::ggml_file::qtensor_from_ggml(
                GgmlDType::Q2_0,
                &data,
                vec![rows, 256],
                &dev,
            )
        };
        let gate = matrix(512)?;
        let down = matrix(256)?;
        let weight = Tensor::ones(256, DType::F32, &dev)?;
        let mut pairs = vec![];
        for m in [1, 4] {
            let x = Tensor::randn(0f32, 0.1, (m, 256), &dev)?;
            let residual = Tensor::randn(0f32, 0.1, (m, 256), &dev)?;
            let mut graph =
                SwiGluGraph::capture(&x, Projection::Gguf(&gate), Projection::Gguf(&down), 256)?
                    .unwrap();
            let result = graph.replay_residual(&x, &residual, &weight, 1e-6)?;
            let sum = (&x + residual)?;
            let norm = candle_nn::ops::rms_norm(&sum, &weight, 1e-6)?;
            let activated = silu_and_mul(&crate::gguf_linear::gguf_matmul(&norm, &gate)?, 256)?;
            pairs.push((
                result,
                (sum + crate::gguf_linear::gguf_matmul(&activated, &down)?)?,
            ));
        }
        check(pairs)
    }

    #[test]
    fn graph_replay_matches_eager_convolution() -> Result<()> {
        let dev = Device::new_metal(0)?;
        if !MetalGraph::supported(dev.as_metal_device()?) {
            return Ok(());
        }
        let rand = |s: candle_core::Shape| Tensor::randn(0f32, 0.1, s, &dev)?.to_dtype(DType::BF16);
        let gate = rand((1536, 512).into())?;
        let down = rand((512, 768).into())?;
        let kernel = rand((2, 3, 512).into())?;
        let mut graph = SwiGluGraph::capture(
            &rand((8, 512).into())?,
            Projection::Dense(&gate),
            Projection::Dense(&down),
            768,
        )?
        .unwrap();
        let mut pairs = Vec::new();
        for _ in 0..3 {
            let x = rand((8, 512).into())?;
            let first = rand((8, 3, 4).into())?;
            let second = rand((8, 3, 4).into())?;
            let y = graph.replay_convolution(&x, &first, &second, &kernel, 8)?;
            let input = crate::topk::dflash_grouped_conv(&x, &first, &kernel, 8, 0)?;
            let activated = silu_and_mul(&try_bf16_mm8(&input, &gate)?.unwrap(), 768)?;
            let out = try_bf16_mm8(&activated, &down)?.unwrap();
            pairs.push((
                y,
                crate::topk::dflash_grouped_conv(&out, &second, &kernel, 8, 1)?,
            ));
        }
        check(pairs)
    }

    /// Run in release mode with --ignored --nocapture and no other GPU work.
    /// The first timer stops after encoding. The second includes GPU completion.
    #[test]
    #[ignore = "requires an idle Apple GPU for timing"]
    fn bench_graph_submission() -> Result<()> {
        let _guard = candle_core::InferenceMode::enter();
        let dev = Device::new_metal(0)?;
        let (hidden, width) = (2560, 9216);
        let quantize = |n, k, ty| {
            let w = Tensor::randn(0f32, 0.01, (n, k), &Device::Cpu)?.to_device(&dev)?;
            Ok::<_, candle_core::Error>(Arc::new(QTensor::quantize(&w, ty)?))
        };
        let gate = quantize(2 * width, hidden, GgmlDType::Q3K)?;
        let down = quantize(hidden, width, GgmlDType::Q6K)?;
        let weight = Tensor::ones(hidden, DType::F32, &dev)?;
        for rows in [1, 8] {
            let x = Tensor::randn(0f32, 0.1, (rows, hidden), &dev)?;
            let residual = Tensor::randn(0f32, 0.1, (rows, hidden), &dev)?;
            let Some(mut graph) =
                SwiGluGraph::capture(&x, Projection::Gguf(&gate), Projection::Gguf(&down), width)?
            else {
                return Ok(());
            };
            let project = |x: &Tensor, w: &Arc<QTensor>| -> Result<Tensor> {
                if rows == 1 {
                    QMatMul::from_arc(w.clone())?.forward(x)
                } else {
                    Ok(try_gguf_mm8(x, w)?.unwrap())
                }
            };
            let mut forward = |replay: bool| {
                if replay {
                    return graph.replay_residual(&x, &residual, &weight, 1e-6);
                }
                let sum = (&x + &residual)?;
                let norm = candle_nn::ops::rms_norm(&sum, &weight, 1e-6)?;
                let activated = silu_and_mul(&project(&norm, &gate)?, width)?;
                sum + project(&activated, &down)?
            };
            check(vec![(forward(true)?, forward(false)?)])?;
            for replay in [false, true, true, false] {
                dev.synchronize()?;
                let start = std::time::Instant::now();
                for _ in 0..48 {
                    std::hint::black_box(forward(replay)?);
                }
                let host = start.elapsed();
                dev.synchronize()?;
                eprintln!(
                    "rows={rows} replay={replay} host={:?} total={:?}",
                    host / 48,
                    start.elapsed() / 48
                );
            }
        }
        Ok(())
    }
}

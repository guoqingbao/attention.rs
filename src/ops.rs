use candle_core::shape::Dim;
use candle_core::{CpuStorage, CustomOp1, Error, Layout, Shape, WithDType};
use candle_core::{Result, Tensor};
use rayon::iter::IntoParallelRefIterator;
use rayon::iter::ParallelIterator;
pub struct NonZero {}

impl NonZero {
    // Sequential version
    fn nonzero<T: WithDType>(&self, vs: &[T], layout: &Layout) -> Vec<u32> {
        let n = layout.dims().len();
        let mut result = Vec::new();
        let mut indices = vec![0u32; n];
        for (i, v) in vs.iter().enumerate() {
            if !v.is_zero() {
                let mut idx = i;
                for (dim_index, dim) in layout.dims().iter().enumerate().rev() {
                    let d = idx % dim;
                    indices[dim_index] = u32::try_from(d).unwrap();
                    idx /= dim;
                }
                result.extend_from_slice(&indices);
            }
        }
        result
    }
}

impl CustomOp1 for NonZero {
    fn name(&self) -> &'static str {
        "nonzero"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        if !layout.is_contiguous() {
            return Err(Error::RequiresContiguous { op: "nonzero" });
        }
        let result = match storage {
            CpuStorage::U8(vs) => self.nonzero(vs, layout),
            CpuStorage::U32(vs) => self.nonzero(vs, layout),
            CpuStorage::I64(vs) => self.nonzero(vs, layout),
            CpuStorage::BF16(vs) => self.nonzero(vs, layout),
            CpuStorage::F16(vs) => self.nonzero(vs, layout),
            CpuStorage::F32(vs) => self.nonzero(vs, layout),
            CpuStorage::F64(vs) => self.nonzero(vs, layout),
        };
        let index_len = layout.dims().len();
        let result_len = result.len() / index_len;
        let result = CpuStorage::U32(result);
        let shape = Shape::from_dims(&[result_len, index_len]);
        Ok((result, shape))
    }
}

pub trait NonZeroOp {
    fn nonzero(&self) -> Result<Tensor>;
}

impl NonZeroOp for Tensor {
    fn nonzero(&self) -> Result<Tensor> {
        if !self.is_contiguous() {
            return Err(candle_core::Error::RequiresContiguous { op: "nonzero" });
        }
        let original_device = self.device();
        self.to_device(&candle_core::Device::Cpu)?
            .apply_op1_no_bwd(&NonZero {})?
            .to_device(original_device)
    }
}

pub trait SplitOp {
    fn split<D: Dim>(&self, splits: &[usize], dim: D) -> Result<Vec<Tensor>>;
    fn split2<D: Dim>(&self, splits: &[usize], dim: D) -> Result<(Tensor, Tensor)>;
}

impl SplitOp for Tensor {
    fn split<D: Dim>(&self, splits: &[usize], dim: D) -> Result<Vec<Tensor>> {
        let dim = dim.to_index(self.shape(), "split")?;
        let mut split_res = Vec::new();
        let mut index = 0;
        for split in splits {
            split_res.push(self.narrow(dim, index, *split)?);
            index += *split;
        }
        Ok(split_res)
    }

    fn split2<D: Dim>(&self, splits: &[usize], dim: D) -> Result<(Tensor, Tensor)> {
        assert!(splits.len() == 2, "splits must be 2");
        let dim = dim.to_index(self.shape(), "split")?;
        Ok((
            self.narrow(dim, 0, splits[0])?,
            self.narrow(dim, splits[0], splits[1])?,
        ))
    }
}

pub trait BincountOp {
    fn bincount(&self, minlength: u32) -> Result<Vec<u32>>;
}

fn bincount(values: &[u32], minlength: u32) -> Vec<u32> {
    // Find the maximum value in `values` (or zero if empty)
    let max_val = values.par_iter().max().copied().unwrap_or(0);

    // The final size of the bin counts must be at least `minlength`
    // and large enough to include the largest value in `values`.
    let result_len = (max_val + 1).max(minlength);

    // Each thread creates a local histogram (`fold`),
    // and then they are merged together (`reduce`).
    values
        .par_iter()
        .fold(
            // Create a local histogram
            || vec![0u32; result_len as usize],
            // Update the local histogram
            |mut local_counts, &val| {
                local_counts[val as usize] += 1;
                local_counts
            },
        )
        // Merge histograms from all threads
        .reduce(
            // Identity (empty histogram)
            || vec![0u32; result_len as usize],
            // Combine two histograms
            |mut global_counts, local_counts| {
                for (g, l) in global_counts.iter_mut().zip(local_counts) {
                    *g += l;
                }
                global_counts
            },
        )
}

impl BincountOp for Tensor {
    fn bincount(&self, minlength: u32) -> Result<Vec<u32>> {
        let values = self.to_vec1::<u32>()?;

        Ok(bincount(&values, minlength))
    }
}

/// Project a small batch of BF16 vectors by a BF16 matrix without rounding
/// the FP32 accumulation to BF16 or first expanding the matrix in memory.
#[cfg(feature = "cuda")]
pub fn bf16_matvec_f32(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    use crate::mla::get_cuda_ptr;
    use candle_core::DType;
    let (n, d) = x.dims2()?;
    let (rows, k) = weight.dims2()?;
    if n == 0
        || n > 65535
        || rows == 0
        || rows > i32::MAX as usize - 3
        || k != d
        || d == 0
        || d % 8 != 0
        || d > i32::MAX as usize - 256
        || !x.device().same_device(weight.device())
        || [x, weight].iter().any(|v| {
            v.dtype() != DType::BF16 || !v.is_contiguous() || v.layout().start_offset() % 8 != 0
        })
    {
        candle_core::bail!("Expected aligned BF16 inputs [batch, width] and [rows, width] with width divisible by 8")
    }
    let stream = *x.device().as_cuda_device()?.cu_stream() as i64;
    let y = unsafe { Tensor::empty_((n, rows), DType::F32, x.device())? };
    let status = unsafe {
        crate::kernels::ffi::bf16_matvec_f32(
            get_cuda_ptr(x)?,
            get_cuda_ptr(weight)?,
            get_cuda_ptr(&y)? as *mut f32,
            n as i32,
            rows as i32,
            d as i32,
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("BF16 matrix-vector product failed with CUDA error {status}")
    }
    Ok(y)
}

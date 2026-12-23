use super::*;
use half::{bf16, f16};

// With zero scores attention is the exact mean of the visible values.
// Reverse physical pages so a linear scan would return different answers.
fn cache(
    dev: &Device,
    dtype: DType,
    dim: usize,
    blocks: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let shape = (blocks, 32, 1, dim);
    let k = Tensor::zeros(shape, dtype, dev)?;
    let pages: Vec<u32> = (0..blocks as u32).rev().collect();
    let mut values = Vec::with_capacity(blocks * 32 * dim);
    for &page in &pages {
        for slot in 0..32 {
            let token = page as usize * 32 + slot;
            for d in 0..dim {
                values.push((token % 127 + d % 64) as f32);
            }
        }
    }
    let v = Tensor::from_vec(values, shape, dev)?.to_dtype(dtype)?;
    Ok((k, v, Tensor::from_vec(pages, (1, blocks), dev)?))
}

fn check_mean(output: &Tensor, start: usize, end: usize) -> Result<()> {
    let dim = output.dim(1)?;
    let mean = (start..end).map(|i| i % 127).sum::<usize>() as f32 / (end - start) as f32;
    let values = output.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    for head in values {
        for (d, actual) in head.into_iter().enumerate() {
            let value = mean + (d % 64) as f32;
            let expected = match output.dtype() {
                DType::F16 => f16::from_f32(value).to_f32(),
                DType::BF16 => bf16::from_f32(value).to_f32(),
                _ => unreachable!(),
            };
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "range {start}..{end}, dim {dim}, lane {d}"
            );
        }
    }
    Ok(())
}

#[test]
fn decode_strided_tokens_and_split_boundaries() -> Result<()> {
    let dev = Device::new_metal(0)?;
    for (dtype, dim) in [(DType::F16, 128), (DType::BF16, 256)] {
        let (k, v, pages) = cache(&dev, dtype, dim, 33)?;
        let q = Tensor::ones((1, 4, dim), dtype, &dev)?;
        for (len, window) in [
            (1, None),
            (256, None),
            (257, None),
            (512, None),
            (769, None),
            (1023, None),
            (1023, Some(512)),
            (1024, None),
            (1025, Some(4)),
        ] {
            let lens = Tensor::from_slice(&[len as u32], 1, &dev)?;
            let out = flash_decode_metal(
                &q,
                &k,
                &v,
                &pages,
                &lens,
                &q.zeros_like()?,
                len,
                4,
                1,
                dim,
                1.0,
                0.0,
                window,
                None,
                None,
            )?;
            check_mean(&out.get(0)?, len - window.unwrap_or(len), len)?;
        }
    }
    Ok(())
}

#[test]
fn prefill_respects_causal_tails_and_page_boundaries() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let (k, v, pages) = cache(&dev, DType::F16, 128, 2)?;
    let lens = Tensor::from_slice(&[39u32], 1, &dev)?;
    // Exercise both one and two queries per SIMD group, including an odd tail.
    for tokens in [7, 8, 17] {
        let q = Tensor::ones((tokens, 4, 128), DType::F16, &dev)?;
        let out = flash_prefill_metal(
            &q, &k, &v, &pages, &lens, 4, 1, 128, 1.0, 0.0, None, None, None, None, tokens,
        )?;
        for i in 0..tokens {
            check_mean(&out.get(i)?, 0, 39 - tokens + i + 1)?;
        }
    }
    Ok(())
}

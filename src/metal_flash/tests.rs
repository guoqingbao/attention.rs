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
    // Exercise partial SIMD groups and an odd query tail.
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

#[test]
fn packed_chunks_use_their_own_prefix_and_window() -> Result<()> {
    let dev = Device::new_metal(0)?;
    for (ty, group) in [(DType::F16, 2), (DType::BF16, 4)] {
        let (k, v, _) = cache(&dev, ty, 128, 4)?;
        // Both chunks cross a page. Their histories start at logical
        // positions 0 and 64 in the reference ramp, respectively.
        let pages = Tensor::from_slice(&[3u32, 2, 1, 0], (2, 2), &dev)?;
        let lens = Tensor::from_slice(&[38u32, 34], 2, &dev)?;
        let cu = Tensor::from_slice(&[0u32, 9, 12], 3, &dev)?;
        let q = Tensor::ones((12, group, 128), ty, &dev)?;
        for window in [None, Some(7)] {
            let out = flash_prefill_metal(
                &q,
                &k,
                &v,
                &pages,
                &lens,
                group,
                1,
                128,
                1.,
                0.,
                window,
                None,
                None,
                Some(&cu),
                9,
            )?;
            for i in 0..12 {
                let (base, end) = if i < 9 { (0, 30 + i) } else { (64, 32 + i - 9) };
                check_mean(&out.get(i)?, base + end - window.unwrap_or(end), base + end)?;
            }
        }
    }
    Ok(())
}

#[test]
fn tiled_chunks_match_full_causal_attention() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let mut seed = 17u32;
    for dim in [128, 256] {
        let (n, heads, kv) = (131, 8, 2);
        let mut make = |h| {
            let x = (0..n * h * dim)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    seed as i32 as f32 / 1.5e9
                })
                .collect::<Vec<_>>();
            Tensor::from_vec(x, (n, h, dim), &dev)?.to_dtype(DType::F16)
        };
        let (q, k, v) = (make(heads)?, make(kv)?, make(kv)?);
        let dense = |t: &Tensor| t.transpose(0, 1)?.contiguous()?.unsqueeze(0);
        let scale = (dim as f32).sqrt().recip();
        let full = candle_nn::ops::sdpa_causal(&dense(&q)?, &dense(&k)?, &dense(&v)?, scale, 1.)?
            .squeeze(0)?
            .transpose(0, 1)?
            .contiguous()?;
        let kc = Tensor::zeros((5, 32, kv, dim), DType::F16, &dev)?;
        let vc = kc.zeros_like()?;
        let pages = [2u32, 4, 0, 3, 1];
        let table = Tensor::from_slice(&pages, (1, 5), &dev)?;
        let mut start = 0;
        for end in [29, 65, 97, n] {
            let len = end - start;
            let slots = (start..end)
                .map(|i| (pages[i / 32] as usize * 32 + i % 32) as i64)
                .collect();
            let slots = Tensor::from_vec(slots, len, &dev)?;
            flash_reshape_and_cache_metal(
                &k.narrow(0, start, len)?,
                &v.narrow(0, start, len)?,
                &kc,
                &vc,
                None,
                None,
                &slots,
            )?;
            let part = candle_nn::ops::sdpa_paged_causal(
                &q.narrow(0, start, len)?,
                &kc,
                &vc,
                &table,
                end,
                scale,
            )?;
            let bits = |t: &Tensor| -> Result<Vec<u16>> {
                Ok(t.flatten_all()?
                    .to_vec1::<f16>()?
                    .into_iter()
                    .map(f16::to_bits)
                    .collect())
            };
            let actual = bits(&part)?;
            let expected = bits(&full.narrow(0, start, len)?)?;
            assert_eq!(
                actual
                    .iter()
                    .zip(expected)
                    .filter(|(a, b)| **a != *b)
                    .count(),
                0,
                "dim {dim}, chunk {start}..{end}"
            );
            start = end;
        }
    }
    Ok(())
}

#[cfg(feature = "metal-paged-bf16")]
#[test]
fn paged_matrix_matches_vector_suffix() -> Result<()> {
    let dev = Device::new_metal(0)?;
    for dtype in [DType::BF16, DType::F16] {
        let random = |s: candle::Shape| Tensor::randn(0f32, 0.3, s, &dev)?.to_dtype(dtype);
        let k = random((132, 32, 2, 256).into())?;
        let v = random((132, 32, 2, 256).into())?;
        let pages = Tensor::from_vec((0..132u32).rev().collect(), (1, 132), &dev)?;
        for (ctx, rows) in [(4097, 8), (519, 3), (1111, 67), (1024, 1024), (4101, 15)] {
            let q = random((rows + 1, 8, 256).into())?.narrow(0, 1, rows)?;
            let lens = Tensor::new(&[ctx as u32], &dev)?;
            let got = candle_nn::ops::sdpa_paged_causal(&q, &k, &v, &pages, ctx, 0.0625)?;
            let want = flash_prefill_metal(
                &q, &k, &v, &pages, &lens, 8, 2, 256, 0.0625, 0., None, None, None, None, rows,
            )?;
            let err = (got.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            eprintln!("{dtype:?} ctx={ctx} rows={rows} max error={err}");
            assert!(err < if dtype == DType::BF16 { 0.01 } else { 0.002 });
        }
    }
    Ok(())
}

#[cfg(feature = "metal-paged-bf16")]
fn compare_q8_paths(
    dim: usize,
    context: usize,
    rows: usize,
    dtype: DType,
    timing: bool,
) -> Result<()> {
    let dev = Device::new_metal(0)?;
    let blocks = context.div_ceil(32);
    let (heads, kv) = if timing { (16, 4) } else { (8, 2) };
    let cache = || Tensor::zeros((blocks, 32, kv, dim / 32 * 34), DType::U8, &dev);
    let (k, v) = (cache()?, cache()?);
    let table = Tensor::from_vec((0..blocks as u32).rev().collect(), (1, blocks), &dev)?;
    let lens = Tensor::new(&[context as u32], &dev)?;
    let offsets = Tensor::new(&[0u32, rows as u32], &dev)?;
    let cu = (rows > 1).then_some(&offsets);
    let rand = |r, h| Tensor::randn(0f32, 0.35, (r, h, dim), &dev)?.to_dtype(dtype);
    let slots = Tensor::arange(0i64, (blocks * 32) as i64, &dev)?;
    crate::qwen4::metal::store_q8_0(
        &rand(blocks * 32, kv)?,
        &rand(blocks * 32, kv)?,
        &k,
        &v,
        &slots,
    )?;
    let q = rand(rows + 1, heads)?.narrow(0, 1, rows)?;
    let scale = 1. / (dim as f32).sqrt();
    let run = |fast| -> Result<Tensor> {
        if fast {
            Ok(
                try_q8_attention(&q, &k, &v, &table, &lens, cu, scale, None, 0., context)?
                    .expect("Q8 fast path"),
            )
        } else {
            crate::qwen4::metal::indexed(&q, &k, &v, &table, &lens, cu, None, kv, scale, 0, 0.)
        }
    };
    let err = (run(true)?.to_dtype(DType::F32)? - run(false)?.to_dtype(DType::F32)?)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    eprintln!("Q8 {dtype:?} dim={dim} context={context} rows={rows} max_error={err}");
    assert!(err < 0.004);
    if timing {
        for fast in [false, true, true, false] {
            dev.synchronize()?;
            let start = std::time::Instant::now();
            let n = if rows > 32 { 2 } else { 12 };
            for _ in 0..n {
                std::hint::black_box(run(fast)?);
            }
            dev.synchronize()?;
            eprintln!("fast={fast} time={:?}", start.elapsed() / n);
        }
    }
    Ok(())
}

#[cfg(feature = "metal-paged-bf16")]
#[test]
fn q8_split_and_tiled_match_indexed() -> Result<()> {
    for dim in [128, 256] {
        for (ctx, rows, dtype) in [
            (1025, 1, DType::F16),
            (4097, 1, DType::BF16),
            (4097, 8, DType::F32),
            (1101, 67, DType::BF16),
            (65, 65, DType::F16),
            (33, 2, DType::BF16),
        ] {
            compare_q8_paths(dim, ctx, rows, dtype, false)?;
        }
    }
    Ok(())
}

#[cfg(feature = "metal-paged-bf16")]
#[test]
#[ignore = "GPU timing"]
fn bench_q8_paged() -> Result<()> {
    for ctx in [4096, 32768] {
        for rows in [1, 8, 256] {
            compare_q8_paths(256, ctx, rows, DType::BF16, true)?;
        }
    }
    Ok(())
}

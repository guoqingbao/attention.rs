#![cfg(feature = "flash")]
use attention_rs::flash::{flash_decode, flash_prefill, NUM_SPLITS, SPLIT_K_THRESHOLD};
use candle_core::{DType, Device, Result, Tensor};

#[test]
fn native_paged_attention_uses_the_actual_head_width() -> Result<()> {
    let dev = &Device::new_cuda(0)?;
    let sm = attention_rs::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0);
    let (heads, kv_heads, dim, n) = (14, 2, 64, 67);
    let pages = Tensor::from_vec(vec![1u32, 0], (1, 2), dev)?;
    let lengths = Tensor::from_vec(vec![n as u32], 1, dev)?;
    let starts = Tensor::from_vec(vec![0u32, n as u32], 2, dev)?;
    for dtype in [DType::F16, DType::BF16] {
        if dtype == DType::BF16 && sm < 80 {
            continue;
        }
        let keys = Tensor::zeros((2, 64, kv_heads, dim), dtype, dev)?;
        // With zero scores, attention is the causal mean of these values.
        // Reverse the page order and distinguish neighboring heads and lanes.
        let values: Vec<f32> = (0..128 * kv_heads * dim)
            .map(|i| {
                let token = (i / (kv_heads * dim)) ^ 64;
                (token + (i / dim % kv_heads) * 64 + i % dim) as f32
            })
            .collect();
        let values = Tensor::from_vec(values, keys.shape(), dev)?.to_dtype(dtype)?;
        let query = Tensor::zeros((n, heads, dim), dtype, dev)?;
        let prefill = flash_prefill(
            &query,
            &keys,
            &values,
            &pages,
            &lengths,
            heads,
            kv_heads,
            dim,
            1.,
            0.,
            None,
            None,
            None,
            Some(&starts),
            n,
        )?;
        let check = |row: &Tensor, pos: usize| -> Result<()> {
            let row = row.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            for (h, head) in row.iter().enumerate() {
                for (lane, &value) in head.iter().enumerate() {
                    let expected = pos as f32 * 0.5 + ((h / 7) * 64 + lane) as f32;
                    assert!(
                        (value - expected).abs() <= 0.51,
                        "{dtype:?} pos={pos} head={h} lane={lane}: {value} vs {expected}"
                    );
                }
            }
            Ok(())
        };
        for pos in [0, 31, 63, 64, n - 1] {
            check(&prefill.get(pos)?, pos)?;
        }
        let q = query.narrow(0, 0, 1)?;
        let ws = Tensor::zeros((heads, NUM_SPLITS as usize, dim + 2), DType::F32, dev)?;
        for capacity in [n, SPLIT_K_THRESHOLD] {
            let out = flash_decode(
                &q,
                &keys,
                &values,
                &pages,
                &lengths,
                &q.zeros_like()?,
                capacity,
                heads,
                kv_heads,
                dim,
                1.,
                0.,
                None,
                None,
                None,
                Some(&ws),
            )?;
            check(&out.get(0)?, n - 1)?;
        }
        assert!(flash_decode(
            &q,
            &keys,
            &values,
            &pages,
            &lengths,
            &q.zeros_like()?,
            n,
            heads,
            kv_heads,
            96,
            1.,
            0.,
            None,
            None,
            None,
            None
        )
        .is_err());
    }
    Ok(())
}

#[test]
fn native_prefill_starts_at_first_visible_key_tile() -> Result<()> {
    let dev = &Device::new_cuda(0)?;
    if attention_rs::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 80 {
        return Ok(());
    }
    let q = Tensor::ones((1, 32, 128), DType::BF16, dev)?;
    let starts = Tensor::new(&[0u32, 1], dev)?;
    let scales = Tensor::ones(2, DType::F32, dev)?;
    let pages = Tensor::arange(0u32, 33, dev)?.reshape((1, 33))?;
    // With 32-token tiles these windows begin in both even and odd tiles.
    // The first visible key alone dominates the softmax. Swapping K tiles
    // without also moving V produces a result near zero instead of one.
    for first in [0, 32, 33, 64] {
        let lengths = Tensor::new(&[(2048 + first) as u32], dev)?;
        let mut marker = vec![0f32; 33 * 64 * 2 * 128];
        marker[first * 256..(first + 1) * 256].fill(1.);
        let v = Tensor::from_vec(marker, (33, 64, 2, 128), dev)?.to_dtype(DType::BF16)?;
        let k = (&v * 2.)?;
        for fp8 in [false, true] {
            let (keys, values, scale) = if fp8 {
                (
                    attention_rs::convert_to_fp8(&k, Some(1.))?.0,
                    attention_rs::convert_to_fp8(&v, Some(1.))?.0,
                    Some(&scales),
                )
            } else {
                (k.clone(), v.clone(), None)
            };
            let out = flash_prefill(
                &q,
                &keys,
                &values,
                &pages,
                &lengths,
                32,
                2,
                128,
                1. / 128f32.sqrt(),
                0.,
                Some(2048),
                scale,
                scale,
                Some(&starts),
                1,
            )?;
            for x in out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()? {
                assert!((x - 1.).abs() < 0.01, "fp8={fp8}, first={first}, got {x}");
            }
        }
    }
    Ok(())
}

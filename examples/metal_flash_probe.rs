//! Capture deterministic Metal flash attention outputs for bytewise comparison.
//! Run on each revision with the same device and toolchain, then use cmp:
//! cargo run --release --features metal-flash --example metal_flash_probe -- out.bin
//! Use --bench in place of out.bin to time 32 query heads and 8 KV heads.
#[cfg(feature = "metal-flash")]
mod support;

#[cfg(feature = "metal-flash")]
fn main() -> candle_core::Result<()> {
    use attention_rs::metal_flash::{flash_decode_metal, flash_prefill_metal};
    use candle_core::{DType, Device, Tensor};
    use half::{bf16, f16};
    use std::io::{BufWriter, Write};

    let path = std::env::args().nth(1).expect("output path");
    let bench = path == "--bench";
    let mut out = if bench {
        None
    } else {
        Some(BufWriter::new(std::fs::File::create(path)?))
    };
    let dev = Device::new_metal(0)?;
    let mut seed = 12345u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut cases = 0;
    for dim in [128, 256] {
        for dtype in [DType::F16, DType::BF16] {
            for fp8 in [false, true] {
                if bench && (fp8 || dtype != DType::F16) {
                    continue;
                }
                let kv_heads = if bench { 8 } else { 2 };
                let blocks = 133;
                let cache_shape = (blocks, 32, kv_heads, dim);
                let size = blocks * 32 * kv_heads * dim;
                let mut cache = || {
                    if fp8 {
                        // Signed E4M3 values with finite, moderate exponents.
                        let data = (0..size).map(|_| (next() >> 24) as u8 & 0xbf).collect();
                        Tensor::from_vec(data, cache_shape, &dev)
                    } else {
                        let data = (0..size).map(|_| next() as i32 as f32 / 1.5e9).collect();
                        Tensor::from_vec(data, cache_shape, &dev)?.to_dtype(dtype)
                    }
                };
                let k = cache()?;
                let v = cache()?;
                let scales = Tensor::from_slice(&[0.5f32, 0.875], 2, &dev)?;
                let quant = fp8.then_some(&scales);
                let scale = (dim as f32).sqrt().recip();
                // (context, prefill query lengths, queries per KV head, window, softcap)
                for (len, queries, group, window, cap) in [
                    (1, &[0][..], 4, None, 0.),
                    (31, &[0], 2, None, 0.),
                    (255, &[0], 4, None, 0.),
                    (256, &[0], 4, None, 0.),
                    (257, &[0], 4, None, 0.),
                    (511, &[0], 2, Some(289), 3.),
                    (512, &[0], 4, None, 0.),
                    (769, &[0], 4, None, 0.),
                    (1023, &[0, 0], 4, None, 0.),
                    (1023, &[0], 2, Some(841), 1.75),
                    (1024, &[0], 4, None, 0.),
                    (1025, &[0, 0], 2, None, 0.),
                    (2049, &[0, 0], 4, Some(317), 0.),
                    (4097, &[0], 4, None, 0.),
                    (4097, &[0], 4, Some(7), 2.),
                    (35, &[7], 4, None, 0.),
                    (36, &[8], 4, None, 0.),
                    (257, &[257], 4, None, 0.),
                    (1019, &[33], 2, None, 0.),
                    (201, &[19], 4, Some(37), 0.),
                    (253, &[15, 7], 4, None, 0.),
                    (999, &[9, 8], 2, Some(93), 2.),
                ] {
                    if bench
                        && (!matches!(len, 256 | 512 | 1023 | 1024 | 4097 | 257)
                            || queries.len() != 1
                            || window.is_some())
                    {
                        continue;
                    }
                    let batch = queries.len();
                    let heads = kv_heads * group;
                    let prefill = queries[0] != 0;
                    let tokens = if prefill { queries.iter().sum() } else { batch };
                    let data = (0..tokens * heads * dim)
                        .map(|_| next() as i32 as f32 / 1.5e9)
                        .collect();
                    let q = Tensor::from_vec(data, (tokens, heads, dim), &dev)?.to_dtype(dtype)?;
                    let pages = (0..batch * blocks)
                        .map(|i| ((i * 37 + i / blocks * 5) % blocks) as u32)
                        .collect();
                    let table = Tensor::from_vec(pages, (batch, blocks), &dev)?;
                    let lens = Tensor::from_slice(&[len as u32, 31][..batch], batch, &dev)?;
                    let run = || {
                        if prefill {
                            let cu = Tensor::from_slice(
                                &[0u32, queries[0] as u32, tokens as u32][..=batch],
                                batch + 1,
                                &dev,
                            )?;
                            flash_prefill_metal(
                                &q,
                                &k,
                                &v,
                                &table,
                                &lens,
                                heads,
                                kv_heads,
                                dim,
                                scale,
                                cap,
                                window,
                                quant,
                                quant,
                                Some(&cu),
                                queries[0],
                            )
                        } else {
                            flash_decode_metal(
                                &q,
                                &k,
                                &v,
                                &table,
                                &lens,
                                &q.zeros_like()?,
                                len,
                                heads,
                                kv_heads,
                                dim,
                                scale,
                                cap,
                                window,
                                quant,
                                quant,
                            )
                        }
                    };
                    let Some(out) = &mut out else {
                        let op = if prefill { "prefill" } else { "decode" };
                        support::measure(
                            &dev,
                            &format!("{op} d={dim} len={len}"),
                            if prefill { 4 } else { 16 },
                            run,
                        )?;
                        continue;
                    };
                    let output = run()?.flatten_all()?;
                    let bits: Vec<u16> = match dtype {
                        DType::F16 => output
                            .to_vec1::<f16>()?
                            .into_iter()
                            .map(f16::to_bits)
                            .collect(),
                        DType::BF16 => output
                            .to_vec1::<bf16>()?
                            .into_iter()
                            .map(bf16::to_bits)
                            .collect(),
                        _ => unreachable!(),
                    };
                    for value in bits {
                        out.write_all(&value.to_le_bytes())?;
                    }
                    cases += 1;
                }
            }
        }
    }
    if let Some(mut out) = out {
        out.flush()?;
        eprintln!("Captured {cases} Metal flash attention cases");
    }
    Ok(())
}

#[cfg(not(feature = "metal-flash"))]
fn main() {
    panic!("requires --features metal-flash");
}

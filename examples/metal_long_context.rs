//! Capture and time chunked prefill and long decode on shuffled KV pages.
//! Compare output files between revisions with `cmp`. The capture contains
//! only default kernels. Timings and error for the optional tiled kernel
//! are printed separately, including a short tail below its dispatch cutoff.
//! cargo run --release --features metal-flash --example metal_long_context -- out.bin
#[cfg(not(feature = "metal-flash"))]
fn main() {
    eprintln!("enable metal-flash");
}
#[cfg(feature = "metal-flash")]
mod support;
#[cfg(feature = "metal-flash")]
fn main() -> candle_core::Result<()> {
    use attention_rs::metal_flash::{flash_decode_metal, flash_prefill_metal};
    use candle_core::{DType, Device, Tensor};
    use std::io::Write;
    let dev = Device::new_metal(0)?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(
        std::env::args().nth(1).expect("output path"),
    )?);
    let mut seed = 71u32;
    let mut data = |n| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 1.5e9
            })
            .collect::<Vec<_>>()
    };
    for (d, ty) in [
        (128, DType::F16),
        (256, DType::F16),
        (128, DType::BF16),
        (256, DType::BF16),
    ] {
        let kv = 4;
        let blocks = 1024;
        let mut cache = || {
            Tensor::from_vec(data(blocks * 32 * kv * d), (blocks, 32, kv, d), &dev)?.to_dtype(ty)
        };
        let (k, v) = (cache()?, cache()?);
        for (len, rows, batch, group, window) in [
            (1024, 0, 1, 4, None),
            (4096, 0, 1, 4, None),
            (16384, 0, 1, 4, None),
            (32768, 0, 1, 4, None),
            (8193, 0, 2, 2, None),
            (16383, 0, 1, 4, Some(4097)),
            (16417, 0, 1, 8, None),
            (2048, 256, 1, 4, None),
            (8192, 128, 1, 4, None),
            (16385, 17, 1, 4, None),
            (4097, 65, 2, 2, None),
            (2021, 33, 2, 4, Some(117)),
        ] {
            let heads = kv * group;
            let m = if rows == 0 {
                batch
            } else {
                rows + if batch == 2 { 13 } else { 0 }
            };
            let q = Tensor::from_vec(data(m * heads * d), (m, heads, d), &dev)?.to_dtype(ty)?;
            let table = Tensor::from_vec(
                (0..blocks * batch)
                    .map(|i| ((37 * i + 5 * (i / blocks)) % blocks) as u32)
                    .collect(),
                (batch, blocks),
                &dev,
            )?;
            let lens = Tensor::from_slice(&[len as u32, 2117][..batch], batch, &dev)?;
            let cu = Tensor::from_slice(&[0u32, rows as u32, m as u32][..=batch], batch + 1, &dev)?;
            let scale = (d as f32).sqrt().recip();
            let out = q.zeros_like()?;
            let run = || {
                if rows == 0 {
                    flash_decode_metal(
                        &q, &k, &v, &table, &lens, &out, len, heads, kv, d, scale, 0., window,
                        None, None,
                    )
                } else {
                    flash_prefill_metal(
                        &q,
                        &k,
                        &v,
                        &table,
                        &lens,
                        heads,
                        kv,
                        d,
                        scale,
                        0.,
                        window,
                        None,
                        None,
                        Some(&cu),
                        rows,
                    )
                }
            };
            let y = if ty == DType::F16 && window.is_none() {
                support::measure(
                    &dev,
                    &format!("d{d} kv{len} q{rows} b{batch} g{group}"),
                    if rows == 0 { 12 } else { 1 },
                    run,
                )?
            } else {
                run()?
            };
            if rows > 0 && batch == 1 && ty == DType::F16 && window.is_none() {
                let tiled =
                    support::measure(&dev, &format!("tiled d{d} kv{len} q{rows}"), 1, || {
                        candle_nn::ops::sdpa_paged_causal(&q, &k, &v, &table, len, scale)
                    })?;
                let values = tiled
                    .flatten_all()?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?;
                let baseline = y.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                let err = values
                    .iter()
                    .zip(baseline)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(values.iter().all(|x| x.is_finite()));
                println!("max error {err}");
            }
            for f in y.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()? {
                assert!(f.is_finite());
                file.write_all(&f.to_le_bytes())?;
            }
        }
    }
    file.flush()?;
    Ok(())
}

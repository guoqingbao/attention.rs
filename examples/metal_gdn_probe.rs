//! Compare identical inputs across builds. Pass an output file to capture
//! activations, recurrent state and snapshots, or --bench for warm timings.
#[cfg(feature = "metal")]
mod support;
#[cfg(not(feature = "metal"))]
fn main() {
    eprintln!("enable --features metal");
}

#[cfg(feature = "metal")]
fn main() -> candle_core::Result<()> {
    use attention_rs::gdn::*;
    use candle_core::{DType, Device, Result, Tensor};
    use std::io::{BufWriter, Write};
    let path = std::env::args().nth(1).expect("output file or --bench");
    let bench = path == "--bench";
    let mut file = if bench {
        None
    } else {
        Some(BufWriter::new(std::fs::File::create(path)?))
    };
    let dev = Device::new_metal(0)?;
    let mut seed = std::env::args()
        .nth(2)
        .map(|s| s.parse().unwrap())
        .unwrap_or(42u32);
    let mut data = |dims: &[usize], dtype, scale: f32| -> Result<Tensor> {
        let values = (0..dims.iter().product::<usize>())
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32) as f32 / 2147483648. * scale
            })
            .collect();
        Tensor::from_vec(values, dims, &dev)?.to_dtype(dtype)
    };
    let mut save = |t: &Tensor| -> Result<()> {
        if let Some(file) = file.as_mut() {
            for x in t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()? {
                assert!(x.is_finite());
                file.write_all(&x.to_le_bytes())?;
            }
        }
        Ok(())
    };
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        let cases = if bench {
            vec![
                (1, 1, 128, 16, 32),
                (8, 1, 128, 16, 32),
                (1, 128, 128, 16, 32),
                (1, 128, 128, 16, 16),
            ]
        } else {
            vec![
                (3, 1, 64, 2, 4),
                (2, 1, 128, 2, 4),
                (2, 7, 64, 2, 4),
                (2, 7, 128, 2, 4),
                (2, 7, 128, 2, 2),
                (1, 129, 128, 2, 4),
                (2, 7, 64, 2, 2),
                (1, 129, 64, 2, 4),
                (1, 129, 128, 2, 2),
            ]
        };
        for (b, len, d, h, hv) in cases {
            let n = b * len;
            let q = data(&[n, h, d], dtype, 0.13)?;
            let k = data(&[n, h, d], dtype, 0.12)?;
            let v = data(&[n, hv, d], dtype, 1.)?;
            let g = (data(&[n, hv], DType::F32, 0.2)? - 0.25)?;
            let beta = (data(&[n, hv], DType::F32, 0.4)? + 0.5)?;
            let state = data(&[b, hv, d, d], DType::F32, 0.11)?;
            let slots = Tensor::from_vec((0..b as i64).rev().collect(), b, &dev)?;
            let cu = Tensor::from_vec(
                (0..=b)
                    .map(|i| {
                        if i == 1 && b > 1 && len > 1 {
                            len as u32 - 3
                        } else {
                            (i * len) as u32
                        }
                    })
                    .collect(),
                b + 1,
                &dev,
            )?;
            let snap = if !bench && len == 7 {
                Some(Tensor::zeros((n, hv, d, d), DType::F32, &dev)?)
            } else {
                None
            };
            let scale = 1. / (d as f32).sqrt();
            let run = || {
                let mut s = state.clone();
                if len == 1 {
                    gated_delta_rule_decode_slots_gqa(&q, &k, &v, &g, &beta, &mut s, &slots, scale)
                } else if h == hv {
                    gated_delta_rule_recurrence_varlen(
                        &q,
                        &k,
                        &v,
                        &g,
                        &beta,
                        &mut s,
                        &slots,
                        &cu,
                        snap.as_ref(),
                    )
                } else {
                    gated_delta_rule_recurrence_varlen_gqa(
                        &q,
                        &k,
                        &v,
                        &g,
                        &beta,
                        &mut s,
                        &slots,
                        &cu,
                        scale,
                        snap.as_ref(),
                    )
                }
            };
            let label = format!("{dtype:?} b{b} t{len} k{d} h{h}/{hv}");
            if bench {
                support::measure(&dev, &label, if len == 1 { 64 } else { 5 }, run)?;
            } else {
                let y = run()?;
                println!(
                    "{label} y={} state={} snap={}",
                    y.elem_count(),
                    state.elem_count(),
                    snap.as_ref().map_or(0, Tensor::elem_count)
                );
                save(&y)?;
                save(&state)?;
                if let Some(s) = snap {
                    save(&s)?;
                }
            }
            if h != hv && (len == 1 && b > 1 || len > 1 && b == 1) {
                let x = v.flatten_from(1)?;
                let w = data(&[d], DType::F32, 1.)?;
                let norm = || l2_norm_last_dim(&v, 1e-6);
                let gate = || gated_rmsnorm_silu_mul(&x, &x, &w, None, 1e-6, d);
                if bench {
                    support::measure(&dev, &format!("{label} L2"), 50, norm)?;
                    support::measure(&dev, &format!("{label} RMS"), 50, gate)?;
                } else {
                    println!(
                        "norms y={} rms={} range={}",
                        v.elem_count(),
                        v.elem_count(),
                        v.elem_count()
                    );
                    save(&norm()?)?;
                    save(&gate()?)?;
                    save(&l2_norm_range(&x, 0, hv, hv * d, d, 1e-6)?.unwrap())?;
                }
            }
        }
        if !bench {
            for d in [64, 128] {
                let (b, h, t) = (2, 2, 9);
                let q = data(&[b, h, d], dtype, 0.1)?;
                let k = data(&[b, h, d], dtype, 0.1)?;
                let v = data(&[b, h, d], dtype, 1.)?;
                let g = data(&[b, h], DType::F32, 0.2)?;
                let beta = data(&[b, h], DType::F32, 0.8)?;
                let mut state = data(&[b, h, d, d], DType::F32, 0.11)?;
                let slots = Tensor::new(&[1i64, 0], &dev)?;
                let y = gated_delta_rule_decode_slots(&q, &k, &v, &g, &beta, &mut state, &slots)?;
                println!(
                    "{dtype:?} decode k{d} y={} state={}",
                    y.elem_count(),
                    state.elem_count()
                );
                save(&y)?;
                save(&state)?;
                let packed = Tensor::cat(&[&q, &k, &v], 1)?.flatten_from(1)?;
                let y = gated_delta_rule_decode_slots_gqa_strided_v(
                    &q,
                    &k,
                    &packed,
                    2 * h * d,
                    3 * h * d,
                    &g,
                    &beta,
                    &mut state,
                    &slots,
                    0.125,
                )?
                .unwrap();
                println!(
                    "{dtype:?} packed k{d} y={} state={}",
                    y.elem_count(),
                    state.elem_count()
                );
                save(&y)?;
                save(&state)?;
                let q = data(&[b * h, t, d], dtype, 0.1)?;
                let k = data(&[b * h, t, d], dtype, 0.1)?;
                let v = data(&[b * h, t, d], dtype, 1.)?;
                let g = data(&[b * h, t], DType::F32, 0.2)?;
                let beta = data(&[b * h, t], DType::F32, 0.8)?;
                let mut state = data(&[b * h, d, d], DType::F32, 0.11)?;
                let y = gated_delta_rule_recurrence(&q, &k, &v, &g, &beta, &mut state)?;
                println!(
                    "{dtype:?} fixed k{d} y={} state={}",
                    y.elem_count(),
                    state.elem_count()
                );
                save(&y)?;
                save(&state)?;
            }
        }
    }
    if let Some(mut f) = file {
        f.flush()?;
    }
    Ok(())
}

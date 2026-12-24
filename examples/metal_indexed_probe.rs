//! Measure Metal decode, including cache updates, and capture outputs for cmp.
//! cargo run --release --features metal-flash --example metal_indexed_probe -- outputs.bin
#[cfg(not(feature = "metal-flash"))]
fn main() {
    eprintln!("enable --features metal-flash");
}
#[cfg(feature = "metal-flash")]
mod support;
#[cfg(feature = "metal-flash")]
fn main() -> candle_core::Result<()> {
    use attention_rs::{InputMetadata, PagedAttention};
    use candle_core::{DType, Device, Tensor};
    use std::io::Write;
    let dev = Device::new_metal(0)?;
    let mut file =
        std::io::BufWriter::new(std::fs::File::create(std::env::args().nth(1).unwrap())?);
    for d in [128, 256] {
        let a = PagedAttention::new(
            32,
            d,
            (d as f32).sqrt().recip(),
            Some(8),
            None,
            dev.clone(),
            None,
            false,
        )?;
        let data = |n| {
            (0..n)
                .map(|i: usize| (i * 157 % 991) as f32 / 512. - 1.)
                .collect::<Vec<_>>()
        };
        let q = Tensor::from_vec(data(32 * d), (1, 32, d), &dev)?.to_dtype(DType::F16)?;
        let kv = q.narrow(1, 0, 8)?;
        let pos = Tensor::new(&[4095i64], &dev)?;
        for len in [256, 1024, 4096] {
            let pages = len / 32;
            let meta = InputMetadata {
                is_prefill: false,
                is_mla: false,
                sequence_ids: None,
                mamba_slot_mapping: None,
                slot_mapping: Tensor::new(&[(len - 1) as i64], &dev)?,
                block_tables: Some(Tensor::arange(0u32, pages as u32, &dev)?.reshape((1, pages))?),
                block_tables_host: None,
                context_lens_host: Some(vec![len as u32]),
                context_lens: Some(Tensor::new(&[len as u32], &dev)?),
                cu_seqlens_q: None,
                cu_seqlens_k: None,
                max_seqlen_q: 1,
                max_seqlen_k: len,
                max_context_len: len,
                seqlens: None,
                flashinfer_metadata: None,
                is_mtp_verify: false,
            };
            for kind in ["native", "q8_0", "qsa"] {
                if kind == "qsa" && len < 4096 {
                    continue;
                }
                let make_cache = || {
                    if kind == "q8_0" {
                        let block: Vec<u8> = [0u8, 32]
                            .into_iter()
                            .chain((0..32).map(|i| (i * 71) as u8))
                            .collect();
                        Tensor::from_vec(
                            block.repeat(len * 8 * d / 32),
                            (pages, 32, 8, d / 32 * 34),
                            &dev,
                        )
                    } else {
                        Tensor::from_vec(data(len * 8 * d), (pages, 32, 8, d), &dev)?
                            .to_dtype(DType::F16)
                    }
                };
                let kc = make_cache()?;
                let vc = make_cache()?;
                let selected = Tensor::arange(0u32, 512, &dev)?.reshape((1, 512))?;
                let y = support::measure(&dev, &format!("{kind} d{d} len{len}"), 20, || {
                    if kind == "qsa" {
                        a.forward_qsa_sparse(
                            &q, &kv, &kv, &kc, &vc, &selected, &pos, &meta, 4, 8, d, None,
                        )
                    } else {
                        a.forward(
                            &q,
                            &kv,
                            &kv,
                            None,
                            Some(kc.clone()),
                            Some(vc.clone()),
                            &meta,
                            None,
                        )
                    }
                })?;
                for v in y.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()? {
                    assert!(v.is_finite());
                    file.write_all(&v.to_le_bytes())?;
                }
            }
        }
    }
    file.flush()?;
    Ok(())
}

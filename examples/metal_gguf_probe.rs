//! cargo run --release --features metal --example metal_gguf_probe -- out.bin
#[cfg(feature = "metal")]
mod support;
#[cfg(not(feature = "metal"))]
fn main() {
    eprintln!("enable --features metal");
}

#[cfg(feature = "metal")]
fn main() -> candle_core::Result<()> {
    use candle_core::{
        quantized::{GgmlDType::*, QTensor},
        Device, Tensor,
    };
    use std::io::Write;

    let dev = Device::new_metal(0)?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(
        std::env::args().nth(1).expect("output file"),
    )?);
    let (n, k) = (2048, 2048);
    let data = |size| {
        (0..size)
            .map(|i: usize| ((i * 317 + 13) % 1031) as f32 / 512.0 - 1.)
            .collect::<Vec<_>>()
    };
    let weights = Tensor::from_vec(data(n * k), (n, k), &Device::Cpu)?;
    let x = Tensor::from_vec(data(32 * k), (32, k), &dev)?;
    for dtype in [Q8_0, Q4K, Q6K, Q3K, Q5K, Q4_0] {
        let w = QTensor::quantize_on_device(&weights, dtype, &dev)?;
        for rows in [1, 2, 4, 7, 8, 9, 16, 32] {
            let xs = x.narrow(0, 0, rows)?;
            let y = support::measure(&dev, &format!("{dtype:?} {rows}"), 64, || {
                xs.apply_op1_no_bwd(&w)
            })?;
            for f in y.flatten_all()?.to_vec1::<f32>()? {
                file.write_all(&f.to_le_bytes())?;
            }
        }
        let xs = x.reshape((32, 1, k))?;
        let y = support::measure(&dev, &format!("{dtype:?} 32x1"), 16, || {
            xs.apply_op1_no_bwd(&w)
        })?;
        for f in y.flatten_all()?.to_vec1::<f32>()? {
            file.write_all(&f.to_le_bytes())?;
        }
    }
    file.flush()?;
    Ok(())
}

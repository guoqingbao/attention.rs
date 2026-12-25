#![cfg(feature = "cuda")]

use attention_rs::gguf_linear::gguf_matmul;
use candle_core::{
    quantized::{ggml_file::qtensor_from_ggml, GgmlDType},
    Device, Result, Tensor,
};

// Odd numbers of superblocks force adjacent rows to alternate between
// 2-byte and 4-byte alignment. Include incomplete warp and batch tiles.
#[test]
fn packed_iq_matches_dequantized_dot_products() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let (rows, cols) = (13, 256 * 5);
    let mut state = 193u32;
    for ty in [GgmlDType::IQ2_S, GgmlDType::IQ3_S, GgmlDType::IQ3_XXS] {
        let mut bytes = vec![0u8; rows * cols / 256 * ty.type_size()];
        for block in bytes.chunks_exact_mut(ty.type_size()) {
            block[..2].copy_from_slice(&half::f16::from_f32(1.0 / 1024.0).to_le_bytes());
            for b in &mut block[2..] {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (state >> 24) as u8;
            }
        }
        let shape = vec![rows, cols];
        let weight = qtensor_from_ggml(ty, &bytes, shape, &dev)?;
        let reference = weight.dequantize(&dev)?.to_device(&Device::Cpu)?;
        for batch in [1, 8, 17] {
            // Make Q8_1 activation quantization exact, with a scale of 1/128.
            let x = (0..batch * cols)
                .map(|i| {
                    if i % 32 == 0 {
                        127.0 / 128.0
                    } else {
                        ((i * 71 % 251) as f32 - 125.0) / 128.0
                    }
                })
                .collect::<Vec<_>>();
            let x = Tensor::from_vec(x, (batch, cols), &Device::Cpu)?;
            let expected = x.matmul(&reference.t()?)?;
            let actual = gguf_matmul(&x.to_device(&dev)?, &weight)?.to_device(&Device::Cpu)?;
            let err = (expected - actual)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(err < 0.001, "{ty:?} batch {batch} max error {err}");
        }
    }
    Ok(())
}

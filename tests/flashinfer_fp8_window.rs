#![cfg(feature = "flashinfer")]
use attention_rs::flashinfer::{prefill_plan, prefill_with_plan, PrefillWindow};
use candle_core::{DType, Device, Result, Tensor};

#[test]
fn fp8_prefill_respects_local_and_global_layers_with_one_plan() -> Result<()> {
    if !attention_rs::has_flashinfer_fp8_e4m3() {
        return Ok(());
    }
    let device = &Device::new_cuda(0)?;
    // Exercise both the partial first tile and the long prefix for which
    // a full-context FA2 plan would partition the KV cache across CTAs.
    for n in [2101, 27672] {
        check_window(device, n)?;
    }
    Ok(())
}

fn check_window(device: &Device, n: usize) -> Result<()> {
    // Muse Glimmer uses 32 query heads, two KV heads and a 2048-token
    // window. A prefix hit can leave only a few new query rows.
    const PAGE: usize = 64;
    const ROWS: usize = 24;
    let pages = n.div_ceil(PAGE);
    let dtype = DType::BF16;
    let q = Tensor::zeros((ROWS, 32, 128), dtype, device)?;
    let k = Tensor::zeros((pages, PAGE, 2, 128), DType::U8, device)?;
    // With zero logits the output is the arithmetic mean of visible values.
    // Put large values before the last row's left boundary.
    let mut v = vec![1f32; pages * PAGE * 2 * 128];
    let high = n - 2048;
    v[..high * 2 * 128].fill(128.);
    let v = Tensor::from_vec(v, k.shape(), device)?.to_dtype(dtype)?;
    let (v, _) = attention_rs::convert_to_fp8(&v, Some(1.))?;
    let scale = Tensor::ones(2, DType::F32, device)?;
    let indices = Tensor::arange(0u32, pages as u32, device)?;
    let ptr = [0u32, pages as u32];
    let starts = [0u32, ROWS as u32];
    let indptr = Tensor::new(&ptr, device)?;
    let cu = Tensor::new(&starts, device)?;
    let last = Tensor::new(&[(n % PAGE) as u32], device)?;
    let plan = prefill_plan(
        device,
        &starts,
        &ptr,
        &[n as u32],
        ROWS as u32,
        1,
        32,
        2,
        128,
        PAGE,
        dtype,
        PrefillWindow::Mixed,
        Some(DType::U8),
        false,
    )?;
    for window in [None, Some(2047)] {
        let out = prefill_with_plan(
            &q,
            &k,
            &v,
            Some(&scale),
            Some(&scale),
            &indices,
            &indptr,
            &last,
            &cu,
            ROWS as u32,
            PAGE,
            32,
            2,
            128,
            1. / 128f32.sqrt(),
            window,
            None,
            &plan,
            false,
        )?;
        let values = out
            .to_dtype(DType::F32)?
            .reshape((ROWS, 32 * 128))?
            .to_vec2::<f32>()?;
        for (i, row) in values.iter().enumerate() {
            let mean = if window.is_some() {
                1. + 127. * (ROWS - 1 - i) as f32 / 2048.
            } else {
                1. + 127. * high as f32 / (n - ROWS + i + 1) as f32
            };
            let tolerance = (mean / 200.).max(0.04);
            for &v in row {
                assert!(
                    (v - mean).abs() < tolerance,
                    "n={n}, window={window:?}, row={i}: {v} vs {mean}"
                );
            }
        }
    }
    Ok(())
}

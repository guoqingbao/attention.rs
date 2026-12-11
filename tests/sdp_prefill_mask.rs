//! `sdp_prefill` takes its mask from the caller: a caller-supplied causal mask
//! must be honoured per sequence, and `None` means unmasked attention.

use attention_rs::{InputMetadata, PagedAttention};
use candle_core::{DType, Device, Result, Tensor, D};

const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 16;

fn prefill_metadata(seqlens: &[u32], device: &Device) -> Result<InputMetadata> {
    let mut cu = vec![0u32];
    for s in seqlens {
        cu.push(cu.last().unwrap() + s);
    }
    let total = *cu.last().unwrap() as usize;
    let max = *seqlens.iter().max().unwrap() as usize;
    let cu = Tensor::new(cu, device)?;
    Ok(InputMetadata {
        is_prefill: true,
        is_mla: false,
        sequence_ids: None,
        mamba_slot_mapping: None,
        slot_mapping: Tensor::zeros(total, DType::I64, device)?,
        block_tables: None,
        block_tables_host: None,
        context_lens_host: None,
        context_lens: None,
        cu_seqlens_q: Some(cu.clone()),
        cu_seqlens_k: Some(cu),
        max_seqlen_q: max,
        max_seqlen_k: max,
        max_context_len: max,
        seqlens: Some(seqlens.to_vec()),
        flashinfer_metadata: None,
        is_mtp_verify: false,
    })
}

fn causal_mask(seq: usize, device: &Device) -> Result<Tensor> {
    let mask: Vec<f32> = (0..seq)
        .flat_map(|i| (0..seq).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
        .collect();
    Tensor::from_vec(mask, (1, 1, seq, seq), device)
}

/// Reference attention for one sequence, `[1, heads, seq, dim]`, GQA-expanded.
fn reference(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64, causal: bool) -> Result<Tensor> {
    let rep = HEADS / KV_HEADS;
    let (_, _, seq, _) = q.dims4()?;
    let k = Tensor::cat(&vec![k; rep], 2)?.reshape((1, HEADS, seq, HEAD_DIM))?;
    let v = Tensor::cat(&vec![v; rep], 2)?.reshape((1, HEADS, seq, HEAD_DIM))?;
    let mut att = (q.matmul(&k.t()?)? * scale)?;
    if causal {
        att = att.broadcast_add(&causal_mask(seq, q.device())?)?;
    }
    let att = candle_nn::ops::softmax_last_dim(&att)?;
    att.matmul(&v)?.transpose(1, 2)
}

fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    (a - b)?
        .abs()?
        .flatten_all()?
        .max(D::Minus1)?
        .to_scalar::<f32>()
}

fn run(use_mask: bool) -> Result<()> {
    let device = Device::Cpu;
    let scale = 1.0 / (HEAD_DIM as f64).sqrt();
    let attn = PagedAttention::new(
        HEADS,
        HEAD_DIM,
        scale as f32,
        Some(KV_HEADS),
        None,
        device.clone(),
        None,
        false,
    )?;
    // Two packed sequences, so the per-sequence mask must restart.
    let seqlens = [5u32, 3u32];
    let total = 8;
    let q = Tensor::randn(0f32, 1f32, (1, HEADS, total, HEAD_DIM), &device)?;
    let k = Tensor::randn(0f32, 1f32, (1, KV_HEADS, total, HEAD_DIM), &device)?;
    let v = Tensor::randn(0f32, 1f32, (1, KV_HEADS, total, HEAD_DIM), &device)?;
    let meta = prefill_metadata(&seqlens, &device)?;
    let masks: Vec<Tensor> = seqlens
        .iter()
        .map(|&l| causal_mask(l as usize, &device))
        .collect::<Result<_>>()?;
    let out = attn.sdp_prefill(&q, &k, &v, use_mask.then_some(&masks), &meta, None)?;
    let mut start = 0;
    for &len in &seqlens {
        let len = len as usize;
        let expected = reference(
            &q.narrow(2, start, len)?,
            &k.narrow(2, start, len)?,
            &v.narrow(2, start, len)?,
            scale,
            use_mask,
        )?;
        let d = max_diff(&out.narrow(1, start, len)?, &expected)?;
        assert!(d < 1e-4, "offset {start}, mask={use_mask}: max diff {d}");
        start += len;
    }
    Ok(())
}

#[test]
fn caller_causal_mask_is_applied_per_sequence() -> Result<()> {
    run(true)
}

#[test]
fn no_mask_means_unmasked_attention() -> Result<()> {
    run(false)
}

use crate::{
    gdn::gated_delta_rule_recurrence_varlen_gqa, qwen4::qsa_select_decode_paged, sampler::Sampler,
    sort::ArgSortOp,
};
use candle_core::{DType, Device, Result, Tensor};

#[test]
fn sampling_preserves_top_ranks_across_tiles_and_views() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let vocab = 32769;
    let mut data = vec![-100f32; 3 * vocab];
    data[0] = 1.;
    // All winning ranks in the first sampled row belong to the same tile.
    // Reading a blocked radix sort as striped would drop ranks 1, 2 and 3.
    data[vocab + 7..vocab + 11].fill(1.);
    data[2 * vocab + 1023] = 1.;
    data[2 * vocab + 1024] = 1.;
    data[3 * vocab - 1] = 1.;
    let logits = Tensor::from_vec(data, (3, vocab), &dev)?;
    let sm = crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0);
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        if dtype == DType::BF16 && sm < 80 {
            continue;
        }
        let rows = logits.to_dtype(dtype)?.narrow(0, 1, 2)?;
        let sampler = Sampler::new();
        let mut seen = [false; 4];
        for seed in 0..64 {
            let ids = sampler.sample_cuda(&rows, 4, 1., 1., seed)?;
            assert!((7..11).contains(&ids[0]));
            seen[ids[0] as usize - 7] = true;
            assert!([1023, 1024, 32768].contains(&ids[1]));
        }
        assert!(seen.into_iter().all(|v| v));
        for k in [1, 20, 33, 65, 129, 256] {
            // A small nucleus contains only the first tied token.
            assert_eq!(sampler.sample_cuda(&rows, k, 0.1, 1., 42)?, [7, 1023]);
        }
    }
    Ok(())
}

#[test]
fn batched_paged_selection_matches_visible_scores() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    // A nonzero starting table row, a partial group, a short prefix,
    // a tie, and a prefix longer than the top-k budget in the same launch.
    let tables = Tensor::new(&[[0u32, 0], [1, 0], [0, 1], [1, 0], [0, 1]], &dev)?;
    let positions = Tensor::new(&[1i64, 7, 11, 31], &dev)?;
    let cache = Tensor::new(&[3f32, 1., 4., 2., 4., 5., 5., 0.], &dev)?.reshape((2, 4, 1))?;
    let q = Tensor::new(&[1f32, 1., 1., 2.], &dev)?.reshape((4, 1, 1))?;
    let selected = qsa_select_decode_paged(&q, &cache, &tables, &positions, 1, 4, 3)?;
    let pad = i32::MAX as u32;
    assert_eq!(
        selected.to_vec2::<u32>()?,
        [[pad, pad, pad], [0, 1, pad], [1, 2, 0], [5, 6, 2]]
    );
    Ok(())
}

#[test]
fn expert_sort_preserves_each_assignment() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let mut input = (0..17664).map(|i| (i * 191) % 256).collect::<Vec<u32>>();
    input.push(u32::MAX);
    let (keys, ids) = Tensor::new(input.as_slice(), &dev)?.sort(true)?;
    let keys = keys.to_vec1::<u32>()?;
    let mut ids = ids.to_vec1::<u32>()?;
    assert!(keys.windows(2).all(|pair| pair[0] <= pair[1]));
    for (key, &id) in keys.iter().zip(&ids) {
        assert_eq!(*key, input[id as usize]);
    }
    ids.sort_unstable();
    assert!(ids.iter().enumerate().all(|(i, &id)| i == id as usize));
    Ok(())
}

#[cfg(not(feature = "cutlass"))]
#[test]
fn grouped_fp8_matches_general_wmma() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let experts = 64;
    let weights = (0..experts * 128 * 128)
        .map(|i| ((i * 17 + i / 32) % 125) as u8)
        .collect();
    let weights = Tensor::from_vec(weights, (experts, 128, 128), &dev)?;
    let scales = Tensor::rand(0.001f32, 0.02, (experts, 1, 1), &dev)?;
    let repeated = scales.broadcast_as((experts, 2, 2))?.contiguous()?;
    for rows in [256, 514, 2050] {
        // Skewed segments, empty experts and a partial tile.
        let assignments = (0..rows).map(|i| (i % 39) as u32).collect::<Vec<_>>();
        let (keys, ids) = Tensor::new(assignments.as_slice(), &dev)?.sort(true)?;
        for routed in [false, true] {
            let n = if routed { rows } else { rows / 2 };
            let x = Tensor::rand(-1f32, 1., (n, 128), &dev)?.to_dtype(DType::F16)?;
            let routing = routed
                .then(|| Tensor::rand(0f32, 1., rows, &dev))
                .transpose()?;
            let run = |scales, block| {
                crate::moe::moe_gemm_fp8(
                    &x, &weights, scales, &routing, &ids, &keys, 2, block, block, true,
                )
            };
            let a = run(&scales, 128)?;
            let b = run(&repeated, 64)?;
            assert_eq!(
                a.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                b.to_dtype(DType::F32)?.to_vec2::<f32>()?
            );
        }
    }
    Ok(())
}

#[test]
fn grouped_recurrence_matches_snapshot_path() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    let q = Tensor::rand(-0.1f32, 0.1, (13, 16, 128), &dev)?;
    let k = Tensor::rand(-0.1f32, 0.1, (13, 16, 128), &dev)?;
    let v = Tensor::rand(-1f32, 1., (13, 32, 128), &dev)?;
    let g = Tensor::rand(-1f32, 0., (13, 32), &dev)?;
    let beta = Tensor::rand(0f32, 1., (13, 32), &dev)?;
    let snapshots = Tensor::zeros((13, 32, 128, 128), DType::F32, &dev)?;
    for (slots, offsets) in [(vec![1i64], vec![0u32, 13]), (vec![1, 0], vec![0, 4, 13])] {
        let slots = Tensor::new(slots.as_slice(), &dev)?;
        let offsets = Tensor::new(offsets.as_slice(), &dev)?;
        let mut state = Tensor::rand(-1f32, 1., (2, 32, 128, 128), &dev)?;
        let mut reference = state.copy()?;
        let run = |s: &mut Tensor, snap| {
            gated_delta_rule_recurrence_varlen_gqa(
                &q, &k, &v, &g, &beta, s, &slots, &offsets, 0.1, snap,
            )
        };
        let y = run(&mut state, None)?;
        let expected = run(&mut reference, Some(&snapshots))?;
        for (a, b) in [(y, expected), (state, reference)] {
            assert_eq!((a - b)?.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
        }
    }
    Ok(())
}

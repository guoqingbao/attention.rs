use super::*;
use candle_core::quantized::GgmlDType as G;

fn floats(dev: &metal::Device, x: &[f32]) -> Buffer {
    upload(dev, bytemuck::cast_slice(x))
}
fn read<T: bytemuck::Pod>(buf: &Buffer) -> Vec<T> {
    // Each caller has waited for the writing command buffer.
    unsafe {
        std::slice::from_raw_parts(
            buf.contents().cast::<T>(),
            buf.length() as usize / std::mem::size_of::<T>(),
        )
        .to_vec()
    }
}

#[test]
fn packed_experts_and_engram_rows() -> Result<()> {
    let device = Device::new_metal(0)?;
    let d = device.as_metal_device()?.device();
    let queue = d.new_command_queue();
    let work = Work::new(d);
    for (ty, col, expected) in [
        (G::IQ1_M, 1, 0.125),
        (G::IQ1_S, 1, 0.125),
        (G::IQ2_XXS, 0, 1.),
        (G::IQ2_XS, 0, 1.),
        (G::IQ2_S, 0, 1.),
    ] {
        let n = 4;
        let stride = n * ty.type_size();
        let mut data = memmap2::MmapMut::map_anon(stride * K)?;
        for (i, b) in data.chunks_exact_mut(ty.type_size()).enumerate() {
            let scale = half::f16::from_f32((1 + i / n) as f32);
            if ty == G::IQ1_M {
                b[0] = 2;
                for j in 0..4 {
                    b[49 + 2 * j] = ((scale.to_bits() >> (4 * j)) as u8) << 4;
                }
            } else {
                b[..2].copy_from_slice(&scale.to_le_bytes());
                if ty == G::IQ1_S {
                    b[2] = 2;
                }
            }
        }
        let mut w = Weights::default();
        w.insert_gguf(
            "bank".into(),
            Arc::new(data.make_read_only()?),
            0,
            vec![K, n, 256],
            ty,
        )?;
        let raw = w.get("bank", &[K, n, 256])?;
        let bank = Bank {
            matrix: Matrix::new(raw, n, 256, K)?,
            data: BankData::Packed(raw.clone()),
            resident: None,
        };
        let mut x = vec![0f32; 256];
        x[col] = 1.;
        let x = floats(d, &x);
        let y = floats(d, &[0.; K * 4]);
        let staged = d.new_buffer((K * stride) as u64, SHARED);
        bank.stage(&[5, 2, 0, 3, 1, 4], &staged)?;
        let p = Pass::new(d, &queue, &work.order);
        bank.matrix
            .apply(&p, &staged, &x, &y, 0, K, K, &work.order, true)?;
        p.finish()?;
        for (row, id) in read::<f32>(&y).chunks_exact(n).zip([5, 2, 0, 3, 1, 4]) {
            assert_eq!(row, [expected * (id + 1) as f32; 4], "{ty:?}");
        }
    }
    let mut rows = [[0u8; 272]; 24];
    for (i, r) in rows.iter_mut().enumerate() {
        for b in r[..144].chunks_exact_mut(18) {
            b[..2].copy_from_slice(&half::f16::from_f32((i + 1) as f32).to_le_bytes());
            b[2..].fill(0xf0);
        }
    }
    let bytes = upload(d, rows.as_flattened());
    let p = Pass::new(d, &queue, &work.order);
    p.run("rows", 24, 256, &[&bytes, &work.eg], &[20])?;
    p.finish()?;
    for (j, x) in read::<f32>(&work.eg).into_iter().enumerate() {
        assert_eq!(
            x,
            (1 + j / 256) as f32 * if j % 32 < 16 { -127. } else { 113. }
        );
    }
    Ok(())
}

// Metal may normalize with a rounded reciprocal. Allow two FP32 epsilons
// on nonzero attention outputs while checking skipped values exactly.
fn check_normalized(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() <= 2. * f32::EPSILON * expected.abs(),
        "expected {expected}, got {actual}"
    );
}

#[test]
fn paged_attention_sink_and_stable_index_selection() -> Result<()> {
    let device = Device::new_metal(0)?;
    let d = device.as_metal_device()?.device();
    let queue = d.new_command_queue();
    let w = Work::new(d);
    let pages = upload(d, bytemuck::cast_slice(&[1u32, 0]));
    let mut window = vec![0.; 128 * 512];
    // Position 64 lives in physical slot zero. With zero queries and a
    // zero sink there are 65 equally weighted rows and one sink.
    window[..448].fill(66.);
    window[512..64 * 512].fill(123.);
    let window = floats(d, &window);
    let q = floats(d, &[0.; 64 * 512]);
    let sink = floats(d, &[0.; 64]);
    let mut scores = vec![0u32; 1030];
    scores[1029] = 1;
    let scores = upload(d, bytemuck::cast_slice(&scores));
    let p = Pass::new(d, &queue, &w.order);
    p.run(
        "select",
        1,
        256,
        &[&scores, &w.pick, &w.candidates],
        &[1030, 0],
    )?;
    p.run(
        "attention",
        64,
        256,
        &[&q, &window, &window, &pages, &w.pick, &sink, &w.out],
        &[64, 0, 0, 0],
    )?;
    p.finish()?;
    let picks = read::<u32>(&w.pick);
    assert!(picks[..511].iter().copied().eq(0..511));
    assert_eq!(picks[511], 1029);
    for row in read::<f32>(&w.out).chunks_exact(512) {
        for &v in &row[..448] {
            check_normalized(v, 1.);
        }
        assert_eq!(&row[448..], &[0.; 64]);
    }
    Ok(())
}

#[test]
fn router_selects_three_draft_or_six_target_experts() -> Result<()> {
    let device = Device::new_metal(0)?;
    let d = device.as_metal_device()?.device();
    let queue = d.new_command_queue();
    let w = Work::new(d);
    for n in [128, 192, 384] {
        let count = if n == 128 { 3 } else { K };
        let scores = floats(d, &vec![0.; n]);
        let bias = floats(d, &(0..n).map(|i| i as f32).collect::<Vec<_>>());
        let p = Pass::new(d, &queue, &w.order);
        p.run(
            "route",
            1,
            512,
            &[&scores, &bias, &w.ids, &w.weights],
            &[n as u32],
        )?;
        p.finish()?;
        assert!(read::<u32>(&w.ids)
            .into_iter()
            .take(count)
            .eq((0..n as u32).rev().take(count)));
        for x in read::<f32>(&w.weights).into_iter().take(count) {
            assert!((x - 1.5 / count as f32).abs() < 1.0e-6);
        }
    }
    Ok(())
}

// Reuse one zero-filled anonymous mapping for all banks. Real dimensions
// exercise the production strides without checkpoint files or disk usage.
#[test]
#[ignore = "uses about 2 GiB of unified memory"]
fn synthetic_three_layer_forward_and_dspark() -> Result<()> {
    let device = Device::new_metal(0)?;
    let mut w = Weights {
        gguf: true,
        ..Default::default()
    };
    let zeros = Arc::new(memmap2::MmapMut::map_anon(E * D * F / 256 * 66)?.make_read_only()?);
    // A row of ones in both the embedding and the head. With zero sublayer
    // projections the streams stay identical and the last RMS norm cancels
    // their common scale, giving exactly one nonzero vocabulary logit.
    let mut vocab = memmap2::MmapMut::map_anon(V * D / 256 * 176)?;
    for b in vocab[..D / 256 * 176].chunks_exact_mut(176) {
        b[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
        b[4..8].fill(1);
        b[12..16].fill(1);
        b[48..].fill(0x11);
    }
    let vocab = Arc::new(vocab.make_read_only()?);
    for name in ["token_embd.weight", "output.weight"] {
        w.insert_gguf(name.into(), vocab.clone(), 0, vec![V, D], G::Q5K)?;
    }
    let mut norm = memmap2::MmapMut::map_anon(D * 4)?;
    norm.copy_from_slice(bytemuck::cast_slice(&[1f32; D]));
    w.insert_gguf(
        "output_norm.weight".into(),
        Arc::new(norm.make_read_only()?),
        0,
        vec![D],
        G::F32,
    )?;
    for i in 0..3 {
        let mut add = |name: &str, shape: Vec<usize>, ty: G| {
            w.insert_gguf(
                format!("blk.{i}.{name}.weight"),
                zeros.clone(),
                0,
                shape,
                ty,
            )
        };
        for name in ["attn", "ffn"] {
            add(&format!("hc_{name}_fn"), vec![24, 4 * D], G::F32)?;
            add(&format!("hc_{name}_base"), vec![24], G::F32)?;
            add(&format!("hc_{name}_scale"), vec![3], G::F32)?;
            add(&format!("{name}_norm"), vec![D], G::F32)?;
        }
        for (name, n) in [
            ("attn_q_a_norm", 1280),
            ("attn_kv_a_norm", 512),
            ("attn_sinks", 64),
        ] {
            add(name, vec![n], G::F32)?;
        }
        for (name, n, c) in [
            ("attn_q_a", 1280, D),
            ("attn_q_b", 32768, 1280),
            ("attn_kv", 512, D),
            ("attn_output_a", 8192, 4096),
            ("attn_output_b", D, 8192),
        ] {
            add(
                name,
                vec![n, c],
                if matches!(name, "attn_q_a" | "attn_kv") {
                    G::Q8_0
                } else {
                    G::Q5K
                },
            )?;
        }
        add("ffn_gate_inp", vec![192, D], G::BF16)?;
        for (name, n, c, ty) in [
            ("gate", F, D, G::IQ1_M),
            ("up", F, D, G::IQ1_S),
            ("down", D, F, G::IQ2_XXS),
        ] {
            add(&format!("ffn_{name}_shexp"), vec![n, c], G::Q5K)?;
            add(&format!("ffn_{name}_exps"), vec![192, n, c], ty)?;
        }
        if i == 1 {
            add("engram_kv", vec![5 * D, 6144], G::Q5K)?;
            add("engram_gate", vec![4, D], G::F32)?;
            add("engram_embd", vec![24, 256], G::IQ4_NL)?;
        }
        if i == 2 {
            add("attn_compressor_kv", vec![512, D], G::BF16)?;
            add("attn_compressor_gate", vec![512, D], G::BF16)?;
            add("attn_compressor_norm", vec![512], G::F32)?;
            add("indexer.attn_k", vec![128, 512], G::BF16)?;
            add("indexer.k_norm", vec![128], G::F32)?;
            add("indexer.attn_q_b", vec![4096, 1280], G::BF16)?;
            add("indexer.proj", vec![32, D], G::BF16)?;
        }
        w.insert_gguf(
            format!("blk.{i}.exp_probs_b.bias"),
            zeros.clone(),
            0,
            vec![192],
            G::F32,
        )?;
    }
    let plan = Plan {
        auto_context: false,
        local_layers: 0..3,
        max_context: 128,
        layers: 3,
        num_blocks: 2,
        parallelism: 1,
        demand_experts: true,
        cpu_expert_threads: None,
        cpu_draft_threads: None,
        vram_mib: Some(2048),
        engram_cache_mib: None,
        prefill_rows: None,
        uncached_single: false,
    };
    let mut decoder = Decoder::new_with_progress(&w, &plan, &device, |_| {})?;
    let mut output = decoder.logits(2)?;
    for position in 0..2 {
        let t = Token {
            position,
            id: 0,
            pages: &[1, 0],
            output: Some(position),
            uncached_following: 0,
        };
        decoder.forward(&[t], position == 0, None, &mut output, |_, li| {
            assert_eq!(li, 0);
            Ok(EngramRows::Host([0; 5], Box::new([[0; 272]; 24])))
        })?;
    }
    for logits in output.into_tensor().to_vec2::<f32>()? {
        assert!((logits[0] - D as f32).abs() < 0.01, "{}", logits[0]);
        assert!(logits[1..].iter().all(|&x| x == 0.));
    }
    assert_eq!(decoder.stats()?, [36, 36, 0]);
    // Reuse the synthetic projections for the three draft layers. Attach
    // them separately so the same fixture can also test ordinary decoding.
    let d = device.as_metal_device()?.device();
    for i in 0..3 {
        for (name, n, c) in [("gate", F, D), ("up", F, D), ("down", D, F)] {
            let key = format!("blk.{i}.ffn_{name}_exps.weight");
            w.tensors.remove(&key);
            w.insert_mxfp4(key, zeros.clone(), 0, vec![128, n, c])?;
        }
        for (name, shape, ty) in [
            ("ffn_gate_inp.weight", vec![128, D], G::BF16),
            ("exp_probs_b.bias", vec![128], G::F32),
        ] {
            let key = format!("blk.{i}.{name}");
            w.tensors.remove(&key);
            w.insert_gguf(key, zeros.clone(), 0, shape, ty)?;
        }
    }
    w.insert_gguf(
        "fc.weight".into(),
        zeros.clone(),
        0,
        vec![D, 3 * D],
        G::BF16,
    )?;
    w.insert_gguf("enc.output_norm.weight".into(), zeros, 0, vec![D], G::F32)?;
    // The anchor 10 selects basis vector 0 and predicts 11. Its successor
    // selects vector 1 and predicts 12, etc. Only the transition contributes.
    for (name, start) in [("markov_w1.weight", 10), ("markov_w2.weight", 11)] {
        let mut data = memmap2::MmapMut::map_anon(V * 256 * 2)?;
        for i in 0..5 {
            let j = ((start + i) * 256 + i) * 2;
            data[j..j + 2].copy_from_slice(&half::bf16::ONE.to_le_bytes());
        }
        w.insert_gguf(
            name.into(),
            Arc::new(data.make_read_only()?),
            0,
            vec![V, 256],
            G::BF16,
        )?;
    }
    let mut conf = memmap2::MmapMut::map_anon((D + 256) * 4)?;
    conf[D * 4..(D + 5) * 4].copy_from_slice(bytemuck::cast_slice(&[2f32, 1., 0., -1., -2.]));
    w.insert_gguf(
        "conf_proj.weight".into(),
        Arc::new(conf.make_read_only()?),
        0,
        vec![1, D + 256],
        G::F32,
    )?;
    let weights = DraftWeights::load(&mut Loader {
        w: &w,
        dev: d,
        experts: 128,
        bytes: 0,
        budget: 2048 * MIB,
    })?;
    decoder.staging = std::array::from_fn(|_| d.new_buffer((3 * D * F * 17 / 32) as u64, SHARED));
    let draft = Draft::new(weights, d, 128);
    let p = Pass::new(d, &decoder.queue, &decoder.work.order);
    for i in 0..3 {
        draft.tap(&p, &decoder.work, i)?;
    }
    draft.context(&p, &decoder.work, 0, 64)?;
    p.finish()?;
    decoder.draft = Some(draft);
    let (tokens, scores) = decoder.propose(1, 10, &[1, 0])?;
    assert_eq!(tokens, [11, 12, 13, 14, 15]);
    for (i, score) in scores.into_iter().enumerate() {
        assert!((score - 1. / (1. + (i as f32 - 2.).exp())).abs() < 1e-6);
    }
    assert!(decoder.propose(1, 10, &[2]).is_err());
    assert!(decoder.propose(124, 10, &[1, 0]).is_err());
    Ok(())
}

#[test]
fn compressed_keys_follow_paged_ranking_and_skip_evicted_window_rows() -> Result<()> {
    let device = Device::new_metal(0)?;
    let d = device.as_metal_device()?.device();
    let queue = d.new_command_queue();
    let w = Work {
        iq: floats(d, &[1.; 4096]),
        iw: floats(d, &[1.; 32]),
        ..Work::new(d)
    };
    let table = (0..17u32).rev().collect::<Vec<_>>();
    let pages = upload(d, bytemuck::cast_slice(&table));
    let slot = |pos: usize| table[pos / 64] as usize * 64 + pos % 64;
    let q = floats(d, &[0.; 64 * 512]);
    let sink = floats(d, &[0.; 64]);
    for ratio in [1usize, 2] {
        let pos = 513 * ratio - 1;
        let mut index = vec![0.; 17 * 64 * 128];
        index[slot(pos) * 128] = 1.;
        let index = floats(d, &index);
        // The newest key must displace key 511. A very large local value
        // just outside the 128-token window must not be read either.
        let mut keys = vec![0.; 17 * 64 * 512];
        keys[slot(pos) * 512] = 641.;
        keys[slot(pos - ratio) * 512] = 10000.;
        let keys = floats(d, &keys);
        let mut window = vec![0.; 17 * 64 * 512];
        window[slot(pos - 128) * 512] = 10000.;
        let window = floats(d, &window);
        let p = Pass::new(d, &queue, &w.order);
        let layer = if ratio == 1 { 20 } else { 14 };
        w.rank(&p, &index, &pages, layer, 513, ratio as u32)?;
        p.run(
            "attention",
            64,
            256,
            &[&q, &window, &keys, &pages, &w.pick, &sink, &w.out],
            &[pos as u32, ratio as u32, 0, 0],
        )?;
        p.finish()?;
        assert_eq!(read::<u32>(&w.pick)[511], 512);
        for head in read::<f32>(&w.out).chunks_exact(512) {
            check_normalized(head[0], 1.);
            assert!(head[1..].iter().all(|&v| v == 0.));
        }
    }
    Ok(())
}

#[test]
fn engram_gate_uses_four_separate_streams() -> Result<()> {
    let device = Device::new_metal(0)?;
    let d = device.as_metal_device()?.device();
    let queue = d.new_command_queue();
    let w = Work::new(d);
    let h = floats(d, &vec![1.; 4 * D]);
    let mut kv = vec![1.; 5 * D];
    kv[4 * D..].fill(2.);
    let kv = floats(d, &kv);
    let gates = [-4f32, -1., 1., 4.];
    let scales = gates
        .iter()
        .flat_map(|v| std::iter::repeat_n(*v / (D as f32).sqrt(), D))
        .collect::<Vec<_>>();
    let weight = floats(d, &scales);
    let p = Pass::new(d, &queue, &w.order);
    p.run("inject", 4, 256, &[&h, &kv, &weight], &[])?;
    p.finish()?;
    for (row, z) in read::<f32>(&h).chunks_exact(D).zip(gates) {
        let expected = 1. + 2. / (1. + (-z.abs().sqrt().copysign(z)).exp());
        assert!(row.iter().all(|&x| (x - expected).abs() < 1.0e-5));
    }
    Ok(())
}

#[test]
fn dspark_reads_prefix_and_all_noise_rows_without_publishing_them() -> Result<()> {
    let device = Device::new_metal(0)?;
    let d = device.as_metal_device()?.device();
    let queue = d.new_command_queue();
    let w = Work::new(d);
    let pages = upload(d, bytemuck::cast_slice(&[1u32]));
    let mut history = vec![1000.; 128 * 512];
    history[64 * 512..65 * 512].fill(0.);
    history[64 * 512] = 7.;
    let window = floats(d, &history);
    let mut noise = vec![0.; 5 * 512];
    for i in 0..5 {
        noise[i * 512] = (i + 1) as f32 * 7.;
    }
    let keys = floats(d, &noise);
    let q = floats(d, &[0.; 64 * 512]);
    let sink = floats(d, &[0.; 64]);
    for position in [1, 5] {
        let p = Pass::new(d, &queue, &w.order);
        p.run(
            "attention",
            64,
            256,
            &[&q, &window, &keys, &pages, &w.pick, &sink, &w.out],
            &[position, 0, 1, 1],
        )?;
        p.finish()?;
        for head in read::<f32>(&w.out).chunks_exact(512) {
            check_normalized(head[0], 16.); // (7 + 7 + 14 + 21 + 28 + 35 + sink) / 7
            assert!(head[1..].iter().all(|&v| v == 0.));
        }
        assert_eq!(read::<f32>(&window), history);
    }
    Ok(())
}

#[test]
fn dspark_mxfp4_layouts_and_fp8_scales() -> Result<()> {
    let device = Device::new_metal(0)?;
    let d = device.as_metal_device()?.device();
    let queue = d.new_command_queue();
    let w = Work::new(d);
    let ids = upload(d, bytemuck::cast_slice(&[2u32, 0, 1]));
    let x = floats(d, &(1..=32).map(|i| i as f32).collect::<Vec<_>>());
    let y = floats(d, &[0.; 3]);
    for kind in [39, 101] {
        let mut data = [0u8; 3 * 17];
        for (i, b) in data.chunks_exact_mut(17).enumerate() {
            b[if kind == 39 { 0 } else { 16 }] = 127 + i as u8;
            // +1 for the first 16 columns and -1.5 for the other 16.
            if kind == 39 {
                b[1..].fill(0xb2);
            } else {
                b[..8].fill(0x22);
                b[8..16].fill(0xbb);
            }
        }
        let bank = upload(d, &data);
        let p = Pass::new(d, &queue, &w.order);
        p.run(
            "draft_expert",
            3,
            32,
            &[&bank, &x, &ids, &y],
            &[1, 32, kind, 1],
        )?;
        p.finish()?;
        let dot = 136. - 1.5 * 392.;
        assert_eq!(read::<f32>(&y), [dot * 4., dot, dot * 2.]);
    }
    let mut data = vec![0x38; 64 * 32];
    data[32 * 32..].fill(0xbc);
    data.extend_from_slice(&[127, 128]);
    let bank = upload(d, &data);
    let y = floats(d, &[0.; 64]);
    let p = Pass::new(d, &queue, &w.order);
    p.run("draft_fp8", 64, 32, &[&bank, &x, &y], &[64, 32, 64, 0])?;
    p.finish()?;
    let y = read::<f32>(&y);
    assert_eq!(y[..32], [528.; 32]);
    assert_eq!(y[32..], [-1584.; 32]);
    Ok(())
}

#[test]
fn dspark_fp8_transition_uses_previous_token_for_confidence() -> Result<()> {
    let device = Device::new_metal(0)?;
    let d = device.as_metal_device()?.device();
    let queue = d.new_command_queue();
    let w = Work::new(d);
    let mut data = vec![0u8; 256 * 256 + 8 * 8];
    // Token 33 contributes +2 in column 35, token 71 scores +6.
    data[33 * 256 + 35] = 0x38;
    data[71 * 256 + 35] = 0x3c;
    data[256 * 256 + 8 + 1] = 128;
    data[256 * 256 + 16 + 1] = 128;
    let mat = upload(d, &data);
    let ids = upload(d, bytemuck::cast_slice(&[33u32, 0]));
    let logits = floats(d, &[0.; 256]);
    let hidden = floats(d, &[0.; D]);
    let mut conf = vec![0.; D + 256];
    conf[D + 35] = 1.;
    let conf = floats(d, &conf);
    let confidence = floats(d, &[0.]);
    let p = Pass::new(d, &queue, &w.order);
    p.run(
        "markov",
        256,
        32,
        &[&mat, &mat, &ids, &logits],
        &[100, 100, 0, 256],
    )?;
    p.run(
        "pick",
        1,
        256,
        &[&logits, &hidden, &conf, &mat, &ids, &confidence],
        &[100, 0, 256, 0],
    )?;
    p.finish()?;
    assert_eq!(read::<f32>(&logits)[71], 6.);
    assert_eq!(read::<u32>(&ids), [33, 71]);
    assert!((read::<f32>(&confidence)[0] - 1. / (1. + (-2f32).exp())).abs() < 1e-6);
    Ok(())
}

// Exercise actual Matrix/Bank routing, including the staged order and both
// broadcast gate/up and per-route down activations, against Candle CPU.
#[test]
fn extended_packed_experts_match_candle() -> Result<()> {
    use crate::deepseek_v4::common::packed_expert_fixture;
    use candle_core::quantized::ggml_file::qtensor_from_ggml;
    let device = Device::new_metal(0)?;
    let d = device.as_metal_device()?.device();
    let queue = d.new_command_queue();
    let work = Work::new(d);
    let (n, c) = (5, 256);
    let order = [5u32, 2, 0, 3, 1, 4];
    for ty in [
        G::TQ1_0,
        G::TQ2_0,
        G::MXFP4,
        G::NVFP4,
        G::Q1_0,
        G::Q2_0,
        G::F8_E4M3,
        G::PTQ1_0,
    ] {
        let bytes = packed_expert_fixture(ty, K * n * c);
        let expected = qtensor_from_ggml(ty, &bytes, vec![K * n, c], &Device::Cpu)?
            .dequantize(&Device::Cpu)?
            .to_vec2::<f32>()?;
        let mut map = memmap2::MmapMut::map_anon(bytes.len())?;
        map.copy_from_slice(&bytes);
        let mut w = Weights::default();
        w.insert_gguf(
            "bank".into(),
            Arc::new(map.make_read_only()?),
            0,
            vec![K, n, c],
            ty,
        )?;
        let raw = w.get("bank", &[K, n, c])?;
        let bank = Bank {
            matrix: Matrix::new(raw, n, c, K)?,
            data: BankData::Packed(raw.clone()),
            resident: None,
        };
        assert_eq!(
            bank.matrix.packed,
            Some((ty.to_u32() as i32, ty.block_size()))
        );
        let staged = d.new_buffer(bytes.len() as u64, SHARED);
        bank.stage(&order, &staged)?;
        let resident = upload(d, &bytes);
        let ids = upload(d, bytemuck::cast_slice(&order));
        for broadcast in [true, false] {
            let x: Vec<f32> = (0..if broadcast { c } else { K * c })
                .map(|i| ((3 * i + i / c) % 7) as f32 - 3.)
                .collect();
            let buf = floats(d, &x);
            for (weights, expert_ids) in [(&staged, &work.order), (&resident, &ids)] {
                let y = floats(d, &[0.; K * 5]);
                let p = Pass::new(d, &queue, &work.order);
                bank.matrix
                    .apply(&p, weights, &buf, &y, 0, K, K, expert_ids, broadcast)?;
                p.finish()?;
                for (r, row) in read::<f32>(&y).chunks_exact(n).enumerate() {
                    let a = &x[if broadcast { 0 } else { r * c }..][..c];
                    for (j, &actual) in row.iter().enumerate() {
                        let b = &expected[order[r] as usize * n + j];
                        let sum: f32 = a.iter().zip(b).map(|(a, b)| a * b).sum();
                        let magnitude: f32 = a.iter().zip(b).map(|(a, b)| (a * b).abs()).sum();
                        assert!(
                            (actual - sum).abs() <= 1e-5 * (1. + magnitude),
                            "{ty:?} broadcast={broadcast} route={r} row={j}: {actual} vs {sum}"
                        );
                    }
                }
            }
        }
    }
    // The original DSpark MXFP4 path stays separate.
    let data = Arc::new(memmap2::MmapMut::map_anon(128 * 17)?.make_read_only()?);
    let draft = Raw {
        data,
        range: 0..128 * 17,
        kind: 39,
        shape: vec![128, 1, 32],
    };
    assert!(Matrix::new(&draft, 1, 32, 128)?.packed.is_none());
    Ok(())
}

// The 1214 IQ1_S checkpoint uses Q1_0 gate/up and IQ1_S down in layer 14.
// Keep the real intermediate width. Three Q1_0 blocks per input row also
// catch code that assumes all packed rows have a multiple of 256 elements.
#[test]
fn mixed_q1_iq1_routed_experts() -> Result<()> {
    const WIDTH: usize = 384;
    const EXPERTS: usize = 8;
    let device = Device::new_metal(0)?;
    let d = device.as_metal_device()?.device();
    let queue = d.new_command_queue();
    let mut work = Work::new(d);
    let ids = [7u32, 2, 0, 6, 1, 4];
    work.ids = upload(d, bytemuck::cast_slice(&ids));
    let mut x = [0f32; WIDTH];
    x[WIDTH - 1] = 1.;
    work.x = floats(d, &x);

    let bank = |ty: G, n: usize, c: usize, gate: bool| -> Result<Bank> {
        let row = c / ty.block_size() * ty.type_size();
        let mut data = memmap2::MmapMut::map_anon(EXPERTS * n * row)?;
        for (id, expert) in data.chunks_exact_mut(n * row).enumerate() {
            // Only the final hidden channel contributes. Use opposite signs
            // for gate and up, and an expert-dependent scale on each bank.
            let scale = half::f16::from_f32((id + 1) as f32 / 8.).to_le_bytes();
            if ty == G::Q1_0 {
                let block = &mut expert[n * row - ty.type_size()..];
                block[..2].copy_from_slice(&scale);
                if gate {
                    block[17] = 0x80;
                }
            } else {
                // IQ1_S codebook entry zero decodes to -0.875 times the scale.
                for r in expert.chunks_exact_mut(row) {
                    r[row - ty.type_size()..][..2].copy_from_slice(&scale);
                }
            }
        }
        let mut w = Weights::default();
        w.insert_gguf(
            "test".into(),
            Arc::new(data.make_read_only()?),
            0,
            vec![EXPERTS, n, c],
            ty,
        )?;
        let raw = w.get("test", &[EXPERTS, n, c])?;
        Ok(Bank {
            matrix: Matrix::new(raw, n, c, EXPERTS)?,
            data: BankData::Packed(raw.clone()),
            resident: None,
        })
    };
    let mut banks = [
        bank(G::Q1_0, F, WIDTH, true)?,
        bank(G::Q1_0, F, WIDTH, false)?,
        bank(G::IQ1_S, WIDTH, F, false)?,
    ];
    let staging = banks
        .each_ref()
        .map(|bank| d.new_buffer((K * bank.matrix.bytes) as u64, SHARED));
    for resident in [false, true] {
        for (bank, dst) in banks.iter_mut().zip(&staging) {
            if resident {
                let BankData::Packed(raw) = &bank.data else {
                    unreachable!()
                };
                bank.resident = Some(upload(d, raw.bytes()));
            } else {
                bank.stage(&ids, dst)?;
            }
        }
        work.down = floats(d, &[f32::NAN; K * WIDTH]);
        let p = Pass::new(d, &queue, &work.order);
        work.routed(&p, &banks, EXPERTS, K, &staging)?;
        p.finish()?;
        for (&id, row) in ids.iter().zip(read::<f32>(&work.down).chunks_exact(WIDTH)) {
            let s = (id + 1) as f32 / 8.;
            let expected = 0.875 * s * s * s / (1. + (-s).exp());
            assert!(
                row.iter().all(|&v| (v - expected).abs() < 1e-5),
                "resident={resident}, expert={id}, expected={expected}, got={}",
                row[0]
            );
        }
    }
    Ok(())
}

#[test]
fn candidate_blocks_and_paged_reranking_match_cpu() -> Result<()> {
    fn top(mut ids: Vec<u32>, count: usize, score: impl Fn(u32) -> u32) -> Vec<u32> {
        ids.sort_by_key(|&i| std::cmp::Reverse(score(i)));
        ids.truncate(count);
        ids.sort_unstable();
        ids
    }

    let device = Device::new_metal(0)?;
    let d = device.as_metal_device()?.device();
    let queue = d.new_command_queue();
    let mut w = Work::new(d);
    w.iw = floats(d, &[1.; 32]);
    // Two independent queries against the same paged history. The last
    // block has the lowest source score. Poison any future positions.
    let query = |col| {
        let mut q = [0.; 4096];
        q[col] = 1.;
        floats(d, &q)
    };
    let table = (0..(MAX_CONTEXT / BLOCK_SIZE) as u32)
        .rev()
        .collect::<Vec<_>>();
    let pages = upload(d, bytemuck::cast_slice(&table));
    let mut data = vec![0.; MAX_CONTEXT * 128];
    for n in [
        16384u32,
        16385,
        16391,
        16392,
        65539,
        MAX_CONTEXT as u32,
        1025,
    ] {
        let last = (n - 1) / 8;
        let source = |i: u32| if i / 8 == last { 0 } else { 1 + i * 31 % 997 };
        let later = |i: u32| {
            if i == n - 1 {
                7
            } else if i % 43 == 0 {
                4
            } else {
                2
            }
        };
        for i in 0..n.next_multiple_of(8) {
            let slot = table[(i / 64) as usize] * 64 + i % 64;
            let row = &mut data[slot as usize * 128..];
            row[0] = source(i) as f32;
            row[1] = if i < n { later(i) as f32 } else { 1000. };
        }
        let index = floats(d, &data);
        let blocks = top((0..=last).collect(), 2048, |b| {
            if b == last {
                u32::MAX
            } else {
                (b * 8..b * 8 + 8).map(source).max().unwrap()
            }
        });
        w.iq = query(0);
        let p = Pass::new(d, &queue, &w.order);
        w.rank(&p, &index, &pages, 20, n as usize, 1)?;
        p.finish()?;
        assert_eq!(
            read::<u32>(&w.pick),
            top((0..n).collect(), 512, source),
            "global n={n}"
        );
        if n > 16384 {
            assert_eq!(read::<u32>(&w.candidates), blocks, "blocks n={n}");
        }
        let keys = blocks
            .iter()
            .flat_map(|&b| b * 8..n.min(b * 8 + 8))
            .collect();
        let expected = top(keys, 512, later);
        w.iq = query(1);
        for layer in [24, 28] {
            let p = Pass::new(d, &queue, &w.order);
            w.rank(&p, &index, &pages, layer, n as usize, 1)?;
            p.finish()?;
            assert_eq!(read::<u32>(&w.pick), expected, "layer={layer} n={n}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "Metal indexer benchmark"]
fn bench_candidate_indexer() -> Result<()> {
    let device = Device::new_metal(0)?;
    let d = device.as_metal_device()?.device();
    let queue = d.new_command_queue();
    let w = Work {
        iq: floats(d, &[1.; 4096]),
        iw: floats(d, &[1.; 32]),
        ..Work::new(d)
    };
    let table = (0..(MAX_CONTEXT / BLOCK_SIZE) as u32)
        .rev()
        .collect::<Vec<_>>();
    let pages = upload(d, bytemuck::cast_slice(&table));
    let data = (0..MAX_CONTEXT * 128)
        .map(|i| (i % 997) as f32)
        .collect::<Vec<_>>();
    let index = floats(d, &data);
    for n in [16384, 16385, 65536, MAX_CONTEXT] {
        for layer in [20, 24] {
            let run = || {
                let p = Pass::new(d, &queue, &w.order);
                for _ in 0..8 {
                    w.rank(&p, &index, &pages, layer, n, 1)?;
                }
                p.finish()
            };
            run()?;
            let mut times = Vec::new();
            for _ in 0..9 {
                let start = std::time::Instant::now();
                run()?;
                times.push(start.elapsed().as_secs_f64() * 1e6 / 8.);
            }
            times.sort_by(f64::total_cmp);
            println!("{n} keys layer {layer}: {:.1} us/index (median)", times[4]);
        }
    }
    Ok(())
}

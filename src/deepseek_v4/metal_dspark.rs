//! DSpark-3 shares the target embedding and vocabulary head. The three
//! histories contain target-derived keys only. Noise rows stay in scratch.
use super::*;

const WIDTH: usize = 5;
const MASK: u32 = 128799;

pub(super) fn original_key(i: usize, name: &str) -> String {
    let suffix = match name {
        "attn_sinks" => "attn.attn_sink",
        "attn_q_a" => "attn.wq_a.weight",
        "attn_q_a_norm" => "attn.q_norm.weight",
        "attn_q_b" => "attn.wq_b.weight",
        "attn_kv" => "attn.wkv.weight",
        "attn_kv_a_norm" => "attn.kv_norm.weight",
        "attn_output_a" => "attn.wo_a.weight",
        "attn_output_b" => "attn.wo_b.weight",
        "ffn_gate_inp" => "ffn.gate.weight",
        "ffn_gate_shexp" => "ffn.shared_experts.w1.weight",
        "ffn_up_shexp" => "ffn.shared_experts.w3.weight",
        "ffn_down_shexp" => "ffn.shared_experts.w2.weight",
        "attn_norm" => "attn_norm.weight",
        "ffn_norm" => "ffn_norm.weight",
        _ => name, // HC weights already have their checkpoint names.
    };
    format!("layers.{i}.{suffix}")
}

pub(super) struct DraftWeights {
    pub(super) layers: Vec<Layer>,
    projection: Dense,
    input_norm: Buffer,
    output_norm: Buffer,
    transition: Dense,
    markov: Dense,
    confidence: Buffer,
}

impl DraftWeights {
    pub(super) fn load(l: &mut Loader<'_>) -> Result<Self> {
        let gguf = l.w.gguf;
        let key = |g, h| if gguf { g } else { h };
        let layers = (0..3)
            .map(|i| l.layer(i).with_context(|| format!("DSpark layer {i}")))
            .collect::<Result<_>>()?;
        let transition = l.dense(
            key("markov_w1.weight", "layers.2.markov_head.embed.weight"),
            V,
            256,
        )?;
        let markov = l.dense(
            key("markov_w2.weight", "layers.2.markov_head.head.weight"),
            V,
            256,
        )?;
        for matrix in [&transition, &markov] {
            ensure!(
                matches!(matrix.0.kind, 0 | 1 | 8 | 30 | 100),
                "unsupported DSpark Markov dtype"
            );
        }
        Ok(Self {
            layers,
            transition,
            markov,
            projection: l.dense(key("fc.weight", "layers.0.main_proj.weight"), D, 3 * D)?,
            input_norm: l.vector(
                key("enc.output_norm.weight", "layers.0.main_norm.weight"),
                &[D],
            )?,
            output_norm: l.vector(key("output_norm.weight", "layers.2.norm.weight"), &[D])?,
            confidence: l.vector(
                key("conf_proj.weight", "layers.2.confidence_head.proj.weight"),
                &[1, D + 256],
            )?,
        })
    }
}

pub(super) struct Draft {
    weights: DraftWeights,
    taps: Buffer,
    history: [Buffer; 3],
    noise: Buffer,
    rows: [Work; WIDTH],
    logits: Buffer,
    confidence: Buffer,
}
impl Draft {
    pub(super) fn new(weights: DraftWeights, d: &metal::Device, tokens: usize) -> Self {
        let alloc = |n: usize| d.new_buffer((4 * n) as u64, SHARED);
        Self {
            weights,
            taps: alloc(3 * D),
            history: std::array::from_fn(|_| alloc(tokens * 512)),
            noise: alloc(WIDTH * 512),
            rows: std::array::from_fn(|_| Work::new(d)),
            logits: alloc(V),
            confidence: alloc(WIDTH),
        }
    }
    pub(super) fn tap(&self, p: &Pass<'_>, w: &Work, i: usize) -> Result<()> {
        p.run("tap", D / 256, 256, &[&w.h, &self.taps], &[i as u32])
    }
    pub(super) fn context(&self, p: &Pass<'_>, w: &Work, pos: u32, slot: u32) -> Result<()> {
        self.weights.projection.mv(p, &self.taps, &w.x)?;
        w.norm(p, &w.x, &self.weights.input_norm, D)?;
        for (l, history) in self.weights.layers.iter().zip(&self.history) {
            l.kv.mv(p, &w.x, &w.kv)?;
            w.norm(p, &w.kv, &l.kn, 512)?;
            p.run("rope", 2, 256, &[&w.kv, history], &[0, pos, 0, slot * 512])?;
        }
        Ok(())
    }

    fn propose(
        &self,
        decoder: &Decoder,
        base: u32,
        token: u32,
        pages: &[u32],
    ) -> Result<([u32; WIDTH], [f32; WIDTH])> {
        let d = decoder.dev.device();
        let pages = upload(d, bytemuck::cast_slice(pages));
        let mut chain = [0u32; WIDTH + 1];
        chain[0] = token;
        let ids = upload(d, bytemuck::cast_slice(&chain));
        let mut p = Pass::new(d, &decoder.queue, &decoder.work.order);
        let emb = &decoder.embedding;
        for (r, w) in self.rows.iter().enumerate() {
            let id = if r == 0 { token } else { MASK };
            p.run(
                "embed",
                D / 256,
                256,
                &[&emb.1, &w.h, &w.f],
                &[emb.0.kind as u32, id],
            )?;
        }
        for (layer, history) in self.weights.layers.iter().zip(&self.history) {
            // All five keys have to be ready before even the first query.
            for (r, w) in self.rows.iter().enumerate() {
                w.mix(&p, &layer.attn, &w.f, &w.a)?;
                layer.kv.mv(&p, &w.x, &w.kv)?;
                w.norm(&p, &w.kv, &layer.kn, 512)?;
                p.run(
                    "rope",
                    2,
                    256,
                    &[&w.kv, &self.noise],
                    &[0, base + r as u32, 0, r as u32 * 512],
                )?;
            }
            for (r, w) in self.rows.iter().enumerate() {
                let pos = base + r as u32;
                layer.qa.mv(&p, &w.x, &w.qr)?;
                w.norm(&p, &w.qr, &layer.qn, 1280)?;
                layer.qb.mv(&p, &w.qr, &w.q)?;
                p.run("rope", 128, 256, &[&w.q, &w.q], &[3, pos, 0, 0])?;
                p.run(
                    "attention",
                    64,
                    256,
                    &[
                        &w.q,
                        history,
                        &self.noise,
                        &pages,
                        &w.pick,
                        &layer.sink,
                        &w.out,
                    ],
                    &[pos, 0, 1, base],
                )?;
                layer.oa.grouped(&p, &w.out, &w.z, 0, 8)?;
                layer.ob.mv(&p, &w.z, &w.y)?;
                w.post(&p, 0)?;
                w.mix(&p, &layer.ffn, &w.a, &w.f)?;
                p = w.moe(p, layer, &decoder.queue, &decoder.staging)?;
            }
        }
        let ds = &self.weights;
        for (r, w) in self.rows.iter().enumerate() {
            // Confidence uses the unnormalized hidden row. The shared head
            // receives the normalized row, just as in ds41_draft.
            p.run("hidden", D / 256, 256, &[&w.h, &w.f, &w.y], &[])?;
            p.run(
                "norm",
                1,
                256,
                &[&w.y, &ds.output_norm, &w.f, &w.x],
                &[D as u32, 0],
            )?;
            decoder.head.mv(&p, &w.x, &self.logits)?;
            p.run(
                "markov",
                V,
                32,
                &[&ds.transition.1, &ds.markov.1, &ids, &self.logits],
                &[
                    ds.transition.0.kind as u32,
                    ds.markov.0.kind as u32,
                    r as u32,
                    V as u32,
                ],
            )?;
            p.run(
                "pick",
                1,
                256,
                &[
                    &self.logits,
                    &w.y,
                    &ds.confidence,
                    &ds.transition.1,
                    &ids,
                    &self.confidence,
                ],
                &[ds.transition.0.kind as u32, r as u32, V as u32, 0],
            )?;
        }
        p.finish()?;
        // Both shared buffers have fixed lengths, and the final command
        // has completed before the CPU reads the chain and confidences.
        let (tokens, scores) = unsafe {
            (
                ids.contents()
                    .cast::<u32>()
                    .add(1)
                    .cast::<[u32; WIDTH]>()
                    .read(),
                self.confidence.contents().cast::<[f32; WIDTH]>().read(),
            )
        };
        ensure!(
            tokens.iter().all(|&id| (id as usize) < V) && scores.iter().all(|s| s.is_finite()),
            "invalid Metal DSpark prediction"
        );
        Ok((tokens, scores))
    }
}

impl Decoder {
    pub fn wave_size(&self) -> usize {
        WIDTH + 1
    }

    pub fn propose(
        &mut self,
        position: usize,
        token: u32,
        pages: &[u32],
    ) -> Result<([u32; WIDTH], [f32; WIDTH])> {
        ensure!(
            self.max_context.saturating_sub(position) >= WIDTH && (token as usize) < V,
            "invalid DSpark position or token"
        );
        self.validate(position, pages)?;
        let draft = self.draft.as_ref().context("DSpark was not loaded")?;
        autoreleasepool(|| {
            draft.propose(
                self,
                position as u32,
                token,
                &pages[..=position / BLOCK_SIZE],
            )
        })
    }
}

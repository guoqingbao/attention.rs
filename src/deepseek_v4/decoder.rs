//! CUDA execution of the V4.1 Flash text backbone. Only validated weight
//! ranges, token IDs, Engram rows and logits cross the public API. All pointers
//! remain private and are owned by a stage for the lifetime of its graphs.
pub use super::common::*;
use anyhow::{bail, ensure, Context, Result};
use kernels::deepseek41::*;
use runtime::{check, Device};
use std::{ops::Range, sync::Arc};

#[path = "cpu_draft.rs"]
mod cpu_draft;
#[path = "cpu_experts.rs"]
mod cpu_experts;
#[path = "cpu_pool.rs"]
mod cpu_pool;

impl Plan {
    // Split the configured budget across the ranks owning Engram tables.
    pub fn engram_cache_bytes(&self) -> Result<usize> {
        let tables = ENGRAM_LAYERS
            .iter()
            .filter(|&i| self.local_layers.contains(i))
            .count();
        if self.parallelism != 1 || tables == 0 {
            return Ok(0);
        }
        self.engram_cache_mib
            .unwrap_or(500)
            .checked_mul(MIB)
            .context("Engram GPU cache size overflow")
            .map(|bytes| bytes / (ENGRAM_LAYERS.len() / tables))
    }

    // All rows in one prompt wave coexist with the preceding window.
    // Keep page-aligned storage for the largest wave this plan can issue.
    fn window_tokens(&self, draft: bool, budget: usize) -> usize {
        let limit = if budget < 60 * 1024 * MIB {
            1024
        } else if draft {
            4096
        } else {
            8192
        };
        self.prefill_rows
            .unwrap_or(limit)
            .clamp(1024, 8192)
            .next_multiple_of(BLOCK_SIZE)
            + 128
    }

    pub fn compact(&self, gguf: bool, draft: bool, budget: usize) -> bool {
        self.parallelism == 1
            && self.num_blocks * BLOCK_SIZE > self.window_tokens(draft, budget)
            && gguf
    }

    // Reserve a bounded rolling window and grow the long-range rows in
    // tiers. Keep enough headroom for expert residency on smaller cards.
    fn auto_limit(budget: usize) -> usize {
        let gib = budget / (1024 * MIB);
        match gib {
            0..=19 => 128 * 1024,
            20..=39 => 256 * 1024,
            40..=59 => 512 * 1024,
            _ => MAX_CONTEXT,
        }
    }

    // Fit whole pages per live request. With a fixed rolling window only
    // the shared keys grow. Explicit requests are checked, never shrunk.
    pub fn fit_context(&mut self, available: usize, ring: bool, draft: bool) -> Result<()> {
        let (a, b) = self.kv_bytes(ring, draft);
        if a + b <= available {
            return Ok(());
        }
        ensure!(
            self.auto_context,
            "requested KV needs {} MiB but only {} MiB available",
            (a + b) / MIB,
            available / MIB
        );
        let fixed = if ring {
            a + b - unsafe { ds41_ring_bytes(self.num_blocks, 0, self.layers) }
        } else {
            0
        };
        let page = (a + b - fixed) / self.num_blocks;
        let pages = available.saturating_sub(fixed) / page / self.parallelism;
        ensure!(pages > 0, "insufficient VRAM for one KV page per request");
        self.num_blocks = pages * self.parallelism;
        self.max_context = pages * BLOCK_SIZE;
        Ok(())
    }

    /// Target pool and separate DSpark window. The draft never needs older
    /// keys, but prefix reuse and parallel requests require page ownership.
    pub fn kv_bytes(&self, compact: bool, draft: bool) -> (usize, usize) {
        let tokens = self.num_blocks * BLOCK_SIZE;
        let (target, draft_tokens) = if compact {
            let budget = self.vram_mib.unwrap_or(usize::MAX).saturating_mul(MIB);
            let tokens = self.window_tokens(draft, budget);
            (
                unsafe { ds41_ring_bytes(self.num_blocks, tokens, self.layers) },
                tokens,
            )
        } else {
            (page_bytes(self.layers) * self.num_blocks, tokens)
        };
        (target, if draft { draft_tokens * 3 * 512 * 4 } else { 0 })
    }
}
#[test]
fn automatic_context_tiers_and_rank_scratch() {
    for (gib, kib) in [
        (12, 128),
        (19, 128),
        (20, 256),
        (39, 256),
        (40, 512),
        (59, 512),
        (60, 1024),
        (78, 1024),
    ] {
        let tokens = Plan::auto_limit(gib * 1024 * MIB);
        assert_eq!(tokens, kib * 1024);
        assert_eq!(
            unsafe { ds41_score_bytes(tokens) },
            if kib > 128 { 128 * MIB } else { 0 }
        );
    }
}

impl Weights {
    fn vector(&self, d: &mut Device, k: &str, dims: &[usize]) -> Result<Ptr> {
        let r = self.get(k, dims)?;
        match r.kind {
            0 => d.copy(r.bytes()),
            30 => d.unpack(r.bytes(), None, 30, 0, dims.iter().product(), true),
            _ => bail!("invalid vector {k}"),
        }
    }
    fn matrix(&self, d: &mut Device, k: &str, n: usize, c: usize) -> Result<Matrix> {
        let r = self.get(k, &[n, c])?;
        let kind = r.kind;
        if matches!(kind, 1 | 8 | 12 | 13 | 14) {
            return Ok(Matrix {
                data: d.copy(r.bytes())?,
                kind,
            });
        }
        ensure!(matches!(kind, 0 | 30 | 100), "unsupported dense tensor {k}");
        let scale = if kind == 100 {
            let sc = self.get(&k.replace(".weight", ".scale"), &[n / 32, c / 32])?;
            ensure!(sc.kind == 102);
            Some(sc.bytes())
        } else {
            None
        };
        Ok(Matrix {
            data: d.unpack(r.bytes(), scale, kind, c, n * c, false)?,
            kind: 1,
        })
    }
    fn embedding(&self, d: &mut Device) -> Result<Matrix> {
        self.matrix(
            d,
            if self.gguf {
                "token_embd.weight"
            } else {
                "embed.weight"
            },
            V,
            D,
        )
    }
    fn head(&self, d: &mut Device) -> Result<(Ptr, Matrix)> {
        let (norm, head) = if self.gguf {
            ("output_norm.weight", "output.weight")
        } else {
            ("norm.weight", "head.weight")
        };
        Ok((self.vector(d, norm, &[D])?, self.matrix(d, head, V, D)?))
    }
    fn layer(&self, d: &mut Device, i: usize, indexed: bool, draft: bool) -> Result<Layer> {
        let experts = if draft { 128 } else { E };
        let key = |gg: &str, hf: &str| {
            if self.gguf {
                format!("blk.{i}.{gg}.weight")
            } else {
                format!("layers.{i}.{hf}")
            }
        };
        let v = |d: &mut Device, g: &str, h: &str, dims: &[usize]| self.vector(d, &key(g, h), dims);
        let m = |d: &mut Device, g: &str, h: &str, n, c| {
            self.matrix(d, &key(g, &format!("{h}.weight")), n, c)
        };
        let mut l = Layer {
            af: v(d, "hc_attn_fn", "hc_attn_fn", &[24, 4 * D])?,
            ab: v(d, "hc_attn_base", "hc_attn_base", &[24])?,
            a_scale: v(d, "hc_attn_scale", "hc_attn_scale", &[3])?,
            ff: v(d, "hc_ffn_fn", "hc_ffn_fn", &[24, 4 * D])?,
            fb: v(d, "hc_ffn_base", "hc_ffn_base", &[24])?,
            f_scale: v(d, "hc_ffn_scale", "hc_ffn_scale", &[3])?,
            an: v(d, "attn_norm", "attn_norm.weight", &[D])?,
            ffn_norm: v(d, "ffn_norm", "ffn_norm.weight", &[D])?,
            qn: v(d, "attn_q_a_norm", "attn.q_norm.weight", &[1280])?,
            kn: v(d, "attn_kv_a_norm", "attn.kv_norm.weight", &[512])?,
            sink: v(d, "attn_sinks", "attn.attn_sink", &[64])?,
            bias: self.vector(
                d,
                &if self.gguf {
                    format!("blk.{i}.exp_probs_b.bias")
                } else {
                    format!("layers.{i}.ffn.gate.bias")
                },
                &[experts],
            )?,
            qa: m(d, "attn_q_a", "attn.wq_a", 1280, D)?,
            qb: m(d, "attn_q_b", "attn.wq_b", 32768, 1280)?,
            kv: m(d, "attn_kv", "attn.wkv", 512, D)?,
            oa: m(d, "attn_output_a", "attn.wo_a", 8192, 4096)?,
            ob: m(d, "attn_output_b", "attn.wo_b", D, 8192)?,
            router: m(d, "ffn_gate_inp", "ffn.gate", experts, D)?,
            sg: m(d, "ffn_gate_shexp", "ffn.shared_experts.w1", F, D)?,
            su: m(d, "ffn_up_shexp", "ffn.shared_experts.w3", F, D)?,
            sd: m(d, "ffn_down_shexp", "ffn.shared_experts.w2", D, F)?,
            ..Default::default()
        };
        if draft {
            return Ok(l);
        }
        if KV_SOURCES.contains(&i) {
            l.cn = v(
                d,
                "attn_compressor_norm",
                "attn.compressor.norm.weight",
                &[512],
            )?;
            l.ck = m(d, "attn_compressor_kv", "attn.compressor.wkv", 512, D)?;
            if i < 20 {
                l.cg = m(d, "attn_compressor_gate", "attn.compressor.wgate", 512, D)?;
            }
            if indexed {
                l.ik = m(d, "indexer.attn_k", "attn.indexer.wk", 128, 512)?;
                l.ikn = v(d, "indexer.k_norm", "attn.indexer.k_norm.weight", &[128])?;
            }
        }
        if indexed && index_source(i) {
            l.iq = m(d, "indexer.attn_q_b", "attn.indexer.wq_b", 4096, 1280)?;
            l.iw = m(d, "indexer.proj", "attn.indexer.weights_proj", 32, D)?;
        }
        if matches!(i, 1 | 14) {
            l.engram_kind = self
                .tensors
                .get(&format!("blk.{i}.engram_embd.weight"))
                .map_or(100, |r| r.kind);
            l.eg_kv = m(d, "engram_kv", "engram.wkv", 5 * D, 6144)?;
            l.eg_gate = if self.gguf {
                v(d, "engram_gate", "", &[4, D])?
            } else {
                let read = |q: &str| -> Result<Vec<f32>> {
                    let r = self.get(&format!("layers.{i}.engram.{q}_weight"), &[4, D])?;
                    ensure!(r.kind == 30);
                    Ok(r.bytes()
                        .chunks_exact(2)
                        .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
                        .collect())
                };
                let p: Vec<_> = read("q")?
                    .into_iter()
                    .zip(read("k")?)
                    .map(|(x, y)| x * y)
                    .collect();
                d.copy(bytemuck::cast_slice(&p))?
            };
        }
        Ok(l)
    }

    fn bank(&self, i: usize, j: usize) -> Result<&Raw> {
        let k = format!("blk.{i}.ffn_{}_exps.weight", ["gate", "up", "down"][j]);
        let (n, c) = if j == 2 { (D, F) } else { (F, D) };
        let r = self.get(&k, &[E, n, c])?;
        if let Some(ty) = extended_expert_dtype(r.kind) {
            ensure!(
                c % ty.block_size() == 0,
                "incomplete GGUF expert row in {k}"
            );
        } else {
            ensure!(
                matches!(r.kind, 8 | 10..=14 | 16..=23 | 29),
                "unsupported expert {k}"
            );
        }
        Ok(r)
    }
    fn slot_size(&self, i: usize) -> Result<usize> {
        if !self.gguf {
            return Ok(3 * D * F * 17 / 32);
        }
        Ok((0..3)
            .map(|j| self.bank(i, j).map(|r| r.bytes().len() / E))
            .collect::<Result<Vec<_>>>()?
            .iter()
            .sum())
    }
    fn experts(
        &self,
        d: &mut Device,
        l: &mut Layer,
        i: usize,
        slots: usize,
        resident: usize,
        mut storage: Option<Ptr>,
    ) -> Result<()> {
        ensure!((6..=E).contains(&slots));
        l.slots = slots as i32;
        l.resident = resident as i32;
        ensure!(resident == E || resident + 6 <= slots);
        for (j, m) in [&mut l.gate, &mut l.up, &mut l.down]
            .into_iter()
            .enumerate()
        {
            let gg = if self.gguf {
                Some(self.bank(i, j)?)
            } else {
                None
            };
            let stride = gg.map_or(D * F * 17 / 32, |r| r.bytes().len() / E);
            l.bytes[j] = stride as u64;
            m.kind = gg.map_or(101, |r| r.kind);
            m.data = if let Some(ptr) = storage {
                storage = Some(unsafe { ptr.add(slots * stride) });
                ptr
            } else {
                d.alloc(slots * stride, false)?
            };
            if slots < E {
                if let Some(raw) = gg {
                    let range = raw.range.start + resident * stride..raw.range.end;
                    if let Some(mapped) = d.register(&raw.data, range)? {
                        l.host[j] = mapped;
                        runtime::upload(m.data, &raw.bytes()[..slots * stride])?;
                        continue;
                    }
                }
                l.host[j] = d.alloc((E - resident) * stride, true)?;
            }
            let copy = |offset: usize, src: &[u8]| -> Result<()> {
                ensure!(offset + src.len() <= E * stride);
                // Seed all available device slots. Only the replaceable suffix
                // and the currently uncached experts need backing storage.
                if offset < slots * stride {
                    let len = src.len().min(slots * stride - offset);
                    runtime::upload(unsafe { m.data.add(offset) }, &src[..len])?;
                }
                let first = offset.max(resident * stride);
                if first < offset + src.len() {
                    let part = &src[first - offset..];
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            part.as_ptr(),
                            l.host[j].add(first - resident * stride),
                            part.len(),
                        );
                    }
                }
                Ok(())
            };
            if let Some(r) = gg {
                copy(0, r.bytes())?;
            } else {
                for e in 0..E {
                    let (w, sc) = self.original_expert(i, j, e)?;
                    copy(e * stride, w.bytes())?;
                    copy(e * stride + w.range.len(), sc.bytes())?;
                }
            }
        }
        if slots < E {
            check(unsafe { ds41_seed(d.w, i as i32, slots as i32) })?;
        }
        Ok(())
    }
}

// The file-backed mode holds only mappings until routing has chosen an expert.
// A bank is contiguous in GGUF, or split into codes and E8M0 scales in HF.
struct Bank {
    stride: usize,
    dst: Ptr,
    source: Source,
}
enum Source {
    Packed(Raw),
    Scaled(Vec<(Raw, Raw)>),
}
impl Source {
    fn read(&self, e: usize, dst: &mut [u8]) {
        match self {
            Source::Packed(r) => {
                let n = dst.len();
                dst.copy_from_slice(&r.bytes()[e * n..(e + 1) * n]);
            }
            Source::Scaled(rows) => {
                let (w, sc) = &rows[e];
                let (a, b) = dst.split_at_mut(w.bytes().len());
                a.copy_from_slice(w.bytes());
                b.copy_from_slice(sc.bytes());
            }
        }
    }
}
struct Demand {
    banks: Vec<Bank>,
    graphs: Vec<usize>,
    slots: usize,
}
impl Demand {
    fn load(w: &Weights, d: &mut Device, i: usize, l: &mut Layer, slots: usize) -> Result<Self> {
        let mut banks = Vec::new();
        // ds41_init leaves both slot maps empty. No bank is seeded or pinned.
        l.slots = slots as i32;
        for (j, m) in [&mut l.gate, &mut l.up, &mut l.down]
            .into_iter()
            .enumerate()
        {
            let (source, stride, kind) = if w.gguf {
                let r = w.bank(i, j)?;
                (Source::Packed(r.clone()), r.range.len() / E, r.kind)
            } else {
                let mut rows = Vec::with_capacity(E);
                for e in 0..E {
                    let (codes, scales) = w.original_expert(i, j, e)?;
                    rows.push((codes.clone(), scales.clone()));
                }
                (Source::Scaled(rows), D * F * 17 / 32, 101)
            };
            m.kind = kind;
            m.data = d.alloc(slots * stride, false)?;
            banks.push(Bank {
                stride,
                dst: m.data,
                source,
            });
        }
        let graph = d.capture(|s, work| unsafe { ds41_apply_experts(s, work, l) })?;
        Ok(Self {
            banks,
            slots,
            graphs: vec![graph],
        })
    }
    fn run(
        &self,
        d: &Device,
        layer: usize,
        lane: usize,
        scratch: &mut Vec<u8>,
        eager: Option<&Layer>,
    ) -> Result<()> {
        use rayon::prelude::*;
        let mut info = [0u32; 13];
        check(unsafe { ds41_misses(d.stream, d.w, layer as i32, info.as_mut_ptr()) })?;
        d.sync()?;
        let n = info[12] as usize;
        ensure!(n <= 6);
        let stride: usize = self.banks.iter().map(|b| b.stride).sum();
        // This buffer can span 108 MiB. Keep it at the high-water mark to
        // avoid clearing the same memory after layers with fewer misses.
        if scratch.len() < n * stride {
            scratch.resize(n * stride, 0);
        }
        let mut offset = 0;
        for b in &self.banks {
            let raw = &b.source;
            let bytes = &mut scratch[offset..offset + n * b.stride];
            bytes
                .par_chunks_mut(b.stride)
                .zip(&info[..n])
                .for_each(|(dst, &e)| raw.read(e as usize, dst));
            offset += bytes.len();
        }
        offset = 0;
        for b in &self.banks {
            for &slot in &info[6..6 + n] {
                ensure!((slot as usize) < self.slots);
                let dst = unsafe { b.dst.add(slot as usize * b.stride) };
                runtime::upload_on(d, dst, &scratch[offset..offset + b.stride])?;
                offset += b.stride;
            }
        }
        if let Some(weights) = eager {
            unsafe { ds41_apply_experts(d.stream, d.w, weights) };
            Ok(())
        } else {
            d.launch(self.graphs[lane])
        }
    }
}

// Only routed draft experts may be offloaded. Store three context keys per
// physical token, so prefix hits can resume directly on a different stream.
struct Draft {
    layers: Vec<Layer>,
    projection: Matrix,
    norm: Ptr,
    history: Ptr,
    block: Ptr,
    graph: usize,
    cpu: Option<cpu_draft::Host>,
}
impl Weights {
    fn draft_layer(&self, d: &mut Device, i: usize, slots: usize) -> Result<Layer> {
        let mut layer = self.layer(d, i, false, true)?;
        ensure!(
            layer.router.kind == 1,
            "expected a BF16 or F16 DSpark router"
        );
        ensure!(slots == 0 || (15..=128).contains(&slots));
        layer.slots = slots as i32;
        for (j, mat) in [&mut layer.gate, &mut layer.up, &mut layer.down]
            .into_iter()
            .enumerate()
        {
            let stride = D * F * 17 / 32;
            mat.kind = 101;
            if slots > 0 {
                mat.data = d.alloc(slots * stride, false)?;
            }
            layer.bytes[j] = stride as u64;
            let offload = slots < 128;
            if offload {
                layer.host[j] = d.alloc(128 * stride, true)?;
            }
            let write = |offset: usize, src: &[u8]| -> Result<()> {
                ensure!(offset + src.len() <= 128 * stride);
                if offload {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.as_ptr(),
                            layer.host[j].add(offset),
                            src.len(),
                        )
                    };
                    Ok(())
                } else {
                    runtime::upload(unsafe { mat.data.add(offset) }, src)
                }
            };
            if self.gguf {
                let key = format!("blk.{i}.ffn_{}_exps.weight", ["gate", "up", "down"][j]);
                let (n, c) = if j == 2 { (D, F) } else { (F, D) };
                let packed = self.get(&key, &[128, n, c])?;
                ensure!(packed.kind == 39, "DSpark requires MXFP4 routed experts");
                let mut buf = vec![0u8; stride];
                // Undo GGML's split-half nibble order once, at load time.
                for (e, expert) in packed.bytes().chunks_exact(stride).enumerate() {
                    let (codes, scales) = buf.split_at_mut(D * F / 2);
                    for (k, raw) in expert.chunks_exact(17).enumerate() {
                        scales[k] = raw[0];
                        for q in 0..8 {
                            let a = raw[1 + 2 * q];
                            let b = raw[2 + 2 * q];
                            codes[k * 16 + q] = (a & 15) | (b << 4);
                            codes[k * 16 + q + 8] = (a >> 4) | (b & 240);
                        }
                    }
                    write(e * stride, &buf)?;
                }
            } else {
                for e in 0..128 {
                    let (codes, scales) = self.original_expert(i, j, e)?;
                    write(e * stride, codes.bytes())?;
                    write(e * stride + D * F / 2, scales.bytes())?;
                }
            }
            if slots == 0 {
                use rayon::prelude::*;
                let bank = unsafe { std::slice::from_raw_parts_mut(layer.host[j], 128 * stride) };
                bank.par_chunks_mut(stride)
                    .for_each(|v| cpu_draft::tile(v, if j == 2 { F } else { D }));
            }
        }
        Ok(layer)
    }
}
impl Draft {
    fn load(
        w: &Weights,
        d: &mut Device,
        history_bytes: usize,
        embedding: Matrix,
        head: Matrix,
        slots: usize,
        threads: usize,
    ) -> Result<Self> {
        let start = d.device_bytes;
        let key = |g, h| if w.gguf { g } else { h };
        let layers = (0..3)
            .map(|i| w.draft_layer(d, i, slots))
            .collect::<Result<Vec<_>>>()?;
        let projection = w.matrix(d, key("fc.weight", "layers.0.main_proj.weight"), D, 3 * D)?;
        let norm = w.vector(
            d,
            key("enc.output_norm.weight", "layers.0.main_norm.weight"),
            &[D],
        )?;
        let output = w.vector(d, key("output_norm.weight", "layers.2.norm.weight"), &[D])?;
        let conf = w.vector(
            d,
            key("conf_proj.weight", "layers.2.confidence_head.proj.weight"),
            &[1, D + 256],
        )?;
        let transition = w.matrix(
            d,
            key("markov_w1.weight", "layers.2.markov_head.embed.weight"),
            V,
            256,
        )?;
        let markov = w.matrix(
            d,
            key("markov_w2.weight", "layers.2.markov_head.head.weight"),
            V,
            256,
        )?;
        ensure!(
            transition.kind == 1 && markov.kind == 1,
            "expected BF16 or F16 Markov matrices"
        );
        let history = d.alloc(history_bytes, false)?;
        let block = d.alloc_owner(5, layers.len())?;
        if slots > 0 && slots < 128 {
            // Only the first work item owns the drafter's cache metadata.
            check(unsafe { ds41_init(block, layers.len() as i32) })?;
            eprintln!("DSpark-3 offload, {slots}/128 GPU slots per layer");
        }
        let cpu = if threads > 0 {
            Some(cpu_draft::Host::new(d, &layers, threads)?)
        } else {
            None
        };
        let mut status = 0;
        let graph = d.capture(|s, _| unsafe {
            status = ds41_draft(
                s,
                block,
                history,
                layers.as_ptr(),
                embedding,
                head,
                output,
                transition.data,
                markov.data,
                conf,
                cpu.as_ref().map_or(std::ptr::null(), |v| &v.args),
            );
        })?;
        check(status)?;
        eprintln!(
            "DSpark-3 enabled, {} MiB including draft KV",
            (d.device_bytes - start) / MIB
        );
        Ok(Self {
            layers,
            projection,
            norm,
            history,
            block,
            graph,
            cpu,
        })
    }
}
const WAVE: usize = 6;
// Full prompt tiles share a layer launch and weight reads. Tail positions
// and independent sequences still use the same eager kernel entry points.
const TILE: usize = 64;
#[derive(Debug, PartialEq, Eq)]
enum TileAction {
    Full,
    Window,
    Done,
}

// The last layer retains a window for decode. Each preceding layer must
// supply a further 127 positions for the next layer's first query. Round
// to two tiles so even an unaligned query end has complete inputs.
fn suffix_action(layers: usize, layer: usize, following: usize) -> TileAction {
    let keep = (layers - layer) * 128;
    if following < keep {
        TileAction::Full
    } else if following < keep + 128 {
        TileAction::Window
    } else {
        TileAction::Done
    }
}

#[test]
fn suffix_windows_cover_every_read() {
    // Vary both the number of whole tiles and all possible short tails.
    // For each layer track the first initialized KV and residual.
    for len in (1..=2800).chain([4096, 8192, 15872, 16384, 65537, MAX_CONTEXT]) {
        let mut previous_start = 0;
        let layers = 44;
        for layer in LAST_COMPRESSOR + 1..layers {
            let mut window_start = len;
            let mut full_start = len;
            for start in (0..len).step_by(TILE) {
                let action = if start + TILE > len {
                    TileAction::Full
                } else {
                    suffix_action(layers, layer, len - start - TILE)
                };
                if action != TileAction::Done {
                    window_start = window_start.min(start);
                }
                if action == TileAction::Full {
                    full_start = start;
                    break;
                }
            }
            assert!(window_start >= previous_start);
            assert!(window_start <= full_start.saturating_sub(127));
            assert!(full_start <= len.saturating_sub(128));
            previous_start = full_start;
        }
    }
}

struct PromptBlas(Ptr);
impl Drop for PromptBlas {
    fn drop(&mut self) {
        unsafe { ds41_blas_free(self.0) }
    }
}

// The arena is used only by a single uncached GGUF sequence, never
// concurrently with decode, drafting, or another stream.
const PROMPT_SLOTS: usize = 48;

#[derive(Default)]
struct PromptCopies(HostBranch);
impl Drop for PromptCopies {
    fn drop(&mut self) {
        unsafe { ds41_branch_free(&mut self.0) }
    }
}
struct Tiles {
    borrowed: Option<Vec<Layer>>,
    copies: Option<PromptCopies>,
    overwritten: usize,
    work: Vec<Ptr>,
    wide: Option<(Ptr, PromptBlas)>,
}
// Both callers own a contiguous Work array. Keep the per-row path for a
// mixed verification wave or a caller supplying independent page tables.
fn upload_inputs(d: &Device, work: &[Ptr], rows: &[Token<'_>]) -> Result<()> {
    let first = &rows[0];
    if rows.len() > 1
        && rows
            .iter()
            .enumerate()
            .all(|(i, t)| t.position == first.position + i && std::ptr::eq(t.pages, first.pages))
    {
        let ids: Vec<_> = rows.iter().map(|r| r.id).collect();
        return check(unsafe {
            ds41_inputs(
                d.stream,
                work[0],
                first.position as i32,
                ids.len() as i32,
                ids.as_ptr(),
                first.pages.as_ptr(),
            )
        });
    }
    for (&w, t) in work.iter().zip(rows) {
        check(unsafe {
            ds41_input(
                d.stream,
                w,
                t.position as i32,
                t.id as i32,
                t.pages.as_ptr(),
            )
        })?;
    }
    Ok(())
}

// Batched workspaces are contiguous. Each boundary after the final
// compressor also transports the packed KV/index row and 2048 candidate
// block IDs verbatim. Keep in sync with SharedBytes in deepseek41.cu.
fn state_width(boundary: usize) -> usize {
    STATE
        + if boundary > LAST_COMPRESSOR {
            368 / size_of::<f32>() + 2048
        } else {
            0
        }
}

fn exchange_states(
    d: &Device,
    work: &[Ptr],
    data: *mut f32,
    send: bool,
    boundary: usize,
) -> Result<()> {
    check(unsafe {
        ds41_exchange(
            d.stream,
            work[0],
            data,
            send,
            work.len() as i32,
            boundary > LAST_COMPRESSOR,
        )
    })
}

impl Tiles {
    fn new(
        d: &mut Device,
        pool: Ptr,
        width: usize,
        ring: usize,
        arena: Option<(Ptr, usize)>,
        layers: &[Layer],
    ) -> Result<Self> {
        let bytes = unsafe { ds41_work_size() };
        let scratch_bytes = unsafe { ds41_prompt_bytes() };
        // Overlay mode uses the first prompt row as a temporary cache owner.
        let arena = arena
            .map(|(base, capacity)| {
                let prefix = unsafe { ds41_cache_bytes(d.layers) };
                ensure!(capacity >= prefix);
                Ok::<_, anyhow::Error>((unsafe { base.add(prefix) }, capacity - prefix))
            })
            .transpose()?;
        let buf = match arena {
            Some((ptr, capacity)) => {
                ensure!(width * bytes + scratch_bytes <= capacity);
                ptr
            }
            None => d.alloc(width * bytes, false)?,
        };
        let mut work = Vec::new();
        for r in 0..width {
            let w = unsafe { buf.add(r * bytes) };
            if arena.is_none() {
                check(unsafe { ds41_bind(w, pool, 0, ring, d.long_scores, d.layers) })?;
            }
            work.push(w);
        }
        let mut borrowed = None;
        let mut overwritten = 0;
        let wide = if width > TILE {
            let scratch = if let Some((base, capacity)) = arena {
                let mut prompt = layers.to_vec();
                let mut used = 0;
                for l in &mut prompt {
                    let mut offset = width * bytes + scratch_bytes;
                    ensure!(l.resident == 0);
                    l.slots = PROMPT_SLOTS as i32;
                    for (bank, stride) in [&mut l.gate, &mut l.up, &mut l.down]
                        .into_iter()
                        .zip(l.bytes)
                    {
                        let end = offset + PROMPT_SLOTS * stride as usize;
                        ensure!(end <= capacity && offset % 16 == 0);
                        bank.data = unsafe { base.add(offset) };
                        offset = end;
                    }
                    used = used.max(offset);
                }
                // The arena packs whole layers in order, gate first. Only
                // its prefix is borrowed. Later layers keep valid weights.
                let limit = base as usize + used;
                overwritten = layers.partition_point(|l| (l.gate.data as usize) < limit);
                borrowed = Some(prompt);
                unsafe { base.add(width * bytes) }
            } else {
                d.alloc(scratch_bytes, false)?
            };
            let mut handle = std::ptr::null_mut();
            check(unsafe { ds41_blas_new(d.stream, &mut handle) })?;
            Some((scratch, PromptBlas(handle)))
        } else {
            None
        };
        let copies = if borrowed.is_some() {
            let mut stream = PromptCopies::default();
            check(unsafe { ds41_branch_init(&mut stream.0) })?;
            Some(stream)
        } else {
            None
        };
        Ok(Self {
            copies,
            work,
            wide,
            borrowed,
            overwritten,
        })
    }

    // Eager prefill only. The caller provides adjacent rows of one sequence.
    fn run(
        &self,
        stage: &Stage,
        rows: &[Token<'_>],
        input: Option<*mut f32>,
        dst: *mut f32,
        mut lookup: impl FnMut(usize, usize) -> Result<EngramRows>,
    ) -> Result<()> {
        let d = &stage.lanes[0].dev;
        d.select()?;
        let n = rows.len();
        ensure!(n > 0 && n <= self.work.len() && (n <= TILE || n % TILE == 0));
        let buf = self.work[0];
        let owner = if self.borrowed.is_some() {
            check(unsafe {
                ds41_prompt_cache_range(
                    d.stream,
                    buf,
                    d.w,
                    n as i32,
                    self.overwritten as i32,
                    d.layers as i32,
                )
            })?;
            buf
        } else {
            d.w
        };
        upload_inputs(d, &self.work, rows)?;
        if let Some(src) = input {
            exchange_states(d, &self.work[..n], src, false, stage.start)?;
        } else {
            unsafe { ds41_embed(d.stream, buf, stage.emb.unwrap(), n as i32) };
        }
        let max_length = rows.iter().map(|t| t.position + 1).max().unwrap();
        let following = rows[n - 1].uncached_following;
        // The draft attends to the last 128 committed tokens and its
        // noise block. Reusable prefixes set uncached_following to zero
        // for every row, preserving all possible continuation points.
        let draft_start = rows.partition_point(|t| t.uncached_following >= 128);
        for (i, layer) in self
            .borrowed
            .as_deref()
            .unwrap_or(&stage.layers)
            .iter()
            .enumerate()
        {
            let i = i + stage.start;
            if matches!(i, 1 | 14) {
                d.transfer_tile(&self.work[..n], |r| lookup(r, usize::from(i == 14)))?;
            }
            let mut first = 0;
            if i > LAST_COMPRESSOR && n >= TILE && rows[0].uncached_following > 0 {
                while first < n {
                    match suffix_action(d.layers, i, following + n - first - TILE) {
                        TileAction::Full => break,
                        TileAction::Window => {
                            let (scratch, blas) = self
                                .wide
                                .as_ref()
                                .map(|(p, h)| (*p, h.0))
                                .unwrap_or((std::ptr::null_mut(), std::ptr::null_mut()));
                            check(unsafe {
                                ds41_window_only(
                                    d.stream,
                                    self.work[first],
                                    layer,
                                    i as i32,
                                    TILE as i32,
                                    scratch,
                                    blas,
                                )
                            })?;
                        }
                        TileAction::Done => {}
                    }
                    first += TILE;
                }
                if first == n {
                    break;
                }
            }
            let buf = self.work[first];
            let active = n - first;
            if stage.draft.is_some() && i >= d.layers - DSPARK_TAPS {
                debug_assert!(draft_start >= first);
                for &w in &self.work[draft_start..n] {
                    unsafe { ds41_tap(d.stream, w, (i + DSPARK_TAPS - d.layers) as i32) };
                }
            }
            if n > TILE {
                let (scratch, handle) = self.wide.as_ref().context("missing prompt scratch")?;
                check(unsafe {
                    ds41_prompt_layer(
                        d.stream,
                        buf,
                        layer,
                        i as i32,
                        stage.indexed,
                        owner,
                        active as i32,
                        max_length as i32,
                        *scratch,
                        handle.0,
                        self.copies.as_ref().map_or(std::ptr::null(), |x| &x.0),
                    )
                })?;
            } else {
                unsafe {
                    ds41_layers(
                        d.stream,
                        buf,
                        layer,
                        i as i32,
                        stage.indexed,
                        owner,
                        active as i32,
                    )
                };
            }
        }
        let Some((norm, head)) = stage.head else {
            exchange_states(
                d,
                &self.work[..n],
                dst,
                true,
                stage.start + stage.layers.len(),
            )?;
            return d.sync();
        };
        if let Some(ds) = stage.draft.as_ref().filter(|_| draft_start < n) {
            unsafe {
                ds41_context(
                    d.stream,
                    self.work[draft_start],
                    ds.layers.as_ptr(),
                    ds.projection,
                    ds.norm,
                    ds.history,
                    (n - draft_start) as i32,
                )
            };
        }
        for (&w, t) in self.work.iter().zip(rows) {
            if let Some(out) = t.output {
                unsafe {
                    ds41_head(d.stream, w, norm, head);
                    check(ds41_output(d.stream, w, dst.add(out * V)))?;
                }
            }
        }
        if self.borrowed.is_some() {
            check(unsafe { ds41_prompt_cache_range(d.stream, buf, d.w, 0, 0, d.layers as i32) })?;
        }
        d.sync()
    }
}

// Verification is a decode operation. All candidate positions share one
// cache transaction per layer, and each dense projection reads a panel of
// input rows. Ordinary prompt execution never enters these graphs.
struct Verification {
    start: usize,
    end: usize,
    work: Vec<Ptr>,
    graphs: Vec<Vec<(usize, usize)>>,
}
impl Verification {
    fn capture(
        d: &mut Device,
        layers: &[Layer],
        work: &[Ptr],
        indexed: bool,
        start: usize,
        emb: Option<Matrix>,
        head: Option<(Ptr, Matrix)>,
        draft: Option<&Draft>,
        cpu: Option<&cpu_experts::Host>,
    ) -> Result<Self> {
        let end = start + layers.len();
        let buf = work[0];
        let mut graphs = Vec::new();
        for n in 2..=WAVE {
            let mut parts = Vec::new();
            for (lo, hi) in [(0, 1), (1, 14), (14, end)] {
                let lo = lo.max(start);
                let hi = hi.min(start + layers.len());
                if lo >= hi {
                    continue;
                }
                let mut status = 0;
                let g = d.capture(|s, owner| unsafe {
                    if lo == 0 {
                        ds41_embed(s, buf, emb.unwrap(), n as i32);
                    }
                    for i in lo..hi {
                        if draft.is_some() && i >= end - DSPARK_TAPS {
                            for &w in &work[..n] {
                                ds41_tap(s, w, (i + DSPARK_TAPS - end) as i32);
                            }
                        }
                        if let Some(host) = cpu {
                            status = host.launch(s, buf, &layers[i - start], i, indexed, owner, n);
                            if status != 0 {
                                return;
                            }
                        } else {
                            ds41_layers(
                                s,
                                buf,
                                &layers[i - start],
                                i as i32,
                                indexed,
                                owner,
                                n as i32,
                            );
                        }
                    }
                    if hi == end && draft.is_some() {
                        let draft = draft.unwrap();
                        let head = head.unwrap();
                        ds41_context(
                            s,
                            buf,
                            draft.layers.as_ptr(),
                            draft.projection,
                            draft.norm,
                            draft.history,
                            n as i32,
                        );
                        ds41_heads(s, buf, head.0, head.1, n as i32);
                    }
                })?;
                check(status)?;
                parts.push((lo, g));
            }
            graphs.push(parts);
        }
        Ok(Self {
            start,
            end,
            work: work[..WAVE].to_vec(),
            graphs,
        })
    }
    fn run(
        &self,
        d: &Device,
        placement: Option<&mut Placement>,
        input: Option<*mut f32>,
        last: bool,
        rows: &[Token<'_>],
        dst: *mut f32,
        mut lookup: impl FnMut(usize, usize) -> Result<EngramRows>,
    ) -> Result<()> {
        let workspace = |r: usize| self.work[r];
        upload_inputs(d, &self.work, rows)?;
        if let Some(src) = input {
            exchange_states(d, &self.work[..rows.len()], src, false, self.start)?;
        }
        for &(lo, g) in &self.graphs[rows.len() - 2] {
            if matches!(lo, 1 | 14) {
                for r in 0..rows.len() {
                    let data = lookup(r, usize::from(lo == 14))?;
                    d.transfer_rows(workspace(r), data)?;
                }
            }
            d.launch(g)?;
        }
        if !last {
            exchange_states(d, &self.work[..rows.len()], dst, true, self.end)?;
            return d.sync();
        }
        for (r, t) in rows.iter().enumerate() {
            if let Some(out) = t.output {
                check(unsafe { ds41_output(d.stream, workspace(r), dst.add(out * V)) })?;
            }
        }
        if let Some(policy) = placement {
            policy.enqueue(d)?;
            d.sync()?;
            policy.observe();
            Ok(())
        } else {
            d.sync()
        }
    }
}

// Re-evaluate after each eight decode launches. Use separate thresholds
// so a few cold experts cannot switch the graph on every step.
struct Placement {
    sample: Ptr,
    last: Option<[u64; 2]>,
    ticks: usize,
    hybrid: bool,
}
impl Placement {
    fn choose(hybrid: bool, routes: u64, misses: u64) -> bool {
        if routes == 0 {
            return hybrid;
        }
        if hybrid {
            misses * 100 >= routes
        } else {
            misses * 100 >= 4 * routes
        }
    }
    fn enqueue(&self, d: &Device) -> Result<()> {
        if self.ticks == 0 {
            check(unsafe { ds41_route_sample(d.stream, d.w, self.sample, d.layers as i32) })?;
        }
        Ok(())
    }
    // Only called after the stream with the sample has completed.
    fn observe(&mut self) {
        if self.ticks == 0 {
            let current = unsafe { self.sample.cast::<[u64; 2]>().read() };
            if let Some([r, m]) = self.last.replace(current) {
                let routes = current[0].saturating_sub(r);
                let misses = current[1].saturating_sub(m);
                let next = Self::choose(self.hybrid, routes, misses);
                if self.hybrid != next {
                    eprintln!(
                        "Expert placement changed to {} ({misses}/{routes} misses)",
                        if next { "hybrid" } else { "GPU" }
                    );
                }
                self.hybrid = next;
            }
        }
        self.ticks = (self.ticks + 1) % 8;
    }
}

#[cfg(test)]
mod placement_tests {
    use super::Placement;
    #[test]
    fn hysteresis() {
        assert!(Placement::choose(false, 100, 6));
        assert!(Placement::choose(true, 100, 2));
        assert!(!Placement::choose(true, 1000, 4));
        assert!(!Placement::choose(false, 100, 2));
        assert!(Placement::choose(true, 0, 0));
    }
}

struct Lane {
    dev: Device,
    graphs: Vec<(usize, usize)>,
    gpu_graphs: Vec<(usize, usize)>,
    head: Option<usize>,
    scratch: Vec<u8>,
}
// The last 128 positions are enough for a continuation, including
// compressor pairs and the draft window. Archived pages are indexed by
// the scheduler's physical block ID, just like the long keys on device.
// Pageable anonymous storage commits RAM only for completed pages.
struct Windows {
    target_bytes: usize,
    ring_pages: usize,
    host: memmap2::MmapMut,
    pool: Ptr,
    draft: Option<Ptr>,
    valid: Vec<bool>,
}
impl Windows {
    fn stride(&self) -> usize {
        self.target_bytes
            + if self.draft.is_some() {
                BLOCK_SIZE * 3 * 512 * 4
            } else {
                0
            }
    }
    fn transfer(&mut self, logical: usize, page: usize, restore: bool) -> Result<()> {
        ensure!(
            page < self.valid.len() && (!restore || self.valid[page]),
            "missing window for KV block {page}"
        );
        let stride = self.stride();
        let slot = logical % self.ring_pages;
        let base = &mut self.host[page * stride..(page + 1) * stride];
        let (target, draft) = base.split_at_mut(self.target_bytes);
        runtime::page_copy(self.pool, slot, target, restore)?;
        if let Some(pool) = self.draft {
            runtime::page_copy(pool, slot, draft, restore)?;
        }
        self.valid[page] = true;
        Ok(())
    }
}
struct Stage {
    windows: Option<Windows>,
    start: usize,
    kv_bytes: usize,
    layers: Vec<Layer>,
    indexed: bool,
    emb: Option<Matrix>,
    head: Option<(Ptr, Matrix)>,
    tiles: Option<Tiles>,
    // Lane zero owns the common weight and history allocations.
    lanes: Vec<Lane>,
    draft: Option<Draft>,
    verification: Option<Verification>,
    gpu_verification: Option<Verification>,
    placement: Option<Placement>,
    cpu_experts: Option<cpu_experts::Host>,
    demand: Vec<Demand>,
    strides: Vec<(usize, usize)>,
}
impl Stage {
    fn load(
        w: &Weights,
        o: &mut Plan,
        id: i32,
        start: usize,
        end: usize,
        mut progress: impl FnMut(usize),
    ) -> Result<Self> {
        ensure!(
            unsafe { ds41_layer_size() } == std::mem::size_of::<Layer>(),
            "DeepSeek CUDA layer layout mismatch, rebuild the kernels crate"
        );
        let mut dev = Device::new(id, o.layers)?;
        let indexed = o.max_context > 512;
        let device_budget = o
            .vram_mib
            .unwrap_or(usize::MAX)
            .saturating_mul(MIB)
            .min(dev.device_bytes + dev.free()?.saturating_sub(1536 * MIB));
        if o.auto_context && o.compact(w.gguf, w.draft.is_some(), device_budget) {
            o.max_context = o.max_context.min(Plan::auto_limit(device_budget));
            o.num_blocks = o.max_context.div_ceil(BLOCK_SIZE);
        }
        let ring = o.compact(w.gguf, w.draft.is_some(), device_budget);
        let ring_tokens = if ring {
            // Retain the resolved budget during page fitting, even when
            // the caller supplied no explicit VRAM cap.
            o.vram_mib = Some(device_budget / MIB);
            o.window_tokens(w.draft.is_some(), device_budget)
        } else {
            0
        };
        // DSpark on the final stage needs its own embedding for proposals.
        // Charge it before fitting KV and never re-embed incoming states.
        let embedding = if start != 0 && w.draft.is_none() {
            None
        } else if ring
            && device_budget < 32 * 1024 * MIB
            && matches!(
                w.get("token_embd.weight", &[V, D])?.kind,
                1 | 8 | 12 | 13 | 14
            )
        {
            // Read only the selected rows from mapped RAM, freeing the
            // entire packed vocabulary table for more expert slots.
            let raw = w.get("token_embd.weight", &[V, D])?;
            let bytes = raw.bytes();
            let data = dev.alloc(bytes.len(), true)?;
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) };
            Some(Matrix {
                data,
                kind: raw.kind,
            })
        } else {
            Some(w.embedding(&mut dev)?)
        };
        let emb = embedding.filter(|_| start == 0);
        let head = if end == o.layers {
            Some(w.head(&mut dev)?)
        } else {
            None
        };
        let mut layers = Vec::new();
        let mut strides = Vec::new();
        for i in start..end {
            layers.push(w.layer(&mut dev, i, indexed, false)?);
            strides.push((i, w.slot_size(i)?));
        }
        let can_tile = w.gguf && o.parallelism == 1 && !o.demand_experts;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let auto =
            can_tile && start == 0 && end == o.layers && cpu_draft::supported() && threads >= 32;
        let bytes: usize = strides.iter().map(|x| x.1).sum();
        // Charge the cache before sizing KV, the drafter and expert slots.
        let hot = o.engram_cache_bytes()?;
        ensure!(
            hot <= device_budget.saturating_sub(dev.device_bytes),
            "CUDA {id} has insufficient model VRAM for the {} MiB Engram GPU cache",
            hot / MIB
        );
        dev.enable_engram(hot)?;
        let score_bytes = unsafe { ds41_score_bytes(o.max_context) };
        if score_bytes > 0 {
            dev.long_scores = dev.alloc(score_bytes, false)?;
        }
        let free = device_budget
            .saturating_sub(dev.device_bytes)
            .min(dev.free()?.saturating_sub(1536 * MIB));
        let (a, b) = o.kv_bytes(ring, w.draft.is_some());
        let room = free.saturating_sub(a + b);
        let draft_threads = if w.draft.is_some() {
            o.cpu_draft_threads.unwrap_or_else(|| {
                if auto && room < 32 * 1024 * MIB {
                    (threads / 4).min(32)
                } else {
                    0
                }
            })
        } else {
            0
        };
        let slots = if w.draft.is_some() {
            if draft_threads > 0 {
                0
            } else if room < 12 * 1024 * MIB {
                16
            } else {
                128
            }
        } else {
            0
        };
        // The device budget already leaves CUDA headroom. Retain at least
        // one route per layer plus transient work buffers, then size KV
        // before assigning spare space to additional hot experts.
        let draft_weights = if w.draft.is_some() {
            8104 * MIB - (128 - slots) * 9 * (D * F * 17 / 32)
        } else {
            0
        };
        let scratch = if can_tile {
            o.prefill_rows.map_or(0, |n| unsafe {
                n.saturating_sub(TILE)
                    .saturating_mul(ds41_work_size())
                    .saturating_add(ds41_prompt_bytes())
            })
        } else {
            0
        };
        let reserve = draft_weights + 6 * bytes + 512 * MIB;
        if o.auto_context {
            let available = free.saturating_sub(reserve).saturating_sub(scratch);
            let kv_budget = (device_budget / 20).div_ceil(256 * MIB) * (256 * MIB);
            o.fit_context(
                if ring {
                    available
                } else {
                    available.min(kv_budget)
                },
                ring,
                w.draft.is_some(),
            )?;
        }
        let (pool_bytes, draft_bytes) = o.kv_bytes(ring, w.draft.is_some());
        ensure!(
            free >= pool_bytes + draft_bytes + draft_weights + 6 * bytes,
            "not enough VRAM for KV, weights, six expert slots and {} MiB of Engram GPU cache",
            hot / MIB
        );
        eprintln!(
            "CUDA {id} KV for {} tokens: {} MiB target + {} MiB DSpark, compact={ring}",
            o.num_blocks * BLOCK_SIZE,
            pool_bytes / MIB,
            draft_bytes / MIB
        );
        let pool = dev.alloc(pool_bytes, false)?;
        let draft = if let Some(weights) = w.draft.as_deref() {
            ensure!(
                end == o.layers && end - start >= DSPARK_TAPS,
                "DSpark requires the final target layers on the head stage"
            );
            let draft = Draft::load(
                weights,
                &mut dev,
                draft_bytes,
                embedding.context("missing DSpark embedding")?,
                head.unwrap().1,
                slots,
                draft_threads,
            )?;
            check(unsafe {
                ds41_bind(
                    draft.block,
                    pool,
                    0,
                    ring_tokens,
                    dev.long_scores,
                    dev.layers,
                )
            })?;
            Some(draft)
        } else {
            None
        };
        let windows = if ring && !o.uncached_single {
            let draft = draft.as_ref().map(|d| d.history);
            let stride = page_bytes(o.layers)
                + if draft.is_some() {
                    BLOCK_SIZE * 3 * 512 * 4
                } else {
                    0
                };
            eprintln!(
                "KV prefix windows in host memory, up to {} MiB on demand",
                stride * o.num_blocks / MIB
            );
            Some(Windows {
                target_bytes: page_bytes(o.layers),
                ring_pages: ring_tokens / BLOCK_SIZE,
                host: memmap2::MmapMut::map_anon(stride * o.num_blocks)?,
                pool,
                draft,
                valid: vec![false; o.num_blocks],
            })
        } else {
            None
        };
        let budget = o
            .vram_mib
            .unwrap_or(usize::MAX)
            .saturating_mul(MIB)
            .min(dev.device_bytes + dev.free()?.saturating_sub(1536 * MIB));
        // Keep enough space for dynamic slots even on a tightly capped GPU.
        // The wide workspace is reused by all layers, including the drafter's
        // target prefill. Do not reserve rows outside the context.
        let max_rows = if ring {
            ring_tokens - 128
        } else if budget >= 60 * 1024 * MIB {
            // The resident drafter costs about 8 GiB. Return half the
            // prompt scratch to the LRU when it shares the same device.
            if draft.is_some() {
                4096
            } else {
                8192
            }
        } else if budget >= 24 * 1024 * MIB {
            1024
        } else {
            512
        };
        let automatic = || {
            let mut n = max_rows.min(o.max_context / TILE * TILE);
            while n > TILE {
                let extra = unsafe { (n - TILE) * ds41_work_size() + ds41_prompt_bytes() };
                if dev.device_bytes + extra + 6 * bytes <= budget {
                    return n;
                }
                n = n / (2 * TILE) * TILE;
            }
            TILE
        };
        let width = if can_tile {
            o.prefill_rows.unwrap_or_else(automatic)
        } else {
            TILE
        };
        ensure!(
            (TILE..=8192).contains(&width) && width % TILE == 0,
            "V4.1 prefill rows must be a multiple of 64 between 64 and 8192"
        );
        ensure!(
            !ring || width + 128 <= ring_tokens,
            "prefill exceeds the rolling KV window"
        );
        // Reuse the packed decode weights as temporary activations and
        // two 24-expert banks. The per-layer slot tables are rebuilt on
        // the first subsequent decode. A narrower budget uses separate buffers.
        let available = budget.saturating_sub(dev.device_bytes);
        let overlay = ring
            && start == 0
            && end == o.layers
            && budget < 32 * 1024 * MIB
            && can_tile
            && width > TILE
            && available / bytes < E
            && available / bytes * bytes
                >= unsafe {
                    ds41_cache_bytes(o.layers) + width * ds41_work_size() + ds41_prompt_bytes()
                } + PROMPT_SLOTS * strides.iter().map(|x| x.1).max().unwrap_or(0);
        let reserve = if !overlay && width > TILE {
            unsafe { (width - TILE) * ds41_work_size() + ds41_prompt_bytes() }
        } else {
            0
        };
        let dense = dev.device_bytes + reserve;
        let room = o
            .vram_mib
            .unwrap_or(usize::MAX)
            .saturating_mul(MIB)
            .saturating_sub(dense)
            .min(dev.free()?.saturating_sub(1536 * MIB + reserve));
        let slots = (room / bytes).min(E);
        ensure!(
            slots >= 6,
            "CUDA {id} needs at least {} MiB free for weights, six expert slots and KV cache",
            (dense + 6 * bytes) / MIB
        );
        let demand_mode = o.demand_experts && slots < E;
        let resident = if slots == E {
            E
        } else {
            slots.saturating_sub(96)
        };
        // With a single cache owner every slot can participate in LRU.
        // Permanently keeping low-numbered experts tends to evict hot routes.
        let resident = if demand_mode || (can_tile && slots < E) {
            0
        } else {
            resident
        };
        // Small memory budgets are better spent on expert slots than on
        // five additional workspaces and the multi-position graphs.
        let shared_cache = !demand_mode
            && start == 0
            && end == o.layers
            && w.gguf
            && (slots >= 48 || (draft.is_some() && o.parallelism == 1));
        let parallelism = if shared_cache {
            1
        } else if slots == E {
            o.parallelism
        } else {
            o.parallelism.min((slots - resident) / 6)
        };
        let per_lane = (slots - resident) / parallelism;
        let mapped = if demand_mode {
            0
        } else {
            bytes * (E - resident) / MIB
        };
        eprintln!(
            "CUDA {id} layers {start}..{end}, {} MiB dense + KV, {slots}/{E} slots per layer, \
             {mapped} MiB mapped host, demand loading {demand_mode}, {parallelism} streams",
            dense / MIB,
        );
        if shared_cache {
            eprintln!("Eager prefill up to {width} rows, single expert cache");
        }
        let arena = if overlay {
            Some((dev.alloc(slots * bytes, false)?, slots * bytes))
        } else {
            None
        };
        let mut offset = 0;
        let mut demand = Vec::new();
        for (i, l) in layers.iter_mut().enumerate() {
            if demand_mode {
                demand.push(Demand::load(w, &mut dev, start + i, l, slots)?);
            } else {
                let end = offset + slots * strides[i].1;
                if let Some((_, size)) = arena {
                    ensure!(end <= size);
                }
                let storage = arena.map(|(ptr, _)| unsafe { ptr.add(offset) });
                w.experts(&mut dev, l, start + i, slots, resident, storage)?;
                offset = end;
            }
            progress(i + 1);
            if i % 5 == 4 {
                eprintln!("Loaded through layer {}", i + start);
            }
        }
        let target_threads = o.cpu_expert_threads.unwrap_or_else(|| {
            if auto
                && slots < E
                && layers.iter().all(|l| {
                    [l.gate, l.up, l.down]
                        .iter()
                        .all(|m| matches!(m.kind, 16 | 19 | 22 | 29))
                })
            {
                threads.saturating_sub(draft_threads).min(96)
            } else {
                0
            }
        });
        let placement = if target_threads > 0 && o.cpu_expert_threads.is_none() {
            let hybrid = slots < E / 3;
            eprintln!(
                "Adaptive expert placement, starting on {}",
                if hybrid { "CPU + GPU" } else { "GPU" }
            );
            Some(Placement {
                sample: dev.alloc(16, true)?,
                last: None,
                ticks: 0,
                hybrid,
            })
        } else {
            None
        };
        let cpu_experts = if target_threads > 0 {
            ensure!(
                can_tile && start == 0 && end == o.layers && slots < E && resident == 0,
                "CPU experts require a single GGUF sequence, mapped experts and a partial cache"
            );
            Some(cpu_experts::Host::new(&mut dev, w, target_threads)?)
        } else {
            None
        };
        let mut lanes = Vec::new();
        let mut first = Some(dev);
        for lane in 0..parallelism {
            let mut dev = match first.take() {
                Some(d) => d,
                None => Device::new(id, o.layers)?,
            };
            if lane > 0 && score_bytes > 0 {
                dev.long_scores = dev.alloc(score_bytes, false)?;
            }
            check(unsafe {
                ds41_bind(
                    dev.w,
                    pool,
                    (lane * per_lane) as i32,
                    ring_tokens,
                    dev.long_scores,
                    dev.layers,
                )
            })?;
            for (j, l) in layers.iter_mut().enumerate() {
                l.slots = (resident + per_lane) as i32;
                if demand_mode && lane != 0 {
                    let graph = dev.capture(|s, work| unsafe { ds41_apply_experts(s, work, l) })?;
                    demand[j].graphs.push(graph);
                } else if !demand_mode && slots < E && parallelism > 1 {
                    let initial = if lane == 0 {
                        resident + per_lane
                    } else {
                        resident
                    };
                    check(unsafe { ds41_seed(dev.w, (start + j) as i32, initial as i32) })?;
                }
            }
            let mut graphs = vec![];
            let mut gpu_graphs = vec![];
            // Collect rows at the latest possible point, after submitting preceding layers.
            let mut lo = start;
            let boundaries = if demand_mode {
                (start + 1..=end).collect()
            } else {
                vec![1, 14, end]
            };
            for hi in boundaries {
                if hi <= lo || hi > end {
                    continue;
                }
                let mut capture = |cpu: Option<&cpu_experts::Host>| -> Result<usize> {
                    let mut status = 0;
                    let idx = dev.capture(|s, work| unsafe {
                        if lo == 0 {
                            ds41_embed(s, work, emb.unwrap(), 1);
                        }
                        for i in lo..hi {
                            if draft.is_some() && i >= end - DSPARK_TAPS {
                                ds41_tap(s, work, (i + DSPARK_TAPS - end) as i32);
                            }
                            if let Some(host) = cpu {
                                status =
                                    host.launch(s, work, &layers[i - start], i, indexed, work, 1);
                                if status != 0 {
                                    return;
                                }
                            } else {
                                ds41_layer(s, work, &layers[i - start], i as i32, indexed, work);
                            }
                            if let Some(d) = draft.as_ref().filter(|_| i + 1 == end) {
                                ds41_context(
                                    s,
                                    work,
                                    d.layers.as_ptr(),
                                    d.projection,
                                    d.norm,
                                    d.history,
                                    1,
                                );
                            }
                        }
                    })?;
                    check(status)?;
                    Ok(idx)
                };
                graphs.push((lo, capture(cpu_experts.as_ref())?));
                if placement.is_some() {
                    gpu_graphs.push((lo, capture(None)?));
                }
                lo = hi;
            }
            let head = head
                .map(|(norm, m)| dev.capture(|s, work| unsafe { ds41_head(s, work, norm, m) }))
                .transpose()?;

            lanes.push(Lane {
                dev,
                graphs,
                gpu_graphs,
                head,
                scratch: vec![],
            });
        }
        let tiles = if can_tile || shared_cache {
            Some(Tiles::new(
                &mut lanes[0].dev,
                pool,
                width,
                ring_tokens,
                arena,
                &layers,
            )?)
        } else {
            None
        };
        let mut gpu_verification = None;
        let verification = match tiles.as_ref() {
            // The first stage verifies positions supplied by the last stage.
            Some(t) if end < o.layers || draft.is_some() => {
                // Verification uses the decoded expert slots. It cannot
                // alias the prompt buffer that borrows those same slots.
                let d = &mut lanes[0].dev;
                let mut separate = Vec::new();
                let work = if t.borrowed.is_some() {
                    let bytes = unsafe { ds41_work_size() };
                    let ptr = d.alloc(WAVE * bytes, false)?;
                    for r in 0..WAVE {
                        let w = unsafe { ptr.add(r * bytes) };
                        check(unsafe {
                            ds41_bind(w, pool, 0, ring_tokens, d.long_scores, d.layers)
                        })?;
                        separate.push(w);
                    }
                    &separate
                } else {
                    &t.work
                };
                if placement.is_some() {
                    gpu_verification = Some(Verification::capture(
                        d,
                        &layers,
                        work,
                        indexed,
                        start,
                        emb,
                        head,
                        draft.as_ref(),
                        None,
                    )?);
                }
                Some(Verification::capture(
                    d,
                    &layers,
                    work,
                    indexed,
                    start,
                    emb,
                    head,
                    draft.as_ref(),
                    cpu_experts.as_ref(),
                )?)
            }
            _ => None,
        };
        Ok(Self {
            windows,
            kv_bytes: pool_bytes + draft_bytes,
            layers,
            start,
            indexed,
            emb,
            head,
            tiles,
            verification,
            gpu_verification,
            placement,
            cpu_experts,
            lanes,
            draft,
            demand,
            strides,
        })
    }
    fn stats(&self) -> Result<[u64; 3]> {
        self.lanes[0].dev.select()?;
        let mut total = [0; 3];
        for lane in &self.lanes {
            for &(i, b) in &self.strides {
                let mut stats = [0; 2];
                check(unsafe { ds41_stats(lane.dev.w, i as i32, stats.as_mut_ptr()) })?;
                total[0] += stats[0];
                total[1] += stats[1];
                total[2] += stats[1] * b as u64;
            }
        }
        Ok(total)
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        // Drain every stream before lane zero releases the shared banks.
        for lane in &self.lanes {
            let _ = lane.dev.select().and_then(|_| lane.dev.sync());
        }
    }
}
// The owner is moved as one unit. Calls select the device's primary context
// and require exclusive access to the mutable decoder.
unsafe impl Send for Stage {}

pub fn page_bytes(layers: usize) -> usize {
    unsafe { ds41_page_bytes(layers) }
}

/// Exclusive storage while graph streams fill a batch. Consumers can only
/// obtain the Candle tensor after the last write.
pub struct Output(candle_core::Tensor);
impl Output {
    pub fn into_tensor(self) -> candle_core::Tensor {
        self.0
    }
}
const STATE: usize = 4 * D + 4;

pub struct Decoder {
    stage: Stage,
    device: candle_core::Device,
    first: bool,
    last: bool,
    pub max_context: usize,
    pub num_blocks: usize,
    pub kv_bytes: usize,
    parallelism: usize,
}
impl Decoder {
    pub fn new(w: &Weights, o: &Plan, device: &candle_core::Device) -> Result<Self> {
        Self::new_with_progress(w, o, device, |_| {})
    }
    pub fn new_with_progress(
        w: &Weights,
        o: &Plan,
        device: &candle_core::Device,
        progress: impl FnMut(usize),
    ) -> Result<Self> {
        ensure!(
            (1..=i32::MAX as usize).contains(&o.layers)
                && (1..=MAX_CONTEXT).contains(&o.max_context)
        );
        ensure!(
            o.num_blocks > 0
                && o.num_blocks <= u32::MAX as usize / BLOCK_SIZE
                && (1..=8).contains(&o.parallelism)
        );
        let id = i32::try_from(device.as_cuda_device()?.cuda_device().ordinal())?;
        let Range { start, end } = o.local_layers.clone();
        ensure!(
            (start == 0 || index_source(start))
                && start < end
                && end <= o.layers
                && (index_source(end) || end == o.layers),
            "invalid layer partition"
        );
        let mut o = o.clone();
        let stage = Stage::load(w, &mut o, id, start, end, progress)?;
        let parallelism = stage.lanes.len();
        Ok(Self {
            kv_bytes: stage.kv_bytes,
            stage,
            device: device.clone(),
            first: start == 0,
            last: end == o.layers,
            max_context: o.max_context,
            num_blocks: o.num_blocks,
            parallelism,
        })
    }
    fn output(&self, rows: usize, width: usize) -> Result<Output> {
        ensure!(rows > 0 && rows.checked_mul(width * 4).is_some());
        let t = candle_core::Tensor::zeros((rows, width), candle_core::DType::F32, &self.device)?;
        self.device.synchronize()?;
        Ok(Output(t))
    }
    pub fn logits(&self, rows: usize) -> Result<Output> {
        self.output(rows, V)
    }
    pub fn input_width(&self) -> usize {
        state_width(self.stage.start)
    }
    pub fn activations(&self, rows: usize) -> Result<Output> {
        self.output(
            rows,
            state_width(self.stage.start + self.stage.layers.len()),
        )
    }

    pub fn cached_rows(&self, key: EngramKey) -> Option<EngramRows> {
        self.stage.lanes[0].dev.cached_rows(key)
    }
    pub fn restore_prefix(&mut self, position: usize, pages: &[u32]) -> Result<()> {
        if let Some(w) = &mut self.stage.windows {
            self.stage.lanes[0].dev.select()?;
            for logical in position.saturating_sub(128) / BLOCK_SIZE..position / BLOCK_SIZE {
                let &page = pages.get(logical).context("short prefix page table")?;
                w.transfer(logical, page as usize, true)?;
            }
        }
        Ok(())
    }

    pub fn forward(
        &mut self,
        tokens: &[Token<'_>],
        is_prefill: bool,
        input: Option<&candle_core::Tensor>,
        output: &mut Output,
        rows: impl FnMut(usize, usize) -> Result<EngramRows>,
    ) -> Result<()> {
        self.forward_inner(tokens, is_prefill, input, output, rows)?;
        // A forward wave ends at a stream fence. Save only complete
        // scheduler pages, before their rolling slots can be overwritten.
        if let Some(w) = &mut self.stage.windows {
            for token in tokens {
                if (token.position + 1) % BLOCK_SIZE == 0 {
                    let logical = token.position / BLOCK_SIZE;
                    w.transfer(logical, token.pages[logical] as usize, false)?;
                }
            }
        }
        Ok(())
    }

    /// Execute one position from each active sequence. Workspaces, streams and
    /// replaceable expert slots are private to each lane. Page addresses come
    /// from the scheduler, and are independent of lane assignment.
    fn forward_inner(
        &mut self,
        tokens: &[Token<'_>],
        is_prefill: bool,
        input: Option<&candle_core::Tensor>,
        output: &mut Output,
        mut rows: impl FnMut(usize, usize) -> Result<EngramRows>,
    ) -> Result<()> {
        let (n, width) = output.0.dims2()?;
        ensure!(output.0.device().same_device(&self.device));
        ensure!(if self.last {
            width == V
        } else {
            width == state_width(self.stage.start + self.stage.layers.len()) && n == tokens.len()
        });
        ensure!(self.first == input.is_none());
        let state = if let Some(xs) = input {
            ensure!(
                xs.device().same_device(&self.device)
                    && xs.is_contiguous()
                    && xs.dtype() == candle_core::DType::F32
                    && xs.dims2()? == (tokens.len(), state_width(self.stage.start))
            );
            self.device.synchronize()?;
            Some(super::get_cuda_ptr(xs)? as *mut f32)
        } else {
            None
        };
        let dst = super::get_cuda_mut_ptr(&output.0)? as *mut f32;
        for t in tokens {
            ensure!(t.position < self.max_context && (t.id as usize) < V);
            let pages = t
                .pages
                .get(..=t.position / BLOCK_SIZE)
                .context("short block table")?;
            ensure!(
                pages.iter().all(|&p| (p as usize) < self.num_blocks),
                "KV block out of range"
            );
            ensure!(!self.last || t.output.is_none_or(|row| row < n));
        }
        let gpu = self.stage.placement.as_ref().is_some_and(|p| !p.hybrid);
        if is_prefill {
            // Exclude the prompt's temporary transfers from decode feedback.
            if let Some(p) = &mut self.stage.placement {
                p.last = None;
                p.ticks = 0;
            }
            if let Some(tiles) = &self.stage.tiles {
                if tokens.len() >= 2 {
                    return tiles.run(&self.stage, tokens, state, dst, rows);
                }
            }
        } else if let Some(verification) = if gpu {
            &self.stage.gpu_verification
        } else {
            &self.stage.verification
        } {
            if (2..=WAVE).contains(&tokens.len()) {
                let d = &self.stage.lanes[0].dev;
                d.select()?;
                verification.run(
                    d,
                    self.stage.placement.as_mut(),
                    state,
                    self.last,
                    tokens,
                    dst,
                    rows,
                )?;
                if let Some(host) = &self.stage.cpu_experts {
                    host.check()?;
                }
                return Ok(());
            }
        }
        for (chunk, group) in tokens.chunks(self.parallelism).enumerate() {
            let stage = &mut self.stage;
            stage.lanes[0].dev.select()?;
            for (lane_id, t) in group.iter().enumerate() {
                let index = chunk * self.parallelism + lane_id;
                let lane = &mut stage.lanes[lane_id];
                let d = &lane.dev;
                check(unsafe {
                    ds41_input(
                        d.stream,
                        d.w,
                        t.position as i32,
                        t.id as i32,
                        t.pages.as_ptr(),
                    )
                })?;
                if let Some(src) = state {
                    exchange_states(
                        d,
                        &[d.w],
                        unsafe { src.add(index * state_width(stage.start)) },
                        false,
                        stage.start,
                    )?;
                }
                if is_prefill {
                    if let Some(emb) = stage.emb {
                        unsafe { ds41_embed(d.stream, d.w, emb, 1) };
                    }
                    for (idx, layer) in stage.layers.iter().enumerate() {
                        let i = stage.start + idx;
                        if matches!(i, 1 | 14) {
                            let data = rows(index, usize::from(i == 14))?;
                            d.transfer_rows(d.w, data)?;
                        }
                        if stage.draft.is_some() && i >= d.layers - DSPARK_TAPS {
                            unsafe { ds41_tap(d.stream, d.w, (i + DSPARK_TAPS - d.layers) as i32) };
                        }
                        unsafe { ds41_layer(d.stream, d.w, layer, i as i32, stage.indexed, d.w) };
                        if let Some(experts) = stage.demand.get(idx) {
                            experts.run(d, i, lane_id, &mut lane.scratch, Some(layer))?;
                        }
                    }
                    if let Some(ds) = &stage.draft {
                        unsafe {
                            ds41_context(
                                d.stream,
                                d.w,
                                ds.layers.as_ptr(),
                                ds.projection,
                                ds.norm,
                                ds.history,
                                1,
                            )
                        };
                    }
                } else {
                    let graphs = if gpu { &lane.gpu_graphs } else { &lane.graphs };
                    for (idx, &(lo, g)) in graphs.iter().enumerate() {
                        if matches!(lo, 1 | 14) {
                            let data =
                                rows(chunk * self.parallelism + lane_id, usize::from(lo == 14))?;
                            d.transfer_rows(d.w, data)?;
                        }
                        d.launch(g)?;
                        if let Some(experts) = stage.demand.get(idx) {
                            experts.run(d, lo, lane_id, &mut lane.scratch, None)?;
                        }
                    }
                }
                if !self.last {
                    exchange_states(
                        d,
                        &[d.w],
                        unsafe { dst.add(index * width) },
                        true,
                        stage.start + stage.layers.len(),
                    )?;
                } else if let (Some(h), Some(row)) = (lane.head, t.output) {
                    if is_prefill {
                        let (norm, head) = stage.head.unwrap();
                        unsafe { ds41_head(d.stream, d.w, norm, head) };
                    } else {
                        d.launch(h)?;
                    }
                    check(unsafe { ds41_output(d.stream, d.w, dst.add(row * V)) })?;
                }
            }
            if let Some(p) = stage.placement.as_ref().filter(|_| !is_prefill) {
                p.enqueue(&stage.lanes[0].dev)?;
            }
            for lane in stage.lanes.iter().take(group.len()) {
                lane.dev.sync()?;
            }
            if let Some(p) = stage.placement.as_mut().filter(|_| !is_prefill) {
                p.observe();
            }
            if let Some(host) = &stage.cpu_experts {
                host.check()?;
            }
        }
        Ok(())
    }
    pub fn prefill_width(&self, remaining: usize) -> usize {
        if let Some(tiles) = &self.stage.tiles {
            if remaining >= TILE {
                return remaining.min(tiles.work.len()) / TILE * TILE;
            }
            return if remaining >= 16 {
                16
            } else {
                remaining.min(WAVE)
            };
        }
        1.min(remaining)
    }
    pub fn wave_size(&self) -> usize {
        if self.stage.verification.is_some() {
            WAVE
        } else {
            1
        }
    }
    pub fn propose(
        &mut self,
        position: usize,
        token: u32,
        pages: &[u32],
    ) -> Result<([u32; 5], [f32; 5])> {
        ensure!(self.max_context.saturating_sub(position) >= 5 && (token as usize) < V);
        let pages = pages
            .get(..=position / BLOCK_SIZE)
            .context("short draft block table")?;
        ensure!(pages.iter().all(|&p| (p as usize) < self.num_blocks));
        let draft = self.stage.draft.as_ref().context("DSpark was not loaded")?;
        let d = &self.stage.lanes[0].dev;
        d.select()?;
        let mut ids = [0; 5];
        let mut scores = [0.; 5];
        unsafe {
            check(ds41_input(
                d.stream,
                draft.block,
                position as i32,
                token as i32,
                pages.as_ptr(),
            ))?;
            d.launch(draft.graph)?;
            check(ds41_candidates(
                d.stream,
                draft.block,
                ids.as_mut_ptr(),
                scores.as_mut_ptr(),
            ))?;
        }
        d.sync()?;
        if let Some(cpu) = &draft.cpu {
            cpu.check()?;
        }
        ensure!(
            ids.iter().all(|&t| (t as usize) < V) && scores.iter().all(|v| v.is_finite()),
            "invalid DSpark prediction"
        );
        Ok((ids, scores))
    }
    pub fn stats(&self) -> Result<[u64; 3]> {
        self.stage.stats()
    }
}

mod runtime {
    //! CUDA ownership for a fixed, single-sequence graph. Each stage stays on one device.
    use super::*;
    use memmap2::Mmap;
    use std::ffi::{c_char, CStr};
    use std::ptr::null_mut;
    use std::sync::Arc;

    #[link(name = "cudart")]
    extern "C" {
        fn cudaGetErrorString(status: i32) -> *const c_char;
        fn cudaSetDevice(i: i32) -> i32;
        fn cudaMalloc(p: *mut Ptr, n: usize) -> i32;
        fn cudaFree(p: Ptr) -> i32;
        fn cudaHostAlloc(p: *mut Ptr, n: usize, flags: u32) -> i32;
        fn cudaHostRegister(p: Ptr, n: usize, flags: u32) -> i32;
        fn cudaHostGetDevicePointer(dst: *mut Ptr, p: Ptr, flags: u32) -> i32;
        fn cudaHostUnregister(p: Ptr) -> i32;
        fn cudaFreeHost(p: Ptr) -> i32;
        fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
        fn cudaMemcpy(dst: Ptr, src: *const u8, n: usize, kind: i32) -> i32;
        fn cudaMemcpyAsync(dst: Ptr, src: *const u8, n: usize, kind: i32, stream: Ptr) -> i32;
        fn cudaStreamCreateWithFlags(s: *mut Ptr, flags: u32) -> i32;
        fn cudaStreamDestroy(s: Ptr) -> i32;
        fn cudaStreamSynchronize(s: Ptr) -> i32;
        fn cudaStreamBeginCapture(s: Ptr, mode: i32) -> i32;
        fn cudaStreamEndCapture(s: Ptr, g: *mut Ptr) -> i32;
        fn cudaGraphInstantiateWithFlags(exec: *mut Ptr, g: Ptr, flags: u64) -> i32;
        fn cudaGraphDestroy(g: Ptr) -> i32;
        fn cudaGraphExecDestroy(g: Ptr) -> i32;
        fn cudaGraphLaunch(g: Ptr, s: Ptr) -> i32;
        fn cudaGetLastError() -> i32;
    }

    pub(super) fn check(status: i32) -> Result<()> {
        if status != 0 {
            bail!(
                "CUDA error {status}: {}",
                unsafe { CStr::from_ptr(cudaGetErrorString(status)) }.to_string_lossy()
            )
        }
        Ok(())
    }

    struct Buffer {
        ptr: Ptr,
        host: bool,
    }
    impl Buffer {
        fn new(n: usize, host: bool) -> Result<Self> {
            let mut ptr = null_mut();
            check(unsafe {
                if host {
                    cudaHostAlloc(&mut ptr, n, 3)
                } else {
                    cudaMalloc(&mut ptr, n)
                }
            })
            .with_context(|| format!("allocating {n} bytes (mapped host = {host})"))?;
            Ok(Self { ptr, host })
        }
        fn copy(data: &[u8]) -> Result<Self> {
            let b = Self::new(data.len(), false)?;
            upload(b.ptr, data)?;
            Ok(b)
        }
    }
    impl Drop for Buffer {
        fn drop(&mut self) {
            unsafe {
                if self.host {
                    cudaFreeHost(self.ptr);
                } else {
                    cudaFree(self.ptr);
                }
            }
        }
    }
    pub(super) fn upload(dst: Ptr, src: &[u8]) -> Result<()> {
        check(unsafe { cudaMemcpy(dst, src.as_ptr(), src.len(), 1) })
    }

    // The stage keeps the scratch buffer alive until the next stream sync.
    pub(super) fn upload_on(d: &Device, dst: Ptr, src: &[u8]) -> Result<()> {
        check(unsafe { cudaMemcpyAsync(dst, src.as_ptr(), src.len(), 1, d.stream) })
    }

    // Registration must outlive every graph that can issue a PCIe load.
    struct Registration {
        ptr: Ptr,
        _file: Arc<Mmap>,
    }
    impl Drop for Registration {
        fn drop(&mut self) {
            unsafe {
                cudaHostUnregister(self.ptr);
            }
        }
    }

    use super::{EngramKey, EngramPacket, EngramRows};
    use std::{cell::RefCell, collections::HashMap};
    const PACKET: usize = std::mem::size_of::<EngramPacket>();
    struct HotRows {
        data: Ptr,
        slots: Vec<Option<EngramKey>>,
        index: HashMap<EngramKey, Arc<usize>>,
        hand: usize,
    }
    // Never recycle a slot still held by a queued lookup. Enqueued CUDA
    // copies on this device are ordered by the single owning stream.
    impl HotRows {
        fn reserve(&mut self, key: EngramKey) -> Option<usize> {
            if self.index.contains_key(&key) {
                return None;
            }
            let slot = self.hand;
            self.hand = (self.hand + 1) % self.slots.len();
            if let Some(old) = self.slots[slot] {
                if Arc::strong_count(&self.index[&old]) != 1 {
                    return None;
                }
                self.index.remove(&old);
            }
            self.slots[slot] = None;
            Some(slot)
        }
    }
    pub(super) fn page_copy(pool: Ptr, slot: usize, page: &mut [u8], restore: bool) -> Result<()> {
        unsafe {
            let ptr = pool.add(slot * page.len());
            if restore {
                check(cudaMemcpy(ptr, page.as_ptr(), page.len(), 1))
            } else {
                check(cudaMemcpy(page.as_mut_ptr(), ptr, page.len(), 2))
            }
        }
    }

    pub(super) struct Device {
        pub layers: usize,
        pub long_scores: Ptr,
        hot: RefCell<Option<HotRows>>,
        pub id: i32,
        pub stream: Ptr,
        pub w: Ptr,
        pub device_bytes: usize,
        buffers: Vec<Buffer>,
        registrations: Vec<Registration>,
        graphs: Vec<Ptr>,
    }
    impl Device {
        pub fn new(id: i32, layers: usize) -> Result<Self> {
            check(unsafe { cudaSetDevice(id) })?;
            let mut d = Self {
                layers,
                long_scores: null_mut(),
                hot: RefCell::new(None),
                id,
                stream: null_mut(),
                w: null_mut(),
                device_bytes: 0,
                buffers: vec![],
                registrations: vec![],
                graphs: vec![],
            };
            check(unsafe { cudaStreamCreateWithFlags(&mut d.stream, 1) })?;
            d.w = d.alloc_owner(1, layers)?;
            check(unsafe { ds41_init(d.w, layers as i32) })?;
            Ok(d)
        }
        pub fn alloc_owner(&mut self, rows: usize, layers: usize) -> Result<Ptr> {
            let prefix = unsafe { ds41_cache_bytes(layers) };
            let size = unsafe { rows * ds41_work_size() };
            let base = self.alloc(prefix + size, false)?;
            Ok(unsafe { base.add(prefix) })
        }
        pub fn enable_engram(&mut self, bytes: usize) -> Result<()> {
            let n = bytes / PACKET;
            if n == 0 {
                return Ok(());
            }
            let data = self.alloc(bytes, false)?;
            *self.hot.get_mut() = Some(HotRows {
                data,
                slots: vec![None; n],
                index: HashMap::new(),
                hand: 0,
            });
            eprintln!("Engram GPU cache: {} MiB, {n} packets", bytes >> 20);
            Ok(())
        }
        pub fn cached_rows(&self, key: EngramKey) -> Option<EngramRows> {
            let hot = self.hot.borrow();
            Some(EngramRows::Cached(
                key,
                hot.as_ref()?.index.get(&key)?.clone(),
            ))
        }
        pub fn transfer_tile(
            &self,
            work: &[Ptr],
            mut lookup: impl FnMut(usize) -> Result<EngramRows>,
        ) -> Result<()> {
            use kernels::deepseek41::{ds41_gather_rows, ds41_rows};
            if self.hot.borrow().is_none() || work.len() < 4 {
                for (r, &w) in work.iter().enumerate() {
                    self.transfer_rows(w, lookup(r)?)?;
                }
                return Ok(());
            }
            let mut hot = self.hot.borrow_mut();
            let cache = hot.as_mut().unwrap();
            for (batch, chunk) in work.chunks(512).enumerate() {
                let mut ids = [u32::MAX; 512];
                // Keep all sources pinned in the directory until the kernel
                // is enqueued, even when the FIFO wraps inside a tile.
                let mut pins = Vec::with_capacity(chunk.len());
                for (r, &w) in chunk.iter().enumerate() {
                    let slot = match lookup(512 * batch + r)? {
                        EngramRows::Cached(key, slot) => {
                            anyhow::ensure!(
                                cache.index.get(&key).is_some_and(|v| Arc::ptr_eq(v, &slot)),
                                "stale Engram packet"
                            );
                            slot
                        }
                        EngramRows::Host(key, data) => {
                            if let Some(slot) = cache.index.get(&key) {
                                slot.clone()
                            } else if let Some(i) = cache.reserve(key) {
                                unsafe {
                                    check(cudaMemcpyAsync(
                                        cache.data.add(i * PACKET),
                                        data.as_ptr().cast(),
                                        PACKET,
                                        1,
                                        self.stream,
                                    ))?;
                                }
                                let slot = Arc::new(i);
                                cache.slots[i] = Some(key);
                                cache.index.insert(key, slot.clone());
                                slot
                            } else {
                                check(unsafe { ds41_rows(self.stream, w, data.as_ptr().cast()) })?;
                                continue;
                            }
                        }
                    };
                    ids[r] = *slot as u32;
                    pins.push(slot);
                }
                check(unsafe {
                    ds41_gather_rows(
                        self.stream,
                        chunk[0],
                        cache.data,
                        ids.as_ptr(),
                        chunk.len() as i32,
                    )
                })?;
            }
            Ok(())
        }
        pub fn transfer_rows(&self, work: Ptr, rows: EngramRows) -> Result<()> {
            use kernels::deepseek41::{ds41_reuse_rows, ds41_rows};
            let mut hot = self.hot.borrow_mut();
            match rows {
                EngramRows::Cached(key, slot) => {
                    let cache = hot
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("Engram cache disabled"))?;
                    anyhow::ensure!(
                        cache.index.get(&key).is_some_and(|v| Arc::ptr_eq(v, &slot)),
                        "stale Engram packet"
                    );
                    check(unsafe {
                        ds41_reuse_rows(self.stream, work, cache.data.add(*slot * PACKET))
                    })
                }
                EngramRows::Host(key, data) => {
                    if let Some(cache) = hot.as_mut() {
                        if let Some(slot) = cache.reserve(key) {
                            unsafe {
                                let dest = cache.data.add(slot * PACKET);
                                check(cudaMemcpyAsync(
                                    dest,
                                    data.as_ptr().cast(),
                                    PACKET,
                                    1,
                                    self.stream,
                                ))?;
                                check(ds41_reuse_rows(self.stream, work, dest))?;
                            }
                            cache.slots[slot] = Some(key);
                            cache.index.insert(key, Arc::new(slot));
                            return Ok(());
                        }
                    }
                    check(unsafe { ds41_rows(self.stream, work, data.as_ptr().cast()) })
                }
            }
        }
        pub fn select(&self) -> Result<()> {
            check(unsafe { cudaSetDevice(self.id) })
        }
        pub fn free(&self) -> Result<usize> {
            let (mut free, mut total) = (0, 0);
            check(unsafe { cudaMemGetInfo(&mut free, &mut total) })?;
            Ok(free)
        }
        pub fn alloc(&mut self, n: usize, host: bool) -> Result<Ptr> {
            let b = Buffer::new(n, host)?;
            if !host {
                self.device_bytes += n;
            }
            let p = b.ptr;
            self.buffers.push(b);
            Ok(p)
        }
        pub fn register(
            &mut self,
            file: &Arc<Mmap>,
            range: std::ops::Range<usize>,
        ) -> Result<Option<Ptr>> {
            let bytes = &file[range];
            let p = bytes.as_ptr().cast_mut();
            // cudaHostRegisterMapped | cudaHostRegisterReadOnly. Older drivers
            // and overlapping pages may require a separate mapped allocation.
            unsafe {
                let status = cudaHostRegister(p, bytes.len(), 2 | 8);
                if status != 0 {
                    cudaGetLastError();
                    return Ok(None);
                }
                self.registrations.push(Registration {
                    ptr: p,
                    _file: file.clone(),
                });
                let mut device = null_mut();
                check(cudaHostGetDevicePointer(&mut device, p, 0))?;
                Ok(Some(device))
            }
        }
        pub fn copy(&mut self, src: &[u8]) -> Result<Ptr> {
            let b = Buffer::copy(src)?;
            self.device_bytes += src.len();
            let p = b.ptr;
            self.buffers.push(b);
            Ok(p)
        }
        pub fn unpack(
            &mut self,
            src: &[u8],
            sc: Option<&[u8]>,
            kind: i32,
            cols: usize,
            n: usize,
            f32_out: bool,
        ) -> Result<Ptr> {
            ensure!(n % 128 == 0 && n <= i32::MAX as usize);
            let dst = self.alloc(n * if f32_out { 4 } else { 2 }, false)?;
            let raw = Buffer::copy(src)?;
            let scales = sc.map(Buffer::copy).transpose()?;
            unsafe {
                ds41_unpack(
                    raw.ptr,
                    scales.as_ref().map_or(null_mut(), |v| v.ptr),
                    kind,
                    cols as i32,
                    dst,
                    f32_out,
                    n as i32,
                );
                check(cudaGetLastError())?;
            }
            Ok(dst)
        }
        pub fn capture(&mut self, launch: impl FnOnce(Ptr, Ptr)) -> Result<usize> {
            unsafe {
                let mut g = null_mut();
                let mut exec = null_mut();
                check(cudaStreamBeginCapture(self.stream, 1))?;
                launch(self.stream, self.w);
                check(cudaStreamEndCapture(self.stream, &mut g))?;
                let result = cudaGraphInstantiateWithFlags(&mut exec, g, 0);
                cudaGraphDestroy(g);
                check(result)?;
                self.graphs.push(exec);
                Ok(self.graphs.len() - 1)
            }
        }
        pub fn launch(&self, idx: usize) -> Result<()> {
            check(unsafe { cudaGraphLaunch(self.graphs[idx], self.stream) })
        }
        pub fn sync(&self) -> Result<()> {
            check(unsafe { cudaStreamSynchronize(self.stream) })
        }
    }
    impl Drop for Device {
        fn drop(&mut self) {
            unsafe {
                cudaSetDevice(self.id);
                if !self.stream.is_null() {
                    cudaStreamSynchronize(self.stream);
                    for g in self.graphs.drain(..) {
                        cudaGraphExecDestroy(g);
                    }
                    cudaStreamDestroy(self.stream);
                }
            }
        }
    }
}

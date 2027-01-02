//! Single-device Metal execution of the V4.1 Flash GGUF backbone.
//! Dense weights stay packed. A layer either owns resident expert banks or
//! stages just the six selected experts from its read-only mappings.
pub use super::common::*;
use anyhow::{bail, ensure, Context, Result};
use candle_core::{DType, Device, MetalDevice, MetalStorage, Storage, Tensor};
use metal::{
    objc::rc::autoreleasepool, Buffer, CommandBufferRef, CommandQueue, ComputeCommandEncoderRef,
    MTLCommandBufferStatus, MTLResourceOptions, MTLSize,
};
use metal_kernels::{call_moe_gguf_gemm, Kernels};
use std::sync::Arc;

#[path = "metal_dspark.rs"]
mod dspark;
use dspark::{Draft, DraftWeights};
const K: usize = 6;
const QUERY_SIZE: usize = 64 * 512;
const CANDIDATE_BLOCKS: usize = 2048;
const BLOCK_WIDTH: usize = 8;
const CANDIDATE_SPAN: usize = CANDIDATE_BLOCKS * BLOCK_WIDTH;
const SHARED: MTLResourceOptions = MTLResourceOptions::StorageModeShared;

fn upload(dev: &metal::Device, data: &[u8]) -> Buffer {
    dev.new_buffer_with_data(data.as_ptr().cast(), data.len() as u64, SHARED)
}

struct Pass<'a> {
    dev: &'a metal::Device,
    cmd: &'a CommandBufferRef,
    enc: &'a ComputeCommandEncoderRef,
    order: &'a Buffer,
}
impl<'a> Pass<'a> {
    fn new(dev: &'a metal::Device, queue: &'a CommandQueue, order: &'a Buffer) -> Self {
        let cmd = queue.new_command_buffer();
        Self {
            dev,
            cmd,
            enc: cmd.new_compute_command_encoder(),
            order,
        }
    }

    fn run(
        &self,
        name: &str,
        groups: usize,
        threads: usize,
        buffers: &[&Buffer],
        args: &[u32],
    ) -> Result<()> {
        let pipeline = Kernels::default().load_pipeline(self.dev, format!("ds41::{name}"))?;
        ensure!(
            threads as u64 <= pipeline.max_total_threads_per_threadgroup(),
            "Metal thread limit for {name}"
        );
        self.enc.set_compute_pipeline_state(&pipeline);
        for (i, b) in buffers.iter().enumerate() {
            self.enc.set_buffer(i as u64, Some(b), 0);
        }
        if !args.is_empty() {
            self.enc.set_bytes(
                buffers.len() as u64,
                std::mem::size_of_val(args) as u64,
                args.as_ptr().cast(),
            );
        }
        self.enc.dispatch_thread_groups(
            MTLSize::new(groups as u64, 1, 1),
            MTLSize::new(threads as u64, 1, 1),
        );
        Ok(())
    }

    fn finish(self) -> Result<()> {
        let cmd = self.cmd;
        drop(self);
        cmd.commit();
        cmd.wait_until_completed();
        ensure!(
            cmd.status() == MTLCommandBufferStatus::Completed,
            "V4.1 Metal command failed: {:?}",
            cmd.status()
        );
        Ok(())
    }
}

impl Drop for Pass<'_> {
    fn drop(&mut self) {
        self.enc.end_encoding();
    }
}

// The GGUF file type numbers differ from the Metal GEMV specializations.
#[derive(Clone, Copy)]
struct Matrix {
    kind: i32,
    n: usize,
    c: usize,
    bytes: usize,
    packed: Option<(i32, usize)>,
}
impl Matrix {
    fn new(raw: &Raw, n: usize, c: usize, experts: usize) -> Result<Self> {
        let kind = raw.kind;
        let extended = extended_expert_dtype(kind);
        let format = match kind {
            0 | 1 | 30 | 100 if experts == 1 => None,
            39 if experts == 128 => None,
            8 => Some(0),
            12 => Some(1),
            10 => Some(2),
            11 => Some(3),
            13 => Some(4),
            14 => Some(5),
            16 => Some(6),
            17 => Some(7),
            18 => Some(8),
            23 => Some(9),
            19 => Some(10),
            20 => Some(11),
            21 => Some(12),
            22 => Some(13),
            29 => Some(14),
            // The generic Metal routed GEMV uses the extended GGML IDs
            // verbatim. Keep the separate 128-expert MXFP4 draft fast path.
            _ if experts > 1 && extended.is_some() => Some(kind),
            _ => bail!("unsupported GGUF matrix type {kind}"),
        };
        let qk = extended.map_or_else(
            || if matches!(kind, 8 | 20) { 32 } else { 256 },
            |ty| ty.block_size(),
        );
        ensure!(
            format.is_none() || c % qk == 0,
            "incomplete GGUF matrix row"
        );
        Ok(Self {
            kind,
            n,
            c,
            bytes: raw.bytes().len() / experts,
            packed: format.map(|code| (code, qk)),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn apply(
        &self,
        p: &Pass<'_>,
        w: &Buffer,
        x: &Buffer,
        y: &Buffer,
        offset: usize,
        groups: usize,
        banks: usize,
        ids: &Buffer,
        broadcast: bool,
    ) -> Result<()> {
        if matches!(self.kind, 39 | 101) && self.packed.is_none() {
            return p.run(
                "draft_expert",
                self.n * groups,
                32,
                &[w, x, ids, y],
                &[
                    self.n as u32,
                    self.c as u32,
                    self.kind as u32,
                    broadcast as u32,
                ],
            );
        }
        if self.kind == 100 {
            return p.run(
                "draft_fp8",
                self.n,
                32,
                &[w, x, y],
                &[
                    self.n as u32,
                    self.c as u32,
                    (self.n / groups) as u32,
                    offset as u32,
                ],
            );
        }
        let Some((code, qk)) = self.packed else {
            return p.run(
                "dense",
                self.n,
                32,
                &[w, x, y],
                &[
                    self.kind as u32,
                    self.c as u32,
                    (self.n / groups) as u32,
                    offset as u32,
                ],
            );
        };
        let block = self.bytes / (self.n * (self.c / qk));
        let rows = if banks == 1 { self.n / groups } else { self.n };
        call_moe_gguf_gemm(
            p.dev,
            p.enc,
            Kernels::default(),
            DType::F32,
            x,
            0,
            w,
            0,
            p.order,
            0,
            ids,
            0,
            None,
            y,
            offset * 4,
            banks.max(groups) as i32,
            if broadcast { groups as i32 } else { 1 },
            groups as i32,
            rows as i32,
            self.c as i32,
            false,
            code,
            block as i32,
            qk as i32,
        )?;
        Ok(())
    }
}

struct Dense(Matrix, Buffer);
impl Dense {
    fn mv(&self, p: &Pass<'_>, x: &Buffer, y: &Buffer) -> Result<()> {
        self.grouped(p, x, y, 0, 1)
    }
    fn grouped(
        &self,
        p: &Pass<'_>,
        x: &Buffer,
        y: &Buffer,
        offset: usize,
        groups: usize,
    ) -> Result<()> {
        self.0
            .apply(p, &self.1, x, y, offset, groups, 1, p.order, false)
    }
}

enum BankData {
    Packed(Raw),
    // Official DSpark stores codes and E8M0 scales per expert.
    Original(Vec<(Raw, Raw)>),
}
struct Bank {
    matrix: Matrix,
    data: BankData,
    resident: Option<Buffer>,
}
impl Bank {
    fn stage(&self, ids: &[u32], dst: &Buffer) -> Result<()> {
        let stride = self.matrix.bytes;
        ensure!(ids.len() * stride <= dst.length() as usize);
        for (i, &id) in ids.iter().enumerate() {
            // This private buffer is either new or the previous command
            // buffer has completed. No queued GPU work can read it here.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(dst.contents().cast::<u8>().add(i * stride), stride)
            };
            match &self.data {
                BankData::Packed(data) => {
                    let off = id as usize * stride;
                    dst.copy_from_slice(
                        data.bytes()
                            .get(off..off + stride)
                            .context("invalid routed expert")?,
                    );
                }
                BankData::Original(experts) => {
                    let (codes, scales) =
                        experts.get(id as usize).context("invalid draft expert")?;
                    let (a, b) = dst.split_at_mut(codes.bytes().len());
                    a.copy_from_slice(codes.bytes());
                    b.copy_from_slice(scales.bytes());
                }
            }
        }
        Ok(())
    }
}

struct Hc {
    projection: Buffer,
    bias: Buffer,
    scale: Buffer,
    norm: Buffer,
}
struct Compressor {
    kv: Dense,
    gate: Option<Dense>,
    norm: Buffer,
    index: Dense,
    index_norm: Buffer,
}
struct Engram {
    kind: u32,
    kv: Dense,
    gate: Buffer,
}
struct Layer {
    attn: Hc,
    ffn: Hc,
    qa: Dense,
    qb: Dense,
    qn: Buffer,
    kv: Dense,
    kn: Buffer,
    sink: Buffer,
    oa: Dense,
    ob: Dense,
    compressor: Option<Compressor>,
    index: Option<(Dense, Dense)>,
    engram: Option<Engram>,
    router: Dense,
    bias: Buffer,
    shared: [Dense; 3],
    banks: [Bank; 3],
}

impl Layer {
    fn routes(&self) -> usize {
        if self.router.0.n == 128 {
            3
        } else {
            K
        }
    }
}

struct Loader<'a> {
    w: &'a Weights,
    dev: &'a metal::Device,
    experts: usize,
    bytes: usize,
    budget: usize,
}
impl Loader<'_> {
    fn copy(&mut self, data: &[u8]) -> Result<Buffer> {
        ensure!(
            data.len() as u64 <= self.dev.max_buffer_length(),
            "Metal weight exceeds buffer limit"
        );
        self.bytes += data.len();
        ensure!(
            self.bytes <= self.budget,
            "dense V4.1 weights exceed Metal budget of {} MiB",
            self.budget / MIB
        );
        Ok(upload(self.dev, data))
    }

    fn vector(&mut self, key: &str, shape: &[usize]) -> Result<Buffer> {
        let raw = self.w.get(key, shape)?;
        match raw.kind {
            0 => self.copy(raw.bytes()),
            1 | 30 => {
                let v = raw
                    .bytes()
                    .chunks_exact(2)
                    .map(|b| {
                        let bytes = [b[0], b[1]];
                        if raw.kind == 30 {
                            half::bf16::from_le_bytes(bytes).to_f32()
                        } else {
                            half::f16::from_le_bytes(bytes).to_f32()
                        }
                    })
                    .collect::<Vec<_>>();
                self.copy(bytemuck::cast_slice(&v))
            }
            _ => bail!("unsupported vector type for {key}"),
        }
    }
    fn dense(&mut self, key: &str, n: usize, c: usize) -> Result<Dense> {
        let r = self.w.get(key, &[n, c])?;
        let mat = Matrix::new(r, n, c, 1).with_context(|| key.to_owned())?;
        let buffer = if r.kind == 100 {
            ensure!(n % 32 == 0 && c % 32 == 0 && !self.w.gguf);
            let scales = self
                .w
                .get(&key.replace(".weight", ".scale"), &[n / 32, c / 32])?;
            ensure!(scales.kind == 102, "invalid FP8 scales for {key}");
            self.copy(&[r.bytes(), scales.bytes()].concat())?
        } else {
            self.copy(r.bytes())?
        };
        Ok(Dense(mat, buffer))
    }
    fn layer(&mut self, i: usize) -> Result<Layer> {
        let gguf = self.w.gguf;
        let draft = self.experts == 128;
        let key = |name: &str| {
            if gguf {
                format!("blk.{i}.{name}.weight")
            } else {
                dspark::original_key(i, name)
            }
        };
        let hc = |l: &mut Self, name: &str| -> Result<Hc> {
            Ok(Hc {
                projection: l.vector(&key(&format!("hc_{name}_fn")), &[24, 4 * D])?,
                bias: l.vector(&key(&format!("hc_{name}_base")), &[24])?,
                scale: l.vector(&key(&format!("hc_{name}_scale")), &[3])?,
                norm: l.vector(&key(&format!("{name}_norm")), &[D])?,
            })
        };
        let experts = self.experts;
        let bank = |l: &Self, name: &str, n, c| -> Result<Bank> {
            if !gguf {
                let j = match name {
                    "gate" => 0,
                    "up" => 1,
                    _ => 2,
                };
                let source = (0..experts)
                    .map(|e| {
                        let (codes, scales) = l.w.original_expert(i, j, e)?;
                        Ok((codes.clone(), scales.clone()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                return Ok(Bank {
                    matrix: Matrix {
                        kind: 101,
                        n,
                        c,
                        bytes: n * c * 17 / 32,
                        packed: None,
                    },
                    data: BankData::Original(source),
                    resident: None,
                });
            }
            let k = key(&format!("ffn_{name}_exps"));
            let r = l.w.get(&k, &[experts, n, c])?;
            ensure!(
                !draft || r.kind == 39,
                "expected MXFP4 DSpark experts in {k}"
            );
            Ok(Bank {
                matrix: Matrix::new(r, n, c, experts).with_context(|| k.clone())?,
                data: BankData::Packed(r.clone()),
                resident: None,
            })
        };
        Ok(Layer {
            banks: [
                bank(self, "gate", F, D)?,
                bank(self, "up", F, D)?,
                bank(self, "down", D, F)?,
            ],
            router: self.dense(&key("ffn_gate_inp"), experts, D)?,
            bias: self.vector(
                &if gguf {
                    format!("blk.{i}.exp_probs_b.bias")
                } else {
                    format!("layers.{i}.ffn.gate.bias")
                },
                &[experts],
            )?,
            shared: [
                self.dense(&key("ffn_gate_shexp"), F, D)?,
                self.dense(&key("ffn_up_shexp"), F, D)?,
                self.dense(&key("ffn_down_shexp"), D, F)?,
            ],
            attn: hc(self, "attn")?,
            ffn: hc(self, "ffn")?,
            qa: self.dense(&key("attn_q_a"), 1280, D)?,
            qb: self.dense(&key("attn_q_b"), 32768, 1280)?,
            qn: self.vector(&key("attn_q_a_norm"), &[1280])?,
            kv: self.dense(&key("attn_kv"), 512, D)?,
            kn: self.vector(&key("attn_kv_a_norm"), &[512])?,
            sink: self.vector(&key("attn_sinks"), &[64])?,
            oa: self.dense(&key("attn_output_a"), 8192, 4096)?,
            ob: self.dense(&key("attn_output_b"), D, 8192)?,
            compressor: if !draft && KV_SOURCES.contains(&i) {
                Some(Compressor {
                    kv: self.dense(&key("attn_compressor_kv"), 512, D)?,
                    gate: if i < 20 {
                        Some(self.dense(&key("attn_compressor_gate"), 512, D)?)
                    } else {
                        None
                    },
                    norm: self.vector(&key("attn_compressor_norm"), &[512])?,
                    index: self.dense(&key("indexer.attn_k"), 128, 512)?,
                    index_norm: self.vector(&key("indexer.k_norm"), &[128])?,
                })
            } else {
                None
            },
            index: if !draft && index_source(i) {
                Some((
                    self.dense(&key("indexer.attn_q_b"), 4096, 1280)?,
                    self.dense(&key("indexer.proj"), 32, D)?,
                ))
            } else {
                None
            },
            engram: if !draft && matches!(i, 1 | 14) {
                Some(Engram {
                    kind: self
                        .w
                        .tensors
                        .get(&key("engram_embd"))
                        .map_or(100, |r| r.kind as u32),
                    kv: self.dense(&key("engram_kv"), 5 * D, 6144)?,
                    gate: self.vector(&key("engram_gate"), &[4, D])?,
                })
            } else {
                None
            },
        })
    }
}

// One per physical token: a local key for each layer, three half-rate
// compressor pairs and four sets of shared keys and index keys.
pub fn page_bytes(layers: usize) -> usize {
    let sources = KV_SOURCES.iter().filter(|&&i| i < layers).count();
    BLOCK_SIZE * 4 * (layers * 512 + sources.min(3) * 512 + sources * (512 + 128))
}

struct Keys {
    pair: Option<Buffer>,
    kv: Buffer,
    index: Buffer,
}
struct Work {
    order: Buffer,
    h: Buffer,
    a: Buffer,
    f: Buffer,
    x: Buffer,
    eg: Buffer,
    eg_kv: Buffer,
    qr: Buffer,
    q: Buffer,
    kv: Buffer,
    ck: Buffer,
    cg: Buffer,
    ik: Buffer,
    iq: Buffer,
    iw: Buffer,
    scores: Buffer,
    candidates: Buffer,
    pick: Buffer,
    out: Buffer,
    z: Buffer,
    y: Buffer,
    router: Buffer,
    ids: Buffer,
    weights: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
    shared_gate: Buffer,
    shared_up: Buffer,
}
impl Work {
    fn new(dev: &metal::Device) -> Self {
        let alloc = |n: usize| dev.new_buffer((4 * n) as u64, SHARED);
        Self {
            order: upload(dev, bytemuck::cast_slice(&[0u32, 1, 2, 3, 4, 5, 6, 7])),
            h: alloc(4 * D),
            a: alloc(25),
            f: alloc(25),
            x: alloc(D),
            eg: alloc(6144),
            eg_kv: alloc(5 * D),
            qr: alloc(1280),
            q: alloc(QUERY_SIZE),
            kv: alloc(512),
            ck: alloc(512),
            cg: alloc(512),
            ik: alloc(128),
            iq: alloc(4096),
            iw: alloc(32),
            scores: alloc(MAX_CONTEXT),
            candidates: alloc(CANDIDATE_BLOCKS),
            pick: alloc(512),
            out: alloc(32768),
            z: alloc(8192),
            y: alloc(D),
            router: alloc(E),
            ids: alloc(K),
            weights: alloc(K),
            gate: alloc(K * F),
            up: alloc(K * F),
            down: alloc(K * D),
            shared_gate: alloc(F),
            shared_up: alloc(F),
        }
    }
    fn norm(&self, p: &Pass<'_>, v: &Buffer, scale: &Buffer, n: usize) -> Result<()> {
        p.run("norm", 1, 256, &[v, scale, &self.f, v], &[n as u32, 0])
    }
    fn mix(&self, p: &Pass<'_>, hc: &Hc, pre: &Buffer, mix: &Buffer) -> Result<()> {
        p.run(
            "norm",
            1,
            256,
            &[&self.h, &hc.norm, pre, &self.x],
            &[D as u32, 1],
        )?;
        p.run("project", 25, 256, &[&self.h, &hc.projection, mix], &[])?;
        p.run("sinkhorn", 1, 32, &[mix, &hc.bias, &hc.scale], &[])
    }
    fn post(&self, p: &Pass<'_>, routes: usize) -> Result<()> {
        p.run(
            "post",
            D / 256,
            256,
            &[
                &self.h,
                if routes > 0 { &self.f } else { &self.a },
                &self.y,
                &self.down,
                &self.weights,
            ],
            &[routes as u32],
        )
    }

    fn inject(&self, p: &Pass<'_>, e: &Engram, rows: EngramRows) -> Result<()> {
        let EngramRows::Host(_, packet) = rows else {
            bail!("expected host Engram rows on unified memory")
        };
        let data = upload(p.dev, packet.as_slice().as_flattened());
        p.run("rows", 24, 256, &[&data, &self.eg], &[e.kind])?;
        e.kv.mv(p, &self.eg, &self.eg_kv)?;
        p.run("inject", 4, 256, &[&self.h, &self.eg_kv, &e.gate], &[])
    }

    // One Work is used for all layers of a single token, even when expert
    // staging splits the forward pass across multiple command buffers.
    fn rank(
        &self,
        p: &Pass<'_>,
        index: &Buffer,
        pages: &Buffer,
        layer: usize,
        n: usize,
        ratio: u32,
    ) -> Result<()> {
        let restricted = layer > LAST_COMPRESSOR && n > CANDIDATE_SPAN;
        // Blocks are chronological and the newest is always present. Its
        // unfilled tail may contain stale KV from an earlier request.
        let count = if restricted {
            CANDIDATE_SPAN - BLOCK_WIDTH + (n - 1) % BLOCK_WIDTH + 1
        } else {
            n
        };
        p.run(
            "rank",
            count,
            32,
            &[
                &self.iq,
                &self.iw,
                index,
                pages,
                &self.scores,
                &self.candidates,
            ],
            &[ratio, restricted as u32],
        )?;
        p.run(
            "select",
            1,
            256,
            &[&self.scores, &self.pick, &self.candidates],
            &[count as u32, restricted as u32],
        )?;
        if layer == LAST_COMPRESSOR && n > CANDIDATE_SPAN {
            // q is unused until the following q_b projection. The shortlist
            // is separate from this layer's global top 512.
            const { assert!(MAX_CONTEXT.div_ceil(BLOCK_WIDTH) <= QUERY_SIZE) };
            p.run(
                "shortlist",
                1,
                256,
                &[&self.scores, &self.q, &self.candidates],
                &[n as u32, CANDIDATE_BLOCKS as u32],
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        p: &Pass<'_>,
        l: &Layer,
        window: &Buffer,
        keys: Option<&Keys>,
        pages: &Buffer,
        pos: u32,
        slot: u32,
        layer: usize,
    ) -> Result<()> {
        let ratio = if layer < 2 {
            0
        } else if layer < LAST_COMPRESSOR {
            2
        } else {
            1
        };
        self.mix(p, &l.attn, &self.f, &self.a)?;
        l.qa.mv(p, &self.x, &self.qr)?;
        self.norm(p, &self.qr, &l.qn, 1280)?;
        l.kv.mv(p, &self.x, &self.kv)?;
        self.norm(p, &self.kv, &l.kn, 512)?;
        p.run(
            "rope",
            2,
            256,
            &[&self.kv, window],
            &[0, pos, ratio, slot * 512],
        )?;
        if let Some(c) = &l.compressor {
            let keys = keys.context("missing compressor history")?;
            c.kv.mv(p, &self.x, &self.ck)?;
            if let Some(gate) = &c.gate {
                gate.mv(p, &self.x, &self.cg)?;
                p.run(
                    "pair",
                    2,
                    256,
                    &[
                        &self.ck,
                        &self.cg,
                        keys.pair.as_ref().context("missing pair")?,
                    ],
                    &[slot, pos % 2],
                )?;
            }
            if (pos + 1) % ratio == 0 {
                let start = pos + 1 - ratio;
                self.norm(p, &self.ck, &c.norm, 512)?;
                p.run(
                    "rope",
                    2,
                    256,
                    &[&self.ck, &keys.kv],
                    &[1, start, 1, slot * 512],
                )?;
                c.index.mv(p, &self.ck, &self.ik)?;
                self.norm(p, &self.ik, &c.index_norm, 128)?;
                p.run(
                    "rope",
                    1,
                    128,
                    &[&self.ik, &keys.index],
                    &[2, start, 1, slot * 128],
                )?;
            }
        }
        if let Some((iq, iw)) = &l.index {
            let n = (pos + 1) / ratio;
            if n > 512 {
                iq.mv(p, &self.qr, &self.iq)?;
                iw.mv(p, &self.x, &self.iw)?;
                p.run("rope", 16, 256, &[&self.iq, &self.iq], &[2, pos, 1, 0])?;
                self.rank(
                    p,
                    &keys.context("missing index history")?.index,
                    pages,
                    layer,
                    n as usize,
                    ratio,
                )?;
            }
        }
        l.qb.mv(p, &self.qr, &self.q)?;
        p.run("rope", 128, 256, &[&self.q, &self.q], &[3, pos, ratio, 0])?;
        p.run(
            "attention",
            64,
            256,
            &[
                &self.q,
                window,
                keys.map_or(window, |k| &k.kv),
                pages,
                &self.pick,
                &l.sink,
                &self.out,
            ],
            &[pos, ratio, 0, 0],
        )?;
        l.oa.grouped(p, &self.out, &self.z, 0, 8)?;
        l.ob.mv(p, &self.z, &self.y)?;
        self.post(p, 0)?;
        self.mix(p, &l.ffn, &self.a, &self.f)
    }

    fn route(&self, p: &Pass<'_>, l: &Layer) -> Result<()> {
        l.router.mv(p, &self.x, &self.router)?;
        p.run(
            "route",
            1,
            512,
            &[&self.router, &l.bias, &self.ids, &self.weights],
            &[l.router.0.n as u32],
        )?;
        l.shared[0].mv(p, &self.x, &self.shared_gate)?;
        l.shared[1].mv(p, &self.x, &self.shared_up)?;
        p.run(
            "glu",
            F / 256,
            256,
            &[&self.shared_gate, &self.shared_up],
            &[],
        )?;
        l.shared[2].mv(p, &self.shared_gate, &self.y)
    }
    fn moe<'a>(
        &self,
        mut p: Pass<'a>,
        l: &Layer,
        queue: &'a CommandQueue,
        staging: &[Buffer; 3],
    ) -> Result<Pass<'a>> {
        self.route(&p, l)?;
        if l.banks[0].resident.is_none() {
            let (dev, order) = (p.dev, p.order);
            p.finish()?;
            // The router finished writing all route IDs before this read.
            let ids = unsafe {
                std::slice::from_raw_parts(self.ids.contents().cast::<u32>(), l.routes())
            };
            for (bank, buf) in l.banks.iter().zip(staging) {
                bank.stage(ids, buf)?;
            }
            p = Pass::new(dev, queue, order);
        }
        self.routed(&p, &l.banks, l.router.0.n, l.routes(), staging)?;
        self.post(&p, l.routes())?;
        Ok(p)
    }

    // Each projection has its own packing. Staging changes the expert
    // indices to route order but preserves each bank's original row stride.
    fn routed(
        &self,
        p: &Pass<'_>,
        banks: &[Bank; 3],
        experts: usize,
        routes: usize,
        staging: &[Buffer; 3],
    ) -> Result<()> {
        let mv = |j: usize, x: &Buffer, y: &Buffer| {
            let b = &banks[j];
            let (w, n, ids) = match &b.resident {
                Some(w) => (w, experts, &self.ids),
                None => (&staging[j], routes, &self.order),
            };
            b.matrix.apply(p, w, x, y, 0, routes, n, ids, j != 2)
        };
        mv(0, &self.x, &self.gate)?;
        mv(1, &self.x, &self.up)?;
        p.run("glu", routes * F / 256, 256, &[&self.gate, &self.up], &[])?;
        mv(2, &self.gate, &self.down)
    }
}

pub struct Output {
    tensor: Tensor,
    data: Arc<Buffer>,
}
impl Output {
    pub fn into_tensor(self) -> Tensor {
        self.tensor
    }
}

pub struct Decoder {
    pub max_context: usize,
    pub num_blocks: usize,
    pub kv_bytes: usize,
    dev: MetalDevice,
    queue: CommandQueue,
    embedding: Dense,
    head: Dense,
    norm: Buffer,
    layers: Vec<Layer>,
    windows: Vec<Buffer>,
    keys: Vec<Keys>,
    work: Work,
    staging: [Buffer; 3],
    draft: Option<Draft>,
    counters: [u64; 3],
}

fn expert_count(w: &Weights) -> Result<usize> {
    // The companion config.json describes the original unpruned model.
    // The GGUF's router and all three banks must agree on the actual width.
    let n = *w
        .tensors
        .get("blk.0.ffn_gate_inp.weight")
        .and_then(|r| r.shape.first())
        .context("missing V4.1 router")?;
    ensure!(matches!(n, 192 | E), "expected 192 or 384 experts, got {n}");
    if let Some(v) = w.metadata.get("deepseek41.expert_count") {
        ensure!(v.to_u64()? == n as u64, "inconsistent GGUF expert count");
    }
    if let Some(v) = w.metadata.get("deepseek41.expert_used_count") {
        ensure!(v.to_u64()? == K as u64, "expected six routed experts");
    }
    Ok(n)
}

impl Decoder {
    pub fn new_with_progress(
        w: &Weights,
        plan: &Plan,
        device: &Device,
        mut progress: impl FnMut(usize),
    ) -> Result<Self> {
        ensure!(
            w.gguf && (w.draft.is_none() || plan.layers >= DSPARK_TAPS),
            "Metal requires a GGUF backbone and the final target layers for DSpark"
        );
        ensure!(
            plan.layers > 0 && plan.local_layers == (0..plan.layers),
            "expected one Metal device"
        );
        ensure!(
            (1..=MAX_CONTEXT).contains(&plan.max_context)
                && (1..=4).contains(&plan.parallelism)
                && plan.num_blocks == plan.max_context.div_ceil(BLOCK_SIZE) * plan.parallelism,
            "invalid V4.1 Metal plan"
        );
        let dev = device.as_metal_device()?.clone();
        let d = dev.device();
        let budget = match plan.vram_mib {
            Some(mib) => mib.checked_mul(MIB).context("Metal budget overflow")?,
            None => d.recommended_max_working_set_size() as usize,
        };
        let mut loader = Loader {
            w,
            dev: d,
            experts: expert_count(w)?,
            bytes: 0,
            budget,
        };
        let embedding = loader.dense("token_embd.weight", V, D)?;
        ensure!(
            matches!(embedding.0.kind, 0 | 1 | 30 | 8 | 12..=14 | 20),
            "unsupported token embedding"
        );
        let head = loader.dense("output.weight", V, D)?;
        let norm = loader.vector("output_norm.weight", &[D])?;
        let mut layers = Vec::new();
        for i in 0..plan.layers {
            layers.push(
                loader
                    .layer(i)
                    .with_context(|| format!("loading Metal layer {i}"))?,
            );
            progress(i + 1);
        }
        let mut draft = w
            .draft
            .as_deref()
            .map(|weights| {
                let mut aux = Loader {
                    w: weights,
                    dev: d,
                    experts: 128,
                    bytes: loader.bytes,
                    budget,
                };
                let draft = DraftWeights::load(&mut aux)?;
                loader.bytes = aux.bytes;
                Ok::<_, anyhow::Error>(draft)
            })
            .transpose()?;
        let stage: [usize; 3] = std::array::from_fn(|j| {
            layers
                .iter()
                .chain(draft.iter().flat_map(|ds| ds.layers.iter()))
                .map(|l| l.routes() * l.banks[j].matrix.bytes)
                .max()
                .unwrap()
        });
        // Reserve space for the six-expert staging area even when most
        // layers fit. Leave 64 MiB for per-position scratch and logits.
        let fixed = loader.bytes + stage.iter().sum::<usize>() + 64 * MIB;
        let page = page_bytes(plan.layers)
            + if draft.is_some() {
                BLOCK_SIZE * 3 * 512 * 4
            } else {
                0
            };
        let available = budget.saturating_sub(fixed);
        let capacity = available / page / plan.parallelism;
        ensure!(
            capacity > 0,
            "insufficient Metal budget for dense weights, staging and KV"
        );
        let num_blocks = plan.num_blocks.min(capacity * plan.parallelism);
        ensure!(
            plan.auto_context || num_blocks == plan.num_blocks,
            "requested V4.1 KV exceeds Metal budget"
        );
        let tokens = num_blocks * BLOCK_SIZE;
        ensure!(
            (tokens * 512 * 4) as u64 <= d.max_buffer_length(),
            "V4.1 KV buffer too large for Metal"
        );
        let max_context = plan.max_context.min(tokens / plan.parallelism);
        let kv_bytes = num_blocks * page;
        let mut remaining = available - kv_bytes;
        let mut resident = 0;
        // Draft layers are reused five times per proposal. Prefer to keep
        // these banks resident before filling the rest with target layers.
        for l in draft
            .iter_mut()
            .flat_map(|ds| ds.layers.iter_mut())
            .chain(layers.iter_mut())
        {
            let n = l.router.0.n;
            let bytes: usize = l.banks.iter().map(|b| b.matrix.bytes * n).sum();
            if plan.demand_experts
                || bytes > remaining
                || l.banks
                    .iter()
                    .any(|b| (b.matrix.bytes * n) as u64 > d.max_buffer_length())
            {
                continue;
            }
            for b in &mut l.banks {
                let buf = match &b.data {
                    BankData::Packed(data) => upload(d, data.bytes()),
                    BankData::Original(_) => {
                        let buf = d.new_buffer((b.matrix.bytes * n) as u64, SHARED);
                        b.stage(&(0..n as u32).collect::<Vec<_>>(), &buf)?;
                        buf
                    }
                };
                b.resident = Some(buf);
            }
            remaining -= bytes;
            resident += 1;
        }
        let count = layers.len() + draft.as_ref().map_or(0, |ds| ds.layers.len());
        eprintln!("V4.1 Metal: {} experts, {resident}/{count} resident layers, {} MiB KV, context {max_context}",loader.experts,kv_bytes/MIB);
        let draft = draft.map(|ds| Draft::new(ds, d, tokens));
        let pool = |width: usize| d.new_buffer((tokens * width * 4) as u64, SHARED);
        let windows = (0..plan.layers).map(|_| pool(512)).collect();
        let keys = KV_SOURCES
            .into_iter()
            .filter(|&i| i < plan.layers)
            .map(|i| Keys {
                pair: (i < 20).then(|| pool(512)),
                kv: pool(512),
                index: pool(128),
            })
            .collect();
        Ok(Self {
            max_context,
            num_blocks,
            kv_bytes,
            queue: d.new_command_queue(),
            work: Work::new(d),
            staging: stage.map(|n| d.new_buffer(n as u64, SHARED)),
            dev,
            embedding,
            head,
            norm,
            layers,
            windows,
            keys,
            draft,
            counters: [0; 3],
        })
    }
    pub fn logits(&self, rows: usize) -> Result<Output> {
        let count = rows.checked_mul(V).context("logit size overflow")?;
        ensure!(
            count > 0
                && count <= u32::MAX as usize
                && count as u64 * 4 <= self.dev.device().max_buffer_length()
        );
        let data = Arc::new(self.dev.device().new_buffer((count * 4) as u64, SHARED));
        let storage = MetalStorage::new(data.clone(), self.dev.clone(), count, DType::F32);
        Ok(Output {
            tensor: Tensor::from_storage(Storage::Metal(storage), (rows, V))?,
            data,
        })
    }
    pub fn stats(&self) -> Result<[u64; 3]> {
        Ok(self.counters)
    }
    pub fn prefill_width(&self, remaining: usize) -> usize {
        remaining.min(8)
    }
    // Unified memory uses the runner's packed host row cache.
    pub fn cached_rows(&self, _: EngramKey) -> Option<EngramRows> {
        None
    }
    pub fn restore_prefix(&mut self, position: usize, pages: &[u32]) -> Result<()> {
        // All histories are physical pages, including the compressor halves.
        self.validate(position, pages)
    }
    fn validate(&self, position: usize, pages: &[u32]) -> Result<()> {
        ensure!(
            position < self.max_context
                && pages
                    .get(..=position / BLOCK_SIZE)
                    .is_some_and(|used| used.iter().all(|&id| (id as usize) < self.num_blocks)),
            "invalid V4.1 Metal position or page"
        );
        Ok(())
    }

    pub fn forward(
        &mut self,
        tokens: &[Token<'_>],
        _is_prefill: bool,
        input: Option<&Tensor>,
        output: &mut Output,
        mut rows: impl FnMut(usize, usize) -> Result<EngramRows>,
    ) -> Result<()> {
        ensure!(input.is_none(), "Metal does not support split V4.1 stages");
        for (row, token) in tokens.iter().enumerate() {
            self.validate(token.position, token.pages)?;
            ensure!(
                (token.id as usize) < V && token.output.is_none_or(|i| i < output.tensor.dims()[0]),
                "invalid V4.1 token or output"
            );
            autoreleasepool(|| self.step(token, output, |li| rows(row, li)))?;
        }
        Ok(())
    }
    fn step(
        &mut self,
        t: &Token<'_>,
        out: &Output,
        mut rows: impl FnMut(usize) -> Result<EngramRows>,
    ) -> Result<()> {
        let w = &self.work;
        let dev = self.dev.device();
        let pos = t.position;
        let used = &t.pages[..=pos / BLOCK_SIZE];
        let pages = upload(dev, bytemuck::cast_slice(used));
        let slot = used[pos / BLOCK_SIZE] * BLOCK_SIZE as u32 + (pos % BLOCK_SIZE) as u32;
        let new_pass = || Pass::new(dev, &self.queue, &w.order);
        let mut p = new_pass();
        p.run(
            "embed",
            D / 256,
            256,
            &[&self.embedding.1, &w.h, &w.f],
            &[self.embedding.0.kind as u32, t.id],
        )?;
        for (i, l) in self.layers.iter().enumerate() {
            if let Some(ds) = &self.draft {
                let first = self.layers.len() - DSPARK_TAPS;
                if i >= first {
                    ds.tap(&p, w, i - first)?;
                }
            }
            if let Some(e) = &l.engram {
                w.inject(&p, e, rows(usize::from(i == 14))?)?;
            }
            let keys = i.checked_sub(2).map(|n| &self.keys[(n / 6).min(3)]);
            w.attention(&p, l, &self.windows[i], keys, &pages, pos as u32, slot, i)?;
            p = w.moe(p, l, &self.queue, &self.staging)?;
            self.counters[0] += K as u64;
            if l.banks[0].resident.is_none() {
                self.counters[1] += K as u64;
            }
        }
        if let Some(ds) = &self.draft {
            ds.context(&p, w, pos as u32, slot)?;
        }
        if let Some(index) = t.output {
            p.run(
                "norm",
                1,
                256,
                &[&w.h, &self.norm, &w.f, &w.x],
                &[D as u32, 1],
            )?;
            self.head.grouped(&p, &w.x, &out.data, index * V, 1)?;
        }
        p.finish()
    }
}

#[cfg(test)]
#[path = "metal_tests.rs"]
mod tests;

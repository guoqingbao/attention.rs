//! Checkpoint ranges and scheduler inputs shared by V4.1 backends.
use anyhow::{bail, ensure, Context, Result};
use candle_core::quantized::{gguf_file::Value, GgmlDType as G};
use memmap2::Mmap;
use std::{collections::HashMap, ops::Range, sync::Arc};

pub(super) const D: usize = 5120;
pub(super) const V: usize = 129280;
pub(super) const E: usize = 384;
pub(super) const F: usize = 2304;
pub(super) const MIB: usize = 1 << 20;

#[cfg(feature = "cuda")]
pub const MAX_CONTEXT: usize = 1024 * 1024;
#[cfg(not(feature = "cuda"))]
pub const MAX_CONTEXT: usize = 128 * 1024;

// V4.1's compressor and Engram layout is independent of backbone depth.
// After the final compressor, every fourth layer reranks its shared keys.
pub const KV_SOURCES: [usize; 4] = [2, 8, 14, 20];
pub const LAST_COMPRESSOR: usize = KV_SOURCES[3];
pub const ENGRAM_LAYERS: [usize; 2] = [1, 14];
pub const DSPARK_TAPS: usize = 3;

// Extended packed formats supported by the shared GGUF kernels. The
// DeepSeek backend uses the same wire type and block layout as Candle.
pub(super) fn extended_expert_dtype(kind: i32) -> Option<G> {
    match kind {
        34 => Some(G::TQ1_0),
        35 => Some(G::TQ2_0),
        39 => Some(G::MXFP4),
        40 => Some(G::NVFP4),
        41 => Some(G::Q1_0),
        42 => Some(G::Q2_0),
        43 => Some(G::F8_E4M3),
        143 => Some(G::PTQ1_0),
        _ => None,
    }
}

pub fn index_source(layer: usize) -> bool {
    KV_SOURCES.contains(&layer) || (layer > LAST_COMPRESSOR && (layer - LAST_COMPRESSOR) % 4 == 0)
}

#[derive(Clone)]
pub struct Plan {
    pub auto_context: bool,
    pub local_layers: Range<usize>,
    pub max_context: usize,
    pub layers: usize,
    pub num_blocks: usize,
    pub parallelism: usize,
    pub demand_experts: bool,
    pub cpu_expert_threads: Option<usize>,
    pub cpu_draft_threads: Option<usize>,
    pub vram_mib: Option<usize>,
    pub engram_cache_mib: Option<usize>,
    pub prefill_rows: Option<usize>,
    pub uncached_single: bool,
}
pub type EngramPacket = [[u8; 272]; 24];
// A full packet is uniquely identified by the table and the last four
// normalized token IDs. The host directory lets a hit skip CPU row reads.
pub type EngramKey = [u32; 5];
pub enum EngramRows {
    Host(EngramKey, Box<EngramPacket>),
    Cached(EngramKey, Arc<usize>),
}

#[derive(Clone)]
pub struct Raw {
    pub data: Arc<Mmap>,
    pub range: Range<usize>,
    pub(super) kind: i32,
    pub(super) shape: Vec<usize>,
}
impl Raw {
    pub fn bytes(&self) -> &[u8] {
        &self.data[self.range.clone()]
    }
}
#[derive(Default)]
pub struct Weights {
    pub(super) tensors: HashMap<String, Raw>,
    pub metadata: HashMap<String, Value>,
    pub gguf: bool,
    pub draft: Option<Box<Weights>>,
}

impl Weights {
    pub fn insert_gguf(
        &mut self,
        name: String,
        data: Arc<Mmap>,
        start: usize,
        shape: Vec<usize>,
        ty: G,
    ) -> Result<()> {
        let kind = match ty {
            G::F32 => 0,
            G::F16 => 1,
            G::BF16 => 30,
            G::Q8_0 => 8,
            G::Q2K => 10,
            G::Q3K => 11,
            G::Q4K => 12,
            G::Q5K => 13,
            G::Q6K => 14,
            G::IQ2_XXS => 16,
            G::IQ2_XS => 17,
            G::IQ3_XXS => 18,
            G::IQ1_S => 19,
            G::IQ4_NL => 20,
            G::IQ3_S => 21,
            G::IQ4_XS => 23,
            G::IQ2_S => 22,
            G::IQ1_M => 29,
            ty if ty.is_extended_gguf() => ty.to_u32() as i32,
            _ => bail!("unsupported {ty:?} in {name}"),
        };

        let elems = shape
            .iter()
            .try_fold(1usize, |x, &n| x.checked_mul(n))
            .context("GGUF shape overflow")?;
        ensure!(
            elems % ty.block_size() == 0,
            "incomplete GGUF block in {name}"
        );
        let n = (elems / ty.block_size())
            .checked_mul(ty.type_size())
            .context("GGUF size overflow")?;
        ensure!(
            start <= data.len() && n <= data.len() - start,
            "truncated {name}"
        );
        ensure!(!self.tensors.contains_key(&name), "duplicate {name}");
        self.tensors.insert(
            name,
            Raw {
                data,
                range: start..start + n,
                kind,
                shape,
            },
        );
        Ok(())
    }
    pub fn insert_mxfp4(
        &mut self,
        name: String,
        data: Arc<Mmap>,
        start: usize,
        shape: Vec<usize>,
    ) -> Result<()> {
        ensure!(shape == [128, F, D] || shape == [128, D, F]);
        let end = start
            .checked_add(128 * F * D * 17 / 32)
            .context("MXFP4 overflow")?;
        ensure!(end <= data.len() && !self.tensors.contains_key(&name));
        self.tensors.insert(
            name,
            Raw {
                data,
                range: start..end,
                kind: 39,
                shape,
            },
        );
        Ok(())
    }

    pub(super) fn original_expert(&self, i: usize, j: usize, e: usize) -> Result<(&Raw, &Raw)> {
        let (n, c) = if j == 2 { (D, F) } else { (F, D) };
        let k = format!("layers.{i}.ffn.experts.{e}.w{}", [1, 3, 2][j]);
        let w = self.get(&format!("{k}.weight"), &[n, c / 2])?;
        let sc = self.get(&format!("{k}.scale"), &[n, c / 32])?;
        ensure!(w.kind == 101 && sc.kind == 102);
        Ok((w, sc))
    }

    pub fn insert_original(
        &mut self,
        name: String,
        data: Arc<Mmap>,
        range: Range<usize>,
        shape: Vec<usize>,
        dtype: &str,
    ) -> Result<()> {
        let (kind, elem) = match dtype {
            "F32" => (0, 4usize),
            "BF16" => (30, 2),
            "F8_E4M3" => (100, 1),
            "I8" => (101, 1),
            "F8_E8M0" => (102, 1),
            _ => return Ok(()),
        };
        ensure!(range.start <= range.end && range.end <= data.len());
        ensure!(
            shape.iter().try_fold(elem, |x, &n| x.checked_mul(n)) == Some(range.len()),
            "invalid shape of {name}"
        );
        self.tensors.insert(
            name,
            Raw {
                data,
                range,
                kind,
                shape,
            },
        );
        Ok(())
    }
    pub(super) fn get(&self, k: &str, dims: &[usize]) -> Result<&Raw> {
        let r = self
            .tensors
            .get(k)
            .with_context(|| format!("missing tensor {k}"))?;
        ensure!(
            r.shape == dims,
            "{k} shape {:?}, expected {dims:?}",
            r.shape
        );
        Ok(r)
    }
    pub fn packed_table(&self, i: usize, rows: usize) -> Result<Option<Raw>> {
        let Some(r) = self.tensors.get(&format!("blk.{i}.engram_embd.weight")) else {
            return Ok(None);
        };
        ensure!(
            r.shape == [rows, 256] && matches!(r.kind, 8 | 20),
            "invalid packed Engram layer {i}"
        );
        Ok(Some(r.clone()))
    }
    pub fn table(&self, i: usize, rows: usize, scale: bool) -> Result<Raw> {
        let suffix = if scale { "scale" } else { "weight" };
        let r = self.get(
            &format!("layers.{i}.engram.embed.{suffix}"),
            &[rows, if scale { 8 } else { 256 }],
        )?;
        ensure!(r.kind == if scale { 102 } else { 100 });
        Ok(r.clone())
    }
}

pub const BLOCK_SIZE: usize = 64;
pub struct Token<'a> {
    pub position: usize,
    pub id: u32,
    pub pages: &'a [u32],
    /// Row of the batch logits to project, only at the end of a query.
    pub output: Option<usize>,
    /// Further positions guaranteed in this uncached query. Must be zero
    /// when prefix pages may be reused or intermediate logits are needed.
    pub uncached_following: usize,
}

#[cfg(test)]
pub(super) fn packed_expert_fixture(ty: G, count: usize) -> Vec<u8> {
    let mut bytes = vec![0; count / ty.block_size() * ty.type_size()];
    for (i, block) in bytes.chunks_exact_mut(ty.type_size()).enumerate() {
        for (j, byte) in block.iter_mut().enumerate() {
            *byte = (23 * i + 71 * j + i / 7) as u8;
        }
        let scale = if i % 3 == 1 { [0, 0xb4] } else { [0, 0x38] };
        let len = block.len();
        match ty {
            G::Q1_0 | G::Q2_0 => block[..2].copy_from_slice(&scale),
            G::TQ1_0 | G::TQ2_0 | G::PTQ1_0 => block[len - 2..].copy_from_slice(&scale),
            G::MXFP4 => block[0] = 124 + (i % 4) as u8,
            G::NVFP4 => block[..4].copy_from_slice(&[0x28, 0x30, 0x38, 0x40]),
            G::F8_E4M3 => block[0] &= 0xbf,
            _ => unreachable!(),
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extended_expert_formats_preserve_packed_ranges() -> Result<()> {
        for (id, ty, qk, size) in [
            (34, G::TQ1_0, 256, 54),
            (35, G::TQ2_0, 256, 66),
            (39, G::MXFP4, 32, 17),
            (40, G::NVFP4, 64, 36),
            (41, G::Q1_0, 128, 18),
            (42, G::Q2_0, 64, 18),
            (43, G::F8_E4M3, 1, 1),
            (143, G::PTQ1_0, 128, 28),
        ] {
            assert_eq!(extended_expert_dtype(id), Some(ty));
            assert_eq!((ty.block_size(), ty.type_size()), (qk, size));
            let data = packed_expert_fixture(ty, 2 * qk);
            let mut map = memmap2::MmapMut::map_anon(13 + data.len())?;
            map[13..].copy_from_slice(&data);
            let map = Arc::new(map.make_read_only()?);
            let mut weights = Weights::default();
            weights.insert_gguf("bank".into(), map.clone(), 13, vec![2, 1, qk], ty)?;
            let raw = weights.get("bank", &[2, 1, qk])?;
            assert_eq!(raw.kind, id);
            assert_eq!(raw.bytes(), data.as_slice());
            assert!(weights
                .insert_gguf("truncated".into(), map, 14, vec![2, 1, qk], ty)
                .is_err());
        }
        assert!(extended_expert_dtype(999).is_none());
        Ok(())
    }
}

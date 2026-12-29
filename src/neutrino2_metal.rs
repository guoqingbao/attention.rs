//! Metal entry points for Neutrino2. Reject the unsupported backend before
//! loading the checkpoint or allocating the cache.
use candle_core::{Device, Result, Tensor};

fn unsupported<T>() -> Result<T> {
    candle_core::bail!("attention.rs: Neutrino2 trellis, convolution and relative attention kernels are not yet available on Metal")
}
pub fn ensure_supported(_: &Device) -> Result<()> {
    unsupported()
}
pub struct Rotation;
impl Rotation {
    pub fn new(_: Tensor, _: Tensor) -> Result<Self> {
        unsupported()
    }
}
#[derive(Clone)]
pub struct Trellis;
impl Trellis {
    pub fn new(_: Tensor, _: &[(u32, u32)], _: Tensor, _: Tensor, _: Rotation) -> Result<Self> {
        unsupported()
    }
    pub fn with_int_lut(self, _: Tensor) -> Result<Self> {
        unsupported()
    }
    pub fn forward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor> {
        unsupported()
    }
}
pub fn situ(_: &Tensor, _: &Tensor) -> Result<Tensor> {
    unsupported()
}
pub fn kv_conv(
    _: &Tensor,
    _: &Tensor,
    _: &[Tensor],
    _: &[Tensor],
    _: &Tensor,
    _: &Tensor,
    _: &Tensor,
) -> Result<(Tensor, Tensor)> {
    unsupported()
}
pub fn post_conv(
    _: &Tensor,
    _: &Tensor,
    _: &Tensor,
    _: Option<&Tensor>,
    _: bool,
) -> Result<Tensor> {
    unsupported()
}
pub fn softcap(_: &Tensor) -> Result<Tensor> {
    unsupported()
}
pub fn fused_sigmoid_topk(_: &Tensor, _: Option<&Tensor>, _: usize) -> Result<(Tensor, Tensor)> {
    unsupported()
}
pub struct Pages;
impl Pages {
    pub fn decode(_: &Tensor, _: &Tensor, _: &Tensor, _: usize) -> Result<Self> {
        unsupported()
    }
    pub fn new(_: &Tensor, _: &[u32], _: usize, _: usize) -> Result<Self> {
        unsupported()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &(Tensor, Tensor),
        _: bool,
    ) -> Result<Tensor> {
        unsupported()
    }
}
pub fn control(_: &Tensor, _: &Tensor, _: &Tensor, _: &Tensor, _: &Tensor) -> Result<Tensor> {
    unsupported()
}
pub fn mix(_: &[Tensor], _: &Tensor, _: &Tensor) -> Result<Vec<Tensor>> {
    unsupported()
}
pub fn normalize_heads(
    _: &Tensor,
    _: &Tensor,
    _: &Tensor,
    _: &Tensor,
    _: &Tensor,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    unsupported()
}

// MambaCache: manages per-sequence conv and recurrent states for Mamba/GDN layers
//
// For hybrid models (e.g., Qwen3.5), GatedDeltaNet layers require:
// - conv_state:  [max_batch, d_conv, conv_kernel_size - 1] per GDN layer
// - recurrent_state:
//   - All backends: [max_batch, num_heads, key_head_dim, value_head_dim]
//
// The cache uses slot-based indexing: each sequence is assigned a slot index,
// and states are updated in-place during forward passes.

use candle_core::{DType, Device, IndexOp, Result, Tensor};
use std::collections::{HashMap, HashSet, VecDeque};

#[cfg(feature = "metal")]
use candle_core::backend::BackendStorage;
#[cfg(feature = "metal")]
use metal_kernels;

const CPU_PREFIX_CACHE_CAPACITY_MULTIPLIER: usize = 4;
const CPU_PREFIX_CACHE_EVICT_PERCENT: usize = 10;

#[cfg(any(feature = "cuda", feature = "metal"))]
#[derive(Debug, Clone)]
struct ScatterRowsUpdate {
    slots: Tensor,
}

#[cfg(any(feature = "cuda", feature = "metal"))]
impl candle_core::InplaceOp2 for ScatterRowsUpdate {
    fn name(&self) -> &'static str {
        "mamba-scatter-rows-update"
    }

    fn cpu_fwd(
        &self,
        _: &mut candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
    ) -> Result<()> {
        candle_core::bail!("mamba-scatter-rows-update is CUDA only")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        dst: &mut candle_core::CudaStorage,
        dst_layout: &candle_core::Layout,
        src: &candle_core::CudaStorage,
        src_layout: &candle_core::Layout,
    ) -> Result<()> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        use candle_core::cuda_backend::CudaStorageSlice;
        use candle_core::DType;
        use kernels::ffi;

        let num_rows = src_layout.shape().dims()[0];
        if num_rows == 0 {
            return Ok(());
        }
        if src.dtype() != dst.dtype() {
            candle_core::bail!(
                "mamba scatter dtype mismatch: src={:?} dst={:?}",
                src.dtype(),
                dst.dtype()
            );
        }

        let row_elems = src_layout.shape().elem_count() / num_rows;

        let src_row_stride = src_layout.stride()[0] as i64;
        let dst_row_stride = dst_layout.stride()[0] as i64;

        let src_off = src_layout.start_offset();
        let dst_off = dst_layout.start_offset();

        let elem_size = src.dtype().size_in_bytes();
        let src_ptr = match &src.slice {
            CudaStorageSlice::BF16(s) => {
                ((*s.device_ptr() as usize) + src_off * elem_size) as *const core::ffi::c_void
            }
            CudaStorageSlice::F16(s) => {
                ((*s.device_ptr() as usize) + src_off * elem_size) as *const core::ffi::c_void
            }
            CudaStorageSlice::F32(s) => {
                ((*s.device_ptr() as usize) + src_off * elem_size) as *const core::ffi::c_void
            }
            _ => candle_core::bail!("Unsupported src dtype for mamba scatter"),
        };
        let dst_ptr = match &dst.slice {
            CudaStorageSlice::BF16(s) => {
                ((*s.device_ptr() as usize) + dst_off * elem_size) as *mut core::ffi::c_void
            }
            CudaStorageSlice::F16(s) => {
                ((*s.device_ptr() as usize) + dst_off * elem_size) as *mut core::ffi::c_void
            }
            CudaStorageSlice::F32(s) => {
                ((*s.device_ptr() as usize) + dst_off * elem_size) as *mut core::ffi::c_void
            }
            _ => candle_core::bail!("Unsupported dst dtype for mamba scatter"),
        };

        let (slots_storage, slots_layout) = self.slots.storage_and_layout();
        let slots = match &*slots_storage {
            candle_core::Storage::Cuda(c) => c.as_cuda_slice::<i64>()?,
            _ => candle_core::bail!("slots tensor must be a CUDA tensor"),
        };
        let slots = slots.slice(slots_layout.start_offset()..);
        if slots_layout.shape().elem_count() != num_rows {
            candle_core::bail!(
                "slots length mismatch in mamba scatter: slots={} rows={}",
                slots_layout.shape().elem_count(),
                num_rows
            );
        }
        let slots_ptr = *slots.device_ptr() as *const i64;
        let stream = *dst.device().cu_stream() as i64;

        unsafe {
            match dst.dtype() {
                DType::F16 => ffi::mamba_scatter_rows_f16(
                    src_ptr,
                    dst_ptr,
                    slots_ptr,
                    num_rows as i32,
                    row_elems as i32,
                    src_row_stride,
                    dst_row_stride,
                    stream,
                ),
                DType::BF16 => ffi::mamba_scatter_rows_bf16(
                    src_ptr,
                    dst_ptr,
                    slots_ptr,
                    num_rows as i32,
                    row_elems as i32,
                    src_row_stride,
                    dst_row_stride,
                    stream,
                ),
                DType::F32 => ffi::mamba_scatter_rows_f32(
                    src_ptr,
                    dst_ptr,
                    slots_ptr,
                    num_rows as i32,
                    row_elems as i32,
                    src_row_stride,
                    dst_row_stride,
                    stream,
                ),
                dtype => candle_core::bail!("Unsupported dtype for mamba scatter: {dtype:?}"),
            }
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        dst: &mut candle_core::MetalStorage,
        dst_layout: &candle_core::Layout,
        src: &candle_core::MetalStorage,
        src_layout: &candle_core::Layout,
    ) -> Result<()> {
        let num_rows = src_layout.shape().dims()[0];
        if num_rows == 0 {
            return Ok(());
        }
        if src.dtype() != dst.dtype() {
            candle_core::bail!(
                "mamba scatter dtype mismatch: src={:?} dst={:?}",
                src.dtype(),
                dst.dtype()
            );
        }

        let row_elems = src_layout.shape().elem_count() / num_rows;
        let src_row_stride = src_layout.stride()[0] as i64;
        let dst_row_stride = dst_layout.stride()[0] as i64;
        let elem_size = src.dtype().size_in_bytes();

        let (slots_storage, slots_layout) = self.slots.storage_and_layout();
        let slots_storage = match &*slots_storage {
            candle_core::Storage::Metal(s) => s.clone(),
            _ => candle_core::bail!("slots tensor must be a Metal tensor"),
        };
        if slots_layout.shape().elem_count() != num_rows {
            candle_core::bail!(
                "slots length mismatch in mamba scatter: slots={} rows={}",
                slots_layout.shape().elem_count(),
                num_rows
            );
        }

        let dev = dst.device();
        let command_buffer = dev.command_buffer()?;
        command_buffer.set_label("mamba-scatter-rows-update");
        metal_kernels::call_gdn_mamba_scatter_rows(
            dev.device(),
            &*command_buffer,
            metal_kernels::Kernels::default(),
            dst.dtype(),
            src.buffer(),
            src_layout.start_offset() * elem_size,
            dst.buffer(),
            dst_layout.start_offset() * elem_size,
            slots_storage.buffer(),
            slots_layout.start_offset() * std::mem::size_of::<i64>(),
            num_rows as i32,
            row_elems as i32,
            src_row_stride,
            dst_row_stride,
        )
        .map_err(candle_core::Error::wrap)?;
        Ok(())
    }
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn scatter_rows_accel(dst: &Tensor, slots: &Tensor, src: &Tensor) -> Result<()> {
    let num_slots = slots.dim(0)?;
    if num_slots == 0 {
        return Ok(());
    }
    if !matches!(dst.device(), Device::Cuda(_) | Device::Metal(_))
        || !matches!(src.device(), Device::Cuda(_) | Device::Metal(_))
        || !matches!(slots.device(), Device::Cuda(_) | Device::Metal(_))
    {
        candle_core::bail!("Mamba cache updates require CUDA or Metal tensors");
    }
    if slots.dtype() != DType::I64 {
        candle_core::bail!(
            "mamba scatter slot dtype mismatch: expected I64, got {:?}",
            slots.dtype()
        );
    }
    if src.dim(0)? != num_slots {
        candle_core::bail!(
            "mamba scatter source rows mismatch: rows={} slots={}",
            src.dim(0)?,
            num_slots
        );
    }
    if src.dtype() != dst.dtype() {
        candle_core::bail!(
            "mamba scatter dtype mismatch: src={:?} dst={:?}",
            src.dtype(),
            dst.dtype()
        );
    }

    let src_rows = src.dim(0)?;
    let dst_rows = dst.dim(0)?;
    let src_row_elems = src.elem_count() / src_rows;
    let dst_row_elems = dst.elem_count() / dst_rows;
    if src_row_elems != dst_row_elems {
        candle_core::bail!(
            "mamba scatter row width mismatch: src={} dst={}",
            src_row_elems,
            dst_row_elems
        );
    }

    let src_2d = src.contiguous()?.reshape((src_rows, src_row_elems))?;
    let dst_2d = dst.reshape((dst_rows, dst_row_elems))?;
    dst_2d.inplace_op2(
        &src_2d,
        &ScatterRowsUpdate {
            slots: slots.clone(),
        },
    )?;
    Ok(())
}

/// One GDN state pool's byte range for a sequence's slot (the linearized transfer
/// unit, the vLLM `ssm_sizes` model). The `pool_idx` indexes the `gdn_pool_bases`
/// list (the layer-major, conv-then-rec order). The `offset`/`len` are the slot's byte
/// range within that pool (the `slot * the per-slot stride`). The PD transfer moves
/// these ranges (the NIXL RDMA / the CUDA-IPC byte copy) instead of shipping per-slot
/// tensor copies (the sidecar, the shape-mismatch source of the garbled decode).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GdnPoolRange {
    pub pool_idx: usize,
    pub offset: usize,
    pub len: usize,
}

pub struct MambaCache {
    /// Per-layer conv states: [max_batch, d_conv, conv_kernel_size - 1]
    conv_states: Vec<Tensor>,
    /// Per-layer recurrent states: [max_batch, num_heads, head_dim, head_dim]
    recurrent_states: Vec<Tensor>,
    /// Available slot indices
    free_slots: Vec<usize>,
    /// Mapping: sequence_id → slot_index
    seq_to_slot: HashMap<usize, usize>,
    /// Maximum batch size (number of concurrent sequences)
    max_batch_size: usize,
    /// Number of GDN layers
    num_gdn_layers: usize,
    /// Max number of cached prefix-state snapshots.
    prefix_cache_capacity: usize,
    /// Max number of CPU-spilled prefix-state snapshots.
    cpu_prefix_cache_capacity: usize,
    /// Prefix hash -> captured slot states.
    prefix_states: HashMap<u64, PrefixStateSnapshot>,
    /// CPU spill tier for prefix snapshots evicted from device memory.
    cpu_prefix_states: HashMap<u64, PrefixStateSnapshot>,
    /// Prefill-boundary hashes that should survive decode-time churn when possible.
    preserved_prefix_states: HashSet<u64>,
    /// LRU queue for ordinary decode-time snapshots.
    prefix_lru: VecDeque<u64>,
    /// LRU queue for preserved prefill/chunk-prefill boundary snapshots.
    preserved_prefix_lru: VecDeque<u64>,
    /// CPU-tier LRU queue for ordinary decode-time snapshots.
    cpu_prefix_lru: VecDeque<u64>,
    /// CPU-tier LRU queue for preserved prefill/chunk-prefill boundary snapshots.
    cpu_preserved_prefix_lru: VecDeque<u64>,
}

#[derive(Clone)]
struct PrefixStateSnapshot {
    conv_states: Vec<Tensor>,
    recurrent_states: Vec<Tensor>,
}

impl MambaCache {
    /// Create a new MambaCache for GDN/Mamba layers
    ///
    /// Arguments:
    /// - num_gdn_layers: number of GDN layers in the model
    /// - max_batch_size: maximum number of concurrent sequences
    /// - d_conv: convolution dimension (typically intermediate_size)
    /// - conv_kernel_size: convolution kernel size (typically 4)
    /// - num_heads: number of GDN attention heads
    /// - head_k_dim: key head dimension for GDN recurrence state
    /// - head_v_dim: value head dimension for GDN recurrence state
    /// - conv_dtype: data type for conv state tensors
    /// - recurrent_dtype: data type for recurrent state tensors
    /// - device: computation device
    pub fn new(
        num_gdn_layers: usize,
        max_batch_size: usize,
        d_conv: usize,
        conv_kernel_size: usize,
        num_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_dtype: DType,
        recurrent_dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let mut conv_states = Vec::with_capacity(num_gdn_layers);
        let mut recurrent_states = Vec::with_capacity(num_gdn_layers);

        for _ in 0..num_gdn_layers {
            conv_states.push(Tensor::zeros(
                (max_batch_size, d_conv, conv_kernel_size - 1),
                conv_dtype,
                device,
            )?);
            let recurrent_shape = (max_batch_size, num_heads, head_k_dim, head_v_dim);
            recurrent_states.push(Tensor::zeros(recurrent_shape, recurrent_dtype, device)?);
        }

        let free_slots: Vec<usize> = (0..max_batch_size).rev().collect();

        Ok(Self {
            conv_states,
            recurrent_states,
            free_slots,
            seq_to_slot: HashMap::new(),
            max_batch_size,
            num_gdn_layers,
            prefix_cache_capacity: 0,
            cpu_prefix_cache_capacity: 0,
            prefix_states: HashMap::new(),
            cpu_prefix_states: HashMap::new(),
            preserved_prefix_states: HashSet::new(),
            prefix_lru: VecDeque::new(),
            preserved_prefix_lru: VecDeque::new(),
            cpu_prefix_lru: VecDeque::new(),
            cpu_preserved_prefix_lru: VecDeque::new(),
        })
    }

    /// Allocate a cache slot for a new sequence
    /// Returns the slot index, or an error if no slots are available
    pub fn allocate_slot(&mut self, seq_id: usize) -> Result<usize> {
        if let Some(&existing) = self.seq_to_slot.get(&seq_id) {
            return Ok(existing);
        }
        if self.free_slots.is_empty() {
            candle_core::bail!(
                "MambaCache: no free slots (max_batch_size={}), increase preallocated capacity",
                self.max_batch_size
            );
        }
        let slot = self.free_slots.pop().ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "MambaCache: no free slots (max_batch_size={})",
                self.max_batch_size
            ))
        })?;
        // Defensive reset on allocation so reused slots can never carry stale
        // state even if prior cleanup failed silently.
        if let Err(err) = self.reset_slot_states(slot) {
            self.free_slots.push(slot);
            candle_core::bail!(
                "MambaCache: failed to reset slot {} before allocation for sequence {}: {}",
                slot,
                seq_id,
                err
            );
        }
        self.seq_to_slot.insert(seq_id, slot);
        Ok(slot)
    }

    fn expand_capacity(&mut self, new_max_batch_size: usize) -> Result<()> {
        if new_max_batch_size <= self.max_batch_size {
            return Ok(());
        }
        let old_max_batch_size = self.max_batch_size;
        for layer_idx in 0..self.num_gdn_layers {
            let conv = &self.conv_states[layer_idx];
            let conv_dim = conv.dim(1)?;
            let conv_window = conv.dim(2)?;
            let mut expanded_conv = Tensor::zeros(
                (new_max_batch_size, conv_dim, conv_window),
                conv.dtype(),
                &conv.device(),
            )?;
            expanded_conv = expanded_conv
                .slice_assign(&[0..old_max_batch_size, 0..conv_dim, 0..conv_window], conv)?;
            self.conv_states[layer_idx] = expanded_conv;

            let rec = &self.recurrent_states[layer_idx];
            let rec_heads = rec.dim(1)?;
            let rec_h = rec.dim(2)?;
            let rec_w = rec.dim(3)?;
            let mut expanded_rec = Tensor::zeros(
                (new_max_batch_size, rec_heads, rec_h, rec_w),
                rec.dtype(),
                &rec.device(),
            )?;
            expanded_rec = expanded_rec.slice_assign(
                &[0..old_max_batch_size, 0..rec_heads, 0..rec_h, 0..rec_w],
                rec,
            )?;
            self.recurrent_states[layer_idx] = expanded_rec;
        }
        self.free_slots
            .extend((old_max_batch_size..new_max_batch_size).rev());
        self.max_batch_size = new_max_batch_size;
        Ok(())
    }

    /// Ensure the cache is preallocated for at least `new_max_batch_size` sequences.
    /// This is intended to be called during engine/model initialization so that
    /// inference can reuse preallocated state buffers.
    pub fn reserve_capacity(&mut self, new_max_batch_size: usize) -> Result<()> {
        self.expand_capacity(new_max_batch_size)
    }

    pub fn ensure_slots_for_sequences(&mut self, seq_ids: &[usize]) -> Result<Vec<usize>> {
        for &seq_id in seq_ids {
            if self.seq_to_slot.contains_key(&seq_id) {
                continue;
            }
            self.allocate_slot(seq_id)?;
        }
        seq_ids
            .iter()
            .map(|id| {
                self.seq_to_slot.get(id).copied().ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "MambaCache: sequence {} not found in cache",
                        id
                    ))
                })
            })
            .collect()
    }

    /// Resolve slots for known sequences without allocating new slots.
    pub fn get_slots_for_sequences(&self, seq_ids: &[usize]) -> Result<Vec<usize>> {
        seq_ids
            .iter()
            .map(|id| {
                self.seq_to_slot.get(id).copied().ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "MambaCache: sequence {} not found in cache",
                        id
                    ))
                })
            })
            .collect()
    }

    /// Free a cache slot when a sequence is done
    pub fn free_slot(&mut self, seq_id: usize) {
        if let Some(slot) = self.seq_to_slot.remove(&seq_id) {
            // Zero out the state for this slot
            if let Err(err) = self.reset_slot_states(slot) {
                tracing::error!(
                    "MambaCache: failed to reset slot {} for finished sequence {}: {}",
                    slot,
                    seq_id,
                    err
                );
                // Keep the slot out of free-list if reset fails to avoid stale-state reuse.
                return;
            }
            self.free_slots.push(slot);
        }
    }

    /// Reset (zero out) all states for a given slot
    fn reset_slot_states(&mut self, slot: usize) -> Result<()> {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            let device = self
                .conv_states
                .first()
                .map(|t| t.device().clone())
                .or_else(|| self.recurrent_states.first().map(|t| t.device().clone()))
                .ok_or_else(|| candle_core::Error::Msg("MambaCache has no layers".to_string()))?;
            if matches!(device, Device::Cuda(_) | Device::Metal(_)) {
                let slot_tensor = Tensor::from_vec(vec![slot as i64], (1,), &device)?;

                for layer_idx in 0..self.num_gdn_layers {
                    let conv_dim = self.conv_states[layer_idx].dim(1)?;
                    let conv_window = self.conv_states[layer_idx].dim(2)?;
                    let conv_zeros = Tensor::zeros(
                        (1, conv_dim, conv_window),
                        self.conv_states[layer_idx].dtype(),
                        self.conv_states[layer_idx].device(),
                    )?;
                    scatter_rows_accel(&self.conv_states[layer_idx], &slot_tensor, &conv_zeros)?;

                    let rec_heads = self.recurrent_states[layer_idx].dim(1)?;
                    let rec_h = self.recurrent_states[layer_idx].dim(2)?;
                    let rec_w = self.recurrent_states[layer_idx].dim(3)?;
                    let rec_zeros = Tensor::zeros(
                        (1, rec_heads, rec_h, rec_w),
                        self.recurrent_states[layer_idx].dtype(),
                        self.recurrent_states[layer_idx].device(),
                    )?;
                    scatter_rows_accel(
                        &self.recurrent_states[layer_idx],
                        &slot_tensor,
                        &rec_zeros,
                    )?;
                }
                return Ok(());
            }
        }

        for layer_idx in 0..self.num_gdn_layers {
            let conv_dim = self.conv_states[layer_idx].dim(1)?;
            let conv_window = self.conv_states[layer_idx].dim(2)?;
            let conv_zeros = Tensor::zeros(
                (1, conv_dim, conv_window),
                self.conv_states[layer_idx].dtype(),
                self.conv_states[layer_idx].device(),
            )?;
            let conv_updated = self.conv_states[layer_idx]
                .slice_assign(&[slot..slot + 1, 0..conv_dim, 0..conv_window], &conv_zeros)?;
            self.conv_states[layer_idx] = conv_updated;

            let rec_heads = self.recurrent_states[layer_idx].dim(1)?;
            let rec_h = self.recurrent_states[layer_idx].dim(2)?;
            let rec_w = self.recurrent_states[layer_idx].dim(3)?;
            let rec_zeros = Tensor::zeros(
                (1, rec_heads, rec_h, rec_w),
                self.recurrent_states[layer_idx].dtype(),
                self.recurrent_states[layer_idx].device(),
            )?;
            let rec_updated = self.recurrent_states[layer_idx].slice_assign(
                &[slot..slot + 1, 0..rec_heads, 0..rec_h, 0..rec_w],
                &rec_zeros,
            )?;
            self.recurrent_states[layer_idx] = rec_updated;
        }
        Ok(())
    }

    /// Get the conv state tensor for a given GDN layer and slot
    /// Returns a view of shape [d_conv, conv_kernel_size - 1]
    pub fn get_conv_state(&self, gdn_layer_idx: usize, slot: usize) -> Result<Tensor> {
        self.conv_states[gdn_layer_idx].i(slot)
    }

    /// Get the recurrent state tensor for a given GDN layer and slot
    /// Returns a backend-specific recurrent-state view for a slot.
    pub fn get_recurrent_state(&self, gdn_layer_idx: usize, slot: usize) -> Result<Tensor> {
        self.recurrent_states[gdn_layer_idx].i(slot)
    }

    /// Get mutable reference to the full conv state tensor for a layer
    /// Shape: [max_batch, d_conv, conv_kernel_size - 1]
    pub fn conv_state_mut(&mut self, gdn_layer_idx: usize) -> &mut Tensor {
        &mut self.conv_states[gdn_layer_idx]
    }

    /// Get mutable reference to the full recurrent state tensor for a layer
    /// Shape: [max_batch, num_heads, key_head_dim, value_head_dim].
    pub fn recurrent_state_mut(&mut self, gdn_layer_idx: usize) -> &mut Tensor {
        &mut self.recurrent_states[gdn_layer_idx]
    }

    /// Get reference to the full conv state tensor for a layer
    pub fn conv_state(&self, gdn_layer_idx: usize) -> &Tensor {
        &self.conv_states[gdn_layer_idx]
    }

    /// Get reference to the full recurrent state tensor for a layer
    pub fn recurrent_state(&self, gdn_layer_idx: usize) -> &Tensor {
        &self.recurrent_states[gdn_layer_idx]
    }

    /// The GDN state pool bases (the layer-major order: conv_0, rec_0, conv_1, rec_1,
    /// ...). These are the contiguous GPU allocations the PD transfer registers with
    /// NIXL (the `GpuRegion`) + the CUDA-IPC path opens (the `cuIpcGetMemHandle` on the
    /// base, the no the per-slot view). The empty vec when the model has no GDN layers.
    pub fn gdn_pool_bases(&self) -> Vec<Tensor> {
        let mut out = Vec::with_capacity(self.num_gdn_layers * 2);
        for layer in 0..self.num_gdn_layers {
            out.push(self.conv_states[layer].clone());
            out.push(self.recurrent_states[layer].clone());
        }
        out
    }

    /// The per-slot byte ranges into the `gdn_pool_bases` pools (the linearized GDN
    /// state for one sequence, the vLLM `ssm_sizes` model). One range per pool (the
    /// conv + the rec, the layer-major): the `offset` is the slot's byte position within
    /// the pool (the `slot * the per-slot stride`), the `len` is the per-slot byte count.
    /// The transfer moves these ranges (the NIXL RDMA / the CUDA-IPC byte copy) instead
    /// of shipping per-slot tensor copies (the sidecar, the shape-mismatch source).
    pub fn gdn_pool_ranges(&self, slot: usize) -> Vec<GdnPoolRange> {
        let mut out = Vec::with_capacity(self.num_gdn_layers * 2);
        for layer in 0..self.num_gdn_layers {
            let conv = &self.conv_states[layer];
            let rec = &self.recurrent_states[layer];
            // The per-slot stride (the pool's dim[0] is the slot axis, the contiguous).
            let conv_slot_bytes = conv
                .dims()
                .iter()
                .skip(1)
                .product::<usize>()
                * conv.dtype().size_in_bytes();
            let rec_slot_bytes = rec
                .dims()
                .iter()
                .skip(1)
                .product::<usize>()
                * rec.dtype().size_in_bytes();
            out.push(GdnPoolRange {
                pool_idx: layer * 2,
                offset: slot * conv_slot_bytes,
                len: conv_slot_bytes,
            });
            out.push(GdnPoolRange {
                pool_idx: layer * 2 + 1,
                offset: slot * rec_slot_bytes,
                len: rec_slot_bytes,
            });
        }
        out
    }

    /// Write received GDN state bytes into the local pools at the slot (the D-side
    /// restore, the no the shape-reconstructed tensor from a separate template). The
    /// `range_bytes` are the per-range raw slot bytes (the P-side `gdn_range_bytes`, one
    /// per `gdn_pool_ranges` entry, the layer-major conv-then-rec order); each is
    /// reconstituted using the LOCAL pool's own shape + dtype (the `from_raw_buffer`, the
    /// exact slot layout) + written into the local pool's slot slice (the `copy_`). The
    /// P-side + D-side pools share the layout (the same model), so the range order + the
    /// byte counts match. The no-op when the model has no GDN layers.
    pub fn write_gdn_slot_bytes(
        &mut self,
        slot: usize,
        range_bytes: &[Vec<u8>],
    ) -> Result<()> {
        if self.num_gdn_layers == 0 {
            return Ok(());
        }
        // The range order is the layer-major conv-then-rec (the `gdn_pool_ranges`): the
        // index `i` maps to the layer `i / 2` + the conv (`i % 2 == 0`) / the rec pool.
        for (i, bytes) in range_bytes.iter().enumerate() {
            let layer = i / 2;
            if layer >= self.num_gdn_layers {
                break;
            }
            let is_conv = i % 2 == 0;
            let pool = if is_conv {
                self.conv_states[layer].clone()
            } else {
                self.recurrent_states[layer].clone()
            };
            // The slot shape = the pool shape minus the leading batch dim (the slot axis).
            let slot_shape: Vec<usize> = pool.dims()[1..].to_vec();
            let t = Tensor::from_raw_buffer(bytes, pool.dtype(), &slot_shape, pool.device())?;
            if is_conv {
                self.conv_states[layer]
                    .narrow(0, slot, 1)?
                    .copy_(&t.unsqueeze(0)?, 0)?;
            } else {
                self.recurrent_states[layer]
                    .narrow(0, slot, 1)?
                    .copy_(&t.unsqueeze(0)?, 0)?;
            }
        }
        Ok(())
    }

    pub fn get_batch_conv_state(&self, gdn_layer_idx: usize, slots: &Tensor) -> Result<Tensor> {
        if slots.dim(0)? == 0 {
            candle_core::bail!("MambaCache: empty slot list for conv state");
        }
        if slots.dtype() != DType::I64 {
            candle_core::bail!(
                "MambaCache: conv slot tensor must be I64, got {:?}",
                slots.dtype()
            );
        }
        self.conv_states[gdn_layer_idx].index_select(slots, 0)
    }

    pub fn set_batch_conv_state(
        &mut self,
        gdn_layer_idx: usize,
        slots: &Tensor,
        batch_state: &Tensor,
    ) -> Result<()> {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if matches!(
            self.conv_states[gdn_layer_idx].device(),
            Device::Cuda(_) | Device::Metal(_)
        ) {
            return scatter_rows_accel(&self.conv_states[gdn_layer_idx], slots, batch_state);
        }

        let slots_vec = slots.to_vec1::<i64>()?;
        let conv_dim = self.conv_states[gdn_layer_idx].dim(1)?;
        let conv_window = self.conv_states[gdn_layer_idx].dim(2)?;
        for (i, &slot) in slots_vec.iter().enumerate() {
            let s = slot as usize;
            let b_slice = batch_state.narrow(0, i, 1)?;
            let updated = self.conv_states[gdn_layer_idx]
                .slice_assign(&[s..s + 1, 0..conv_dim, 0..conv_window], &b_slice)?;
            self.conv_states[gdn_layer_idx] = updated;
        }
        Ok(())
    }

    pub fn get_batch_recurrent_state(
        &self,
        gdn_layer_idx: usize,
        slots: &Tensor,
    ) -> Result<Tensor> {
        if slots.dim(0)? == 0 {
            candle_core::bail!("MambaCache: empty slot list for recurrent state");
        }
        if slots.dtype() != DType::I64 {
            candle_core::bail!(
                "MambaCache: recurrent slot tensor must be I64, got {:?}",
                slots.dtype()
            );
        }
        self.recurrent_states[gdn_layer_idx].index_select(slots, 0)
    }

    pub fn set_batch_recurrent_state(
        &mut self,
        gdn_layer_idx: usize,
        slots: &Tensor,
        batch_state: &Tensor,
    ) -> Result<()> {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        if matches!(
            self.recurrent_states[gdn_layer_idx].device(),
            Device::Cuda(_) | Device::Metal(_)
        ) {
            return scatter_rows_accel(&self.recurrent_states[gdn_layer_idx], slots, batch_state);
        }

        let slots_vec = slots.to_vec1::<i64>()?;
        let rec_heads = self.recurrent_states[gdn_layer_idx].dim(1)?;
        let rec_h = self.recurrent_states[gdn_layer_idx].dim(2)?;
        let rec_w = self.recurrent_states[gdn_layer_idx].dim(3)?;
        for (i, &slot) in slots_vec.iter().enumerate() {
            let s = slot as usize;
            let b_slice = batch_state.narrow(0, i, 1)?;
            let updated = self.recurrent_states[gdn_layer_idx]
                .slice_assign(&[s..s + 1, 0..rec_heads, 0..rec_h, 0..rec_w], &b_slice)?;
            self.recurrent_states[gdn_layer_idx] = updated;
        }
        Ok(())
    }

    /// Get the slot index for a sequence
    pub fn get_slot(&self, seq_id: usize) -> Option<usize> {
        self.seq_to_slot.get(&seq_id).copied()
    }

    /// Get slotted states for a batch of sequences (for CUDA kernel calls)
    /// Returns tensors indexed by the slot indices for the given sequence IDs
    pub fn get_batch_indices(&self, seq_ids: &[usize]) -> Result<Vec<usize>> {
        seq_ids
            .iter()
            .map(|id| {
                self.seq_to_slot.get(id).copied().ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "MambaCache: sequence {} not found in cache",
                        id
                    ))
                })
            })
            .collect()
    }

    pub fn max_batch_size(&self) -> usize {
        self.max_batch_size
    }

    pub fn num_gdn_layers(&self) -> usize {
        self.num_gdn_layers
    }

    pub fn num_active_sequences(&self) -> usize {
        self.seq_to_slot.len()
    }

    fn cpu_prefix_spill_supported(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.conv_states
                .first()
                .map(|t| matches!(t.device(), Device::Cuda(_)))
                .unwrap_or(false)
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    fn cpu_prefix_cache_capacity_for(&self, device_capacity: usize) -> usize {
        if !self.cpu_prefix_spill_supported() || device_capacity == 0 {
            return 0;
        }
        device_capacity.saturating_mul(CPU_PREFIX_CACHE_CAPACITY_MULTIPLIER)
    }

    pub fn set_prefix_cache_capacity(&mut self, capacity: usize) {
        self.prefix_cache_capacity = capacity;
        self.cpu_prefix_cache_capacity = self.cpu_prefix_cache_capacity_for(capacity);
        if capacity == 0 {
            self.prefix_states.clear();
            self.cpu_prefix_states.clear();
            self.preserved_prefix_states.clear();
            self.prefix_lru.clear();
            self.preserved_prefix_lru.clear();
            self.cpu_prefix_lru.clear();
            self.cpu_preserved_prefix_lru.clear();
            return;
        }
        if self.cpu_prefix_cache_capacity == 0 {
            self.cpu_prefix_states.clear();
            self.cpu_prefix_lru.clear();
            self.cpu_preserved_prefix_lru.clear();
        }
        if self.cpu_prefix_cache_capacity > 0 {
            tracing::info!(
                "MambaCache: CUDA CPU prefix snapshot spill enabled (device capacity {}, cpu capacity {})",
                self.prefix_cache_capacity,
                self.cpu_prefix_cache_capacity
            );
        }
        self.evict_prefix_states_if_needed();
        self.evict_cpu_prefix_states_if_needed();
    }

    pub fn has_prefix_state(&self, hash: u64) -> bool {
        self.prefix_cache_capacity > 0
            && (self.prefix_states.contains_key(&hash)
                || self.cpu_prefix_states.contains_key(&hash))
    }

    fn touch_prefix_state(&mut self, hash: u64, preserve: bool) {
        let already_preserved = self.preserved_prefix_states.contains(&hash);
        let preserve = preserve || already_preserved;
        self.prefix_lru.retain(|&h| h != hash);
        if preserve {
            self.preserved_prefix_states.insert(hash);
            self.preserved_prefix_lru.retain(|&h| h != hash);
            self.preserved_prefix_lru.push_back(hash);
        } else {
            self.preserved_prefix_states.remove(&hash);
            self.preserved_prefix_lru.retain(|&h| h != hash);
            self.prefix_lru.push_back(hash);
        }
    }

    pub fn remove_prefix_state(&mut self, hash: u64) {
        self.remove_device_prefix_state(hash);
        self.remove_cpu_prefix_state(hash);
        self.preserved_prefix_states.remove(&hash);
    }

    fn normalize_prefix_lru(&mut self) {
        let device_hashes = self.prefix_states.keys().copied().collect::<HashSet<_>>();

        let mut seen = HashSet::new();
        self.prefix_lru.retain(|hash| {
            device_hashes.contains(hash)
                && !self.preserved_prefix_states.contains(hash)
                && seen.insert(*hash)
        });

        let mut seen_preserved = HashSet::new();
        self.preserved_prefix_lru.retain(|hash| {
            device_hashes.contains(hash)
                && self.preserved_prefix_states.contains(hash)
                && seen_preserved.insert(*hash)
        });

        let queued = self
            .prefix_lru
            .iter()
            .chain(self.preserved_prefix_lru.iter())
            .copied()
            .collect::<HashSet<_>>();
        for hash in device_hashes {
            if queued.contains(&hash) {
                continue;
            }
            if self.preserved_prefix_states.contains(&hash) {
                self.preserved_prefix_lru.push_back(hash);
            } else {
                self.prefix_lru.push_back(hash);
            }
        }
    }

    fn make_room_for_prefix_state(&mut self) -> bool {
        self.normalize_prefix_lru();
        while self.prefix_states.len() >= self.prefix_cache_capacity {
            if let Some(hash) = self.prefix_lru.pop_front() {
                self.evict_device_prefix_state(hash);
                continue;
            }

            let Some(hash) = self.preserved_prefix_lru.pop_front() else {
                tracing::info!(
                    "MambaCache: device prefix snapshot eviction could not make room (device snapshots {}/{}, cpu snapshots {}/{})",
                    self.prefix_states.len(),
                    self.prefix_cache_capacity,
                    self.cpu_prefix_states.len(),
                    self.cpu_prefix_cache_capacity
                );
                return false;
            };
            self.evict_device_prefix_state(hash);
        }
        true
    }

    fn evict_prefix_states_if_needed(&mut self) {
        self.normalize_prefix_lru();
        while self.prefix_states.len() > self.prefix_cache_capacity {
            if let Some(hash) = self.prefix_lru.pop_front() {
                self.evict_device_prefix_state(hash);
                continue;
            }
            let Some(hash) = self.preserved_prefix_lru.pop_front() else {
                break;
            };
            self.evict_device_prefix_state(hash);
        }
    }

    fn touch_cpu_prefix_state(&mut self, hash: u64) {
        if !self.cpu_prefix_states.contains_key(&hash) {
            return;
        }
        self.cpu_prefix_lru.retain(|&h| h != hash);
        self.cpu_preserved_prefix_lru.retain(|&h| h != hash);
        if self.preserved_prefix_states.contains(&hash) {
            self.cpu_preserved_prefix_lru.push_back(hash);
        } else {
            self.cpu_prefix_lru.push_back(hash);
        }
    }

    fn remove_device_prefix_state(&mut self, hash: u64) -> Option<PrefixStateSnapshot> {
        self.prefix_lru.retain(|&h| h != hash);
        self.preserved_prefix_lru.retain(|&h| h != hash);
        self.prefix_states.remove(&hash)
    }

    fn remove_cpu_prefix_state(&mut self, hash: u64) -> Option<PrefixStateSnapshot> {
        self.cpu_prefix_lru.retain(|&h| h != hash);
        self.cpu_preserved_prefix_lru.retain(|&h| h != hash);
        self.cpu_prefix_states.remove(&hash)
    }

    fn drop_cpu_prefix_state(&mut self, hash: u64) -> bool {
        let existed = self.remove_cpu_prefix_state(hash).is_some();
        if !self.prefix_states.contains_key(&hash) {
            self.preserved_prefix_states.remove(&hash);
        }
        existed
    }

    fn normalize_cpu_prefix_lru(&mut self) {
        let cpu_hashes = self
            .cpu_prefix_states
            .keys()
            .copied()
            .collect::<HashSet<_>>();

        let mut seen = HashSet::new();
        self.cpu_prefix_lru.retain(|hash| {
            cpu_hashes.contains(hash)
                && !self.preserved_prefix_states.contains(hash)
                && seen.insert(*hash)
        });

        let mut seen_preserved = HashSet::new();
        self.cpu_preserved_prefix_lru.retain(|hash| {
            cpu_hashes.contains(hash)
                && self.preserved_prefix_states.contains(hash)
                && seen_preserved.insert(*hash)
        });

        let queued = self
            .cpu_prefix_lru
            .iter()
            .chain(self.cpu_preserved_prefix_lru.iter())
            .copied()
            .collect::<HashSet<_>>();
        for hash in cpu_hashes {
            if queued.contains(&hash) {
                continue;
            }
            if self.preserved_prefix_states.contains(&hash) {
                self.cpu_preserved_prefix_lru.push_back(hash);
            } else {
                self.cpu_prefix_lru.push_back(hash);
            }
        }
    }

    fn make_room_for_cpu_prefix_state(&mut self) -> bool {
        if self.cpu_prefix_cache_capacity == 0 {
            return false;
        }
        self.normalize_cpu_prefix_lru();
        if self.cpu_prefix_states.len() < self.cpu_prefix_cache_capacity {
            return true;
        }

        let target_free = self
            .cpu_prefix_cache_capacity
            .saturating_mul(CPU_PREFIX_CACHE_EVICT_PERCENT)
            .div_ceil(100)
            .max(1);
        let target_len = self.cpu_prefix_cache_capacity.saturating_sub(target_free);

        let before = self.cpu_prefix_states.len();
        let mut dropped = 0usize;
        while self.cpu_prefix_states.len() > target_len {
            if let Some(hash) = self.cpu_prefix_lru.pop_front() {
                if self.drop_cpu_prefix_state(hash) {
                    dropped += 1;
                }
                continue;
            }

            let Some(hash) = self.cpu_preserved_prefix_lru.pop_front() else {
                return false;
            };
            if self.drop_cpu_prefix_state(hash) {
                dropped += 1;
            }
        }

        if dropped > 0 {
            tracing::info!(
                "MambaCache: dropped {} CPU prefix snapshot(s) by LRU (cpu snapshots {}/{}, before {})",
                dropped,
                self.cpu_prefix_states.len(),
                self.cpu_prefix_cache_capacity,
                before
            );
        }

        self.cpu_prefix_states.len() < self.cpu_prefix_cache_capacity
    }

    fn evict_cpu_prefix_states_if_needed(&mut self) {
        self.normalize_cpu_prefix_lru();
        while self.cpu_prefix_states.len() > self.cpu_prefix_cache_capacity {
            if let Some(hash) = self.cpu_prefix_lru.pop_front() {
                self.drop_cpu_prefix_state(hash);
                continue;
            }
            let Some(hash) = self.cpu_preserved_prefix_lru.pop_front() else {
                break;
            };
            self.drop_cpu_prefix_state(hash);
        }
    }

    fn snapshot_to_device(
        snapshot: &PrefixStateSnapshot,
        device: &Device,
    ) -> Result<PrefixStateSnapshot> {
        let mut conv_states = Vec::with_capacity(snapshot.conv_states.len());
        let mut recurrent_states = Vec::with_capacity(snapshot.recurrent_states.len());
        for state in &snapshot.conv_states {
            conv_states.push(state.to_device(device)?);
        }
        for state in &snapshot.recurrent_states {
            recurrent_states.push(state.to_device(device)?);
        }
        Ok(PrefixStateSnapshot {
            conv_states,
            recurrent_states,
        })
    }

    fn spill_prefix_state_to_cpu(&mut self, hash: u64, snapshot: PrefixStateSnapshot) -> bool {
        if self.cpu_prefix_cache_capacity == 0 {
            return false;
        }
        if self.cpu_prefix_states.contains_key(&hash) {
            self.touch_cpu_prefix_state(hash);
            tracing::info!(
                "MambaCache: refreshed existing CPU prefix snapshot {} after device eviction (device snapshots {}/{}, cpu snapshots {}/{})",
                hash,
                self.prefix_states.len(),
                self.prefix_cache_capacity,
                self.cpu_prefix_states.len(),
                self.cpu_prefix_cache_capacity
            );
            return true;
        }
        if !self.make_room_for_cpu_prefix_state() {
            tracing::info!(
                "MambaCache: CPU prefix snapshot spill skipped for {} (cpu snapshots {}/{})",
                hash,
                self.cpu_prefix_states.len(),
                self.cpu_prefix_cache_capacity
            );
            return false;
        }

        match Self::snapshot_to_device(&snapshot, &Device::Cpu) {
            Ok(cpu_snapshot) => {
                self.cpu_prefix_states.insert(hash, cpu_snapshot);
                self.touch_cpu_prefix_state(hash);
                /* tracing::info!(
                    "MambaCache: spilled prefix snapshot {} to CPU (device snapshots {}/{}, cpu snapshots {}/{})",
                    hash,
                    self.prefix_states.len(),
                    self.prefix_cache_capacity,
                    self.cpu_prefix_states.len(),
                    self.cpu_prefix_cache_capacity
                ); */
                true
            }
            Err(err) => {
                tracing::warn!(
                    "MambaCache: failed to spill prefix snapshot {} to CPU: {}",
                    hash,
                    err
                );
                false
            }
        }
    }

    fn evict_device_prefix_state(&mut self, hash: u64) {
        if let Some(snapshot) = self.remove_device_prefix_state(hash) {
            if !self.spill_prefix_state_to_cpu(hash, snapshot) {
                self.preserved_prefix_states.remove(&hash);
            }
        }
    }

    fn promote_cpu_prefix_state(&mut self, hash: u64) -> Result<bool> {
        if self.prefix_cache_capacity == 0 {
            return Ok(false);
        }
        let Some(cpu_snapshot) = self.remove_cpu_prefix_state(hash) else {
            return Ok(false);
        };
        if !self.make_room_for_prefix_state() {
            self.cpu_prefix_states.insert(hash, cpu_snapshot);
            self.touch_cpu_prefix_state(hash);
            return Ok(false);
        }

        let device = self.conv_states[0].device().clone();
        let device_snapshot = match Self::snapshot_to_device(&cpu_snapshot, &device) {
            Ok(snapshot) => snapshot,
            Err(err) => {
                self.cpu_prefix_states.insert(hash, cpu_snapshot);
                self.touch_cpu_prefix_state(hash);
                return Err(err);
            }
        };
        self.prefix_states.insert(hash, device_snapshot);
        self.touch_prefix_state(hash, self.preserved_prefix_states.contains(&hash));
        tracing::info!(
            "MambaCache: promoted prefix snapshot {} from CPU (device snapshots {}/{}, cpu snapshots {}/{})",
            hash,
            self.prefix_states.len(),
            self.prefix_cache_capacity,
            self.cpu_prefix_states.len(),
            self.cpu_prefix_cache_capacity
        );
        Ok(true)
    }

    pub fn capture_prefix_state(
        &mut self,
        seq_id: usize,
        hash: u64,
        preserve: bool,
    ) -> Result<bool> {
        if self.prefix_cache_capacity == 0 {
            return Ok(false);
        }
        let Some(slot) = self.get_slot(seq_id) else {
            return Ok(false);
        };
        if self.num_gdn_layers == 0 {
            return Ok(false);
        }

        // Evict before capture so we never exceed capacity (avoids transient OOM
        // from holding capacity+1 snapshots while the new one is being created).
        if !self.prefix_states.contains_key(&hash) {
            if !self.make_room_for_prefix_state() {
                return Ok(false);
            }
        }
        self.remove_cpu_prefix_state(hash);

        let device = self.conv_states[0].device();
        let slot_tensor = Tensor::from_vec(vec![slot as i64], (1,), device)?;
        let mut conv_states = Vec::with_capacity(self.num_gdn_layers);
        let mut recurrent_states = Vec::with_capacity(self.num_gdn_layers);
        for layer_idx in 0..self.num_gdn_layers {
            conv_states.push(self.get_batch_conv_state(layer_idx, &slot_tensor)?);
            recurrent_states.push(self.get_batch_recurrent_state(layer_idx, &slot_tensor)?);
        }

        self.prefix_states.insert(
            hash,
            PrefixStateSnapshot {
                conv_states,
                recurrent_states,
            },
        );
        self.touch_prefix_state(hash, preserve);
        Ok(true)
    }

    pub fn restore_prefix_state(&mut self, seq_id: usize, hash: u64) -> Result<bool> {
        if self.prefix_cache_capacity == 0 {
            return Ok(false);
        }
        if !self.prefix_states.contains_key(&hash) && !self.promote_cpu_prefix_state(hash)? {
            return Ok(false);
        }
        let Some(snapshot) = self.prefix_states.get(&hash).cloned() else {
            return Ok(false);
        };
        let Some(slot) = self.get_slot(seq_id) else {
            return Ok(false);
        };
        if self.num_gdn_layers == 0 {
            return Ok(false);
        }
        if snapshot.conv_states.len() != self.num_gdn_layers
            || snapshot.recurrent_states.len() != self.num_gdn_layers
        {
            candle_core::bail!(
                "MambaCache prefix snapshot layers mismatch: got conv={} rec={} expected={}",
                snapshot.conv_states.len(),
                snapshot.recurrent_states.len(),
                self.num_gdn_layers
            );
        }

        let device = self.conv_states[0].device();
        let slot_tensor = Tensor::from_vec(vec![slot as i64], (1,), device)?;
        for layer_idx in 0..self.num_gdn_layers {
            self.set_batch_conv_state(layer_idx, &slot_tensor, &snapshot.conv_states[layer_idx])?;
            self.set_batch_recurrent_state(
                layer_idx,
                &slot_tensor,
                &snapshot.recurrent_states[layer_idx],
            )?;
        }
        self.touch_prefix_state(hash, false);
        Ok(true)
    }

    pub fn reset_all(&mut self) -> Result<()> {
        for layer_idx in 0..self.num_gdn_layers {
            self.conv_states[layer_idx].zero_()?;
            self.recurrent_states[layer_idx].zero_()?;
        }
        self.seq_to_slot.clear();
        self.free_slots = (0..self.max_batch_size).rev().collect();
        self.prefix_states.clear();
        self.cpu_prefix_states.clear();
        self.preserved_prefix_states.clear();
        self.prefix_lru.clear();
        self.preserved_prefix_lru.clear();
        self.cpu_prefix_lru.clear();
        self.cpu_preserved_prefix_lru.clear();
        Ok(())
    }
}

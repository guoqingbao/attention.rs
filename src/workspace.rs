//! Unified workspace buffer management for FlashInfer, CUTLASS, and other GPU operations.
//!
//! This module provides a centralized workspace allocation strategy that eliminates
//! redundant buffer allocations across different modules (moe.rs, fp8_linear.rs,
//! nvfp4_linear.rs, mxfp4_linear.rs, flashinfer.rs, mla.rs).
//!
//! # Workspace Layout (when `flashinfer` feature is enabled)
//!
//! ```text
//! Full MLA / scratch workspace (512 MiB). Standard attention allocates only the plan region.
//! ┌─────────────────────────────────────────────────────────────────┐
//! │  FlashInfer Plan Float (256 MiB)  │  FlashInfer Scratch (256 MiB)
//! │  [0..256 MiB)                     │  [256 MiB..512 MiB)        │
//! └─────────────────────────────────────────────────────────────────┘
//!
//! INT BUFFER (128 MiB):
//! ┌─────────────────────────────────────────────────────────────────┐
//! │  FlashInfer Plan Int (128 MiB)                                  │
//! └─────────────────────────────────────────────────────────────────┘
//!
//! PINNED HOST BUFFER (128 MiB):
//! ┌─────────────────────────────────────────────────────────────────┐
//! │  Page-locked host memory for FlashInfer scheduler              │
//! └─────────────────────────────────────────────────────────────────┘
//! ```
//!
//! # Workspace Layout (when `flashinfer` feature is disabled)
//!
//! CUTLASS keeps a separate per-thread device workspace. When `flashinfer` is
//! enabled, CUTLASS does not alias the FlashInfer float buffer because that
//! shared path is not stable for the FP8 CUTLASS GEMM kernels.
//!
//! # Native MLA decode workspace (FlashInfer disabled / skipped)
//!
//! Grow-only f32 buffer for split-K temps (`tmp_out`, `tmp_max`, `tmp_sum`),
//! lazily allocated on first `mla_paged_decode` use (graph warmup). Separate
//! eager / CUDA-graph slots keep captured addresses stable.
//!
//! # Thread Safety
//!
//! Workspaces are thread-local to avoid synchronization overhead. Each thread
//! maintains its own workspace buffers, which are lazily initialized on first use.

#[cfg(feature = "cuda")]
use candle_core::cuda_backend::cudarc::driver::{sys, CudaSlice, DevicePtr};
#[cfg(feature = "cuda")]
use candle_core::cuda_backend::WrapErr;
use candle_core::Result;

/// Total size of the float workspace buffer (512 MiB).
pub const WORKSPACE_FLOAT_SIZE: usize = 512 * 1024 * 1024;

/// Size of the int workspace buffer (128 MiB).
pub const WORKSPACE_INT_SIZE: usize = 128 * 1024 * 1024;

/// Size of the FlashInfer plan region within the float buffer.
pub const FLASHINFER_PLAN_FLOAT_SIZE: usize = 256 * 1024 * 1024;

/// Offset where GEMM scratch space begins within the float buffer.
pub const GEMM_SCRATCH_FLOAT_OFFSET: usize = FLASHINFER_PLAN_FLOAT_SIZE;

/// Size of the GEMM scratch region (used by CUTLASS operations).
pub const GEMM_SCRATCH_FLOAT_SIZE: usize = 256 * 1024 * 1024;

/// Dedicated CUTLASS buffer, independent of the attention backend.
#[cfg(feature = "cuda")]
pub const CUTLASS_WORKSPACE_FALLBACK_SIZE: usize = 512 * 1024 * 1024;

/// Device bytes for the selected kernels. Planning never initializes CUDA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackendWorkspace {
    pub flashinfer: usize,
    pub cutlass: usize,
}

impl BackendWorkspace {
    pub fn planned(flashinfer: bool, mla: bool, cutlass: bool) -> Self {
        Self {
            flashinfer: if cfg!(feature = "flashinfer") && flashinfer {
                WORKSPACE_INT_SIZE
                    + if mla {
                        WORKSPACE_FLOAT_SIZE
                    } else {
                        FLASHINFER_PLAN_FLOAT_SIZE
                    }
            } else {
                0
            },
            cutlass: if cfg!(feature = "cutlass") && cutlass {
                CUTLASS_WORKSPACE_FALLBACK_SIZE
            } else {
                0
            },
        }
    }
}

/// Describes a region within a workspace buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceRegion {
    pub offset: usize,
    pub size: usize,
}

/// Collection of all workspace regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceRegions {
    pub plan_float: WorkspaceRegion,
    pub gemm_scratch_float: WorkspaceRegion,
    pub plan_int: WorkspaceRegion,
}

/// Pre-computed workspace region definitions.
pub const WORKSPACE_REGIONS: WorkspaceRegions = WorkspaceRegions {
    plan_float: WorkspaceRegion {
        offset: 0,
        size: FLASHINFER_PLAN_FLOAT_SIZE,
    },
    gemm_scratch_float: WorkspaceRegion {
        offset: GEMM_SCRATCH_FLOAT_OFFSET,
        size: GEMM_SCRATCH_FLOAT_SIZE,
    },
    plan_int: WorkspaceRegion {
        offset: 0,
        size: WORKSPACE_INT_SIZE,
    },
};

/// Returns the workspace regions after validating they don't overlap.
pub fn workspace_regions() -> WorkspaceRegions {
    debug_assert!(
        WORKSPACE_REGIONS.plan_float.offset + WORKSPACE_REGIONS.plan_float.size
            <= WORKSPACE_FLOAT_SIZE
    );
    debug_assert!(
        WORKSPACE_REGIONS.gemm_scratch_float.offset
            >= WORKSPACE_REGIONS.plan_float.offset + WORKSPACE_REGIONS.plan_float.size
    );
    debug_assert!(
        WORKSPACE_REGIONS.gemm_scratch_float.offset + WORKSPACE_REGIONS.gemm_scratch_float.size
            <= WORKSPACE_FLOAT_SIZE
    );
    debug_assert!(
        WORKSPACE_REGIONS.plan_int.offset + WORKSPACE_REGIONS.plan_int.size <= WORKSPACE_INT_SIZE
    );
    WORKSPACE_REGIONS
}

/// Adds an offset to a base pointer, returning a pointer to the specified region.
pub fn add_workspace_offset(
    base: *mut std::ffi::c_void,
    region: WorkspaceRegion,
) -> *mut std::ffi::c_void {
    debug_assert!(!base.is_null());
    unsafe { (base as *mut u8).add(region.offset) as *mut std::ffi::c_void }
}

// ============================================================================
// CUDA-specific workspace management
// ============================================================================

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    #[cfg(feature = "flashinfer")]
    use candle_core::cuda_backend::cudarc::driver::result::event;

    /// Page-locked host buffer for FlashInfer scheduler operations.
    pub struct PinnedHostBuffer {
        ptr: *mut std::ffi::c_void,
        size: usize,
        #[cfg(feature = "flashinfer")]
        upload: Option<PlanUpload>,
    }

    impl PinnedHostBuffer {
        pub fn new(size: usize) -> Result<Self> {
            if size == 0 {
                candle_core::bail!("Pinned host buffer size must be > 0");
            }
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            unsafe {
                sys::lib()
                    .cuMemAllocHost_v2(&mut ptr, size)
                    .result()
                    .map_err(|e| {
                        candle_core::Error::Msg(format!("cuMemAllocHost_v2 failed: {e:?}"))
                    })?
            }
            if ptr.is_null() {
                candle_core::bail!("cuMemAllocHost_v2 returned null pointer");
            }
            Ok(Self {
                ptr,
                size,
                #[cfg(feature = "flashinfer")]
                upload: None,
            })
        }

        pub fn as_ptr(&self) -> *mut std::ffi::c_void {
            self.ptr
        }

        pub fn size(&self) -> usize {
            self.size
        }
    }

    // FlashInfer copies a plan from pinned host memory asynchronously. A
    // chunk without sampling can submit the next plan before that copy runs.
    // Wait only when a planner is about to overwrite the same host buffer.
    #[cfg(feature = "flashinfer")]
    struct PlanUpload {
        event: sys::CUevent,
        pending: bool,
    }

    #[cfg(feature = "flashinfer")]
    impl PlanUpload {
        fn wait(&mut self) -> Result<()> {
            if self.pending {
                // SAFETY: the owning pinned buffer keeps this event live.
                unsafe { event::synchronize(self.event) }.w()?;
                self.pending = false;
            }
            Ok(())
        }
    }

    /// Call after acquiring the eager workspace, before writing a new plan.
    /// Graph plans have separate storage. Per-layer runs only read device data.
    #[cfg(feature = "flashinfer")]
    pub(crate) fn wait_for_prefill_upload(full: bool) -> Result<()> {
        let slot = if full { &FULL_WORKSPACE } else { &WORKSPACE };
        slot.with_borrow_mut(|ws| {
            if let Some(upload) = ws.as_mut().and_then(|w| w.pinned_host.upload.as_mut()) {
                upload.wait()?;
            }
            Ok(())
        })
    }

    #[cfg(feature = "flashinfer")]
    pub(crate) fn record_prefill_upload(
        dev: &candle_core::cuda_backend::CudaDevice,
        full: bool,
    ) -> Result<()> {
        let slot = if full { &FULL_WORKSPACE } else { &WORKSPACE };
        slot.with_borrow_mut(|ws| {
            let workspace = ws
                .as_mut()
                .ok_or_else(|| candle_core::Error::msg("Missing FlashInfer prefill workspace"))?;
            let slot = &mut workspace.pinned_host.upload;
            if slot.is_none() {
                *slot = Some(PlanUpload {
                    event: event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING).w()?,
                    pending: false,
                });
            }
            let upload = slot.as_mut().unwrap();
            // SAFETY: the planner just enqueued the copy on this live stream.
            unsafe { event::record(upload.event, *dev.cu_stream()) }.w()?;
            upload.pending = true;
            Ok(())
        })
    }

    #[cfg(all(test, feature = "flashinfer"))]
    #[test]
    fn consecutive_prefill_plans_reuse_one_upload_event() -> Result<()> {
        use candle_core::{DType, Device};

        let dev = Device::new_cuda(0)?;
        let state = || {
            WORKSPACE.with_borrow(|ws| {
                let upload = ws.as_ref()?.pinned_host.upload.as_ref()?;
                Some((upload.event, upload.pending))
            })
        };
        let mut first = None;
        for len in [2048u32, 4096, 6144, 8192] {
            crate::flashinfer::prefill_plan(
                &dev,
                &[0, 2048],
                &[0, len / 64],
                &[len],
                2048,
                1,
                32,
                8,
                128,
                64,
                DType::BF16,
                None,
                Some(DType::BF16),
                false,
            )?;
            let (event, pending) = state().expect("prefill must record the plan copy");
            assert!(pending);
            assert_eq!(*first.get_or_insert(event), event);
        }
        wait_for_prefill_upload(false)?;
        assert_eq!(state(), first.map(|e| (e, false)));
        Ok(())
    }

    impl Drop for PinnedHostBuffer {
        fn drop(&mut self) {
            #[cfg(feature = "flashinfer")]
            if let Some(mut upload) = self.upload.take() {
                let _ = upload.wait();
                // SAFETY: this buffer is the sole owner of the event.
                let _ = unsafe { event::destroy(upload.event) };
            }
            if !self.ptr.is_null() {
                unsafe {
                    let _ = sys::lib().cuMemFreeHost(self.ptr).result();
                }
            }
        }
    }

    // SAFETY: The pinned buffer pointer is allocated per-thread and only accessed
    // within that thread's context.
    unsafe impl Send for PinnedHostBuffer {}

    /// Primary workspace for FlashInfer operations.
    pub struct FlashInferWorkspace {
        pub float_buffer: CudaSlice<u8>,
        pub int_buffer: CudaSlice<u8>,
        pub pinned_host: PinnedHostBuffer,
        pub device_ordinal: usize,
    }

    /// Dedicated CUTLASS workspace, kept separate from FlashInfer buffers.
    #[cfg(feature = "cutlass")]
    pub struct CutlassWorkspace {
        pub buffer: CudaSlice<u8>,
        pub size: usize,
        pub device_ordinal: usize,
    }

    /// Specialized FP8 workspace for FlashInfer blockscale operations.
    #[cfg(feature = "flashinfer")]
    pub struct FlashInferFp8Workspace {
        pub buffer: CudaSlice<u8>,
        pub size: usize,
        pub device_ordinal: usize,
    }

    thread_local! {
        /// Primary FlashInfer workspace (normal operations).
        #[cfg(feature = "flashinfer")]
        pub static WORKSPACE: std::cell::RefCell<Option<FlashInferWorkspace>> = const { std::cell::RefCell::new(None) };

        /// FlashInfer workspace for CUDA graph captures (separate to avoid interference).
        #[cfg(feature = "flashinfer")]
        pub static WORKSPACE_GRAPH: std::cell::RefCell<Option<FlashInferWorkspace>> = const { std::cell::RefCell::new(None) };

        // MLA requests the full float region. Never grow a plan allocation
        // in place since an existing graph may reference its address.
        #[cfg(feature = "flashinfer")]
        static FULL_WORKSPACE: std::cell::RefCell<Option<FlashInferWorkspace>> = const { std::cell::RefCell::new(None) };
        #[cfg(feature = "flashinfer")]
        static FULL_WORKSPACE_GRAPH: std::cell::RefCell<Option<FlashInferWorkspace>> = const { std::cell::RefCell::new(None) };

        /// Dedicated CUTLASS workspaces, split by execution domain so decode-graph
        /// and MTP/DFlash-verify-graph captures never alias the same device pointer.
        #[cfg(all(feature = "cuda", feature = "cutlass"))]
        pub static CUTLASS_WORKSPACE_EAGER: std::cell::RefCell<Option<CutlassWorkspace>> =
            const { std::cell::RefCell::new(None) };
        #[cfg(all(feature = "cuda", feature = "cutlass"))]
        pub static CUTLASS_WORKSPACE_DECODE_GRAPH: std::cell::RefCell<Option<CutlassWorkspace>> =
            const { std::cell::RefCell::new(None) };
        #[cfg(all(feature = "cuda", feature = "cutlass"))]
        pub static CUTLASS_WORKSPACE_MTP_GRAPH: std::cell::RefCell<Option<CutlassWorkspace>> =
            const { std::cell::RefCell::new(None) };

        /// Specialized FP8 blockscale workspace.
        #[cfg(feature = "flashinfer")]
        pub static FLASHINFER_FP8_WORKSPACE_EAGER: std::cell::RefCell<Option<FlashInferFp8Workspace>> = const { std::cell::RefCell::new(None) };
        #[cfg(feature = "flashinfer")]
        pub static FLASHINFER_FP8_WORKSPACE_DECODE_GRAPH: std::cell::RefCell<Option<FlashInferFp8Workspace>> = const { std::cell::RefCell::new(None) };
        #[cfg(feature = "flashinfer")]
        pub static FLASHINFER_FP8_WORKSPACE_MTP_GRAPH: std::cell::RefCell<Option<FlashInferFp8Workspace>> = const { std::cell::RefCell::new(None) };
    }

    /// Inspect this worker's main device buffers without initializing any.
    pub fn allocated_backend_workspace() -> BackendWorkspace {
        #[allow(unused_mut)]
        let mut bytes = BackendWorkspace::default();
        #[cfg(feature = "flashinfer")]
        {
            use candle_core::cuda_backend::cudarc::driver::DeviceSlice;
            for slot in [
                &WORKSPACE,
                &WORKSPACE_GRAPH,
                &FULL_WORKSPACE,
                &FULL_WORKSPACE_GRAPH,
            ] {
                bytes.flashinfer += slot.with_borrow(|ws| {
                    ws.as_ref()
                        .map_or(0, |w| w.float_buffer.len() + w.int_buffer.len())
                });
            }
            for slot in [
                &FLASHINFER_FP8_WORKSPACE_EAGER,
                &FLASHINFER_FP8_WORKSPACE_DECODE_GRAPH,
                &FLASHINFER_FP8_WORKSPACE_MTP_GRAPH,
            ] {
                bytes.flashinfer += slot.with_borrow(|ws| ws.as_ref().map_or(0, |w| w.size));
            }
        }
        #[cfg(feature = "cutlass")]
        for slot in [
            &CUTLASS_WORKSPACE_EAGER,
            &CUTLASS_WORKSPACE_DECODE_GRAPH,
            &CUTLASS_WORKSPACE_MTP_GRAPH,
        ] {
            bytes.cutlass += slot.with_borrow(|ws| ws.as_ref().map_or(0, |w| w.size));
        }
        bytes
    }

    /// Initializes or retrieves the FlashInfer workspace for the given device.
    ///
    /// Returns (float_ptr, int_ptr, pinned_host_ptr, pinned_host_size).
    #[cfg(feature = "flashinfer")]
    pub fn get_or_init_workspace(
        dev: &candle_core::cuda_backend::CudaDevice,
        for_cuda_graph: bool,
    ) -> Result<(
        *mut std::ffi::c_void,
        *mut std::ffi::c_void,
        *mut std::ffi::c_void,
        usize,
    )> {
        flashinfer_buffers(dev, for_cuda_graph, true)
    }

    #[cfg(feature = "flashinfer")]
    fn flashinfer_buffers(
        dev: &candle_core::cuda_backend::CudaDevice,
        for_cuda_graph: bool,
        full: bool,
    ) -> Result<(
        *mut std::ffi::c_void,
        *mut std::ffi::c_void,
        *mut std::ffi::c_void,
        usize,
    )> {
        let ws_cell = match (full, for_cuda_graph) {
            (false, false) => &WORKSPACE,
            (false, true) => &WORKSPACE_GRAPH,
            (true, false) => &FULL_WORKSPACE,
            (true, true) => &FULL_WORKSPACE_GRAPH,
        };
        let float_size = if full {
            WORKSPACE_FLOAT_SIZE
        } else {
            FLASHINFER_PLAN_FLOAT_SIZE
        };
        ws_cell.with(|ws| {
            let mut ws = ws.borrow_mut();
            let ordinal = dev.ordinal();

            let needs_init = match ws.as_ref() {
                None => true,
                Some(existing) => existing.device_ordinal != ordinal,
            };

            if needs_init {
                let float_buffer = unsafe { dev.alloc::<u8>(float_size) }.w()?;
                let int_buffer = unsafe { dev.alloc::<u8>(WORKSPACE_INT_SIZE) }.w()?;
                let pinned_host = PinnedHostBuffer::new(WORKSPACE_INT_SIZE)?;
                *ws = Some(FlashInferWorkspace {
                    float_buffer,
                    int_buffer,
                    pinned_host,
                    device_ordinal: ordinal,
                });
            }

            let workspace = ws.as_ref().unwrap();
            Ok((
                *workspace.float_buffer.device_ptr() as *mut std::ffi::c_void,
                *workspace.int_buffer.device_ptr() as *mut std::ffi::c_void,
                workspace.pinned_host.as_ptr(),
                workspace.pinned_host.size(),
            ))
        })
    }

    /// Returns workspace pointers for FlashInfer plan operations.
    ///
    /// Returns (float_ptr, float_size, int_ptr, int_size, page_locked_ptr, page_locked_size).
    #[cfg(feature = "flashinfer")]
    pub fn get_plan_workspace(
        dev: &candle_core::cuda_backend::CudaDevice,
        for_cuda_graph: bool,
    ) -> Result<(
        *mut std::ffi::c_void,
        usize,
        *mut std::ffi::c_void,
        usize,
        *mut std::ffi::c_void,
        usize,
    )> {
        let regions = workspace_regions();
        let (float_ptr, int_ptr, page_locked_ptr, page_locked_size) =
            flashinfer_buffers(dev, for_cuda_graph, false)?;
        Ok((
            add_workspace_offset(float_ptr, regions.plan_float),
            regions.plan_float.size,
            add_workspace_offset(int_ptr, regions.plan_int),
            regions.plan_int.size,
            page_locked_ptr,
            page_locked_size,
        ))
    }

    /// Returns the FlashInfer GEMM scratch region from the shared float buffer.
    ///
    /// This remains available for FlashInfer-owned scratch usage, but CUTLASS uses
    /// a separate dedicated workspace.
    #[cfg(feature = "flashinfer")]
    pub fn get_gemm_scratch_workspace(
        dev: &candle_core::cuda_backend::CudaDevice,
    ) -> Result<(*mut std::ffi::c_void, usize)> {
        let regions = workspace_regions();
        let (float_ptr, _, _, _) = get_or_init_workspace(dev, false)?;
        Ok((
            add_workspace_offset(float_ptr, regions.gemm_scratch_float),
            regions.gemm_scratch_float.size,
        ))
    }

    #[cfg(all(feature = "cuda", feature = "cutlass"))]
    fn get_or_init_cutlass_workspace_slot(
        cell: &std::cell::RefCell<Option<CutlassWorkspace>>,
        dev: &candle_core::cuda_backend::CudaDevice,
        required_size: usize,
    ) -> Result<(*mut std::ffi::c_void, usize)> {
        let mut slot = cell.borrow_mut();
        let ordinal = dev.ordinal();
        let alloc_size = required_size.max(CUTLASS_WORKSPACE_FALLBACK_SIZE).max(1);
        let needs_init = match slot.as_ref() {
            None => true,
            Some(existing) => existing.device_ordinal != ordinal || existing.size < alloc_size,
        };

        if needs_init {
            let buffer = unsafe { dev.alloc::<u8>(alloc_size) }.w()?;
            *slot = Some(CutlassWorkspace {
                buffer,
                size: alloc_size,
                device_ordinal: ordinal,
            });
        }

        let ws = slot.as_ref().unwrap();
        Ok((*ws.buffer.device_ptr() as *mut std::ffi::c_void, ws.size))
    }

    /// Returns the dedicated CUTLASS workspace for the current FP8/NVFP4 execution domain.
    ///
    /// Even when `flashinfer` is enabled, CUTLASS does not alias the FlashInfer
    /// float buffer because that shared path is not stable for the FP8 CUTLASS GEMM kernels.
    /// Domain splitting keeps decode-graph and MTP-verify-graph captured addresses stable.
    #[cfg(all(feature = "cuda", feature = "cutlass"))]
    pub fn get_cutlass_workspace(
        dev: &candle_core::cuda_backend::CudaDevice,
        required_size: usize,
    ) -> Result<(*mut std::ffi::c_void, usize)> {
        match crate::graph_workspace::graph_workspace_domain() {
            crate::graph_workspace::GraphWorkspaceDomain::Eager => CUTLASS_WORKSPACE_EAGER
                .with(|cell| get_or_init_cutlass_workspace_slot(cell, dev, required_size)),
            crate::graph_workspace::GraphWorkspaceDomain::DecodeGraph => {
                CUTLASS_WORKSPACE_DECODE_GRAPH
                    .with(|cell| get_or_init_cutlass_workspace_slot(cell, dev, required_size))
            }
            crate::graph_workspace::GraphWorkspaceDomain::MtpGraph => CUTLASS_WORKSPACE_MTP_GRAPH
                .with(|cell| get_or_init_cutlass_workspace_slot(cell, dev, required_size)),
        }
    }

    /// Alias for CUTLASS workspace in MoE context.
    #[cfg(all(feature = "cuda", feature = "cutlass"))]
    pub fn get_moe_cutlass_workspace(
        dev: &candle_core::cuda_backend::CudaDevice,
        required_size: usize,
    ) -> Result<(*mut std::ffi::c_void, usize)> {
        get_cutlass_workspace(dev, required_size)
    }

    /// Grow-only scratch for dense NVFP4 hardware W4A4 (quantize + CUTLASS GEMM).
    ///
    /// Per-call `Tensor::zeros` for act_packed/scales/alpha is not CUDA-graph safe:
    /// those addresses are baked into the captured graph and must come from a
    /// stable, domain-scoped pool (same pattern as FP8 grouped-GEMM scratch).
    #[cfg(feature = "cutlass")]
    pub struct Nvfp4HwScratchPool {
        pub act_packed: CudaSlice<u8>,
        pub act_packed_bytes: usize,
        pub act_scales: CudaSlice<u8>,
        pub act_scales_bytes: usize,
        pub act_scales_swizzled: CudaSlice<u8>,
        pub act_scales_swizzled_bytes: usize,
        pub wscale_swizzled: CudaSlice<u8>,
        pub wscale_swizzled_bytes: usize,
        pub alpha: CudaSlice<u8>,
        pub sf_scale: CudaSlice<u8>,
        pub online_scale: CudaSlice<u8>,
        pub device_ordinal: usize,
    }

    #[cfg(feature = "cutlass")]
    thread_local! {
        static NVFP4_HW_SCRATCH_EAGER: std::cell::RefCell<Option<Nvfp4HwScratchPool>> =
            const { std::cell::RefCell::new(None) };
        static NVFP4_HW_SCRATCH_DECODE_GRAPH: std::cell::RefCell<Option<Nvfp4HwScratchPool>> =
            const { std::cell::RefCell::new(None) };
        static NVFP4_HW_SCRATCH_MTP_GRAPH: std::cell::RefCell<Option<Nvfp4HwScratchPool>> =
            const { std::cell::RefCell::new(None) };
    }

    #[cfg(feature = "cutlass")]
    pub struct Nvfp4HwScratchPtrs {
        pub act_packed: *mut std::ffi::c_void,
        pub act_scales: *mut std::ffi::c_void,
        pub act_scales_swizzled: *mut std::ffi::c_void,
        pub wscale_swizzled: *mut std::ffi::c_void,
        pub alpha: *mut f32,
        pub sf_scale: *mut f32,
        pub online_scale: *mut f32,
    }

    #[cfg(feature = "cutlass")]
    fn get_nvfp4_hw_scratch_from_pool(
        cell: &std::cell::RefCell<Option<Nvfp4HwScratchPool>>,
        dev: &candle_core::cuda_backend::CudaDevice,
        act_packed_bytes: usize,
        act_scales_bytes: usize,
        act_scales_swizzled_bytes: usize,
        wscale_swizzled_bytes: usize,
    ) -> Result<Nvfp4HwScratchPtrs> {
        let mut slot = cell.borrow_mut();
        let ordinal = dev.ordinal();
        let needs_realloc = match slot.as_ref() {
            None => true,
            Some(p) => {
                p.device_ordinal != ordinal
                    || p.act_packed_bytes < act_packed_bytes
                    || p.act_scales_bytes < act_scales_bytes
                    || p.act_scales_swizzled_bytes < act_scales_swizzled_bytes
                    || p.wscale_swizzled_bytes < wscale_swizzled_bytes
            }
        };

        if needs_realloc {
            let old = slot.take();
            let (ap, as_, asw, ws) = if let Some(ref prev) = old {
                (
                    act_packed_bytes.max(prev.act_packed_bytes),
                    act_scales_bytes.max(prev.act_scales_bytes),
                    act_scales_swizzled_bytes.max(prev.act_scales_swizzled_bytes),
                    wscale_swizzled_bytes.max(prev.wscale_swizzled_bytes),
                )
            } else {
                (
                    act_packed_bytes,
                    act_scales_bytes,
                    act_scales_swizzled_bytes,
                    wscale_swizzled_bytes,
                )
            };
            drop(old);
            *slot = Some(Nvfp4HwScratchPool {
                act_packed: unsafe { dev.alloc::<u8>(ap.max(1)) }.w()?,
                act_packed_bytes: ap,
                act_scales: unsafe { dev.alloc::<u8>(as_.max(1)) }.w()?,
                act_scales_bytes: as_,
                act_scales_swizzled: unsafe { dev.alloc::<u8>(asw.max(1)) }.w()?,
                act_scales_swizzled_bytes: asw,
                wscale_swizzled: unsafe { dev.alloc::<u8>(ws.max(1)) }.w()?,
                wscale_swizzled_bytes: ws,
                alpha: unsafe { dev.alloc::<u8>(4) }.w()?,
                sf_scale: unsafe { dev.alloc::<u8>(4) }.w()?,
                online_scale: unsafe { dev.alloc::<u8>(8) }.w()?,
                device_ordinal: ordinal,
            });
        }

        let pool = slot.as_ref().unwrap();
        Ok(Nvfp4HwScratchPtrs {
            act_packed: *pool.act_packed.device_ptr() as *mut std::ffi::c_void,
            act_scales: *pool.act_scales.device_ptr() as *mut std::ffi::c_void,
            act_scales_swizzled: *pool.act_scales_swizzled.device_ptr() as *mut std::ffi::c_void,
            wscale_swizzled: *pool.wscale_swizzled.device_ptr() as *mut std::ffi::c_void,
            alpha: *pool.alpha.device_ptr() as *mut f32,
            sf_scale: *pool.sf_scale.device_ptr() as *mut f32,
            online_scale: *pool.online_scale.device_ptr() as *mut f32,
        })
    }

    #[cfg(feature = "cutlass")]
    pub fn get_nvfp4_hw_scratch(
        dev: &candle_core::cuda_backend::CudaDevice,
        act_packed_bytes: usize,
        act_scales_bytes: usize,
        act_scales_swizzled_bytes: usize,
        wscale_swizzled_bytes: usize,
    ) -> Result<Nvfp4HwScratchPtrs> {
        match crate::graph_workspace::graph_workspace_domain() {
            crate::graph_workspace::GraphWorkspaceDomain::Eager => {
                NVFP4_HW_SCRATCH_EAGER.with(|cell| {
                    get_nvfp4_hw_scratch_from_pool(
                        cell,
                        dev,
                        act_packed_bytes,
                        act_scales_bytes,
                        act_scales_swizzled_bytes,
                        wscale_swizzled_bytes,
                    )
                })
            }
            crate::graph_workspace::GraphWorkspaceDomain::DecodeGraph => {
                NVFP4_HW_SCRATCH_DECODE_GRAPH.with(|cell| {
                    get_nvfp4_hw_scratch_from_pool(
                        cell,
                        dev,
                        act_packed_bytes,
                        act_scales_bytes,
                        act_scales_swizzled_bytes,
                        wscale_swizzled_bytes,
                    )
                })
            }
            crate::graph_workspace::GraphWorkspaceDomain::MtpGraph => NVFP4_HW_SCRATCH_MTP_GRAPH
                .with(|cell| {
                    get_nvfp4_hw_scratch_from_pool(
                        cell,
                        dev,
                        act_packed_bytes,
                        act_scales_bytes,
                        act_scales_swizzled_bytes,
                        wscale_swizzled_bytes,
                    )
                }),
        }
    }

    /// Thread-local pool for MoE NVFP4 hardware activation buffers.
    ///
    /// The Blackwell CUTLASS path allocates several large temporary tensors
    /// (gathered, act_packed, act_scales, rep_out, output) that scale with
    /// `size_m = num_tokens × topk`. By pooling these as grow-only raw
    /// `CudaSlice` buffers, we avoid per-call `cudaMalloc`/`cudaFree` overhead
    /// and reduce peak memory from allocation-deallocation hysteresis.
    #[cfg(feature = "cutlass")]
    pub struct MoeActivationPool {
        pub gathered: CudaSlice<u8>,
        pub gathered_bytes: usize,
        pub act_packed: CudaSlice<u8>,
        pub act_packed_bytes: usize,
        pub act_scales: CudaSlice<u8>,
        pub act_scales_bytes: usize,
        pub rep_out: CudaSlice<u8>,
        pub rep_out_bytes: usize,
        pub metadata: CudaSlice<u8>,
        pub metadata_bytes: usize,
        pub device_ordinal: usize,
    }

    #[cfg(feature = "cutlass")]
    thread_local! {
        pub static MOE_ACTIVATION_POOL: std::cell::RefCell<Option<MoeActivationPool>> = const { std::cell::RefCell::new(None) };
    }

    #[cfg(feature = "cutlass")]
    pub struct MoePoolBuffers {
        pub gathered_ptr: u64,
        pub act_packed_ptr: u64,
        pub act_scales_ptr: u64,
        pub rep_out_ptr: u64,
        pub metadata_ptr: u64,
    }

    #[cfg(feature = "cutlass")]
    pub fn get_moe_activation_pool(
        dev: &candle_core::cuda_backend::CudaDevice,
        gathered_bytes: usize,
        act_packed_bytes: usize,
        act_scales_bytes: usize,
        rep_out_bytes: usize,
        _output_bytes: usize,
        metadata_bytes: usize,
    ) -> Result<MoePoolBuffers> {
        MOE_ACTIVATION_POOL.with(|cell| {
            let mut slot = cell.borrow_mut();
            let ordinal = dev.ordinal();

            let needs_realloc = match slot.as_ref() {
                None => true,
                Some(p) => {
                    p.device_ordinal != ordinal
                        || p.gathered_bytes < gathered_bytes
                        || p.act_packed_bytes < act_packed_bytes
                        || p.act_scales_bytes < act_scales_bytes
                        || p.rep_out_bytes < rep_out_bytes
                        || p.metadata_bytes < metadata_bytes
                }
            };

            if needs_realloc {
                // Grow-only: CudaSlice Drop uses free_async on the device stream,
                // and the subsequent alloc is also stream-ordered — no host sync.
                let old = slot.take();
                let (g_sz, ap_sz, as_sz, r_sz, m_sz) = if let Some(ref prev) = old {
                    (
                        gathered_bytes.max(prev.gathered_bytes),
                        act_packed_bytes.max(prev.act_packed_bytes),
                        act_scales_bytes.max(prev.act_scales_bytes),
                        rep_out_bytes.max(prev.rep_out_bytes),
                        metadata_bytes.max(prev.metadata_bytes),
                    )
                } else {
                    (
                        gathered_bytes,
                        act_packed_bytes,
                        act_scales_bytes,
                        rep_out_bytes,
                        metadata_bytes,
                    )
                };
                drop(old);
                let gathered = unsafe { dev.alloc::<u8>(g_sz.max(1)) }.w()?;
                let act_packed = unsafe { dev.alloc::<u8>(ap_sz.max(1)) }.w()?;
                let act_scales = unsafe { dev.alloc::<u8>(as_sz.max(1)) }.w()?;
                let rep_out = unsafe { dev.alloc::<u8>(r_sz.max(1)) }.w()?;
                let metadata = unsafe { dev.alloc::<u8>(m_sz.max(1)) }.w()?;
                *slot = Some(MoeActivationPool {
                    gathered,
                    gathered_bytes: g_sz,
                    act_packed,
                    act_packed_bytes: ap_sz,
                    act_scales,
                    act_scales_bytes: as_sz,
                    rep_out,
                    rep_out_bytes: r_sz,
                    metadata,
                    metadata_bytes: m_sz,
                    device_ordinal: ordinal,
                });
            }

            let pool = slot.as_ref().unwrap();
            Ok(MoePoolBuffers {
                gathered_ptr: *pool.gathered.device_ptr(),
                act_packed_ptr: *pool.act_packed.device_ptr(),
                act_scales_ptr: *pool.act_scales.device_ptr(),
                rep_out_ptr: *pool.rep_out.device_ptr(),
                metadata_ptr: *pool.metadata.device_ptr(),
            })
        })
    }

    /// Returns the FlashInfer FP8 blockscale workspace.
    ///
    /// This is a separate workspace used by the TRT-LLM blockscale FP8 GEMM runners,
    /// which have different allocation requirements than the standard GEMM scratch.
    #[cfg(feature = "flashinfer")]
    pub fn get_or_init_flashinfer_fp8_workspace(
        dev: &candle_core::cuda_backend::CudaDevice,
        required_size: usize,
    ) -> Result<(*mut std::ffi::c_void, usize)> {
        let init = |cell: &std::cell::RefCell<Option<FlashInferFp8Workspace>>| {
            let mut slot = cell.borrow_mut();
            let ordinal = dev.ordinal();

            let needs_init = match slot.as_ref() {
                None => true,
                Some(existing) => {
                    existing.device_ordinal != ordinal || existing.size < required_size
                }
            };

            if needs_init {
                let alloc_size = required_size.max(1);
                let buffer = unsafe { dev.alloc::<u8>(alloc_size) }.w()?;
                *slot = Some(FlashInferFp8Workspace {
                    buffer,
                    size: alloc_size,
                    device_ordinal: ordinal,
                });
            }

            let ws = slot.as_ref().unwrap();
            Ok((*ws.buffer.device_ptr() as *mut std::ffi::c_void, ws.size))
        };

        match crate::graph_workspace::graph_workspace_domain() {
            crate::graph_workspace::GraphWorkspaceDomain::Eager => {
                FLASHINFER_FP8_WORKSPACE_EAGER.with(init)
            }
            crate::graph_workspace::GraphWorkspaceDomain::DecodeGraph => {
                FLASHINFER_FP8_WORKSPACE_DECODE_GRAPH.with(init)
            }
            crate::graph_workspace::GraphWorkspaceDomain::MtpGraph => {
                FLASHINFER_FP8_WORKSPACE_MTP_GRAPH.with(init)
            }
        }
    }

    /// Grow-only workspace for native (non-FlashInfer) MLA split-K decode temps.
    ///
    /// Layout (all f32):
    /// ```text
    /// [tmp_out | tmp_max | tmp_sum]
    /// tmp_out: [num_seqs, num_heads, max_partitions, kv_lora_rank]
    /// tmp_max / tmp_sum: [num_seqs, num_heads, max_partitions]
    /// ```
    ///
    /// Lazily allocated on first `mla_paged_decode` use (typically graph warmup)
    /// and grown when a larger request arrives. Separate eager / graph slots keep
    /// CUDA-graph-captured addresses stable.
    pub struct MlaDecodeWorkspace {
        pub buffer: CudaSlice<u8>,
        pub size: usize,
        pub device_ordinal: usize,
    }

    thread_local! {
        static MLA_DECODE_WORKSPACE_EAGER: std::cell::RefCell<Option<MlaDecodeWorkspace>> =
            const { std::cell::RefCell::new(None) };
        static MLA_DECODE_WORKSPACE_DECODE_GRAPH: std::cell::RefCell<Option<MlaDecodeWorkspace>> =
            const { std::cell::RefCell::new(None) };
        static MLA_DECODE_WORKSPACE_MTP_GRAPH: std::cell::RefCell<Option<MlaDecodeWorkspace>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Pointers into the cached MLA decode workspace.
    pub struct MlaDecodeWorkspacePtrs {
        pub tmp_out: *mut std::ffi::c_void,
        pub tmp_max: *mut std::ffi::c_void,
        pub tmp_sum: *mut std::ffi::c_void,
    }

    /// Bytes required for native MLA split-K decode temps.
    pub fn mla_decode_workspace_bytes(
        num_seqs: usize,
        num_heads: usize,
        max_partitions: usize,
        kv_lora_rank: usize,
    ) -> usize {
        let out_elems = num_seqs
            .saturating_mul(num_heads)
            .saturating_mul(max_partitions)
            .saturating_mul(kv_lora_rank);
        let meta_elems = num_seqs
            .saturating_mul(num_heads)
            .saturating_mul(max_partitions);
        // tmp_out + tmp_max + tmp_sum, all f32
        (out_elems.saturating_add(meta_elems.saturating_mul(2))).saturating_mul(4)
    }

    /// Get or grow the native MLA decode workspace; returns (tmp_out, tmp_max, tmp_sum).
    pub fn get_or_init_mla_decode_workspace(
        dev: &candle_core::cuda_backend::CudaDevice,
        num_seqs: usize,
        num_heads: usize,
        max_partitions: usize,
        kv_lora_rank: usize,
    ) -> Result<MlaDecodeWorkspacePtrs> {
        let out_elems = num_seqs
            .saturating_mul(num_heads)
            .saturating_mul(max_partitions)
            .saturating_mul(kv_lora_rank);
        let meta_elems = num_seqs
            .saturating_mul(num_heads)
            .saturating_mul(max_partitions);
        let out_bytes = out_elems.saturating_mul(4);
        let meta_bytes = meta_elems.saturating_mul(4);
        let required = out_bytes
            .saturating_add(meta_bytes)
            .saturating_add(meta_bytes)
            .max(1);

        let init = |cell: &std::cell::RefCell<Option<MlaDecodeWorkspace>>| {
            let mut slot = cell.borrow_mut();
            let ordinal = dev.ordinal();
            let needs_init = match slot.as_ref() {
                None => true,
                Some(existing) => existing.device_ordinal != ordinal || existing.size < required,
            };

            if needs_init {
                let buffer = unsafe { dev.alloc::<u8>(required) }.w()?;
                *slot = Some(MlaDecodeWorkspace {
                    buffer,
                    size: required,
                    device_ordinal: ordinal,
                });
            }

            let ws = slot.as_ref().unwrap();
            let base = *ws.buffer.device_ptr() as *mut u8;
            Ok(MlaDecodeWorkspacePtrs {
                tmp_out: base as *mut std::ffi::c_void,
                tmp_max: unsafe { base.add(out_bytes) } as *mut std::ffi::c_void,
                tmp_sum: unsafe { base.add(out_bytes.saturating_add(meta_bytes)) }
                    as *mut std::ffi::c_void,
            })
        };

        match crate::graph_workspace::graph_workspace_domain() {
            crate::graph_workspace::GraphWorkspaceDomain::Eager => {
                MLA_DECODE_WORKSPACE_EAGER.with(init)
            }
            crate::graph_workspace::GraphWorkspaceDomain::DecodeGraph => {
                MLA_DECODE_WORKSPACE_DECODE_GRAPH.with(init)
            }
            crate::graph_workspace::GraphWorkspaceDomain::MtpGraph => {
                MLA_DECODE_WORKSPACE_MTP_GRAPH.with(init)
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_regions_do_not_overlap_and_fit() {
        let regions = workspace_regions();
        assert_eq!(regions.plan_float.offset, 0);
        assert_eq!(regions.plan_int.offset, 0);
        assert_eq!(regions.gemm_scratch_float.size, GEMM_SCRATCH_FLOAT_SIZE);
        assert!(regions.plan_float.size <= WORKSPACE_FLOAT_SIZE);
        assert!(regions.plan_int.size <= WORKSPACE_INT_SIZE);
        assert_eq!(
            regions.plan_float.offset + regions.plan_float.size,
            regions.gemm_scratch_float.offset
        );
        assert!(
            regions.gemm_scratch_float.offset + regions.gemm_scratch_float.size
                <= WORKSPACE_FLOAT_SIZE
        );
    }

    #[test]
    fn constants_are_consistent() {
        assert_eq!(WORKSPACE_FLOAT_SIZE, 512 * 1024 * 1024);
        assert_eq!(WORKSPACE_INT_SIZE, 128 * 1024 * 1024);
        assert_eq!(FLASHINFER_PLAN_FLOAT_SIZE, 256 * 1024 * 1024);
        assert_eq!(GEMM_SCRATCH_FLOAT_SIZE, 256 * 1024 * 1024);
        assert_eq!(GEMM_SCRATCH_FLOAT_OFFSET, FLASHINFER_PLAN_FLOAT_SIZE);
    }
}

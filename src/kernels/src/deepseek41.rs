//! ABI of deepseek41.cu. Buffers, layer placement and graph lifetime are owned by the caller.
pub type Ptr = *mut u8;
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Matrix {
    pub data: Ptr,
    pub kind: i32,
}
#[repr(C)]
#[derive(Default, Clone)]
pub struct Layer {
    pub af: Ptr,
    pub ab: Ptr,
    pub a_scale: Ptr,
    pub ff: Ptr,
    pub fb: Ptr,
    pub f_scale: Ptr,
    pub an: Ptr,
    pub ffn_norm: Ptr,
    pub qn: Ptr,
    pub kn: Ptr,
    pub sink: Ptr,
    pub bias: Ptr,
    pub cn: Ptr,
    pub eg_gate: Ptr,
    pub ikn: Ptr,
    pub iq: Matrix,
    pub ik: Matrix,
    pub iw: Matrix,
    pub qa: Matrix,
    pub qb: Matrix,
    pub kv: Matrix,
    pub oa: Matrix,
    pub ob: Matrix,
    pub router: Matrix,
    pub sg: Matrix,
    pub su: Matrix,
    pub sd: Matrix,
    pub ck: Matrix,
    pub cg: Matrix,
    pub eg_kv: Matrix,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
    pub host: [Ptr; 3],
    pub bytes: [u64; 3],
    pub slots: i32,
    pub resident: i32,
    pub engram_kind: i32,
}
#[repr(C)]
pub struct DraftCpu {
    pub input: Ptr,
    pub ids: Ptr,
    pub output: Ptr,
    pub run: unsafe extern "system" fn(Ptr),
    pub jobs: [Ptr; 3],
}
extern "C" {
    pub fn ds41_prompt_cache_range(
        s: Ptr,
        rows: Ptr,
        owner: Ptr,
        n: i32,
        overwritten: i32,
        layers: i32,
    ) -> i32;
    pub fn ds41_layer_size() -> usize;
    pub fn ds41_work_size() -> usize;
    pub fn ds41_seed(w: Ptr, layer: i32, slots: i32) -> i32;
    pub fn ds41_cache_bytes(layers: usize) -> usize;
    pub fn ds41_init(w: Ptr, layers: i32) -> i32;
    pub fn ds41_page_bytes(layers: usize) -> usize;
    pub fn ds41_ring_bytes(pages: usize, tokens: usize, layers: usize) -> usize;
    pub fn ds41_score_bytes(context: usize) -> usize;
    pub fn ds41_bind(
        w: Ptr,
        pool: Ptr,
        offset: i32,
        ring: usize,
        scores: Ptr,
        layers: usize,
    ) -> i32;
    pub fn ds41_input(s: Ptr, w: Ptr, p: i32, token: i32, pages: *const u32) -> i32;
    pub fn ds41_inputs(
        s: Ptr,
        w: Ptr,
        first: i32,
        count: i32,
        ids: *const u32,
        pages: *const u32,
    ) -> i32;
    pub fn ds41_gather_rows(s: Ptr, w: Ptr, cache: *const u8, index: *const u32, n: i32) -> i32;
    pub fn ds41_reuse_rows(s: Ptr, w: Ptr, slot: *const u8) -> i32;
    pub fn ds41_rows(s: Ptr, w: Ptr, src: *const u8) -> i32;
    pub fn ds41_output(s: Ptr, w: Ptr, dst: *mut f32) -> i32;
    pub fn ds41_exchange(s: Ptr, w: Ptr, data: *mut f32, send: bool, n: i32, shared: bool) -> i32;
    pub fn ds41_route_sample(s: Ptr, w: Ptr, out: Ptr, layers: i32) -> i32;
    pub fn ds41_stats(w: Ptr, layer: i32, out: *mut u64) -> i32;
    pub fn ds41_layer(s: Ptr, w: Ptr, l: *const Layer, i: i32, indexed: bool, cache: Ptr);
    pub fn ds41_window_only(
        s: Ptr,
        w: Ptr,
        l: *const Layer,
        i: i32,
        n: i32,
        scratch: Ptr,
        blas: Ptr,
    ) -> i32;
    pub fn ds41_layers(s: Ptr, w: Ptr, l: *const Layer, i: i32, indexed: bool, cache: Ptr, n: i32);
    pub fn ds41_misses(s: Ptr, w: Ptr, layer: i32, out: *mut u32) -> i32;
    pub fn ds41_apply_experts(s: Ptr, w: Ptr, layer: *const Layer);
    pub fn ds41_embed(s: Ptr, w: Ptr, m: Matrix, n: i32);
    pub fn ds41_prompt_bytes() -> usize;
    pub fn ds41_blas_new(s: Ptr, handle: *mut Ptr) -> i32;
    pub fn ds41_blas_free(handle: Ptr);
    pub fn ds41_prompt_layer(
        s: Ptr,
        w: Ptr,
        l: *const Layer,
        i: i32,
        indexed: bool,
        cache: Ptr,
        n: i32,
        max_length: i32,
        scratch: Ptr,
        handle: Ptr,
        pipeline: *const HostBranch,
    ) -> i32;
    pub fn ds41_heads(s: Ptr, w: Ptr, norm: Ptr, m: Matrix, n: i32);
    pub fn ds41_head(s: Ptr, w: Ptr, norm: Ptr, m: Matrix);
    pub fn ds41_unpack(src: Ptr, sc: Ptr, kind: i32, cols: i32, dst: Ptr, f32_out: bool, n: i32);
}
extern "C" {
    pub fn ds41_tap(s: Ptr, w: Ptr, index: i32);
    pub fn ds41_context(
        s: Ptr,
        w: Ptr,
        layers: *const Layer,
        projection: Matrix,
        norm: Ptr,
        history: Ptr,
        n: i32,
    );
    pub fn ds41_draft(
        s: Ptr,
        block: Ptr,
        history: Ptr,
        layers: *const Layer,
        embedding: Matrix,
        head: Matrix,
        norm: Ptr,
        transition: Ptr,
        projection: Ptr,
        confidence: Ptr,
        cpu: *const DraftCpu,
    ) -> i32;
    pub fn ds41_candidates(s: Ptr, block: Ptr, tokens: *mut u32, scores: *mut f32) -> i32;
}

#[repr(C)]
#[derive(Default)]
pub struct HostBranch {
    stream: Ptr,
    begin: Ptr,
    end: Ptr,
}
#[repr(C)]
pub struct TargetCpu {
    pub input: Ptr,
    pub output: Ptr,
    pub ids: Ptr,
    pub freq: Ptr,
    pub run: unsafe extern "system" fn(Ptr),
    pub branch: HostBranch,
}
extern "C" {
    pub fn ds41_branch_init(b: *mut HostBranch) -> i32;
    pub fn ds41_branch_free(b: *mut HostBranch);
    pub fn ds41_iq_tables(iq1: *mut u64, xxs: *mut u64, iq2: *mut u64) -> i32;
    pub fn ds41_hybrid(
        s: Ptr,
        w: Ptr,
        l: *const Layer,
        i: i32,
        indexed: bool,
        cache: Ptr,
        n: i32,
        cpu: *const TargetCpu,
        job: Ptr,
    ) -> i32;
}

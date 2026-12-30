//! Optional DSpark routed experts on the host. The target always verifies
//! proposals using its original arithmetic. Only draft activations use Q8.
use super::{Device, DraftCpu, Layer, Ptr, Result, D, F};
use anyhow::ensure;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const STRIDE: usize = D * F / 32 * 17;
const ROWS: usize = 5;
const TOP: usize = 3;
const ROUTES: usize = ROWS * TOP;

pub(super) struct Host {
    pub args: DraftCpu,
    // Stable addresses for the CUDA graph. Stage drops its synchronized
    // stream and graph before dropping the draft and its worker pool.
    jobs: Box<[Job]>,
}
struct Job {
    pool: Arc<rayon::ThreadPool>,
    input: Ptr,
    ids: Ptr,
    output: Ptr,
    banks: [Ptr; 3],
    failed: AtomicBool,
}
impl Host {
    pub fn new(d: &mut Device, layers: &[Layer], threads: usize) -> Result<Self> {
        ensure!(
            supported(),
            "CPU DSpark requires x86-64 AVX-512 BW and VNNI"
        );
        ensure!(
            threads > 0 && threads <= std::thread::available_parallelism()?.get(),
            "invalid DSpark CPU thread count"
        );
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("dspark-{i}"))
                .build()?,
        );
        let input = d.alloc(ROWS * D * 4, true)?;
        let ids = d.alloc(ROUTES * 4, true)?;
        let output = d.alloc(ROUTES * D * 4, true)?;
        unsafe { std::ptr::write_bytes(output, 0, ROUTES * D * 4) };
        let mut jobs = layers
            .iter()
            .map(|layer| Job {
                pool: pool.clone(),
                input,
                ids,
                output,
                banks: layer.host,
                failed: AtomicBool::new(false),
            })
            .collect::<Box<[_]>>();
        let args = DraftCpu {
            input,
            ids,
            output,
            run,
            jobs: std::array::from_fn(|i| std::ptr::from_mut(&mut jobs[i]).cast()),
        };
        eprintln!("DSpark-3 CPU MXFP4, AVX-512 VNNI, {threads} threads");
        Ok(Self { args, jobs })
    }
    pub fn check(&self) -> Result<()> {
        ensure!(
            !self.jobs.iter().any(|j| j.failed.load(Ordering::Acquire)),
            "DSpark CPU expert computation failed"
        );
        Ok(())
    }
}
pub(super) fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// CUDA orders the two input copies, this callback and the output copy on
// one stream. Never unwind across the driver boundary or call CUDA here.
unsafe extern "system" fn run(data: Ptr) {
    let job = &*data.cast::<Job>();
    let output = std::slice::from_raw_parts_mut(job.output.cast::<f32>(), ROUTES * D);
    let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let ids = std::slice::from_raw_parts(job.ids.cast::<u32>(), ROUTES);
        if ids.iter().any(|&id| id >= 128) {
            return false;
        }
        let input = std::slice::from_raw_parts(job.input.cast::<f32>(), ROWS * D);
        let banks = job
            .banks
            .map(|p| std::slice::from_raw_parts(p, 128 * STRIDE));
        job.pool.install(|| experts(banks, ids, input, output));
        true
    }));
    if !matches!(ok, Ok(true)) {
        output.fill(0.);
        job.failed.store(true, Ordering::Release);
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Panel {
    even: [i32; 4],
    odd: [i32; 4],
    correction: i32,
    scale: f32,
}
const ZERO: Panel = Panel {
    even: [0; 4],
    odd: [0; 4],
    correction: 0,
    scale: 0.,
};
// Matrix rows are interleaved at load time. Each VNNI accumulator lane
// produces one output, without any horizontal reduction or extra weights.
pub(super) fn tile(w: &mut [u8], k: usize) {
    let (codes, scales) = w.split_at_mut(D * F / 2);
    let mut buf = vec![0; 16 * k / 2];
    for a in codes.chunks_exact_mut(16 * k / 2) {
        for (row, r) in a.chunks_exact(k / 2).enumerate() {
            for (j, v) in r.chunks_exact(4).enumerate() {
                let off = (j * 16 + row) * 4;
                buf[off..off + 4].copy_from_slice(v);
            }
        }
        a.copy_from_slice(&buf);
    }
    for a in scales.chunks_exact_mut(16 * k / 32) {
        for (row, r) in a.chunks_exact(k / 32).enumerate() {
            for (j, v) in r.iter().enumerate() {
                buf[j * 16 + row] = *v;
            }
        }
        a.copy_from_slice(&buf[..a.len()]);
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn pack(x: &[f32], dst: &mut [Panel]) {
    use std::arch::x86_64::*;
    for (v, q) in x.chunks_exact(32).zip(dst) {
        let a = _mm512_loadu_ps(v.as_ptr());
        let b = _mm512_loadu_ps(v.as_ptr().add(16));
        let max = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b)));
        let scale = max / 127.;
        let inv = _mm512_set1_ps(if scale == 0. { 1. } else { scale });
        let qa = _mm512_cvtps_epi32(_mm512_div_ps(a, inv));
        let qb = _mm512_cvtps_epi32(_mm512_div_ps(b, inv));
        let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
        q.even = std::mem::transmute(_mm512_cvtepi32_epi8(_mm512_permutex2var_epi32(
            qa, even, qb,
        )));
        q.odd = std::mem::transmute(_mm512_cvtepi32_epi8(_mm512_permutex2var_epi32(qa, odd, qb)));
        q.scale = scale * 0.5;
        q.correction = -12 * _mm512_reduce_add_epi32(_mm512_add_epi32(qa, qb));
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn dot16<const C: usize>(base: *const u8, row: usize, x: &[Panel], y: *mut f32) {
    use std::arch::x86_64::*;
    let table = _mm512_broadcast_i32x4(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    ));
    let mask = _mm512_set1_epi8(15);
    let mut acc = _mm512_setzero_ps();
    let codes = base.add(row * C / 2);
    let scales = base.add(D * F / 2 + row * C / 32);
    for (b, q) in x.iter().enumerate() {
        let e = _mm512_cvtepu8_epi32(_mm_loadu_si128(scales.add(b * 16).cast()));
        let bits = _mm512_max_epi32(_mm512_slli_epi32::<23>(e), _mm512_set1_epi32(1 << 22));
        let factor = _mm512_mul_ps(_mm512_castsi512_ps(bits), _mm512_set1_ps(q.scale));
        let mut sum = _mm512_set1_epi32(q.correction);
        for j in 0..4 {
            let bytes = _mm512_loadu_si512(codes.add(b * 256 + j * 64).cast());
            let lo = _mm512_shuffle_epi8(table, _mm512_and_si512(bytes, mask));
            let hi =
                _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16::<4>(bytes), mask));
            sum = _mm512_dpbusd_epi32(sum, lo, _mm512_set1_epi32(q.even[j]));
            sum = _mm512_dpbusd_epi32(sum, hi, _mm512_set1_epi32(q.odd[j]));
        }
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), factor, acc);
    }
    _mm512_storeu_ps(y, acc);
}
#[cfg(target_arch = "x86_64")]
fn experts(banks: [&[u8]; 3], ids: &[u32], input: &[f32], output: &mut [f32]) {
    use rayon::prelude::*;
    const TILE: usize = 64;
    let mut x = [ZERO; ROWS * D / 32];
    unsafe {
        pack(input, &mut x);
    }
    let mut hidden = vec![ZERO; ROUTES * F / 32];
    hidden
        .par_chunks_mut(TILE / 32)
        .enumerate()
        .for_each(|(t, dst)| {
            let r = t * TILE / F;
            let a = (r / TOP) * (D / 32);
            let src = &x[a..a + D / 32];
            let mut gate = [0.; TILE];
            let mut up = [0.; TILE];
            let k = ids[r] as usize * STRIDE;
            for j in (0..TILE).step_by(16) {
                let row = t * TILE % F + j;
                unsafe {
                    dot16::<D>(banks[0][k..].as_ptr(), row, src, gate.as_mut_ptr().add(j));
                    dot16::<D>(banks[1][k..].as_ptr(), row, src, up.as_mut_ptr().add(j));
                }
            }
            for j in 0..TILE {
                let g = gate[j].min(10.);
                gate[j] = g / (1. + (-g).exp()) * up[j].clamp(-10., 10.);
            }
            unsafe {
                pack(&gate, dst);
            }
        });
    output
        .par_chunks_mut(TILE)
        .enumerate()
        .for_each(|(t, dst)| {
            let r = t * TILE / D;
            let src = &hidden[r * (F / 32)..(r + 1) * (F / 32)];
            let k = ids[r] as usize * STRIDE;
            for j in (0..TILE).step_by(16) {
                unsafe {
                    dot16::<F>(
                        banks[2][k..].as_ptr(),
                        t * TILE % D + j,
                        src,
                        dst.as_mut_ptr().add(j),
                    );
                }
            }
        });
}
#[cfg(not(target_arch = "x86_64"))]
fn experts(_: [&[u8]; 3], _: &[u32], _: &[f32], _: &mut [f32]) {
    unreachable!()
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn tiled_mxfp4_matches_scalar_q8() {
    if !supported() {
        return;
    }
    let mut bytes = vec![0; STRIDE];
    for (j, b) in bytes[..16 * D / 2].iter_mut().enumerate() {
        *b = (j * 13 + j / 31) as u8;
    }
    let offset = D * F / 2;
    for (j, b) in bytes[offset..offset + 16 * D / 32].iter_mut().enumerate() {
        *b = 116 + (j % 5) as u8;
    }
    let mut x: Vec<f32> = (0..D).map(|i| (i as f32 * 0.35).sin()).collect();
    x[..32].fill(0.);
    let mut q = [ZERO; D / 32];
    unsafe { pack(&x, &mut q) };
    let mut expected = [0f32; 16];
    for (r, y) in expected.iter_mut().enumerate() {
        for (j, v) in x.chunks_exact(32).enumerate() {
            let d = v.iter().map(|s| s.abs()).fold(0f32, f32::max) / 127.;
            if d == 0. {
                continue;
            }
            let mut sum = 0;
            for (k, f) in v.iter().enumerate() {
                let b = bytes[(r * D + j * 32 + k) / 2] >> (4 * (k % 2));
                let val =
                    [0, 1, 2, 3, 4, 6, 8, 12][(b & 7) as usize] * if b & 8 == 0 { 1 } else { -1 };
                sum += val * (f / d).round_ties_even() as i32;
            }
            *y += sum as f32 * d * 0.5 * 2f32.powi(bytes[offset + r * D / 32 + j] as i32 - 127);
        }
    }
    tile(&mut bytes, D);
    let mut actual = [0.; 16];
    unsafe { dot16::<D>(bytes.as_ptr(), 0, &q, actual.as_mut_ptr()) };
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-4, "{a} != {b}");
    }
}

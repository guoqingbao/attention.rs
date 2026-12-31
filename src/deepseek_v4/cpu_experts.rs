//! Hybrid decode. Only routes bypassing the GPU cache are computed here.
//! The graph joins the GPU branch before consuming the pinned results.
use super::cpu_pool::Pool;
use super::*;
use std::sync::atomic::{AtomicBool, Ordering};
const TOP: usize = 6;

pub(super) struct Host {
    args: TargetCpu,
    jobs: Box<[Job]>,
    failed: Arc<AtomicBool>,
}
struct Job {
    pool: Arc<Pool>,
    tables: Arc<Tables>,
    weights: [Raw; 3],
    n: usize,
    ids: Ptr,
    input: Ptr,
    output: Ptr,
    failed: Arc<AtomicBool>,
}

impl Host {
    pub fn new(d: &mut Device, w: &Weights, threads: usize) -> Result<Self> {
        ensure!(
            cpu_draft::supported(),
            "CPU experts require x86-64 AVX-512 BW and VNNI"
        );
        ensure!(
            threads <= std::thread::available_parallelism()?.get(),
            "invalid CPU expert thread count"
        );
        let pool = Arc::new(Pool::new(threads)?);
        let mut iq1 = [0u64; 2048];
        let mut xxs = [0u64; 256];
        let mut iq2 = [0u64; 1024];
        check(unsafe { ds41_iq_tables(iq1.as_mut_ptr(), xxs.as_mut_ptr(), iq2.as_mut_ptr()) })?;
        let tables = Arc::new(Tables::new(&iq1, xxs, iq2));
        let input = d.alloc(WAVE * D * 4, true)?;
        let output = d.alloc(WAVE * TOP * D * 4, true)?;
        unsafe { std::ptr::write_bytes(output, 0, WAVE * TOP * D * 4) };
        let ids = d.alloc(WAVE * TOP * 4, true)?;
        let freq = d.copy(&vec![0; d.layers * E * 4])?;
        let failed = Arc::new(AtomicBool::new(false));
        let mut jobs = Vec::new();
        for i in 0..d.layers {
            let banks = [
                w.bank(i, 0)?.clone(),
                w.bank(i, 1)?.clone(),
                w.bank(i, 2)?.clone(),
            ];
            for bank in &banks {
                let bytes = block_bytes(bank.kind);
                ensure!(
                    bytes > 0 && bank.bytes().len() == E * D * F / 256 * bytes,
                    "CPU experts support IQ1_S, IQ1_M, IQ2_XXS and IQ2_S, got {}",
                    bank.kind
                );
            }
            for n in 1..=WAVE {
                jobs.push(Job {
                    pool: pool.clone(),
                    tables: tables.clone(),
                    weights: banks.clone(),
                    n,
                    ids,
                    input,
                    output,
                    failed: failed.clone(),
                });
            }
        }
        let mut host = Self {
            args: TargetCpu {
                input,
                output,
                ids,
                freq,
                run,
                branch: HostBranch::default(),
            },
            jobs: jobs.into_boxed_slice(),
            failed,
        };
        check(unsafe { ds41_branch_init(&mut host.args.branch) })?;
        eprintln!("Hybrid IQ decode, AVX-512 VNNI, {threads} CPU threads");
        Ok(host)
    }
    pub unsafe fn launch(
        &self,
        s: Ptr,
        w: Ptr,
        l: &Layer,
        i: usize,
        indexed: bool,
        owner: Ptr,
        n: usize,
    ) -> i32 {
        let job = std::ptr::from_ref(&self.jobs[i * WAVE + n - 1])
            .cast_mut()
            .cast();
        ds41_hybrid(s, w, l, i as i32, indexed, owner, n as i32, &self.args, job)
    }
    pub fn check(&self) -> Result<()> {
        ensure!(
            !self.failed.load(Ordering::Acquire),
            "CPU expert execution failed"
        );
        Ok(())
    }
}
impl Drop for Host {
    fn drop(&mut self) {
        unsafe { ds41_branch_free(&mut self.args.branch) }
    }
}

unsafe extern "system" fn run(data: Ptr) {
    let job = &*data.cast::<Job>();
    let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let ids = std::slice::from_raw_parts(job.ids.cast::<u32>(), job.n * TOP);
        if ids.iter().all(|&e| e == u32::MAX) {
            return true;
        }
        if ids.iter().any(|&e| e != u32::MAX && e as usize >= E) {
            return false;
        }
        let x = std::slice::from_raw_parts(job.input.cast::<f32>(), job.n * D);
        let dst = std::slice::from_raw_parts_mut(job.output.cast::<f32>(), job.n * TOP * D);
        let banks = job.weights.each_ref().map(|w| (w.kind, w.bytes()));
        let tables = &*job.tables;
        experts(&job.pool, tables, banks, ids, x, dst);
        true
    }));
    if !matches!(ok, Ok(true)) {
        std::ptr::write_bytes(job.output, 0, job.n * TOP * D * 4);
        job.failed.store(true, Ordering::Release);
    }
}

fn block_bytes(kind: i32) -> usize {
    match kind {
        19 => 50,
        29 => 56,
        16 => 66,
        22 => 82,
        _ => 0,
    }
}
struct Tables {
    iq1: [u64; 4096],
    xxs: [u64; 256],
    iq2: [u64; 1024],
}
impl Tables {
    fn new(grid: &[u64; 2048], xxs: [u64; 256], iq2: [u64; 1024]) -> Self {
        // Both IQ1 deltas are folded into the grid. Bias signed weights
        // by 128 for VNNI, with one shared correction per activation.
        let iq1 = std::array::from_fn(|i| {
            let v = grid[i % 2048];
            u64::from_le_bytes(std::array::from_fn(|j| {
                let code = (v >> (8 * (j % 4) + 4 * (j / 4))) & 15;
                (code * 8 + if i < 2048 { 121 } else { 119 }) as u8
            }))
        });
        Self { iq1, xxs, iq2 }
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn experts(_: &Pool, _: &Tables, _: [(i32, &[u8]); 3], _: &[u32], _: &[f32], _: &mut [f32]) {
    unreachable!()
}
#[cfg(target_arch = "x86_64")]
use simd::experts;
#[cfg(target_arch = "x86_64")]
mod simd {
    use super::*;
    use std::arch::x86_64::*;
    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    struct Act {
        q: [i8; 64],
        corr: [i32; 16],
        scale: [f32; 16],
    }
    const ZERO: Act = Act {
        q: [0; 64],
        corr: [0; 16],
        scale: [0.; 16],
    };

    #[target_feature(enable = "avx512bw,avx512vl,avx512vnni,f16c")]
    unsafe fn quant(x: &[f32], out: &mut [Act]) {
        for (xx, p) in x.chunks_exact(64).zip(out) {
            for j in 0..2 {
                let a = _mm512_loadu_ps(xx.as_ptr().add(j * 32));
                let b = _mm512_loadu_ps(xx.as_ptr().add(j * 32 + 16));
                let m = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b)));
                let d = m / 127.;
                let den = _mm512_set1_ps(if d == 0. { 1. } else { d });
                for (k, v) in [a, b].into_iter().enumerate() {
                    let y = _mm512_div_ps(v, den);
                    let half = _mm512_or_si512(
                        _mm512_and_si512(_mm512_castps_si512(y), _mm512_set1_epi32(i32::MIN)),
                        _mm512_set1_epi32(0x3f000000),
                    );
                    let code = _mm512_cvttps_epi32(_mm512_add_ps(y, _mm512_castsi512_ps(half)));
                    _mm_storeu_si128(
                        p.q.as_mut_ptr().add(j * 32 + k * 16).cast(),
                        _mm512_cvtepi32_epi8(code),
                    );
                }
                p.scale[j * 8..j * 8 + 8].fill(half::f16::from_f32(d).to_f32() * 0.125);
            }
            let sums = _mm512_dpbusd_epi32(
                _mm512_setzero_si512(),
                _mm512_set1_epi8(-128),
                _mm512_load_si512(p.q.as_ptr().cast()),
            );
            _mm512_store_si512(
                p.corr.as_mut_ptr().cast(),
                _mm512_sub_epi32(_mm512_setzero_si512(), sums),
            );
        }
    }

    #[inline(always)]
    unsafe fn word(p: *const u8) -> i32 {
        p.cast::<i32>().read_unaligned()
    }

    // Every 256-weight superblock produces four VNNI panels. Keep 16 lanes
    // live across blocks and reduce just once per output row.
    #[target_feature(enable = "avx512bw,avx512vl,avx512vnni,f16c")]
    unsafe fn dot<const KIND: i32>(tab: &Tables, w: *const u8, x: &[Act]) -> f32 {
        let mut acc = _mm512_setzero_ps();
        let repeat = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        let pair = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
        let lane = _mm256_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9);
        let high = _mm256_set1_epi32(7);
        let ones = _mm512_set1_epi32(1);
        for (b, act) in x.chunks_exact(4).enumerate() {
            let a = w.add(b * block_bytes(KIND));
            let bits = if KIND == 29 {
                let sc = a.add(48).cast::<u64>().read_unaligned();
                ((sc >> 12) & 15 | (sc >> 24) & 240 | (sc >> 36) & 3840 | (sc >> 48) & 61440) as u16
            } else {
                a.cast::<u16>().read_unaligned()
            };
            let d = _mm512_set1_ps(half::f16::from_bits(bits).to_f32());
            for (j, p) in act.iter().enumerate() {
                let low = if KIND == 29 {
                    a.add(j * 8)
                } else {
                    a.add(2 + j * 8)
                };
                let idx = _mm256_cvtepu8_epi32(_mm_loadu_si64(low.cast()));
                let weights;
                let mult;
                if KIND == 19 {
                    let ss = _mm256_cvtepu16_epi32(_mm_loadu_si32(a.add(34 + j * 4).cast()));
                    let h = _mm256_permutevar8x32_epi32(ss, pair);
                    let hi = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srlv_epi32(h, lane), high),
                        _mm256_slli_epi32::<3>(_mm256_srli_epi32::<15>(h)),
                    );
                    let ids = _mm256_or_si256(idx, _mm256_slli_epi32::<8>(hi));
                    weights = _mm512_i32gather_epi64::<8>(ids, tab.iq1.as_ptr().cast());
                    let scales = _mm256_and_si256(_mm256_srli_epi32::<12>(h), high);
                    mult = _mm512_permutexvar_epi32(
                        _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4),
                        _mm512_castsi256_si512(scales),
                    );
                } else if KIND == 29 {
                    let h = _mm256_set1_epi32(word(a.add(32 + j * 4)));
                    let hi = _mm256_and_si256(
                        _mm256_srlv_epi32(h, _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)),
                        _mm256_set1_epi32(15),
                    );
                    let ids = _mm256_or_si256(idx, _mm256_slli_epi32::<8>(hi));
                    weights = _mm512_i32gather_epi64::<8>(ids, tab.iq1.as_ptr().cast());
                    let sc =
                        _mm256_set1_epi32(a.add(48 + j * 2).cast::<u16>().read_unaligned() as i32);
                    mult = _mm512_permutexvar_epi32(
                        repeat,
                        _mm512_castsi256_si512(_mm256_and_si256(_mm256_srlv_epi32(sc, lane), high)),
                    );
                } else {
                    let grid;
                    let signs;
                    if KIND == 16 {
                        let g = a.add(2 + j * 16);
                        let ii = _mm_cvtsi32_si128(word(g));
                        let ids = _mm256_cvtepu8_epi32(_mm_insert_epi32::<1>(ii, word(g.add(8))));
                        grid = _mm512_i32gather_epi64::<8>(ids, tab.xxs.as_ptr().cast());
                        let hi = _mm256_permutevar8x32_epi32(
                            _mm256_setr_epi32(word(g.add(4)), word(g.add(12)), 0, 0, 0, 0, 0, 0),
                            pair,
                        );
                        let fields = _mm256_and_si256(
                            _mm256_srlv_epi32(hi, _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)),
                            _mm256_set1_epi32(127),
                        );
                        let bytes = _mm_cvtsi128_si64(_mm256_cvtepi32_epi8(fields)) as u64;
                        let t = bytes ^ (bytes << 4);
                        let t = t ^ (t << 2);
                        signs = bytes | ((t ^ (t << 1)) & 0x8080808080808080);
                        mult = _mm512_permutexvar_epi32(
                            _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4),
                            _mm512_castsi256_si512(_mm256_srli_epi32::<28>(hi)),
                        );
                    } else {
                        let h = _mm256_set1_epi32(
                            a.add(66 + j * 2).cast::<u16>().read_unaligned() as i32
                        );
                        let hi = _mm256_and_si256(
                            _mm256_srlv_epi32(h, _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
                            _mm256_set1_epi32(3),
                        );
                        grid = _mm512_i32gather_epi64::<8>(
                            _mm256_or_si256(idx, _mm256_slli_epi32::<8>(hi)),
                            tab.iq2.as_ptr().cast(),
                        );
                        signs = a.add(34 + j * 8).cast::<u64>().read_unaligned();
                        let sc = _mm256_set1_epi32(
                            a.add(74 + j * 2).cast::<u16>().read_unaligned() as i32,
                        );
                        mult = _mm512_permutexvar_epi32(
                            repeat,
                            _mm512_castsi256_si512(_mm256_and_si256(
                                _mm256_srlv_epi32(sc, _mm256_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0)),
                                _mm256_set1_epi32(15),
                            )),
                        );
                    }
                    let values = _mm512_mask_sub_epi8(grid, signs, _mm512_setzero_si512(), grid);
                    weights = _mm512_xor_si512(values, _mm512_set1_epi8(-128));
                }
                let total = _mm512_dpbusd_epi32(
                    _mm512_load_si512(p.corr.as_ptr().cast()),
                    weights,
                    _mm512_load_si512(p.q.as_ptr().cast()),
                );
                let mul = _mm512_add_epi32(_mm512_add_epi32(mult, mult), ones);
                let sum = _mm512_cvtepi32_ps(_mm512_mullo_epi32(total, mul));
                acc = _mm512_fmadd_ps(sum, _mm512_mul_ps(d, _mm512_load_ps(p.scale.as_ptr())), acc);
            }
        }
        _mm512_reduce_add_ps(acc)
    }
    type Dot = unsafe fn(&Tables, *const u8, &[Act]) -> f32;
    fn kernel(kind: i32) -> Dot {
        match kind {
            19 => dot::<19>,
            29 => dot::<29>,
            16 => dot::<16>,
            22 => dot::<22>,
            _ => unreachable!(),
        }
    }
    pub(super) fn experts(
        pool: &Pool,
        t: &Tables,
        banks: [(i32, &[u8]); 3],
        ids: &[u32],
        x: &[f32],
        out: &mut [f32],
    ) {
        let routes = ids
            .iter()
            .enumerate()
            .filter(|(_, e)| **e != u32::MAX)
            .map(|(r, &e)| (r, e as usize))
            .collect::<Vec<_>>();
        let mut src = vec![ZERO; x.len() / 64];
        unsafe {
            quant(x, &mut src);
        }
        let mut h = vec![ZERO; routes.len() * F / 64];
        let [g, u, d] = banks.map(|(kind, bank)| (kernel(kind), block_bytes(kind), bank));
        let row = |p: (Dot, usize, &[u8]), e: usize, r: usize, c: usize| {
            p.2.as_ptr()
                .wrapping_add((e * (D * F / c) + r) * (c / 256) * p.1)
        };
        let hidden = h.as_mut_ptr() as usize;
        pool.for_each(h.len(), |i| {
            // Each tile has exactly one writer. The pool joins before down.
            let p = unsafe { &mut *(hidden as *mut Act).add(i) };
            let (r, e) = routes[i / (F / 64)];
            let input = &src[(r / TOP) * (D / 64)..(r / TOP + 1) * (D / 64)];
            let mut y = [0.; 64];
            for (j, v) in y.iter_mut().enumerate() {
                let k = i * 64 % F + j;
                let gate = unsafe { g.0(t, row(g, e, k, D), input) }.min(10.);
                let up = unsafe { u.0(t, row(u, e, k, D), input) }.clamp(-10., 10.);
                *v = gate / (1. + (-gate).exp()) * up;
            }
            unsafe {
                quant(&y, std::slice::from_mut(p));
            }
        });
        let ptr = out.as_mut_ptr() as usize;
        pool.for_each(routes.len() * D / 64, |i| {
            let idx = i / (D / 64);
            let (r, e) = routes[idx];
            let input = &h[idx * (F / 64)..(idx + 1) * (F / 64)];
            // Unique (route, row tile) pairs give disjoint output writes.
            for j in 0..64 {
                let k = i * 64 % D + j;
                unsafe {
                    (ptr as *mut f32)
                        .add(r * D + k)
                        .write(d.0(t, row(d, e, k, F), input));
                }
            }
        });
    }
    #[cfg(test)]
    #[test]
    fn iq_matches_scalar_q8() {
        if !cpu_draft::supported() {
            return;
        }
        let grid = std::array::from_fn(|i| (i as u64 * 131757) & 0x11111111);
        let xxs = std::array::from_fn(|i| {
            u64::from_le_bytes(std::array::from_fn(|k| [8, 25, 43][(i + k) % 3]))
        });
        let iq2 = std::array::from_fn(|i| xxs[(i + i / 256) % 256]);
        let t = Tables::new(&grid, xxs, iq2);
        let mut x: Vec<_> = (0..256).map(|j| ((j * 31) as f32).sin()).collect();
        x[32..64].fill(0.);
        let mut packed = [ZERO; 4];
        unsafe { quant(&x, &mut packed) };
        for ty in [19, 29, 16, 22] {
            for seed in 0..40 {
                let mut w: Vec<_> = (0..block_bytes(ty))
                    .map(|i| (seed * 37 + i * 23 + i / 7) as u8)
                    .collect();
                let d = 0x2400u16;
                if ty == 29 {
                    for j in 0..4 {
                        w[49 + j * 2] = (w[49 + j * 2] & 15) | (((d >> (4 * j)) as u8) << 4);
                    }
                } else {
                    w[..2].copy_from_slice(&d.to_le_bytes());
                }
                let mut expected = 0f32;
                for (group, v) in x.chunks_exact(32).enumerate() {
                    let scale = v.iter().map(|f| f.abs()).fold(0f32, f32::max) / 127.;
                    if scale == 0. {
                        continue;
                    }
                    let mut sum = 0;
                    for (j, val) in v.iter().enumerate() {
                        let l = j / 8;
                        let idx = group * 4 + l;
                        let k = j % 8;
                        let (value, mul) = match ty {
                            19 | 29 => {
                                let (lo, h, m, minus) = if ty == 19 {
                                    let h =
                                        u16::from_le_bytes([w[34 + group * 2], w[35 + group * 2]]);
                                    (
                                        w[2 + idx],
                                        (h >> (3 * l)) & 7,
                                        (h >> 12) & 7,
                                        h & 32768 != 0,
                                    )
                                } else {
                                    let h = w[32 + idx / 2] >> (idx % 2 * 4);
                                    let m = u16::from_le_bytes([
                                        w[48 + idx / 8 * 2],
                                        w[49 + idx / 8 * 2],
                                    ]);
                                    (
                                        w[idx],
                                        (h & 7) as u16,
                                        (m >> (3 * ((idx / 2) % 4))) & 7,
                                        h & 8 != 0,
                                    )
                                };
                                let b = grid[lo as usize + 256 * h as usize];
                                let code = ((b >> (8 * (k % 4) + 4 * (k / 4))) & 15) as i32;
                                (8 * (code - 1) + if minus { -1 } else { 1 }, m as i32)
                            }
                            16 | 22 => {
                                let (b, s, m) = if ty == 16 {
                                    let off = group * 8 + 2;
                                    let h =
                                        u32::from_le_bytes(w[off + 4..off + 8].try_into().unwrap());
                                    let signs = ((h >> (7 * l)) & 127) as u8;
                                    (
                                        xxs[w[off + l] as usize],
                                        signs | ((signs.count_ones() as u8) << 7),
                                        (h >> 28) as u8,
                                    )
                                } else {
                                    let id = w[2 + idx] as usize
                                        + 256 * ((w[66 + group] >> (l * 2)) & 3) as usize;
                                    (iq2[id], w[34 + idx], w[74 + group] >> (4 * (j / 16)) & 15)
                                };
                                (
                                    b.to_le_bytes()[k] as i32
                                        * if s & (1 << k) != 0 { -1 } else { 1 },
                                    m as i32,
                                )
                            }
                            _ => unreachable!(),
                        };
                        sum += value * (2 * mul + 1) * (val / scale).round() as i32;
                    }
                    expected += sum as f32
                        * half::f16::from_f32(scale).to_f32()
                        * half::f16::from_bits(d).to_f32()
                        * 0.125;
                }
                let actual = unsafe { kernel(ty)(&t, w.as_ptr(), &packed) };
                assert!(
                    (actual - expected).abs() < 0.0001,
                    "type {ty}, seed {seed}: got {actual}, expected {expected}"
                );
            }
        }
    }
}

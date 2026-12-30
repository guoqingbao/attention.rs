//! Small synchronous row jobs on the CPU side of a CUDA decode graph.
//! Workers stay active between nearby layers, then park between requests.
//! A slow or descheduled worker never owns a fixed range of rows.
use parking_lot::{Mutex, RwLock};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub(super) struct Pool {
    state: Arc<State>,
    threads: Vec<JoinHandle<()>>,
    parked: Arc<Vec<AtomicBool>>,
    submit: Mutex<()>,
}
#[derive(Default)]
struct State {
    epoch: Counter,
    stop: AtomicBool,
    work: RwLock<Option<Job>>,
    next: Counter,
    remaining: Counter,
    panic: AtomicBool,
}
#[repr(align(128))]
#[derive(Default)]
struct Counter(AtomicUsize);

struct Job {
    data: usize,
    run: unsafe fn(usize, usize),
    len: usize,
    chunk: usize,
}
impl State {
    fn help(&self) {
        let lock = self.work.read();
        let Some(job) = lock.as_ref() else { return };
        let mut completed = 0;
        loop {
            let i = self.next.0.fetch_add(job.chunk, Relaxed);
            if i >= job.len {
                break;
            }
            let end = (i + job.chunk).min(job.len);
            let result = std::panic::catch_unwind(|| {
                for j in i..end {
                    // The reader guard prevents the sender from releasing
                    // the borrowed closure until all workers are done.
                    unsafe { (job.run)(job.data, j) }
                }
            });
            if result.is_err() {
                self.panic.store(true, Release);
            }
            completed += end - i;
        }
        if completed > 0 {
            self.remaining.0.fetch_sub(completed, AcqRel);
        }
    }
    fn worker(&self, parked: &AtomicBool) {
        let mut seen = 0;
        loop {
            let start = Instant::now();
            while self.epoch.0.load(Acquire) == seen {
                for _ in 0..128 {
                    if self.epoch.0.load(Relaxed) != seen {
                        break;
                    }
                    std::hint::spin_loop();
                }
                if start.elapsed() > Duration::from_millis(2) {
                    parked.store(true, SeqCst);
                    if self.epoch.0.load(SeqCst) == seen {
                        thread::park();
                    }
                    parked.store(false, SeqCst);
                }
            }
            if self.stop.load(Acquire) {
                break;
            }
            seen = self.epoch.0.load(Acquire);
            self.help();
            if self.stop.load(Acquire) {
                break;
            }
        }
    }
}

impl Pool {
    pub fn new(n: usize) -> std::io::Result<Self> {
        assert!(n > 0);
        let mut pool = Self {
            state: Arc::default(),
            threads: vec![],
            submit: Mutex::new(()),
            parked: Arc::new((0..n).map(|_| AtomicBool::new(false)).collect()),
        };
        for i in 0..n {
            let state = pool.state.clone();
            let flags = pool.parked.clone();
            pool.threads.push(
                thread::Builder::new()
                    .name(format!("iq-{i}"))
                    .spawn(move || state.worker(&flags[i]))?,
            );
        }
        Ok(pool)
    }
    pub fn for_each<F: Fn(usize) + Sync>(&self, n: usize, f: F) {
        unsafe fn invoke<F: Fn(usize)>(ptr: usize, i: usize) {
            (*(ptr as *const F))(i)
        }
        if n == 0 {
            return;
        }
        let _guard = self.submit.lock();
        let state = &self.state;
        // Every reader holds the lock while invoking f. Reacquiring the
        // exclusive lock below drains even late readers before f is dropped.
        let mut job = state.work.write();
        state.next.0.store(0, Relaxed);
        state.remaining.0.store(n, Relaxed);
        state.panic.store(false, Relaxed);
        *job = Some(Job {
            data: std::ptr::from_ref(&f) as usize,
            run: invoke::<F>,
            len: n,
            chunk: (n / (6 * self.threads.len())).clamp(1, 4),
        });
        drop(job);
        state.epoch.0.fetch_add(1, SeqCst);
        for (worker, parked) in self.threads.iter().zip(self.parked.iter()) {
            if parked.load(SeqCst) {
                worker.thread().unpark();
            }
        }
        while state.remaining.0.load(Acquire) > 0 {
            std::hint::spin_loop();
        }
        *state.work.write() = None;
        assert!(!state.panic.load(Acquire), "CPU expert worker failed");
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        self.state.stop.store(true, Release);
        self.state.epoch.0.fetch_add(1, SeqCst);
        for thread in &self.threads {
            thread.thread().unpark();
        }
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rows_run_once_even_after_idle() {
        let pool = Pool::new(4).unwrap();
        for i in 0..1000 {
            if i % 100 == 0 {
                thread::sleep(Duration::from_millis(5));
            }
            let rows: Vec<_> = (0..i % 395).map(|_| AtomicUsize::new(0)).collect();
            pool.for_each(rows.len(), |j| {
                rows[j].fetch_add(1, Relaxed);
            });
            assert!(rows.iter().all(|r| r.load(Relaxed) == 1));
        }
    }
    #[test]
    fn panic_is_forwarded_and_pool_can_recover() {
        let pool = Pool::new(3).unwrap();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.for_each(8, |j| assert_ne!(j, 2))
        }));
        assert!(r.is_err());
        let sum = AtomicUsize::new(0);
        pool.for_each(16, |j| {
            sum.fetch_add(j, Relaxed);
        });
        assert_eq!(sum.load(Relaxed), 120);
    }
}

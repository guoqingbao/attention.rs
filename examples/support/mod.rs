use candle_core::{Device, Result, Tensor};

/// Time batches of warm calls, including dispatch and temporary allocations.
pub fn measure(
    dev: &Device,
    label: &str,
    iterations: usize,
    run: impl Fn() -> Result<Tensor>,
) -> Result<Tensor> {
    let first = run()?;
    dev.synchronize()?;
    let mut samples = Vec::new();
    for _ in 0..7 {
        let start = std::time::Instant::now();
        for _ in 0..iterations {
            run()?;
        }
        dev.synchronize()?;
        samples.push(start.elapsed().as_secs_f64() * 1e6 / iterations as f64);
    }
    samples.sort_by(f64::total_cmp);
    println!("{label} {:.2} us", samples[3]);
    Ok(first)
}

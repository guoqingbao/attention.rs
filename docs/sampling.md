# GPU Sampling

Sampling is the final step of LLM inference, where a token ID is selected from the output logits. Standard CPU-based sampling requires transferring logits from the GPU, which is slow. `attention-rs` provides **fully fused GPU sampling kernels**.

## Core Algorithms
- **Temperature Scaling**: `logits / temperature`.
- **Top-K Filtering**: Keeps only the $K$ tokens with the highest probabilities.
- **Nucleus (Top-P) Sampling**: Keeps tokens such that cumulative probability exceeds $P$.

## Full-vocabulary sampling

### Metal

Use `attention_rs::sampler::sample_full_metal(&logits, &draws)` on a Metal tensor shaped `[batch, vocab]`. Each draw specifies a row index, a positive finite temperature and an independent 64-bit seed. For example, `[(2, 0.8, 42), (0, 1.0, 43)]` samples row 2 first and row 0 second. Reusing a seed repeats its noise, even on a different row. xInfer generates a new seed in request order for each unrestricted draw.

The first kernel uses Philox and Gumbel-max to select one candidate per 128 logits. The second kernel reduces those candidates and returns one token ID per draw. FP16 and BF16 inputs are converted to FP32 on the device. Negative infinity masks a token. A fully masked row, a NaN or a positive infinity in a selected row returns an error. A fixed seed replays within this backend. CUDA and the previous host multinomial implementation use different random streams.

### CUDA

For temperature sampling without a candidate cutoff, use `Sampler::sample_full_cuda(&logits, temperature, seed)`. Passing `k = 0` and `p = 1.0` to `sample_cuda` selects the same implementation. Use a positive finite temperature. For greedy decoding use `greedy_argmax`.

The CUDA kernel applies Gumbel-max directly to the logits. It generates an independent Philox random value for each candidate and selects the maximum of `logit + temperature * gumbel` in each row. With `batch` rows and `vocab` columns, only `batch` token IDs are copied back to the CPU. It supports FP32, FP16 and BF16 logits on supported CUDA devices. Negative infinity masks individual tokens. Fully masked rows, NaNs and positive infinities return an error.

Keep one sampler per runner. It reuses a small GPU workspace and advances its random counter on each call. To replay a sequence, use a new sampler and the same seeds, input tensors and call order. The CPU multinomial implementation uses a different random stream.

## Filtered sampling

Use `sample_cuda` with a positive top-k for filtering. The CUDA filtered kernel keeps up to 256 candidates per row and applies top-p within those candidates. xInfer selects this path for top-k and nucleus sampling. Its unfiltered CUDA path is shared by ordinary decoding and sampled speculative verification.

## Detailed Example

```rust
use candle_core::{Device, Tensor, DType};
use attention_rs::sampler::Sampler;

let device = Device::new_cuda(0)?;
let sampler = Sampler::new();

// Batch size 4, Vocab size 128000
let logits = Tensor::randn(0.0, 1.0, (4, 128000), &device)?.to_dtype(DType::F16)?;

// Sampling parameters
let top_k = 50;
let top_p = 0.95;
let temperature = 0.7;
let seed = 42;

let sampled_tokens = sampler.sample_cuda(
    &logits, top_k, top_p, temperature, seed,
)?;

println!("Sampled tokens: {:?}", sampled_tokens); // Vec<u32> length 4
```

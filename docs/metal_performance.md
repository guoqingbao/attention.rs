# Metal performance and numerical checks

## Results on Apple M4

The baseline is attention.rs revision `59ea894`. These are elapsed microseconds
per call through the Rust API with F16 inputs. They include dispatch, temporary
allocations and a device synchronization per batch. Each probe warms up the
operation, then reports the median of seven batches. The table gives the median
across three runs for attention and four seeds for the other operations.

| Operation | Baseline µs | Optimized µs | Speedup |
| --- | ---: | ---: | ---: |
| Decode, head width 128, 512 tokens | 124.95 | 58.10 | 2.15× |
| Decode, head width 256, 256 tokens | 408.84 | 83.59 | 4.89× |
| Decode, head width 256, 4097 tokens | 591.95 | 594.98 | 0.99× |
| Prefill, head width 128, 257 tokens | 936.79 | 760.45 | 1.23× |
| Prefill, head width 256, 257 tokens | 1294.94 | 1288.70 | 1.00× |
| Dense MoE, 8 routes | 65.01 | 66.20 | 0.98× |
| Dense MoE, 128 routes | 1383.36 | 608.71 | 2.27× |
| FP8 MoE, 128 routes | 3736.56 | 485.07 | 7.70× |
| GGUF Q4_K MoE, 8 routes | 198.28 | 93.48 | 2.12× |
| GGUF Q4_K MoE, 128 routes | 2387.48 | 1120.69 | 2.13× |
| GGUF Q6_K MoE, 128 routes | 1885.86 | 718.81 | 2.62× |
| GGUF IQ4_XS MoE, 128 routes | 3157.39 | 895.98 | 3.52× |
| FP8 linear, one row | 164.28 | 73.64 | 2.23× |
| Residual RMSNorm | 14.68 | 12.39 | 1.18× |

Attention uses one sequence with 32 query heads and 8 KV heads. MoE uses 32
experts, four routes per active expert, K of 1024 and N of 512. FP8 linear
uses K of 1024 and N of 4096. RMSNorm uses 128 rows of 1024 elements. Model
throughput also depends on routing, model weights, context length and other
operations. GGUF results here apply to the routed expert kernels in attention.rs.

## What changed

- Short decode used a full head accumulator per thread. It now retains up to
  four softmax updates and replays them over four dimensions at a time.
  The reduction keeps the descending addition order. The 128-wide prefill
  and split-K kernels also unroll the common dense tile loop.
- Dense MoE previously dispatched every expert against every row tile. The
  new grid uses the sorted expert IDs to find each occupied tile. FP8 MoE
  distributes routes across SIMD groups.
- The GGUF pipeline specializes the quantization format at creation. For
  IQ2_XXS, IQ2_XS, IQ3_XXS and IQ4_XS, each SIMD group processes four columns
  with the original eight-lane sum for each.
- FP8 decoding uses vector exponent conversion. RMSNorm reduces the number
  of threadgroup barriers. The Rust wrappers reuse Candle's command encoder.

## Reproduce on macOS

Run from the attention.rs root with the Xcode Metal toolchain available.
Use the same device, compiler and Cargo.lock for both revisions. The commands
below use separate target directories and leave the logs under the printed
temporary directory.

```sh
set -e
tmp=$(mktemp -d)
echo "$tmp"
mkdir "$tmp/base"
git archive 59ea894 | tar -x -C "$tmp/base"
cp -R examples "$tmp/base/"
cargo test --release --features metal
cargo test --release --features metal-flash
cargo build --release --features metal-flash --examples --target-dir target
cp Cargo.lock "$tmp/base/"
(cd "$tmp/base" && cargo build --locked --release --features metal-flash --examples --target-dir target)
base="$tmp/base/target/release/examples"
new="$PWD/target/release/examples"
"$base/metal_flash_probe" "$tmp/base.flash"
"$new/metal_flash_probe" "$tmp/new.flash"
cmp "$tmp/base.flash" "$tmp/new.flash"
for seed in 42 101 994 8397
do
    "$base/metal_matmul_probe" "$tmp/base.bin" "$seed" > "$tmp/base-$seed.log"
    "$new/metal_matmul_probe" "$tmp/new.bin" "$seed" > "$tmp/new-$seed.log"
    cmp "$tmp/base.bin" "$tmp/new.bin"
done
for run in 1 2 3
do
    "$base/metal_flash_probe" --bench > "$tmp/base-flash-$run.log"
    "$new/metal_flash_probe" --bench > "$tmp/new-flash-$run.log"
done
```

On the M4 all 176 attention cases and 240 other cases matched byte for byte.
The attention probe saves raw F16/BF16 bits and includes FP8 caches, paged
contexts, sliding windows and softcapping. The other probe saves finite
outputs as F32, which represents F16 and BF16 exactly. It uses identity
routing to isolate arithmetic.

Separate reference tests cover cases where matching the old output would
reproduce an error. Examples from the old kernels include a permuted MoE
route returning 96 instead of 32, IQ4_NL decoding a high nibble as −127
instead of 113, a partial FP8 scale block yielding 99 instead of 115 and
BF16 activations overflowing to infinity instead of returning 4194304.
See `src/metal_tests.rs` for the inputs and the independent CPU checks, and
`src/metal_flash/tests.rs` for exact attention checks with reordered pages.

## Gated DeltaNet on Metal

The following timings compare the GDN implementation in `c57d2bc` with the
SIMD implementation on the same M4. The probe measures warm calls through
the Rust API, including allocations and dispatch. Each entry is the median
of three alternating runs. Lower times are better.

| F32 operation | Baseline µs | Optimized µs | Speedup |
| --- | ---: | ---: | ---: |
| GQA decode, batch 1 | 76.46 | 56.25 | 1.36× |
| GQA decode, batch 8 | 626.02 | 490.39 | 1.28× |
| GQA prefill, 128 tokens | 3598.47 | 1212.95 | 2.97× |
| Equal-head prefill, 128 tokens | 798.95 | 769.64 | 1.04× |
| L2 normalization, 128 tokens | 123.45 | 26.96 | 4.58× |
| Gated RMSNorm with SiLU, 128 tokens | 145.61 | 28.86 | 5.05× |

The recurrence uses 128-wide keys and values, 16 key heads and 32 value
heads for GQA, or 16 of each for equal-head prefill. Normalization uses
32 heads. BF16 and F16 GQA prefill measured 2.98× and 2.99× respectively.
These timings exclude projections and other model layers.

Each 32-lane SIMD group updates 32 adjacent columns of the state. Lanes
broadcast queries and keys from registers. The FP32 dot products use the
original key order and preserve the separate multiply rounding used in
64-wide decode and GQA prefill. The old prefill loop could overwrite shared
keys before both SIMD groups finished reading them. Two of 30 original
captures varied on repeated inputs. All 30 optimized captures matched the
expected output for their seed.

To isolate the race, add `threadgroup_barrier(mem_flags::mem_threadgroup);`
as the last statement inside the token loop of the old
`gated_delta_rule_recurrence_kernel`, `gated_delta_rule_recurrence_varlen_kernel`
and `gated_delta_rule_recurrence_varlen_gqa_kernel` in
`src/metal-kernels/src/gdn.metal`. Rebuild the baseline and repeat the
comparison. With only this change to the baseline, all five seeds matched
byte for byte, including state snapshots.

The probe saves activations, FP32 state, snapshots and normalization
results as little-endian F32 values. Every finite BF16 and F16 value is
exactly representable in this format. Run from the attention.rs root.

```sh
set -e
tmp=$(mktemp -d)
mkdir "$tmp/base"
git archive c57d2bc | tar -x -C "$tmp/base"
cp examples/metal_gdn_probe.rs "$tmp/base/examples/"
cp Cargo.lock "$tmp/base/"
cargo test --release --features metal
cargo build --release --features metal --example metal_gdn_probe --target-dir target
(cd "$tmp/base" && cargo build --locked --release --features metal \
    --example metal_gdn_probe --target-dir target)
old="$tmp/base/target/release/examples/metal_gdn_probe"
new="$PWD/target/release/examples/metal_gdn_probe"
for run in 1 2 3
do
    "$old" --bench > "$tmp/old-$run.log"
    "$new" --bench > "$tmp/new-$run.log"
done
for seed in 42 13 994 8397 12345
do
    "$old" "$tmp/old-$seed.bin" "$seed"
    "$new" "$tmp/new-$seed.bin" "$seed"
    cmp "$tmp/old-$seed.bin" "$tmp/new-$seed.bin" || echo "Difference for seed $seed"
done
```

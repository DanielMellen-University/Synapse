# CPU benchmarks

Use the same release build and Rayon worker count when comparing revisions.

```sh
cargo build --release --locked -j 4
RAYON_NUM_THREADS=4 target/release/synapse bench 12
RAYON_NUM_THREADS=4 cargo bench --bench matmul --locked -j 4
```

The training benchmark uses the CLI's 1,390,272-parameter byte GPT, a 32-token context, batch size 2, one batch per update, seed 47 and a fixed 6 KiB corpus. It runs two warmup updates before timing. Throughput counts 64 input tokens per measured update and includes forward, backward, gradient clipping and AdamW. The timed interval excludes validation and checkpoint I/O. On Linux, `peak_rss_kib` reads the process-wide high-water mark from `/proc/self/status`, including warmup and initialization. It reports `unavailable` if the platform does not supply that measurement.

The matrix benchmark measures 16 products per shape after one warmup. Inputs are deterministic and the right operand is a transposed view. The runtime path includes layout packing and output allocation. The scalar reference reads the input strides directly and uses one dot product per output element. GFLOP/s counts two floating-point operations per multiply-accumulate.

The matrix parity tests call the portable scalar kernel and each runtime-supported SIMD kernel directly. They compare the output to the scalar reference using an absolute error bound of `1e-5 * max(1, abs(reference))`. Coverage includes partial tiles, batches, transposed views, and empty dimensions. AVX-512 requires AVX512F, and AVX2 requires AVX2. The binary uses scalar arithmetic when neither is available.

## M7 measurements

Measured on an Intel Core i5-1135G7 with AVX-512 selected, four Rayon workers and Rust 1.95.0. Both revisions used the same benchmark code. Training figures are medians of three separate processes. The baseline uses M6 kernels and the M7 benchmark harness.

| Training metric | M6 kernels | M7 kernels |
| --- | ---: | ---: |
| Input tokens/s | 292.58 | 383.75 |
| Peak RSS (KiB) | 45,028 | 45,396 |

| Matrix product (rows × depth × columns) | M6 GFLOP/s | M7 GFLOP/s |
| --- | ---: | ---: |
| 64 × 192 × 768 | 7.03 | 14.54 |
| 64 × 768 × 192 | 2.85 | 20.16 |
| 32 × 32 × 32 | 1.33 | 7.70 |


## GPT generation with a KV cache

Compare the full-prefix reference with incremental decoding using a fixed
two-layer model, a 20-byte prompt, and 32 generated tokens.

```sh
RAYON_NUM_THREADS=4 cargo run --locked --release -j 4 -p synapse --example kv_cache_bench
```

The example checks that both paths produce the same token IDs before timing.
A local release run measured 224 tokens/s for full-prefix generation and
1,914 tokens/s with the cache, an 8.53x speedup on this workload. The timing
includes prompt evaluation for each request.


## Axon continuous batching

Run a fixed in-process workload of 16 requests, each generating 16 tokens
from a 64-wide, two-layer GPT. The sequential run has one client and the
continuous run has four. Both use the same four prompts, model seed and
sampling parameters. The benchmark warms up each configuration with one
request.

```sh
RAYON_NUM_THREADS=4 cargo run --release --locked -j 4 -p axon --example continuous_batching
```

Throughput counts generated tokens per second across all clients. The p50
and p95 values measure client latency from submission until the full
continuation is available, including time spent waiting in the queue.
The workload measures scheduler and model work in-process.

| Local release run | Tokens/s | p50 latency | p95 latency |
| --- | ---: | ---: | ---: |
| Sequential | 1,222 | 10.49 ms | 37.36 ms |
| Continuous | 1,866 | 33.34 ms | 43.29 ms |

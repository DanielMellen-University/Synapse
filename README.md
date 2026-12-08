# Synapse

[![License MIT](https://img.shields.io/badge/license-MIT-8fd19a)](LICENSE)

**A from-scratch neural network training framework for CPUs, written in Rust.**

Synapse aims to train a 1M to 10M parameter GPT on a small text corpus and export its weights to [Neuron](https://github.com/DanielMellen-University/Neuron), its companion C++ inference engine. [ROADMAP.md](ROADMAP.md) tracks the eight milestones and their completion checks.

## Tensor core

- `f32` storage with checked shapes, strides, and indexing, plus scalar, zero, one, and constant constructors.
- Shared-storage transpose and reshape views. Reshape requires a contiguous input, and `to_vec` copies any view into logical row-major order.
- Trailing-dimension broadcasting for addition, subtraction, multiplication, and division, plus elementwise negation, exponential, and logarithm.
- Sum, mean, and maximum across all elements or along one axis. Empty sums return zero. Mean and maximum require a nonempty reduction.
- Rank-two matrix multiplication with a scalar reference and a blocked Rayon implementation. The blocked path detects AVX-512 and AVX2 at runtime and falls back to a scalar kernel. Rayon is the only direct dependency.

## Quick start

Build and test with stable Rust.

```sh
cargo +stable build --workspace --locked -j 4
cargo +stable test --workspace --locked -j 4
```

```rust
use synapse::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    let matrix = Tensor::from_vec(&[2, 3], vec![1., 2., 3., 4., 5., 6.])?;
    let product = matrix.matmul(&matrix.transpose(0, 1)?)?;
    assert_eq!(product.shape(), &[2, 2]);
    assert_eq!(product.to_vec(), [14., 32., 32., 77.]);
    Ok(())
}
```

## Testing

CI checks formatting, runs Clippy with warnings denied, and runs the tests on stable Rust. Matmul tests compare the blocked scalar and available SIMD paths with the reference on dense and transposed inputs, partial tiles, and empty dimensions.

```sh
cargo +stable fmt --all -- --check
cargo +stable clippy --workspace --all-targets --locked -j 4 -- -D warnings
```

## Project layout

```text
crates/synapse/     Rust library and unit tests
.github/workflows/  CI
ROADMAP.md          milestones and completion checks
```

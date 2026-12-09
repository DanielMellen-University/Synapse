# Synapse

[![License MIT](https://img.shields.io/badge/license-MIT-8fd19a)](LICENSE)

**A from-scratch neural network training framework for CPUs, written in Rust.**

Synapse is a Rust library and command-line tool for training small GPT models on a CPU. The CLI trains a 1.39M-parameter byte-level model from a text file, restores training from a checkpoint, and generates completions. Export the trained weights as GGUF for the [Neuron inference engine](https://github.com/DanielMellen-University/Neuron).

## Features

- Row-major F32 tensors, shared-storage views, broadcasting, and reverse-mode automatic differentiation.
- Linear, embedding, and LayerNorm layers, stable cross-entropy, SGD, and AdamW.
- A decoder-only GPT with learned positions, multi-head causal attention, and greedy or seeded sampling.
- Deterministic byte batches, held-out validation, gradient accumulation and clipping, and exact checkpoint resume on the same machine.
- Rayon and runtime-dispatched AVX-512, AVX2, or portable scalar matrix kernels. Rayon is the only direct dependency.

## CPU training quick start

Build in release mode and generate a 6,144-byte text corpus. The CLI trains a 1,390,272-parameter GPT with a 32-byte context and holds out the last tenth of the file for validation. A custom corpus needs at least 330 bytes to give both splits room for 32-byte windows and their targets.

```sh
cargo +stable build --workspace --release --locked -j 4
demo_dir=$(mktemp -d)
for i in $(seq 1 512); do printf '%s\n' 'hello world'; done > "$demo_dir/corpus.txt"

RAYON_NUM_THREADS=4 target/release/synapse train "$demo_dir/corpus.txt" "$demo_dir/model.syn" --steps 32 --seed 47
RAYON_NUM_THREADS=4 target/release/synapse train "$demo_dir/corpus.txt" "$demo_dir/model.syn" --steps 64 --resume
RAYON_NUM_THREADS=4 target/release/synapse sample "$demo_dir/model.syn" 'hello ' 5
```

Training logs loss, learning rate and tokens per second for each optimizer step. Held-out loss uses the same validation windows at startup, every eight steps and at the final step. Set `--eval-every` to change that interval. Use `--accumulation N` on a fresh run to average gradients over `N` batches before clipping and updating.

The CLI saves at the end of each invocation. The first run stops at step 32, and the resume command continues to step 64 on the same corpus. Both use the same fixed schedule of four warmup steps and 60 cosine decay steps. The sample command prints the prompt and its greedy continuation. The prompt and requested continuation must fit within the model context. Invalid UTF-8 bytes are displayed as replacement characters.

To verify that an uninterrupted run produces the same checkpoint, train to step 64 with the same seed on the same machine and compare the files.

```sh
RAYON_NUM_THREADS=4 target/release/synapse train "$demo_dir/corpus.txt" "$demo_dir/uninterrupted.syn" --steps 64 --seed 47
cmp "$demo_dir/model.syn" "$demo_dir/uninterrupted.syn"
```

The `data` and `train` modules expose the byte tokenizer, dataset, batch sampler, trainer and checkpoint loader for Rust callers. The [binary checkpoint format](docs/checkpoint.md) describes the saved model, AdamW moments, schedule, step and RNG state.

## Rust library

The library exposes tensors, autograd, trainable layers and optimizers, GPT, and the trainer. The [Rust library guide](docs/library.md) includes worked examples for each.

## CPU benchmarks

Run the training and matrix benchmarks to measure throughput and peak resident memory. The fixed workloads and M7 results are in [docs/benchmarks.md](docs/benchmarks.md).

## Testing

CI checks formatting, runs Clippy with warnings denied, and runs the tests on stable Rust. Matmul tests compare the blocked scalar and available SIMD paths with the reference on dense and transposed inputs, partial tiles, and empty dimensions. The `gradcheck` utility compares autograd with central finite differences for tensor operations, layers, and cross-entropy. Tests check SGD and AdamW against hand-computed updates and train a fixed-seed classifier with both optimizers. GPT tests check fixed logits and gradients, causality, finite differences for every parameter in a tiny model, and memorization of a short sequence. CPU training tests check seeded batches, checkpoint round trips, exact resume equivalence, and decreasing validation loss.

```sh
cargo +stable fmt --all -- --check
cargo +stable clippy --workspace --all-targets --locked -j 4 -- -D warnings
```

## Project layout

```text
crates/synapse/     Rust library, CLI and tests
docs/checkpoint.md   binary checkpoint format
.github/workflows/  CI
ROADMAP.md          milestones and completion checks
```

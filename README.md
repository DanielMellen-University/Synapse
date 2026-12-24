# Synapse

[![CI](https://github.com/DanielMellen-University/Synapse/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DanielMellen-University/Synapse/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-8fd19a)](LICENSE)

Synapse trains small text models on a CPU. It is a Rust library and CLI
for following a training run from raw text to a saved checkpoint, then
trying the same model through a sampler or a local HTTP server.

The point is to make the pieces visible: how batches are drawn, where
gradients go, what a checkpoint has to remember, and how tokens are
served after training. The bundled model is for learning and experiments,
not for general-purpose text generation.

## What it does

- **Train:** a byte-level decoder with causal attention and learned
  positions, using held-out validation, gradient accumulation and AdamW.
- **Resume:** continue from an optimizer boundary on the same corpus,
  restoring the scheduler and training RNG as well as the weights.
- **Generate:** sample from the checkpoint with the CLI, or use Axon to
  serve bounded requests with separate cached histories.
- **Export:** write F32 GGUF in Synapse's architecture for a compatible
  Neuron loader. This is separate from the resumable training file.

## Quick start

From the checkout, use stable Rust and a POSIX shell. This example writes
768 bytes of repetitive synthetic text into a new temporary directory.
It runs four CPU updates in total, split into two runs so you can see resume.

```sh
cargo build --workspace --release --locked -j 4
demo_dir=$(mktemp -d)
i=0
while [ "$i" -lt 64 ]; do
  printf '%s\n' 'hello world'
  i=$((i + 1))
done > "$demo_dir/corpus.txt"

RAYON_NUM_THREADS=2 target/release/synapse train "$demo_dir/corpus.txt" "$demo_dir/model.syn" \
  --steps 2 --batch-size 1 --seed 47
RAYON_NUM_THREADS=2 target/release/synapse train "$demo_dir/corpus.txt" "$demo_dir/model.syn" \
  --steps 4 --resume
RAYON_NUM_THREADS=2 target/release/synapse sample "$demo_dir/model.syn" 'hello ' 5
target/release/synapse export "$demo_dir/model.syn" "$demo_dir/model.gguf"
```

`--steps` is a total, not a number of extra updates. Use the same corpus
bytes for resume, and choose a new path for each GGUF export. Prompt and
continuation share a 32-byte context. A few updates on repeated lines
demonstrate the workflow, not the quality of a trained language model.

The first run reports `parameters=1390272` and saves at step 2. The
second starts at step 2 and logs updates 3 and 4. Sampling prints the
prompt and five additional byte tokens; the export writes a separate
`model.gguf`. The validation loss and throughput fields describe this
run, not a benchmark or a guarantee for a different machine.

## Architecture

```mermaid
flowchart LR
    Text["Corpus bytes"] --> Data["Tokenizer and batch sampler"]
    Data --> Train["Trainer: GPT, gradients, AdamW"]
    Tensor["F32 tensors and CPU kernels"] --> Train
    Train --> State["Synapse checkpoint (.syn)"]
    State --> Train
    State --> CLI["CLI sampling"]
    State --> Axon["Axon HTTP and inference queue"]
    Tensor --> Axon
    State --> GGUF["F32 GGUF export"]
    GGUF --> Neuron["Compatible Neuron loader"]
```

## Scope and limits

The CLI uses a fixed 1,390,272-parameter model with a 256-byte vocabulary
and 32 positions. A UTF-8 character may use more than one position.
Library callers can choose supported model dimensions; the CLI is not a
front end for arbitrary pretrained models. Training uses the CPU, not a
GPU or a distributed training system.

## Serve a checkpoint with Axon

Axon loads the model weights from a `.syn` file, not a GGUF export. It
keeps a resident model and batches requests at token boundaries. For local
development, keep the listener on loopback; the HTTP server does not
supply public-deployment authentication or TLS.

Build both binaries, train a small byte-level model, and start the server.

```sh
cargo +stable build --workspace --release --locked -j 4
demo_dir=$(mktemp -d)
for i in $(seq 1 64); do printf '%s\n' 'hello world'; done > "$demo_dir/corpus.txt"
RAYON_NUM_THREADS=4 target/release/synapse train "$demo_dir/corpus.txt" "$demo_dir/model.syn" --steps 2 --batch-size 1
RAYON_NUM_THREADS=4 target/release/axon "$demo_dir/model.syn" 127.0.0.1:8080
```

From a second terminal, request an eight-token continuation.

```sh
curl --fail-with-body -H 'Content-Type: application/json' \
  -d '{"prompt":"hello ","max_tokens":8,"seed":47}' \
  http://127.0.0.1:8080/generate
```

Press Ctrl+C in the server terminal to let active requests finish before Axon exits.
Run `scripts/axon-demo.sh` to train, send a complete request and a
streaming request, and stop the server automatically. See the
[HTTP API](docs/axon-api.md), [server design](docs/axon-design.md) and
[benchmarks](docs/benchmarks.md#axon-continuous-batching).

## Rust library

The library exposes tensors, autograd, trainable layers and optimizers, GPT, and the trainer. The [Rust library guide](docs/library.md) includes worked examples for each.

## Verification and performance

CI checks formatting, warnings, and tests with stable Rust. The suite covers finite-difference gradients, attention causality, optimizer reference updates, fixed-seed training, and checkpoint resume.

```sh
cargo +stable fmt --all -- --check
cargo +stable clippy --workspace --all-targets --locked -j 4 -- -D warnings
RAYON_NUM_THREADS=4 cargo +stable test --workspace --locked -j 4
```

Run `RAYON_NUM_THREADS=4 target/release/synapse bench 12` for training throughput and peak RSS. The [CPU benchmark guide](docs/benchmarks.md) includes the matrix benchmark, scalar and SIMD parity criteria, and measured M7 results.

## Project layout

| Path | Contents |
| --- | --- |
| [crates/synapse](crates/synapse) | Rust library, CLI, tests, and benchmarks |
| [crates/axon](crates/axon) | HTTP inference, continuous batching, and benchmarks |
| [docs](docs) | Library examples, checkpoint and GGUF formats, and CPU benchmark results |
| [.github/workflows](.github/workflows) | CI |
| [ROADMAP.md](ROADMAP.md) | Milestone completion criteria |
| [CHANGELOG.md](CHANGELOG.md) | Changes in 1.0.0 |
| [BACKLOG.md](BACKLOG.md) | Planned work |

Synapse is available under the [MIT license](LICENSE).

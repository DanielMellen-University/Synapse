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

![Actual Synapse terminal output: two CPU updates, two resumed updates, a short sample and GGUF export](docs/synapse-cpu-demo.png)

<sub>Captured from a real run on synthetic text. The short sample is not a quality claim.</sub>

The [training walkthrough](docs/training-walkthrough.md) follows this
example from the CLI into the model and explains the saved files.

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

The [HTTP API](docs/axon-api.md) gives the request and streaming formats.
The existing [Axon demo script](scripts/axon-demo.sh) builds the workspace,
trains on disposable synthetic text and sends two requests to an
OS-assigned loopback port. The CPU-only quick start above does not need
Axon or an HTTP request.

## Rust library

Start with the [Rust library guide](docs/library.md) to build a tensor,
differentiate a loss or configure a small GPT. The public crate is
organized around `tensor`, `nn`, `optim`, `data` and `train`. F32 storage,
views, broadcasting, and reverse-mode differentiation live below the
model and can be exercised without training the CLI model.

## Verification

Stable Rust CI checks formatting, warnings and the workspace test suite.
The training tests compare gradients to finite differences, check that
attention cannot see future tokens and compare uninterrupted and resumed
training. Axon's tests exercise request handling, generation, and
shutdown. These checks validate behavior on their fixtures; they do not
measure model quality.

```sh
cargo +stable fmt --all -- --check
cargo +stable clippy --workspace --all-targets --locked -j 4 -- -D warnings
RAYON_NUM_THREADS=4 cargo +stable test --workspace --locked -j 4
```

## Performance

The tensor code selects an AVX-512, AVX2 or scalar matrix kernel at
runtime when available; Rayon provides parallel execution. The
[CPU benchmark guide](docs/benchmarks.md) records the workload, worker
count and reference CPU for published measurements. Training throughput,
matrix product throughput and Axon request latency measure different
work. Compare equal builds, inputs and thread counts rather than
comparing the quick-start log to a benchmark table.

## Further reading

- [Training walkthrough](docs/training-walkthrough.md): one run from
  bytes to a model artifact.
- [Checkpoint format](docs/checkpoint.md) and
  [Neuron export](docs/neuron-export.md): what each saved file contains.
- [Axon design](docs/axon-design.md) and [HTTP API](docs/axon-api.md):
  how the local serving path handles prompts.
- [Roadmap](ROADMAP.md), [changelog](CHANGELOG.md) and
  [backlog](BACKLOG.md): finished milestones and planned work.

## Project layout

| Path | Contents |
| --- | --- |
| [Training CLI](crates/synapse/src/main.rs) | Train, resume, sample, export and benchmark commands |
| [Trainer](crates/synapse/src/train.rs) | Batch updates and held-out validation |
| [Tensor implementation](crates/synapse/src/tensor) | Autograd operations and CPU matrix kernels |
| [Axon](crates/axon/src) | HTTP ingress, generation queue and resident GPT |
| [CI workflow](.github/workflows/ci.yml) | Format, lint and workspace tests |
| [ROADMAP.md](ROADMAP.md) | Milestone completion criteria |
| [CHANGELOG.md](CHANGELOG.md) | Changes in 1.0.0 |
| [BACKLOG.md](BACKLOG.md) | Planned work |

Synapse is available under the [MIT license](LICENSE).

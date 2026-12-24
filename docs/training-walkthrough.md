# Follow a Synapse training run

This guide follows the short [README quick start](../README.md#quick-start)
through the Rust source. It does not need a downloaded corpus, a GPU, or
a running server. See the [library examples](library.md) when adapting
these components to another model.

## Start at the CLI

The [train and sample entry points](../crates/synapse/src/main.rs) use
the same byte vocabulary. The CLI fixes the context at 32, width at 192,
and depth at three decoder blocks. Six heads give a width of 32 per
head. Model configuration is serialized with the checkpoint so the
inference path need not guess the parameter shapes.

## From a corpus to one batch

The [dataset](../crates/synapse/src/data/dataset.rs) reads the file bytes
and holds back its final tenth, rounded down. The
[batch sampler](../crates/synapse/src/data/batch.rs) picks a window from
one split. Its targets are the input window shifted by one byte, so a
32-position input needs at least 33 bytes in the corresponding split.
The fixed CLI needs a corpus of at least 330 bytes to make validation
possible. The toy corpus repeats the same line on both sides of the
split; its held-out loss is not evidence of generalization.

## What the model computes

The [GPT implementation](../crates/synapse/src/nn/gpt.rs) builds token
and learned position embeddings, sends them through
[decoder blocks](../crates/synapse/src/nn/transformer.rs), and projects
the final normalized activations to logits over 256 bytes. Causal
attention limits each position to the current and earlier positions.
The bundled configuration ties the token embedding and output
projection weights, so they are not trained as unrelated tables.

## What one update includes

The [trainer](../crates/synapse/src/train.rs) clears accumulated
gradients, draws batches from the training split and backpropagates
cross-entropy. When accumulating multiple batches, it scales each
gradient contribution by the reciprocal of the accumulation count.
It clips the resulting parameter gradients before the optimizer step.
A reported step is one optimizer update, not one token or one batch.
The initial learning rate is zero under the warmup schedule.

## What validation measures

Validation draws from the held-out suffix using a separate fixed seed.
It does not consume the training sampler's random state. Compare losses
on the same corpus, split and evaluation settings; changing the held-out
bytes changes the question the number answers. The CLI runs validation
at startup, on the configured interval and at the last update.

## What makes resume repeatable

The [checkpoint format](checkpoint.md) records the model, AdamW
moments, completed update count, learning-rate schedule, batch RNG
state and a fingerprint of the original corpus. The resumed run
starts at the saved count. It is checked against uninterrupted
training under the same conditions; changing the corpus, machine or
floating-point path is not covered by a promise of bitwise replay.

## How five bytes become a sample

The CLI uses greedy selection after loading the checkpoint. The
prompt and requested continuation must fit the same context window.
A token is one byte, not a character or a word. Printed text can
replace invalid UTF-8; the demo's repeated prompt and short continuation
are meant to show that the saved model loads, not to resemble a chat
assistant. See [sampling](../crates/synapse/src/nn/sampling.rs) for the
library's greedy and seeded options.

## Why the demo writes two files

`model.syn` retains optimizer and resume state. `model.gguf` carries
the model configuration and F32 tensors for a compatible Neuron
loader, but is not a file you resume training from. The
[export guide](neuron-export.md) names the compatible branch and its
logit comparison; the quick start only verifies export, not interoperability
with unrelated GGUF runtimes. Export refuses to replace an existing path.

## Where serving fits

[Axon's design](axon-design.md) places HTTP work on connection
workers and model execution on an inference worker. New requests
take available slots at token-step boundaries. A slot keeps its
own attention history and sampler while active. Batching can raise
aggregate throughput without improving latency for each client;
the [Axon benchmark](benchmarks.md#axon-continuous-batching)
shows both measures for one local workload.

## What the throughput log leaves out

The demo shows per-update tokens per second, not end-to-end request
latency. The [benchmark guide](benchmarks.md) names the measured
workload and worker counts. In the training benchmark, the measured
interval omits validation and checkpoint I/O. The matrix benchmark
uses deterministic input shapes; its kernel speedups should not
be read as end-to-end training speedups.

## Replay the terminal recording

The [terminal recording](synapse-cpu-demo.cast) contains an actual
x86-64 Linux run of the same short train, resume, sample and export
sequence with a fixed synthetic corpus and two Rayon workers. The
command display uses short relative paths inside its temporary
directory. No HTTP requests or external dataset were used.

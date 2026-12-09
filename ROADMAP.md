# Synapse roadmap

Synapse trains a small GPT on a CPU and exports weights to Neuron for inference. The framework uses Rust, with Rayon for CPU parallelism and no machine learning libraries. Optimized kernels select AVX-512 or AVX2 at runtime on supported x86 CPUs and use scalar code on other CPUs.

## M1. Tensor core (done)

Done when the stable Rust workspace passes CI and tests cover `f32` storage, indexing, views, broadcasting, reductions, and agreement between blocked parallel matmul and its scalar reference.

## M2. Reverse-mode autograd (done)

Done when backward passes through composed tensor operations, including broadcasting and shared inputs, agree with finite-difference gradients.

## M3. Trainable layers (done)

Done when linear, embedding, and LayerNorm layers pass fixed forward and gradient checks and can be composed into a trainable network.

## M4. Loss and optimizers (done)

Done when numerically stable cross-entropy, SGD, and AdamW pass reference checks and both optimizers reduce loss on a small learning problem.

## M5. Causal attention and GPT (done)

Done when multi-head causal self-attention and a GPT forward and backward pass match a fixed fixture and future tokens cannot affect earlier logits.

## M6. CPU training loop (done)

Done when a repeatable run trains a 1M to 10M parameter GPT on a small text corpus, logs training and validation loss, resumes from a checkpoint, and generates a sample.

## M7. CPU kernel performance (done)

Done when benchmarks report CPU training throughput and memory use, and the hot AVX-512, AVX2, and scalar kernels pass parity checks on supported targets. See the [benchmark workloads and measurements](docs/benchmarks.md).

## M8. Neuron export (done)

Done when Synapse exports trained weights in a format Neuron can load and Neuron's logits for a fixed token sequence match Synapse's within a documented tolerance. See the [GGUF format and parity results](docs/neuron-export.md).

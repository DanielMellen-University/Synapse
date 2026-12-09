# Changelog

## 1.0.0

### M1. Tensor core

- Added checked F32 tensors, shared-storage views, trailing-axis broadcasting and reductions.
- Added rank-two matrix multiplication with a stride-aware scalar reference and a blocked Rayon path.

### M2. Reverse-mode autograd

- Added gradient tracking, backward propagation, gradient accumulation and thread-local `no_grad`.
- Added numerical gradient checks for composed operations and shared inputs.

### M3. Trainable layers

- Added Linear, Embedding, LayerNorm and GPT-style GELU.
- Established deterministic initialization and named parameter registration for training and serialization.

### M4. Loss and optimizers

- Added stable cross-entropy, softmax and log-softmax.
- Added SGD with momentum, AdamW with decoupled weight decay, global gradient clipping and a warmup/cosine schedule.

### M5. Causal attention and GPT

- Added batched multi-head causal self-attention and a decoder-only GPT with learned positions and optional tied token embeddings.
- Added greedy decoding and seeded temperature and top-k sampling.

### M6. CPU training

- Added byte tokenization, seeded batches, held-out validation and gradient accumulation.
- Added the `train` and `sample` commands and checkpoints that preserve model weights, optimizer state, schedule and batch RNG for exact same-machine resume.

### M7. CPU kernel performance

- Improved matrix packing, AVX-512, AVX2 and scalar tiles, and dense training operations.
- Added CPU training and matrix benchmarks plus parity checks across the available runtime kernels. See [CPU benchmarks](docs/benchmarks.md).

### M8. Neuron export

- Added `synapse export` and a Rust API for publishing F32 GGUF weights from a byte GPT.
- Verified fixed-prompt logits against Neuron and documented the tolerance and reproduction commands. See [Neuron export](docs/neuron-export.md).

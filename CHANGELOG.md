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

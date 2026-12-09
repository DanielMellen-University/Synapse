# Synapse checkpoint format, version 1

A checkpoint describes a byte-level GPT at an optimizer step boundary. All numbers are little-endian. Floats use the IEEE 754 representation. Fields are packed with no alignment padding.

## Header

| Fields in order | Encoding |
| --- | --- |
| Magic | Eight bytes, ASCII `SYNAPSE` followed by a zero byte |
| Format version | `u32`, currently 1 |
| Vocabulary size, context length, model width, attention heads, layer count, MLP width multiplier | Six `u64` values |
| Tied embeddings | `u8`, 0 or 1 |
| Batch size, gradient accumulation count | Two `u64` values |
| Maximum gradient norm, peak learning rate, minimum learning rate | Three `f32` values |
| Warmup length, cosine decay length | Two `u64` values, in optimizer steps |
| AdamW learning rate, beta1, beta2, epsilon, weight decay | Five `f32` values |
| Completed optimizer steps, batch RNG state, corpus fingerprint | Three `u64` values |

The batch RNG state is the current SplitMix64 counter, before the increment for the next draw. A split of `L` bytes has `L - C` possible starts for context length `C`. For each window, discard draws below `(-window_count) % window_count` using wrapping `u64` negation, then take the draw modulo `window_count`. The corpus fingerprint is FNV-1a over the original file bytes with offset basis `0xcbf29ce484222325` and prime `0x100000001b3`. The final tenth of the corpus by byte count, rounded down, is reserved for validation.

The next update uses the saved completed-step count as the zero-based index into the learning rate schedule. Evaluation draws from a separate, freshly seeded sampler. Checkpoints taken after the same update on the same corpus have identical contents for an interrupted and an uninterrupted run with the same seed and CPU arithmetic.

## Tensor records

Each tensor record starts with its row-major `f32` values. If the global step is nonzero, the values are followed by a `u64` AdamW update count, then the first and second moments as separate row-major `f64` arrays of the same length as the tensor. Each GPT parameter is updated once per training step. A step-zero checkpoint stores only the tensors and starts AdamW with empty state.

Shapes come from the header. Tensor records appear in this order, where `D` is model width, `H` is MLP width (`D * mlp_ratio`), `V` is vocabulary size and `C` is context length.

1. Token and position embedding weights, `[V, D]` and `[C, D]`.
2. For each transformer block, in increasing layer order.
   - Attention LayerNorm gain and bias, each `[D]`.
   - Query, key, value and output projections, each with weight `[D, D]` followed by bias `[D]`.
   - MLP LayerNorm gain and bias, each `[D]`.
   - MLP up projection weight `[H, D]` and bias `[H]`.
   - MLP down projection weight `[D, H]` and bias `[D]`.
3. Final LayerNorm gain and bias, each `[D]`.
4. Vocabulary projection weight `[V, D]` when embeddings are untied. With tied embeddings, the token embedding record supplies both weights.

The file ends after the final tensor record. A save flushes and syncs a temporary file in the checkpoint directory before renaming it into place.

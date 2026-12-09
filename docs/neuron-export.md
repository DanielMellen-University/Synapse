# Synapse GGUF export

`synapse export <checkpoint> <model.gguf>` writes a trained byte GPT to a new file for Neuron. Rust callers can use `synapse::export::save_neuron` for a new path or `synapse::export::write_neuron` for a fresh stream. The training checkpoint remains the source for resuming a run.

## Container

The file uses little-endian GGUF v3 with F32 tensors (GGML tensor type 0). The header starts with `GGUF`, a `u32` version of 3, a `u64` tensor count, and a `u64` metadata count. GGUF strings use a `u64` byte length followed by bytes. The metadata is followed by the tensor table and the data section. Each tensor record contains its name, `u32` rank, `u64` dimensions, `u32` type and `u64` offset relative to the data section. The exporter aligns the data section and each tensor start to 32 bytes and fills padding with zeros.

| Metadata key | GGUF type | Value |
| --- | --- | --- |
| `general.architecture` | String | `synapse` |
| `general.alignment` | U32 | 32 |
| `synapse.version` | U32 | 1 |
| `synapse.context_length` | U32 | Number of learned positions |
| `synapse.embedding_length` | U32 | Model width |
| `synapse.feed_forward_length` | U32 | MLP hidden width |
| `synapse.block_count` | U32 | Transformer block count |
| `synapse.attention.head_count` | U32 | Full attention head count |
| `synapse.attention.layer_norm_epsilon` | F32 | `1e-5` |
| `tokenizer.ggml.model` | String | `synapse-byte` |
| `tokenizer.ggml.tokens` | Array of strings | `<0x00>` through `<0xFF>`, in byte order |

Each input byte maps directly to its unsigned ID. There are no BOS, EOS, prefix, merge or Unicode normalization rules. A UTF-8 character can occupy multiple token positions.

## Tensors and computation

GGUF dimensions list the contiguous dimension first. Weights retain Synapse's row-major payload order, so a Synapse projection of shape `[output, input]` has GGUF dimensions `[input, output]`. Vectors have one dimension. Let `D` denote the model width, `C` the context length, and `F` the MLP width.

| Tensor name | GGUF dimensions |
| --- | --- |
| `token_embd.weight` | `[D, 256]` |
| `position_embd.weight` | `[D, C]` |
| `output_norm.weight`, `output_norm.bias` | `[D]` |
| `output.weight` | `[D, 256]`, omitted for tied weights |
| `blk.N.attn_norm.weight`, `blk.N.attn_norm.bias` | `[D]` |
| `blk.N.attn_q.weight`, `blk.N.attn_k.weight`, `blk.N.attn_v.weight`, `blk.N.attn_output.weight` | `[D, D]` |
| `blk.N.attn_q.bias`, `blk.N.attn_k.bias`, `blk.N.attn_v.bias`, `blk.N.attn_output.bias` | `[D]` |
| `blk.N.ffn_norm.weight`, `blk.N.ffn_norm.bias` | `[D]` |
| `blk.N.ffn_up.weight`, `blk.N.ffn_up.bias` | `[D, F]`, `[F]` |
| `blk.N.ffn_down.weight`, `blk.N.ffn_down.bias` | `[F, D]`, `[D]` |

`N` is zero-based. The model adds token and position embeddings, then applies pre-LayerNorm causal self-attention and a pre-LayerNorm MLP with residual connections around both. LayerNorm uses the population variance and learned gain and bias. Attention scales the query-key dot product by the inverse square root of the head width. The MLP applies the tanh approximation to GELU after the up projection. Final LayerNorm and a bias-free output projection produce the logits. When `output.weight` is omitted, the output projection reuses `token_embd.weight`.

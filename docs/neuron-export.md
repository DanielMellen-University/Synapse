# Synapse GGUF export

`synapse export <checkpoint> <model.gguf>` writes a trained byte GPT to a new file for Neuron. Rust callers can use `synapse::export::save_neuron` for a new path or `synapse::export::write_neuron` for a fresh stream. The training checkpoint remains the source for resuming a run. Saving to a new path uses a hard link to publish the completed file on the same filesystem.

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

## Reproduce the logit comparison

Build the companion loader from [Neuron's Synapse branch](https://github.com/DanielMellen-University/Neuron/tree/feat/synapse-gguf). From the Synapse checkout on Linux, with Clang, Ninja and CMake installed:

```sh
demo_dir=$(mktemp -d)
git clone --branch feat/synapse-gguf https://github.com/DanielMellen-University/Neuron.git "$demo_dir/neuron"
cmake -S "$demo_dir/neuron" -B "$demo_dir/neuron/build" -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DNEURON_WERROR=ON
cmake --build "$demo_dir/neuron/build" -j 4

cargo build --workspace --release --examples --bins --locked -j 4
for i in $(seq 1 512); do printf '%s\n' 'hello world'; done > "$demo_dir/corpus.txt"
RAYON_NUM_THREADS=4 target/release/synapse train "$demo_dir/corpus.txt" "$demo_dir/model.syn" --steps 12 --eval-every 12 --seed 47
target/release/synapse export "$demo_dir/model.syn" "$demo_dir/model.gguf"
RAYON_NUM_THREADS=4 NEURON_ISA=scalar target/release/examples/neuron_parity \
  "$demo_dir/neuron/build/neuron" "$demo_dir/model.syn" "$demo_dir/model.gguf"
```

The check uses the fixed token sequence `[104, 101, 108, 108, 111, 32]` (the bytes of `hello `). It verifies Neuron's token IDs and compares all 256 raw F32 logits at each of the six positions. Each logit must be finite and have an absolute error of at most `1e-4`. Neuron evaluates each prefix with its normal KV cache. On a supported CPU, repeat with `NEURON_ISA=avx2` or `NEURON_ISA=avx512`.

To generate five new bytes in Neuron with the same exported model:

```sh
"$demo_dir/neuron/build/neuron" run -m "$demo_dir/model.gguf" -p 'hello ' -n 5 --greedy
```

On the 12-update fixture, the scalar, AVX2 and AVX-512 Neuron kernels each matched all 1,536 logits. The maximum absolute error for each kernel was `2.384e-6` against the `1e-4` bound.

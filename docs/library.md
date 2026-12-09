# Rust library guide

## Tensor core

- `f32` storage with checked shapes, strides, and indexing, plus scalar, zero, one, and constant constructors.
- Shared-storage transpose and reshape views. Reshape requires a contiguous input, and `to_vec` copies any view into logical row-major order.
- Trailing-dimension broadcasting for addition, subtraction, multiplication, and division, plus elementwise negation, exponential, and logarithm.
- Sum, mean, and maximum across all elements or along one axis. Empty sums return zero. Mean and maximum require a nonempty reduction.
- Rank-two matrix multiplication with a scalar reference and a blocked Rayon implementation. The blocked path detects AVX-512 and AVX2 at runtime and falls back to a scalar kernel. Rayon is the only direct dependency.

```rust
use synapse::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    let matrix = Tensor::from_vec(&[2, 3], vec![1., 2., 3., 4., 5., 6.])?;
    let product = matrix.matmul(&matrix.transpose(0, 1)?)?;
    assert_eq!(product.shape(), &[2, 2]);
    assert_eq!(product.to_vec(), [14., 32., 32., 77.]);
    Ok(())
}
```

## Autograd

Use `with_grad()` to track a tensor. Operations record a graph when an input tracks gradients. Call `backward()` on a scalar tensor or pass a same-shaped seed to `backward_with()`. Gradients accumulate on tracked inputs and intermediate tensors across passes. Use `grad()` to read them and `zero_grad()` to clear them before the next pass. Wrap evaluation-only operations in `no_grad(|| ...)` to suspend recording on the current thread.

Use `sum_tensor()`, `mean_tensor()`, and `max_tensor()` for full reductions that participate in autograd. Axis reductions already return tensors. Maximum gradients split evenly among ties.

```rust
use synapse::{Tensor, TensorError};

fn main() -> Result<(), TensorError> {
    let x = Tensor::from_vec(&[2, 2], vec![1., 2., 3., 4.])?.with_grad();
    let bias = Tensor::from_vec(&[2], vec![1., -1.])?.with_grad();
    let shifted = x.add(&bias)?;
    shifted.multiply(&shifted)?.sum_tensor().backward()?;

    assert_eq!(x.grad().unwrap().to_vec(), [4., 2., 8., 6.]);
    assert_eq!(bias.grad().unwrap().to_vec(), [12., 8.]);
    Ok(())
}
```

## Trainable layers

The `nn` module provides `Linear` with optional bias, `Embedding` for integer token IDs, and `LayerNorm` with learnable gain and bias. Linear projects the last dimension, and LayerNorm normalizes the last dimension using population variance plus epsilon. Embedding appends the feature dimension to the ID shape and adds gradients for repeated IDs. Use `Tensor::gelu()` for the GPT-style tanh approximation to GELU.

`Module` exposes parameters by stable names in registration order. Use `Parameter::grad()` to read gradients, `Module::zero_grad()` to clear them, and `Parameter::replace()` to update values between passes. Use `no_grad` for evaluation without recording a graph.

Random weights use SplitMix64 with an explicit `u64` seed. Linear samples from `[-1/sqrt(in_features), 1/sqrt(in_features))`, and Embedding samples from `[-0.02, 0.02)`. Linear bias and LayerNorm bias start at zero, and LayerNorm gain starts at one.

```rust
use synapse::{
    TensorError,
    nn::{Embedding, LayerNorm, Linear, Module},
};

fn main() -> Result<(), TensorError> {
    let embedding = Embedding::new(8, 4, 7)?;
    let norm = LayerNorm::new(4, 1e-5)?;
    let projection = Linear::new(4, 2, true, 8)?;

    let features = embedding.forward(&[3, 1, 3])?;
    let logits = projection.forward(&norm.forward(&features)?)?;
    assert_eq!(logits.shape(), &[3, 2]);

    logits.sum_tensor().backward()?;
    assert!(embedding.parameters()[0].grad().is_some());
    Ok(())
}
```

## Loss and optimizers

Use `nn::cross_entropy` on raw logits with classes in the last dimension and one `i64` target per row in logical order. It averages the loss over rows whose targets differ from `ignore_index`. Empty or fully ignored batches return zero loss and zero gradients. `Tensor::softmax(axis)` and `Tensor::log_softmax(axis)` are available as differentiable tensor operations.

The `optim` module provides `Sgd` with momentum and optional L2 weight decay, and `AdamW` with bias correction and decoupled weight decay. `clip_grad_norm` clips the gradients across all parameters, and `WarmupCosine` sets a learning rate from the step number. Each optimizer exposes its configuration and state. State is sorted by parameter name and contains shapes, row-major buffers, and AdamW update counts.

```rust
use synapse::{
    Tensor,
    nn::{Linear, Module, cross_entropy},
    no_grad,
    optim::{AdamW, AdamWConfig, Optimizer, WarmupCosine, clip_grad_norm},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = Tensor::from_vec(&[4, 1], vec![-2., -1., 1., 2.])?;
    let targets = [0, 0, 1, 1];
    let mut model = Linear::new(1, 2, true, 7)?;
    let mut optimizer = AdamW::new(AdamWConfig::default())?;
    let schedule = WarmupCosine::new(0.15, 0.02, 3, 30)?;
    let loss = |model: &Linear| cross_entropy(&model.forward(&input)?, &targets, None);
    let initial = no_grad(|| loss(&model))?.get(&[])?;

    for step in 0..40 {
        model.zero_grad();
        loss(&model)?.backward()?;
        clip_grad_norm(&model.parameters(), 1.0)?;
        optimizer.set_learning_rate(schedule.learning_rate(step))?;
        optimizer.step(model.named_parameters_mut())?;
    }

    assert!(no_grad(|| loss(&model))?.get(&[])? < initial);
    Ok(())
}
```

## GPT

`Gpt` uses learned token and position embeddings, pre-LayerNorm blocks with multi-head causal self-attention and GELU, and a final LayerNorm. Set `tie_embeddings` to reuse the token embedding weights for the LM head. `forward` returns raw logits shaped `[sequence, vocab_size]`. `forward_batch` accepts row-major token IDs and returns `[batch, sequence, vocab_size]`.

`generate_greedy` selects the highest logit. `generate` also supports seeded temperature and top-k sampling. Both return the new token IDs and enforce the configured context length. The KV cache is deferred. Generation recomputes the prefix without recording gradients.

Synapse stores projection weights as `[out_features, in_features]` and embeddings as `[vocab_size, d_model]`. Neuron reads these rows with GGUF dimensions listed in the reverse order. Use `synapse export <checkpoint> <model.gguf>` to write an inference model. See the [GGUF export format and parity check](neuron-export.md).

```rust
use synapse::nn::{Gpt, GptConfig, Module, Sampling, cross_entropy};

fn main() -> Result<(), synapse::TensorError> {
    let model = Gpt::new(
        GptConfig {
            vocab_size: 8,
            context_length: 8,
            d_model: 4,
            heads: 2,
            layers: 1,
            mlp_ratio: 2,
            tie_embeddings: true,
        },
        7,
    )?;
    let logits = model.forward(&[1, 2, 1])?;
    assert_eq!(logits.shape(), &[3, 8]);
    cross_entropy(&logits, &[2, 1, 3], None)?.backward()?;

    let sampler = Sampling::Temperature {
        temperature: 0.8,
        top_k: Some(4),
    };
    let continuation = model.generate(&[1, 2], 3, sampler, 17)?;
    assert_eq!(continuation.len(), 3);
    Ok(())
}
```

## CPU trainer

`Trainer` runs next-byte training steps and evaluates a fixed set of held-out batches. This example uses a tiny GPT so it can run quickly from a Rust program.

```rust
use synapse::{
    data::{ByteTokenizer, TextDataset},
    nn::{Gpt, GptConfig},
    optim::{AdamWConfig, WarmupCosine},
    train::{TrainConfig, Trainer},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dataset = TextDataset::from_bytes(b"hello world\n".repeat(64))?;
    let model = Gpt::new(
        GptConfig {
            vocab_size: ByteTokenizer::VOCAB_SIZE,
            context_length: 8,
            d_model: 16,
            heads: 4,
            layers: 1,
            mlp_ratio: 2,
            tie_embeddings: true,
        },
        47,
    )?;
    let options = TrainConfig {
        batch_size: 2,
        accumulation_steps: 1,
        max_grad_norm: 1.0,
        schedule: WarmupCosine::new(0.002, 0.0002, 1, 8)?,
    };

    let mut trainer = Trainer::new(&dataset, model, options, AdamWConfig::default(), 47)?;
    for _ in 0..4 {
        println!("{:?}", trainer.step()?);
    }
    println!("validation_loss={:.6}", trainer.validation_loss(4, 17)?);
    Ok(())
}
```

Call `Trainer::save_checkpoint(path)` after an update. Load the file with `Checkpoint::load(path)` and call `resume(&dataset)` with the original corpus to continue. Use `Checkpoint::into_model()` to retrieve the trained GPT for sampling or export. [Checkpoint format](checkpoint.md), [Neuron export](neuron-export.md).

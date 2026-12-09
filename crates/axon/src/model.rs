use std::path::Path;

use synapse::{
    Tensor, TensorError,
    nn::{Gpt, GptConfig, Module},
    no_grad,
    train::{Checkpoint, TrainError},
};

/// GPT weights loaded for inference.
#[derive(Debug)]
pub struct Model {
    gpt: Gpt,
}

impl Model {
    /// Loads a Synapse training checkpoint.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, TrainError> {
        Ok(Self {
            gpt: Checkpoint::load(path)?.into_model(),
        })
    }

    /// Returns the GPT dimensions saved with the weights.
    pub fn config(&self) -> GptConfig {
        self.gpt.config()
    }

    /// Evaluates a fixed token sequence and returns `[sequence, vocabulary]` logits.
    pub fn logits(&self, tokens: &[usize]) -> Result<Tensor, TensorError> {
        no_grad(|| self.gpt.forward(tokens))
    }
}

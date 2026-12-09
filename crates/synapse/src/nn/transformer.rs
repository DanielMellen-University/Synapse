use super::attention::LayerCache;
use super::{
    CausalSelfAttention, GPT_LAYER_NORM_EPSILON, LayerNorm, Linear, Module, Parameter,
    prefix_parameters,
};
use crate::{Tensor, TensorError, rng::SplitMix64};

/// A pre-LayerNorm transformer block with causal attention and a GELU MLP.
#[derive(Debug)]
pub struct TransformerBlock {
    attention_norm: LayerNorm,
    attention: CausalSelfAttention,
    mlp_norm: LayerNorm,
    mlp_up: Linear,
    mlp_down: Linear,
}

impl TransformerBlock {
    /// Initializes the block for the given model width, head count and MLP width.
    pub fn new(
        d_model: usize,
        heads: usize,
        mlp_width: usize,
        seed: u64,
    ) -> Result<Self, TensorError> {
        let mut rng = SplitMix64(seed);
        Ok(Self {
            attention_norm: LayerNorm::new(d_model, GPT_LAYER_NORM_EPSILON)?,
            attention: CausalSelfAttention::new(d_model, heads, rng.next_u64())?,
            mlp_norm: LayerNorm::new(d_model, GPT_LAYER_NORM_EPSILON)?,
            mlp_up: Linear::new(d_model, mlp_width, true, rng.next_u64())?,
            mlp_down: Linear::new(mlp_width, d_model, true, rng.next_u64())?,
        })
    }

    pub(super) fn forward_cached_batch(
        &self,
        input: &Tensor,
        segments: &mut [(&mut LayerCache, usize)],
    ) -> Result<Tensor, TensorError> {
        let normalized = self.attention_norm.forward(input)?;
        let attended = input.add(&self.attention.forward_cached_batch(&normalized, segments)?)?;
        self.feed_forward(&attended)
    }

    fn feed_forward(&self, attended: &Tensor) -> Result<Tensor, TensorError> {
        let normalized = self.mlp_norm.forward(attended)?;
        let hidden = self.mlp_up.forward(&normalized)?.gelu();
        attended.add(&self.mlp_down.forward(&hidden)?)
    }
}

impl Module for TransformerBlock {
    /// Maps `[batch, sequence, d_model]` to the same shape.
    fn forward(&self, input: &Tensor) -> Result<Tensor, TensorError> {
        let normalized = self.attention_norm.forward(input)?;
        let attended = input.add(&self.attention.forward(&normalized)?)?;
        self.feed_forward(&attended)
    }

    fn named_parameters(&self) -> Vec<(String, &Parameter)> {
        let modules: [(&str, &dyn Module); 5] = [
            ("attention_norm", &self.attention_norm),
            ("attention", &self.attention),
            ("mlp_norm", &self.mlp_norm),
            ("mlp_up", &self.mlp_up),
            ("mlp_down", &self.mlp_down),
        ];
        modules
            .into_iter()
            .flat_map(|(name, module)| prefix_parameters(name, module.named_parameters()))
            .collect()
    }

    fn named_parameters_mut(&mut self) -> Vec<(String, &mut Parameter)> {
        let modules: [(&str, &mut dyn Module); 5] = [
            ("attention_norm", &mut self.attention_norm),
            ("attention", &mut self.attention),
            ("mlp_norm", &mut self.mlp_norm),
            ("mlp_up", &mut self.mlp_up),
            ("mlp_down", &mut self.mlp_down),
        ];
        modules
            .into_iter()
            .flat_map(|(name, module)| prefix_parameters(name, module.named_parameters_mut()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_residual_paths_carry_values_and_gradients_with_zero_projections() {
        let mut block = TransformerBlock::new(4, 2, 6, 8).unwrap();
        for (name, parameter) in block.named_parameters_mut() {
            if name == "attention.output.weight" || name == "mlp_down.weight" {
                parameter
                    .replace(Tensor::zeros(parameter.tensor().shape()).unwrap())
                    .unwrap();
            }
        }
        let input = Tensor::from_vec(&[1, 2, 4], vec![0.2, 0.4, -0.6, 0.8, 0.3, -0.5, 0.1, -0.2])
            .unwrap()
            .with_grad();
        let output = block.forward(&input).unwrap();
        assert_eq!(output.shape(), input.shape());
        assert_eq!(output.to_vec(), input.to_vec());
        output.sum_tensor().backward().unwrap();
        assert_eq!(input.grad().unwrap().to_vec(), [1.0; 8]);
    }
}

//! Trainable neural network layers and their parameters.

use crate::{Tensor, TensorError};

pub use crate::tensor::cross_entropy;

mod attention;
mod embedding;
mod gpt;
mod init;
mod layer_norm;
mod linear;
mod parameter;
mod sampling;
mod transformer;

pub use attention::CausalSelfAttention;
pub use embedding::Embedding;
pub use gpt::{Gpt, GptCache, GptConfig};
pub use layer_norm::LayerNorm;
pub use linear::Linear;
pub use parameter::Parameter;
pub use sampling::{Sampling, TokenSampler};
pub use transformer::TransformerBlock;

pub(crate) const GPT_LAYER_NORM_EPSILON: f32 = 1e-5;

/// A differentiable forward pass with registered trainable parameters.
///
/// Implementations register parameters by returning them from both named
/// accessors in the same order. Names should be unique and stable within a
/// module. Composed modules can prefix names with the child name and a dot.
///
/// The default input is a tensor. Modules can choose another input type, such
/// as a slice of integer token IDs.
pub trait Module<Input: ?Sized = Tensor> {
    /// Evaluates the module on an input.
    fn forward(&self, input: &Input) -> Result<Tensor, TensorError>;

    /// Returns the parameters and their names in registration order.
    fn named_parameters(&self) -> Vec<(String, &Parameter)>;

    /// Returns mutable parameters with the same names and order.
    fn named_parameters_mut(&mut self) -> Vec<(String, &mut Parameter)>;

    /// Returns the parameters in registration order.
    fn parameters(&self) -> Vec<&Parameter> {
        self.named_parameters()
            .into_iter()
            .map(|(_, parameter)| parameter)
            .collect()
    }

    /// Returns mutable parameters in registration order.
    fn parameters_mut(&mut self) -> Vec<&mut Parameter> {
        self.named_parameters_mut()
            .into_iter()
            .map(|(_, parameter)| parameter)
            .collect()
    }

    /// Clears accumulated gradients for every registered parameter.
    fn zero_grad(&self) {
        for parameter in self.parameters() {
            parameter.zero_grad();
        }
    }
}

fn prefix_parameters<P>(
    prefix: &str,
    parameters: Vec<(String, P)>,
) -> impl Iterator<Item = (String, P)> {
    parameters
        .into_iter()
        .map(move |(name, parameter)| (format!("{prefix}.{name}"), parameter))
}

fn require_shape(tensor: &Tensor, expected: &[usize]) -> Result<(), TensorError> {
    if tensor.shape() != expected {
        return Err(TensorError::ShapeMismatch {
            expected: expected.to_vec(),
            actual: tensor.shape().to_vec(),
        });
    }
    Ok(())
}

fn parameter_shape<const N: usize>(
    name: &'static str,
    shape: &[usize],
) -> Result<[usize; N], TensorError> {
    <[usize; N]>::try_from(shape)
        .ok()
        .filter(|shape| !shape.contains(&0))
        .ok_or_else(|| TensorError::ParameterDimensions {
            name,
            rank: N,
            shape: shape.to_vec(),
        })
}

fn feature_axis(input: &Tensor, features: usize) -> Result<usize, TensorError> {
    if input.shape().last() == Some(&features) {
        Ok(input.rank() - 1)
    } else {
        Err(TensorError::FeatureShape {
            features,
            shape: input.shape().to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scale {
        weight: Parameter,
    }

    impl Module for Scale {
        fn forward(&self, input: &Tensor) -> Result<Tensor, TensorError> {
            input.multiply(self.weight.tensor())
        }

        fn named_parameters(&self) -> Vec<(String, &Parameter)> {
            vec![("weight".into(), &self.weight)]
        }

        fn named_parameters_mut(&mut self) -> Vec<(String, &mut Parameter)> {
            vec![("weight".into(), &mut self.weight)]
        }
    }

    #[test]
    fn accesses_and_updates_registered_parameters_through_a_module() {
        let mut scale = Scale {
            weight: Parameter::new(Tensor::scalar(2.0)),
        };
        let module: &mut dyn Module = &mut scale;
        let input = Tensor::scalar(3.0);
        let output = module.forward(&input).unwrap();
        assert_eq!(output.to_vec(), [6.0]);
        assert_eq!(module.named_parameters()[0].0, "weight");
        assert_eq!(module.named_parameters_mut()[0].0, "weight");
        output.backward().unwrap();
        assert_eq!(module.parameters()[0].grad().unwrap().to_vec(), [3.0]);
        module.zero_grad();
        assert!(module.parameters()[0].grad().is_none());
        module.parameters_mut()[0]
            .replace(Tensor::scalar(4.0))
            .unwrap();
        assert_eq!(module.forward(&input).unwrap().to_vec(), [12.0]);
    }
}

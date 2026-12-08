use super::{Module, Parameter, feature_axis, init, parameter_shape, require_shape};
use crate::{Tensor, TensorError};

/// An affine projection along the last input dimension.
#[derive(Debug)]
pub struct Linear {
    weight: Parameter,
    bias: Option<Parameter>,
}

impl Linear {
    /// Initializes weights uniformly in `[-1/sqrt(in_features), 1/sqrt(in_features))`
    /// using the given seed. The optional bias starts at zero.
    pub fn new(
        in_features: usize,
        out_features: usize,
        bias: bool,
        seed: u64,
    ) -> Result<Self, TensorError> {
        let shape = parameter_shape::<2>("weight", &[out_features, in_features])?;
        let bound = 1.0 / (in_features as f32).sqrt();
        let weight = init::uniform(&shape, bound, seed)?;
        let bias = bias.then(|| Tensor::zeros(&[out_features])).transpose()?;
        Self::from_tensors(weight, bias)
    }

    /// Creates a layer from weights shaped `[out_features, in_features]` and
    /// an optional bias shaped `[out_features]`.
    pub fn from_tensors(weight: Tensor, bias: Option<Tensor>) -> Result<Self, TensorError> {
        let [out_features, _] = parameter_shape::<2>("weight", weight.shape())?;
        if let Some(bias) = &bias {
            require_shape(bias, &[out_features])?;
        }
        Ok(Self {
            weight: Parameter::new(weight),
            bias: bias.map(Parameter::new),
        })
    }
}

impl Module for Linear {
    fn forward(&self, input: &Tensor) -> Result<Tensor, TensorError> {
        let weight = self.weight.tensor();
        let out_features = weight.shape()[0];
        let in_features = weight.shape()[1];
        let axis = feature_axis(input, in_features)?;
        let rows = input.len() / in_features;
        let input_rows = input.contiguous().reshape(&[rows, in_features])?;
        let projected = input_rows.matmul(&weight.transpose(0, 1)?)?;
        let projected = match &self.bias {
            Some(bias) => projected.add(bias.tensor())?,
            None => projected,
        };
        let mut shape = input.shape().to_vec();
        shape[axis] = out_features;
        projected.reshape(&shape)
    }

    fn named_parameters(&self) -> Vec<(String, &Parameter)> {
        let mut parameters = vec![("weight".into(), &self.weight)];
        if let Some(bias) = &self.bias {
            parameters.push(("bias".into(), bias));
        }
        parameters
    }

    fn named_parameters_mut(&mut self) -> Vec<(String, &mut Parameter)> {
        let mut parameters = vec![("weight".into(), &mut self.weight)];
        if let Some(bias) = &mut self.bias {
            parameters.push(("bias".into(), bias));
        }
        parameters
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projects_fixed_values_with_and_without_bias() {
        let input = Tensor::from_vec(&[1, 2, 3], vec![1.0, 2.0, -1.0, -2.0, 0.0, 3.0]).unwrap();
        let weight = Tensor::from_vec(&[2, 3], vec![2.0, -1.0, 3.0, -1.0, 0.5, 2.0]).unwrap();
        let bias = Tensor::from_vec(&[2], vec![1.0, -2.0]).unwrap();
        let layer = Linear::from_tensors(weight.clone(), Some(bias)).unwrap();
        let output = layer.forward(&input).unwrap();
        assert_eq!(output.shape(), &[1, 2, 2]);
        assert_eq!(output.to_vec(), [-2.0, -4.0, 6.0, 6.0]);
        assert_eq!(layer.named_parameters()[0].0, "weight");
        assert_eq!(layer.named_parameters()[1].0, "bias");

        let layer = Linear::from_tensors(weight, None).unwrap();
        let output = layer.forward(&input).unwrap();
        assert_eq!(output.shape(), &[1, 2, 2]);
        assert_eq!(output.to_vec(), [-3.0, -2.0, 5.0, 8.0]);
        assert_eq!(layer.named_parameters().len(), 1);
    }

    #[test]
    fn initializes_linear_from_the_seed_with_fan_in_scaling() {
        let first = Linear::new(4, 3, true, 7).unwrap();
        let same_seed = Linear::new(4, 3, false, 7).unwrap();
        let other_seed = Linear::new(4, 3, true, 8).unwrap();
        let weight = first.weight.tensor().to_vec();
        assert_eq!(weight, same_seed.weight.tensor().to_vec());
        assert_ne!(weight, other_seed.weight.tensor().to_vec());
        assert!(weight.iter().all(|value| (-0.5..0.5).contains(value)));
        assert_eq!(first.bias.unwrap().tensor().to_vec(), [0.0; 3]);
    }
}

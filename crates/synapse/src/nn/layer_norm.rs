use super::{Module, Parameter, feature_axis, parameter_shape, require_shape};
use crate::{Tensor, TensorError};

/// Layer normalization over the last dimension with learnable gain and bias.
#[derive(Debug)]
pub struct LayerNorm {
    gain: Parameter,
    bias: Parameter,
    eps: f32,
}

impl LayerNorm {
    /// Creates a layer with unit gain and zero bias.
    /// Epsilon must be finite and positive.
    pub fn new(features: usize, eps: f32) -> Result<Self, TensorError> {
        validate_epsilon(eps)?;
        let shape = parameter_shape::<1>("gain", &[features])?;
        Self::from_tensors(Tensor::ones(&shape)?, Tensor::zeros(&shape)?, eps)
    }

    /// Creates a layer from gain and bias vectors shaped `[features]`.
    pub fn from_tensors(gain: Tensor, bias: Tensor, eps: f32) -> Result<Self, TensorError> {
        validate_epsilon(eps)?;
        let shape = parameter_shape::<1>("gain", gain.shape())?;
        require_shape(&bias, &shape)?;
        Ok(Self {
            gain: Parameter::new(gain),
            bias: Parameter::new(bias),
            eps,
        })
    }
}

fn validate_epsilon(eps: f32) -> Result<(), TensorError> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(TensorError::InvalidEpsilon);
    }
    Ok(())
}

impl Module for LayerNorm {
    fn forward(&self, input: &Tensor) -> Result<Tensor, TensorError> {
        let axis = feature_axis(input, self.gain.tensor().len())?;
        let mut reduced_shape = input.shape().to_vec();
        reduced_shape[axis] = 1;

        let mean = input.mean_axis(axis)?.reshape(&reduced_shape)?;
        let centered = input.subtract(&mean)?;
        let variance = centered
            .multiply(&centered)?
            .mean_axis(axis)?
            .reshape(&reduced_shape)?;
        let stddev = variance.add(&Tensor::scalar(self.eps))?.sqrt();
        centered
            .divide(&stddev)?
            .multiply(self.gain.tensor())?
            .add(self.bias.tensor())
    }

    fn named_parameters(&self) -> Vec<(String, &Parameter)> {
        vec![("gain".into(), &self.gain), ("bias".into(), &self.bias)]
    }

    fn named_parameters_mut(&mut self) -> Vec<(String, &mut Parameter)> {
        vec![
            ("gain".into(), &mut self.gain),
            ("bias".into(), &mut self.bias),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_each_feature_row_with_population_variance_and_affine_parameters() {
        let input = Tensor::from_vec(&[1, 3, 2], vec![1.0, 3.0, 9.0, 7.0, 4.0, 4.0]).unwrap();
        let gain = Tensor::from_vec(&[2], vec![2.0, -3.0]).unwrap();
        let bias = Tensor::from_vec(&[2], vec![0.25, 0.75]).unwrap();
        let layer = LayerNorm::from_tensors(gain, bias, 3.0).unwrap();
        let output = layer.forward(&input).unwrap();
        assert_eq!(output.shape(), &[1, 3, 2]);
        assert_eq!(output.to_vec(), [-0.75, -0.75, 1.25, 2.25, 0.25, 0.75]);
        assert_eq!(layer.named_parameters()[0].0, "gain");
        assert_eq!(layer.named_parameters()[1].0, "bias");
    }

    #[test]
    fn starts_with_unit_gain_and_zero_bias() {
        let layer = LayerNorm::new(3, 1e-5).unwrap();
        assert_eq!(layer.gain.tensor().to_vec(), [1.0; 3]);
        assert_eq!(layer.bias.tensor().to_vec(), [0.0; 3]);
    }
}

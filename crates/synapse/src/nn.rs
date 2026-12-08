//! Trainable neural network layers and their parameters.

use crate::{Tensor, TensorError};

mod parameter;

pub use parameter::Parameter;

fn require_shape(tensor: &Tensor, expected: &[usize]) -> Result<(), TensorError> {
    if tensor.shape() != expected {
        return Err(TensorError::ShapeMismatch {
            expected: expected.to_vec(),
            actual: tensor.shape().to_vec(),
        });
    }
    Ok(())
}

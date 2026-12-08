use super::{Tensor, TensorError};

impl Tensor {
    /// Sums all elements in logical order. The sum of an empty tensor is zero.
    pub fn sum(&self) -> f32 {
        self.values().fold(0.0, |total, value| total + value)
    }

    /// Returns the arithmetic mean, or an error if the tensor is empty.
    pub fn mean(&self) -> Result<f32, TensorError> {
        if self.is_empty() {
            return Err(TensorError::EmptyReduction);
        }
        Ok(self.sum() / self.len() as f32)
    }

    /// Returns the largest element or NaN if any element is NaN.
    /// Returns an error if the tensor is empty.
    pub fn max(&self) -> Result<f32, TensorError> {
        self.values()
            .reduce(max_propagating_nan)
            .ok_or(TensorError::EmptyReduction)
    }
}

fn max_propagating_nan(left: f32, right: f32) -> f32 {
    if left.is_nan() || right.is_nan() {
        f32::NAN
    } else {
        left.max(right)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduces_dense_and_transposed_tensors() {
        let tensor = Tensor::from_vec(&[2, 3], vec![-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]).unwrap();
        for tensor in [tensor.clone(), tensor.transpose(0, 1).unwrap()] {
            assert_eq!(tensor.sum(), -21.0);
            assert_eq!(tensor.mean().unwrap(), -3.5);
            assert_eq!(tensor.max().unwrap(), -1.0);
        }
    }

    #[test]
    fn distinguishes_empty_and_scalar_reductions() {
        let empty = Tensor::zeros(&[2, 0]).unwrap();
        assert_eq!(empty.sum().to_bits(), 0.0f32.to_bits());
        assert_eq!(empty.mean().unwrap_err(), TensorError::EmptyReduction);
        assert_eq!(empty.max().unwrap_err(), TensorError::EmptyReduction);

        let scalar = Tensor::scalar(4.0);
        assert_eq!(scalar.sum(), 4.0);
        assert_eq!(scalar.mean().unwrap(), 4.0);
        assert_eq!(scalar.max().unwrap(), 4.0);
    }

    #[test]
    fn reductions_propagate_nan() {
        for values in [vec![f32::NAN, 1.0], vec![1.0, f32::NAN]] {
            let tensor = Tensor::from_vec(&[2], values).unwrap();
            assert!(tensor.sum().is_nan());
            assert!(tensor.mean().unwrap().is_nan());
            assert!(tensor.max().unwrap().is_nan());
        }
    }
}

use super::require_shape;
use crate::{Tensor, TensorError};

/// A trainable tensor whose gradient accumulates on a leaf.
#[derive(Debug)]
pub struct Parameter {
    tensor: Tensor,
}

impl Parameter {
    /// Registers a tensor for training. An existing tracked leaf keeps its
    /// identity and gradient. A tensor produced by an operation becomes a new leaf.
    pub fn new(tensor: Tensor) -> Self {
        Self {
            tensor: tensor.into_tracked_leaf(),
        }
    }

    /// Borrows the tracked tensor used by forward operations.
    pub fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    /// Returns the accumulated gradient, if there is one.
    pub fn grad(&self) -> Option<Tensor> {
        self.tensor.grad()
    }

    /// Clears the accumulated gradient before the next backward pass.
    pub fn zero_grad(&self) {
        self.tensor.zero_grad();
    }

    /// Replaces the value with a fresh leaf of the same shape.
    /// Subsequent forwards start with no accumulated gradient for this parameter.
    /// Graphs built before replacement still point to the previous leaf.
    pub fn replace(&mut self, tensor: Tensor) -> Result<(), TensorError> {
        require_shape(&tensor, self.tensor.shape())?;
        self.tensor = tensor.detach().with_grad();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_values_and_preserves_existing_leaf_identity() {
        let fresh = Parameter::new(Tensor::scalar(3.0));
        assert!(fresh.tensor().requires_grad());
        assert!(fresh.grad().is_none());
        fresh.tensor().backward().unwrap();
        assert_eq!(fresh.grad().unwrap().to_vec(), [1.0]);

        let leaf = Tensor::scalar(2.0).with_grad();
        let parameter = Parameter::new(leaf.clone());
        parameter.tensor().negate().backward().unwrap();
        assert_eq!(leaf.grad().unwrap().to_vec(), [-1.0]);
        parameter.zero_grad();
        assert!(leaf.grad().is_none());
    }

    #[test]
    fn registers_a_computed_initial_value_as_an_independent_leaf() {
        let source = Tensor::scalar(2.0).with_grad();
        let computed = source.negate();
        let parameter = Parameter::new(computed.clone());
        assert_eq!(parameter.tensor().to_vec(), [-2.0]);
        parameter.tensor().backward().unwrap();
        assert_eq!(parameter.grad().unwrap().to_vec(), [1.0]);
        assert!(source.grad().is_none());
        assert!(computed.grad().is_none());
    }

    #[test]
    fn replaces_values_without_changing_previous_graphs_or_inheriting_gradients() {
        let mut parameter = Parameter::new(Tensor::scalar(2.0));
        let previous = parameter.tensor().clone();
        let original_graph = previous.multiply(&previous).unwrap();
        original_graph.backward().unwrap();
        assert_eq!(
            parameter.replace(Tensor::zeros(&[1]).unwrap()),
            Err(TensorError::ShapeMismatch {
                expected: vec![],
                actual: vec![1],
            })
        );
        assert_eq!(parameter.grad().unwrap().to_vec(), [4.0]);
        let replacement = Tensor::scalar(3.0).with_grad();
        replacement.backward().unwrap();
        parameter.replace(replacement.clone()).unwrap();
        assert_eq!(parameter.tensor().to_vec(), [3.0]);
        assert!(parameter.grad().is_none());
        original_graph.backward().unwrap();
        assert_eq!(previous.grad().unwrap().to_vec(), [8.0]);
        assert!(parameter.grad().is_none());
        parameter.tensor().negate().backward().unwrap();
        assert_eq!(parameter.grad().unwrap().to_vec(), [-1.0]);
        assert_eq!(replacement.grad().unwrap().to_vec(), [1.0]);
    }
}

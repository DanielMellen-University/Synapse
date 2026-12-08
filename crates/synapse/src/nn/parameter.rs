use crate::Tensor;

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
}

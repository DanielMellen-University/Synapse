use super::{Tensor, TensorError};
use std::sync::{Arc, Mutex};

#[derive(Default)]
pub(super) struct Node {
    gradient: Mutex<Option<Tensor>>,
}

impl std::fmt::Debug for Node {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Node").finish_non_exhaustive()
    }
}

impl Node {
    fn accumulate(&self, gradient: Tensor) {
        let mut stored = self.gradient.lock().unwrap();
        *stored = Some(match stored.take() {
            Some(previous) => previous
                .add(&gradient)
                .expect("gradients for the same tensor have the same shape"),
            None => gradient,
        });
    }
}

impl Tensor {
    /// Enables gradient tracking, creating a leaf if this tensor is untracked.
    /// Clones of a tracked tensor share its gradient.
    pub fn with_grad(mut self) -> Self {
        self.node.get_or_insert_with(Arc::default);
        self
    }

    /// Returns whether this tensor participates in gradient tracking.
    pub fn requires_grad(&self) -> bool {
        self.node.is_some()
    }

    /// Shares the tensor's values and layout without tracking gradients.
    pub fn detach(&self) -> Self {
        Self {
            data: Arc::clone(&self.data),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            node: None,
        }
    }

    /// Returns a snapshot of the accumulated gradient, if one is present.
    pub fn grad(&self) -> Option<Self> {
        self.node.as_ref()?.gradient.lock().unwrap().clone()
    }

    /// Clears the accumulated gradient for this tensor and its clones.
    pub fn zero_grad(&self) {
        if let Some(node) = &self.node {
            *node.gradient.lock().unwrap() = None;
        }
    }

    /// Accumulates gradients starting with a gradient of one for a scalar output.
    pub fn backward(&self) -> Result<(), TensorError> {
        if self.rank() != 0 {
            return Err(TensorError::NonScalarBackward {
                shape: self.shape.clone(),
            });
        }
        let node = self.node.as_ref().ok_or(TensorError::GradNotTracked)?;
        node.accumulate(Self::scalar(1.0));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_leaf_identity_independently_of_value_storage() {
        let values = Tensor::scalar(4.0);
        let leaf = values.clone().with_grad();
        let alias = leaf.clone().with_grad();
        let detached = leaf.detach();
        let other_leaf = detached.clone().with_grad();

        assert!(leaf.requires_grad());
        assert!(!values.requires_grad());
        assert!(!detached.requires_grad());
        assert!(leaf.grad().is_none());
        assert!(Arc::ptr_eq(&leaf.data, &detached.data));
        assert!(Arc::ptr_eq(
            leaf.node.as_ref().unwrap(),
            alias.node.as_ref().unwrap()
        ));
        assert!(!Arc::ptr_eq(
            leaf.node.as_ref().unwrap(),
            other_leaf.node.as_ref().unwrap()
        ));
    }

    #[test]
    fn scalar_backward_accumulates_and_zero_grad_clears_shared_state() {
        let leaf = Tensor::scalar(4.0).with_grad();
        let alias = leaf.clone();
        leaf.backward().unwrap();
        let first = leaf.grad().unwrap();
        alias.backward().unwrap();
        assert_eq!(leaf.grad().unwrap().to_vec(), [2.0]);
        assert_eq!(first.to_vec(), [1.0]);
        assert!(!first.requires_grad());

        alias.zero_grad();
        assert!(leaf.grad().is_none());
        leaf.backward().unwrap();
        assert_eq!(leaf.grad().unwrap().to_vec(), [1.0]);
    }

    #[test]
    fn scalar_backward_rejects_untracked_and_nonscalar_outputs() {
        assert_eq!(
            Tensor::scalar(1.0).backward(),
            Err(TensorError::GradNotTracked)
        );
        let vector = Tensor::ones(&[1]).unwrap().with_grad();
        assert_eq!(
            vector.backward(),
            Err(TensorError::NonScalarBackward { shape: vec![1] })
        );
        assert!(vector.grad().is_none());
    }
}

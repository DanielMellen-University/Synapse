use super::Tensor;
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
}

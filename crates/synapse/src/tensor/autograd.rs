use super::{Tensor, TensorError};
use std::{
    cell::Cell,
    collections::{HashMap, HashSet, hash_map::Entry},
    mem, ptr,
    sync::{Arc, Mutex},
};

thread_local! {
    static RECORDING: Cell<bool> = const { Cell::new(true) };
}

struct RecordingGuard(bool);

impl Drop for RecordingGuard {
    fn drop(&mut self) {
        RECORDING.set(self.0);
    }
}

pub(super) fn with_recording<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    let _guard = RecordingGuard(RECORDING.replace(enabled));
    f()
}

/// Runs a closure with operation recording disabled on the current thread.
/// The previous setting is restored when the closure returns or unwinds.
/// Explicit leaf creation with [`Tensor::with_grad`] remains available.
pub fn no_grad<T>(f: impl FnOnce() -> T) -> T {
    with_recording(false, f)
}

type Backward = dyn Fn(usize, &Tensor) -> Result<Tensor, TensorError> + Send + Sync;

struct Operation {
    parents: Vec<(usize, Arc<Node>)>,
    backward: Box<Backward>,
}

#[derive(Default)]
pub(super) struct Node {
    gradient: Mutex<Option<Tensor>>,
    operation: Option<Operation>,
}

impl std::fmt::Debug for Node {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Node").finish_non_exhaustive()
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        let Some(operation) = &mut self.operation else {
            return;
        };
        // Release exclusively owned ancestors iteratively, just as backward visits them.
        let mut parents = mem::take(&mut operation.parents);
        while let Some((_, parent)) = parents.pop() {
            if let Some(mut node) = Arc::into_inner(parent)
                && let Some(operation) = &mut node.operation
            {
                parents.append(&mut operation.parents);
            }
        }
    }
}

impl Node {
    fn accumulate(&self, gradient: Tensor) {
        let mut stored = self.gradient.lock().unwrap();
        *stored = Some(match stored.take() {
            Some(previous) => add_gradients(&previous, &gradient),
            None => gradient,
        });
    }
}

fn add_gradients(left: &Tensor, right: &Tensor) -> Tensor {
    left.add(right)
        .expect("gradients for the same tensor have the same shape")
}

fn topological_order(root: &Node) -> Vec<&Node> {
    let mut visited = HashSet::new();
    let mut stack = vec![(root, false)];
    let mut order = Vec::new();
    while let Some((node, expanded)) = stack.pop() {
        if expanded {
            order.push(node);
        } else if visited.insert(ptr::from_ref(node)) {
            stack.push((node, true));
            if let Some(operation) = &node.operation {
                stack.extend(
                    operation
                        .parents
                        .iter()
                        .rev()
                        .map(|(_, parent)| (&**parent, false)),
                );
            }
        }
    }
    order
}

impl Tensor {
    /// Enables gradient tracking, creating a leaf if this tensor is untracked.
    /// Clones of a tracked tensor share its gradient.
    pub fn with_grad(mut self) -> Self {
        self.node.get_or_insert_with(Arc::default);
        self
    }

    pub(crate) fn into_tracked_leaf(self) -> Self {
        if self
            .node
            .as_ref()
            .is_some_and(|node| node.operation.is_some())
        {
            self.detach().with_grad()
        } else {
            self.with_grad()
        }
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

    pub(crate) fn grad_id(&self) -> Option<usize> {
        self.node.as_ref().map(|node| Arc::as_ptr(node).addr())
    }

    pub(crate) fn scale_grad(&self, scale: f64) {
        if let Some(node) = &self.node
            && let Some(gradient) = node.gradient.lock().unwrap().as_mut()
        {
            let values = gradient
                .values()
                .map(|value| (f64::from(value) * scale) as f32)
                .collect();
            *gradient = Self::from_vec(gradient.shape(), values)
                .expect("scaling a gradient preserves its shape");
        }
    }

    /// Accumulates gradients starting with a gradient of one for a scalar output.
    pub fn backward(&self) -> Result<(), TensorError> {
        if self.rank() != 0 {
            return Err(TensorError::NonScalarBackward {
                shape: self.shape.clone(),
            });
        }
        self.backward_with(&Self::scalar(1.0))
    }

    /// Backpropagates with an output gradient of the same shape as this tensor.
    /// Each pass adds its gradients to those already stored on the graph.
    pub fn backward_with(&self, gradient: &Self) -> Result<(), TensorError> {
        let root = self.node.as_deref().ok_or(TensorError::GradNotTracked)?;
        if gradient.shape != self.shape {
            return Err(TensorError::GradientShape {
                output: self.shape.clone(),
                gradient: gradient.shape.clone(),
            });
        }

        no_grad(|| Self::propagate(root, gradient.detach()))
    }

    fn propagate(root: &Node, gradient: Self) -> Result<(), TensorError> {
        let order = topological_order(root);
        let mut pending = HashMap::from([(ptr::from_ref(root), gradient)]);
        let mut completed = Vec::with_capacity(order.len());
        for node in order.into_iter().rev() {
            let gradient = pending
                .remove(&ptr::from_ref(node))
                .expect("reachable gradient");
            if let Some(operation) = &node.operation {
                for (index, parent) in &operation.parents {
                    let contribution = (operation.backward)(*index, &gradient)?;
                    match pending.entry(Arc::as_ptr(parent)) {
                        Entry::Occupied(mut entry) => {
                            entry.insert(add_gradients(entry.get(), &contribution));
                        }
                        Entry::Vacant(entry) => {
                            entry.insert(contribution);
                        }
                    }
                }
            }
            completed.push((node, gradient));
        }
        for (node, gradient) in completed {
            node.accumulate(gradient);
        }
        Ok(())
    }

    pub(super) fn record<const N: usize, F>(
        mut self,
        inputs: [&Self; N],
        build_backward: impl FnOnce(&Self) -> F,
    ) -> Self
    where
        F: Fn(usize, &Self) -> Result<Self, TensorError> + Send + Sync + 'static,
    {
        if !RECORDING.get() {
            return self;
        }
        let parents: Vec<_> = inputs
            .into_iter()
            .enumerate()
            .filter_map(|(index, input)| Some((index, Arc::clone(input.node.as_ref()?))))
            .collect();
        if !parents.is_empty() {
            self.node = Some(Arc::new(Node {
                gradient: Mutex::default(),
                operation: Some(Operation {
                    parents,
                    backward: Box::new(build_backward(&self)),
                }),
            }));
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_graph_backward_and_drop_fit_on_a_small_stack() {
        let worker = std::thread::Builder::new()
            .stack_size(128 * 1024)
            .spawn(|| {
                let leaf = Tensor::scalar(1.0).with_grad();
                let mut output = leaf.clone();
                for _ in 0..10_000 {
                    output = output.negate();
                }
                output.backward().unwrap();
                assert_eq!(leaf.grad().unwrap().to_vec(), [1.0]);
                drop(output);
            })
            .unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn no_grad_is_nested_and_thread_local() {
        let leaf = Tensor::zeros(&[2, 3]).unwrap().with_grad();
        let forward = || leaf.transpose(0, 1).unwrap();
        no_grad(|| {
            assert!(!forward().requires_grad());
            assert!(!no_grad(forward).requires_grad());
            assert!(!forward().requires_grad());
            assert!(
                std::thread::scope(|scope| scope.spawn(forward).join().unwrap()).requires_grad()
            );
            assert!(Tensor::scalar(0.0).with_grad().requires_grad());
        });
        assert!(forward().requires_grad());
    }

    #[test]
    fn no_grad_restores_recording_after_a_panic() {
        let leaf = Tensor::zeros(&[2, 3]).unwrap().with_grad();
        let result = std::panic::catch_unwind(|| no_grad(|| panic!("stop recording")));
        assert!(result.is_err());
        assert!(leaf.transpose(0, 1).unwrap().requires_grad());
    }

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

    #[test]
    fn topological_backward_propagates_through_transpose_views() {
        let leaf = Tensor::zeros(&[2, 3]).unwrap().with_grad();
        let view = leaf.transpose(0, 1).unwrap();
        let output = view.transpose(1, 0).unwrap();
        let seed = Tensor::from_vec(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap()
            .with_grad();
        output.backward_with(&seed).unwrap();
        assert_eq!(
            view.grad().unwrap().to_vec(),
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
        assert_eq!(leaf.grad().unwrap().to_vec(), seed.to_vec());
        assert_eq!(output.grad().unwrap().to_vec(), seed.to_vec());
        assert!(seed.grad().is_none());
        assert!(!output.grad().unwrap().requires_grad());

        assert_eq!(
            view.backward_with(&seed),
            Err(TensorError::GradientShape {
                output: vec![3, 2],
                gradient: vec![2, 3]
            })
        );
        assert_eq!(leaf.grad().unwrap().to_vec(), seed.to_vec());
    }
}

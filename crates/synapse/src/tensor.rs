use std::{error::Error, fmt, mem::size_of, sync::Arc};

mod autograd;
mod cross_entropy;
mod elementwise;
mod gather;
mod gradcheck;
mod heads;
mod mask;
mod matmul;
mod reduction;
mod softmax;

pub use autograd::no_grad;
pub use cross_entropy::cross_entropy;
pub use gradcheck::{GradCheckError, GradCheckOptions, gradcheck};

/// An `f32` tensor with immutable shared values and a strided layout.
///
/// Dimensions follow row-major order in newly created tensors. A rank-zero
/// tensor is a scalar. A tensor with any zero-length dimension is empty.
#[derive(Clone, Debug)]
pub struct Tensor {
    data: Arc<Vec<f32>>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    node: Option<Arc<autograd::Node>>,
}

/// An error from a tensor operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorError {
    /// The shape exceeds the capacity of a single `f32` allocation.
    ShapeOverflow { shape: Vec<usize> },
    /// The input buffer length differs from the shape's element count.
    DataLength { expected: usize, actual: usize },
    /// A tensor has a different shape from the required shape.
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// A layer parameter needs a specific rank and nonzero dimensions.
    ParameterDimensions {
        name: &'static str,
        rank: usize,
        shape: Vec<usize>,
    },
    /// A layer input must have the requested number of features in its last dimension.
    FeatureShape { features: usize, shape: Vec<usize> },
    /// LayerNorm epsilon must be finite and positive.
    InvalidEpsilon,
    /// The operation requires a specific rank.
    Rank { expected: usize, actual: usize },
    /// The model width must be a nonzero multiple of the nonzero head count.
    HeadCount { features: usize, heads: usize },
    /// The model configuration has an invalid dimension.
    InvalidGptConfig { message: &'static str },
    /// The cache and GPT have different dimensions.
    IncompatibleGptCache,
    /// A sequence exceeds the configured context length.
    ContextLength { length: usize, max: usize },
    /// Generation requires at least one prompt token.
    EmptyPrompt,
    /// A sampling logit must be finite.
    NonFiniteLogit { token: usize },
    /// Sampling temperature must be finite and positive.
    InvalidTemperature,
    /// Top-k must select at least one token and fit in the vocabulary.
    InvalidTopK { top_k: usize, vocab_size: usize },
    /// An index has the wrong rank or a component is out of bounds.
    InvalidIndex {
        index: Vec<usize>,
        shape: Vec<usize>,
    },
    /// Gathering rows requires a rank-two tensor.
    GatherShape { shape: Vec<usize> },
    /// A row index is outside the input tensor.
    GatherIndex { index: usize, rows: usize },
    /// The requested shape has a different number of elements.
    ReshapeSize { from: Vec<usize>, to: Vec<usize> },
    /// A reshape view requires contiguous row-major storage.
    NonContiguous,
    /// The axis is outside the tensor's rank.
    InvalidAxis { axis: usize, rank: usize },
    /// An elementwise operation received incompatible shapes.
    BroadcastShape { left: Vec<usize>, right: Vec<usize> },
    /// Matrix multiplication requires two rank-two tensors with matching inner dimensions.
    MatmulShape { left: Vec<usize>, right: Vec<usize> },
    /// Batched matrix multiplication requires matching batch and inner dimensions.
    BatchedMatmulShape { left: Vec<usize>, right: Vec<usize> },
    /// A causal mask needs trailing query and key axes.
    CausalMaskShape { shape: Vec<usize> },
    /// Mean and maximum require at least one element on the reduced dimension.
    EmptyReduction,
    /// Cross-entropy requires a nonempty last dimension of classes.
    ClassShape { shape: Vec<usize> },
    /// The number of targets must match the number of logit rows.
    TargetCount { expected: usize, actual: usize },
    /// A non-ignored target must be a valid zero-based class index.
    TargetIndex {
        row: usize,
        target: i64,
        classes: usize,
    },
    /// Backward requires a tensor that tracks gradients.
    GradNotTracked,
    /// Backward without an explicit gradient requires a rank-zero output.
    NonScalarBackward { shape: Vec<usize> },
    /// A supplied gradient must have the same shape as the output.
    GradientShape {
        output: Vec<usize>,
        gradient: Vec<usize>,
    },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeOverflow { shape } => write!(f, "tensor shape {shape:?} is too large"),
            Self::DataLength { expected, actual } => {
                write!(f, "expected {expected} elements, got {actual}")
            }
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "expected shape {expected:?}, got {actual:?}")
            }
            Self::ParameterDimensions { name, rank, shape } => {
                write!(
                    f,
                    "{name} must have rank {rank} with nonzero dimensions, got shape {shape:?}"
                )
            }
            Self::FeatureShape { features, shape } => {
                write!(
                    f,
                    "expected last dimension of size {features}, got shape {shape:?}"
                )
            }
            Self::InvalidEpsilon => f.write_str("epsilon must be finite and positive"),
            Self::Rank { expected, actual } => write!(f, "expected rank {expected}, got {actual}"),
            Self::HeadCount { features, heads } => write!(
                f,
                "feature width {features} must be a nonzero multiple of head count {heads}"
            ),
            Self::InvalidGptConfig { message } => write!(f, "invalid GPT configuration: {message}"),
            Self::IncompatibleGptCache => f.write_str("cache dimensions do not match this GPT"),
            Self::ContextLength { length, max } => {
                write!(f, "sequence length {length} exceeds context length {max}")
            }
            Self::EmptyPrompt => f.write_str("generation requires at least one prompt token"),
            Self::NonFiniteLogit { token } => write!(f, "logit for token {token} is not finite"),
            Self::InvalidTemperature => {
                f.write_str("sampling temperature must be finite and positive")
            }
            Self::InvalidTopK { top_k, vocab_size } => {
                write!(f, "top-k {top_k} is outside 1..={vocab_size}")
            }
            Self::InvalidIndex { index, shape } => {
                write!(f, "index {index:?} is invalid for shape {shape:?}")
            }
            Self::GatherShape { shape } => {
                write!(f, "gathering rows requires a matrix, got shape {shape:?}")
            }
            Self::GatherIndex { index, rows } => {
                write!(f, "row index {index} is out of bounds for {rows} rows")
            }
            Self::ReshapeSize { from, to } => {
                write!(
                    f,
                    "cannot reshape {from:?} to {to:?}: element counts differ"
                )
            }
            Self::NonContiguous => f.write_str("reshape requires a contiguous tensor"),
            Self::InvalidAxis { axis, rank } => {
                write!(f, "axis {axis} is out of bounds for rank {rank}")
            }
            Self::BroadcastShape { left, right } => {
                write!(f, "cannot broadcast shapes {left:?} and {right:?}")
            }
            Self::MatmulShape { left, right } => {
                write!(
                    f,
                    "cannot multiply matrices with shapes {left:?} and {right:?}"
                )
            }
            Self::BatchedMatmulShape { left, right } => write!(
                f,
                "cannot multiply batches of matrices with shapes {left:?} and {right:?}"
            ),
            Self::CausalMaskShape { shape } => {
                write!(
                    f,
                    "expected query and key axes for causal mask, got shape {shape:?}"
                )
            }
            Self::EmptyReduction => f.write_str("reduction requires at least one element"),
            Self::ClassShape { shape } => {
                write!(
                    f,
                    "expected a nonempty class dimension, got shape {shape:?}"
                )
            }
            Self::TargetCount { expected, actual } => {
                write!(f, "expected {expected} class targets, got {actual}")
            }
            Self::TargetIndex {
                row,
                target,
                classes,
            } => write!(f, "target {target} in row {row} is outside 0..{classes}"),
            Self::GradNotTracked => f.write_str("tensor does not track gradients"),
            Self::NonScalarBackward { shape } => {
                write!(f, "backward requires a scalar output, got shape {shape:?}")
            }
            Self::GradientShape { output, gradient } => {
                write!(
                    f,
                    "gradient shape {gradient:?} does not match output {output:?}"
                )
            }
        }
    }
}

impl Error for TensorError {}

impl Tensor {
    /// Takes ownership of a buffer in row-major order.
    pub fn from_vec(shape: &[usize], data: Vec<f32>) -> Result<Self, TensorError> {
        let (strides, len) = dense_layout(shape)?;
        if data.len() != len {
            return Err(TensorError::DataLength {
                expected: len,
                actual: data.len(),
            });
        }
        Ok(Self::from_dense_parts(shape, strides, data))
    }

    pub(crate) fn from_fn(
        shape: &[usize],
        mut element: impl FnMut() -> f32,
    ) -> Result<Self, TensorError> {
        let (strides, len) = dense_layout(shape)?;
        let data = (0..len).map(|_| element()).collect();
        Ok(Self::from_dense_parts(shape, strides, data))
    }

    /// Creates a rank-zero tensor containing `value`.
    pub fn scalar(value: f32) -> Self {
        Self::from_dense_parts(&[], vec![], vec![value])
    }

    /// Creates a row-major tensor filled with `value`.
    pub fn full(shape: &[usize], value: f32) -> Result<Self, TensorError> {
        let (strides, len) = dense_layout(shape)?;
        Ok(Self::from_dense_parts(shape, strides, vec![value; len]))
    }

    /// Creates a row-major tensor filled with zeros.
    pub fn zeros(shape: &[usize]) -> Result<Self, TensorError> {
        Self::full(shape, 0.0)
    }

    /// Creates a row-major tensor filled with ones.
    pub fn ones(shape: &[usize]) -> Result<Self, TensorError> {
        Self::full(shape, 1.0)
    }

    fn from_dense_parts(shape: &[usize], strides: Vec<usize>, data: Vec<f32>) -> Self {
        Self {
            data: Arc::new(data),
            shape: shape.to_vec(),
            strides,
            node: None,
        }
    }

    /// Returns the size of each dimension in axis order.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the stride of each dimension in elements. Empty tensors have zero strides.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Returns the number of dimensions.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Returns the number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns whether the tensor has zero elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Reads one element using one zero-based coordinate per axis.
    pub fn get(&self, index: &[usize]) -> Result<f32, TensorError> {
        let invalid_index = || TensorError::InvalidIndex {
            index: index.to_vec(),
            shape: self.shape.clone(),
        };
        if index.len() != self.rank() {
            return Err(invalid_index());
        }

        let mut offset = 0;
        for ((&coordinate, &size), &stride) in index.iter().zip(&self.shape).zip(&self.strides) {
            if coordinate >= size {
                return Err(invalid_index());
            }
            offset += coordinate * stride;
        }
        Ok(self.data[offset])
    }

    /// Copies the values in logical row-major order.
    pub fn to_vec(&self) -> Vec<f32> {
        self.values().collect()
    }

    /// Returns whether the storage follows logical row-major order.
    pub fn is_contiguous(&self) -> bool {
        if self.is_empty() {
            return true;
        }
        let mut expected_stride = 1;
        for (&size, &stride) in self.shape.iter().zip(&self.strides).rev() {
            if size > 1 && stride != expected_stride {
                return false;
            }
            expected_stride *= size;
        }
        true
    }

    /// Borrows the values as a slice when they are stored in row-major order.
    pub fn as_slice(&self) -> Option<&[f32]> {
        self.is_contiguous().then_some(self.data.as_slice())
    }

    /// Returns a contiguous tensor with the same logical values and shape.
    /// Shares storage if the input is already contiguous.
    pub fn contiguous(&self) -> Self {
        if self.is_contiguous() {
            return self.clone();
        }
        Self::from_vec(&self.shape, self.to_vec())
            .expect("copying a tensor preserves its valid shape")
            .record([self], |_| move |_, gradient| Ok(gradient.clone()))
    }

    /// Creates a contiguous view with a different shape and the same element count.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self, TensorError> {
        let (strides, len) = dense_layout(shape)?;
        if len != self.len() {
            return Err(TensorError::ReshapeSize {
                from: self.shape.clone(),
                to: shape.to_vec(),
            });
        }
        if !self.is_contiguous() {
            return Err(TensorError::NonContiguous);
        }
        Ok(Self {
            data: Arc::clone(&self.data),
            shape: shape.to_vec(),
            strides,
            node: None,
        }
        .record([self], |_| {
            let shape = self.shape.clone();
            move |_, gradient| {
                if gradient.is_contiguous() {
                    gradient.reshape(&shape)
                } else {
                    Self::from_vec(&shape, gradient.to_vec())
                }
            }
        }))
    }

    /// Creates a view with two axes swapped by exchanging their sizes and strides.
    pub fn transpose(&self, first_axis: usize, second_axis: usize) -> Result<Self, TensorError> {
        self.axis_size(first_axis)?;
        self.axis_size(second_axis)?;
        let mut view = self.detach();
        view.shape.swap(first_axis, second_axis);
        view.strides.swap(first_axis, second_axis);
        Ok(view.record([self], |_| {
            move |_, gradient| gradient.transpose(first_axis, second_axis)
        }))
    }

    fn axis_size(&self, axis: usize) -> Result<usize, TensorError> {
        self.shape
            .get(axis)
            .copied()
            .ok_or(TensorError::InvalidAxis {
                axis,
                rank: self.rank(),
            })
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = f32> + '_ {
        let contiguous = self.is_contiguous();
        (0..self.len()).map(move |linear| {
            let offset = if contiguous {
                linear
            } else {
                strided_offset(&self.shape, &self.strides, linear)
            };
            self.data[offset]
        })
    }
}

// The caller supplies an in-bounds row-major index, so all dimensions are nonzero.
fn strided_offset(shape: &[usize], strides: &[usize], mut linear: usize) -> usize {
    let mut offset = 0;
    for (&size, &stride) in shape.iter().zip(strides).rev() {
        if linear == 0 {
            break;
        }
        offset += (linear % size) * stride;
        linear /= size;
    }
    offset
}

fn dense_layout(shape: &[usize]) -> Result<(Vec<usize>, usize), TensorError> {
    let mut strides = vec![0; shape.len()];
    if shape.contains(&0) {
        return Ok((strides, 0));
    }

    let overflow = || TensorError::ShapeOverflow {
        shape: shape.to_vec(),
    };
    let mut len = 1usize;
    for (stride, &size) in strides.iter_mut().zip(shape).rev() {
        *stride = len;
        len = len.checked_mul(size).ok_or_else(overflow)?;
    }
    if len > isize::MAX as usize / size_of::<f32>() {
        return Err(overflow());
    }
    Ok((strides, len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_dense_shape_and_strides() {
        let tensor = Tensor::from_vec(&[2, 3, 4], vec![0.0; 24]).unwrap();
        assert_eq!(tensor.shape(), &[2, 3, 4]);
        assert_eq!(tensor.strides(), &[12, 4, 1]);
        assert_eq!(tensor.rank(), 3);
        assert_eq!(tensor.len(), 24);
    }

    #[test]
    fn distinguishes_scalar_and_empty_shapes() {
        let scalar = Tensor::from_vec(&[], vec![3.0]).unwrap();
        assert_eq!(scalar.rank(), 0);
        assert_eq!(scalar.len(), 1);
        let empty = Tensor::from_vec(&[0, usize::MAX, usize::MAX], vec![]).unwrap();
        assert_eq!(empty.strides(), &[0, 0, 0]);
        assert!(empty.is_empty());
    }

    #[test]
    fn creates_filled_tensors() {
        assert_eq!(Tensor::scalar(-2.0).data.as_slice(), &[-2.0]);
        assert_eq!(Tensor::full(&[4], 0.5).unwrap().data.as_slice(), &[0.5; 4]);
        assert_eq!(Tensor::zeros(&[2, 4]).unwrap().data.as_slice(), &[0.0; 8]);
        assert_eq!(Tensor::ones(&[2, 4]).unwrap().data.as_slice(), &[1.0; 8]);
        assert!(Tensor::ones(&[4, 0]).unwrap().is_empty());
        assert!(matches!(
            Tensor::zeros(&[usize::MAX]),
            Err(TensorError::ShapeOverflow { .. })
        ));
    }

    #[test]
    fn reads_dense_offsets_in_axis_order() {
        let values: Vec<_> = (0..24).map(|value| value as f32).collect();
        let tensor = Tensor::from_vec(&[2, 3, 4], values.clone()).unwrap();
        assert_eq!(tensor.get(&[1, 2, 0]).unwrap(), 20.0);
        assert_eq!(tensor.to_vec(), values);
        assert_eq!(Tensor::scalar(7.0).get(&[]).unwrap(), 7.0);
    }

    #[test]
    fn reshapes_without_copying_values() {
        let tensor = Tensor::from_vec(&[2, 3], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let view = tensor.reshape(&[3, 1, 2]).unwrap();
        assert_eq!(view.shape(), &[3, 1, 2]);
        assert_eq!(view.strides(), &[2, 2, 1]);
        assert_eq!(view.get(&[2, 0, 1]).unwrap(), 5.0);
        assert_eq!(view.as_slice(), tensor.as_slice());
        assert!(Arc::ptr_eq(&view.data, &tensor.data));
    }

    #[test]
    fn reshapes_scalars_and_empty_tensors_and_checks_element_count() {
        let scalar = Tensor::scalar(3.0);
        assert_eq!(scalar.reshape(&[1, 1]).unwrap().get(&[0, 0]).unwrap(), 3.0);
        assert_eq!(scalar.reshape(&[]).unwrap().get(&[]).unwrap(), 3.0);
        assert!(
            Tensor::zeros(&[2, 0])
                .unwrap()
                .reshape(&[0])
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            scalar.reshape(&[2]).unwrap_err(),
            TensorError::ReshapeSize {
                from: vec![],
                to: vec![2]
            }
        );
    }

    #[test]
    fn reshape_backward_reads_a_strided_seed_in_logical_order() {
        let input = Tensor::zeros(&[6]).unwrap().with_grad();
        let output = input.reshape(&[3, 2]).unwrap();
        let seed = Tensor::from_vec(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        output.backward_with(&seed).unwrap();
        assert_eq!(input.grad().unwrap().shape(), &[6]);
        assert_eq!(
            input.grad().unwrap().to_vec(),
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
    }

    #[test]
    fn checks_composed_scalar_views_with_finite_differences() {
        gradcheck(
            &[Tensor::scalar(1.5)],
            |x| x[0].reshape(&[1, 1, 1])?.transpose(0, 2)?.reshape(&[]),
            GradCheckOptions::default(),
        )
        .unwrap();
    }

    #[test]
    fn transpose_swaps_sizes_and_strides_without_copying() {
        let tensor = Tensor::from_vec(&[2, 3], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let view = tensor.transpose(0, 1).unwrap();
        assert_eq!(view.shape(), &[3, 2]);
        assert_eq!(view.strides(), &[1, 3]);
        assert_eq!(view.get(&[1, 1]).unwrap(), 4.0);
        assert_eq!(view.to_vec(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        assert!(Arc::ptr_eq(&view.data, &tensor.data));
        assert_eq!(view.as_slice(), None);
        assert_eq!(view.reshape(&[6]).unwrap_err(), TensorError::NonContiguous);
        assert_eq!(view.transpose(0, 1).unwrap().as_slice(), tensor.as_slice());
    }

    #[test]
    fn contiguous_copies_a_transpose_and_preserves_its_gradient() {
        let input = Tensor::zeros(&[2, 3]).unwrap().with_grad();
        let view = input.transpose(0, 1).unwrap();
        let output = view.contiguous();
        assert_eq!(output.shape(), &[3, 2]);
        assert_eq!(output.strides(), &[2, 1]);
        assert!(!Arc::ptr_eq(&view.data, &output.data));
        assert!(Arc::ptr_eq(&output.data, &output.contiguous().data));
        let seed = Tensor::from_vec(&[3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        output.backward_with(&seed).unwrap();
        assert_eq!(view.grad().unwrap().to_vec(), seed.to_vec());
        assert_eq!(
            input.grad().unwrap().to_vec(),
            [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
        );
        assert_eq!(
            seed.transpose(0, 1).unwrap().contiguous().to_vec(),
            [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
        );
    }

    #[test]
    fn transposes_arbitrary_axes_and_checks_bounds() {
        let tensor = Tensor::from_vec(&[2, 3, 4], (0..24).map(|n| n as f32).collect()).unwrap();
        let view = tensor.transpose(0, 2).unwrap();
        assert_eq!(view.shape(), &[4, 3, 2]);
        assert_eq!(view.get(&[3, 0, 1]).unwrap(), 15.0);
        assert_eq!(view.transpose(1, 1).unwrap().strides(), view.strides());
        assert_eq!(
            tensor.transpose(0, 3).unwrap_err(),
            TensorError::InvalidAxis { axis: 3, rank: 3 }
        );
    }

    #[test]
    fn transposing_empty_or_singleton_axes_can_preserve_contiguity() {
        let tensor = Tensor::from_vec(&[1, 3], vec![1.0, 2.0, 3.0]).unwrap();
        let view = tensor.transpose(0, 1).unwrap();
        assert_eq!(view.as_slice().unwrap(), &[1.0, 2.0, 3.0]);
        assert_eq!(view.reshape(&[3]).unwrap().to_vec(), [1.0, 2.0, 3.0]);
        let empty = Tensor::zeros(&[0, 3]).unwrap().transpose(0, 1).unwrap();
        assert_eq!(empty.shape(), &[3, 0]);
        assert_eq!(empty.as_slice(), Some(&[][..]));
    }

    #[test]
    fn rejects_wrong_rank_and_out_of_bounds_indices() {
        let tensor = Tensor::zeros(&[2, 3]).unwrap();
        for index in [&[0][..], &[0, 1, 0], &[2, 0], &[0, 3]] {
            assert_eq!(
                tensor.get(index).unwrap_err(),
                TensorError::InvalidIndex {
                    index: index.to_vec(),
                    shape: vec![2, 3]
                }
            );
        }
        let empty = Tensor::zeros(&[2, 0]).unwrap();
        assert!(empty.get(&[0, 0]).is_err());
        assert!(empty.to_vec().is_empty());
    }

    #[test]
    fn rejects_mismatched_lengths_and_overflowing_shapes() {
        assert_eq!(
            Tensor::from_vec(&[2, 2], vec![0.0; 3]).unwrap_err(),
            TensorError::DataLength {
                expected: 4,
                actual: 3
            }
        );
        for shape in [&[usize::MAX, 2][..], &[isize::MAX as usize]] {
            assert_eq!(
                Tensor::from_vec(shape, vec![]).unwrap_err(),
                TensorError::ShapeOverflow {
                    shape: shape.to_vec()
                }
            );
        }
    }
}

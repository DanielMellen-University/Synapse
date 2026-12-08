use std::{error::Error, fmt, mem::size_of, sync::Arc};

/// An immutable `f32` tensor with shared storage and a strided layout.
///
/// Dimensions follow row-major order in newly created tensors. A rank-zero
/// tensor is a scalar. A tensor with any zero-length dimension is empty.
#[derive(Clone, Debug)]
pub struct Tensor {
    data: Arc<Vec<f32>>,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

/// A shape, layout, or index error from a tensor operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorError {
    /// The shape exceeds the capacity of a single `f32` allocation.
    ShapeOverflow { shape: Vec<usize> },
    /// The input buffer length differs from the shape's element count.
    DataLength { expected: usize, actual: usize },
    /// An index has the wrong rank or a component is out of bounds.
    InvalidIndex {
        index: Vec<usize>,
        shape: Vec<usize>,
    },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeOverflow { shape } => write!(f, "tensor shape {shape:?} is too large"),
            Self::DataLength { expected, actual } => {
                write!(f, "expected {expected} elements, got {actual}")
            }
            Self::InvalidIndex { index, shape } => {
                write!(f, "index {index:?} is invalid for shape {shape:?}")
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

    fn values(&self) -> impl Iterator<Item = f32> + '_ {
        (0..self.len()).map(|linear| self.data[strided_offset(&self.shape, &self.strides, linear)])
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

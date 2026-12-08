use super::{Tensor, TensorError, dense_layout, strided_offset};

enum Reduction {
    Sum,
    Mean,
    Max,
}

impl Tensor {
    /// Sums all elements in logical order. The sum of an empty tensor is zero.
    pub fn sum(&self) -> f32 {
        sum_values(self.values())
    }

    /// Sums all elements into a rank-zero tensor, preserving gradient tracking.
    pub fn sum_tensor(&self) -> Self {
        self.record_linear_reduction(Self::scalar(self.sum()), None, 1.0)
    }

    /// Returns the arithmetic mean, or an error if the tensor is empty.
    pub fn mean(&self) -> Result<f32, TensorError> {
        if self.is_empty() {
            return Err(TensorError::EmptyReduction);
        }
        Ok(self.sum() / self.len() as f32)
    }

    /// Averages all elements into a rank-zero tensor, preserving gradient tracking.
    /// Returns an error if the tensor is empty.
    pub fn mean_tensor(&self) -> Result<Self, TensorError> {
        let output = Self::scalar(self.mean()?);
        Ok(self.record_linear_reduction(output, None, 1.0 / self.len() as f32))
    }

    /// Returns the largest element or NaN if any element is NaN.
    /// Returns an error if the tensor is empty.
    pub fn max(&self) -> Result<f32, TensorError> {
        self.values()
            .reduce(max_propagating_nan)
            .ok_or(TensorError::EmptyReduction)
    }

    /// Returns the maximum as a rank-zero tensor, preserving gradient tracking.
    /// Backward splits ties evenly and returns NaN gradients if the maximum is NaN.
    pub fn max_tensor(&self) -> Result<Self, TensorError> {
        Ok(self.record_max(Self::scalar(self.max()?), None))
    }

    /// Sums along an axis and removes it from the result's shape.
    /// A zero-length axis produces zeros.
    pub fn sum_axis(&self, axis: usize) -> Result<Self, TensorError> {
        let output = self.reduce_axis(axis, Reduction::Sum)?;
        Ok(self.record_linear_reduction(output, Some(axis), 1.0))
    }

    /// Averages along an axis and removes it from the result's shape.
    /// Returns an error for a zero-length axis.
    pub fn mean_axis(&self, axis: usize) -> Result<Self, TensorError> {
        let output = self.reduce_axis(axis, Reduction::Mean)?;
        Ok(self.record_linear_reduction(output, Some(axis), 1.0 / self.shape[axis] as f32))
    }

    /// Takes the maximum along an axis and removes it from the result's shape.
    /// Propagates NaN within each reduction and returns an error for a zero-length axis.
    /// Backward splits ties evenly and returns NaN gradients in each NaN slice.
    pub fn max_axis(&self, axis: usize) -> Result<Self, TensorError> {
        let output = self.reduce_axis(axis, Reduction::Max)?;
        Ok(self.record_max(output, Some(axis)))
    }

    fn record_linear_reduction(&self, output: Self, axis: Option<usize>, scale: f32) -> Self {
        output.record([self], |_| {
            let shape = self.shape.clone();
            move |_, gradient| {
                let Some(axis) = axis else {
                    return Self::full(&shape, gradient.data[0] * scale);
                };
                let mut source_strides = gradient.strides.clone();
                source_strides.insert(axis, 0);
                let (strides, len) = dense_layout(&shape)?;
                let data = (0..len)
                    .map(|index| {
                        gradient.data[strided_offset(&shape, &source_strides, index)] * scale
                    })
                    .collect();
                Ok(Self::from_dense_parts(&shape, strides, data))
            }
        })
    }

    fn record_max(&self, output: Self, axis: Option<usize>) -> Self {
        output.record([self], |maximum| {
            let input = self.detach();
            let maximum = maximum.detach();
            move |_, gradient| max_gradient(&input, &maximum, gradient, axis)
        })
    }

    fn reduce_axis(&self, axis: usize, reduction: Reduction) -> Result<Self, TensorError> {
        let width = self.axis_size(axis)?;
        if width == 0 && !matches!(reduction, Reduction::Sum) {
            return Err(TensorError::EmptyReduction);
        }
        let mut shape = self.shape.clone();
        shape.remove(axis);
        let mut source_strides = self.strides.clone();
        let axis_stride = source_strides.remove(axis);
        let (strides, len) = dense_layout(&shape)?;
        let data = (0..len)
            .map(|linear| {
                let base = strided_offset(&shape, &source_strides, linear);
                let values = (0..width).map(|i| self.data[base + i * axis_stride]);
                match reduction {
                    Reduction::Sum => sum_values(values),
                    Reduction::Mean => sum_values(values) / width as f32,
                    Reduction::Max => values
                        .reduce(max_propagating_nan)
                        .expect("the reduced axis has at least one element"),
                }
            })
            .collect();
        Ok(Self::from_dense_parts(&shape, strides, data))
    }
}

fn max_gradient(
    input: &Tensor,
    maximum: &Tensor,
    gradient: &Tensor,
    axis: Option<usize>,
) -> Result<Tensor, TensorError> {
    let mut maximum_strides = maximum.strides.clone();
    if let Some(axis) = axis {
        maximum_strides.insert(axis, 0);
    }
    let output_index =
        |index| axis.map_or(0, |_| strided_offset(&input.shape, &maximum_strides, index));

    let mut counts = vec![0usize; maximum.len()];
    for (index, value) in input.values().enumerate() {
        let reduced = output_index(index);
        if value == maximum.data[reduced] {
            counts[reduced] += 1;
        }
    }

    let shares: Vec<_> = gradient
        .values()
        .zip(counts)
        .map(|(gradient, count)| {
            if count == 0 {
                f32::NAN
            } else {
                gradient / count as f32
            }
        })
        .collect();
    let data = input
        .values()
        .enumerate()
        .map(|(index, value)| {
            let reduced = output_index(index);
            let winner = maximum.data[reduced];
            if winner.is_nan() || value == winner {
                shares[reduced]
            } else {
                0.0
            }
        })
        .collect();
    Tensor::from_vec(&input.shape, data)
}

fn sum_values(values: impl Iterator<Item = f32>) -> f32 {
    values.fold(0.0, |total, value| total + value)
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
    use crate::{GradCheckOptions, gradcheck};

    #[test]
    fn checks_sum_reductions_with_finite_differences() {
        let input = [
            Tensor::from_vec(&[2, 3, 2], (0..12).map(|n| n as f32 / 32.0).collect())
                .unwrap()
                .transpose(0, 1)
                .unwrap(),
        ];
        gradcheck(
            &input,
            |x| Ok(x[0].sum_tensor()),
            GradCheckOptions::default(),
        )
        .unwrap();
        for axis in 0..3 {
            gradcheck(
                &input,
                |x| Ok(x[0].sum_axis(axis)?.exp().sum_tensor()),
                GradCheckOptions::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn checks_mean_reductions_with_finite_differences() {
        let input = [
            Tensor::from_vec(&[2, 3, 2], (0..12).map(|n| n as f32 / 8.0).collect())
                .unwrap()
                .transpose(0, 2)
                .unwrap(),
        ];
        gradcheck(&input, |x| x[0].mean_tensor(), GradCheckOptions::default()).unwrap();
        for axis in 0..3 {
            gradcheck(
                &input,
                |x| Ok(x[0].mean_axis(axis)?.exp().sum_tensor()),
                GradCheckOptions::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn mean_backward_reads_an_axis_seed_in_logical_order() {
        let input = Tensor::zeros(&[2, 3, 2]).unwrap().with_grad();
        let seed = Tensor::from_vec(&[2, 2], vec![3.0, 6.0, 9.0, 12.0])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        input.mean_axis(1).unwrap().backward_with(&seed).unwrap();
        assert_eq!(
            input.grad().unwrap().to_vec(),
            [1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 2.0, 4.0, 2.0, 4.0, 2.0, 4.0]
        );
    }

    #[test]
    fn checks_max_reductions_at_unique_maxima_with_finite_differences() {
        let input = [
            Tensor::from_vec(&[2, 3, 2], (0..12).rev().map(|n| n as f32 / 8.0).collect())
                .unwrap()
                .transpose(0, 2)
                .unwrap(),
        ];
        gradcheck(&input, |x| x[0].max_tensor(), GradCheckOptions::default()).unwrap();
        for axis in 0..3 {
            gradcheck(
                &input,
                |x| Ok(x[0].max_axis(axis)?.exp().sum_tensor()),
                GradCheckOptions::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn max_backward_splits_ties_in_each_reduced_slice() {
        let input = Tensor::from_vec(&[2, 3], vec![4.0, 1.0, 4.0, 2.0, 3.0, 3.0])
            .unwrap()
            .with_grad();
        let seed = Tensor::from_vec(&[2], vec![2.0, 6.0]).unwrap();
        input.max_axis(1).unwrap().backward_with(&seed).unwrap();
        assert_eq!(
            input.grad().unwrap().to_vec(),
            [1.0, 0.0, 1.0, 0.0, 3.0, 3.0]
        );
        input.zero_grad();
        input.max_tensor().unwrap().backward().unwrap();
        assert_eq!(
            input.grad().unwrap().to_vec(),
            [0.5, 0.0, 0.5, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn max_backward_propagates_nan_within_the_affected_slice() {
        let input = Tensor::from_vec(&[2, 2], vec![f32::NAN, 1.0, 3.0, 2.0])
            .unwrap()
            .with_grad();
        input.max_axis(1).unwrap().sum_tensor().backward().unwrap();
        let gradient = input.grad().unwrap().to_vec();
        assert!(gradient[..2].iter().all(|value| value.is_nan()));
        assert_eq!(gradient[2..], [1.0, 0.0]);
    }

    #[test]
    fn max_backward_splits_infinite_ties_with_a_strided_seed() {
        let input = Tensor::from_vec(
            &[2, 2, 2],
            vec![
                f32::INFINITY,
                1.0,
                f32::INFINITY,
                2.0,
                3.0,
                f32::NEG_INFINITY,
                4.0,
                f32::NEG_INFINITY,
            ],
        )
        .unwrap()
        .with_grad();
        let seed = Tensor::from_vec(&[2, 2], vec![2.0, 6.0, 4.0, 8.0])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        input.max_axis(1).unwrap().backward_with(&seed).unwrap();
        assert_eq!(
            input.grad().unwrap().to_vec(),
            [1.0, 0.0, 1.0, 4.0, 0.0, 4.0, 6.0, 4.0]
        );
    }

    #[test]
    fn axis_mean_and_max_backward_preserve_empty_unreduced_dimensions() {
        let empty = Tensor::zeros(&[2, 0, 3]).unwrap().with_grad();
        empty
            .mean_axis(2)
            .unwrap()
            .max_axis(0)
            .unwrap()
            .sum_tensor()
            .backward()
            .unwrap();
        let gradient = empty.grad().unwrap();
        assert_eq!(gradient.shape(), &[2, 0, 3]);
        assert!(gradient.is_empty());
    }

    #[test]
    fn sum_backward_preserves_empty_input_shapes() {
        let empty = Tensor::zeros(&[2, 0, 3]).unwrap().with_grad();
        empty.sum_axis(1).unwrap().sum_tensor().backward().unwrap();
        assert_eq!(empty.grad().unwrap().shape(), &[2, 0, 3]);
        empty.zero_grad();
        empty.sum_tensor().backward().unwrap();
        assert_eq!(empty.grad().unwrap().shape(), &[2, 0, 3]);
    }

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

    #[test]
    fn reduces_noncontiguous_axes_to_dense_outputs() {
        let tensor = Tensor::from_vec(&[2, 3, 2], (0..12).map(|n| n as f32).collect()).unwrap();
        let view = tensor.transpose(0, 2).unwrap();
        let sums = view.sum_axis(1).unwrap();
        assert_eq!(sums.shape(), &[2, 2]);
        assert_eq!(sums.to_vec(), [6.0, 24.0, 9.0, 27.0]);
        assert_eq!(
            view.mean_axis(0).unwrap().to_vec(),
            [0.5, 6.5, 2.5, 8.5, 4.5, 10.5]
        );
        assert_eq!(
            view.max_axis(2).unwrap().to_vec(),
            [6.0, 8.0, 10.0, 7.0, 9.0, 11.0]
        );
        assert!(sums.is_contiguous());
    }

    #[test]
    fn reduces_a_vector_to_a_scalar_and_checks_the_axis() {
        let vector = Tensor::from_vec(&[3], vec![1.0, 2.0, 6.0]).unwrap();
        let mean = vector.mean_axis(0).unwrap();
        assert_eq!(mean.rank(), 0);
        assert_eq!(mean.get(&[]).unwrap(), 3.0);
        assert_eq!(
            mean.sum_axis(0).unwrap_err(),
            TensorError::InvalidAxis { axis: 0, rank: 0 }
        );
    }

    #[test]
    fn applies_empty_axis_identities_and_validates_output_shape() {
        let tensor = Tensor::zeros(&[2, 0, 3]).unwrap();
        let sums = tensor.sum_axis(1).unwrap();
        assert_eq!(sums.shape(), &[2, 3]);
        assert_eq!(sums.to_vec(), [0.0; 6]);
        assert_eq!(
            tensor.mean_axis(1).unwrap_err(),
            TensorError::EmptyReduction
        );
        assert_eq!(tensor.max_axis(1).unwrap_err(), TensorError::EmptyReduction);
        assert_eq!(tensor.mean_axis(0).unwrap().shape(), &[0, 3]);
        assert_eq!(tensor.max_axis(2).unwrap().shape(), &[2, 0]);
        let too_wide = Tensor::zeros(&[0, usize::MAX]).unwrap();
        assert!(matches!(
            too_wide.sum_axis(0),
            Err(TensorError::ShapeOverflow { .. })
        ));
    }

    #[test]
    fn max_axis_propagates_nan_only_in_the_affected_output() {
        let tensor = Tensor::from_vec(&[2, 2], vec![f32::NAN, 2.0, f32::INFINITY, 3.0]).unwrap();
        let values = tensor.max_axis(0).unwrap().to_vec();
        assert!(values[0].is_nan());
        assert_eq!(values[1], 3.0);
    }
}

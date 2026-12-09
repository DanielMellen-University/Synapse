use super::{Tensor, TensorError, dense_layout, strided_offset};

impl Tensor {
    /// Computes probabilities that sum to one along an axis.
    /// Returns an error if the axis has length zero.
    pub fn softmax(&self, axis: usize) -> Result<Self, TensorError> {
        Ok(self.log_softmax(axis)?.exp())
    }

    /// Computes log probabilities along an axis using shifted logits.
    /// Returns an error if the axis has length zero.
    pub fn log_softmax(&self, axis: usize) -> Result<Self, TensorError> {
        let width = self.axis_size(axis)?;
        if width == 0 {
            return Err(TensorError::EmptyReduction);
        }
        let (strides, len) = dense_layout(&self.shape)?;
        let mut data = vec![0.0; len];
        if len != 0 {
            let inner = strides[axis];
            let contiguous = self.is_contiguous();
            for slice in 0..len / width {
                let start = slice / inner * width * inner + slice % inner;
                let indices = (start..start + (width - 1) * inner + 1).step_by(inner);
                let source = if contiguous {
                    start
                } else {
                    strided_offset(&self.shape, &self.strides, start)
                };
                let values = (0..width).map(|index| self.data[source + index * self.strides[axis]]);
                let normalization = LogSoftmax::new(values.clone());
                for (index, value) in indices.zip(values) {
                    data[index] = normalization.apply(value) as f32;
                }
            }
        }

        Ok(
            Self::from_dense_parts(&self.shape, strides, data).record([self], |output| {
                let log_probabilities = output.detach();
                let mut reduced_shape = self.shape.clone();
                reduced_shape[axis] = 1;
                move |_, gradient| {
                    let total = gradient.sum_axis(axis)?.reshape(&reduced_shape)?;
                    gradient.subtract(&log_probabilities.exp().multiply(&total)?)
                }
            }),
        )
    }
}

pub(super) struct LogSoftmax {
    maximum: f64,
    log_sum: f64,
}

impl LogSoftmax {
    pub(super) fn new(values: impl Iterator<Item = f32> + Clone) -> Self {
        let maximum = f64::from(values.clone().fold(f32::NEG_INFINITY, f32::max));
        // Keep one unit term out of the sum to preserve small tails in ln(1 + sum).
        let mut seen_maximum = false;
        let tail: f64 = values
            .map(|value| {
                let shifted = f64::from(value) - maximum;
                if shifted == 0.0 && !seen_maximum {
                    seen_maximum = true;
                    0.0
                } else {
                    shifted.exp()
                }
            })
            .sum();
        Self {
            maximum,
            log_sum: tail.ln_1p(),
        }
    }

    pub(super) fn apply(&self, value: f32) -> f64 {
        (f64::from(value) - self.maximum) - self.log_sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GradCheckOptions, gradcheck};

    #[test]
    fn log_softmax_normalizes_logits_and_backpropagates() {
        let logits = Tensor::from_vec(&[2], vec![0.0, 3.0f32.ln()])
            .unwrap()
            .with_grad();
        let output = logits.log_softmax(0).unwrap();
        for (value, expected) in output.to_vec().into_iter().zip([0.25f32, 0.75]) {
            assert!((value - expected.ln()).abs() < 1e-6);
        }

        let seed = Tensor::from_vec(&[2], vec![2.0, 6.0]).unwrap();
        output.backward_with(&seed).unwrap();
        assert!(
            logits
                .grad()
                .unwrap()
                .to_vec()
                .iter()
                .all(|g| g.abs() < 1e-6)
        );
    }

    #[test]
    fn log_softmax_checks_gradients_along_each_axis_of_a_transpose() {
        let input = Tensor::from_vec(&[2, 3], vec![0.1, 0.2, 0.5, 0.8, -0.4, 0.3]).unwrap();
        let weights = Tensor::from_vec(&[3, 2], vec![0.2, 0.7, 0.3, -0.5, 0.9, -0.4]).unwrap();
        for axis in 0..2 {
            gradcheck(
                std::slice::from_ref(&input),
                |x| {
                    let output = x[0].transpose(0, 1)?.log_softmax(axis)?;
                    Ok(output.multiply(&weights)?.sum_tensor())
                },
                GradCheckOptions::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn log_softmax_preserves_empty_slices_and_checks_the_axis() {
        let input = Tensor::zeros(&[2, 0, 3]).unwrap().with_grad();
        let output = input.log_softmax(2).unwrap();
        assert_eq!(output.shape(), &[2, 0, 3]);
        output.sum_tensor().backward().unwrap();
        assert_eq!(input.grad().unwrap().shape(), &[2, 0, 3]);
        assert_eq!(
            input.log_softmax(1).unwrap_err(),
            TensorError::EmptyReduction
        );
        assert_eq!(
            input.log_softmax(3).unwrap_err(),
            TensorError::InvalidAxis { axis: 3, rank: 3 }
        );
    }

    #[test]
    fn softmax_normalizes_large_logits_on_each_axis() {
        let input = Tensor::from_vec(&[2, 2], vec![1000.0, 1001.0, -1001.0, -1000.0]).unwrap();
        assert_eq!(input.softmax(0).unwrap().to_vec(), [1.0, 1.0, 0.0, 0.0]);
        let output = input.softmax(1).unwrap();
        for value in output.sum_axis(1).unwrap().to_vec() {
            assert!((value - 1.0).abs() < 1e-6);
        }
        assert!((output.get(&[1, 1]).unwrap() - 1.0 / (1.0 + (-1.0f32).exp())).abs() < 1e-6);
    }

    #[test]
    fn softmax_checks_backward_with_finite_differences() {
        let input = Tensor::from_vec(&[2, 2], vec![0.2, -0.4, 0.3, 0.8]).unwrap();
        let weights = Tensor::from_vec(&[2, 2], vec![0.9, -0.1, 0.3, 0.2]).unwrap();
        gradcheck(
            &[input],
            |x| Ok(x[0].softmax(0)?.multiply(&weights)?.sum_tensor()),
            GradCheckOptions::default(),
        )
        .unwrap();
    }
}

use super::{Tensor, TensorError, dense_layout, strided_offset};

impl Tensor {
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
            for slice in 0..len / width {
                let start = slice / inner * width * inner + slice % inner;
                let indices = (start..start + (width - 1) * inner + 1).step_by(inner);
                let values = indices.clone().map(|index| {
                    let offset = strided_offset(&self.shape, &self.strides, index);
                    self.data[offset]
                });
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
        let sum: f64 = values.map(|value| (f64::from(value) - maximum).exp()).sum();
        Self {
            maximum,
            log_sum: sum.ln(),
        }
    }

    pub(super) fn apply(&self, value: f32) -> f64 {
        (f64::from(value) - self.maximum) - self.log_sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}

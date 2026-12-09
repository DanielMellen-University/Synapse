use super::{Tensor, TensorError};

impl Tensor {
    /// Replaces scores for keys after each query with negative infinity.
    ///
    /// The trailing axes are queries and keys, both starting at position zero.
    /// Masked entries have zero gradient.
    pub fn causal_mask(&self) -> Result<Self, TensorError> {
        self.causal_mask_from(0)
    }

    pub(crate) fn causal_mask_from(&self, first_query: usize) -> Result<Self, TensorError> {
        let &[.., queries, keys] = self.shape() else {
            return Err(TensorError::CausalMaskShape {
                shape: self.shape.clone(),
            });
        };
        let allowed =
            move |linear| linear % keys <= first_query.saturating_add(linear / keys % queries);
        let data = self
            .values()
            .enumerate()
            .map(|(linear, value)| {
                if allowed(linear) {
                    value
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();
        Ok(Self::from_vec(&self.shape, data)?.record([self], |_| {
            move |_, gradient| {
                let data = gradient
                    .values()
                    .enumerate()
                    .map(|(linear, value)| if allowed(linear) { value } else { 0.0 })
                    .collect();
                Self::from_vec(gradient.shape(), data)
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GradCheckOptions, gradcheck};

    #[test]
    fn masks_future_keys_in_each_matrix_and_zeros_their_gradients() {
        let input = Tensor::from_vec(&[2, 2, 2], (1..=8).map(|n| n as f32).collect())
            .unwrap()
            .with_grad();
        let masked = input.transpose(1, 2).unwrap().causal_mask().unwrap();
        let excluded = f32::NEG_INFINITY;
        assert_eq!(
            masked.to_vec(),
            [1.0, excluded, 2.0, 4.0, 5.0, excluded, 6.0, 8.0]
        );
        masked
            .backward_with(&Tensor::ones(&[2, 2, 2]).unwrap())
            .unwrap();
        assert_eq!(
            input.grad().unwrap().to_vec(),
            [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]
        );
    }

    #[test]
    fn includes_cached_keys_before_the_first_query() {
        let input = Tensor::ones(&[2, 4]).unwrap().with_grad();
        let masked = input.causal_mask_from(2).unwrap();
        assert_eq!(
            masked.to_vec(),
            [1.0, 1.0, 1.0, f32::NEG_INFINITY, 1.0, 1.0, 1.0, 1.0]
        );
        masked.sum_tensor().backward().unwrap();
        assert_eq!(
            input.grad().unwrap().to_vec(),
            [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        );
    }

    #[test]
    fn checks_mask_then_softmax_with_finite_differences() {
        let input = Tensor::from_vec(&[2, 3], vec![0.4, 12.0, -3.0, 0.3, -0.5, 9.0]).unwrap();
        let weights = Tensor::from_vec(&[2, 3], vec![0.5, 0.2, -0.7, -0.3, 0.8, 0.1]).unwrap();
        gradcheck(
            &[input],
            |x| {
                Ok(x[0]
                    .causal_mask()?
                    .softmax(1)?
                    .multiply(&weights)?
                    .sum_tensor())
            },
            GradCheckOptions::default(),
        )
        .unwrap();
    }

    #[test]
    fn preserves_empty_matrices_and_rejects_rank_one() {
        let input = Tensor::zeros(&[2, 0, 3]).unwrap().with_grad();
        let masked = input.causal_mask().unwrap();
        assert_eq!(masked.shape(), input.shape());
        masked.sum_tensor().backward().unwrap();
        assert_eq!(input.grad().unwrap().shape(), input.shape());
        assert!(matches!(
            Tensor::ones(&[2]).unwrap().causal_mask(),
            Err(TensorError::CausalMaskShape { .. })
        ));
    }
}

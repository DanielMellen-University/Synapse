use super::{Tensor, TensorError};

impl Tensor {
    /// Splits `[batch, sequence, features]` into `[batch, heads, sequence, head_width]`.
    /// Each head receives consecutive features. The result may be strided.
    pub fn split_heads(&self, heads: usize) -> Result<Self, TensorError> {
        let &[batch, sequence, features] = self.shape() else {
            return Err(TensorError::Rank {
                expected: 3,
                actual: self.rank(),
            });
        };
        if features == 0 || heads == 0 || !features.is_multiple_of(heads) {
            return Err(TensorError::HeadCount { features, heads });
        }
        self.contiguous()
            .reshape(&[batch, sequence, heads, features / heads])?
            .transpose(1, 2)
    }

    /// Concatenates `[batch, heads, sequence, head_width]` into `[batch, sequence, features]`.
    pub fn merge_heads(&self) -> Result<Self, TensorError> {
        let &[batch, heads, sequence, head_width] = self.shape() else {
            return Err(TensorError::Rank {
                expected: 4,
                actual: self.rank(),
            });
        };
        let features = heads
            .checked_mul(head_width)
            .ok_or_else(|| TensorError::ShapeOverflow {
                shape: self.shape().to_vec(),
            })?;
        self.transpose(1, 2)?
            .contiguous()
            .reshape(&[batch, sequence, features])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GradCheckOptions, gradcheck};

    #[test]
    fn splits_features_by_head_and_restores_them_in_order() {
        let input =
            Tensor::from_vec(&[1, 2, 4], (1..=8).map(|value| value as f32).collect()).unwrap();
        let split = input.split_heads(2).unwrap();
        assert_eq!(split.shape(), &[1, 2, 2, 2]);
        assert_eq!(split.to_vec(), [1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0]);
        let merged = split.merge_heads().unwrap();
        assert_eq!(merged.shape(), input.shape());
        assert_eq!(merged.to_vec(), input.to_vec());
        assert!(matches!(
            input.split_heads(3),
            Err(TensorError::HeadCount { .. })
        ));
        assert!(matches!(
            input.split_heads(0),
            Err(TensorError::HeadCount { .. })
        ));
        assert!(matches!(input.merge_heads(), Err(TensorError::Rank { .. })));
    }

    #[test]
    fn checks_split_and_merge_gradients_independently() {
        let input =
            Tensor::from_vec(&[1, 2, 4], vec![0.4, -0.2, 0.3, 0.8, 0.1, -0.4, 0.5, 0.9]).unwrap();
        let weights = Tensor::from_vec(
            &[1, 2, 2, 2],
            vec![0.8, 0.3, -0.2, 0.9, -0.6, -0.1, 0.4, 0.7],
        )
        .unwrap();
        gradcheck(
            std::slice::from_ref(&input),
            |x| Ok(x[0].split_heads(2)?.multiply(&weights)?.sum_tensor()),
            GradCheckOptions::default(),
        )
        .unwrap();
        gradcheck(
            &[weights],
            |x| Ok(x[0].merge_heads()?.multiply(&input)?.sum_tensor()),
            GradCheckOptions::default(),
        )
        .unwrap();
    }
}

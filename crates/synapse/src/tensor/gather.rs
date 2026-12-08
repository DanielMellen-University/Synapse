use super::{Tensor, TensorError, dense_layout};

impl Tensor {
    /// Gathers matrix rows using row-major integer indices.
    /// The result has the index shape followed by the matrix's row width.
    /// Backward adds the gradient of every occurrence into its source row.
    pub fn gather_rows(
        &self,
        indices: &[usize],
        index_shape: &[usize],
    ) -> Result<Self, TensorError> {
        let &[rows, width] = self.shape() else {
            return Err(TensorError::GatherShape {
                shape: self.shape.clone(),
            });
        };
        let (_, expected) = dense_layout(index_shape)?;
        if indices.len() != expected {
            return Err(TensorError::DataLength {
                expected,
                actual: indices.len(),
            });
        }
        if let Some(&index) = indices.iter().find(|&&index| index >= rows) {
            return Err(TensorError::GatherIndex { index, rows });
        }

        let mut shape = index_shape.to_vec();
        shape.push(width);
        let (strides, len) = dense_layout(&shape)?;
        let mut data = Vec::with_capacity(len);
        for &row in indices {
            let base = row * self.strides[0];
            let stride = self.strides[1];
            if stride == 1 {
                data.extend_from_slice(&self.data[base..base + width]);
            } else {
                data.extend((0..width).map(|column| self.data[base + column * stride]));
            }
        }

        Ok(
            Self::from_dense_parts(&shape, strides, data).record([self], |_| {
                let indices = indices.to_vec();
                let input_len = self.len();
                move |_, gradient| {
                    let mut data = vec![0.0; input_len];
                    let offsets = indices
                        .iter()
                        .flat_map(|&row| row * width..(row + 1) * width);
                    for (offset, value) in offsets.zip(gradient.values()) {
                        data[offset] += value;
                    }
                    Self::from_vec(&[rows, width], data)
                }
            }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gathers_rows_and_adds_gradients_for_repeated_indices() {
        let input = Tensor::from_vec(&[3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap()
            .with_grad();
        let output = input.gather_rows(&[2, 0, 2, 2], &[2, 2]).unwrap();
        assert_eq!(output.shape(), &[2, 2, 2]);
        assert_eq!(output.to_vec(), [5.0, 6.0, 1.0, 2.0, 5.0, 6.0, 5.0, 6.0]);
        let seed =
            Tensor::from_vec(&[2, 2, 2], vec![1.0, 3.0, 5.0, 7.0, 2.0, -3.0, 4.0, 6.0]).unwrap();
        output.backward_with(&seed).unwrap();
        assert_eq!(
            input.grad().unwrap().to_vec(),
            [5.0, 7.0, 0.0, 0.0, 7.0, 6.0]
        );
    }

    #[test]
    fn gathers_from_a_strided_matrix_and_reads_a_strided_gradient() {
        let input = Tensor::from_vec(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap()
            .with_grad();
        let table = input.transpose(0, 1).unwrap();
        let output = table.gather_rows(&[2, 0, 2], &[3]).unwrap();
        assert_eq!(output.to_vec(), [3.0, 6.0, 1.0, 4.0, 3.0, 6.0]);
        let seed = Tensor::from_vec(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        output.backward_with(&seed).unwrap();
        assert_eq!(
            input.grad().unwrap().to_vec(),
            [2.0, 0.0, 4.0, 5.0, 0.0, 10.0]
        );
    }

    #[test]
    fn gathers_empty_shapes_and_validates_indices_and_their_shape() {
        let input = Tensor::ones(&[2, 3]).unwrap().with_grad();
        let empty = input.gather_rows(&[], &[2, 0]).unwrap();
        assert_eq!(empty.shape(), &[2, 0, 3]);
        empty.sum_tensor().backward().unwrap();
        assert_eq!(input.grad().unwrap().to_vec(), [0.0; 6]);
        assert_eq!(
            input.gather_rows(&[1], &[2]).unwrap_err(),
            TensorError::DataLength {
                expected: 2,
                actual: 1
            },
        );
        assert_eq!(
            input.gather_rows(&[2], &[]).unwrap_err(),
            TensorError::GatherIndex { index: 2, rows: 2 },
        );
        assert!(matches!(
            input.gather_rows(&[], &[usize::MAX, 2]),
            Err(TensorError::ShapeOverflow { .. })
        ));
        assert!(matches!(
            Tensor::scalar(0.0).gather_rows(&[0], &[]),
            Err(TensorError::GatherShape { .. })
        ));

        let zero_width = Tensor::zeros(&[2, 0]).unwrap().with_grad();
        let output = zero_width.gather_rows(&[1], &[]).unwrap();
        assert_eq!(output.shape(), &[0]);
        output.sum_tensor().backward().unwrap();
        assert_eq!(zero_width.grad().unwrap().shape(), &[2, 0]);
    }
}

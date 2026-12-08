use super::{Tensor, TensorError, dense_layout};

impl Tensor {
    /// Multiplies two rank-two tensors with a scalar dot product for each output.
    ///
    /// This reference implementation reads through tensor strides directly.
    pub fn matmul_reference(&self, right: &Self) -> Result<Self, TensorError> {
        let [rows, depth, columns] = self.matmul_dimensions(right)?;
        let shape = [rows, columns];
        let (strides, len) = dense_layout(&shape)?;
        let data = (0..len)
            .map(|linear| {
                let row = linear / columns;
                let column = linear % columns;
                let mut total = 0.0;
                for k in 0..depth {
                    let left = self.data[row * self.strides[0] + k * self.strides[1]];
                    let right = right.data[k * right.strides[0] + column * right.strides[1]];
                    total += left * right;
                }
                total
            })
            .collect();
        Ok(Self::from_dense_parts(&shape, strides, data))
    }

    fn matmul_dimensions(&self, right: &Self) -> Result<[usize; 3], TensorError> {
        match (self.shape.as_slice(), right.shape.as_slice()) {
            ([rows, depth], [right_depth, columns]) if depth == right_depth => {
                Ok([*rows, *depth, *columns])
            }
            _ => Err(TensorError::MatmulShape {
                left: self.shape.clone(),
                right: right.shape.clone(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_multiplies_rectangular_matrices() {
        let left = Tensor::from_vec(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let right = Tensor::from_vec(&[3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let product = left.matmul_reference(&right).unwrap();
        assert_eq!(product.shape(), &[2, 2]);
        assert_eq!(product.to_vec(), [58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn reference_reads_transposed_operands() {
        let left = Tensor::from_vec(&[3, 2], vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]).unwrap();
        let right = Tensor::from_vec(&[2, 3], vec![7.0, 9.0, 11.0, 8.0, 10.0, 12.0]).unwrap();
        let product = left
            .transpose(0, 1)
            .unwrap()
            .matmul_reference(&right.transpose(0, 1).unwrap())
            .unwrap();
        assert_eq!(product.to_vec(), [58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn reference_handles_empty_products_and_validates_shapes() {
        let left = Tensor::zeros(&[2, 0]).unwrap();
        let right = Tensor::zeros(&[0, 3]).unwrap();
        let product = left.matmul_reference(&right).unwrap();
        assert_eq!(product.shape(), &[2, 3]);
        assert_eq!(product.to_vec(), [0.0; 6]);
        let empty = Tensor::zeros(&[usize::MAX, 0]).unwrap();
        assert_eq!(
            empty
                .matmul_reference(&Tensor::zeros(&[0, 0]).unwrap())
                .unwrap()
                .shape(),
            &[usize::MAX, 0]
        );
        assert!(matches!(
            empty.matmul_reference(&right),
            Err(TensorError::ShapeOverflow { .. })
        ));
        assert!(matches!(
            left.matmul_reference(&left),
            Err(TensorError::MatmulShape { .. })
        ));
        assert!(matches!(
            left.matmul_reference(&Tensor::scalar(1.0)),
            Err(TensorError::MatmulShape { .. })
        ));
    }
}

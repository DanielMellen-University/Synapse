use super::{Tensor, TensorError, dense_layout};
use kernel::Kernel;
use rayon::prelude::*;
use std::borrow::Cow;

mod kernel;

const ROW_BLOCK: usize = 16;
const DEPTH_BLOCK: usize = 64;
const COLUMN_BLOCK: usize = 64;

impl Tensor {
    /// Multiplies two rank-two tensors in cache-sized blocks, parallel over output rows.
    /// Selects a supported SIMD kernel at runtime and otherwise uses scalar arithmetic.
    pub fn matmul(&self, right: &Self) -> Result<Self, TensorError> {
        let output = self.matmul_with_kernel(right, Kernel::detect())?;
        Ok(self.record_matmul(right, output))
    }

    fn matmul_with_kernel(&self, right: &Self, kernel: Kernel) -> Result<Self, TensorError> {
        let [rows, depth, columns] = self.matmul_dimensions(right)?;
        self.multiply_batches(right, &[rows, columns], depth, kernel)
    }

    /// Multiplies the trailing matrices of two tensors with identical batch shapes.
    ///
    /// Shapes `[..., rows, depth]` and `[..., depth, columns]` produce
    /// `[..., rows, columns]`. The same kernels as [`Tensor::matmul`] are used.
    pub fn batched_matmul(&self, right: &Self) -> Result<Self, TensorError> {
        let (left_batch, rows, depth, columns) = match (self.shape(), right.shape()) {
            ([left_batch @ .., rows, depth], [right_batch @ .., right_depth, columns])
                if left_batch == right_batch && depth == right_depth =>
            {
                (left_batch, *rows, *depth, *columns)
            }
            _ => {
                return Err(TensorError::BatchedMatmulShape {
                    left: self.shape.clone(),
                    right: right.shape.clone(),
                });
            }
        };
        let mut shape = left_batch.to_vec();
        shape.extend([rows, columns]);
        let output = self.multiply_batches(right, &shape, depth, Kernel::detect())?;
        Ok(self.record_matmul(right, output))
    }

    fn multiply_batches(
        &self,
        right: &Self,
        shape: &[usize],
        depth: usize,
        kernel: Kernel,
    ) -> Result<Self, TensorError> {
        let (strides, len) = dense_layout(shape)?;
        let mut data = vec![0.0; len];
        if len != 0 && depth != 0 {
            let rows = shape[shape.len() - 2];
            let columns = shape[shape.len() - 1];
            let left = row_major_data(self);
            let right = row_major_data(right);
            let matrix_len = rows * columns;
            let batches = len / matrix_len;
            // Attention usually has many small independent matrices. Give a
            // worker an entire matrix instead of starting a job for each row tile.
            if batches >= rayon::current_num_threads().max(2)
                && rows <= 2 * ROW_BLOCK
                && len.saturating_mul(depth) >= 128 * 1024
            {
                data.par_chunks_exact_mut(matrix_len)
                    .zip(left.par_chunks_exact(rows * depth))
                    .zip(right.par_chunks_exact(depth * columns))
                    .for_each(|((output, left), right)| {
                        multiply_row_block(output, left, right, depth, columns, kernel);
                    });
            } else {
                for ((output, left), right) in data
                    .chunks_exact_mut(matrix_len)
                    .zip(left.chunks_exact(rows * depth))
                    .zip(right.chunks_exact(depth * columns))
                {
                    multiply_matrix(output, left, right, depth, columns, kernel);
                }
            }
        }
        Ok(Self::from_dense_parts(shape, strides, data))
    }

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
        let output = Self::from_dense_parts(&shape, strides, data);
        Ok(self.record_matmul(right, output))
    }

    fn record_matmul(&self, right: &Self, output: Self) -> Self {
        output.record([self, right], |_| {
            let left = self.detach();
            let right = right.detach();
            let row_axis = left.rank() - 2;
            let column_axis = left.rank() - 1;
            move |index, gradient| {
                if index == 0 {
                    gradient.batched_matmul(&right.transpose(row_axis, column_axis)?)
                } else {
                    left.transpose(row_axis, column_axis)?
                        .batched_matmul(gradient)
                }
            }
        })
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

fn row_major_data(tensor: &Tensor) -> Cow<'_, [f32]> {
    if let Some(values) = tensor.as_slice() {
        return Cow::Borrowed(values);
    }

    // A transpose of dense trailing matrices is common in projections and
    // their gradients. Copy in tiles so reads and writes both reuse cache lines.
    if let [.., rows, columns] = tensor.shape()
        && let [batch_strides @ .., 1, source_stride] = tensor.strides()
        && rows == source_stride
        && batch_strides
            .iter()
            .zip(&tensor.shape()[..batch_strides.len()])
            .rev()
            .scan(rows * columns, |expected, (&stride, &size)| {
                let matches = size == 1 || stride == *expected;
                *expected *= size;
                Some(matches)
            })
            .all(|matches| matches)
    {
        let mut packed = vec![0.0; tensor.len()];
        for (target, source) in packed
            .chunks_exact_mut(rows * columns)
            .zip(tensor.data.chunks_exact(rows * columns))
        {
            pack_transposed_matrix(target, source, *rows, *columns);
        }
        Cow::Owned(packed)
    } else {
        Cow::Owned(tensor.to_vec())
    }
}

fn pack_transposed_matrix(target: &mut [f32], source: &[f32], rows: usize, columns: usize) {
    const TILE: usize = 32;
    for column in (0..columns).step_by(TILE) {
        for row in (0..rows).step_by(TILE) {
            let row_end = (row + TILE).min(rows);
            let column_end = (column + TILE).min(columns);
            for (index, source_row) in source
                .chunks_exact(rows)
                .enumerate()
                .take(column_end)
                .skip(column)
            {
                for (target_row, &value) in target
                    .chunks_exact_mut(columns)
                    .skip(row)
                    .zip(&source_row[row..row_end])
                {
                    target_row[index] = value;
                }
            }
        }
    }
}

fn multiply_matrix(
    output: &mut [f32],
    left: &[f32],
    right: &[f32],
    depth: usize,
    columns: usize,
    kernel: Kernel,
) {
    if output.len() / columns <= ROW_BLOCK || output.len().saturating_mul(depth) < 128 * 1024 {
        multiply_row_block(output, left, right, depth, columns, kernel);
    } else {
        output
            .par_chunks_mut(ROW_BLOCK * columns)
            .zip(left.par_chunks(ROW_BLOCK * depth))
            .for_each(|(output, left)| {
                multiply_row_block(output, left, right, depth, columns, kernel);
            });
    }
}

fn multiply_row_block(
    output: &mut [f32],
    left: &[f32],
    right: &[f32],
    depth: usize,
    columns: usize,
    kernel: Kernel,
) {
    for column_start in (0..columns).step_by(COLUMN_BLOCK) {
        let column_end = (column_start + COLUMN_BLOCK).min(columns);
        for depth_start in (0..depth).step_by(DEPTH_BLOCK) {
            let depth_end = (depth_start + DEPTH_BLOCK).min(depth);
            let right_tile = &right
                [depth_start * columns + column_start..(depth_end - 1) * columns + column_end];
            for (output_row, left_row) in output
                .chunks_exact_mut(columns)
                .zip(left.chunks_exact(depth))
            {
                kernel.accumulate(
                    &mut output_row[column_start..column_end],
                    &left_row[depth_start..depth_end],
                    right_tile,
                    columns,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GradCheckOptions, gradcheck};

    #[test]
    fn checks_both_matrix_product_paths_with_finite_differences() {
        let left = patterned_matrix(3, 2, 41).transpose(0, 1).unwrap();
        let right = patterned_matrix(4, 3, 42).transpose(0, 1).unwrap();
        let weights = patterned_matrix(2, 4, 43);
        let inputs = [left, right];
        for op in [Tensor::matmul, Tensor::matmul_reference] {
            gradcheck(
                &inputs,
                |x| Ok(op(&x[0], &x[1])?.multiply(&weights)?.sum_tensor()),
                GradCheckOptions::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn matmul_backward_handles_zero_rows_depth_and_columns() {
        for [rows, depth, columns] in [[0, 3, 2], [2, 0, 3], [2, 3, 0], [usize::MAX, 0, 0]] {
            let left = Tensor::ones(&[rows, depth]).unwrap().with_grad();
            let right = Tensor::ones(&[depth, columns]).unwrap().with_grad();
            left.matmul(&right)
                .unwrap()
                .sum_tensor()
                .backward()
                .unwrap();
            for input in [&left, &right] {
                let gradient = input.grad().unwrap();
                assert_eq!(gradient.shape(), input.shape());
                assert!(gradient.values().all(|value| value == 0.0));
            }
        }
    }

    #[test]
    fn multiplies_each_batch_independently() {
        let left = Tensor::from_vec(&[2, 1, 1, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let right = Tensor::from_vec(&[2, 1, 2, 1], vec![5.0, 6.0, 7.0, 8.0]).unwrap();
        let product = left.batched_matmul(&right).unwrap();
        assert_eq!(product.shape(), &[2, 1, 1, 1]);
        assert_eq!(product.to_vec(), [17.0, 53.0]);
        assert!(matches!(
            left.batched_matmul(&right.reshape(&[1, 2, 2, 1]).unwrap()),
            Err(TensorError::BatchedMatmulShape { .. })
        ));
        assert!(matches!(
            left.batched_matmul(&right.transpose(2, 3).unwrap()),
            Err(TensorError::BatchedMatmulShape { .. })
        ));
    }

    #[test]
    fn batched_matmul_checks_both_gradients_through_strided_views() {
        let left = patterned_matrix(2, 6, 27).reshape(&[2, 3, 2]).unwrap();
        let right = patterned_matrix(2, 6, 28).reshape(&[2, 2, 3]).unwrap();
        let weights = patterned_matrix(2, 4, 29).reshape(&[2, 2, 2]).unwrap();
        gradcheck(
            &[left, right],
            |x| {
                let product = x[0]
                    .transpose(1, 2)?
                    .batched_matmul(&x[1].transpose(1, 2)?)?;
                Ok(product.multiply(&weights)?.sum_tensor())
            },
            GradCheckOptions::default(),
        )
        .unwrap();
    }

    #[test]
    fn batched_matmul_handles_empty_batch_and_inner_dimensions() {
        for (left, right, output) in [
            ([0, 2, 3], [0, 3, 4], [0, 2, 4]),
            ([2, 2, 0], [2, 0, 4], [2, 2, 4]),
            ([2, 2, 3], [2, 3, 0], [2, 2, 0]),
        ] {
            let left = Tensor::ones(&left).unwrap().with_grad();
            let right = Tensor::ones(&right).unwrap().with_grad();
            let product = left.batched_matmul(&right).unwrap();
            assert_eq!(product.shape(), &output);
            assert!(product.values().all(|value| value == 0.0));
            product.sum_tensor().backward().unwrap();
            for input in [&left, &right] {
                let gradient = input.grad().unwrap();
                assert_eq!(gradient.shape(), input.shape());
                assert!(gradient.values().all(|value| value == 0.0));
            }
        }
    }

    fn patterned_matrix(rows: usize, columns: usize, mut state: u32) -> Tensor {
        let values = (0..rows * columns)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 16) as f32 - 32_768.0) / 32_768.0
            })
            .collect();
        Tensor::from_vec(&[rows, columns], values).unwrap()
    }

    fn assert_matches_reference(left: &Tensor, right: &Tensor) {
        let expected = left.matmul_reference(right).unwrap();
        let actual = left.matmul(right).unwrap();
        assert_eq!(actual.shape(), expected.shape());
        assert_close(actual.as_slice().unwrap(), expected.as_slice().unwrap());
    }

    fn assert_kernel_matches_reference(left: &Tensor, right: &Tensor, kernel: Kernel) {
        let expected = left.matmul_reference(right).unwrap();
        let actual = left.matmul_with_kernel(right, kernel).unwrap();
        assert_eq!(actual.shape(), expected.shape());
        assert_close(actual.as_slice().unwrap(), expected.as_slice().unwrap());
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let tolerance = 1e-5 * expected.abs().max(1.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "output at index {index}: got {actual}, expected {expected} (tolerance {tolerance})"
            );
        }
    }

    #[test]
    fn blocked_matmul_matches_the_reference_across_partial_tiles() {
        let left = patterned_matrix(ROW_BLOCK + 3, DEPTH_BLOCK + 5, 2);
        let right = patterned_matrix(DEPTH_BLOCK + 5, COLUMN_BLOCK + 11, 3);
        assert_matches_reference(&left, &right);
    }

    #[test]
    fn blocked_matmul_packs_transposed_matrices_in_logical_order() {
        let left = patterned_matrix(11, 7, 4).transpose(0, 1).unwrap();
        let right = patterned_matrix(13, 11, 5).transpose(0, 1).unwrap();
        assert_matches_reference(&left, &right);
    }

    #[test]
    fn blocked_scalar_kernel_matches_the_reference() {
        let left = patterned_matrix(ROW_BLOCK + 1, DEPTH_BLOCK + 3, 8);
        let right = patterned_matrix(DEPTH_BLOCK + 3, COLUMN_BLOCK + 13, 9);
        assert_kernel_matches_reference(&left, &right, Kernel::scalar());
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn avx2_matches_the_reference_with_vector_and_scalar_tails() {
        if let Some(kernel) = Kernel::avx2() {
            let left = patterned_matrix(ROW_BLOCK + 1, DEPTH_BLOCK + 3, 10);
            for columns in [7, 8, 9, COLUMN_BLOCK + 13] {
                let right = patterned_matrix(DEPTH_BLOCK + 3, columns, 11);
                assert_kernel_matches_reference(&left, &right, kernel);
            }
        }
    }

    #[test]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn avx512_matches_the_reference_with_vector_and_scalar_tails() {
        if let Some(kernel) = Kernel::avx512() {
            let left = patterned_matrix(ROW_BLOCK + 1, DEPTH_BLOCK + 3, 12);
            for columns in [15, 16, 17, COLUMN_BLOCK + 17] {
                let right = patterned_matrix(DEPTH_BLOCK + 3, columns, 13);
                assert_kernel_matches_reference(&left, &right, kernel);
            }
        }
    }

    #[test]
    fn supported_kernels_match_batched_reference_for_packed_and_strided_inputs() {
        let kernels = [Some(Kernel::scalar())];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let kernels = [kernels[0], Kernel::avx2(), Kernel::avx512()];
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        // The width and depth cover a full tile and a vector remainder.
        let (batches, rows, depth, columns) = (4, 19, 69, 83);
        let left = patterned_matrix(batches * depth, rows, 19)
            .reshape(&[2, 2, depth, rows])
            .unwrap()
            .transpose(2, 3)
            .unwrap();
        let right = patterned_matrix(batches * columns, depth, 20)
            .reshape(&[2, 2, columns, depth])
            .unwrap()
            .transpose(2, 3)
            .unwrap();
        let shape = [2, 2, rows, columns];

        for (left, right) in [
            (left.clone(), right.clone()),
            (
                left.transpose(0, 1).unwrap(),
                right.transpose(0, 1).unwrap(),
            ),
        ] {
            let mut reference = Vec::new();
            let expected_left = left.contiguous();
            let expected_right = right.contiguous();
            for (left, right) in expected_left
                .as_slice()
                .unwrap()
                .chunks_exact(rows * depth)
                .zip(
                    expected_right
                        .as_slice()
                        .unwrap()
                        .chunks_exact(depth * columns),
                )
            {
                let left = Tensor::from_vec(&[rows, depth], left.to_vec()).unwrap();
                let right = Tensor::from_vec(&[depth, columns], right.to_vec()).unwrap();
                reference.extend(left.matmul_reference(&right).unwrap().to_vec());
            }
            for kernel in kernels.into_iter().flatten() {
                let output = pool
                    .install(|| left.multiply_batches(&right, &shape, depth, kernel))
                    .unwrap();
                assert_eq!(output.shape(), &shape);
                assert_close(output.as_slice().unwrap(), &reference);
            }
        }
    }

    #[test]
    fn parallel_matmul_matches_with_one_or_four_workers() {
        let left = patterned_matrix(4 * ROW_BLOCK + 3, DEPTH_BLOCK + 9, 6);
        let right = patterned_matrix(DEPTH_BLOCK + 9, 2 * COLUMN_BLOCK + 3, 7);
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| assert_matches_reference(&left, &right));
        }
    }

    #[test]
    fn fast_matmul_matches_for_empty_skinny_and_aligned_products() {
        for [rows, depth, columns] in [
            [0, 5, 7],
            [7, 0, 9],
            [5, 7, 0],
            [0, 0, 0],
            [1, 1, 1],
            [1, 257, 129],
            [65, 257, 1],
            [193, 1, 127],
            [2 * ROW_BLOCK, 2 * DEPTH_BLOCK, COLUMN_BLOCK],
        ] {
            let left = patterned_matrix(rows, depth, 14);
            let right = patterned_matrix(depth, columns, 15);
            assert_matches_reference(&left, &right);
        }
    }

    #[test]
    fn fast_matmul_matches_reference_errors_and_large_empty_shapes() {
        let left = Tensor::zeros(&[2, 3]).unwrap();
        for right in [Tensor::scalar(1.0), Tensor::zeros(&[2, 1]).unwrap()] {
            assert_eq!(
                left.matmul(&right).unwrap_err(),
                left.matmul_reference(&right).unwrap_err()
            );
        }

        let huge_empty = Tensor::zeros(&[usize::MAX, 0]).unwrap();
        let empty = Tensor::zeros(&[0, 0]).unwrap();
        assert_matches_reference(&huge_empty, &empty);
        let impossible_output = Tensor::zeros(&[0, 1]).unwrap();
        assert_eq!(
            huge_empty.matmul(&impossible_output).unwrap_err(),
            TensorError::ShapeOverflow {
                shape: vec![usize::MAX, 1]
            }
        );
    }

    #[test]
    fn fast_matmul_matches_the_reference_for_nonfinite_values() {
        let left = Tensor::from_vec(&[1, 2], vec![0.0, 1.0]).unwrap();
        let columns = COLUMN_BLOCK + 17;
        let mut values = vec![1.0; 2 * columns];
        values[0] = f32::INFINITY;
        values[columns] = f32::NEG_INFINITY;
        values[columns + 1] = f32::NEG_INFINITY;
        values[2 * columns - 1] = f32::NAN;
        let right = Tensor::from_vec(&[2, columns], values).unwrap();
        let actual = left.matmul(&right).unwrap();
        let expected = left.matmul_reference(&right).unwrap();
        for (&actual, &expected) in actual
            .as_slice()
            .unwrap()
            .iter()
            .zip(expected.as_slice().unwrap())
        {
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual, expected);
            }
        }
    }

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

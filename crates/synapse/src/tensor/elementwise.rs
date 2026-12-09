use super::{Tensor, TensorError, dense_layout, strided_offset};
use std::iter;

const GELU_SCALE: f32 = 0.797_884_6; // sqrt(2 / pi)
const GELU_CUBIC: f32 = 0.044_715;

fn gelu_tanh(value: f32) -> f32 {
    (GELU_SCALE * value * (1.0 + GELU_CUBIC * value * value)).tanh()
}

impl Tensor {
    /// Negates each element.
    pub fn negate(&self) -> Self {
        self.unary(|value| -value)
            .record([self], |_| move |_, gradient| Ok(gradient.negate()))
    }

    /// Computes the natural exponential of each element.
    pub fn exp(&self) -> Self {
        self.unary(f32::exp).record([self], |output| {
            let output = output.detach();
            move |_, gradient| gradient.multiply(&output)
        })
    }

    /// Computes the natural logarithm of each element with IEEE 754 semantics.
    pub fn ln(&self) -> Self {
        self.unary(f32::ln).record([self], |_| {
            let input = self.detach();
            move |_, gradient| gradient.divide(&input)
        })
    }

    /// Computes the square root of each element with IEEE 754 semantics.
    pub fn sqrt(&self) -> Self {
        self.unary(f32::sqrt).record([self], |output| {
            let root = output.detach();
            move |_, gradient| gradient.divide(&root.multiply(&Self::scalar(2.0))?)
        })
    }

    /// Applies the GPT-style tanh approximation of GELU elementwise.
    pub fn gelu(&self) -> Self {
        self.unary(|value| {
            let gate = gelu_tanh(value);
            if gate == -1.0 {
                0.0
            } else {
                value * (0.5 * (1.0 + gate))
            }
        })
        .record([self], |_| {
            let input = self.detach();
            move |_, gradient| {
                let slope = input.unary(|value| {
                    let gate = gelu_tanh(value);
                    let probability = 0.5 * (1.0 + gate);
                    if gate.abs() == 1.0 {
                        return probability;
                    }
                    let inner_slope = GELU_SCALE * (1.0 + 3.0 * GELU_CUBIC * value * value);
                    probability + 0.5 * value * (1.0 - gate * gate) * inner_slope
                });
                gradient.multiply(&slope)
            }
        })
    }

    /// Adds elementwise, broadcasting matching or size-one trailing dimensions.
    pub fn add(&self, right: &Self) -> Result<Self, TensorError> {
        let output = self.binary(right, |left, right| left + right)?;
        Ok(output.record([self, right], |_| {
            let shapes = [self.shape.clone(), right.shape.clone()];
            move |index, gradient| gradient.sum_to_shape(&shapes[index])
        }))
    }

    /// Subtracts elementwise with trailing-dimension broadcasting.
    pub fn subtract(&self, right: &Self) -> Result<Self, TensorError> {
        let output = self.binary(right, |left, right| left - right)?;
        Ok(output.record([self, right], |_| {
            let shapes = [self.shape.clone(), right.shape.clone()];
            move |index, gradient| {
                let reduced = gradient.sum_to_shape(&shapes[index])?;
                Ok(if index == 0 {
                    reduced
                } else {
                    reduced.negate()
                })
            }
        }))
    }

    /// Multiplies elementwise with trailing-dimension broadcasting.
    pub fn multiply(&self, right: &Self) -> Result<Self, TensorError> {
        let output = self.binary(right, |left, right| left * right)?;
        Ok(output.record([self, right], |_| {
            let operands = [self.detach(), right.detach()];
            move |index, gradient| {
                gradient
                    .multiply(&operands[1 - index])?
                    .sum_to_shape(operands[index].shape())
            }
        }))
    }

    /// Divides elementwise with trailing-dimension broadcasting and IEEE 754 arithmetic.
    pub fn divide(&self, right: &Self) -> Result<Self, TensorError> {
        let output = self.binary(right, |left, right| left / right)?;
        Ok(output.record([self, right], |quotient| {
            let left_shape = self.shape.clone();
            let right = right.detach();
            let quotient = quotient.detach();
            move |index, gradient| {
                if index == 0 {
                    gradient.divide(&right)?.sum_to_shape(&left_shape)
                } else {
                    gradient
                        .multiply(&quotient)?
                        .divide(&right)?
                        .negate()
                        .sum_to_shape(right.shape())
                }
            }
        }))
    }

    fn unary(&self, op: impl Fn(f32) -> f32) -> Self {
        let data = self.values().map(op).collect();
        Self::from_vec(&self.shape, data).expect("an elementwise map preserves the shape")
    }

    fn binary(&self, right: &Self, op: impl Fn(f32, f32) -> f32) -> Result<Self, TensorError> {
        if self.shape == right.shape {
            let data = match (self.as_slice(), right.as_slice()) {
                (Some(left), Some(right)) => left
                    .iter()
                    .zip(right)
                    .map(|(&left, &right)| op(left, right))
                    .collect(),
                _ => self
                    .values()
                    .zip(right.values())
                    .map(|(left, right)| op(left, right))
                    .collect(),
            };
            return Self::from_vec(&self.shape, data);
        }

        // The dense row plus a last-axis bias is the broadcast used by
        // every GPT projection and by affine normalization.
        if let [.., columns] = self.shape()
            && *columns != 0
            && right.shape() == [*columns]
            && let (Some(left), Some(bias)) = (self.as_slice(), right.as_slice())
        {
            let mut data = Vec::with_capacity(left.len());
            for row in left.chunks_exact(*columns) {
                data.extend(row.iter().zip(bias).map(|(&left, &right)| op(left, right)));
            }
            return Self::from_vec(&self.shape, data);
        }

        let rank = self.rank().max(right.rank());
        let mut shape = vec![0; rank];
        let mut left_strides = vec![0; rank];
        let mut right_strides = vec![0; rank];
        for (axis, ((left_size, left_stride), (right_size, right_stride))) in (0..rank)
            .rev()
            .zip(self.trailing_dimensions().zip(right.trailing_dimensions()))
        {
            shape[axis] = match (left_size, right_size) {
                (left, right) if left == right => left,
                (1, right) => right,
                (left, 1) => left,
                _ => {
                    return Err(TensorError::BroadcastShape {
                        left: self.shape.clone(),
                        right: right.shape.clone(),
                    });
                }
            };
            if left_size != 1 {
                left_strides[axis] = left_stride;
            }
            if right_size != 1 {
                right_strides[axis] = right_stride;
            }
        }

        let (strides, len) = dense_layout(&shape)?;
        let data = (0..len)
            .map(|linear| {
                let left = self.data[strided_offset(&shape, &left_strides, linear)];
                let right = right.data[strided_offset(&shape, &right_strides, linear)];
                op(left, right)
            })
            .collect();
        Ok(Self::from_dense_parts(&shape, strides, data))
    }

    fn trailing_dimensions(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.shape
            .iter()
            .copied()
            .zip(self.strides.iter().copied())
            .rev()
            .chain(iter::repeat((1, 0)))
    }

    // Reverses trailing-dimension broadcasting into the original input shape.
    fn sum_to_shape(&self, shape: &[usize]) -> Result<Self, TensorError> {
        if self.shape == shape {
            return Ok(self.detach());
        }

        let (strides, len) = dense_layout(shape)?;
        let mut data = vec![0.0; len];
        if let [columns] = shape
            && *columns != 0
            && self.shape().last() == Some(columns)
            && let Some(values) = self.as_slice()
        {
            for row in values.chunks_exact(*columns) {
                for (sum, &value) in data.iter_mut().zip(row) {
                    *sum += value;
                }
            }
            return Ok(Self::from_dense_parts(shape, strides, data));
        }
        let mut broadcast_strides = vec![0; self.rank()];
        let leading = self.rank() - shape.len();
        for ((&size, &stride), destination) in shape
            .iter()
            .zip(&strides)
            .zip(&mut broadcast_strides[leading..])
        {
            if size != 1 {
                *destination = stride;
            }
        }
        for (linear, value) in self.values().enumerate() {
            let offset = strided_offset(&self.shape, &broadcast_strides, linear);
            data[offset] += value;
        }
        Ok(Self::from_dense_parts(shape, strides, data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GradCheckOptions, gradcheck};

    #[test]
    fn gelu_matches_fixed_values_and_finite_differences() {
        let input = Tensor::from_vec(&[5], vec![-3.0, -1.0, 0.0, 1.0, 3.0]).unwrap();
        let output = input.gelu();
        assert_eq!(output.shape(), input.shape());
        for (actual, expected) in output.to_vec().into_iter().zip([
            -0.003_637_392,
            -0.158_808,
            0.0,
            0.841_192,
            2.996_362_7,
        ]) {
            assert!((actual - expected).abs() < 1e-6);
        }
        let coefficients = Tensor::from_vec(&[5], vec![0.2, -1.5, 0.7, -0.4, 0.3]).unwrap();
        gradcheck(
            &[input],
            |x| Ok(x[0].gelu().multiply(&coefficients)?.sum_tensor()),
            GradCheckOptions::default(),
        )
        .unwrap();
    }

    #[test]
    fn gelu_handles_saturated_inputs_and_gradients() {
        let input = Tensor::from_vec(
            &[4],
            vec![f32::NEG_INFINITY, -f32::MAX, f32::MAX, f32::INFINITY],
        )
        .unwrap()
        .with_grad();
        let output = input.gelu();
        assert_eq!(output.to_vec(), [0.0, 0.0, f32::MAX, f32::INFINITY]);
        output.sum_tensor().backward().unwrap();
        assert_eq!(input.grad().unwrap().to_vec(), [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn square_root_maps_values_and_backpropagates_through_a_view() {
        let input = Tensor::from_vec(&[2, 2], vec![0.25, 1.0, 4.0, 9.0])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        assert_eq!(input.sqrt().to_vec(), [0.5, 2.0, 1.0, 3.0]);
        assert_eq!(Tensor::scalar(0.0).sqrt().to_vec(), [0.0]);
        assert!(Tensor::scalar(-1.0).sqrt().to_vec()[0].is_nan());
        gradcheck(
            &[input],
            |x| Ok(x[0].sqrt().sum_tensor()),
            GradCheckOptions::default(),
        )
        .unwrap();
    }

    fn check_broadcast_derivatives(op: fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>) {
        let left = Tensor::from_vec(&[3, 1, 2], vec![0.25, 0.5, -0.2, 0.75, 0.45, -0.5])
            .unwrap()
            .transpose(0, 2)
            .unwrap();
        let right = Tensor::from_vec(&[2, 1], vec![1.2, 1.7]).unwrap();
        gradcheck(
            &[left, right],
            |x| Ok(op(&x[0], &x[1])?.exp().sum_tensor()),
            GradCheckOptions::default(),
        )
        .unwrap();
    }

    #[test]
    fn checks_broadcast_addition_with_finite_differences() {
        check_broadcast_derivatives(Tensor::add);
    }

    #[test]
    fn checks_broadcast_subtraction_with_finite_differences() {
        check_broadcast_derivatives(Tensor::subtract);
    }

    #[test]
    fn checks_broadcast_multiplication_with_finite_differences() {
        check_broadcast_derivatives(Tensor::multiply);
    }

    #[test]
    fn checks_squaring_a_shared_input_with_finite_differences() {
        let input = Tensor::from_vec(&[3], vec![-0.8, 0.1, 1.3]).unwrap();
        gradcheck(
            &[input],
            |x| Ok(x[0].multiply(&x[0])?.sum_tensor()),
            GradCheckOptions::default(),
        )
        .unwrap();
    }

    #[test]
    fn checks_broadcast_division_with_finite_differences() {
        check_broadcast_derivatives(Tensor::divide);
    }

    #[test]
    fn division_backward_reuses_the_quotient_at_large_magnitudes() {
        let numerator = Tensor::scalar(1e20).with_grad();
        let denominator = Tensor::scalar(1e20).with_grad();
        numerator.divide(&denominator).unwrap().backward().unwrap();
        assert_eq!(numerator.grad().unwrap().to_vec(), [1e-20]);
        assert_eq!(denominator.grad().unwrap().to_vec(), [-1e-20]);
    }

    #[test]
    fn subtract_backward_applies_the_sign_when_only_the_right_input_is_tracked() {
        let left = Tensor::ones(&[2, 2]).unwrap();
        let right = Tensor::zeros(&[2]).unwrap().with_grad();
        let seed = Tensor::from_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        left.subtract(&right).unwrap().backward_with(&seed).unwrap();
        assert_eq!(right.grad().unwrap().to_vec(), [-4.0, -6.0]);
        assert!(left.grad().is_none());
    }

    #[test]
    fn backward_sums_an_empty_broadcast_into_a_scalar() {
        let scalar = Tensor::scalar(2.0).with_grad();
        let empty = Tensor::zeros(&[2, 0, 3]).unwrap().with_grad();
        scalar.add(&empty).unwrap().sum_tensor().backward().unwrap();
        assert_eq!(scalar.grad().unwrap().to_vec(), [0.0]);
        assert_eq!(empty.grad().unwrap().shape(), &[2, 0, 3]);
    }

    #[test]
    fn backward_accumulates_duplicate_edges_and_shared_branches_once_per_pass() {
        let input = Tensor::scalar(1.5).with_grad();
        let shared = input.add(&input.clone()).unwrap();
        let left = shared.add(&input).unwrap();
        let right = shared.add(&shared).unwrap();
        let output = left.add(&right).unwrap();
        for pass in [1.0, 2.0] {
            output.backward().unwrap();
            assert_eq!(shared.grad().unwrap().to_vec(), [3.0 * pass]);
            assert_eq!(input.grad().unwrap().to_vec(), [7.0 * pass]);
        }
    }

    #[test]
    fn checks_each_unary_derivative_with_finite_differences() {
        for op in [Tensor::negate, Tensor::exp, Tensor::ln] {
            gradcheck(
                &[Tensor::scalar(0.7)],
                |x| Ok(op(&x[0])),
                GradCheckOptions::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn unary_chain_propagates_a_weighted_seed_through_a_strided_input() {
        let input = Tensor::from_vec(&[2, 2], vec![0.5, 1.0, 1.5, 2.0])
            .unwrap()
            .transpose(0, 1)
            .unwrap()
            .with_grad();
        let seed = Tensor::from_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        input.ln().exp().negate().backward_with(&seed).unwrap();
        for (actual, expected) in input
            .grad()
            .unwrap()
            .to_vec()
            .into_iter()
            .zip(seed.to_vec())
        {
            assert!((actual + expected).abs() <= 4.0 * f32::EPSILON);
        }
    }

    #[test]
    fn maps_unary_arithmetic_in_logical_order() {
        let view = Tensor::from_vec(&[2, 2], vec![0.0, 1.0, 2.0, 3.0])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        assert_eq!(view.negate().to_vec(), [-0.0, -2.0, -1.0, -3.0]);
        assert_eq!(view.negate().shape(), &[2, 2]);
        assert!(view.negate().is_contiguous());
        for (value, expected) in view.exp().ln().to_vec().iter().zip(view.to_vec()) {
            assert!((value - expected).abs() <= 2.0 * f32::EPSILON);
        }
        assert_eq!(
            Tensor::scalar(0.0).ln().get(&[]).unwrap(),
            f32::NEG_INFINITY
        );
        assert!(Tensor::scalar(-1.0).ln().get(&[]).unwrap().is_nan());
        assert!(Tensor::zeros(&[0, 2]).unwrap().exp().is_empty());
    }

    #[test]
    fn computes_binary_arithmetic_for_equal_shapes() {
        let left = Tensor::from_vec(&[2], vec![8.0, -6.0]).unwrap();
        let right = Tensor::from_vec(&[2], vec![2.0, 3.0]).unwrap();
        assert_eq!(left.add(&right).unwrap().to_vec(), [10.0, -3.0]);
        assert_eq!(left.subtract(&right).unwrap().to_vec(), [6.0, -9.0]);
        assert_eq!(left.multiply(&right).unwrap().to_vec(), [16.0, -18.0]);
        assert_eq!(left.divide(&right).unwrap().to_vec(), [4.0, -2.0]);
        assert!(
            Tensor::scalar(0.0)
                .divide(&Tensor::scalar(0.0))
                .unwrap()
                .get(&[])
                .unwrap()
                .is_nan()
        );
    }

    #[test]
    fn broadcasts_both_operands_across_trailing_and_missing_axes() {
        let left = Tensor::from_vec(&[2, 1, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let right = Tensor::from_vec(&[3, 1], vec![10.0, 20.0, 30.0]).unwrap();
        let result = left.add(&right).unwrap();
        assert_eq!(result.shape(), &[2, 3, 2]);
        assert_eq!(
            result.to_vec(),
            [
                11.0, 12.0, 21.0, 22.0, 31.0, 32.0, 13.0, 14.0, 23.0, 24.0, 33.0, 34.0
            ]
        );
    }

    #[test]
    fn broadcasts_scalars_and_transposed_views_in_operand_order() {
        let view = Tensor::from_vec(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let row = Tensor::from_vec(&[2], vec![10.0, 20.0]).unwrap();
        assert_eq!(
            row.subtract(&view).unwrap().to_vec(),
            [9.0, 16.0, 8.0, 15.0, 7.0, 14.0]
        );
        assert_eq!(
            view.multiply(&Tensor::scalar(2.0)).unwrap().to_vec(),
            [2.0, 8.0, 4.0, 10.0, 6.0, 12.0]
        );
        assert_eq!(
            view.add(&view).unwrap().to_vec(),
            [2.0, 8.0, 4.0, 10.0, 6.0, 12.0]
        );
    }

    #[test]
    fn handles_empty_broadcasts_and_rejects_incompatible_shapes() {
        let empty = Tensor::zeros(&[2, 0, 3]).unwrap();
        let compatible = Tensor::ones(&[1, 3]).unwrap();
        assert_eq!(compatible.add(&empty).unwrap().shape(), &[2, 0, 3]);
        let incompatible = Tensor::ones(&[2, 3]).unwrap();
        assert_eq!(
            empty.add(&incompatible).unwrap_err(),
            TensorError::BroadcastShape {
                left: vec![2, 0, 3],
                right: vec![2, 3]
            }
        );
    }
}

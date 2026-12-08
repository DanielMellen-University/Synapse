use super::{Tensor, TensorError, autograd::with_recording, no_grad, strided_offset};
use std::{error::Error, fmt, sync::Arc};

/// Step size and error tolerances for [`gradcheck`].
#[derive(Clone, Copy, Debug)]
pub struct GradCheckOptions {
    /// Perturbation as a fraction of `max(1, abs(input))`.
    pub step: f32,
    /// Absolute error allowed at each element.
    pub abs_tol: f64,
    /// Error allowed relative to the larger gradient magnitude.
    pub rel_tol: f64,
}

impl Default for GradCheckOptions {
    fn default() -> Self {
        Self {
            step: 1e-3,
            abs_tol: 1e-3,
            rel_tol: 2e-3,
        }
    }
}

/// A failed evaluation or gradient comparison from [`gradcheck`].
#[derive(Debug, PartialEq)]
pub enum GradCheckError {
    /// A tensor operation failed.
    Tensor(TensorError),
    /// The step must be finite and positive, and the tolerances finite and nonnegative.
    InvalidOptions,
    /// The perturbations did not give distinct finite `f32` input values.
    InvalidPerturbation { input: usize, index: usize },
    /// The objective returned a tensor with nonzero rank.
    NonScalarOutput { shape: Vec<usize> },
    /// An evaluation returned NaN or infinity.
    NonFiniteOutput,
    /// A gradient differed beyond tolerance at a logical row-major index.
    Mismatch {
        input: usize,
        index: usize,
        analytical: f32,
        numerical: f64,
        tolerance: f64,
    },
}

impl fmt::Display for GradCheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(error) => error.fmt(f),
            Self::InvalidOptions => f.write_str("invalid gradient check step or tolerance"),
            Self::InvalidPerturbation { input, index } => {
                write!(f, "cannot perturb input {input} at index {index}")
            }
            Self::NonScalarOutput { shape } => {
                write!(
                    f,
                    "gradient check requires a scalar output, got shape {shape:?}"
                )
            }
            Self::NonFiniteOutput => f.write_str("gradient check requires finite scalar outputs"),
            Self::Mismatch {
                input,
                index,
                analytical,
                numerical,
                tolerance,
            } => write!(
                f,
                "gradient for input {input} at index {index} was {analytical}, expected {numerical} within {tolerance}"
            ),
        }
    }
}

impl Error for GradCheckError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Tensor(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TensorError> for GradCheckError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

/// Compares reverse-mode gradients with central finite differences.
///
/// `evaluate` must be a deterministic scalar function of the supplied tensors.
/// Each argument is treated as an independent variable with its original layout.
/// Use inputs where the function is differentiable over the perturbation interval.
pub fn gradcheck(
    inputs: &[Tensor],
    evaluate: impl Fn(&[Tensor]) -> Result<Tensor, TensorError>,
    options: GradCheckOptions,
) -> Result<(), GradCheckError> {
    if !options.step.is_finite()
        || options.step <= 0.0
        || !options.abs_tol.is_finite()
        || options.abs_tol < 0.0
        || !options.rel_tol.is_finite()
        || options.rel_tol < 0.0
    {
        return Err(GradCheckError::InvalidOptions);
    }

    let leaves: Vec<_> = inputs
        .iter()
        .map(|input| input.detach().with_grad())
        .collect();
    let output = with_recording(true, || evaluate(&leaves))?;
    scalar_value(&output)?;
    if output.requires_grad() {
        output.backward()?;
    }

    no_grad(|| {
        let mut perturbed: Vec<_> = inputs.iter().map(Tensor::detach).collect();
        for (input, original) in inputs.iter().enumerate() {
            let gradient = leaves[input].grad().map(|grad| grad.to_vec());
            for index in 0..original.len() {
                let offset = strided_offset(&original.shape, &original.strides, index);
                let value = original.data[offset];
                let step = options.step * value.abs().max(1.0);
                let lower = value - step;
                let upper = value + step;
                if !(lower.is_finite() && upper.is_finite() && lower < value && value < upper) {
                    return Err(GradCheckError::InvalidPerturbation { input, index });
                }

                perturbed[input] = perturb(original, offset, lower);
                let low = scalar_value(&evaluate(&perturbed)?)?;
                perturbed[input] = perturb(original, offset, upper);
                let high = scalar_value(&evaluate(&perturbed)?)?;
                let numerical = (high - low) / (f64::from(upper) - f64::from(lower));
                let analytical = gradient.as_ref().map_or(0.0, |values| values[index]);
                let actual = f64::from(analytical);
                let tolerance =
                    options.abs_tol + options.rel_tol * actual.abs().max(numerical.abs());
                if !actual.is_finite() || (actual - numerical).abs() > tolerance {
                    return Err(GradCheckError::Mismatch {
                        input,
                        index,
                        analytical,
                        numerical,
                        tolerance,
                    });
                }
            }
            perturbed[input] = original.detach();
        }
        Ok(())
    })
}

fn scalar_value(tensor: &Tensor) -> Result<f64, GradCheckError> {
    if tensor.rank() != 0 {
        return Err(GradCheckError::NonScalarOutput {
            shape: tensor.shape.clone(),
        });
    }
    let value = tensor.data[0];
    if value.is_finite() {
        Ok(f64::from(value))
    } else {
        Err(GradCheckError::NonFiniteOutput)
    }
}

fn perturb(tensor: &Tensor, offset: usize, value: f32) -> Tensor {
    let mut perturbed = tensor.detach();
    Arc::make_mut(&mut perturbed.data)[offset] = value;
    perturbed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_scalar_identity_and_unused_inputs_inside_no_grad() {
        let scalar = Tensor::scalar(3.0).with_grad();
        let inputs = [scalar.clone(), Tensor::scalar(1.0)];
        no_grad(|| gradcheck(&inputs, |x| Ok(x[0].clone()), GradCheckOptions::default())).unwrap();
        assert!(scalar.grad().is_none());
    }

    #[test]
    fn reports_the_location_of_a_missing_gradient() {
        let input = [Tensor::scalar(3.0)];
        let result = gradcheck(&input, |x| Ok(x[0].detach()), GradCheckOptions::default());
        assert!(matches!(
            result,
            Err(GradCheckError::Mismatch {
                input: 0,
                index: 0,
                analytical: 0.0,
                numerical: 1.0,
                ..
            })
        ));
    }

    #[test]
    fn rejects_invalid_options_and_nonfinite_outputs() {
        let options = GradCheckOptions {
            step: 0.0,
            ..GradCheckOptions::default()
        };
        assert_eq!(
            gradcheck(&[], |_| unreachable!(), options),
            Err(GradCheckError::InvalidOptions)
        );
        assert_eq!(
            gradcheck(
                &[],
                |_| Ok(Tensor::scalar(f32::NAN)),
                GradCheckOptions::default()
            ),
            Err(GradCheckError::NonFiniteOutput)
        );
    }

    #[test]
    fn rejects_perturbations_that_round_back_to_the_original_value() {
        let options = GradCheckOptions {
            step: f32::EPSILON / 4.0,
            ..GradCheckOptions::default()
        };
        assert_eq!(
            gradcheck(&[Tensor::scalar(1.0)], |x| Ok(x[0].clone()), options),
            Err(GradCheckError::InvalidPerturbation { input: 0, index: 0 })
        );
    }

    #[test]
    fn rejects_nonscalar_objectives() {
        assert_eq!(
            gradcheck(&[], |_| Tensor::ones(&[1]), GradCheckOptions::default()),
            Err(GradCheckError::NonScalarOutput { shape: vec![1] })
        );
    }

    #[test]
    fn preserves_strided_layout_during_each_perturbation() {
        let input = Tensor::from_vec(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let weights = Tensor::from_vec(&[3, 2], vec![0.2, 0.1, -0.2, -0.1, 0.4, 0.3]).unwrap();
        gradcheck(
            &[input],
            |x| {
                assert_eq!(x[0].strides(), &[1, 3]);
                Ok(x[0].multiply(&weights)?.sum_tensor())
            },
            GradCheckOptions::default(),
        )
        .unwrap();
    }
}

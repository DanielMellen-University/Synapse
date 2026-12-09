use std::collections::HashSet;

use super::{OptimizerError, nonnegative};
use crate::nn::Parameter;

/// Clips accumulated gradients to a global L2 norm and returns the original norm.
/// Call between backward and the optimizer step. A shared gradient is counted
/// once, and absent gradients are skipped. A nonfinite norm returns an error
/// before modifying any gradient.
pub fn clip_grad_norm(parameters: &[&Parameter], max_norm: f32) -> Result<f64, OptimizerError> {
    nonnegative("maximum gradient norm", max_norm)?;
    let mut seen = HashSet::with_capacity(parameters.len());
    let gradients: Vec<_> = parameters
        .iter()
        .copied()
        .filter(|parameter| seen.insert(parameter.tensor().grad_id()))
        .filter_map(|parameter| Some((parameter, parameter.grad()?)))
        .collect();

    let squared: f64 = gradients
        .iter()
        .flat_map(|(_, gradient)| gradient.values())
        .map(|value| f64::from(value).powi(2))
        .sum();
    let norm = squared.sqrt();
    if !norm.is_finite() {
        return Err(OptimizerError::NonFiniteGradientNorm);
    }
    if norm > f64::from(max_norm) {
        let scale = f64::from(max_norm) / norm;
        for (parameter, _) in gradients {
            parameter.tensor().scale_grad(scale);
        }
    }
    Ok(norm)
}

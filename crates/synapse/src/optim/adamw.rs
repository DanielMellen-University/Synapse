use std::collections::BTreeMap;

use super::{
    Optimizer, OptimizerError, check_state_shape, nonnegative, replace_values, unit_interval,
    validate_parameters,
};
use crate::nn::Parameter;

/// Configuration for AdamW.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamWConfig {
    /// A finite, nonnegative learning rate.
    pub learning_rate: f32,
    /// Exponential decay rates for the first and second moments, both in `[0, 1)`.
    pub betas: (f32, f32),
    /// A finite, positive value added to the denominator after the square root.
    pub eps: f32,
    /// A finite, nonnegative coefficient for decoupled weight decay.
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-3,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

/// The bias-correction counter and moment buffers for one AdamW parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct AdamWParameterState {
    /// Parameter dimensions.
    pub shape: Vec<usize>,
    /// Number of updates that used this parameter's gradient.
    pub step: u64,
    /// First moment in logical row-major order.
    pub first_moment: Vec<f64>,
    /// Second moment in logical row-major order.
    pub second_moment: Vec<f64>,
}

/// Adam with bias-corrected moments and decoupled weight decay.
#[derive(Debug)]
pub struct AdamW {
    config: AdamWConfig,
    state: BTreeMap<String, AdamWParameterState>,
}

impl AdamW {
    /// Creates AdamW with the given options.
    pub fn new(config: AdamWConfig) -> Result<Self, OptimizerError> {
        nonnegative("learning rate", config.learning_rate)?;
        unit_interval("beta1", config.betas.0)?;
        unit_interval("beta2", config.betas.1)?;
        nonnegative("weight decay", config.weight_decay)?;
        if !config.eps.is_finite() || config.eps <= 0.0 {
            return Err(OptimizerError::InvalidOption {
                name: "epsilon",
                value: config.eps,
            });
        }
        Ok(Self {
            config,
            state: BTreeMap::new(),
        })
    }

    /// Returns the current configuration.
    pub fn config(&self) -> AdamWConfig {
        self.config
    }

    /// Returns the initialized moment buffers and counters sorted by parameter name.
    pub fn state(&self) -> &BTreeMap<String, AdamWParameterState> {
        &self.state
    }
}

impl Optimizer for AdamW {
    fn learning_rate(&self) -> f32 {
        self.config.learning_rate
    }

    fn set_learning_rate(&mut self, learning_rate: f32) -> Result<(), OptimizerError> {
        nonnegative("learning rate", learning_rate)?;
        self.config.learning_rate = learning_rate;
        Ok(())
    }

    fn step(&mut self, parameters: Vec<(String, &mut Parameter)>) -> Result<(), OptimizerError> {
        validate_parameters(&parameters)?;
        for (name, parameter) in &parameters {
            if let Some(state) = self.state.get(name) {
                check_state_shape(name, &state.shape, parameter)?;
                if state.step == u64::MAX {
                    return Err(OptimizerError::StepOverflow { name: name.clone() });
                }
            }
        }

        let learning_rate = f64::from(self.config.learning_rate);
        let eps = f64::from(self.config.eps);
        let beta1 = f64::from(self.config.betas.0);
        let beta2 = f64::from(self.config.betas.1);
        let decay = 1.0 - learning_rate * f64::from(self.config.weight_decay);

        for (name, parameter) in parameters {
            let Some(gradient) = parameter.grad() else {
                continue;
            };
            let state = self
                .state
                .entry(name)
                .or_insert_with(|| AdamWParameterState {
                    shape: parameter.tensor().shape().to_vec(),
                    step: 0,
                    first_moment: vec![0.0; parameter.tensor().len()],
                    second_moment: vec![0.0; parameter.tensor().len()],
                });
            state.step += 1;
            let first_correction = 1.0 - beta1.powf(state.step as f64);
            let second_correction = 1.0 - beta2.powf(state.step as f64);
            let values = parameter
                .tensor()
                .values()
                .zip(gradient.values())
                .zip(state.first_moment.iter_mut().zip(&mut state.second_moment))
                .map(|((value, grad), (first, second))| {
                    let grad = f64::from(grad);
                    *first = beta1 * *first + (1.0 - beta1) * grad;
                    *second = beta2 * *second + (1.0 - beta2) * grad * grad;
                    let numerator = *first / first_correction;
                    let denominator = (*second / second_correction).sqrt() + eps;
                    (f64::from(value) * decay - learning_rate * numerator / denominator) as f32
                })
                .collect();
            replace_values(parameter, values);
        }
        Ok(())
    }
}

use super::{Optimizer, OptimizerError, nonnegative, replace_values, validate_names};
use crate::nn::Parameter;

/// Configuration for stochastic gradient descent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SgdConfig {
    /// A finite, nonnegative learning rate.
    pub learning_rate: f32,
}

impl Default for SgdConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.01,
        }
    }
}

/// Stochastic gradient descent over named parameters.
#[derive(Debug)]
pub struct Sgd {
    config: SgdConfig,
}

impl Sgd {
    /// Creates SGD with the given options.
    pub fn new(config: SgdConfig) -> Result<Self, OptimizerError> {
        nonnegative("learning rate", config.learning_rate)?;
        Ok(Self { config })
    }

    /// Returns the current configuration.
    pub fn config(&self) -> SgdConfig {
        self.config
    }
}

impl Optimizer for Sgd {
    fn learning_rate(&self) -> f32 {
        self.config.learning_rate
    }

    fn set_learning_rate(&mut self, learning_rate: f32) -> Result<(), OptimizerError> {
        nonnegative("learning rate", learning_rate)?;
        self.config.learning_rate = learning_rate;
        Ok(())
    }

    fn step(&mut self, parameters: Vec<(String, &mut Parameter)>) -> Result<(), OptimizerError> {
        validate_names(&parameters)?;
        for (_, parameter) in parameters {
            let Some(gradient) = parameter.grad() else {
                continue;
            };
            let values = parameter
                .tensor()
                .values()
                .zip(gradient.values())
                .map(|(value, grad)| value - self.config.learning_rate * grad)
                .collect();
            replace_values(parameter, values);
        }
        Ok(())
    }
}

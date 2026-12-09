use std::collections::BTreeMap;

use super::{
    Optimizer, OptimizerError, check_state_shape, nonnegative, replace_values, unit_interval,
    validate_parameters,
};
use crate::nn::Parameter;

/// Configuration for stochastic gradient descent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SgdConfig {
    /// A finite, nonnegative learning rate.
    pub learning_rate: f32,
    /// Momentum in `[0, 1)`. Zero disables the velocity buffer.
    pub momentum: f32,
    /// A finite, nonnegative L2 penalty added to the gradient before momentum.
    pub weight_decay: f32,
}

impl Default for SgdConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.01,
            momentum: 0.0,
            weight_decay: 0.0,
        }
    }
}

/// The momentum state of one SGD parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct SgdParameterState {
    /// Parameter dimensions.
    pub shape: Vec<usize>,
    /// Momentum buffer in logical row-major order.
    pub velocity: Vec<f32>,
}

/// Stochastic gradient descent with optional momentum over named parameters.
#[derive(Debug)]
pub struct Sgd {
    config: SgdConfig,
    state: BTreeMap<String, SgdParameterState>,
}

impl Sgd {
    /// Creates SGD with the given options.
    pub fn new(config: SgdConfig) -> Result<Self, OptimizerError> {
        nonnegative("learning rate", config.learning_rate)?;
        unit_interval("momentum", config.momentum)?;
        nonnegative("weight decay", config.weight_decay)?;
        Ok(Self {
            config,
            state: BTreeMap::new(),
        })
    }

    /// Returns the current configuration.
    pub fn config(&self) -> SgdConfig {
        self.config
    }

    /// Returns the initialized momentum buffers sorted by parameter name.
    pub fn state(&self) -> &BTreeMap<String, SgdParameterState> {
        &self.state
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
        validate_parameters(&parameters)?;
        for (name, parameter) in &parameters {
            if let Some(state) = self.state.get(name) {
                check_state_shape(name, &state.shape, parameter)?;
            }
        }

        let SgdConfig {
            learning_rate,
            momentum,
            weight_decay,
        } = self.config;
        for (name, parameter) in parameters {
            let Some(gradient) = parameter.grad() else {
                continue;
            };
            let elements =
                parameter
                    .tensor()
                    .values()
                    .zip(gradient.values())
                    .map(|(value, grad)| {
                        let adjusted = if weight_decay == 0.0 {
                            grad
                        } else {
                            grad + weight_decay * value
                        };
                        (value, adjusted)
                    });
            let values = if momentum == 0.0 {
                elements
                    .map(|(value, grad)| value - learning_rate * grad)
                    .collect()
            } else {
                let state = self.state.entry(name).or_insert_with(|| SgdParameterState {
                    shape: parameter.tensor().shape().to_vec(),
                    velocity: vec![0.0; parameter.tensor().len()],
                });
                elements
                    .zip(&mut state.velocity)
                    .map(|((value, grad), velocity)| {
                        *velocity = momentum * *velocity + grad;
                        value - learning_rate * *velocity
                    })
                    .collect()
            };
            replace_values(parameter, values);
        }
        Ok(())
    }
}

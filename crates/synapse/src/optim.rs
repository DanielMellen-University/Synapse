//! Gradient-based updates for named module parameters.

use std::{
    collections::{HashMap, HashSet},
    error::Error,
    fmt,
};

use crate::{Tensor, nn::Parameter};

mod adamw;
mod clipping;
mod schedule;
mod sgd;

pub use adamw::{AdamW, AdamWConfig, AdamWParameterState};
pub use clipping::clip_grad_norm;
pub use schedule::WarmupCosine;
pub use sgd::{Sgd, SgdConfig, SgdParameterState};

/// Updates trainable parameters using their accumulated gradients.
pub trait Optimizer {
    /// Returns the learning rate used for the next step.
    fn learning_rate(&self) -> f32;

    /// Sets a finite, nonnegative learning rate for subsequent steps.
    fn set_learning_rate(&mut self, learning_rate: f32) -> Result<(), OptimizerError>;

    /// Updates the parameters returned by [`crate::nn::Module::named_parameters_mut`].
    /// Register each trainable leaf once with a unique name.
    /// Parameters without gradients are skipped. Each updated parameter becomes
    /// a fresh tracked leaf with no accumulated gradient.
    fn step(&mut self, parameters: Vec<(String, &mut Parameter)>) -> Result<(), OptimizerError>;
}

/// An error in optimizer configuration or inputs.
#[derive(Clone, Debug, PartialEq)]
pub enum OptimizerError {
    /// An option is outside the supported range.
    InvalidOption { name: &'static str, value: f32 },
    /// The same name was registered more than once for an update.
    DuplicateParameter { name: String },
    /// Two registered parameters share the same tracked leaf.
    SharedParameter { first: String, second: String },
    /// A registered parameter does not match the shape in its optimizer state.
    StateShape {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// An AdamW moment buffer or update count is invalid.
    InvalidState { name: String },
    /// A parameter's AdamW step counter cannot be incremented.
    StepOverflow { name: String },
    /// At least one gradient element is NaN or infinite.
    NonFiniteGradientNorm,
    /// Cosine decay requires at least one step.
    EmptyDecay,
}

impl fmt::Display for OptimizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOption { name, value } => write!(f, "invalid {name} value {value}"),
            Self::DuplicateParameter { name } => write!(f, "duplicate parameter name {name:?}"),
            Self::SharedParameter { first, second } => {
                write!(
                    f,
                    "parameters {first:?} and {second:?} share a tracked leaf"
                )
            }
            Self::StateShape {
                name,
                expected,
                actual,
            } => write!(
                f,
                "parameter {name:?} has shape {actual:?}, expected {expected:?} from optimizer state"
            ),
            Self::InvalidState { name } => write!(f, "invalid AdamW state for parameter {name:?}"),
            Self::StepOverflow { name } => write!(f, "AdamW step counter overflow for {name:?}"),
            Self::NonFiniteGradientNorm => f.write_str("global gradient norm is not finite"),
            Self::EmptyDecay => f.write_str("cosine decay requires at least one step"),
        }
    }
}

impl Error for OptimizerError {}

fn nonnegative(name: &'static str, value: f32) -> Result<(), OptimizerError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(OptimizerError::InvalidOption { name, value })
    }
}

fn unit_interval(name: &'static str, value: f32) -> Result<(), OptimizerError> {
    if (0.0..1.0).contains(&value) {
        Ok(())
    } else {
        Err(OptimizerError::InvalidOption { name, value })
    }
}

fn check_state_shape(
    name: &str,
    state: &[usize],
    parameter: &Parameter,
) -> Result<(), OptimizerError> {
    let actual = parameter.tensor().shape();
    if state != actual {
        return Err(OptimizerError::StateShape {
            name: name.into(),
            expected: state.to_vec(),
            actual: actual.to_vec(),
        });
    }
    Ok(())
}

fn validate_parameters(parameters: &[(String, &mut Parameter)]) -> Result<(), OptimizerError> {
    let mut names = HashSet::with_capacity(parameters.len());
    let mut leaves = HashMap::with_capacity(parameters.len());
    for (name, parameter) in parameters {
        if !names.insert(name) {
            return Err(OptimizerError::DuplicateParameter { name: name.clone() });
        }
        if let Some(first) = leaves.insert(parameter.tensor().grad_id(), name) {
            return Err(OptimizerError::SharedParameter {
                first: first.clone(),
                second: name.clone(),
            });
        }
    }

    Ok(())
}

fn replace_values(parameter: &mut Parameter, values: Vec<f32>) {
    let tensor = Tensor::from_vec(parameter.tensor().shape(), values)
        .expect("optimizer updates preserve parameter length");
    parameter
        .replace(tensor)
        .expect("optimizer updates preserve parameter shape");
}

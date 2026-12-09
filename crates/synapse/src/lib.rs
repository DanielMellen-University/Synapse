//! CPU neural network training primitives.

pub mod nn;
pub mod optim;
mod rng;
mod tensor;

pub use tensor::{GradCheckError, GradCheckOptions, Tensor, TensorError, gradcheck, no_grad};

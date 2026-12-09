//! CPU neural network training primitives.

pub mod data;
mod file;
pub mod nn;
pub mod optim;
mod rng;
mod tensor;
pub mod train;

pub use tensor::{GradCheckError, GradCheckOptions, Tensor, TensorError, gradcheck, no_grad};

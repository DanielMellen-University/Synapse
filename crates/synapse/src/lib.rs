//! CPU neural network training primitives.

pub mod nn;
mod tensor;

pub use tensor::{GradCheckError, GradCheckOptions, Tensor, TensorError, gradcheck, no_grad};

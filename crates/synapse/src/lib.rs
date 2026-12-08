//! CPU neural network training primitives.

mod tensor;

pub use tensor::{GradCheckError, GradCheckOptions, Tensor, TensorError, gradcheck, no_grad};

//! Inference for GPT models trained with Synapse.

pub mod http;
mod model;
pub mod tokenizer;

pub use model::Model;

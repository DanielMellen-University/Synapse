//! Byte-level data for language model training.

mod dataset;
mod tokenizer;

pub use dataset::{Split, TextDataset};
pub use tokenizer::ByteTokenizer;

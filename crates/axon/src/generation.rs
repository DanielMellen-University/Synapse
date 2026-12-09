//! Generation requests and response data.

use serde::{Deserialize, Serialize};
use synapse::{
    TensorError,
    nn::{GptConfig, Sampling},
};

use crate::tokenizer;

/// Input to the text-generation endpoint.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GenerateRequest {
    pub prompt: String,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stream: bool,
}

impl GenerateRequest {
    /// Selects the same sampling mode that Synapse generation uses.
    pub fn sampling(&self) -> Sampling {
        match (self.temperature, self.top_k) {
            (None, None) => Sampling::Greedy,
            (temperature, top_k) => Sampling::Temperature {
                temperature: temperature.unwrap_or(1.0),
                top_k,
            },
        }
    }

    /// Tokenizes a nonempty prompt and checks the total context length.
    pub fn prompt_tokens(&self, config: GptConfig) -> Result<Vec<usize>, TensorError> {
        if self.prompt.is_empty() {
            return Err(TensorError::EmptyPrompt);
        }
        let length = self.prompt.len().saturating_add(self.max_tokens);
        if length > config.context_length {
            return Err(TensorError::ContextLength {
                length,
                max: config.context_length,
            });
        }
        let tokens = tokenizer::encode(&self.prompt);
        if let Some(&index) = tokens.iter().find(|&&token| token >= config.vocab_size) {
            return Err(TensorError::GatherIndex {
                index,
                rows: config.vocab_size,
            });
        }
        Ok(tokens)
    }
}

fn default_max_tokens() -> usize {
    16
}

/// A complete generated continuation.
#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct Generation {
    pub text: String,
    pub token_ids: Vec<usize>,
}

impl Generation {
    /// Renders a sequence of byte IDs as displayable UTF-8.
    pub fn from_tokens(token_ids: Vec<usize>) -> Option<Self> {
        let text = tokenizer::decode(&token_ids)?;
        Some(Self { text, token_ids })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_context_in_utf8_bytes() {
        let request: GenerateRequest =
            serde_json::from_str(r#"{"prompt":"é","max_tokens":3}"#).unwrap();
        let config = GptConfig {
            vocab_size: 256,
            context_length: 5,
            d_model: 4,
            heads: 1,
            layers: 1,
            mlp_ratio: 2,
            tie_embeddings: true,
        };
        assert_eq!(request.prompt_tokens(config).unwrap(), [195, 169]);
        assert!(matches!(
            request.prompt_tokens(GptConfig {
                context_length: 4,
                ..config
            }),
            Err(TensorError::ContextLength { length: 5, max: 4 })
        ));
    }
}

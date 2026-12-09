//! Byte-level prompt and continuation handling shared with Synapse.

use synapse::data::ByteTokenizer;

/// Encodes UTF-8 prompt text as one token per byte.
pub fn encode(prompt: &str) -> Vec<usize> {
    ByteTokenizer::encode(prompt.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_ascii_and_multibyte_prompt_like_synapse() {
        let prompt = "Café 🦀\n";
        assert_eq!(encode(prompt), ByteTokenizer::encode(prompt.as_bytes()));
        assert_eq!(encode(prompt).len(), prompt.len());
        assert!(encode("").is_empty());
    }
}

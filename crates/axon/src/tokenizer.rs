//! Byte-level prompt and continuation handling shared with Synapse.

use synapse::data::ByteTokenizer;

/// Encodes UTF-8 prompt text as one token per byte.
pub fn encode(prompt: &str) -> Vec<usize> {
    ByteTokenizer::encode(prompt.as_bytes())
}

/// Decodes byte token IDs. Returns `None` if an ID exceeds the byte vocabulary.
pub fn decode_bytes(tokens: &[usize]) -> Option<Vec<u8>> {
    ByteTokenizer::decode(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_ascii_and_multibyte_text_against_synapse() {
        let prompt = "Café 🦀\n";
        let tokens = encode(prompt);
        assert_eq!(decode_bytes(&tokens), ByteTokenizer::decode(&tokens));
        assert_eq!(decode_bytes(&tokens).as_deref(), Some(prompt.as_bytes()));
        assert_eq!(decode_bytes(&[256]), None);
    }

    #[test]
    fn encodes_ascii_and_multibyte_prompt_like_synapse() {
        let prompt = "Café 🦀\n";
        assert_eq!(encode(prompt), ByteTokenizer::encode(prompt.as_bytes()));
        assert_eq!(encode(prompt).len(), prompt.len());
        assert!(encode("").is_empty());
    }
}

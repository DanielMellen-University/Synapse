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

/// Renders decoded bytes as UTF-8, replacing invalid byte sequences.
pub fn decode(tokens: &[usize]) -> Option<String> {
    decode_bytes(tokens).map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
}

/// Decodes UTF-8 a byte at a time and retains incomplete characters between steps.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    /// Returns any text completed by this byte.
    pub fn push(&mut self, byte: u8) -> String {
        self.pending.push(byte);
        let mut text = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    text.push_str(valid);
                    self.pending.clear();
                    return text;
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    text.push_str(
                        std::str::from_utf8(&self.pending[..valid]).expect("valid UTF-8 prefix"),
                    );
                    let Some(invalid) = error.error_len() else {
                        self.pending.drain(..valid);
                        return text;
                    };
                    text.push('�');
                    self.pending.drain(..valid + invalid);
                }
            }
        }
    }

    /// Flushes a partial character at end of stream.
    pub fn finish(self) -> String {
        String::from_utf8_lossy(&self.pending).into_owned()
    }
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
    fn preserves_valid_text_and_replaces_invalid_generated_bytes() {
        assert_eq!(decode(&encode("Café 🦀")).as_deref(), Some("Café 🦀"));
        assert_eq!(decode(&[255, 120]).as_deref(), Some("�x"));
        assert_eq!(decode(&[256]), None);
    }

    #[test]
    fn streamed_decode_agrees_with_whole_continuation_decode() {
        for bytes in [
            &b"Caf\xc3\xa9"[..],
            b"\xf0\x9f\xa6\x80x",
            b"\xf0!\xff\xc3",
            b"\xe2\x82",
        ] {
            let mut decoder = StreamDecoder::default();
            let mut streamed = String::new();
            for byte in bytes {
                streamed.push_str(&decoder.push(*byte));
            }
            streamed.push_str(&decoder.finish());
            assert_eq!(streamed, String::from_utf8_lossy(bytes));
        }
    }

    #[test]
    fn encodes_ascii_and_multibyte_prompt_like_synapse() {
        let prompt = "Café 🦀\n";
        assert_eq!(encode(prompt), ByteTokenizer::encode(prompt.as_bytes()));
        assert_eq!(encode(prompt).len(), prompt.len());
        assert!(encode("").is_empty());
    }
}

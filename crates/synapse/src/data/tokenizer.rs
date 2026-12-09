/// A fixed vocabulary with one token per byte, including every byte of UTF-8.
#[derive(Clone, Copy, Debug, Default)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    pub const VOCAB_SIZE: usize = 256;

    /// Maps each byte to its token ID.
    pub fn encode(bytes: &[u8]) -> Vec<usize> {
        Self::tokens(bytes).collect()
    }

    pub(super) fn tokens(bytes: &[u8]) -> impl Iterator<Item = usize> {
        bytes.iter().copied().map(usize::from)
    }

    /// Returns the original bytes, or `None` when a token is outside the vocabulary.
    pub fn decode(tokens: &[usize]) -> Option<Vec<u8>> {
        tokens
            .iter()
            .map(|&token| u8::try_from(token).ok())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_all_byte_values_including_utf8() {
        let bytes: Vec<_> = (0..=u8::MAX).collect();
        let tokens = ByteTokenizer::encode(&bytes);
        assert_eq!(tokens, (0..ByteTokenizer::VOCAB_SIZE).collect::<Vec<_>>());
        assert_eq!(ByteTokenizer::decode(&tokens).unwrap(), bytes);

        let text = "Café";
        let tokens = ByteTokenizer::encode(text.as_bytes());
        assert_eq!(tokens, [67, 97, 102, 195, 169]);
        assert_eq!(ByteTokenizer::decode(&tokens).unwrap(), text.as_bytes());
        assert_eq!(ByteTokenizer::decode(&[ByteTokenizer::VOCAB_SIZE]), None);
    }
}

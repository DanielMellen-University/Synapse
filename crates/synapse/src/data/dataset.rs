use std::{fs, io, path::Path};

/// A contiguous partition of a text corpus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Validation,
}

/// An in-memory byte corpus with a held-out suffix for validation.
#[derive(Debug)]
pub struct TextDataset {
    bytes: Vec<u8>,
    split_at: usize,
}

impl TextDataset {
    /// Reads the entire file and holds out the last tenth of its bytes.
    pub fn from_file(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::from_bytes(fs::read(path)?)
    }

    /// Holds out the last tenth of the corpus, rounded down to a whole byte.
    /// Both splits must have at least two bytes for next-token prediction.
    pub fn from_bytes(bytes: Vec<u8>) -> io::Result<Self> {
        let validation = bytes.len() / 10;
        if validation < 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "text corpus needs at least 20 bytes for a train and validation split",
            ));
        }
        Ok(Self {
            split_at: bytes.len() - validation,
            bytes,
        })
    }

    pub(crate) fn fingerprint(&self) -> u64 {
        // FNV-1a over the original bytes, including the validation suffix.
        self.bytes
            .iter()
            .fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            })
    }

    /// Returns the bytes belonging to a single split.
    pub fn bytes(&self, split: Split) -> &[u8] {
        match split {
            Split::Train => &self.bytes[..self.split_at],
            Split::Validation => &self.bytes[self.split_at..],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_is_a_disjoint_suffix() {
        let corpus: Vec<_> = (0..29).collect();
        let dataset = TextDataset::from_bytes(corpus.clone()).unwrap();
        assert_eq!(dataset.bytes(Split::Train), &corpus[..27]);
        assert_eq!(dataset.bytes(Split::Validation), &corpus[27..]);
        assert!(TextDataset::from_bytes(vec![0; 19]).is_err());
    }
}

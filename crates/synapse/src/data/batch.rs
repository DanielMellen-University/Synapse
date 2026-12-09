use std::io;

use super::{ByteTokenizer, Split, TextDataset};
use crate::rng::SplitMix64;

/// Row-major next-token inputs and targets with shape `[batch_size, sequence_length]`.
#[derive(Debug, PartialEq, Eq)]
pub struct Batch {
    pub inputs: Vec<usize>,
    pub targets: Vec<i64>,
}

/// Samples independent windows with replacement from one dataset split.
#[derive(Clone, Copy, Debug)]
pub struct BatchSampler(SplitMix64);

impl BatchSampler {
    /// Creates a sampler from a seed, or continues one from a saved state.
    pub fn new(seed: u64) -> Self {
        Self(SplitMix64(seed))
    }

    /// Returns the RNG state needed to reproduce the next batch.
    pub fn state(&self) -> u64 {
        self.0.state()
    }

    /// Samples windows with targets shifted by one byte within the same split.
    pub fn batch(
        &mut self,
        dataset: &TextDataset,
        split: Split,
        batch_size: usize,
        sequence_length: usize,
    ) -> io::Result<Batch> {
        let bytes = dataset.bytes(split);
        let windows = window_count(bytes, sequence_length)?;
        let tokens = batch_size
            .checked_mul(sequence_length)
            .filter(|&tokens| tokens != 0)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "invalid batch dimensions")
            })?;
        let mut inputs = Vec::new();
        let mut targets = Vec::new();
        inputs.try_reserve_exact(tokens).map_err(io::Error::other)?;
        targets
            .try_reserve_exact(tokens)
            .map_err(io::Error::other)?;
        for _ in 0..batch_size {
            let start = self.0.index(windows);
            let end = start + sequence_length;
            inputs.extend(ByteTokenizer::tokens(&bytes[start..end]));
            targets.extend(bytes[start + 1..=end].iter().copied().map(i64::from));
        }
        Ok(Batch { inputs, targets })
    }
}

pub(crate) fn window_count(bytes: &[u8], sequence_length: usize) -> io::Result<usize> {
    if sequence_length == 0 || sequence_length >= bytes.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "sequence length {sequence_length} needs at least one more byte in a split of length {}",
                bytes.len()
            ),
        ));
    }
    Ok(bytes.len() - sequence_length)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_are_seeded_and_resume_at_the_next_window() {
        let dataset = TextDataset::from_bytes((0..100).collect()).unwrap();
        let mut sampler = BatchSampler::new(7);
        let mut repeated = BatchSampler::new(7);
        for split in [Split::Train, Split::Validation] {
            let first = sampler.batch(&dataset, split, 4, 3).unwrap();
            assert_eq!(first, repeated.batch(&dataset, split, 4, 3).unwrap());
            let mut restored = BatchSampler::new(sampler.state());
            let next = sampler.batch(&dataset, split, 4, 3).unwrap();
            assert_eq!(next, restored.batch(&dataset, split, 4, 3).unwrap());
            assert_eq!(next, repeated.batch(&dataset, split, 4, 3).unwrap());
            assert_ne!(first, next);
            let split_bytes = dataset.bytes(split);
            for (inputs, targets) in next
                .inputs
                .as_chunks::<3>()
                .0
                .iter()
                .zip(next.targets.as_chunks::<3>().0.iter())
            {
                let (inputs, targets) = (inputs.as_slice(), targets.as_slice());
                let start = inputs[0] - usize::from(split_bytes[0]);
                assert_eq!(
                    inputs,
                    ByteTokenizer::encode(&split_bytes[start..start + 3])
                );
                assert_eq!(
                    targets,
                    split_bytes[start + 1..start + 4]
                        .iter()
                        .copied()
                        .map(i64::from)
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn the_only_window_can_use_the_last_byte_as_a_target() {
        let dataset = TextDataset::from_bytes((0..30).collect()).unwrap();
        let mut sampler = BatchSampler::new(0);
        let batch = sampler.batch(&dataset, Split::Validation, 2, 2).unwrap();
        assert_eq!(batch.inputs, [27, 28, 27, 28]);
        assert_eq!(batch.targets, [28, 29, 28, 29]);
        let state = sampler.state();
        for (size, length) in [(0, 1), (1, 0), (1, 3), (usize::MAX, 2)] {
            assert!(
                sampler
                    .batch(&dataset, Split::Validation, size, length)
                    .is_err()
            );
            assert_eq!(sampler.state(), state);
        }
    }
}

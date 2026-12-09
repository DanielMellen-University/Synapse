use crate::TensorError;
use crate::rng::SplitMix64;

/// How GPT selects a token from the final row of logits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sampling {
    /// Select the highest logit, breaking ties by the lowest token ID.
    Greedy,
    /// Draw from softmax with positive finite temperature and optional top-k restriction.
    Temperature {
        temperature: f32,
        top_k: Option<usize>,
    },
}

/// Stateful token selection for one generation request.
pub struct TokenSampler {
    sampling: Sampling,
    vocab_size: usize,
    rng: SplitMix64,
}

impl TokenSampler {
    /// Validates selection settings and initializes the request's random state.
    pub fn new(sampling: Sampling, vocab_size: usize, seed: u64) -> Result<Self, TensorError> {
        sampling.validate(vocab_size)?;
        if vocab_size == 0 {
            return Err(TensorError::ClassShape { shape: vec![0] });
        }
        Ok(Self {
            sampling,
            vocab_size,
            rng: SplitMix64(seed),
        })
    }

    /// Selects the next token from one complete row of vocabulary logits.
    pub fn next_token(&mut self, logits: &[f32]) -> Result<usize, TensorError> {
        if logits.len() != self.vocab_size {
            return Err(TensorError::DataLength {
                expected: self.vocab_size,
                actual: logits.len(),
            });
        }
        if let Some(token) = logits.iter().position(|value| !value.is_finite()) {
            return Err(TensorError::NonFiniteLogit { token });
        }
        Ok(self.sampling.select(logits, &mut self.rng))
    }
}

impl Sampling {
    pub(super) fn validate(self, vocab_size: usize) -> Result<(), TensorError> {
        if let Self::Temperature { temperature, top_k } = self {
            if !temperature.is_finite() || temperature <= 0.0 {
                return Err(TensorError::InvalidTemperature);
            }
            if let Some(top_k) = top_k
                && (top_k == 0 || top_k > vocab_size)
            {
                return Err(TensorError::InvalidTopK { top_k, vocab_size });
            }
        }
        Ok(())
    }

    pub(super) fn select(self, logits: &[f32], rng: &mut SplitMix64) -> usize {
        match self {
            Self::Greedy => greedy_token(logits),
            Self::Temperature { temperature, top_k } => sample(logits, temperature, top_k, rng),
        }
    }
}

fn greedy_token(logits: &[f32]) -> usize {
    let mut best = 0;
    for (token, &value) in logits.iter().enumerate().skip(1) {
        if value > logits[best] {
            best = token;
        }
    }
    best
}

fn sample(logits: &[f32], temperature: f32, top_k: Option<usize>, rng: &mut SplitMix64) -> usize {
    let mut candidates: Vec<_> = logits.iter().copied().enumerate().collect();
    if let Some(top_k) = top_k {
        candidates.sort_unstable_by(|(left_id, left), (right_id, right)| {
            right
                .partial_cmp(left)
                .expect("sampling logits are finite")
                .then_with(|| left_id.cmp(right_id))
        });
        candidates.truncate(top_k);
    }
    let maximum = f64::from(logits[greedy_token(logits)]);
    let weights: Vec<_> = candidates
        .iter()
        .map(|(_, value)| ((f64::from(*value) - maximum) / f64::from(temperature)).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let unit = (rng.next_u64() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64);
    let mut remaining = unit * total;
    for (&(token, _), weight) in candidates.iter().zip(weights) {
        if remaining < weight {
            return token;
        }
        remaining -= weight;
    }
    // Roundoff at the upper edge can exhaust the sum.
    greedy_token(logits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_respects_top_k_and_breaks_cutoff_ties_by_token_id() {
        let logits = [-100.0, 2.0, 3.0, 2.0, 0.0];
        let mut rng = SplitMix64(19);
        let draws: Vec<_> = (0..16)
            .map(|_| sample(&logits, 1.0, Some(2), &mut rng))
            .collect();
        assert!(draws.iter().all(|&id| id == 1 || id == 2));
        assert!(draws.contains(&1));
        assert!(draws.contains(&2));
        assert_eq!(sample(&logits, 1.0, Some(1), &mut rng), 2);
    }

    #[test]
    fn temperature_changes_draws_and_extreme_finite_logits_remain_sampleable() {
        let logits = [0.0, 1.0];
        let best_count = |temperature| {
            let mut rng = SplitMix64(29);
            (0..64)
                .filter(|_| sample(&logits, temperature, None, &mut rng) == 1)
                .count()
        };
        assert_eq!(best_count(0.01), 64);
        assert!(best_count(10.0) < 48);
        assert_eq!(
            sample(
                &[-f32::MAX, f32::MAX],
                f32::MIN_POSITIVE,
                None,
                &mut SplitMix64(7)
            ),
            1,
        );
    }
}

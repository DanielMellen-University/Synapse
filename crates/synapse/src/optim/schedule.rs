use std::f64::consts::PI;

use super::{OptimizerError, nonnegative};

/// A linear warmup from zero followed by cosine decay to a minimum learning rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarmupCosine {
    peak: f32,
    minimum: f32,
    warmup_steps: u64,
    decay_steps: u64,
}

impl WarmupCosine {
    /// Creates a schedule with nonnegative rates, `minimum <= peak`, and positive decay length.
    /// A zero warmup length starts at the peak.
    pub fn new(
        peak: f32,
        minimum: f32,
        warmup_steps: u64,
        decay_steps: u64,
    ) -> Result<Self, OptimizerError> {
        nonnegative("peak learning rate", peak)?;
        nonnegative("minimum learning rate", minimum)?;
        if minimum > peak {
            return Err(OptimizerError::InvalidOption {
                name: "minimum learning rate",
                value: minimum,
            });
        }
        if decay_steps == 0 {
            return Err(OptimizerError::EmptyDecay);
        }
        Ok(Self {
            peak,
            minimum,
            warmup_steps,
            decay_steps,
        })
    }

    pub(crate) fn parts(self) -> (f32, f32, u64, u64) {
        (self.peak, self.minimum, self.warmup_steps, self.decay_steps)
    }

    /// Returns the rate for a zero-based step. The rate reaches the peak at
    /// `warmup_steps`, then reaches the minimum after `decay_steps` more steps
    /// and stays there.
    pub fn learning_rate(&self, step: u64) -> f32 {
        let peak = f64::from(self.peak);
        if step < self.warmup_steps {
            return (peak * (step as f64 / self.warmup_steps as f64)) as f32;
        }

        let elapsed = step - self.warmup_steps;
        if elapsed >= self.decay_steps {
            return self.minimum;
        }
        let phase = PI * (elapsed as f64 / self.decay_steps as f64);
        let blend = 0.5 * (1.0 + phase.cos());
        let minimum = f64::from(self.minimum);
        (minimum + (peak - minimum) * blend) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warms_up_linearly_then_decays_to_the_minimum() {
        let schedule = WarmupCosine::new(0.25, 0.125, 4, 4).unwrap();
        for (step, rate) in [
            (0, 0.0),
            (1, 0.0625),
            (3, 0.1875),
            (4, 0.25),
            (6, 0.1875),
            (8, 0.125),
            (9, 0.125),
        ] {
            assert_eq!(schedule.learning_rate(step), rate);
        }
        let before_half = 0.125 + 0.125 * (1.0 + 0.5f32.sqrt()) / 2.0;
        let after_half = 0.125 + 0.125 * (1.0 - 0.5f32.sqrt()) / 2.0;
        assert!((schedule.learning_rate(5) - before_half).abs() < 1e-7);
        assert!((schedule.learning_rate(7) - after_half).abs() < 1e-7);
    }

    #[test]
    fn supports_zero_warmup_and_long_step_ranges() {
        let schedule = WarmupCosine::new(1.0, 0.0, 0, 8).unwrap();
        assert_eq!(schedule.learning_rate(0), 1.0);
        assert_eq!(schedule.learning_rate(u64::MAX), 0.0);
        let schedule = WarmupCosine::new(1.0, 0.0, u64::MAX - 1, 2).unwrap();
        assert_eq!(schedule.learning_rate(u64::MAX), 0.5);
    }

    #[test]
    fn rejects_invalid_schedule_options() {
        assert_eq!(
            WarmupCosine::new(1.0, 0.0, 1, 0),
            Err(OptimizerError::EmptyDecay)
        );
        for (peak, minimum) in [
            (-1.0, 0.0),
            (1.0, -1.0),
            (1.0, 2.0),
            (f32::INFINITY, 0.0),
            (1.0, f32::NAN),
        ] {
            assert!(matches!(
                WarmupCosine::new(peak, minimum, 1, 1),
                Err(OptimizerError::InvalidOption { .. })
            ));
        }
    }
}

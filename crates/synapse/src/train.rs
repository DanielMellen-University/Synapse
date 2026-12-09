//! CPU training and checkpoints for the byte-level GPT.

use std::{error::Error, fmt, io, time::Instant};

use crate::{
    Tensor, TensorError,
    data::{BatchSampler, ByteTokenizer, Split, TextDataset, window_count},
    nn::{Gpt, Module, cross_entropy},
    no_grad,
    optim::{AdamW, AdamWConfig, Optimizer, OptimizerError, WarmupCosine, clip_grad_norm},
};

mod checkpoint;

pub use checkpoint::Checkpoint;

/// Settings that govern each GPT optimizer update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainConfig {
    pub batch_size: usize,
    /// Number of equally sized batches averaged before each update.
    pub accumulation_steps: usize,
    pub max_grad_norm: f32,
    pub schedule: WarmupCosine,
}

/// Measurements from one completed optimizer update.
#[derive(Clone, Copy, Debug)]
pub struct StepMetrics {
    /// Number of completed updates, including this one.
    pub step: u64,
    pub loss: f64,
    pub learning_rate: f32,
    /// Input tokens per second including the optimizer update.
    pub tokens_per_second: f64,
}

/// An error while configuring, running, or restoring training.
#[derive(Debug)]
pub enum TrainError {
    Io(io::Error),
    Tensor(TensorError),
    Optimizer(OptimizerError),
    InvalidConfig(&'static str),
    NonFiniteLoss,
    StepOverflow,
}

impl fmt::Display for TrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => error.fmt(f),
            Self::Tensor(error) => error.fmt(f),
            Self::Optimizer(error) => error.fmt(f),
            Self::InvalidConfig(message) => f.write_str(message),
            Self::NonFiniteLoss => f.write_str("loss is not finite"),
            Self::StepOverflow => f.write_str("training step counter overflow"),
        }
    }
}

impl Error for TrainError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Tensor(error) => Some(error),
            Self::Optimizer(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for TrainError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<TensorError> for TrainError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

impl From<OptimizerError> for TrainError {
    fn from(error: OptimizerError) -> Self {
        Self::Optimizer(error)
    }
}

/// A CPU trainer for GPT next-byte prediction.
#[derive(Debug)]
pub struct Trainer<'a> {
    dataset: &'a TextDataset,
    model: Gpt,
    optimizer: AdamW,
    config: TrainConfig,
    sampler: BatchSampler,
    completed_steps: u64,
}

impl<'a> Trainer<'a> {
    /// Starts training on the given corpus and initializes the batch RNG.
    pub fn new(
        dataset: &'a TextDataset,
        model: Gpt,
        config: TrainConfig,
        optimizer: AdamWConfig,
        seed: u64,
    ) -> Result<Self, TrainError> {
        let trainer = Self {
            dataset,
            model,
            optimizer: AdamW::new(optimizer)?,
            config,
            sampler: BatchSampler::new(seed),
            completed_steps: 0,
        };
        trainer.validate_config()?;
        Ok(trainer)
    }

    pub fn model(&self) -> &Gpt {
        &self.model
    }

    pub fn config(&self) -> TrainConfig {
        self.config
    }

    pub fn completed_steps(&self) -> u64 {
        self.completed_steps
    }

    /// Runs one AdamW update after averaging and clipping the batch gradients.
    pub fn step(&mut self) -> Result<StepMetrics, TrainError> {
        let next_step = self
            .completed_steps
            .checked_add(1)
            .ok_or(TrainError::StepOverflow)?;
        let start = Instant::now();
        let learning_rate = self.config.schedule.learning_rate(self.completed_steps);
        let mut sampler = self.sampler;
        self.model.zero_grad();

        let mut loss = 0.0;
        let accumulation = self.config.accumulation_steps;
        let gradient_seed = Tensor::scalar(1.0 / accumulation as f32);
        for _ in 0..accumulation {
            let batch_loss = self.batch_loss(Split::Train, &mut sampler)?;
            loss += f64::from(loss_value(&batch_loss)?);
            batch_loss.backward_with(&gradient_seed)?;
        }
        clip_grad_norm(&self.model.parameters(), self.config.max_grad_norm)?;
        self.optimizer.set_learning_rate(learning_rate)?;
        self.optimizer.step(self.model.named_parameters_mut())?;

        self.sampler = sampler;
        self.completed_steps = next_step;
        let tokens = self.config.batch_size * self.model.config().context_length * accumulation;
        let elapsed = start.elapsed().as_secs_f64().max(f64::EPSILON);
        Ok(StepMetrics {
            step: next_step,
            loss: loss / accumulation as f64,
            learning_rate,
            tokens_per_second: tokens as f64 / elapsed,
        })
    }

    /// Averages a seeded set of held-out batches without modifying training state.
    pub fn validation_loss(&self, batches: usize, seed: u64) -> Result<f64, TrainError> {
        if batches == 0 {
            return Err(TrainError::InvalidConfig(
                "validation needs at least one batch",
            ));
        }
        let mut sampler = BatchSampler::new(seed);
        no_grad(|| {
            let mut total = 0.0;
            for _ in 0..batches {
                total += f64::from(loss_value(
                    &self.batch_loss(Split::Validation, &mut sampler)?,
                )?);
            }
            Ok(total / batches as f64)
        })
    }

    fn batch_loss(&self, split: Split, sampler: &mut BatchSampler) -> Result<Tensor, TrainError> {
        let sequence = self.model.config().context_length;
        let batch_size = self.config.batch_size;
        let batch = sampler.batch(self.dataset, split, batch_size, sequence)?;
        let logits = self
            .model
            .forward_batch(&batch.inputs, batch_size, sequence)?;
        Ok(cross_entropy(&logits, &batch.targets, None)?)
    }

    fn validate_config(&self) -> Result<(), TrainError> {
        let model = self.model.config();
        if model.vocab_size != ByteTokenizer::VOCAB_SIZE {
            return Err(TrainError::InvalidConfig(
                "byte training requires a vocabulary of 256",
            ));
        }
        if self
            .config
            .batch_size
            .checked_mul(model.context_length)
            .and_then(|tokens| tokens.checked_mul(self.config.accumulation_steps))
            .is_none_or(|tokens| tokens == 0)
        {
            return Err(TrainError::InvalidConfig(
                "invalid batch size or accumulation count",
            ));
        }
        if !self.config.max_grad_norm.is_finite() || self.config.max_grad_norm < 0.0 {
            return Err(TrainError::InvalidConfig(
                "maximum gradient norm must be finite and nonnegative",
            ));
        }
        for split in [Split::Train, Split::Validation] {
            window_count(self.dataset.bytes(split), model.context_length)?;
        }
        Ok(())
    }
}

fn loss_value(loss: &Tensor) -> Result<f32, TrainError> {
    let value = loss.get(&[])?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(TrainError::NonFiniteLoss)
    }
}

//! A continuous batch worker that owns an inference model.

use std::{
    error::Error,
    fmt, io,
    num::NonZeroUsize,
    sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use synapse::{
    TensorError,
    data::ByteTokenizer,
    nn::{GptCache, GptConfig, TokenSampler},
};

use crate::{
    Model,
    generation::{GenerateRequest, Generation},
};

/// Why a generation request could not complete.
#[derive(Debug)]
pub enum GenerateError {
    Invalid(TensorError),
    Inference(TensorError),
    TokenLimit { max: usize },
    QueueFull,
    Timeout,
    Stopped,
}

impl fmt::Display for GenerateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(error) | Self::Inference(error) => error.fmt(f),
            Self::TokenLimit { max } => write!(f, "max_tokens exceeds the server limit of {max}"),
            Self::Timeout => f.write_str("generation deadline exceeded"),
            Self::QueueFull => f.write_str("generation queue is full"),
            Self::Stopped => f.write_str("generation worker stopped"),
        }
    }
}

impl Error for GenerateError {}

/// Upper bounds for the generation worker.
#[derive(Clone, Copy, Debug)]
pub struct EngineLimits {
    pub batch_size: NonZeroUsize,
    pub queue_size: NonZeroUsize,
    pub max_tokens: usize,
    pub timeout: Duration,
}

impl Default for EngineLimits {
    fn default() -> Self {
        Self {
            batch_size: NonZeroUsize::new(4).unwrap(),
            queue_size: NonZeroUsize::new(32).unwrap(),
            max_tokens: 128,
            timeout: Duration::from_secs(30),
        }
    }
}

/// A lightweight handle used by callers to queue generation requests.
#[derive(Clone)]
pub struct Engine {
    sender: SyncSender<Waiting>,
    config: GptConfig,
    max_tokens: usize,
    timeout: Duration,
}

impl Engine {
    /// Starts an inference worker. Dropping all handles lets the worker drain and exit.
    pub fn spawn(
        model: Model,
        batch_size: NonZeroUsize,
        queue_size: NonZeroUsize,
    ) -> io::Result<(Self, JoinHandle<()>)> {
        Self::with_limits(
            model,
            EngineLimits {
                batch_size,
                queue_size,
                ..EngineLimits::default()
            },
        )
    }

    /// Starts the inference worker with explicit queue and token limits.
    pub fn with_limits(model: Model, limits: EngineLimits) -> io::Result<(Self, JoinHandle<()>)> {
        let config = model.config();
        if config.vocab_size != ByteTokenizer::VOCAB_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Axon requires a Synapse byte vocabulary",
            ));
        }
        let (sender, receiver) = mpsc::sync_channel(limits.queue_size.get());
        let worker = thread::Builder::new()
            .name("axon-inference".into())
            .spawn(move || {
                Batch {
                    model,
                    active: Vec::new(),
                    free: Vec::new(),
                }
                .run(receiver, limits.batch_size.get());
            })?;
        Ok((
            Self {
                sender,
                config,
                max_tokens: limits.max_tokens,
                timeout: limits.timeout,
            },
            worker,
        ))
    }

    /// Validates a request and queues it without blocking on capacity.
    pub fn submit(&self, request: GenerateRequest) -> Result<Ticket, GenerateError> {
        if request.max_tokens > self.max_tokens {
            return Err(GenerateError::TokenLimit {
                max: self.max_tokens,
            });
        }
        let input = request
            .prompt_tokens(self.config)
            .map_err(GenerateError::Invalid)?;
        let sampler = TokenSampler::new(request.sampling(), self.config.vocab_size, request.seed)
            .map_err(GenerateError::Invalid)?;
        let deadline = Instant::now()
            .checked_add(self.timeout)
            .ok_or(GenerateError::Timeout)?;
        let (output, events) = mpsc::channel();
        let remaining = request.max_tokens;
        if remaining != 0 {
            let job = Waiting {
                input,
                sampler,
                remaining,
                output,
            };
            self.sender.try_send(job).map_err(|error| match error {
                TrySendError::Full(_) => GenerateError::QueueFull,
                TrySendError::Disconnected(_) => GenerateError::Stopped,
            })?;
        }
        Ok(Ticket {
            events,
            remaining,
            deadline,
        })
    }
}

/// Delivers a request's tokens as they are selected by the worker.
pub struct Ticket {
    events: Receiver<Result<usize, TensorError>>,
    deadline: Instant,
    remaining: usize,
}

impl Ticket {
    /// Waits for all continuation tokens, then decodes them as text.
    pub fn finish(self) -> Result<Generation, GenerateError> {
        let tokens = self.collect::<Result<Vec<_>, _>>()?;
        Generation::from_tokens(tokens).ok_or(GenerateError::Stopped)
    }
}

impl Iterator for Ticket {
    type Item = Result<usize, GenerateError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let outcome = match self.deadline.checked_duration_since(Instant::now()) {
            Some(remaining) => self.events.recv_timeout(remaining),
            None => Err(RecvTimeoutError::Timeout),
        };
        match outcome {
            Ok(Ok(token)) => {
                self.remaining -= 1;
                Some(Ok(token))
            }
            result => {
                self.remaining = 0;
                Some(Err(match result {
                    Ok(Err(error)) => GenerateError::Inference(error),
                    Err(RecvTimeoutError::Timeout) => GenerateError::Timeout,
                    Err(RecvTimeoutError::Disconnected) => GenerateError::Stopped,
                    Ok(Ok(_)) => unreachable!(),
                }))
            }
        }
    }
}

struct Waiting {
    input: Vec<usize>,
    sampler: TokenSampler,
    remaining: usize,
    output: Sender<Result<usize, TensorError>>,
}

struct Active {
    job: Waiting,
    cache: GptCache,
}

struct Batch {
    model: Model,
    active: Vec<Active>,
    free: Vec<GptCache>,
}

impl Batch {
    fn run(mut self, queue: Receiver<Waiting>, capacity: usize) {
        loop {
            if self.active.is_empty() {
                let Ok(job) = queue.recv() else {
                    return;
                };
                self.admit(job);
            }
            while self.active.len() < capacity {
                let Ok(job) = queue.try_recv() else {
                    break;
                };
                self.admit(job);
            }
            self.step();
        }
    }

    fn admit(&mut self, job: Waiting) {
        self.active.push(Active {
            job,
            cache: self
                .free
                .pop()
                .unwrap_or_else(|| self.model.gpt().new_cache()),
        });
    }

    fn step(&mut self) {
        let mut segments: Vec<_> = self
            .active
            .iter_mut()
            .map(|active| (active.job.input.as_slice(), &mut active.cache))
            .collect();
        let vocab_size = self.model.config().vocab_size;
        let logits = self.model.gpt().forward_cached_batch(&mut segments);
        let mut offset = 0;
        let mut index = 0;
        while index < self.active.len() {
            let job = &mut self.active[index].job;
            offset += job.input.len() * vocab_size;
            let token = logits.as_ref().map_err(Clone::clone).and_then(|logits| {
                let rows = logits.as_slice().expect("dense GPT logits");
                job.sampler.next_token(&rows[offset - vocab_size..offset])
            });
            let next = token.as_ref().ok().copied();
            let delivered = job.output.send(token).is_ok();
            job.remaining -= 1;
            if let Some(token) = next.filter(|_| delivered && job.remaining != 0) {
                job.input.clear();
                job.input.push(token);
                index += 1;
            } else {
                let mut cache = self.active.remove(index).cache;
                cache.clear();
                self.free.push(cache);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synapse::nn::{Gpt, Sampling};

    const CONFIG: GptConfig = GptConfig {
        vocab_size: 256,
        context_length: 12,
        d_model: 8,
        heads: 2,
        layers: 2,
        mlp_ratio: 2,
        tie_embeddings: true,
    };

    fn job(input: &[usize], remaining: usize) -> (Waiting, Ticket) {
        let (output, events) = mpsc::channel();
        (
            Waiting {
                input: input.to_vec(),
                sampler: TokenSampler::new(Sampling::Greedy, CONFIG.vocab_size, 1).unwrap(),
                remaining,
                output,
            },
            Ticket {
                events,
                remaining,
                deadline: Instant::now() + Duration::from_secs(2),
            },
        )
    }

    #[test]
    fn a_ticket_cannot_continue_past_its_deadline() {
        let (_waiting, mut ticket) = job(&[1], 2);
        ticket.deadline = Instant::now();
        assert!(matches!(ticket.next(), Some(Err(GenerateError::Timeout))));
        assert!(ticket.next().is_none());
    }

    #[test]
    fn reuses_a_finished_slot_without_appending_to_its_old_history() {
        let gpt = Gpt::new(CONFIG, 19).unwrap();
        let expected = gpt.generate_greedy(&[23, 57, 9], 2).unwrap();
        let mut batch = Batch {
            model: Model::from_gpt(gpt),
            active: Vec::new(),
            free: Vec::new(),
        };
        let (first, _ticket) = job(&[94, 17, 66, 5], 1);
        batch.admit(first);
        batch.step();
        assert_eq!(batch.free.len(), 1);
        let (second, ticket) = job(&[23, 57, 9], 2);
        batch.admit(second);
        assert!(batch.free.is_empty());
        assert!(batch.active[0].cache.is_empty());
        batch.step();
        batch.step();
        assert_eq!(ticket.finish().unwrap().token_ids, expected);
        assert_eq!(batch.free.len(), 1);
    }

    #[test]
    fn newly_waiting_request_runs_alongside_an_existing_sequence() {
        let gpt = Gpt::new(CONFIG, 19).unwrap();
        let first_prompt = [1, 4];
        let second_prompt = [90, 0, 6];
        let first_expected = gpt.generate_greedy(&first_prompt, 4).unwrap();
        let second_expected = gpt.generate_greedy(&second_prompt, 2).unwrap();
        let mut batch = Batch {
            model: Model::from_gpt(gpt),
            active: Vec::new(),
            free: Vec::new(),
        };
        let (first, mut first_tokens) = job(&first_prompt, 4);
        batch.admit(first);
        batch.step();
        assert_eq!(
            first_tokens.events.try_recv().unwrap().unwrap(),
            first_expected[0]
        );
        first_tokens.remaining -= 1;

        let (second, mut second_tokens) = job(&second_prompt, 2);
        batch.admit(second);
        batch.step();
        assert_eq!(
            first_tokens.events.try_recv().unwrap().unwrap(),
            first_expected[1]
        );
        assert_eq!(
            second_tokens.events.try_recv().unwrap().unwrap(),
            second_expected[0]
        );
        first_tokens.remaining -= 1;
        second_tokens.remaining -= 1;
        batch.step();
        assert_eq!(batch.active.len(), 1);
        batch.step();
        assert!(batch.active.is_empty());
        assert_eq!(
            first_tokens.finish().unwrap().token_ids,
            first_expected[2..]
        );
        assert_eq!(
            second_tokens.finish().unwrap().token_ids,
            second_expected[1..]
        );
    }
}

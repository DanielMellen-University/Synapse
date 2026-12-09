use std::{error::Error, ffi::OsString, io, path::PathBuf, str::FromStr};

use synapse::{
    data::{ByteTokenizer, TextDataset},
    nn::{Gpt, GptConfig},
    optim::{AdamWConfig, WarmupCosine},
    train::{TrainConfig, Trainer},
};

const HELP: &str = "Usage
  synapse train <corpus> <checkpoint> [--steps N] [--eval-every N]
                [--seed N] [--batch-size N] [--accumulation N]

Train a byte-level GPT on a text file. The last tenth of the file is held out.
Defaults are 32 steps, validation every 8 steps, seed 47, batch size 2, and
one batch per update.
";

const MODEL: GptConfig = GptConfig {
    vocab_size: ByteTokenizer::VOCAB_SIZE,
    context_length: 32,
    d_model: 192,
    heads: 6,
    layers: 3,
    mlp_ratio: 4,
    tie_embeddings: true,
};
const VALIDATION_BATCHES: usize = 4;
const VALIDATION_SEED: u64 = 17;

struct TrainArgs {
    corpus: PathBuf,
    checkpoint: PathBuf,
    steps: u64,
    eval_every: u64,
    seed: Option<u64>,
    batch_size: Option<usize>,
    accumulation: Option<usize>,
}

impl TrainArgs {
    fn parse(mut args: impl Iterator<Item = OsString>) -> io::Result<Self> {
        let mut options = Self {
            corpus: PathBuf::from(required(args.next(), "corpus path")?),
            checkpoint: PathBuf::from(required(args.next(), "checkpoint path")?),
            steps: 32,
            eval_every: 8,
            seed: None,
            batch_size: None,
            accumulation: None,
        };
        while let Some(flag) = args.next() {
            match flag.to_str() {
                Some("--steps") => options.steps = number(args.next(), "--steps")?,
                Some("--eval-every") => options.eval_every = number(args.next(), "--eval-every")?,
                Some("--seed") => options.seed = Some(number(args.next(), "--seed")?),
                Some("--batch-size") => {
                    options.batch_size = Some(number(args.next(), "--batch-size")?)
                }
                Some("--accumulation") => {
                    options.accumulation = Some(number(args.next(), "--accumulation")?)
                }
                _ => return Err(invalid(format!("unknown train option {flag:?}"))),
            }
        }
        if options.eval_every == 0 {
            return Err(invalid("--eval-every must be positive"));
        }
        Ok(options)
    }

    fn trainer<'a>(&self, dataset: &'a TextDataset) -> Result<Trainer<'a>, Box<dyn Error>> {
        let seed = self.seed.unwrap_or(47);
        Ok(Trainer::new(
            dataset,
            Gpt::new(MODEL, seed)?,
            TrainConfig {
                batch_size: self.batch_size.unwrap_or(2),
                accumulation_steps: self.accumulation.unwrap_or(1),
                max_grad_norm: 1.0,
                schedule: WarmupCosine::new(0.001, 0.0001, 2, 30)?,
            },
            AdamWConfig::default(),
            seed,
        )?)
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("synapse: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    match args.next() {
        Some(command) if command == "train" => train(TrainArgs::parse(args)?),
        Some(command) if command != "--help" && command != "-h" && command != "help" => {
            Err(invalid(format!("unknown command {command:?}; see synapse --help")).into())
        }
        _ => {
            print!("{HELP}");
            Ok(())
        }
    }
}

fn train(args: TrainArgs) -> Result<(), Box<dyn Error>> {
    let dataset = TextDataset::from_file(&args.corpus)
        .map_err(|error| format!("could not load {}: {error}", args.corpus.display()))?;
    let mut trainer = args.trainer(&dataset)?;
    println!("parameters={}", trainer.model().config().parameter_count()?);
    log_validation(&trainer)?;
    while trainer.completed_steps() < args.steps {
        let metrics = trainer.step()?;
        println!(
            "step={} loss={:.6} lr={:.6} tokens/sec={:.0}",
            metrics.step, metrics.loss, metrics.learning_rate, metrics.tokens_per_second
        );
        if metrics.step % args.eval_every == 0 || metrics.step == args.steps {
            log_validation(&trainer)?;
        }
    }
    trainer
        .save_checkpoint(&args.checkpoint)
        .map_err(|error| format!("could not save {}: {error}", args.checkpoint.display()))?;
    println!("saved checkpoint {}", args.checkpoint.display());
    Ok(())
}

fn log_validation(trainer: &Trainer<'_>) -> Result<(), Box<dyn Error>> {
    let loss = trainer.validation_loss(VALIDATION_BATCHES, VALIDATION_SEED)?;
    println!(
        "step={} validation_loss={loss:.6}",
        trainer.completed_steps()
    );
    Ok(())
}

fn required(value: Option<OsString>, label: &str) -> io::Result<OsString> {
    value.ok_or_else(|| invalid(format!("missing {label}; see synapse --help")))
}

fn number<T: FromStr>(value: Option<OsString>, label: &str) -> io::Result<T> {
    required(value, label)?
        .to_str()
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| invalid(format!("{label} needs a valid integer")))
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

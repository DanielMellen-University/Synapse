use std::{error::Error, ffi::OsString, io, path::PathBuf, str::FromStr, time::Instant};

use synapse::{
    data::{ByteTokenizer, TextDataset},
    export::save_neuron,
    nn::{Gpt, GptConfig},
    optim::{AdamWConfig, WarmupCosine},
    train::{Checkpoint, TrainConfig, Trainer},
};

const HELP: &str = "Usage
  synapse train <corpus> <checkpoint> [--steps N] [--eval-every N]
                [--seed N] [--batch-size N] [--accumulation N] [--resume]
  synapse sample <checkpoint> <prompt> <new-tokens>
  synapse export <checkpoint> <model.gguf>
  synapse bench [measured-steps]

Train a byte-level GPT on a text file. The last tenth of the file is held out.
Defaults are 64 steps, validation every 8 steps, seed 47, batch size 2, and
one batch per update. With --resume, --steps is the total number of updates
and training settings are taken from the checkpoint.
Sampling uses greedy decoding within the context length saved in the checkpoint.
The benchmark warms up for two steps and measures eight training steps by default.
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
    resume: bool,
}

impl TrainArgs {
    fn parse(mut args: impl Iterator<Item = OsString>) -> io::Result<Self> {
        let mut options = Self {
            corpus: PathBuf::from(required(args.next(), "corpus path")?),
            checkpoint: PathBuf::from(required(args.next(), "checkpoint path")?),
            steps: 64,
            eval_every: 8,
            seed: None,
            batch_size: None,
            accumulation: None,
            resume: false,
        };
        while let Some(flag) = args.next() {
            match flag.to_str() {
                Some("--steps") => options.steps = number(args.next(), "--steps")?,
                Some("--eval-every") => options.eval_every = number(args.next(), "--eval-every")?,
                Some("--seed") => options.seed = Some(number(args.next(), "--seed")?),
                Some("--batch-size") => {
                    options.batch_size = Some(number(args.next(), "--batch-size")?)
                }
                Some("--resume") => options.resume = true,
                Some("--accumulation") => {
                    options.accumulation = Some(number(args.next(), "--accumulation")?)
                }
                _ => return Err(invalid(format!("unknown train option {flag:?}"))),
            }
        }
        if options.eval_every == 0 {
            return Err(invalid("--eval-every must be positive"));
        }
        if options.resume
            && (options.seed.is_some()
                || options.batch_size.is_some()
                || options.accumulation.is_some())
        {
            return Err(invalid(
                "--resume restores the seed state, batch size, and accumulation count",
            ));
        }
        Ok(options)
    }

    fn trainer<'a>(&self, dataset: &'a TextDataset) -> Result<Trainer<'a>, Box<dyn Error>> {
        if self.resume {
            return Ok(load_checkpoint(&self.checkpoint)?.resume(dataset)?);
        }
        new_trainer(
            dataset,
            self.seed.unwrap_or(47),
            self.batch_size.unwrap_or(2),
            self.accumulation.unwrap_or(1),
        )
    }
}

fn new_trainer(
    dataset: &TextDataset,
    seed: u64,
    batch_size: usize,
    accumulation_steps: usize,
) -> Result<Trainer<'_>, Box<dyn Error>> {
    Ok(Trainer::new(
        dataset,
        Gpt::new(MODEL, seed)?,
        TrainConfig {
            batch_size,
            accumulation_steps,
            max_grad_norm: 1.0,
            schedule: WarmupCosine::new(0.002, 0.0002, 4, 60)?,
        },
        AdamWConfig::default(),
        seed,
    )?)
}

fn main() {
    if let Err(error) = run() {
        eprintln!("synapse: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1).peekable();
    let command = args.next().unwrap_or_else(|| OsString::from("help"));
    match command.to_str() {
        Some("train" | "sample" | "export" | "bench")
            if args
                .peek()
                .is_some_and(|flag| flag == "--help" || flag == "-h") =>
        {
            print!("{HELP}");
            Ok(())
        }
        Some("train") => train(TrainArgs::parse(args)?),
        Some("sample") => sample(args),
        Some("export") => export(args),
        Some("bench") => benchmark(args),
        Some("help" | "--help" | "-h") => {
            print!("{HELP}");
            Ok(())
        }
        _ => Err(invalid(format!("unknown command {command:?}. See synapse --help")).into()),
    }
}

fn train(args: TrainArgs) -> Result<(), Box<dyn Error>> {
    let dataset = TextDataset::from_file(&args.corpus)
        .map_err(|error| format!("could not load {}: {error}", args.corpus.display()))?;
    let mut trainer = args.trainer(&dataset)?;
    if args.steps < trainer.completed_steps() {
        return Err(invalid(format!(
            "--steps must be at least the checkpoint step ({})",
            trainer.completed_steps()
        ))
        .into());
    }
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

fn benchmark(mut args: impl Iterator<Item = OsString>) -> Result<(), Box<dyn Error>> {
    let steps: u32 = match args.next() {
        Some(value) => number(Some(value), "measured-steps")?,
        None => 8,
    };
    if steps == 0 || args.next().is_some() {
        return Err(invalid("bench takes one optional positive step count").into());
    }

    let dataset = TextDataset::from_bytes(b"hello world\n".repeat(512))?;
    let mut trainer = new_trainer(&dataset, 47, 2, 1)?;
    for _ in 0..2 {
        trainer.step()?;
    }

    let start = Instant::now();
    for _ in 0..steps {
        trainer.step()?;
    }
    let seconds = start.elapsed().as_secs_f64();
    let tokens = f64::from(steps) * (trainer.config().batch_size * MODEL.context_length) as f64;
    println!(
        "parameters={} threads={} measured_steps={steps} tokens={tokens:.0} seconds={seconds:.6} tokens_per_second={:.2}",
        MODEL.parameter_count()?,
        rayon::current_num_threads(),
        tokens / seconds,
    );
    match peak_resident_kib() {
        Some(kib) => println!("peak_rss_kib={kib}"),
        None => println!("peak_rss_kib=unavailable"),
    }
    Ok(())
}

fn peak_resident_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let value = status
            .lines()
            .find_map(|line| line.strip_prefix("VmHWM:"))?;
        value.trim().strip_suffix(" kB")?.trim().parse().ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn sample(mut args: impl Iterator<Item = OsString>) -> Result<(), Box<dyn Error>> {
    let path = PathBuf::from(required(args.next(), "checkpoint path")?);
    let prompt = required(args.next(), "prompt")?
        .into_string()
        .map_err(|_| invalid("prompt must be UTF-8"))?;
    let tokens = number(args.next(), "new-tokens")?;
    if args.next().is_some() {
        return Err(invalid("sample takes a checkpoint, prompt, and number of tokens").into());
    }
    let model = load_checkpoint(&path)?.into_model();
    if model.config().vocab_size != ByteTokenizer::VOCAB_SIZE {
        return Err(invalid("sample requires a byte vocabulary").into());
    }
    let ids = ByteTokenizer::encode(prompt.as_bytes());
    let continuation = model.generate_greedy(&ids, tokens)?;
    let mut bytes = prompt.into_bytes();
    bytes.extend(
        ByteTokenizer::decode(&continuation).expect("the byte vocabulary guarantees valid IDs"),
    );
    println!("{}", String::from_utf8_lossy(&bytes));
    Ok(())
}

fn export(mut args: impl Iterator<Item = OsString>) -> Result<(), Box<dyn Error>> {
    let checkpoint = PathBuf::from(required(args.next(), "checkpoint path")?);
    let output = PathBuf::from(required(args.next(), "GGUF output path")?);
    if args.next().is_some() {
        return Err(invalid("export takes a checkpoint and a GGUF output path").into());
    }
    let model = load_checkpoint(&checkpoint)?.into_model();
    save_neuron(&model, &output)
        .map_err(|error| format!("could not export {}: {error}", output.display()))?;
    println!("exported {}", output.display());
    Ok(())
}

fn load_checkpoint(path: &std::path::Path) -> Result<Checkpoint, Box<dyn Error>> {
    Checkpoint::load(path)
        .map_err(|error| format!("could not load {}: {error}", path.display()).into())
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
    value.ok_or_else(|| invalid(format!("missing {label}. See synapse --help")))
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

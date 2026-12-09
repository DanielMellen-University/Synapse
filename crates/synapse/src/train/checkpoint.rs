use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Seek, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

use super::{TrainConfig, TrainError, Trainer};
use crate::{
    Tensor,
    data::{BatchSampler, TextDataset},
    nn::{Gpt, GptConfig, Module},
    optim::{AdamW, AdamWConfig, AdamWParameterState, WarmupCosine},
};

const MAGIC: &[u8; 8] = b"SYNAPSE\0";
const VERSION: u32 = 1;

/// A saved GPT and the state needed to continue its training.
#[derive(Debug)]
pub struct Checkpoint {
    model: Gpt,
    config: TrainConfig,
    optimizer: AdamW,
    completed_steps: u64,
    sampler_state: u64,
    corpus_fingerprint: u64,
}

impl Checkpoint {
    /// Reads a Synapse training checkpoint from a file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, TrainError> {
        let file = File::open(path)?;
        let file_size = file.metadata()?.len();
        let mut reader = BufReader::new(file);
        if &read_bytes(&mut reader)? != MAGIC
            || u32::from_le_bytes(read_bytes(&mut reader)?) != VERSION
        {
            return Err(invalid("unsupported Synapse checkpoint header").into());
        }
        let model_config = GptConfig {
            vocab_size: read_size(&mut reader)?,
            context_length: read_size(&mut reader)?,
            d_model: read_size(&mut reader)?,
            heads: read_size(&mut reader)?,
            layers: read_size(&mut reader)?,
            mlp_ratio: read_size(&mut reader)?,
            tie_embeddings: match read_bytes::<1>(&mut reader)? {
                [0] => false,
                [1] => true,
                _ => return Err(invalid("invalid checkpoint embedding tie flag").into()),
            },
        };
        let config = TrainConfig {
            batch_size: read_size(&mut reader)?,
            accumulation_steps: read_size(&mut reader)?,
            max_grad_norm: read_f32(&mut reader)?,
            schedule: WarmupCosine::new(
                read_f32(&mut reader)?,
                read_f32(&mut reader)?,
                read_u64(&mut reader)?,
                read_u64(&mut reader)?,
            )?,
        };
        let optimizer_config = AdamWConfig {
            learning_rate: read_f32(&mut reader)?,
            betas: (read_f32(&mut reader)?, read_f32(&mut reader)?),
            eps: read_f32(&mut reader)?,
            weight_decay: read_f32(&mut reader)?,
        };
        let completed_steps = read_u64(&mut reader)?;
        let sampler_state = read_u64(&mut reader)?;
        let corpus_fingerprint = read_u64(&mut reader)?;

        // Reject sizes inconsistent with the file before allocating a model.
        let remaining = file_size.saturating_sub(reader.stream_position()?);
        let scalar_bytes = if completed_steps == 0 { 4 } else { 20 };
        if (model_config.parameter_count()? as u64)
            .checked_mul(scalar_bytes)
            .is_none_or(|size| size > remaining)
        {
            return Err(invalid("checkpoint is too short for its model dimensions").into());
        }

        let mut model = Gpt::new(model_config, 0)?;
        let mut state = BTreeMap::new();
        for (name, parameter) in model.named_parameters_mut() {
            let tensor = parameter.tensor();
            let shape = tensor.shape().to_vec();
            let len = tensor.len();
            let weights = (0..len)
                .map(|_| read_f32(&mut reader))
                .collect::<io::Result<Vec<_>>>()?;
            if weights.iter().any(|value| !value.is_finite()) {
                return Err(invalid("nonfinite checkpoint model weight").into());
            }
            parameter.replace(Tensor::from_vec(&shape, weights)?)?;
            if completed_steps != 0 {
                let step = read_u64(&mut reader)?;
                if step != completed_steps {
                    return Err(invalid("inconsistent checkpoint AdamW step count").into());
                }
                state.insert(
                    name,
                    AdamWParameterState {
                        shape,
                        step,
                        first_moment: read_moments(&mut reader, len)?,
                        second_moment: read_moments(&mut reader, len)?,
                    },
                );
            }
        }
        if reader.read(&mut [0])? != 0 {
            return Err(invalid("unexpected trailing checkpoint data").into());
        }

        Ok(Self {
            model,
            config,
            optimizer: AdamW::from_state(optimizer_config, state)?,
            completed_steps,
            sampler_state,
            corpus_fingerprint,
        })
    }

    /// Releases the restored model for inference.
    pub fn into_model(self) -> Gpt {
        self.model
    }

    /// Continues training with the original corpus and the restored configuration.
    pub fn resume(self, dataset: &TextDataset) -> Result<Trainer<'_>, TrainError> {
        if dataset.fingerprint() != self.corpus_fingerprint {
            return Err(invalid("checkpoint corpus differs from the supplied corpus").into());
        }
        let trainer = Trainer {
            dataset,
            model: self.model,
            optimizer: self.optimizer,
            config: self.config,
            sampler: BatchSampler::new(self.sampler_state),
            completed_steps: self.completed_steps,
        };
        trainer.validate_config()?;
        Ok(trainer)
    }
}

impl Trainer<'_> {
    /// Saves a checkpoint at an optimizer step boundary using a temporary sibling file.
    /// The destination is replaced only after the new checkpoint is flushed and synced.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> Result<(), TrainError> {
        static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
        let path = path.as_ref();
        if path.file_name().is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "checkpoint path needs a filename",
            )
            .into());
        }
        let (temporary, file) = loop {
            let serial = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
            let candidate =
                path.with_file_name(format!(".synapse-{}-{serial}.tmp", std::process::id()));
            if candidate == path {
                continue;
            }
            match File::create_new(&candidate) {
                Ok(file) => break (candidate, file),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error.into()),
            }
        };
        let result = (|| {
            let mut writer = BufWriter::new(file);
            self.write_checkpoint(&mut writer)?;
            writer.flush()?;
            writer.get_ref().sync_all()?;
            drop(writer);
            fs::rename(&temporary, path)
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        result?;
        Ok(())
    }

    fn write_checkpoint(&self, writer: &mut impl Write) -> io::Result<()> {
        writer.write_all(MAGIC)?;
        writer.write_all(&VERSION.to_le_bytes())?;
        let model = self.model.config();
        for size in [
            model.vocab_size,
            model.context_length,
            model.d_model,
            model.heads,
            model.layers,
            model.mlp_ratio,
        ] {
            writer.write_all(&(size as u64).to_le_bytes())?;
        }
        writer.write_all(&[u8::from(model.tie_embeddings)])?;
        for size in [self.config.batch_size, self.config.accumulation_steps] {
            writer.write_all(&(size as u64).to_le_bytes())?;
        }
        let (peak, minimum, warmup, decay) = self.config.schedule.parts();
        for number in [self.config.max_grad_norm, peak, minimum] {
            writer.write_all(&number.to_le_bytes())?;
        }
        for steps in [warmup, decay] {
            writer.write_all(&steps.to_le_bytes())?;
        }
        let optimizer = self.optimizer.config();
        for number in [
            optimizer.learning_rate,
            optimizer.betas.0,
            optimizer.betas.1,
            optimizer.eps,
            optimizer.weight_decay,
        ] {
            writer.write_all(&number.to_le_bytes())?;
        }
        for value in [
            self.completed_steps,
            self.sampler.state(),
            self.dataset.fingerprint(),
        ] {
            writer.write_all(&value.to_le_bytes())?;
        }
        for (name, parameter) in self.model.named_parameters() {
            for value in parameter.tensor().values() {
                writer.write_all(&value.to_le_bytes())?;
            }
            if self.completed_steps != 0 {
                let state = self
                    .optimizer
                    .state()
                    .get(&name)
                    .ok_or_else(|| invalid("missing checkpoint AdamW state"))?;
                writer.write_all(&state.step.to_le_bytes())?;
                for value in state.first_moment.iter().chain(&state.second_moment) {
                    writer.write_all(&value.to_le_bytes())?;
                }
            }
        }
        Ok(())
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn read_bytes<const N: usize>(reader: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn read_u64(reader: &mut impl Read) -> io::Result<u64> {
    Ok(u64::from_le_bytes(read_bytes(reader)?))
}

fn read_size(reader: &mut impl Read) -> io::Result<usize> {
    usize::try_from(read_u64(reader)?).map_err(|_| invalid("checkpoint dimension exceeds usize"))
}

fn read_f32(reader: &mut impl Read) -> io::Result<f32> {
    Ok(f32::from_le_bytes(read_bytes(reader)?))
}

fn read_moments(reader: &mut impl Read, len: usize) -> io::Result<Vec<f64>> {
    (0..len)
        .map(|_| read_bytes(reader).map(f64::from_le_bytes))
        .collect()
}

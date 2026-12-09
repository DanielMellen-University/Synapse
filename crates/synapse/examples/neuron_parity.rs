use std::{error::Error, io, process::Command};

use synapse::{data::ByteTokenizer, nn::Module, no_grad, train::Checkpoint};

const PROMPT: &str = "hello ";
const TOLERANCE: f32 = 1e-4;

fn main() -> Result<(), Box<dyn Error>> {
    let usage = "usage: neuron_parity <neuron-binary> <checkpoint> <export.gguf>";
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [neuron, checkpoint, gguf] = args.as_slice() else {
        return Err(usage.into());
    };
    let model = Checkpoint::load(checkpoint)?.into_model();
    let tokens = ByteTokenizer::encode(PROMPT.as_bytes());
    let expected_ids = format!("{tokens:?}").replace(' ', "");
    let encoded = Command::new(neuron)
        .arg("tokenize")
        .arg("-m")
        .arg(gguf)
        .args(["-p", PROMPT])
        .output()?;
    verify_status(&encoded)?;
    if std::str::from_utf8(&encoded.stdout)?.trim() != expected_ids {
        return Err("Neuron did not tokenize the fixed prompt to Synapse's byte IDs".into());
    }

    let logits = no_grad(|| model.forward(&tokens))?;
    let logits = logits.as_slice().ok_or("expected dense logits")?;
    let width = model.config().vocab_size;
    let mut max_error: f32 = 0.0;
    for (index, expected) in logits.chunks_exact(width).enumerate() {
        let output = Command::new(neuron)
            .arg("logits")
            .arg("-m")
            .arg(gguf)
            .args(["-p", &PROMPT[..=index], "--output", "/dev/stdout"])
            .output()?;
        verify_status(&output)?;
        if output.stdout.len() != width * size_of::<f32>() {
            return Err(format!("unexpected logit count at position {index}").into());
        }
        let (values, _) = output.stdout.as_chunks::<4>();
        for (token, (bytes, &expected)) in values.iter().zip(expected).enumerate() {
            let actual = f32::from_le_bytes(*bytes);
            let error = (actual - expected).abs();
            if !error.is_finite() || error > TOLERANCE {
                return Err(format!("position {index}, token {token}: {actual} vs {expected}, absolute error {error}").into());
            }
            max_error = max_error.max(error);
        }
    }
    println!(
        "tokens={expected_ids} logits={} max_abs_error={max_error:.9} tolerance={TOLERANCE}",
        logits.len(),
    );
    Ok(())
}

fn verify_status(output: &std::process::Output) -> io::Result<()> {
    if !output.status.success() {
        let error = String::from_utf8_lossy(&output.stderr);
        return Err(io::Error::other(format!(
            "Neuron exited with {}: {error}",
            output.status
        )));
    }
    Ok(())
}

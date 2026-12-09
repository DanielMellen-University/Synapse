//! Inference-only weights for the Neuron CPU engine.

use std::{
    io::{self, Write},
    path::Path,
};

use crate::{
    Tensor,
    data::ByteTokenizer,
    file::write_atomic,
    nn::{GPT_LAYER_NORM_EPSILON, Gpt, Module},
};

const ALIGNMENT: u64 = 32;
const GGUF_UINT32: u32 = 4;
const GGUF_FLOAT32: u32 = 6;
const GGUF_STRING: u32 = 8;
const GGUF_ARRAY: u32 = 9;
const GGML_F32: u32 = 0;
const MAX_DIMENSION: usize = 1_048_576;
const MAX_TENSORS: usize = 100_000;

/// Saves an inference model atomically to a new path.
/// Returns an error if the destination already exists.
pub fn save_neuron(model: &Gpt, path: impl AsRef<Path>) -> io::Result<()> {
    write_atomic(path.as_ref(), false, |writer| write_neuron(model, writer))
}

/// Writes a byte-vocabulary GPT as a little-endian F32 GGUF v3 model.
/// The caller supplies a writer positioned at the start of an empty stream.
pub fn write_neuron(model: &Gpt, mut writer: impl Write) -> io::Result<()> {
    let config = model.config();
    if config.vocab_size != ByteTokenizer::VOCAB_SIZE {
        return Err(invalid(
            "Neuron export requires a 256-token byte vocabulary",
        ));
    }
    let hidden = config
        .d_model
        .checked_mul(config.mlp_ratio)
        .ok_or_else(|| invalid("MLP width exceeds usize"))?;
    let dimensions = [
        ("synapse.context_length", config.context_length),
        ("synapse.embedding_length", config.d_model),
        ("synapse.feed_forward_length", hidden),
        ("synapse.block_count", config.layers),
        ("synapse.attention.head_count", config.heads),
    ];
    if dimensions.iter().any(|&(_, size)| size > MAX_DIMENSION) {
        return Err(invalid("model dimensions exceed Neuron limits"));
    }

    let tensors = model.named_parameters();
    if tensors.len() > MAX_TENSORS {
        return Err(invalid("model tensor count exceeds Neuron limits"));
    }
    let mut header = Vec::new();
    header.write_all(b"GGUF")?;
    header.write_all(&3u32.to_le_bytes())?;
    header.write_all(&(tensors.len() as u64).to_le_bytes())?;
    header.write_all(&((dimensions.len() + 6) as u64).to_le_bytes())?;

    metadata_string(&mut header, "general.architecture", "synapse")?;
    metadata_u32(&mut header, "general.alignment", ALIGNMENT as u32)?;
    metadata_u32(&mut header, "synapse.version", 1)?;
    for (key, size) in dimensions {
        metadata_u32(&mut header, key, size as u32)?;
    }
    string(&mut header, "synapse.attention.layer_norm_epsilon")?;
    header.write_all(&GGUF_FLOAT32.to_le_bytes())?;
    header.write_all(&GPT_LAYER_NORM_EPSILON.to_le_bytes())?;
    metadata_string(&mut header, "tokenizer.ggml.model", "synapse-byte")?;
    string(&mut header, "tokenizer.ggml.tokens")?;
    header.write_all(&GGUF_ARRAY.to_le_bytes())?;
    header.write_all(&GGUF_STRING.to_le_bytes())?;
    header.write_all(&(ByteTokenizer::VOCAB_SIZE as u64).to_le_bytes())?;
    for byte in 0..=u8::MAX {
        string(&mut header, &format!("<0x{byte:02X}>"))?;
    }

    let mut offset = 0u64;
    for (name, parameter) in &tensors {
        let tensor = parameter.tensor();
        if tensor.values().any(|value| !value.is_finite()) {
            return Err(invalid(format!("nonfinite weight in {name}")));
        }
        string(&mut header, &tensor_name(name)?)?;
        header.write_all(&(tensor.rank() as u32).to_le_bytes())?;
        for &dimension in tensor.shape().iter().rev() {
            header.write_all(&(dimension as u64).to_le_bytes())?;
        }
        header.write_all(&GGML_F32.to_le_bytes())?;
        header.write_all(&offset.to_le_bytes())?;
        offset = offset
            .checked_add(tensor_bytes(tensor)?)
            .and_then(|end| end.checked_add(padding(end)))
            .ok_or_else(|| invalid("GGUF tensor offsets exceed u64"))?;
    }
    writer.write_all(&header)?;
    pad(&mut writer, header.len() as u64)?;
    for (_, parameter) in tensors {
        let tensor = parameter.tensor();
        for value in tensor.values() {
            writer.write_all(&value.to_le_bytes())?;
        }
        pad(&mut writer, tensor_bytes(tensor)?)?;
    }
    Ok(())
}

fn tensor_name(name: &str) -> io::Result<String> {
    let (prefix, local) = if let Some(rest) = name.strip_prefix("blocks.") {
        let (index, local) = rest
            .split_once('.')
            .ok_or_else(|| invalid(format!("invalid block parameter name {name}")))?;
        (format!("blk.{index}."), local)
    } else {
        (String::new(), name)
    };
    let local = match local {
        "token_embedding.weight" => "token_embd.weight",
        "position_embedding.weight" => "position_embd.weight",
        "final_norm.gain" => "output_norm.weight",
        "final_norm.bias" => "output_norm.bias",
        "lm_head.weight" => "output.weight",
        "attention_norm.gain" => "attn_norm.weight",
        "attention_norm.bias" => "attn_norm.bias",
        "attention.query.weight" => "attn_q.weight",
        "attention.query.bias" => "attn_q.bias",
        "attention.key.weight" => "attn_k.weight",
        "attention.key.bias" => "attn_k.bias",
        "attention.value.weight" => "attn_v.weight",
        "attention.value.bias" => "attn_v.bias",
        "attention.output.weight" => "attn_output.weight",
        "attention.output.bias" => "attn_output.bias",
        "mlp_norm.gain" => "ffn_norm.weight",
        "mlp_norm.bias" => "ffn_norm.bias",
        "mlp_up.weight" => "ffn_up.weight",
        "mlp_up.bias" => "ffn_up.bias",
        "mlp_down.weight" => "ffn_down.weight",
        "mlp_down.bias" => "ffn_down.bias",
        _ => return Err(invalid(format!("unknown model parameter {name}"))),
    };
    Ok(prefix + local)
}

fn metadata_u32(writer: &mut impl Write, key: &str, value: u32) -> io::Result<()> {
    string(writer, key)?;
    writer.write_all(&GGUF_UINT32.to_le_bytes())?;
    writer.write_all(&value.to_le_bytes())
}

fn metadata_string(writer: &mut impl Write, key: &str, value: &str) -> io::Result<()> {
    string(writer, key)?;
    writer.write_all(&GGUF_STRING.to_le_bytes())?;
    string(writer, value)
}

fn string(writer: &mut impl Write, value: &str) -> io::Result<()> {
    writer.write_all(&(value.len() as u64).to_le_bytes())?;
    writer.write_all(value.as_bytes())
}

fn tensor_bytes(tensor: &Tensor) -> io::Result<u64> {
    (tensor.len() as u64)
        .checked_mul(size_of::<f32>() as u64)
        .ok_or_else(|| invalid("GGUF tensor size exceeds u64"))
}

fn padding(bytes: u64) -> u64 {
    (ALIGNMENT - bytes % ALIGNMENT) % ALIGNMENT
}

fn pad(writer: &mut impl Write, bytes: u64) -> io::Result<()> {
    writer.write_all(&[0; ALIGNMENT as usize][..padding(bytes) as usize])
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

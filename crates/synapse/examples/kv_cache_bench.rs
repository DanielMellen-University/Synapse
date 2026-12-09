use std::{error::Error, hint::black_box, time::Instant};

use synapse::nn::{Gpt, GptConfig, Sampling};

fn main() -> Result<(), Box<dyn Error>> {
    let model = Gpt::new(
        GptConfig {
            vocab_size: 256,
            context_length: 64,
            d_model: 64,
            heads: 4,
            layers: 2,
            mlp_ratio: 2,
            tie_embeddings: true,
        },
        47,
    )?;
    let prompt: Vec<_> = b"the quick brown fox "
        .iter()
        .copied()
        .map(usize::from)
        .collect();
    let count = 32;
    let full = || model.generate(black_box(&prompt), count, Sampling::Greedy, 0);
    let cached = || model.generate_cached(black_box(&prompt), count, Sampling::Greedy, 0);
    assert_eq!(full()?, cached()?);
    let measure = |label, generate: &mut dyn FnMut() -> Result<_, _>| {
        let start = Instant::now();
        for _ in 0..5 {
            black_box(generate()?);
        }
        let elapsed = start.elapsed().as_secs_f64();
        println!(
            "{label} tokens_per_second={:.2}",
            (5 * count) as f64 / elapsed
        );
        Ok::<_, synapse::TensorError>(elapsed)
    };
    let full_seconds = measure("full_prefix", &mut { full })?;
    let cached_seconds = measure("kv_cache", &mut { cached })?;
    println!("speedup={:.2}x", full_seconds / cached_seconds);
    Ok(())
}

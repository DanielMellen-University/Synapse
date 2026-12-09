use std::{
    error::Error,
    num::NonZeroUsize,
    thread,
    time::{Duration, Instant},
};

use axon::{Model, engine::Engine, generation::GenerateRequest};
use synapse::nn::{Gpt, GptConfig};

const REQUESTS: usize = 16;
const NEW_TOKENS: usize = 16;
const PROMPTS: [&str; 4] = [
    "a small model ",
    "the quick brown fox ",
    "the CPU ",
    "a byte model for text ",
];

fn main() -> Result<(), Box<dyn Error>> {
    let config = GptConfig {
        vocab_size: 256,
        context_length: 64,
        d_model: 64,
        heads: 4,
        layers: 2,
        mlp_ratio: 2,
        tie_embeddings: true,
    };
    println!("requests={REQUESTS} new_tokens_per_request={NEW_TOKENS}");
    for (label, concurrency) in [
        ("sequential", NonZeroUsize::MIN),
        ("continuous", 4.try_into()?),
    ] {
        let (engine, worker) = Engine::spawn(
            Model::from_gpt(Gpt::new(config, 47)?),
            concurrency,
            16.try_into()?,
        )?;
        generate(&engine, 0)?;
        let start = Instant::now();
        let mut latencies = thread::scope(|scope| {
            let clients: Vec<_> = (0..concurrency.get())
                .map(|client| {
                    let engine = &engine;
                    scope.spawn(move || {
                        (client..REQUESTS)
                            .step_by(concurrency.get())
                            .map(|index| generate(engine, index))
                            .collect::<Result<Vec<_>, _>>()
                    })
                })
                .collect();
            let mut latencies = Vec::with_capacity(REQUESTS);
            for client in clients {
                latencies.extend(client.join().expect("benchmark client panicked")?);
            }
            Ok::<_, axon::engine::GenerateError>(latencies)
        })?;
        let elapsed = start.elapsed().as_secs_f64();
        latencies.sort_unstable();
        let percentile = |percent: usize| {
            latencies[(REQUESTS * percent).div_ceil(100) - 1].as_secs_f64() * 1000.0
        };
        println!(
            "{label} clients={concurrency} tokens_per_second={:.2} p50_ms={:.3} p95_ms={:.3}",
            (REQUESTS * NEW_TOKENS) as f64 / elapsed,
            percentile(50),
            percentile(95),
        );
        drop(engine);
        worker.join().expect("inference worker panicked");
    }
    Ok(())
}

fn generate(engine: &Engine, index: usize) -> Result<Duration, axon::engine::GenerateError> {
    let request = GenerateRequest {
        prompt: PROMPTS[index % PROMPTS.len()].into(),
        max_tokens: NEW_TOKENS,
        seed: 47,
        temperature: Some(0.8),
        top_k: Some(8),
        stream: false,
    };
    let start = Instant::now();
    let result = engine.submit(request)?.finish()?;
    assert_eq!(result.token_ids.len(), NEW_TOKENS);
    Ok(start.elapsed())
}

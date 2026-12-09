use axon::{Model, api, engine::Engine, generation::Generation, http::Request};
use synapse::nn::{Gpt, GptConfig, Sampling};

const CONFIG: GptConfig = GptConfig {
    vocab_size: 256,
    context_length: 24,
    d_model: 8,
    heads: 2,
    layers: 2,
    mlp_ratio: 2,
    tie_embeddings: true,
};

#[test]
fn generate_route_returns_synapse_tokens_for_a_fixed_seed() {
    let gpt = Gpt::new(CONFIG, 19).unwrap();
    let expected = gpt
        .generate(
            b"hello"
                .iter()
                .map(|&byte| usize::from(byte))
                .collect::<Vec<_>>()
                .as_slice(),
            8,
            Sampling::Greedy,
            47,
        )
        .unwrap();
    let (engine, worker) = Engine::spawn(
        Model::from_gpt(gpt),
        2.try_into().unwrap(),
        4.try_into().unwrap(),
    )
    .unwrap();
    let json = r#"{"prompt":"hello","max_tokens":8,"seed":47}"#;
    let wire = format!(
        "POST /generate HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{json}",
        json.len()
    );
    let request = Request::read(&mut wire.as_bytes()).unwrap().unwrap();
    let response = api::route(&engine, request);
    let mut wire = Vec::new();
    response.write(&mut wire, true).unwrap();
    let wire = std::str::from_utf8(&wire).unwrap();
    assert!(wire.starts_with("HTTP/1.1 200 OK\r\n"));
    let (_, body) = wire.split_once("\r\n\r\n").unwrap();
    let output: Generation = serde_json::from_str(body).unwrap();
    assert_eq!(output, Generation::from_tokens(expected).unwrap());
    drop(engine);
    worker.join().unwrap();
}

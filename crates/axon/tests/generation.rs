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

#[test]
fn streamed_tokens_and_text_match_a_complete_response() {
    let (engine, worker) = Engine::spawn(
        Model::from_gpt(Gpt::new(CONFIG, 19).unwrap()),
        2.try_into().unwrap(),
        4.try_into().unwrap(),
    )
    .unwrap();
    let read = |stream| {
        let json =
            serde_json::json!({"prompt": "hello", "max_tokens": 8, "stream": stream}).to_string();
        let request = format!(
            "POST /generate HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{json}",
            json.len()
        );
        let request = Request::read(&mut request.as_bytes()).unwrap().unwrap();
        let mut wire = Vec::new();
        api::route(&engine, request).write(&mut wire, true).unwrap();
        wire
    };
    let complete = read(false);
    let (_, body) = std::str::from_utf8(&complete)
        .unwrap()
        .split_once("\r\n\r\n")
        .unwrap();
    let complete: Generation = serde_json::from_str(body).unwrap();
    let streaming = read(true);
    let (head, mut body) = std::str::from_utf8(&streaming)
        .unwrap()
        .split_once("\r\n\r\n")
        .unwrap();
    assert!(head.contains("Transfer-Encoding: chunked"));
    let mut tokens = Vec::new();
    let mut text = String::new();
    let mut done = 0;
    while body != "0\r\n\r\n" {
        let (size, rest) = body.split_once("\r\n").unwrap();
        let size = usize::from_str_radix(size, 16).unwrap();
        let event: serde_json::Value = serde_json::from_str(&rest[..size]).unwrap();
        assert!(rest[..size].ends_with('\n'));
        text.push_str(event["text"].as_str().unwrap());
        if let Some(id) = event["token_id"].as_u64() {
            tokens.push(id as usize);
        } else {
            assert_eq!(event["done"], true);
            done += 1;
        }
        body = rest[size..].strip_prefix("\r\n").unwrap();
    }
    assert_eq!(done, 1);
    assert_eq!(
        Generation {
            text,
            token_ids: tokens
        },
        complete
    );
    drop(engine);
    worker.join().unwrap();
}

#[test]
fn seeded_sampling_repeats_and_matches_synapse() {
    let gpt = Gpt::new(CONFIG, 19).unwrap();
    let ids = axon::tokenizer::encode("hello");
    let expected = gpt
        .generate(
            &ids,
            10,
            Sampling::Temperature {
                temperature: 0.83,
                top_k: Some(19),
            },
            106,
        )
        .unwrap();
    let (engine, worker) = Engine::spawn(
        Model::from_gpt(gpt),
        2.try_into().unwrap(),
        4.try_into().unwrap(),
    )
    .unwrap();
    for _ in 0..2 {
        let json = r#"{"prompt":"hello","max_tokens":10,"temperature":0.83,"top_k":19,"seed":106}"#;
        let wire = format!(
            "POST /generate HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{json}",
            json.len()
        );
        let request = Request::read(&mut wire.as_bytes()).unwrap().unwrap();
        let mut wire = Vec::new();
        api::route(&engine, request).write(&mut wire, true).unwrap();
        let (_, body) = std::str::from_utf8(&wire)
            .unwrap()
            .split_once("\r\n\r\n")
            .unwrap();
        let generation: Generation = serde_json::from_str(body).unwrap();
        assert_eq!(generation.token_ids, expected);
    }
    drop(engine);
    worker.join().unwrap();
}

#[test]
fn token_and_context_overflows_return_clear_json_errors() {
    let (engine, worker) = Engine::spawn(
        Model::from_gpt(Gpt::new(CONFIG, 19).unwrap()),
        2.try_into().unwrap(),
        4.try_into().unwrap(),
    )
    .unwrap();
    for (count, code) in [(129, "token_limit"), (24, "context_limit")] {
        let json = serde_json::json!({"prompt": "hello", "max_tokens": count}).to_string();
        let wire = format!(
            "POST /generate HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{json}",
            json.len()
        );
        let request = Request::read(&mut wire.as_bytes()).unwrap().unwrap();
        let mut wire = Vec::new();
        api::route(&engine, request).write(&mut wire, true).unwrap();
        let (head, body) = std::str::from_utf8(&wire)
            .unwrap()
            .split_once("\r\n\r\n")
            .unwrap();
        assert!(head.starts_with("HTTP/1.1 413 "));
        let error: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(error["error"]["code"], code);
        assert!(!error["error"]["message"].as_str().unwrap().is_empty());
    }
    drop(engine);
    worker.join().unwrap();
}

#[test]
fn health_and_stats_report_worker_counts_after_generation() {
    let (engine, worker) = Engine::spawn(
        Model::from_gpt(Gpt::new(CONFIG, 19).unwrap()),
        2.try_into().unwrap(),
        4.try_into().unwrap(),
    )
    .unwrap();
    let payload = serde_json::from_str(r#"{"prompt":"hello","max_tokens":7}"#).unwrap();
    engine.submit(payload).unwrap().finish().unwrap();
    for path in ["/health", "/stats"] {
        let request = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let request = Request::read(&mut request.as_bytes()).unwrap().unwrap();
        let mut wire = Vec::new();
        api::route(&engine, request).write(&mut wire, true).unwrap();
        let (_, body) = std::str::from_utf8(&wire)
            .unwrap()
            .split_once("\r\n\r\n")
            .unwrap();
        let stats: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(stats["queue_depth"], 0);
        assert_eq!(stats["active_batch_size"], 0);
        assert_eq!(stats["generated_tokens"], 7);
        assert!(stats["tokens_per_second"].as_f64().unwrap() > 0.0);
    }
    drop(engine);
    worker.join().unwrap();
}

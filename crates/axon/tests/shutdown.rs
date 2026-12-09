#![cfg(unix)]

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use synapse::{
    data::TextDataset,
    nn::{Gpt, GptConfig},
    optim::{AdamWConfig, WarmupCosine},
    train::{TrainConfig, Trainer},
};

const TOKENS: usize = 64;

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        if self.0.try_wait().ok().flatten().is_none() {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

#[test]
fn ctrl_c_drains_streams_from_more_than_one_client() {
    let checkpoint = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("axon-shutdown-{}.syn", std::process::id()));
    make_checkpoint(&checkpoint);
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_axon"))
            .arg(&checkpoint)
            .arg("127.0.0.1:0")
            .stdout(Stdio::piped())
            .env("RAYON_NUM_THREADS", "4")
            .spawn()
            .unwrap(),
    );

    let mut output = BufReader::new(server.0.stdout.take().unwrap());
    let (ready, address) = mpsc::channel();
    thread::spawn(move || {
        let mut line = String::new();
        output.read_line(&mut line).unwrap();
        ready.send(line).unwrap();
    });
    let banner = address.recv_timeout(Duration::from_secs(5)).unwrap();
    let address = banner.trim().strip_prefix("Axon listening on ").unwrap();
    let mut first = open_stream(address, "first prompt");
    let mut second = open_stream(address, "second prompt");
    for stream in [&mut first, &mut second] {
        read_headers(stream);
        assert!(read_event(stream)["token_id"].is_u64());
    }

    let status = Command::new("kill")
        .arg("-INT")
        .arg(server.0.id().to_string())
        .status()
        .unwrap();
    assert!(status.success());

    for mut stream in [first, second] {
        for _ in 1..TOKENS {
            let event = read_event(&mut stream);
            assert!(event["token_id"].is_u64(), "{event}");
        }
        assert_eq!(read_event(&mut stream)["done"], true);
        let mut ending = [0; 5];
        stream.read_exact(&mut ending).unwrap();
        assert_eq!(&ending, b"0\r\n\r\n");
        assert_eq!(stream.read(&mut [0]).unwrap(), 0);
    }

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = server.0.try_wait().unwrap() {
            assert!(status.success());
            break;
        }
        assert!(
            Instant::now() < deadline,
            "Axon failed to exit after draining"
        );
        thread::sleep(Duration::from_millis(10));
    }
    std::fs::remove_file(checkpoint).unwrap();
}

fn open_stream(address: &str, prompt: &str) -> BufReader<TcpStream> {
    let mut socket = TcpStream::connect(address).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(8)))
        .unwrap();
    let body =
        serde_json::json!({"prompt": prompt, "max_tokens": TOKENS, "stream": true}).to_string();
    write!(
        socket,
        "POST /generate HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len(),
    ).unwrap();
    BufReader::new(socket)
}

fn read_headers(stream: &mut impl BufRead) {
    let mut line = String::new();
    stream.read_line(&mut line).unwrap();
    assert_eq!(line, "HTTP/1.1 200 OK\r\n");
    let mut chunked = false;
    loop {
        line.clear();
        assert!(stream.read_line(&mut line).unwrap() != 0);
        if line == "\r\n" {
            break;
        }
        chunked |= line == "Transfer-Encoding: chunked\r\n";
    }
    assert!(chunked);
}

fn read_event(stream: &mut impl BufRead) -> serde_json::Value {
    let mut line = String::new();
    stream.read_line(&mut line).unwrap();
    let size = usize::from_str_radix(line.trim_end(), 16).unwrap();
    assert!(size > 0);
    let mut event = vec![0; size];
    stream.read_exact(&mut event).unwrap();
    let mut delimiter = [0; 2];
    stream.read_exact(&mut delimiter).unwrap();
    assert_eq!(&delimiter, b"\r\n");
    serde_json::from_slice(&event).unwrap()
}

fn make_checkpoint(path: &std::path::Path) {
    let model = Gpt::new(
        GptConfig {
            vocab_size: 256,
            context_length: 96,
            d_model: 96,
            heads: 6,
            layers: 2,
            mlp_ratio: 2,
            tie_embeddings: true,
        },
        47,
    )
    .unwrap();
    let data = TextDataset::from_bytes(b"hello world ".repeat(128)).unwrap();
    let trainer = Trainer::new(
        &data,
        model,
        TrainConfig {
            batch_size: 1,
            accumulation_steps: 1,
            max_grad_norm: 1.0,
            schedule: WarmupCosine::new(0.01, 0.001, 0, 3).unwrap(),
        },
        AdamWConfig::default(),
        47,
    )
    .unwrap();
    trainer.save_checkpoint(path).unwrap();
}

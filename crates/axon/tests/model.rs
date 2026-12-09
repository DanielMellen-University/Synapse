use std::{fs, path::PathBuf};

use axon::Model;
use synapse::{
    data::{ByteTokenizer, TextDataset},
    nn::{Gpt, GptConfig, Module},
    optim::{AdamWConfig, WarmupCosine},
    train::{TrainConfig, Trainer},
};

#[test]
fn checkpoint_logits_match_the_trained_model() {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("axon-parity-{}.syn", std::process::id()));
    let data = TextDataset::from_bytes(b"hello world ".repeat(12)).unwrap();
    let config = GptConfig {
        vocab_size: ByteTokenizer::VOCAB_SIZE,
        context_length: 8,
        d_model: 16,
        heads: 4,
        layers: 2,
        mlp_ratio: 2,
        tie_embeddings: true,
    };
    let mut trainer = Trainer::new(
        &data,
        Gpt::new(config, 47).unwrap(),
        TrainConfig {
            batch_size: 1,
            accumulation_steps: 1,
            max_grad_norm: 1.0,
            schedule: WarmupCosine::new(0.01, 0.001, 0, 3).unwrap(),
        },
        AdamWConfig::default(),
        1,
    )
    .unwrap();
    trainer.step().unwrap();
    trainer.save_checkpoint(&path).unwrap();
    let model = Model::load(&path).unwrap();
    let mut checkpoint = fs::read(&path).unwrap();
    checkpoint.pop().unwrap();
    fs::write(&path, &checkpoint).unwrap();
    assert!(Model::load(&path).is_err());
    checkpoint.extend([0, 0]);
    fs::write(&path, &checkpoint).unwrap();
    assert!(Model::load(&path).is_err());
    fs::remove_file(path).unwrap();
    let ids = [104, 101, 108, 108, 111];
    assert_eq!(model.config(), config);
    let logits = model.logits(&ids).unwrap();
    assert!(!logits.requires_grad());
    assert_eq!(
        logits.to_vec(),
        trainer.model().forward(&ids).unwrap().to_vec()
    );
}

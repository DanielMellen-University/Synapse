use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

use synapse::{
    data::{ByteTokenizer, TextDataset},
    nn::{Gpt, GptConfig, Module},
    optim::{AdamWConfig, WarmupCosine},
    train::{Checkpoint, TrainConfig, Trainer},
};

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "synapse-training-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn corpus() -> Vec<u8> {
    b"sun moon stars\n".repeat(64)
}

fn trainer(dataset: &TextDataset) -> Trainer<'_> {
    let model = Gpt::new(
        GptConfig {
            vocab_size: ByteTokenizer::VOCAB_SIZE,
            context_length: 8,
            d_model: 12,
            heads: 3,
            layers: 1,
            mlp_ratio: 2,
            tie_embeddings: true,
        },
        21,
    )
    .unwrap();
    Trainer::new(
        dataset,
        model,
        TrainConfig {
            batch_size: 2,
            accumulation_steps: 2,
            max_grad_norm: 0.75,
            schedule: WarmupCosine::new(0.025, 0.005, 2, 22).unwrap(),
        },
        AdamWConfig::default(),
        47,
    )
    .unwrap()
}

#[test]
fn checkpoints_round_trip_before_and_after_the_first_update() {
    let directory = TestDirectory::new();
    let corpus_path = directory.0.join("corpus.txt");
    let checkpoint = directory.0.join("model.syn");
    let rewritten = directory.0.join("rewritten.syn");
    fs::write(&corpus_path, corpus()).unwrap();
    let dataset = TextDataset::from_file(&corpus_path).unwrap();
    let mut trainer = trainer(&dataset);
    let prompt = ByteTokenizer::encode(b"sun");
    for step in 0..=1 {
        if step != 0 {
            trainer.step().unwrap();
        }
        trainer.save_checkpoint(&checkpoint).unwrap();
        let restored = Checkpoint::load(&checkpoint)
            .unwrap()
            .resume(&dataset)
            .unwrap();
        assert_eq!(restored.completed_steps(), step);
        assert_eq!(restored.config(), trainer.config());
        restored.save_checkpoint(&rewritten).unwrap();
        assert_eq!(
            fs::read(&checkpoint).unwrap(),
            fs::read(&rewritten).unwrap()
        );

        let model = Checkpoint::load(&checkpoint).unwrap().into_model();
        assert_eq!(model.config(), trainer.model().config());
        assert_eq!(
            model.forward(&prompt).unwrap().to_vec(),
            trainer.model().forward(&prompt).unwrap().to_vec()
        );
    }
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 3);

    let mut altered = corpus();
    altered[0] ^= 1;
    let other = TextDataset::from_bytes(altered).unwrap();
    assert!(
        Checkpoint::load(&checkpoint)
            .unwrap()
            .resume(&other)
            .is_err()
    );

    let mut bytes = fs::read(&checkpoint).unwrap();
    bytes.push(0);
    fs::write(&rewritten, &bytes).unwrap();
    assert!(Checkpoint::load(&rewritten).is_err());
    fs::write(&rewritten, &bytes[..bytes.len() - 2]).unwrap();
    assert!(Checkpoint::load(&rewritten).is_err());
    bytes[8] = 2;
    fs::write(&rewritten, &bytes[..bytes.len() - 1]).unwrap();
    assert!(Checkpoint::load(&rewritten).is_err());
}

#[test]
fn resumed_training_matches_uninterrupted_training_bit_for_bit() {
    let directory = TestDirectory::new();
    let interrupted_path = directory.0.join("interrupted.syn");
    let resumed_path = directory.0.join("resumed.syn");
    let uninterrupted_path = directory.0.join("uninterrupted.syn");
    let dataset = TextDataset::from_bytes(corpus()).unwrap();
    let mut uninterrupted = trainer(&dataset);
    let mut interrupted = trainer(&dataset);

    for _ in 0..3 {
        uninterrupted.step().unwrap();
        interrupted.step().unwrap();
    }
    interrupted.save_checkpoint(&interrupted_path).unwrap();
    let mut resumed = Checkpoint::load(&interrupted_path)
        .unwrap()
        .resume(&dataset)
        .unwrap();
    for _ in 0..5 {
        // Changing the evaluation cadence must leave the training RNG alone.
        resumed.validation_loss(2, 123).unwrap();
        let expected = uninterrupted.step().unwrap();
        let actual = resumed.step().unwrap();
        assert_eq!(actual.step, expected.step);
        assert_eq!(actual.loss.to_bits(), expected.loss.to_bits());
        assert_eq!(
            actual.learning_rate.to_bits(),
            expected.learning_rate.to_bits()
        );
    }
    uninterrupted.save_checkpoint(&uninterrupted_path).unwrap();
    resumed.save_checkpoint(&resumed_path).unwrap();
    assert_eq!(
        fs::read(&uninterrupted_path).unwrap(),
        fs::read(&resumed_path).unwrap()
    );
}

#[test]
fn fixed_seed_training_reduces_validation_loss() {
    let dataset = TextDataset::from_bytes(corpus()).unwrap();
    let mut trainer = trainer(&dataset);
    let initial = trainer.validation_loss(3, 17).unwrap();
    for _ in 0..24 {
        trainer.step().unwrap();
    }
    let final_loss = trainer.validation_loss(3, 17).unwrap();
    assert!(
        final_loss < initial * 0.7,
        "validation loss went from {initial} to {final_loss}"
    );
}

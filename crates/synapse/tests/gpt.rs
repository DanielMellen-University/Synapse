use synapse::{
    Tensor,
    nn::{Gpt, GptConfig, Module, Sampling},
};

const CONFIG: GptConfig = GptConfig {
    vocab_size: 3,
    context_length: 3,
    d_model: 4,
    heads: 2,
    layers: 1,
    mlp_ratio: 2,
    tie_embeddings: false,
};
const TOKENS: [usize; 3] = [1, 0, 1];

fn fixture_model() -> Gpt {
    let mut model = Gpt::new(CONFIG, 0).unwrap();
    for (parameter_index, (name, parameter)) in model.named_parameters_mut().into_iter().enumerate()
    {
        let original = parameter.tensor();
        let offset = if name.ends_with(".gain") { 1.0 } else { 0.0 };
        let data = (0..original.len())
            .map(|index| {
                let pattern = (7 + 13 * parameter_index + 17 * index + 3 * index * index) % 29;
                offset + (pattern as f32 - 14.0) * 0.025
            })
            .collect();
        parameter
            .replace(Tensor::from_vec(original.shape(), data).unwrap())
            .unwrap();
    }
    model
}

fn logit_seed() -> Tensor {
    Tensor::from_vec(
        &[3, 3],
        vec![0.2, -0.7, 0.3, 0.8, 0.4, -0.5, -0.6, 0.9, 0.1],
    )
    .unwrap()
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() < 3e-6,
            "index {index}: got {actual}, expected {expected}"
        );
    }
}

#[test]
fn gpt_matches_fixed_logits_and_parameter_gradients() {
    let model = fixture_model();
    let logits = model.forward(&TOKENS).unwrap();
    assert_eq!(logits.shape(), &[3, 3]);
    // Independent f64 scalar reference with explicit prefix loops and central differences.
    assert_close(
        &logits.to_vec(),
        &[
            0.381_001_2,
            0.358_865_17,
            0.235_809_9,
            0.626_168_3,
            0.215_095_98,
            -0.147_252_2,
            0.614_390_7,
            0.303_254_46,
            0.045_354_27,
        ],
    );
    logits.backward_with(&logit_seed()).unwrap();
    let parameters = model.named_parameters();
    let gradient = |name| {
        parameters
            .iter()
            .find(|(key, _)| key == name)
            .unwrap()
            .1
            .grad()
            .unwrap()
            .to_vec()
    };
    assert_close(
        &gradient("token_embedding.weight"),
        &[
            -0.000_762_05,
            -0.012_231_28,
            -0.016_631_93,
            0.029_625_26,
            -0.124_568_51,
            0.367_342_32,
            -0.324_411_96,
            0.081_638_13,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
    );
    assert_close(
        &gradient("blocks.0.mlp_down.bias"),
        &[0.056_087_03, 0.264_365_8, -0.131_107_73, -0.189_345_1],
    );
}

#[test]
fn cached_logits_match_a_full_pass_with_multiple_append_sizes() {
    let model = fixture_model();
    let full = model.forward(&TOKENS).unwrap().to_vec();
    let mut cache = model.new_cache();
    assert!(cache.is_empty());
    for split in [1, 2, 3] {
        let first = model.forward_cached(&TOKENS[..split], &mut cache).unwrap();
        assert_eq!(cache.len(), split);
        let second = model.forward_cached(&TOKENS[split..], &mut cache).unwrap();
        let combined: Vec<_> = first.to_vec().into_iter().chain(second.to_vec()).collect();
        assert_close(&combined, &full);
        assert!(!first.requires_grad());
        cache.clear();
    }
}

#[test]
fn cached_greedy_and_seeded_continuations_match_the_full_prefix() {
    let sampling = Sampling::Temperature {
        temperature: 0.8,
        top_k: Some(4),
    };
    for tie_embeddings in [false, true] {
        let model = Gpt::new(
            GptConfig {
                vocab_size: 9,
                context_length: 32,
                d_model: 16,
                heads: 4,
                layers: 3,
                tie_embeddings,
                ..CONFIG
            },
            23,
        )
        .unwrap();
        for prompt in [&[1][..], &[2, 5, 0, 8][..], &[1, 6, 0, 1, 6][..]] {
            for sampling in [Sampling::Greedy, sampling] {
                for count in [0, 8, 32 - prompt.len()] {
                    assert_eq!(
                        model.generate_cached(prompt, count, sampling, 47).unwrap(),
                        model.generate(prompt, count, sampling, 47).unwrap()
                    );
                }
            }
        }
        assert_eq!(
            model.generate_cached(&[], 0, sampling, 0),
            Err(synapse::TensorError::EmptyPrompt)
        );
    }
}

#[test]
fn packed_batch_keeps_variable_length_histories_independent() {
    let model = fixture_model();
    let mut first = model.new_cache();
    let mut second = model.new_cache();
    model.forward_cached(&[2], &mut first).unwrap();
    let output = model
        .forward_cached_batch(&mut [(&[1, 0], &mut first), (&[0], &mut second)])
        .unwrap();
    let expected = [
        model.forward(&[2, 1, 0]).unwrap().to_vec()[3..].to_vec(),
        model.forward(&[0]).unwrap().to_vec(),
    ]
    .concat();
    assert_close(&output.to_vec(), &expected);
    assert_eq!((first.len(), second.len()), (3, 1));
    assert!(
        model
            .forward_cached_batch(&mut [(&[], &mut first), (&[3], &mut second)])
            .is_err()
    );
    assert_eq!((first.len(), second.len()), (3, 1));
}

#[test]
fn cache_preserves_history_after_rejected_tokens() {
    let model = fixture_model();
    let mut cache = model.new_cache();
    model.forward_cached(&TOKENS[..1], &mut cache).unwrap();
    assert!(
        model
            .forward_cached(&[CONFIG.vocab_size], &mut cache)
            .is_err()
    );
    assert!(model.forward_cached(&[0; 3], &mut cache).is_err());
    let other = Gpt::new(
        GptConfig {
            layers: 2,
            ..CONFIG
        },
        2,
    )
    .unwrap();
    assert!(matches!(
        other.forward_cached(&[1], &mut cache),
        Err(synapse::TensorError::IncompatibleGptCache)
    ));
    assert_eq!(cache.len(), 1);
    let remaining = model.forward_cached(&TOKENS[1..], &mut cache).unwrap();
    assert_close(
        &remaining.to_vec(),
        &model.forward(&TOKENS).unwrap().to_vec()[3..],
    );
}

#[test]
fn future_tokens_do_not_affect_earlier_logits_or_receive_gradients_from_them() {
    let model = fixture_model();
    let baseline = model.forward(&[1, 0, 1]).unwrap();
    let changed = model.forward(&[1, 0, 2]).unwrap();
    let prefix = model.forward(&[1, 0]).unwrap();
    let baseline = baseline.to_vec();
    let changed_values = changed.as_slice().unwrap();
    assert_close(&baseline[..6], &changed_values[..6]);
    assert_close(&baseline[..6], prefix.as_slice().unwrap());
    assert!((baseline[6] - changed_values[6]).abs() > 0.01);

    let seed =
        Tensor::from_vec(&[3, 3], vec![0.6, -0.2, 0.9, -0.3, 0.5, 0.1, 0.0, 0.0, 0.0]).unwrap();
    changed.backward_with(&seed).unwrap();
    for (name, parameter) in model.named_parameters() {
        if name == "token_embedding.weight" || name == "position_embedding.weight" {
            let gradient = parameter.grad().unwrap().to_vec();
            assert!(gradient[..8].iter().any(|&value| value.abs() > 1e-6));
            assert_eq!(gradient[8..], [0.0; 4], "{name}");
        }
    }
}

#[test]
fn all_tiny_gpt_parameters_pass_finite_differences() {
    let model = fixture_model();
    let inputs: Vec<_> = model
        .parameters()
        .into_iter()
        .map(|parameter| parameter.tensor().clone())
        .collect();
    let seed = logit_seed();
    synapse::gradcheck(
        &inputs,
        |values| {
            let mut model = Gpt::new(CONFIG, 0)?;
            for (parameter, value) in model.parameters_mut().into_iter().zip(values) {
                *parameter = synapse::nn::Parameter::new(value.clone());
            }
            Ok(model.forward(&TOKENS)?.multiply(&seed)?.sum_tensor())
        },
        synapse::GradCheckOptions::default(),
    )
    .unwrap();
}

#[test]
fn tiny_gpt_memorizes_a_fixed_sequence() {
    use synapse::{
        nn::cross_entropy,
        no_grad,
        optim::{AdamW, AdamWConfig, Optimizer},
    };

    let sequence = [0, 1, 0, 1, 2, 0, 1];
    let inputs = &sequence[..sequence.len() - 1];
    let targets: Vec<_> = sequence[1..].iter().map(|&token| token as i64).collect();
    let mut model = Gpt::new(
        GptConfig {
            context_length: sequence.len(),
            d_model: 8,
            tie_embeddings: true,
            ..CONFIG
        },
        47,
    )
    .unwrap();
    let mut optimizer = AdamW::new(AdamWConfig {
        learning_rate: 0.035,
        ..AdamWConfig::default()
    })
    .unwrap();
    let loss =
        |model: &Gpt| cross_entropy(&model.forward(inputs).unwrap(), &targets, None).unwrap();
    let initial = no_grad(|| loss(&model)).get(&[]).unwrap();

    for _ in 0..100 {
        model.zero_grad();
        loss(&model).backward().unwrap();
        optimizer.step(model.named_parameters_mut()).unwrap();
    }

    let final_loss = no_grad(|| loss(&model)).get(&[]).unwrap();
    assert!(
        final_loss < initial * 0.1 && final_loss < 0.05,
        "sequence loss went from {initial} to {final_loss}"
    );
    assert_eq!(
        model
            .generate_greedy(&sequence[..1], sequence.len() - 1)
            .unwrap(),
        &sequence[1..]
    );
}

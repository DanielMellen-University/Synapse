use synapse::{
    Tensor,
    nn::{Linear, Module, cross_entropy},
    no_grad,
    optim::{AdamW, AdamWConfig, Optimizer, Sgd, SgdConfig, WarmupCosine, clip_grad_norm},
};

fn fit_toy_classifier(optimizer: &mut dyn Optimizer, learning_rate: impl Fn(u64) -> f32) {
    let features = Tensor::from_vec(
        &[9, 2],
        vec![
            -2.0, -1.0, -1.5, -1.0, -1.0, -2.0, 2.0, -1.0, 1.5, -1.0, 1.0, -2.0, 0.0, 2.0, -0.5,
            1.0, 0.5, 1.0,
        ],
    )
    .unwrap();
    let labels = [0, 0, 0, 1, 1, 1, 2, 2, 2];
    let mut model = Linear::new(2, 3, true, 17).unwrap();
    let evaluate =
        |model: &Linear| cross_entropy(&model.forward(&features).unwrap(), &labels, None).unwrap();
    let initial = no_grad(|| evaluate(&model)).to_vec()[0];
    let mut clipped = false;

    for step in 0..100 {
        model.zero_grad();
        evaluate(&model).backward().unwrap();
        clipped |= clip_grad_norm(&model.parameters(), 0.5).unwrap() > 0.5;
        optimizer.set_learning_rate(learning_rate(step)).unwrap();
        optimizer.step(model.named_parameters_mut()).unwrap();
    }

    let loss = no_grad(|| evaluate(&model)).to_vec()[0];
    assert!(
        loss < initial * 0.1,
        "classification loss went from {initial} to {loss}"
    );
    assert!(clipped);
    let logits = no_grad(|| model.forward(&features)).unwrap().to_vec();
    let (rows, remainder) = logits.as_chunks::<3>();
    assert!(remainder.is_empty());
    assert_eq!(rows.len(), labels.len());
    for (row, label) in rows.iter().zip(labels) {
        let (prediction, _) = row
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .unwrap();
        assert_eq!(prediction as i64, label);
    }
}

#[test]
fn sgd_fits_a_fixed_seed_classification_problem() {
    let mut optimizer = Sgd::new(SgdConfig {
        learning_rate: 0.2,
        momentum: 0.8,
        ..SgdConfig::default()
    })
    .unwrap();
    fit_toy_classifier(&mut optimizer, |_| 0.2);
}

#[test]
fn adamw_fits_a_fixed_seed_classification_problem_with_a_schedule() {
    let mut optimizer = AdamW::new(AdamWConfig::default()).unwrap();
    let schedule = WarmupCosine::new(0.12, 0.02, 4, 76).unwrap();
    fit_toy_classifier(&mut optimizer, |step| schedule.learning_rate(step));
}

use synapse::{Tensor, nn::cross_entropy};

#[test]
fn cross_entropy_matches_hand_computed_mean_and_gradient() {
    let logits = Tensor::from_vec(&[2, 2], vec![0.0, 3.0f32.ln(), 0.0, 0.0])
        .unwrap()
        .with_grad();
    let loss = cross_entropy(&logits, &[1, 0], None).unwrap();
    assert_eq!(loss.shape(), &[]);
    assert!((loss.to_vec()[0] - (8.0f32 / 3.0).ln() / 2.0).abs() < 1e-7);

    loss.backward_with(&Tensor::scalar(2.0)).unwrap();
    let gradient = logits.grad().unwrap().to_vec();
    for (actual, expected) in gradient.into_iter().zip([0.25, -0.25, -0.5, 0.5]) {
        assert!((actual - expected).abs() < 1e-7);
    }
}

#[test]
fn cross_entropy_preserves_loss_and_gradient_for_confident_predictions() {
    let logits = Tensor::from_vec(&[2], vec![-40.0, 0.0])
        .unwrap()
        .with_grad();
    let loss = cross_entropy(&logits, &[1], None).unwrap();
    let expected = (-40.0f32).exp();
    assert!((loss.to_vec()[0] / expected - 1.0).abs() < 1e-6);
    loss.backward().unwrap();
    for (actual, expected) in logits
        .grad()
        .unwrap()
        .to_vec()
        .into_iter()
        .zip([expected, -expected])
    {
        assert!((actual / expected - 1.0).abs() < 1e-6);
    }
}

#[test]
fn cross_entropy_handles_large_offsets_and_averages_before_narrowing() {
    let logits = Tensor::from_vec(&[2, 2], vec![1000.0, 1000.0, -1000.0, -999.0]).unwrap();
    let expected = (2.0f32.ln() + (-1.0f32).exp().ln_1p()) / 2.0;
    let loss = cross_entropy(&logits, &[0, 1], None).unwrap();
    assert!((loss.to_vec()[0] - expected).abs() < 1e-6);

    let extreme = Tensor::from_vec(&[2, 2], vec![f32::MAX, -f32::MAX, 0.0, 0.0]).unwrap();
    assert_eq!(
        cross_entropy(&extreme, &[1, 1], None).unwrap().to_vec(),
        [f32::MAX]
    );
}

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

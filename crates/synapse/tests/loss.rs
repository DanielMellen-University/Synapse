use synapse::{GradCheckOptions, Tensor, TensorError, gradcheck, nn::cross_entropy, no_grad};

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

#[test]
fn cross_entropy_matches_finite_differences_with_strided_logits_and_ignored_targets() {
    let input = Tensor::from_vec(&[3, 2, 2], (0..12).map(|i| i as f32 / 10.0).collect()).unwrap();
    gradcheck(
        &[input],
        |x| cross_entropy(&x[0].transpose(0, 2)?, &[0, -100, 2, 1], Some(-100)),
        GradCheckOptions::default(),
    )
    .unwrap();
}

#[test]
fn cross_entropy_excludes_ignored_rows_from_both_passes() {
    let logits = Tensor::from_vec(&[2, 2], vec![f32::NAN, f32::INFINITY, 0.0, 0.0])
        .unwrap()
        .with_grad();
    let loss = cross_entropy(&logits, &[0, 1], Some(0)).unwrap();
    assert_eq!(loss.to_vec(), [2.0f32.ln()]);
    loss.backward().unwrap();
    assert_eq!(logits.grad().unwrap().to_vec(), [0.0, 0.0, 0.5, -0.5]);
    assert!(
        !no_grad(|| cross_entropy(&logits, &[0, 1], Some(0)))
            .unwrap()
            .requires_grad()
    );

    logits.zero_grad();
    let all_ignored = cross_entropy(&logits, &[-100; 2], Some(-100)).unwrap();
    assert_eq!(all_ignored.to_vec(), [0.0]);
    all_ignored.backward().unwrap();
    assert_eq!(logits.grad().unwrap().to_vec(), [0.0; 4]);
}

#[test]
fn cross_entropy_checks_logit_shapes_target_count_and_class_indices() {
    for shape in [&[][..], &[2, 0]] {
        let logits = Tensor::zeros(shape).unwrap();
        assert_eq!(
            cross_entropy(&logits, &[], None).unwrap_err(),
            TensorError::ClassShape {
                shape: shape.to_vec()
            }
        );
    }

    let logits = Tensor::zeros(&[0, 2]).unwrap().with_grad();
    let loss = cross_entropy(&logits, &[], None).unwrap();
    assert_eq!(loss.to_vec(), [0.0]);
    loss.backward().unwrap();
    assert_eq!(logits.grad().unwrap().shape(), &[0, 2]);

    let logits = Tensor::zeros(&[2, 2]).unwrap();
    assert_eq!(
        cross_entropy(&logits, &[0], None).unwrap_err(),
        TensorError::TargetCount {
            expected: 2,
            actual: 1
        }
    );
    for target in [-1, 2, i64::MAX] {
        assert_eq!(
            cross_entropy(&logits, &[0, target], None).unwrap_err(),
            TensorError::TargetIndex {
                row: 1,
                target,
                classes: 2
            }
        );
    }
}

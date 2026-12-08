use synapse::{
    Tensor,
    nn::{Linear, Module, Parameter},
    optim::{AdamW, AdamWConfig, Optimizer, OptimizerError, Sgd, SgdConfig, clip_grad_norm},
};

#[test]
fn sgd_updates_module_parameters_by_their_accumulated_gradient() {
    let weight = Tensor::from_vec(&[1, 2], vec![2.0, -1.0]).unwrap();
    let mut model =
        Linear::from_tensors(weight, Some(Tensor::scalar(0.5).reshape(&[1]).unwrap())).unwrap();
    let input = Tensor::from_vec(&[2], vec![3.0, -4.0]).unwrap();
    model
        .forward(&input)
        .unwrap()
        .sum_tensor()
        .backward()
        .unwrap();

    let mut sgd = Sgd::new(SgdConfig {
        learning_rate: 0.25,
        ..SgdConfig::default()
    })
    .unwrap();
    let optimizer: &mut dyn Optimizer = &mut sgd;
    optimizer.step(model.named_parameters_mut()).unwrap();
    let parameters = model.parameters();
    assert_eq!(parameters[0].tensor().to_vec(), [1.25, 0.0]);
    assert_eq!(parameters[1].tensor().to_vec(), [0.25]);
    assert!(
        parameters
            .iter()
            .all(|parameter| parameter.grad().is_none())
    );

    optimizer.step(model.named_parameters_mut()).unwrap();
    assert_eq!(model.parameters()[0].tensor().to_vec(), [1.25, 0.0]);
    assert!(sgd.state().is_empty());
}

#[test]
fn sgd_carries_velocity_over_steps_in_parameter_name_order() {
    let weight = Tensor::from_vec(&[1, 2], vec![2.0, -1.0]).unwrap();
    let bias = Tensor::from_vec(&[1], vec![0.5]).unwrap();
    let mut model = Linear::from_tensors(weight, Some(bias)).unwrap();
    let mut optimizer = Sgd::new(SgdConfig {
        learning_rate: 0.25,
        momentum: 0.5,
        ..SgdConfig::default()
    })
    .unwrap();

    for (input, weight, bias, velocity) in [
        ([2.0, -4.0], [1.5, 0.0], 0.25, [2.0, -4.0]),
        ([-2.0, 2.0], [1.75, 0.0], -0.125, [-1.0, 0.0]),
    ] {
        let input = Tensor::from_vec(&[2], input.to_vec()).unwrap();
        model
            .forward(&input)
            .unwrap()
            .sum_tensor()
            .backward()
            .unwrap();
        optimizer.step(model.named_parameters_mut()).unwrap();
        assert_eq!(model.parameters()[0].tensor().to_vec(), weight);
        assert_eq!(model.parameters()[1].tensor().to_vec(), [bias]);
        assert_eq!(optimizer.state()["weight"].shape, [1, 2]);
        assert_eq!(optimizer.state()["weight"].velocity, velocity);
    }
    assert_eq!(optimizer.state()["bias"].velocity, [1.5]);
    assert!(
        optimizer
            .state()
            .keys()
            .map(String::as_str)
            .eq(["bias", "weight"])
    );
}

#[test]
fn sgd_adds_weight_decay_before_accumulating_momentum() {
    let mut model = Linear::from_tensors(Tensor::full(&[1, 1], 2.0).unwrap(), None).unwrap();
    let mut optimizer = Sgd::new(SgdConfig {
        learning_rate: 0.25,
        momentum: 0.5,
        weight_decay: 0.5,
    })
    .unwrap();

    for (grad, weight, velocity) in [(3.0, 1.0, 4.0), (-1.0, 0.625, 1.5)] {
        let input = Tensor::full(&[1], grad).unwrap();
        model
            .forward(&input)
            .unwrap()
            .sum_tensor()
            .backward()
            .unwrap();
        optimizer.step(model.named_parameters_mut()).unwrap();
        assert_eq!(model.parameters()[0].tensor().to_vec(), [weight]);
        assert_eq!(optimizer.state()["weight"].velocity, [velocity]);
    }

    optimizer.step(model.named_parameters_mut()).unwrap();
    assert_eq!(model.parameters()[0].tensor().to_vec(), [0.625]);
    assert_eq!(optimizer.state()["weight"].velocity, [1.5]);
}

#[test]
fn adamw_matches_a_bias_corrected_step_with_decoupled_weight_decay() {
    let weight = Tensor::from_vec(&[1, 2], vec![2.0, -1.0]).unwrap();
    let bias = Tensor::from_vec(&[1], vec![0.5]).unwrap();
    let mut model = Linear::from_tensors(weight, Some(bias)).unwrap();
    let input = Tensor::from_vec(&[2], vec![3.0, -4.0]).unwrap();
    model
        .forward(&input)
        .unwrap()
        .sum_tensor()
        .backward()
        .unwrap();

    let mut optimizer = AdamW::new(AdamWConfig {
        learning_rate: 0.25,
        betas: (0.5, 0.75),
        eps: 0.5,
        weight_decay: 0.5,
    })
    .unwrap();
    optimizer.step(model.named_parameters_mut()).unwrap();
    let parameters = model.parameters();
    let weights = parameters[0].tensor().to_vec();
    assert!((weights[0] - (1.75 - 0.25 * 3.0 / 3.5)).abs() < 1e-7);
    assert!((weights[1] - (-0.875 + 0.25 * 4.0 / 4.5)).abs() < 1e-7);
    assert!((parameters[1].tensor().to_vec()[0] - (0.4375 - 0.25 / 1.5)).abs() < 1e-7);

    let state = &optimizer.state()["weight"];
    assert_eq!(state.shape, [1, 2]);
    assert_eq!(state.step, 1);
    assert_eq!(state.first_moment, [1.5, -2.0]);
    assert_eq!(state.second_moment, [2.25, 4.0]);
    assert!(
        optimizer
            .state()
            .keys()
            .map(String::as_str)
            .eq(["bias", "weight"])
    );
}

#[test]
fn adamw_bias_correction_uses_each_parameters_update_count() {
    let weight = Tensor::full(&[1, 1], 2.0).unwrap();
    let bias = Tensor::full(&[1], 0.5).unwrap();
    let mut model = Linear::from_tensors(weight, Some(bias)).unwrap();
    let mut optimizer = AdamW::new(AdamWConfig {
        learning_rate: 0.25,
        betas: (0.5, 0.75),
        eps: 1.0,
        weight_decay: 0.0,
    })
    .unwrap();
    model.parameters()[0]
        .tensor()
        .sum_tensor()
        .backward()
        .unwrap();
    optimizer.step(model.named_parameters_mut()).unwrap();
    assert_eq!(model.parameters()[0].tensor().to_vec(), [1.875]);
    assert_eq!(model.parameters()[1].tensor().to_vec(), [0.5]);
    assert!(!optimizer.state().contains_key("bias"));

    let parameters = model.parameters();
    parameters[0]
        .tensor()
        .backward_with(&Tensor::full(&[1, 1], 3.0).unwrap())
        .unwrap();
    parameters[1]
        .tensor()
        .backward_with(&Tensor::full(&[1], -2.0).unwrap())
        .unwrap();
    let mut parameters = model.named_parameters_mut();
    parameters.reverse();
    optimizer.step(parameters).unwrap();
    let expected_weight = 1.875 - 0.25 * (7.0 / 3.0) / ((39.0f32 / 7.0).sqrt() + 1.0);
    assert!((model.parameters()[0].tensor().to_vec()[0] - expected_weight).abs() < 1e-7);
    assert!((model.parameters()[1].tensor().to_vec()[0] - (0.5 + 0.25 * 2.0 / 3.0)).abs() < 1e-7);
    assert_eq!(optimizer.state()["weight"].step, 2);
    assert_eq!(optimizer.state()["weight"].first_moment, [1.75]);
    assert_eq!(optimizer.state()["weight"].second_moment, [2.4375]);
    assert_eq!(optimizer.state()["bias"].step, 1);

    let state = optimizer.state().clone();
    optimizer.step(model.named_parameters_mut()).unwrap();
    assert_eq!(optimizer.state(), &state);
}

#[test]
fn adamw_keeps_the_second_moment_finite_for_a_large_gradient() {
    let mut model = Linear::from_tensors(Tensor::zeros(&[1, 1]).unwrap(), None).unwrap();
    let mut optimizer = AdamW::new(AdamWConfig {
        learning_rate: 0.25,
        ..AdamWConfig::default()
    })
    .unwrap();
    let seed = Tensor::full(&[1, 1], f32::MAX).unwrap();
    model.parameters()[0].tensor().backward_with(&seed).unwrap();
    optimizer.step(model.named_parameters_mut()).unwrap();
    assert_eq!(model.parameters()[0].tensor().to_vec(), [-0.25]);
    assert!(optimizer.state()["weight"].second_moment[0].is_finite());
}

#[test]
fn clips_the_global_norm_and_counts_shared_gradients_once() {
    let first = Parameter::new(Tensor::scalar(0.0));
    let shared = Parameter::new(first.tensor().clone());
    let second = Parameter::new(Tensor::scalar(0.0));
    let unused = Parameter::new(Tensor::scalar(0.0));
    first.tensor().backward_with(&Tensor::scalar(3.0)).unwrap();
    second
        .tensor()
        .backward_with(&Tensor::scalar(-4.0))
        .unwrap();
    let parameters = [&first, &shared, &second, &unused];
    assert_eq!(clip_grad_norm(&parameters, 10.0).unwrap(), 5.0);
    assert_eq!(first.grad().unwrap().to_vec(), [3.0]);
    assert_eq!(clip_grad_norm(&parameters, 2.5).unwrap(), 5.0);
    assert_eq!(first.grad().unwrap().to_vec(), [1.5]);
    assert_eq!(shared.grad().unwrap().to_vec(), [1.5]);
    assert_eq!(second.grad().unwrap().to_vec(), [-2.0]);
    assert!(unused.grad().is_none());
    assert_eq!(clip_grad_norm(&parameters, 0.0).unwrap(), 2.5);
    assert_eq!(clip_grad_norm(&parameters, 0.0).unwrap(), 0.0);
}

#[test]
fn clipping_handles_large_strided_gradients_and_rejects_nonfinite_norms() {
    let first = Parameter::new(Tensor::zeros(&[2, 2]).unwrap());
    let seed = Tensor::from_vec(&[2, 2], vec![f32::MAX, 0.0, -f32::MAX, 0.0])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    first.tensor().backward_with(&seed).unwrap();
    let norm = clip_grad_norm(&[&first], 1.0).unwrap();
    assert!(norm > f64::from(f32::MAX));
    let scale = 0.5f32.sqrt();
    assert_eq!(first.grad().unwrap().to_vec(), [scale, -scale, 0.0, 0.0]);

    let second = Parameter::new(Tensor::scalar(0.0));
    second
        .tensor()
        .backward_with(&Tensor::scalar(f32::INFINITY))
        .unwrap();
    assert_eq!(
        clip_grad_norm(&[&first, &second], 0.5),
        Err(OptimizerError::NonFiniteGradientNorm)
    );
    assert_eq!(first.grad().unwrap().to_vec(), [scale, -scale, 0.0, 0.0]);
    assert_eq!(second.grad().unwrap().to_vec(), [f32::INFINITY]);
}

#[test]
fn optimizers_reject_ambiguous_parameter_registrations_before_updating() {
    let mut sgd = Sgd::new(SgdConfig {
        momentum: 0.5,
        ..SgdConfig::default()
    })
    .unwrap();
    let mut adamw = AdamW::new(AdamWConfig::default()).unwrap();
    for optimizer in [&mut sgd as &mut dyn Optimizer, &mut adamw] {
        let mut first = Parameter::new(Tensor::scalar(2.0));
        let mut duplicate_name = Parameter::new(Tensor::scalar(4.0));
        let mut shared_leaf = Parameter::new(first.tensor().clone());
        first.tensor().backward().unwrap();
        assert_eq!(
            optimizer.step(vec![
                ("weight".into(), &mut first),
                ("weight".into(), &mut duplicate_name)
            ]),
            Err(OptimizerError::DuplicateParameter {
                name: "weight".into()
            })
        );
        assert_eq!(
            optimizer.step(vec![
                ("weight".into(), &mut first),
                ("tied".into(), &mut shared_leaf)
            ]),
            Err(OptimizerError::SharedParameter {
                first: "weight".into(),
                second: "tied".into()
            })
        );
        assert_eq!(first.tensor().to_vec(), [2.0]);
        assert_eq!(first.grad().unwrap().to_vec(), [1.0]);
    }
    assert!(sgd.state().is_empty());
    assert!(adamw.state().is_empty());
}

#[test]
fn optimizers_validate_all_saved_shapes_before_replacing_parameters() {
    let mut sgd = Sgd::new(SgdConfig {
        momentum: 0.5,
        ..SgdConfig::default()
    })
    .unwrap();
    let mut adamw = AdamW::new(AdamWConfig::default()).unwrap();
    for optimizer in [&mut sgd as &mut dyn Optimizer, &mut adamw] {
        let mut first = Parameter::new(Tensor::scalar(2.0));
        let mut second = Parameter::new(Tensor::scalar(4.0));
        first.tensor().backward().unwrap();
        second.tensor().backward().unwrap();
        optimizer
            .step(vec![
                ("first".into(), &mut first),
                ("second".into(), &mut second),
            ])
            .unwrap();

        let mut resized = Parameter::new(Tensor::ones(&[1]).unwrap());
        let previous = first.tensor().to_vec();
        first.tensor().backward().unwrap();
        assert_eq!(
            optimizer.step(vec![
                ("first".into(), &mut first),
                ("second".into(), &mut resized)
            ]),
            Err(OptimizerError::StateShape {
                name: "second".into(),
                expected: vec![],
                actual: vec![1]
            })
        );
        assert_eq!(first.tensor().to_vec(), previous);
        assert_eq!(first.grad().unwrap().to_vec(), [1.0]);
    }
    assert_eq!(sgd.state()["first"].velocity, [1.0]);
    assert_eq!(adamw.state()["first"].step, 1);
}

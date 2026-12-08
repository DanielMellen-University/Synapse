use synapse::{
    Tensor,
    nn::{Linear, Module},
    optim::{AdamW, AdamWConfig, Optimizer, Sgd, SgdConfig},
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

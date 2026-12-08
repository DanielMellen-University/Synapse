use synapse::{
    Tensor,
    nn::{Linear, Module},
    optim::{Optimizer, Sgd, SgdConfig},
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
}

use synapse::{
    Tensor,
    nn::{CausalSelfAttention, Module},
};

fn diagonal(scales: [f32; 4]) -> Vec<f32> {
    let mut values = vec![0.0; 16];
    for (index, scale) in scales.into_iter().enumerate() {
        values[index * 5] = scale;
    }
    values
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() < 2e-6,
            "index {index}: got {actual}, expected {expected}"
        );
    }
}

#[test]
fn attention_matches_a_two_head_forward_and_backward_fixture() {
    let mut attention = CausalSelfAttention::new(4, 2, 3).unwrap();
    for (name, parameter) in attention.named_parameters_mut() {
        let weights = match name.as_str() {
            "query.weight" => diagonal([0.8, -0.4, 0.9, 1.2]),
            "key.weight" => diagonal([0.3, 0.7, -0.2, 0.4]),
            "value.weight" => diagonal([1.1, 0.6, -0.9, 0.8]),
            "output.weight" => vec![
                0.6, 0.2, -0.3, 0.1, -0.2, 0.4, 0.7, 0.3, 0.1, -0.5, 0.2, 0.8, 0.3, 0.2, -0.6, 0.4,
            ],
            _ => continue,
        };
        parameter
            .replace(Tensor::from_vec(&[4, 4], weights).unwrap())
            .unwrap();
    }
    let input = Tensor::from_vec(&[1, 2, 4], vec![0.4, -0.9, 1.2, 0.7, -0.5, 0.8, 0.3, -0.6])
        .unwrap()
        .with_grad();
    let seed =
        Tensor::from_vec(&[1, 2, 4], vec![0.3, -0.5, 0.2, 0.7, -0.6, 0.4, 0.8, -0.1]).unwrap();

    // Scalar f64 reference over each prefix, with central differences for gradients.
    let output = attention.forward(&input).unwrap();
    assert_eq!(output.shape(), &[1, 2, 4]);
    assert_close(
        &output.to_vec(),
        &[
            0.536,
            -0.892,
            0.546,
            0.896,
            0.160_493_8,
            -0.471_706_75,
            -0.113_951_98,
            0.336_021,
        ],
    );
    output.backward_with(&seed).unwrap();
    assert_close(
        &input.grad().unwrap().to_vec(),
        &[
            0.325_844,
            -0.185_020_1,
            0.476_159_2,
            0.474_058_24,
            -0.193_787_25,
            -0.102_854_84,
            -0.353_956_9,
            0.324_57,
        ],
    );

    let query = attention
        .named_parameters()
        .into_iter()
        .find(|(name, _)| name == "query.weight")
        .unwrap()
        .1;
    let diagonal_gradient: Vec<_> = query
        .grad()
        .unwrap()
        .to_vec()
        .into_iter()
        .step_by(5)
        .collect();
    assert_close(
        &diagonal_gradient,
        &[-0.000_035_47, -0.000_250_1, -0.001_265_9, -0.007_314_12],
    );
}

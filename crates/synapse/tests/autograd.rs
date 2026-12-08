use synapse::{GradCheckOptions, Tensor, gradcheck};

#[test]
fn checks_reshape_and_transpose_with_broadcasts_on_two_branches() {
    let input = Tensor::from_vec(&[2, 3], vec![0.5, -0.25, 0.75, 0.1, -0.3, 0.4]).unwrap();
    let bias = Tensor::from_vec(&[3], vec![0.1, 0.2, -0.1]).unwrap();
    let weights = Tensor::from_vec(&[2, 3], vec![0.2, 0.5, -0.4, 1.5, -1.0, 0.8]).unwrap();
    gradcheck(
        &[input, bias],
        |x| {
            let view = x[0].reshape(&[3, 2])?.transpose(0, 1)?;
            let weighted = view.multiply(&weights)?.add(&x[1])?;
            let correction = view.negate().mean_axis(0)?;
            weighted.add(&correction)?.exp().mean_tensor()
        },
        GradCheckOptions::default(),
    )
    .unwrap();
}

#[test]
fn checks_a_shared_matrix_product_and_broadcast_scalar_division() {
    let features = Tensor::from_vec(&[2, 3], vec![0.5, 0.2, 0.8, 0.3, 0.7, 0.4]).unwrap();
    let bias = Tensor::from_vec(&[2], vec![1.1, 1.4]).unwrap();
    let scale = Tensor::scalar(1.7);
    gradcheck(
        &[features, bias, scale],
        |x| {
            let gram = x[0].matmul(&x[0].transpose(0, 1)?)?;
            let scores = gram.add(&x[1])?.divide(&x[2])?.ln();
            scores.multiply(&scores)?.mean_tensor()
        },
        GradCheckOptions::default(),
    )
    .unwrap();
}

#[test]
fn checks_maxima_on_branches_with_a_common_ancestor() {
    let input = Tensor::from_vec(&[2, 3], vec![0.5, -0.1, 0.3, 0.2, 0.8, 0.1]).unwrap();
    let bias = Tensor::from_vec(&[3], vec![0.05, 0.1, -0.1]).unwrap();
    gradcheck(
        &[input, bias],
        |x| {
            let activated = x[0].add(&x[1])?.exp();
            let winners = activated.max_axis(1)?;
            let baseline = activated.mean_axis(0)?.max_tensor()?;
            winners.divide(&baseline)?.mean_tensor()
        },
        GradCheckOptions::default(),
    )
    .unwrap();
}

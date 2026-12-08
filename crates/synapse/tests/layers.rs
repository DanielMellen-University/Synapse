use synapse::{
    GradCheckOptions, Tensor, TensorError, gradcheck,
    nn::{Embedding, LayerNorm, Linear, Module, Parameter},
    no_grad,
};

struct Network {
    embedding: Embedding,
    norm: LayerNorm,
    projection: Linear,
}

impl Module<[usize]> for Network {
    fn forward(&self, ids: &[usize]) -> Result<Tensor, TensorError> {
        let features = self.embedding.forward(ids)?;
        self.projection.forward(&self.norm.forward(&features)?)
    }

    fn named_parameters(&self) -> Vec<(String, &Parameter)> {
        prefixed("embedding", self.embedding.named_parameters())
            .chain(prefixed("norm", self.norm.named_parameters()))
            .chain(prefixed("projection", self.projection.named_parameters()))
            .collect()
    }

    fn named_parameters_mut(&mut self) -> Vec<(String, &mut Parameter)> {
        prefixed("embedding", self.embedding.named_parameters_mut())
            .chain(prefixed("norm", self.norm.named_parameters_mut()))
            .chain(prefixed(
                "projection",
                self.projection.named_parameters_mut(),
            ))
            .collect()
    }
}

fn prefixed<T>(prefix: &str, parameters: Vec<(String, T)>) -> impl Iterator<Item = (String, T)> {
    parameters
        .into_iter()
        .map(move |(name, parameter)| (format!("{prefix}.{name}"), parameter))
}

#[test]
fn checks_composed_forward_and_gradients_for_all_registered_parameters() {
    let embedding =
        Tensor::from_vec(&[3, 3], vec![1.0, 2.0, 3.0, 0.1, 0.3, -0.4, 6.0, 5.0, 4.0]).unwrap();
    let gain = Tensor::from_vec(&[3], vec![1.5, 0.8, -1.0]).unwrap();
    let offset = Tensor::from_vec(&[3], vec![0.1, -0.2, 0.3]).unwrap();
    let weight = Tensor::from_vec(&[2, 3], vec![0.4, 0.2, 0.5, -0.3, 0.6, 0.1]).unwrap();
    let bias = Tensor::from_vec(&[2], vec![0.2, -0.15]).unwrap();
    let ids = [2, 0, 2];
    let mut network = Network {
        embedding: Embedding::from_tensor(embedding).unwrap(),
        norm: LayerNorm::from_tensors(gain, offset, 1.0 / 3.0).unwrap(),
        projection: Linear::from_tensors(weight, Some(bias)).unwrap(),
    };
    let output = network.forward(&ids).unwrap();
    assert_eq!(output.shape(), &[3, 2]);
    for (actual, expected) in output
        .to_vec()
        .into_iter()
        .zip([1.45, -0.62, -0.75, 0.08, 1.45, -0.62])
    {
        assert!((actual - expected).abs() < 1e-6);
    }

    let named = network.named_parameters();
    let names = [
        "embedding.weight",
        "norm.gain",
        "norm.bias",
        "projection.weight",
        "projection.bias",
    ];
    assert!(named.iter().map(|(name, _)| name.as_str()).eq(names));
    let inputs: Vec<_> = named
        .iter()
        .map(|(_, parameter)| parameter.tensor().clone())
        .collect();
    assert!(
        network
            .named_parameters_mut()
            .into_iter()
            .map(|(name, _)| name)
            .eq(names)
    );
    let seed = Tensor::from_vec(&[3, 2], vec![0.5, -0.3, 0.4, 0.2, -0.1, 0.8]).unwrap();
    gradcheck(
        &inputs,
        |x| {
            let network = Network {
                embedding: Embedding::from_tensor(x[0].clone())?,
                norm: LayerNorm::from_tensors(x[1].clone(), x[2].clone(), 1.0 / 3.0)?,
                projection: Linear::from_tensors(x[3].clone(), Some(x[4].clone()))?,
            };
            Ok(network.forward(&ids)?.multiply(&seed)?.sum_tensor())
        },
        GradCheckOptions::default(),
    )
    .unwrap();
}

#[test]
fn trains_the_composed_network_using_only_registered_parameters() {
    let mut network = Network {
        embedding: Embedding::new(4, 3, 11).unwrap(),
        norm: LayerNorm::new(3, 0.02).unwrap(),
        projection: Linear::new(3, 2, true, 12).unwrap(),
    };
    let ids = [2, 0, 2, 1];
    let target =
        Tensor::from_vec(&[4, 2], vec![0.7, -0.3, -0.2, 0.8, 0.7, -0.3, 0.2, -0.6]).unwrap();
    let evaluate = |network: &Network| {
        let residual = network.forward(&ids)?.subtract(&target)?;
        residual.multiply(&residual)?.mean_tensor()
    };
    let initial = no_grad(|| evaluate(&network)).unwrap();
    assert!(!initial.requires_grad());
    let before: Vec<_> = network
        .parameters()
        .iter()
        .map(|parameter| parameter.tensor().to_vec())
        .collect();

    for _ in 0..80 {
        network.zero_grad();
        evaluate(&network).unwrap().backward().unwrap();
        no_grad(|| {
            for parameter in network.parameters_mut() {
                let step = parameter.grad().unwrap().multiply(&Tensor::scalar(0.05))?;
                parameter.replace(parameter.tensor().subtract(&step)?)?;
            }
            Ok::<_, TensorError>(())
        })
        .unwrap();
    }

    let start = initial.to_vec()[0];
    let end = no_grad(|| evaluate(&network)).unwrap().to_vec()[0];
    assert!(end < 0.1 * start, "loss went from {start} to {end}");
    let after = network.parameters();
    for (initial_values, parameter) in before.iter().zip(&after) {
        assert_ne!(*initial_values, parameter.tensor().to_vec());
    }
    assert_eq!(before[0][9..], after[0].tensor().to_vec()[9..]);
}

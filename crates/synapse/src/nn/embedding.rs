use super::{Module, Parameter, init, parameter_shape};
use crate::{Tensor, TensorError};

/// A trainable lookup table indexed by integer token IDs.
#[derive(Debug)]
pub struct Embedding {
    weight: Parameter,
}

impl Embedding {
    /// Initializes a table uniformly in `[-0.02, 0.02)` using the given seed.
    pub fn new(vocab_size: usize, features: usize, seed: u64) -> Result<Self, TensorError> {
        let shape = parameter_shape::<2>("weight", &[vocab_size, features])?;
        Self::from_tensor(init::uniform(&shape, 0.02, seed)?)
    }

    /// Creates an embedding from a table shaped `[vocab_size, features]`.
    pub fn from_tensor(weight: Tensor) -> Result<Self, TensorError> {
        parameter_shape::<2>("weight", weight.shape())?;
        Ok(Self {
            weight: Parameter::new(weight),
        })
    }

    pub(super) fn weight(&self) -> &Tensor {
        self.weight.tensor()
    }

    /// Looks up row-major IDs with an explicit shape, appending the embedding
    /// width to that shape. Each repeated ID adds to the same table gradient.
    pub fn forward_shaped(
        &self,
        ids: &[usize],
        index_shape: &[usize],
    ) -> Result<Tensor, TensorError> {
        self.weight().gather_rows(ids, index_shape)
    }
}

impl Module<[usize]> for Embedding {
    /// Looks up a sequence of IDs and returns a `[sequence, features]` tensor.
    fn forward(&self, ids: &[usize]) -> Result<Tensor, TensorError> {
        self.forward_shaped(ids, &[ids.len()])
    }

    fn named_parameters(&self) -> Vec<(String, &Parameter)> {
        vec![("weight".into(), &self.weight)]
    }

    fn named_parameters_mut(&mut self) -> Vec<(String, &mut Parameter)> {
        vec![("weight".into(), &mut self.weight)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GradCheckOptions, gradcheck};

    #[test]
    fn looks_up_fixed_embedding_values_for_sequence_and_shaped_ids() {
        let table = Tensor::from_vec(&[3, 2], vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]).unwrap();
        let embedding = Embedding::from_tensor(table).unwrap();
        let sequence = embedding.forward(&[2, 0, 2]).unwrap();
        assert_eq!(sequence.shape(), &[3, 2]);
        assert_eq!(sequence.to_vec(), [3.0, 6.0, 1.0, 4.0, 3.0, 6.0]);
        let batch = embedding.forward_shaped(&[0, 2, 1, 2], &[2, 2]).unwrap();
        assert_eq!(batch.shape(), &[2, 2, 2]);
        assert_eq!(batch.to_vec(), [1.0, 4.0, 3.0, 6.0, 2.0, 5.0, 3.0, 6.0]);
        let single = embedding.forward_shaped(&[1], &[]).unwrap();
        assert_eq!(single.shape(), &[2]);
        assert_eq!(single.to_vec(), [2.0, 5.0]);
        assert_eq!(embedding.named_parameters()[0].0, "weight");
    }

    #[test]
    fn initializes_embedding_weights_from_the_seed() {
        let values = |seed| Embedding::new(4, 3, seed).unwrap().weight.tensor().to_vec();
        let weight = values(105);
        assert_eq!(weight, values(105));
        assert_ne!(weight, values(106));
        assert!(weight.iter().all(|value| (-0.02..0.02).contains(value)));
    }

    #[test]
    fn checks_embedding_gradients_with_repeated_and_unused_rows() {
        let weight = Tensor::from_vec(&[3, 2], vec![0.2, 0.4, 0.7, -0.5, 0.3, -0.1]).unwrap();
        let seed =
            Tensor::from_vec(&[2, 2, 2], vec![0.3, -0.5, 0.8, 0.1, 0.4, 0.2, -0.1, 0.6]).unwrap();
        gradcheck(
            &[weight],
            |x| {
                let layer = Embedding::from_tensor(x[0].clone())?;
                Ok(layer
                    .forward_shaped(&[2, 0, 2, 2], &[2, 2])?
                    .multiply(&seed)?
                    .sum_tensor())
            },
            GradCheckOptions::default(),
        )
        .unwrap();
    }

    #[test]
    fn handles_empty_sequences_and_rejects_invalid_tables_and_ids() {
        let embedding = Embedding::new(3, 2, 0).unwrap();
        let empty = embedding.forward(&[]).unwrap();
        assert_eq!(empty.shape(), &[0, 2]);
        empty.sum_tensor().backward().unwrap();
        assert_eq!(embedding.weight.grad().unwrap().to_vec(), [0.0; 6]);
        assert_eq!(
            embedding.forward(&[1, 3]).unwrap_err(),
            TensorError::GatherIndex { index: 3, rows: 3 }
        );
        assert_eq!(
            embedding.forward_shaped(&[1, 0], &[1]).unwrap_err(),
            TensorError::DataLength {
                expected: 1,
                actual: 2
            }
        );
        assert!(matches!(
            Embedding::new(3, 0, 0),
            Err(TensorError::ParameterDimensions { .. })
        ));
        assert!(matches!(
            Embedding::from_tensor(Tensor::ones(&[3]).unwrap()),
            Err(TensorError::ParameterDimensions { .. })
        ));
    }
}

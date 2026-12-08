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

    /// Looks up row-major IDs with an explicit shape, appending the embedding
    /// width to that shape. Each repeated ID adds to the same table gradient.
    pub fn forward_shaped(
        &self,
        ids: &[usize],
        index_shape: &[usize],
    ) -> Result<Tensor, TensorError> {
        self.weight.tensor().gather_rows(ids, index_shape)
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
}

use super::{Linear, Module, Parameter, prefix_parameters};
use crate::{Tensor, TensorError, rng::SplitMix64};

#[derive(Debug, Default)]
pub(super) struct LayerCache {
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl LayerCache {
    pub(super) fn truncate(&mut self, scalars: usize) {
        self.keys.truncate(scalars);
        self.values.truncate(scalars);
    }
}

/// Multi-head causal self-attention over batched sequences.
#[derive(Debug)]
pub struct CausalSelfAttention {
    d_model: usize,
    heads: usize,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
}

impl CausalSelfAttention {
    /// Initializes four independent projections with zero biases.
    pub fn new(d_model: usize, heads: usize, seed: u64) -> Result<Self, TensorError> {
        if d_model == 0 || heads == 0 || !d_model.is_multiple_of(heads) {
            return Err(TensorError::HeadCount {
                features: d_model,
                heads,
            });
        }
        let mut rng = SplitMix64(seed);
        let mut projection = || Linear::new(d_model, d_model, true, rng.next_u64());
        Ok(Self {
            d_model,
            heads,
            query: projection()?,
            key: projection()?,
            value: projection()?,
            output: projection()?,
        })
    }

    pub(super) fn forward_cached_batch(
        &self,
        input: &Tensor,
        segments: &mut [(&mut LayerCache, usize)],
    ) -> Result<Tensor, TensorError> {
        let queries = self.query.forward(input)?;
        let keys = self.key.forward(input)?;
        let values = self.value.forward(input)?;
        let queries = queries.as_slice().expect("dense query projection");
        let keys = keys.as_slice().expect("dense key projection");
        let values = values.as_slice().expect("dense value projection");
        let mut merged = Vec::with_capacity(queries.len());
        let mut offset = 0;
        for (cache, length) in segments {
            if *length == 0 {
                continue;
            }
            let end = offset + *length * self.d_model;
            let first_query = cache.keys.len() / self.d_model;
            let query =
                Tensor::from_vec(&[1, *length, self.d_model], queries[offset..end].to_vec())?
                    .split_heads(self.heads)?;
            cache.keys.extend_from_slice(&keys[offset..end]);
            cache.values.extend_from_slice(&values[offset..end]);
            let shape = [1, cache.keys.len() / self.d_model, self.d_model];
            let key = Tensor::from_vec(&shape, cache.keys.clone())?.split_heads(self.heads)?;
            let value = Tensor::from_vec(&shape, cache.values.clone())?.split_heads(self.heads)?;
            merged.extend(self.attend(&query, &key, &value, first_query)?.values());
            offset = end;
        }
        self.output
            .forward(&Tensor::from_vec(input.shape(), merged)?)
    }

    fn attend(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        first_query: usize,
    ) -> Result<Tensor, TensorError> {
        let scale = ((self.d_model / self.heads) as f32).sqrt().recip();
        let scores = query
            .batched_matmul(&key.transpose(2, 3)?)?
            .multiply(&Tensor::scalar(scale))?;
        let weights = if query.shape()[2] == 0 {
            scores
        } else {
            scores.causal_mask_from(first_query)?.softmax(3)?
        };
        weights.batched_matmul(value)?.merge_heads()
    }
}

impl Module for CausalSelfAttention {
    /// Maps `[batch, sequence, d_model]` to the same shape.
    fn forward(&self, input: &Tensor) -> Result<Tensor, TensorError> {
        if input.rank() != 3 {
            return Err(TensorError::Rank {
                expected: 3,
                actual: input.rank(),
            });
        }
        let query = self.query.forward(input)?.split_heads(self.heads)?;
        let key = self.key.forward(input)?.split_heads(self.heads)?;
        let value = self.value.forward(input)?.split_heads(self.heads)?;
        self.output.forward(&self.attend(&query, &key, &value, 0)?)
    }

    fn named_parameters(&self) -> Vec<(String, &Parameter)> {
        [
            ("query", &self.query),
            ("key", &self.key),
            ("value", &self.value),
            ("output", &self.output),
        ]
        .into_iter()
        .flat_map(|(name, projection)| prefix_parameters(name, projection.named_parameters()))
        .collect()
    }

    fn named_parameters_mut(&mut self) -> Vec<(String, &mut Parameter)> {
        [
            ("query", &mut self.query),
            ("key", &mut self.key),
            ("value", &mut self.value),
            ("output", &mut self.output),
        ]
        .into_iter()
        .flat_map(|(name, projection)| prefix_parameters(name, projection.named_parameters_mut()))
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn processes_empty_batches_and_sequences_with_zero_gradients() {
        let layer = CausalSelfAttention::new(4, 2, 13).unwrap();
        for shape in [[0, 3, 4], [2, 0, 4]] {
            let input = Tensor::zeros(&shape).unwrap().with_grad();
            let output = layer.forward(&input).unwrap();
            assert_eq!(output.shape(), &shape);
            output.sum_tensor().backward().unwrap();
            assert_eq!(input.grad().unwrap().shape(), &shape);
            for parameter in layer.parameters() {
                assert!(parameter.grad().unwrap().values().all(|value| value == 0.0));
            }
        }
    }

    #[test]
    fn validates_head_count_and_input_shape() {
        assert!(matches!(
            CausalSelfAttention::new(4, 3, 0),
            Err(TensorError::HeadCount { .. })
        ));
        let layer = CausalSelfAttention::new(4, 2, 0).unwrap();
        assert!(matches!(
            layer.forward(&Tensor::zeros(&[1, 4]).unwrap()),
            Err(TensorError::Rank { .. })
        ));
        assert!(matches!(
            layer.forward(&Tensor::zeros(&[1, 1, 5]).unwrap()),
            Err(TensorError::FeatureShape { .. })
        ));
    }
}

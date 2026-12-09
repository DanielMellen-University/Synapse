use super::attention::LayerCache;
use super::{
    Embedding, GPT_LAYER_NORM_EPSILON, LayerNorm, Linear, Module, Parameter, Sampling,
    TokenSampler, TransformerBlock, prefix_parameters,
};
use crate::{Tensor, TensorError, no_grad, rng::SplitMix64};

/// Dimensions of a GPT with learned absolute positions and full multi-head attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GptConfig {
    pub vocab_size: usize,
    pub context_length: usize,
    pub d_model: usize,
    pub heads: usize,
    pub layers: usize,
    /// The MLP hidden width as a multiple of `d_model`.
    pub mlp_ratio: usize,
    /// Reuses the token embedding table as the vocabulary projection.
    pub tie_embeddings: bool,
}

impl GptConfig {
    /// Counts the trainable scalar values, including biases and normalization.
    pub fn parameter_count(self) -> Result<usize, TensorError> {
        let hidden = self.mlp_width()?;
        let width = self.d_model;
        let count = || {
            let vocab_tables = if self.tie_embeddings { 1 } else { 2 };
            let embedding_rows = self
                .vocab_size
                .checked_mul(vocab_tables)?
                .checked_add(self.context_length)?;
            let outside_blocks = embedding_rows.checked_add(2)?.checked_mul(width)?;
            let attention_weights = width.checked_mul(width)?.checked_mul(4)?;
            let mlp_weights = width.checked_mul(hidden)?.checked_mul(2)?;
            let block_biases_and_norms = width.checked_mul(9)?.checked_add(hidden)?;
            let block = attention_weights
                .checked_add(mlp_weights)?
                .checked_add(block_biases_and_norms)?;
            outside_blocks.checked_add(block.checked_mul(self.layers)?)
        };
        count().ok_or(TensorError::InvalidGptConfig {
            message: "parameter count exceeds usize",
        })
    }

    fn mlp_width(self) -> Result<usize, TensorError> {
        if self.d_model == 0 || self.heads == 0 || !self.d_model.is_multiple_of(self.heads) {
            return Err(TensorError::HeadCount {
                features: self.d_model,
                heads: self.heads,
            });
        }
        if [
            self.vocab_size,
            self.context_length,
            self.layers,
            self.mlp_ratio,
        ]
        .contains(&0)
        {
            return Err(TensorError::InvalidGptConfig {
                message: "vocabulary, context length, layers and MLP ratio must be nonzero",
            });
        }
        self.d_model
            .checked_mul(self.mlp_ratio)
            .ok_or(TensorError::InvalidGptConfig {
                message: "MLP width exceeds usize",
            })
    }
}

/// Attention keys and values for one sequence.
#[derive(Debug)]
pub struct GptCache {
    config: GptConfig,
    layers: Vec<LayerCache>,
    position: usize,
}

impl GptCache {
    /// Returns the number of tokens already evaluated.
    pub fn len(&self) -> usize {
        self.position
    }

    /// Returns whether the cache has no token history.
    pub fn is_empty(&self) -> bool {
        self.position == 0
    }

    /// Clears token history while keeping the allocated storage for reuse.
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    fn truncate(&mut self, position: usize) {
        for layer in &mut self.layers {
            layer.truncate(position * self.config.d_model);
        }
        self.position = position;
    }
}

/// A decoder-only GPT with token and position embeddings and a vocabulary projection.
#[derive(Debug)]
pub struct Gpt {
    config: GptConfig,
    token_embedding: Embedding,
    position_embedding: Embedding,
    blocks: Vec<TransformerBlock>,
    final_norm: LayerNorm,
    lm_head: Option<Linear>,
}

impl Gpt {
    /// Initializes a GPT deterministically from the given seed.
    pub fn new(config: GptConfig, seed: u64) -> Result<Self, TensorError> {
        let mlp_width = config.mlp_width()?;
        let mut rng = SplitMix64(seed);
        let token_embedding = Embedding::new(config.vocab_size, config.d_model, rng.next_u64())?;
        let position_embedding =
            Embedding::new(config.context_length, config.d_model, rng.next_u64())?;
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(config.layers)
            .map_err(|_| TensorError::InvalidGptConfig {
                message: "layer count exceeds allocation capacity",
            })?;
        for _ in 0..config.layers {
            blocks.push(TransformerBlock::new(
                config.d_model,
                config.heads,
                mlp_width,
                rng.next_u64(),
            )?);
        }
        Ok(Self {
            config,
            token_embedding,
            position_embedding,
            blocks,
            final_norm: LayerNorm::new(config.d_model, GPT_LAYER_NORM_EPSILON)?,
            lm_head: (!config.tie_embeddings)
                .then(|| Linear::new(config.d_model, config.vocab_size, false, rng.next_u64()))
                .transpose()?,
        })
    }

    /// Returns the model dimensions.
    pub fn config(&self) -> GptConfig {
        self.config
    }

    /// Creates empty attention storage for decoding a sequence with these weights.
    pub fn new_cache(&self) -> GptCache {
        GptCache {
            config: self.config,
            layers: (0..self.config.layers)
                .map(|_| LayerCache::default())
                .collect(),
            position: 0,
        }
    }

    /// Appends a sequence to the cache and returns logits for the appended tokens.
    ///
    /// Use a cache created for this model and clear it before using changed weights
    /// or starting a new sequence. This inference path does not record gradients.
    pub fn forward_cached(
        &self,
        tokens: &[usize],
        cache: &mut GptCache,
    ) -> Result<Tensor, TensorError> {
        self.forward_cached_batch(&mut [(tokens, cache)])
    }

    /// Appends one segment per request, sharing projections across all new tokens.
    /// Logit rows are concatenated in request order. Each segment can have a
    /// different length and attends only to its own sequence.
    pub fn forward_cached_batch(
        &self,
        segments: &mut [(&[usize], &mut GptCache)],
    ) -> Result<Tensor, TensorError> {
        let mut ids = Vec::new();
        let mut positions = Vec::new();
        for (tokens, cache) in segments.iter() {
            if cache.config != self.config {
                return Err(TensorError::IncompatibleGptCache);
            }
            let end = cache.len().saturating_add(tokens.len());
            self.check_context(end)?;
            ids.extend_from_slice(tokens);
            positions.extend(cache.len()..end);
        }
        if ids.is_empty() {
            return Tensor::zeros(&[0, self.config.vocab_size]);
        }
        let output = no_grad(|| {
            let mut hidden = self
                .token_embedding
                .forward(&ids)?
                .add(&self.position_embedding.forward(&positions)?)?;
            for (index, block) in self.blocks.iter().enumerate() {
                let mut layers: Vec<_> = segments
                    .iter_mut()
                    .map(|(tokens, cache)| (&mut cache.layers[index], tokens.len()))
                    .collect();
                hidden = block.forward_cached_batch(&hidden, &mut layers)?;
            }
            self.project_logits(&hidden)
        });
        for (tokens, cache) in segments {
            if output.is_ok() {
                cache.position += tokens.len();
            } else {
                cache.truncate(cache.position);
            }
        }
        output
    }

    /// Returns `new_tokens` greedy continuation IDs, excluding the prompt.
    /// Each step evaluates the full prefix without recording gradients.
    /// The combined length must fit within the configured context.
    pub fn generate_greedy(
        &self,
        prompt: &[usize],
        new_tokens: usize,
    ) -> Result<Vec<usize>, TensorError> {
        self.generate(prompt, new_tokens, Sampling::Greedy, 0)
    }

    /// Returns `new_tokens` continuation IDs using the given sampler and seed.
    /// Each step recomputes the prefix, up to the configured context length.
    pub fn generate(
        &self,
        prompt: &[usize],
        new_tokens: usize,
        sampling: Sampling,
        seed: u64,
    ) -> Result<Vec<usize>, TensorError> {
        let mut sampler = TokenSampler::new(sampling, self.config.vocab_size, seed)?;
        let total = self.check_generation(prompt, new_tokens)?;
        let vocab_size = self.config.vocab_size;

        no_grad(|| {
            let mut tokens = Vec::with_capacity(total);
            tokens.extend_from_slice(prompt);
            for _ in 0..new_tokens {
                let logits = self.forward(&tokens)?;
                let values = logits.as_slice().expect("GPT returns contiguous logits");
                let row = &values[values.len() - vocab_size..];
                tokens.push(sampler.next_token(row)?);
            }
            Ok(tokens.split_off(prompt.len()))
        })
    }

    /// Generates new tokens by processing the prompt once and reusing its keys and values.
    /// Sampling and context validation match [`Gpt::generate`].
    pub fn generate_cached(
        &self,
        prompt: &[usize],
        new_tokens: usize,
        sampling: Sampling,
        seed: u64,
    ) -> Result<Vec<usize>, TensorError> {
        let mut sampler = TokenSampler::new(sampling, self.config.vocab_size, seed)?;
        self.check_generation(prompt, new_tokens)?;
        let mut generated = Vec::with_capacity(new_tokens);
        if new_tokens == 0 {
            return Ok(generated);
        }
        let mut cache = self.new_cache();
        let mut logits = self.forward_cached(prompt, &mut cache)?;
        let vocab_size = self.config.vocab_size;
        for step in 0..new_tokens {
            let values = logits.as_slice().expect("GPT returns contiguous logits");
            let token = sampler.next_token(&values[values.len() - vocab_size..])?;
            generated.push(token);
            if step + 1 < new_tokens {
                logits = self.forward_cached(&[token], &mut cache)?;
            }
        }
        Ok(generated)
    }

    /// Returns `[batch, sequence, vocab_size]` logits for row-major token IDs.
    /// Each sequence starts at position zero and attends only within its own row.
    pub fn forward_batch(
        &self,
        tokens: &[usize],
        batch: usize,
        sequence: usize,
    ) -> Result<Tensor, TensorError> {
        self.check_context(sequence)?;
        let mut hidden = self.embed(tokens, batch, sequence, 0)?;
        for block in &self.blocks {
            hidden = block.forward(&hidden)?;
        }
        self.project_logits(&hidden)
    }

    fn project_logits(&self, hidden: &Tensor) -> Result<Tensor, TensorError> {
        let normalized = self.final_norm.forward(hidden)?;
        match &self.lm_head {
            Some(head) => head.forward(&normalized),
            None => Linear::project(&normalized, self.token_embedding.weight(), None),
        }
    }

    fn embed(
        &self,
        tokens: &[usize],
        batch: usize,
        sequence: usize,
        first_position: usize,
    ) -> Result<Tensor, TensorError> {
        let tokens = self
            .token_embedding
            .forward_shaped(tokens, &[batch, sequence])?;
        let positions: Vec<_> = (first_position..first_position + sequence).collect();
        tokens.add(&self.position_embedding.forward(&positions)?)
    }

    fn check_generation(&self, prompt: &[usize], new_tokens: usize) -> Result<usize, TensorError> {
        if prompt.is_empty() {
            return Err(TensorError::EmptyPrompt);
        }
        let total = prompt.len().saturating_add(new_tokens);
        self.check_context(total)?;
        let vocab_size = self.config.vocab_size;
        if let Some(&index) = prompt.iter().find(|&&token| token >= vocab_size) {
            return Err(TensorError::GatherIndex {
                index,
                rows: vocab_size,
            });
        }
        Ok(total)
    }

    fn check_context(&self, length: usize) -> Result<(), TensorError> {
        let max = self.config.context_length;
        if length > max {
            return Err(TensorError::ContextLength { length, max });
        }
        Ok(())
    }
}

impl Module<[usize]> for Gpt {
    /// Returns raw logits with shape `[sequence, vocab_size]`.
    fn forward(&self, tokens: &[usize]) -> Result<Tensor, TensorError> {
        self.forward_batch(tokens, 1, tokens.len())?
            .reshape(&[tokens.len(), self.config.vocab_size])
    }

    fn named_parameters(&self) -> Vec<(String, &Parameter)> {
        let mut parameters = Vec::new();
        parameters.extend(prefix_parameters(
            "token_embedding",
            self.token_embedding.named_parameters(),
        ));
        parameters.extend(prefix_parameters(
            "position_embedding",
            self.position_embedding.named_parameters(),
        ));
        for (index, block) in self.blocks.iter().enumerate() {
            parameters.extend(prefix_parameters(
                &format!("blocks.{index}"),
                block.named_parameters(),
            ));
        }
        parameters.extend(prefix_parameters(
            "final_norm",
            self.final_norm.named_parameters(),
        ));
        if let Some(head) = &self.lm_head {
            parameters.extend(prefix_parameters("lm_head", head.named_parameters()));
        }
        parameters
    }

    fn named_parameters_mut(&mut self) -> Vec<(String, &mut Parameter)> {
        let mut parameters = Vec::new();
        parameters.extend(prefix_parameters(
            "token_embedding",
            self.token_embedding.named_parameters_mut(),
        ));
        parameters.extend(prefix_parameters(
            "position_embedding",
            self.position_embedding.named_parameters_mut(),
        ));
        for (index, block) in self.blocks.iter_mut().enumerate() {
            parameters.extend(prefix_parameters(
                &format!("blocks.{index}"),
                block.named_parameters_mut(),
            ));
        }
        parameters.extend(prefix_parameters(
            "final_norm",
            self.final_norm.named_parameters_mut(),
        ));
        if let Some(head) = &mut self.lm_head {
            parameters.extend(prefix_parameters("lm_head", head.named_parameters_mut()));
        }
        parameters
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> GptConfig {
        GptConfig {
            vocab_size: 5,
            context_length: 4,
            d_model: 4,
            heads: 2,
            layers: 2,
            mlp_ratio: 2,
            tie_embeddings: false,
        }
    }

    #[test]
    fn counts_registered_scalars_for_tied_and_untied_models() {
        for tie_embeddings in [false, true] {
            let config = GptConfig {
                tie_embeddings,
                ..config()
            };
            let model = Gpt::new(config, 5).unwrap();
            let count: usize = model.parameters().iter().map(|p| p.tensor().len()).sum();
            assert_eq!(config.parameter_count().unwrap(), count);
        }
        assert!(
            GptConfig {
                layers: usize::MAX,
                ..config()
            }
            .parameter_count()
            .is_err()
        );
    }

    #[test]
    fn sampled_generation_is_seeded_and_checks_sampling_options() {
        let model = Gpt::new(config(), 9).unwrap();
        let prompt = [3];
        let sampling = Sampling::Temperature {
            temperature: 0.8,
            top_k: Some(3),
        };
        let first = model.generate(&prompt, 3, sampling, 7).unwrap();
        assert_eq!(first, model.generate(&prompt, 3, sampling, 7).unwrap());
        assert_eq!(first.len(), 3);
        let top_one = Sampling::Temperature {
            temperature: 1.0,
            top_k: Some(1),
        };
        assert_eq!(
            model.generate(&prompt, 3, top_one, 7),
            model.generate_greedy(&prompt, 3)
        );
        for temperature in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let invalid = Sampling::Temperature {
                temperature,
                top_k: None,
            };
            assert_eq!(
                model.generate(&prompt, 1, invalid, 0),
                Err(TensorError::InvalidTemperature)
            );
        }
        for top_k in [0, 6] {
            let invalid = Sampling::Temperature {
                temperature: 1.0,
                top_k: Some(top_k),
            };
            assert_eq!(
                model.generate(&prompt, 1, invalid, 0),
                Err(TensorError::InvalidTopK {
                    top_k,
                    vocab_size: 5
                })
            );
        }
    }

    #[test]
    fn greedy_generation_picks_the_lowest_id_on_ties_and_validates_the_prompt() {
        let mut model = Gpt::new(config(), 9).unwrap();
        let head = model
            .lm_head
            .as_mut()
            .unwrap()
            .parameters_mut()
            .pop()
            .unwrap();
        head.replace(Tensor::zeros(&[5, 4]).unwrap()).unwrap();
        assert_eq!(model.generate_greedy(&[3, 2], 2).unwrap(), [0, 0]);
        assert!(model.generate_greedy(&[3], 0).unwrap().is_empty());
        assert_eq!(model.generate_greedy(&[], 1), Err(TensorError::EmptyPrompt));
        assert_eq!(
            model.generate_greedy(&[5], 0),
            Err(TensorError::GatherIndex { index: 5, rows: 5 })
        );
        assert_eq!(
            model.generate_greedy(&[3], usize::MAX),
            Err(TensorError::ContextLength {
                length: usize::MAX,
                max: 4
            })
        );
        assert!(
            model
                .parameters()
                .iter()
                .all(|parameter| parameter.grad().is_none())
        );
    }

    #[test]
    fn batches_independent_sequences_and_validates_token_count() {
        let model = Gpt::new(config(), 29).unwrap();
        let tokens = [0, 1, 2, 3, 0, 4];
        let batched = model.forward_batch(&tokens, 2, 3).unwrap();
        assert_eq!(batched.shape(), &[2, 3, 5]);
        let first = model.forward(&tokens[..3]).unwrap();
        let second = model.forward(&tokens[3..]).unwrap();
        for (actual, separate) in batched.values().zip(first.values().chain(second.values())) {
            assert!((actual - separate).abs() < 1e-6);
        }
        assert_eq!(model.forward_batch(&[], 0, 3).unwrap().shape(), &[0, 3, 5]);
        assert!(matches!(
            model.forward_batch(&tokens, 2, 2),
            Err(TensorError::DataLength {
                expected: 4,
                actual: 6
            })
        ));
    }

    #[test]
    fn tied_head_uses_one_parameter_for_lookup_and_projection_gradients() {
        let tied = Gpt::new(
            GptConfig {
                tie_embeddings: true,
                ..config()
            },
            19,
        )
        .unwrap();
        let mut separate = Gpt::new(config(), 19).unwrap();
        assert!(
            tied.named_parameters()
                .iter()
                .all(|(name, _)| name != "lm_head.weight")
        );
        separate.lm_head.as_mut().unwrap().parameters_mut()[0]
            .replace(tied.token_embedding.weight().clone())
            .unwrap();

        let ids = [2, 0, 2];
        let tied_logits = tied.forward(&ids).unwrap();
        let separate_logits = separate.forward(&ids).unwrap();
        assert_eq!(tied_logits.to_vec(), separate_logits.to_vec());
        let seed =
            Tensor::from_vec(&[3, 5], (0..15).map(|i| (i - 7) as f32 * 0.1).collect()).unwrap();
        tied_logits.backward_with(&seed).unwrap();
        separate_logits.backward_with(&seed).unwrap();
        let lookup = separate.token_embedding.weight().grad().unwrap();
        let projection = separate.lm_head.as_ref().unwrap().parameters()[0]
            .grad()
            .unwrap();
        let expected = lookup.add(&projection).unwrap();
        let actual = tied.token_embedding.weight().grad().unwrap();
        for (actual, expected) in actual.values().zip(expected.values()) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn initialization_and_parameter_order_are_deterministic() {
        let mut first = Gpt::new(config(), 31).unwrap();
        let same = Gpt::new(config(), 31).unwrap();
        let other = Gpt::new(config(), 32).unwrap();
        let parameters = |model: &Gpt| {
            model
                .named_parameters()
                .into_iter()
                .map(|(name, parameter)| (name, parameter.tensor().to_vec()))
                .collect::<Vec<_>>()
        };
        assert_eq!(first.config(), config());
        assert_eq!(parameters(&first), parameters(&same));
        assert_ne!(parameters(&first), parameters(&other));

        let values = parameters(&first);
        let names: Vec<_> = first
            .named_parameters_mut()
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        assert!(names.iter().eq(values.iter().map(|(name, _)| name)));
        assert_eq!(names.first().unwrap(), "token_embedding.weight");
        assert_eq!(names.last().unwrap(), "lm_head.weight");
        assert_eq!(names.len(), 37);
    }

    #[test]
    fn sequence_forward_checks_shaped_logits_context_and_token_ids() {
        let model = Gpt::new(config(), 7).unwrap();
        assert_eq!(model.forward(&[0, 2, 4]).unwrap().shape(), &[3, 5]);
        assert_eq!(model.forward(&[]).unwrap().shape(), &[0, 5]);
        assert!(matches!(
            model.forward(&[0; 5]),
            Err(TensorError::ContextLength { length: 5, max: 4 })
        ));
        assert!(matches!(
            model.forward(&[5]),
            Err(TensorError::GatherIndex { index: 5, rows: 5 })
        ));
    }

    #[test]
    fn rejects_invalid_or_overflowing_dimensions() {
        for config in [
            GptConfig {
                vocab_size: 0,
                ..config()
            },
            GptConfig {
                context_length: 0,
                ..config()
            },
            GptConfig {
                layers: 0,
                ..config()
            },
            GptConfig {
                mlp_ratio: 0,
                ..config()
            },
            GptConfig {
                mlp_ratio: usize::MAX,
                ..config()
            },
            GptConfig {
                layers: usize::MAX,
                ..config()
            },
        ] {
            assert!(matches!(
                Gpt::new(config, 0),
                Err(TensorError::InvalidGptConfig { .. })
            ));
        }
        for config in [
            GptConfig {
                d_model: 0,
                ..config()
            },
            GptConfig {
                heads: 0,
                ..config()
            },
            GptConfig {
                heads: 3,
                ..config()
            },
        ] {
            assert!(matches!(
                Gpt::new(config, 0),
                Err(TensorError::HeadCount { .. })
            ));
        }
    }
}

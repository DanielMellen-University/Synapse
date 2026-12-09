use crate::{Tensor, TensorError, rng::SplitMix64};

pub(super) fn uniform(shape: &[usize], bound: f32, seed: u64) -> Result<Tensor, TensorError> {
    let mut rng = SplitMix64(seed);
    Tensor::from_fn(shape, || {
        // The high 24 bits convert exactly to an f32 fraction.
        let unit = (rng.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0);
        (2.0 * unit - 1.0) * bound
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_matches_the_seed_zero_sequence_in_row_major_order() {
        let actual = uniform(&[2, 2], 1.0, 0).unwrap();
        assert_eq!(
            actual
                .to_vec()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            [0x3f44_4150, 0xbe0c_3b10, 0xbf72_7746, 0x3f71_1770]
        );
    }
}

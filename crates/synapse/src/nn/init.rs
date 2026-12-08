use crate::{Tensor, TensorError};

pub(super) fn uniform(shape: &[usize], bound: f32, mut seed: u64) -> Result<Tensor, TensorError> {
    Tensor::from_fn(shape, || {
        // SplitMix64 with the high 24 bits converted exactly to an f32 fraction.
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut bits = seed;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        bits ^= bits >> 31;
        let unit = (bits >> 40) as f32 * (1.0 / 16_777_216.0);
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

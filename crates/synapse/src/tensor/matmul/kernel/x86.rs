use super::accumulate_scalar;
#[cfg(target_arch = "x86")]
use std::arch::x86::{
    __m256, __m512, _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
    _mm256_storeu_ps, _mm512_add_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_set1_ps,
    _mm512_storeu_ps,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256, __m512, _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
    _mm256_storeu_ps, _mm512_add_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_set1_ps,
    _mm512_storeu_ps,
};

#[target_feature(enable = "avx2")]
pub(super) unsafe fn accumulate_avx2(
    output: &mut [f32],
    left: &[f32],
    right: &[f32],
    right_stride: usize,
) {
    const LANES: usize = 8;
    const TILE: usize = super::super::COLUMN_BLOCK;
    if let Ok(output) = <&mut [f32; TILE]>::try_from(&mut *output) {
        let (blocks, _) = output.as_chunks_mut::<LANES>();
        // SAFETY: Each output block is LANES elements. The checked conversion
        // below makes a full tile available for every right-hand row.
        unsafe {
            let mut sums: [__m256; TILE / LANES] =
                std::array::from_fn(|index| _mm256_loadu_ps(blocks[index].as_ptr()));
            for (&left, right_row) in left.iter().zip(right.chunks(right_stride)) {
                let right_row: &[f32; TILE] = right_row[..TILE].try_into().unwrap();
                let value = _mm256_set1_ps(left);
                let (right_blocks, _) = right_row.as_chunks::<LANES>();
                for (sum, block) in sums.iter_mut().zip(right_blocks) {
                    let rhs = _mm256_loadu_ps(block.as_ptr());
                    *sum = _mm256_add_ps(*sum, _mm256_mul_ps(value, rhs));
                }
            }
            for (block, sum) in blocks.iter_mut().zip(sums) {
                _mm256_storeu_ps(block.as_mut_ptr(), sum);
            }
        }
        return;
    }
    let (blocks, tail) = output.as_chunks_mut::<LANES>();
    let tail_start = blocks.len() * LANES;
    for (block, values) in blocks.iter_mut().enumerate() {
        let column = block * LANES;
        // SAFETY: Each output chunk has LANES elements. Checked slices give
        // each RHS load the same width. The loads and store allow unaligned pointers.
        unsafe {
            let mut sum = _mm256_loadu_ps(values.as_ptr());
            for (&left, right_row) in left.iter().zip(right.chunks(right_stride)) {
                let right = _mm256_loadu_ps(right_row[column..column + LANES].as_ptr());
                sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_set1_ps(left), right));
            }
            _mm256_storeu_ps(values.as_mut_ptr(), sum);
        }
    }

    if !tail.is_empty() {
        accumulate_scalar(tail, left, &right[tail_start..], right_stride);
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn accumulate_avx512(
    output: &mut [f32],
    left: &[f32],
    right: &[f32],
    right_stride: usize,
) {
    const LANES: usize = 16;
    const TILE: usize = super::super::COLUMN_BLOCK;
    if let Ok(output) = <&mut [f32; TILE]>::try_from(&mut *output) {
        let (blocks, _) = output.as_chunks_mut::<LANES>();
        // SAFETY: Each output block is LANES elements. The checked conversion
        // below makes a full tile available for every right-hand row.
        unsafe {
            let mut sums: [__m512; TILE / LANES] =
                std::array::from_fn(|index| _mm512_loadu_ps(blocks[index].as_ptr()));
            for (&left, right_row) in left.iter().zip(right.chunks(right_stride)) {
                let right_row: &[f32; TILE] = right_row[..TILE].try_into().unwrap();
                let value = _mm512_set1_ps(left);
                let (right_blocks, _) = right_row.as_chunks::<LANES>();
                for (sum, block) in sums.iter_mut().zip(right_blocks) {
                    let rhs = _mm512_loadu_ps(block.as_ptr());
                    *sum = _mm512_add_ps(*sum, _mm512_mul_ps(value, rhs));
                }
            }
            for (block, sum) in blocks.iter_mut().zip(sums) {
                _mm512_storeu_ps(block.as_mut_ptr(), sum);
            }
        }
        return;
    }
    let (blocks, tail) = output.as_chunks_mut::<LANES>();
    let tail_start = blocks.len() * LANES;
    for (block, values) in blocks.iter_mut().enumerate() {
        let column = block * LANES;
        // SAFETY: Each output chunk has LANES elements. Checked slices give
        // each RHS load the same width. The loads and store allow unaligned pointers.
        unsafe {
            let mut sum = _mm512_loadu_ps(values.as_ptr());
            for (&left, right_row) in left.iter().zip(right.chunks(right_stride)) {
                let right = _mm512_loadu_ps(right_row[column..column + LANES].as_ptr());
                sum = _mm512_add_ps(sum, _mm512_mul_ps(_mm512_set1_ps(left), right));
            }
            _mm512_storeu_ps(values.as_mut_ptr(), sum);
        }
    }

    if !tail.is_empty() {
        accumulate_scalar(tail, left, &right[tail_start..], right_stride);
    }
}

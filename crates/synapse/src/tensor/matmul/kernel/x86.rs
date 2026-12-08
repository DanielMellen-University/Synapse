use super::accumulate_scalar;
#[cfg(target_arch = "x86")]
use std::arch::x86::{
    _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps, _mm512_add_ps,
    _mm512_loadu_ps, _mm512_mul_ps, _mm512_set1_ps, _mm512_storeu_ps,
};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps, _mm512_add_ps,
    _mm512_loadu_ps, _mm512_mul_ps, _mm512_set1_ps, _mm512_storeu_ps,
};

#[target_feature(enable = "avx2")]
pub(super) unsafe fn accumulate_avx2(
    output: &mut [f32],
    left: &[f32],
    right: &[f32],
    right_stride: usize,
) {
    const LANES: usize = 8;
    let tail_start = output.len() / LANES * LANES;
    for (block, values) in output.chunks_exact_mut(LANES).enumerate() {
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

    if tail_start < output.len() {
        accumulate_scalar(
            &mut output[tail_start..],
            left,
            &right[tail_start..],
            right_stride,
        );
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
    let tail_start = output.len() / LANES * LANES;
    for (block, values) in output.chunks_exact_mut(LANES).enumerate() {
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

    if tail_start < output.len() {
        accumulate_scalar(
            &mut output[tail_start..],
            left,
            &right[tail_start..],
            right_stride,
        );
    }
}

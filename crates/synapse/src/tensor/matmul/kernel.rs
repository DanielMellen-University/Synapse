#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

#[derive(Clone, Copy)]
pub(super) struct Kernel(Kind);

#[derive(Clone, Copy)]
enum Kind {
    Scalar,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512,
}

impl Kernel {
    pub(super) fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(kernel) = Self::avx512().or_else(Self::avx2) {
            return kernel;
        }
        Self::scalar()
    }

    pub(super) fn scalar() -> Self {
        Self(Kind::Scalar)
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub(super) fn avx2() -> Option<Self> {
        std::arch::is_x86_feature_detected!("avx2").then_some(Self(Kind::Avx2))
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub(super) fn avx512() -> Option<Self> {
        std::arch::is_x86_feature_detected!("avx512f").then_some(Self(Kind::Avx512))
    }

    // Accumulates one output row tile. Each right-hand row begins at the output
    // tile's first column, and the full right-hand row width is right_stride.
    pub(super) fn accumulate(
        self,
        output: &mut [f32],
        left: &[f32],
        right: &[f32],
        right_stride: usize,
    ) {
        match self.0 {
            Kind::Scalar => accumulate_scalar(output, left, right, right_stride),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: The AVX2 variant is constructed only after runtime detection.
            Kind::Avx2 => unsafe { x86::accumulate_avx2(output, left, right, right_stride) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            // SAFETY: The AVX-512 variant is constructed only after runtime detection.
            Kind::Avx512 => unsafe { x86::accumulate_avx512(output, left, right, right_stride) },
        }
    }
}

fn accumulate_scalar(output: &mut [f32], left: &[f32], right: &[f32], right_stride: usize) {
    const TILE: usize = super::COLUMN_BLOCK;
    if let Ok(output) = <&mut [f32; TILE]>::try_from(&mut *output) {
        for (&value, right_row) in left.iter().zip(right.chunks(right_stride)) {
            let right_row: &[f32; TILE] = right_row[..TILE].try_into().unwrap();
            for (sum, &right_value) in output.iter_mut().zip(right_row) {
                *sum += value * right_value;
            }
        }
        return;
    }

    for (&value, right_row) in left.iter().zip(right.chunks(right_stride)) {
        for (sum, &right_value) in output.iter_mut().zip(right_row) {
            *sum += value * right_value;
        }
    }
}

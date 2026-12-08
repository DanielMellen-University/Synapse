use super::{Tensor, TensorError, softmax::LogSoftmax};

/// Returns mean cross-entropy over the rows of `logits` as a scalar tensor.
///
/// The last dimension contains the classes. Supply one integer target per row
/// in logical row-major order. Rows matching `ignore_index` are excluded from
/// the mean and have zero gradient. An empty or fully ignored batch returns zero
/// with zero gradient.
pub fn cross_entropy(
    logits: &Tensor,
    targets: &[i64],
    ignore_index: Option<i64>,
) -> Result<Tensor, TensorError> {
    let Some(&classes) = logits.shape.last().filter(|&&size| size != 0) else {
        return Err(TensorError::ClassShape {
            shape: logits.shape.clone(),
        });
    };
    let expected = logits.len() / classes;
    if targets.len() != expected {
        return Err(TensorError::TargetCount {
            expected,
            actual: targets.len(),
        });
    }

    let dense = logits.detach().contiguous();
    let mut total = 0.0;
    let mut count = 0;
    for (row, (&target, values)) in targets
        .iter()
        .zip(dense.data.chunks_exact(classes))
        .enumerate()
    {
        if Some(target) == ignore_index {
            continue;
        }
        let class = usize::try_from(target)
            .ok()
            .filter(|&class| class < classes)
            .ok_or(TensorError::TargetIndex {
                row,
                target,
                classes,
            })?;
        let normalization = LogSoftmax::new(values.iter().copied());
        total -= normalization.apply(values[class]);
        count += 1;
    }

    let divisor = count.max(1) as f64;
    Ok(
        Tensor::scalar((total / divisor) as f32).record([logits], |_| {
            let targets = targets.to_vec();
            move |_, seed| {
                let scale = f64::from(seed.data[0]) / divisor;
                let mut gradient = vec![0.0; dense.len()];
                for ((&target, values), output) in targets
                    .iter()
                    .zip(dense.data.chunks_exact(classes))
                    .zip(gradient.chunks_exact_mut(classes))
                {
                    if Some(target) == ignore_index {
                        continue;
                    }
                    let normalization = LogSoftmax::new(values.iter().copied());
                    for (i, (&value, gradient)) in values.iter().zip(output).enumerate() {
                        let log_probability = normalization.apply(value);
                        let difference = if i == target as usize {
                            log_probability.exp_m1()
                        } else {
                            log_probability.exp()
                        };
                        *gradient = (difference * scale) as f32;
                    }
                }
                Tensor::from_vec(&dense.shape, gradient)
            }
        }),
    )
}

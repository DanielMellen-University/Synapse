use std::{hint::black_box, time::Instant};
use synapse::{Tensor, TensorError};

fn matrix(rows: usize, columns: usize, offset: usize) -> Result<Tensor, TensorError> {
    Tensor::from_vec(
        &[rows, columns],
        (0..rows * columns)
            .map(|index| ((index + offset) % 251) as f32 / 125.0 - 1.0)
            .collect(),
    )
}

fn main() -> Result<(), TensorError> {
    println!("threads={}", rayon::current_num_threads());
    for [rows, depth, columns] in [[64, 192, 768], [64, 768, 192], [32, 32, 32]] {
        let left = matrix(rows, depth, 3)?;
        let weights = matrix(columns, depth, 9)?;
        let right = weights.transpose(0, 1)?;
        for (name, multiply) in [
            ("runtime", Tensor::matmul as fn(&Tensor, &Tensor) -> _),
            ("reference", Tensor::matmul_reference),
        ] {
            black_box(multiply(&left, &right)?);
            let iterations = 16;
            let start = Instant::now();
            for _ in 0..iterations {
                black_box(multiply(&left, &right)?);
            }
            let seconds = start.elapsed().as_secs_f64() / f64::from(iterations);
            let operations = 2 * rows * depth * columns;
            println!(
                "{name} rows={rows} depth={depth} columns={columns} ms={:.3} gflops={:.2}",
                seconds * 1e3,
                operations as f64 / seconds / 1e9,
            );
        }
    }
    Ok(())
}

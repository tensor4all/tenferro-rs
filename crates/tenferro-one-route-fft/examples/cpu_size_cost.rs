//! Where the size-dependent cost of a warm C64 transform comes from (#3454).
//!
//! A diagnosis next to the gate of `cpu_overhead_gate`, not a gate itself.
//! Every arm transforms the same immutable input with the same provider plan
//! and warm scratch. The arms differ in one thing at a time:
//!
//! | arm | output | input |
//! | --- | --- | --- |
//! | `fresh_copy` | new `Vec`, dropped in the call | copied, transform in place |
//! | `reused_copy` | one buffer aligned to 64 bytes | copied, transform in place |
//! | `fresh_immutable` | new zeroed `Vec`, dropped in the call | read by the provider |
//! | `reused_immutable` | the aligned buffer | read by the provider |
//! | `copy_only` | the aligned buffer | copied, no transform |
//! | `route` | pooled block of the engine | `apply` |
//! | `route_into` | one tensor of the caller | `run_into` |
//!
//! The provider takes the output as `&mut [Complex64]`, so new memory has to
//! be initialised before the call that reads the input directly.
//!
//! Each block runs all arms once, starting with another arm each time. The
//! output lists the median per call of every arm and the median of its paired
//! differences to `fresh_copy`, which is the bare arm of the gate. A second
//! `fresh_copy` is the A/A control. The caller pins the process.

use num_complex::Complex64;
use rustfft::FftPlanner;
use std::{hint::black_box, time::Instant};
use tenferro_core::{
    op::{apply, run_into},
    tensor::Tensor,
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_fft::{C2c, Direction, Normalisation};

const BLOCKS: usize = 64;
const ARMS: [&str; 8] = [
    "fresh_copy",
    "control",
    "reused_copy",
    "fresh_immutable",
    "reused_immutable",
    "copy_only",
    "route",
    "route_into",
];

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// The first `n` elements of `buffer` that start at a cache line, as every
/// block of the pool does.
fn aligned(buffer: &mut [Complex64], n: usize) -> &mut [Complex64] {
    let skip = buffer
        .iter()
        .position(|value| std::ptr::from_ref(value).addr() % 64 == 0)
        .expect("the allocator aligns to the size of an element");
    &mut buffer[skip..skip + n]
}

fn main() {
    let zero = Complex64::new(0.0, 0.0);
    for n in [4_usize, 16, 64, 256, 1024, 4096] {
        let calls = (40_000 / n).clamp(8, 2000);
        let values: Vec<_> = (0..n)
            .map(|i| Complex64::new((i % 7) as f64, 0.5))
            .collect();
        let input: Tensor = Tensor::new([n], &values).unwrap().cast().unwrap();
        let op = C2c {
            axis: -1,
            direction: Direction::Forward,
            normalisation: Normalisation::Backward,
        };
        let plan = FftPlanner::<f64>::new().plan_fft_forward(n);
        let mut in_place = vec![zero; plan.get_inplace_scratch_len()];
        let mut immutable = vec![zero; plan.get_immutable_scratch_len()];
        let mut buffer = vec![zero; n + 4];
        let output = aligned(&mut buffer, n);
        let mut engine = serial();
        let mut destination = [Tensor::new([n], &values).unwrap().cast().unwrap()];

        let mut call = |arm: &str| match arm {
            "fresh_copy" | "control" => {
                let mut data = black_box(&*values).to_vec();
                plan.process_with_scratch(&mut data, &mut in_place);
                black_box(data);
            }
            "reused_copy" => {
                output.copy_from_slice(black_box(&values));
                plan.process_with_scratch(output, &mut in_place);
                black_box(&*output);
            }
            "fresh_immutable" => {
                let mut data = vec![zero; n];
                plan.process_immutable_with_scratch(black_box(&values), &mut data, &mut immutable);
                black_box(data);
            }
            "reused_immutable" => {
                plan.process_immutable_with_scratch(black_box(&values), output, &mut immutable);
                black_box(&*output);
            }
            "copy_only" => {
                output.copy_from_slice(black_box(&values));
                black_box(&*output);
            }
            "route_into" => {
                run_into(&op, &mut engine, [black_box(&input)], &mut destination).unwrap();
                black_box(&destination);
            }
            _ => {
                black_box(apply(&op, &mut engine, [black_box(&input)]).unwrap());
            }
        };
        for _ in 0..200 {
            ARMS.iter().for_each(|arm| call(arm));
        }
        let mut samples = [const { Vec::new() }; ARMS.len()];
        for block in 0..BLOCKS {
            for step in 0..ARMS.len() {
                let arm = (block + step) % ARMS.len();
                let start = Instant::now();
                for _ in 0..calls {
                    call(ARMS[arm]);
                }
                samples[arm].push(start.elapsed().as_nanos() as f64 / calls as f64);
            }
        }
        for (arm, times) in ARMS.iter().zip(&samples) {
            let paired = times.iter().zip(&samples[0]).map(|(a, b)| a - b).collect();
            println!(
                "n={n} arm={arm} median_ns={:.1} to_fresh_copy_ns={:+.1}",
                median(times.clone()),
                median(paired),
            );
        }
    }
}

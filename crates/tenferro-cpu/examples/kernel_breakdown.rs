//! What a kernel on the validated route pays before it starts to compute: the
//! token for the threads and the scratch of the engine.
//!
//! Each row adds one step to an op that writes zeros into one output. Every
//! value is the fastest of many short samples; it shows where time goes and is
//! no overhead gate.
//!
//! Run it pinned: `taskset -c <core> target/release/examples/kernel_breakdown`.

use std::{hint::black_box, time::Instant};

use tenferro_core::{
    op::{apply, Call, Error, Meta, Metas, Op, Shapes},
    tensor::Tensor,
};
use tenferro_cpu::one_route::{serial, CpuExt};

const SAMPLES: usize = 4000;
const CALLS: usize = 250;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Step {
    Entry,
    Token,
    Bytes,
    Typed,
}

#[derive(Debug)]
struct Probe(Step);

impl Op for Probe {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push_like(&x[0]);
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, _, y) = call.open(self)?;
        let step = self.0;
        if step != Step::Entry {
            e.with_exec(|exec, mut work| {
                black_box(&exec);
                match step {
                    Step::Bytes => {
                        black_box(work.byte_scratch(black_box(100))?);
                    }
                    Step::Typed => {
                        black_box(work.scratch(black_box(12), 0.0_f64)?);
                    }
                    Step::Entry | Step::Token => {}
                }
                Ok(())
            })?;
        }
        y[0].acquire_fresh::<f64>()?.fill(0.0)
    }
}

fn main() {
    let x = Tensor::new([2, 2], &[1.0_f64; 4]).unwrap().into_dyn();
    let mut engine = serial();
    println!("step ns");
    for step in [Step::Entry, Step::Token, Step::Bytes, Step::Typed] {
        let mut best = f64::INFINITY;
        for _ in 0..SAMPLES {
            let start = Instant::now();
            for _ in 0..CALLS {
                drop(black_box(apply(&Probe(step), &mut engine, [black_box(&x)])));
            }
            best = best.min(start.elapsed().as_nanos() as f64 / CALLS as f64);
        }
        println!("{step:?} {best:.1}");
    }
}

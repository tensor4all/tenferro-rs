//! Where the time of one call goes, for one to four outputs.
//!
//! An op that does no work is stopped at one stage of the entry after the other
//! by an error, so the difference of two rows is the cost of the stage between
//! them. It uses the public API only and therefore runs on any version of the
//! entry. Every value is the fastest of many short samples; it shows where time
//! goes and is not the overhead gate, which compares with a bare call.
//!
//! Run it pinned: `taskset -c <core> target/release/examples/entry_breakdown`.

use std::{hint::black_box, time::Instant};

use tenferro_core::{
    engine::{Device, Engine, EngineTarget},
    op::{apply_outputs, run_into, Call, Error, Meta, Metas, Op, Shapes, Support},
    target::TargetMeta,
    tensor::Tensor,
};

const SAMPLES: usize = 4000;
const CALLS: usize = 250;

struct Host;
impl Device for Host {}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Stage {
    Infer,
    Support,
    Run,
    Done,
}

/// Writes `outputs` tensors of the shape of its operand.
#[derive(Debug)]
struct Probe {
    outputs: usize,
    stop: Stage,
}

impl Op for Probe {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        for _ in 0..self.outputs {
            y.push_like(&x[0]);
        }
        if self.stop == Stage::Infer {
            return Err(Error::Shape);
        }
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        if self.stop == Stage::Support {
            return Support::Unsupported;
        }
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        if self.stop == Stage::Run {
            return Err(Error::Shape);
        }
        let (_, _, targets) = call.open(self)?;
        for target in targets {
            if target.is_fresh() {
                target.acquire_fresh::<f64>()?.fill(0.0)?;
            } else {
                target.acquire_mut::<f64>()?.fill(0.0);
            }
        }
        Ok(())
    }
}

/// Nanoseconds of one call.
fn fastest(mut call: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..SAMPLES {
        let start = Instant::now();
        for _ in 0..CALLS {
            call();
        }
        best = best.min(start.elapsed().as_nanos() as f64 / CALLS as f64);
    }
    best
}

fn main() {
    let x: Tensor = Tensor::new([2, 2], &[1.0_f64; 4]).unwrap().into_dyn();
    let mut engine = Engine::new(Host);
    println!("outputs infer support run done into blocks");
    for outputs in 1..=4 {
        let mut stage = |stop| {
            let op = Probe { outputs, stop };
            fastest(|| {
                let result = apply_outputs(&op, &mut engine, [black_box(&x)]);
                assert_eq!(result.is_ok(), stop == Stage::Done);
                drop(black_box(result));
            })
        };
        let stages = [Stage::Infer, Stage::Support, Stage::Run, Stage::Done].map(&mut stage);

        // Into tensors of the caller: nothing is allocated, built or moved.
        let op = Probe {
            outputs,
            stop: Stage::Done,
        };
        let mut y = apply_outputs(&op, &mut engine, [&x]).unwrap();
        let into = fastest(|| run_into(&op, &mut engine, [black_box(&x)], &mut y).unwrap());

        // As many blocks of a shared pool, taken and returned.
        let pool = engine.host_pool().clone();
        let blocks = fastest(|| {
            let block = || Tensor::new_in([4], &[0.0_f64; 4], &pool).unwrap();
            let held: [_; 4] = std::array::from_fn(|index| (index < outputs).then(block));
            drop(black_box(held));
        });
        drop(pool);

        let [infer, support, run, done] = stages;
        println!("{outputs} {infer:.1} {support:.1} {run:.1} {done:.1} {into:.1} {blocks:.1}");
    }
}

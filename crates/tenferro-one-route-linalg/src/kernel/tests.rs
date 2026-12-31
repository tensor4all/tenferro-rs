use std::sync::atomic::{AtomicUsize, Ordering};

use tenferro_core::{
    op::{apply, Call, Error, Meta, Metas, Op, Shapes},
    tensor::Tensor,
};

use super::{elements, part, provide, run_with_parts, run_workspace};
use crate::LinalgError;

#[test]
fn a_part_of_the_scratch_is_whole_lines_or_an_error() {
    assert_eq!(part::<f64>(0).unwrap(), 0);
    assert_eq!(part::<f64>(1).unwrap(), 64);
    assert_eq!(part::<f64>(9).unwrap(), 128);
    assert!(part::<f64>(usize::MAX / 8).is_err());
    assert!(part::<f64>(usize::MAX).is_err());
}

#[test]
fn elements_beyond_a_part_are_an_error() {
    let mut bytes = [std::mem::MaybeUninit::<u8>::uninit(); 64];
    assert!(elements::<u8>(&mut bytes, 64).is_ok());
    assert!(elements::<u8>(&mut bytes, 65).is_err());
}

#[derive(Debug)]
struct RetryOp {
    part_bytes: usize,
    need_workspace: usize,
    fail_other: bool,
    attempts: AtomicUsize,
    first_have: AtomicUsize,
    last_have: AtomicUsize,
}

impl RetryOp {
    fn new(part_bytes: usize, need_workspace: usize, fail_other: bool) -> Self {
        Self {
            part_bytes,
            need_workspace,
            fail_other,
            attempts: AtomicUsize::new(0),
            first_have: AtomicUsize::new(usize::MAX),
            last_have: AtomicUsize::new(0),
        }
    }
}

impl Op for RetryOp {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, _, y) = call.open(self)?;
        provide(&mut e, |exec, mut work| {
            let check = |ws: &[std::mem::MaybeUninit<u8>]| -> tlinalg::Result<()> {
                let attempt = self.attempts.fetch_add(1, Ordering::Relaxed);
                if attempt == 0 {
                    self.first_have.store(ws.len(), Ordering::Relaxed);
                }
                self.last_have.store(ws.len(), Ordering::Relaxed);
                if self.fail_other {
                    return Err(tlinalg::Error::NonConvergence {
                        op: tlinalg::Op::Svd,
                    });
                }
                if ws.len() < self.need_workspace {
                    return Err(tlinalg::Error::InsufficientWorkspace {
                        op: tlinalg::Op::Svd,
                        needed: self.need_workspace,
                        have: ws.len(),
                    });
                }
                Ok(())
            };
            if self.part_bytes == 0 {
                run_workspace(&mut work, exec, |_, ws| check(ws))
            } else {
                run_with_parts(&mut work, exec, [self.part_bytes], |_, [p], ws| {
                    assert_eq!(p.len(), self.part_bytes);
                    check(ws)?;
                    Ok(())
                })
            }
        })?;
        y[0].acquire_fresh::<f64>()?.fill(1.0)
    }
}

#[derive(Debug)]
struct WarmExact(usize);

impl Op for WarmExact {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, _, y) = call.open(self)?;
        let _ = e.byte_scratch(self.0)?;
        y[0].acquire_fresh::<f64>()?.fill(0.0)
    }
}

#[test]
fn run_workspace_and_run_with_parts_retry_on_insufficient_workspace_and_track_usage() {
    let x = Tensor::new([1], &[1.0_f64]).unwrap();
    let mut engine = tenferro_cpu::one_route::serial();

    // Pre-warm kept scratch to a too-small 64-byte line (usage = 16).
    apply(&WarmExact(16), &mut engine, [&x]).unwrap();
    assert_eq!(engine.usage().scratch_bytes, 16);
    assert_eq!(engine.cache_usage().scratch_bytes, 64);

    // `run_workspace` tries kept 64B, hits InsufficientWorkspace(200), grows to 256B, retries.
    let op = RetryOp::new(0, 200, false);
    apply(&op, &mut engine, [&x]).unwrap();
    assert_eq!(op.attempts.load(Ordering::Relaxed), 2);
    assert_eq!(op.first_have.load(Ordering::Relaxed), 64);
    assert_eq!(op.last_have.load(Ordering::Relaxed), 256);
    assert_eq!(engine.usage().scratch_bytes, 256);
    assert_eq!(engine.cache_usage().scratch_bytes, 256);

    // Warm repeat succeeds on the first try without retrying.
    let warm = RetryOp::new(0, 200, false);
    apply(&warm, &mut engine, [&x]).unwrap();
    assert_eq!(warm.attempts.load(Ordering::Relaxed), 1);
    assert_eq!(warm.first_have.load(Ordering::Relaxed), 256);
    assert_eq!(engine.usage().scratch_bytes, 256);

    // `run_with_parts` with 64B part + 200B workspace: kept 256B leaves 192B < 200B -> retry to 320B.
    let parted = RetryOp::new(64, 200, false);
    apply(&parted, &mut engine, [&x]).unwrap();
    assert_eq!(parted.attempts.load(Ordering::Relaxed), 2);
    assert_eq!(parted.first_have.load(Ordering::Relaxed), 192);
    assert_eq!(parted.last_have.load(Ordering::Relaxed), 256);
    assert_eq!(engine.usage().scratch_bytes, 320);
    assert_eq!(engine.cache_usage().scratch_bytes, 320);

    // Warm repeat of `run_with_parts` succeeds in one attempt.
    let parted_warm = RetryOp::new(64, 200, false);
    apply(&parted_warm, &mut engine, [&x]).unwrap();
    assert_eq!(parted_warm.attempts.load(Ordering::Relaxed), 1);

    // Non-workspace provider errors never retry.
    let failed_op = RetryOp::new(0, 200, true);
    let err = apply(&failed_op, &mut engine, [&x]).unwrap_err();
    assert_eq!(failed_op.attempts.load(Ordering::Relaxed), 1);
    assert!(matches!(
        err,
        Error::Kernel(source) if matches!(source.downcast_ref(), Some(LinalgError::NonConvergence { op: "svd" }))
    ));
}

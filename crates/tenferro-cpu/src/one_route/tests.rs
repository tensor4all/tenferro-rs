use std::{
    cell::RefCell,
    mem,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Barrier, Mutex,
    },
};

use super::*;
use tenferro_core::{
    op::{apply, Call, Dims, Meta, Metas, Op, Shapes, NO_INPUTS},
    storage::HostPool,
    tensor::{DType, Tensor},
};

/// Returns the threads of its engine, and fills scratch on all of them.
#[derive(Debug)]
struct Width;

impl Op for Width {
    fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        outputs.push(Meta::new(DType::F64, Dims::new(&[1])));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut execution, _, targets) = call.open(self)?;
        let threads = execution.cpu().ok_or(Error::Unsupported)?.threads();
        let sum = execution.with_exec(|exec, mut work| {
            assert_eq!(exec.budget().get(), threads);
            let scratch = work.scratch(100, 0.0_f64)?;
            let mut chunks: Vec<_> = scratch.chunks_mut(100_usize.div_ceil(threads)).collect();
            let shares = vec![1; chunks.len()];
            let ran = AtomicUsize::new(0);
            exec.fork_sized_slots(&shares, &mut chunks, |_, chunk, _| {
                chunk.fill(1.0);
                ran.fetch_add(1, Ordering::Relaxed);
            })
            .unwrap();
            assert_eq!(ran.into_inner(), chunks.len());
            Ok(chunks.iter().flat_map(|chunk| chunk.iter()).sum::<f64>())
        })?;
        assert_eq!(sum, 100.0);
        targets[0].acquire_fresh::<f64>()?.fill(threads as f64)
    }
}

fn width(engine: &mut Engine) -> Result<f64, Error> {
    let y: Tensor = apply(&Width, engine, NO_INPUTS)?;
    let y = y.map()?;
    Ok(y.host::<f64>()?.data()[0])
}

/// An engine with exactly `threads` threads.
fn pooled(threads: usize) -> Engine {
    let pool = threadteam::Pool::builder().threads(threads).build();
    let engine = engine(pool.unwrap());
    assert_eq!(engine.threads(), threads);
    engine
}

#[test]
fn a_kernel_gets_all_threads_and_scratch_together() {
    assert_eq!(width(&mut serial()).unwrap(), 1.0);
    if cfg!(miri) {
        return;
    }
    // A pool of one thread needs no workers.
    assert_eq!(width(&mut pooled(1)).unwrap(), 1.0);
    let mut engine = pooled(3);
    for _ in 0..3 {
        assert_eq!(width(&mut engine).unwrap(), 3.0);
    }
    assert!(format!("{:?}", engine.host_device::<Cpu>()).contains("threads: 3"));
}

#[test]
fn lanes_have_the_threads_of_their_shares_and_run_at_the_same_time() {
    if cfg!(miri) {
        return;
    }
    let mut engine = pooled(4);
    for shares in [&[1, 1, 1, 1][..], &[2, 2], &[3, 1], &[1, 2], &[4], &[]] {
        // Every lane waits for all others, so this ends only if they overlap.
        let barrier = Barrier::new(shares.len());
        let threads = Mutex::new(std::collections::HashSet::new());
        let widths = engine.with_lanes(shares, |i, lane| {
            barrier.wait();
            threads.lock().unwrap().insert(std::thread::current().id());
            assert_eq!(lane.threads(), shares[i]);
            width(lane).unwrap() as usize
        });
        assert_eq!(widths.unwrap(), shares);
        assert_eq!(threads.into_inner().unwrap().len(), shares.len());
    }
    // The whole team is back.
    assert_eq!(width(&mut engine).unwrap(), 4.0);
}

#[test]
fn a_lane_is_split_within_its_share() {
    if cfg!(miri) {
        return;
    }
    let mut engine = pooled(4);
    let widths = engine.with_lanes(&[3, 1], |i, lane| {
        let too_many = lane.with_lanes(&[3 - 2 * i, 1], |_, _| ());
        assert!(matches!(too_many, Err(Error::Lanes(_))));
        let shares: &[usize] = if i == 0 { &[2, 1] } else { &[1] };
        let inner = lane.with_lanes(shares, |_, inner| width(inner).unwrap());
        (inner.unwrap(), width(lane).unwrap())
    });
    assert_eq!(widths.unwrap(), [(vec![2.0, 1.0], 3.0), (vec![1.0], 1.0)]);
}

#[test]
fn wrong_shares_and_foreign_engines_are_refused_before_a_lane_runs() {
    struct Other;
    impl Device for Other {}
    let never = |_: usize, _: &mut Engine| -> () { unreachable!() };
    let mut engine = serial();
    for shares in [&[0][..], &[2], &[1, 1], &[1, 0], &[usize::MAX, 2]] {
        let refused = engine.with_lanes(shares, never);
        assert!(
            matches!(&refused, Err(Error::Lanes(why)) if why.contains("1 threads")),
            "{refused:?}"
        );
    }
    assert!(engine.with_lanes(&[], never).unwrap().is_empty());
    assert_eq!(width(&mut engine).unwrap(), 1.0);

    let mut other = Engine::new(Other);
    assert_eq!(other.threads(), 0);
    assert!(matches!(
        other.with_lanes(&[1], never),
        Err(Error::Unsupported)
    ));
    assert!(matches!(width(&mut other), Err(Error::Unsupported)));
}

#[test]
fn a_broken_or_foreign_engine_is_reported_before_its_shares() {
    struct Other;
    impl Device for Other {}
    let never = |_: usize, _: &mut Engine| -> () { unreachable!() };
    let mut broken = serial();
    assert!(apply(&Panics, &mut broken, NO_INPUTS).is_err());
    let mut other = Engine::new(Other);
    let mut broken_other = Engine::new(Other);
    let result = broken_other.split(1, |_: &mut Other, _| -> Result<(), Error> {
        panic!("other")
    });
    assert!(result.is_err());
    for shares in [&[][..], &[1], &[0], &[2], &[usize::MAX, 2]] {
        for engine in [&mut broken, &mut broken_other] {
            let refused = engine.with_lanes(shares, never);
            assert!(
                matches!(refused, Err(Error::EngineBroken(_))),
                "{refused:?}"
            );
        }
        let refused = other.with_lanes(shares, never);
        assert!(matches!(refused, Err(Error::Unsupported)), "{refused:?}");
    }
    broken.recover().unwrap();
    assert!(matches!(
        broken.with_lanes(&[2], never),
        Err(Error::Lanes(_))
    ));
}

/// Needs a fresh 1 MiB host output but no execution token of its own.
#[derive(Debug)]
struct Big;

impl Op for Big {
    fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        outputs.push(Meta::new(DType::F64, Dims::new(&[131_072])));
        Ok(())
    }

    fn first_touch_depth(&self, _: &[Meta]) -> Option<usize> {
        Some(65)
    }

    fn run(&self, _: Call<'_>) -> Result<(), Error> {
        Err(Error::Unsupported)
    }
}

/// Panics in the kernel while it holds the token of its engine.
#[derive(Debug)]
struct Panics;

impl Op for Panics {
    fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        outputs.push(Meta::new(DType::F64, Dims::new(&[1])));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut execution, _, _) = call.open(self)?;
        execution.with_exec(|_, _| panic!("kernel panic"))
    }
}

#[test]
fn a_panic_in_a_lane_lets_the_others_end_and_breaks_the_engine() {
    let (mut engine, shares) = match cfg!(miri) {
        true => (serial(), &[1][..]),
        false => (pooled(3), &[1, 1, 1][..]),
    };
    let last = shares.len() - 1;
    let ended = AtomicUsize::new(0);
    let result = engine.with_lanes(shares, |i, lane| {
        if i == last {
            assert!(apply(&Panics, lane, NO_INPUTS).is_err());
            // The token is free again, and the lane may recover by itself.
            lane.recover().unwrap();
            assert_eq!(width(lane).unwrap(), 1.0);
            assert!(apply(&Panics, lane, NO_INPUTS).is_err());
        }
        ended.fetch_add(1, Ordering::Relaxed);
    });
    assert!(matches!(&result, Err(Error::EngineBroken(cause)) if cause == "kernel panic"));
    assert_eq!(ended.into_inner(), shares.len());
    assert!(matches!(width(&mut engine), Err(Error::EngineBroken(_))));
    engine.recover().unwrap();
    assert_eq!(width(&mut engine).unwrap(), shares.len() as f64);
    assert_eq!(
        engine.with_lanes(shares, |i, _| i).unwrap().len(),
        shares.len()
    );
}

thread_local!(static KEPT: RefCell<Vec<Engine>> = const { RefCell::new(Vec::new()) });

#[test]
fn an_engine_kept_after_its_lane_has_no_threads_any_more() {
    let mut engines = vec![(serial().with_host_pool(HostPool::new(0)), vec![1])];
    if !cfg!(miri) {
        engines.push((pooled(2).with_host_pool(HostPool::new(0)), vec![1, 1]));
        engines.push((pooled(4).with_host_pool(HostPool::new(0)), vec![2, 2]));
    }
    for (mut engine, shares) in engines {
        engine
            .with_lanes(&shares, |i, lane| {
                let taken = mem::replace(lane, serial());
                KEPT.with_borrow_mut(|kept| {
                    kept.push(taken);
                    // It works as long as the lane runs.
                    assert_eq!(width(&mut kept[0]).unwrap(), shares[i] as f64);
                });
            })
            .unwrap();
        // Each thread tries its own; then the split engine is gone as well.
        let check = |_: usize, _: &mut Engine| {
            KEPT.with_borrow_mut(|kept| {
                let kept = &mut kept[0];
                assert!(matches!(width(kept), Err(Error::Lanes(_))));
                assert!(matches!(apply(&Big, kept, NO_INPUTS), Err(Error::Lanes(_))));
                assert!(matches!(
                    kept.with_lanes(&[1], |_, _| ()),
                    Err(Error::Lanes(_))
                ));
                assert_eq!(kept.threads(), 1);
            });
        };
        engine.with_lanes(&shares, check).unwrap();
        drop(engine);
        check(0, &mut serial());
        KEPT.take();
    }
}

#[test]
fn the_token_of_a_lane_ends_with_its_scope() {
    let budget = |exec: Exec<'_>| Ok(exec.budget().get());
    let kept = LaneToken::scope(Exec::serial(), |token| {
        assert_eq!(token.lend(budget).unwrap(), 1);
        // The token is lent once at a time.
        let twice = token.lend(|_| token.lend(budget));
        assert!(matches!(twice, Err(Error::Lanes(_))));
        // A panic of the kernel gives it back.
        let panics = || token.lend(|_| -> Result<(), Error> { panic!("lent") });
        assert!(catch_unwind(AssertUnwindSafe(panics)).is_err());
        assert_eq!((token.lend(budget).unwrap(), token.threads()), (1, 1));
        token
    });
    assert!(matches!(kept.lend(budget), Err(Error::Lanes(_))));

    // Also if the scope unwinds.
    let mut kept = None;
    let unwinds = || {
        LaneToken::scope(Exec::serial(), |token| {
            kept = Some(token);
            panic!("scope");
        })
    };
    assert!(catch_unwind(AssertUnwindSafe(unwinds)).is_err());
    assert!(matches!(kept.unwrap().lend(budget), Err(Error::Lanes(_))));
}

#[test]
fn host_combine_runs_on_the_engine_through_the_combine_op() {
    use tenferro_core::op::{run_into_with_modes, Combine};
    use tenferro_core::target::{Coeff, TargetMode};
    use tenferro_core::tensor::Tensor;

    let mut engine = if cfg!(miri) { serial() } else { pooled(2) };
    let x = Tensor::new([2], &[1.0, 2.0]).unwrap().into_dyn();
    let mut y = Tensor::new([2], &[10.0, 20.0]).unwrap().into_dyn();
    let mode = [TargetMode::Combine {
        alpha: Coeff::real(2.0),
        beta: Coeff::real(3.0),
    }];
    run_into_with_modes(
        &Combine,
        &mut engine,
        [&x],
        std::slice::from_mut(&mut y),
        &mode,
    )
    .unwrap();
    assert_eq!(
        y.map().unwrap().host::<f64>().unwrap().data(),
        &[32.0, 64.0]
    );
}

#[test]
fn a_pool_that_cannot_be_reserved_leaves_a_serial_engine_and_a_warning() {
    if cfg!(miri) {
        return;
    }
    let guard = crate::contraction::TeamReservationTestGuard::install(
        std::time::Duration::ZERO,
        std::time::Duration::ZERO,
        None,
        threadteam::Refused::Busy,
    );
    let pool = threadteam::Pool::builder().threads(2).build().unwrap();
    let mut engine = engine(pool);
    assert_eq!((engine.threads(), width(&mut engine).unwrap()), (1, 1.0));
    let warnings = guard.warnings();
    assert!(
        warnings.len() == 1 && warnings[0].contains("calling thread"),
        "{warnings:?}"
    );
}

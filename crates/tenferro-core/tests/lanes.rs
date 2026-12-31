//! Scratch of an engine and its split into lanes (E4, E5, S6). The backend
//! here runs each lane on a thread of its own, so that Miri sees everything
//! that the core moves between threads.

use std::{
    cell::RefCell,
    mem::{self, MaybeUninit},
    panic::panic_any,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Barrier,
    },
};

use tenferro_core::{
    engine::{Device, Engine, EngineTarget, Lane, PlanCache, Usage},
    op::{apply, Call, Error, Meta, Metas, Op, Operand, Shapes},
    storage::Domain,
    tensor::{Tensor, TensorError},
};

struct Host;
impl Device for Host {}

/// Runs `f` on every lane, each on its own thread.
fn on_threads<R: Send>(
    engine: &mut Engine,
    lanes: usize,
    f: impl Fn(usize, &mut Engine) -> R + Sync,
) -> Result<Vec<Result<R, Error>>, Error> {
    engine.split(lanes, |_: &mut Host, lanes| {
        let f = &f;
        Ok(std::thread::scope(|scope| {
            let run = |(i, lane): (usize, _)| {
                let lane: &mut Lane = lane;
                scope.spawn(move || lane.run(Host, |engine| f(i, engine)))
            };
            let threads: Vec<_> = lanes.iter_mut().enumerate().map(run).collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        }))
    })
}

fn scalar(value: f64) -> Tensor {
    Tensor::new([], &[value]).unwrap().into_dyn()
}

fn value(tensor: &Tensor) -> f64 {
    tensor.map().unwrap().host::<f64>().unwrap().data()[0]
}

fn read(x: &Operand<'_>) -> Result<f64, Error> {
    let Operand::Read { view, .. } = x else {
        return Err(Error::Shape);
    };
    Ok(view.map()?.host::<f64>()?.data()[0])
}

/// Returns what the last user left in typed scratch, and leaves its operand.
/// It takes byte scratch and a plan as well.
#[derive(Debug, Default)]
struct Swap {
    plans: AtomicUsize,
}

impl Op for Swap {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        e.plan("swap", || {
            self.plans.fetch_add(1, Ordering::Relaxed);
            Ok(Arc::new(()))
        })?;
        e.byte_scratch(100)?.fill(MaybeUninit::new(7));
        let new = read(&x[0])?;
        let old = mem::replace(&mut e.scratch(4, 0.0_f64)?[3], new);
        e.count_packed(1);
        y[0].acquire_fresh::<f64>()?.fill(old)
    }
}

/// Panics if its operand is negative, and is an error if it is zero.
#[derive(Debug)]
struct Fails;

impl Op for Fails {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, x, y) = call.open(self)?;
        let x = read(&x[0])?;
        assert!(x >= 0.0, "kernel panic at {x}");
        if x == 0.0 {
            return Err(Error::Unsupported);
        }
        y[0].acquire_fresh::<f64>()?.fill(x)
    }
}

#[test]
fn lanes_have_their_own_scratch_which_the_engine_keeps() {
    let mut engine = Engine::new(Host);
    let op = Swap::default();
    let old = |engine: &mut Engine, new: f64| value(&apply(&op, engine, [&scalar(new)]).unwrap());
    assert_eq!(old(&mut engine, 9.0), 0.0);

    let split = |engine: &mut Engine, lanes: usize, new: f64| -> Vec<f64> {
        let results = on_threads(engine, lanes, |i, lane| old(lane, new + i as f64)).unwrap();
        results.into_iter().map(Result::unwrap).collect()
    };
    // New scratch at first, then what the lane of the same index left. Fewer
    // lanes leave the others alone.
    assert_eq!(split(&mut engine, 3, 10.0), [0.0, 0.0, 0.0]);
    assert_eq!(split(&mut engine, 2, 20.0), [10.0, 11.0]);
    assert_eq!(split(&mut engine, 3, 30.0), [20.0, 21.0, 12.0]);
    assert!(split(&mut engine, 0, 0.0).is_empty());
    assert_eq!(old(&mut engine, 0.0), 9.0);

    // Two typed requests of 32 bytes and one of 100 bytes in whole lines, for
    // the engine and for each of three lanes.
    assert_eq!(engine.cache_usage().scratch_bytes, 4 * (32 + 128));
    let expected = Usage {
        packed: 10,
        staged: 0,
        scratch_bytes: 100,
    };
    assert_eq!(engine.usage(), expected);
    engine.clear_caches();
    assert_eq!(engine.cache_usage().scratch_bytes, 0);
    assert_eq!(split(&mut engine, 2, 1.0), [0.0, 0.0]);
}

#[test]
fn lanes_run_at_the_same_time() {
    let mut engine = Engine::new(Host);
    let barrier = Barrier::new(3);
    let results = on_threads(&mut engine, 3, |_, lane| {
        barrier.wait();
        value(&apply(&Fails, lane, [&scalar(2.0)]).unwrap())
    });
    assert_eq!(results.unwrap().len(), 3);
}

#[test]
fn lanes_share_plans_and_the_host_pool_and_their_tensors_outlive_them() {
    for shared in [false, true] {
        let mut engine = Engine::new(Host);
        if shared {
            engine = engine.with_plan_cache(PlanCache::new(4));
        }
        let op = Swap::default();
        apply(&op, &mut engine, [&scalar(0.0)]).unwrap();
        let run = |i: usize, lane: &mut Engine| {
            apply(&op, lane, [&scalar(0.0)]).unwrap();
            // The recovery of a usable lane does nothing, and a lane that
            // clears its caches leaves the shared plans.
            lane.recover().unwrap();
            lane.clear_caches();
            apply(&op, lane, [&scalar(0.0)]).unwrap();
            apply(&Fails, lane, [&scalar(1.0 + i as f64)]).unwrap()
        };
        let results = on_threads(&mut engine, 2, run).unwrap();
        assert_eq!(op.plans.load(Ordering::Relaxed), 1);
        let tensors: Vec<Tensor> = results.into_iter().map(Result::unwrap).collect();
        assert_eq!((value(&tensors[0]), value(&tensors[1])), (1.0, 2.0));
        let idle = engine.host_pool().stats().idle_blocks;
        drop(tensors);
        assert_eq!(engine.host_pool().stats().idle_blocks, idle + 2);
    }
}

/// Makes its plan only when both lanes are making it.
#[derive(Debug)]
struct Meet(Barrier);

impl Op for Meet {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        e.plan("meet", || {
            self.0.wait();
            Ok(Arc::new(()))
        })?;
        y[0].acquire_fresh::<f64>()?.fill(read(&x[0])?)
    }
}

#[test]
fn a_plan_that_two_lanes_make_at_once_is_kept_once() {
    let mut engine = Engine::new(Host);
    let op = Meet(Barrier::new(2));
    let run = |_: usize, lane: &mut Engine| apply(&op, lane, [&scalar(1.0)]).map(|_| ());
    for result in on_threads(&mut engine, 2, run).unwrap() {
        result.unwrap().unwrap();
    }
    let stats = engine.plan_cache().stats();
    assert_eq!((stats.cached, stats.misses, stats.hits), (1, 2, 0));
}

#[test]
fn an_error_in_a_lane_breaks_nothing() {
    let mut engine = Engine::new(Host);
    let run = |i: usize, lane: &mut Engine| apply(&Fails, lane, [&scalar(i as f64)]);
    let results = on_threads(&mut engine, 2, run).unwrap();
    assert!(matches!(results[0], Ok(Err(Error::Unsupported))));
    assert_eq!(value(results[1].as_ref().unwrap().as_ref().unwrap()), 1.0);
    let refused = engine.split(1, |_: &mut Host, _| Err::<(), _>(Error::Shape));
    assert!(matches!(refused, Err(Error::Shape)));
    assert!(apply(&Fails, &mut engine, [&scalar(1.0)]).is_ok());
}

#[test]
fn a_panic_in_a_lane_breaks_the_engine_after_all_lanes_have_ended() {
    // In a kernel, in the closure of the lane, and in the backend.
    for place in 0..3 {
        let mut engine = Engine::new(Host);
        apply(&Swap::default(), &mut engine, [&scalar(0.0)]).unwrap();
        let ended = AtomicUsize::new(0);
        let result = engine.split(3, |_: &mut Host, lanes| {
            for (i, lane) in lanes.iter_mut().enumerate() {
                let result = lane.run(Host, |engine| {
                    match (place, i) {
                        (0, 1 | 2) => {
                            let x = scalar(-(i as f64));
                            let result = apply(&Fails, engine, [&x]);
                            assert!(matches!(result, Err(Error::EngineBroken(_))));
                        }
                        (1, 1 | 2) => panic!("closure panic {i}"),
                        _ => {}
                    }
                    ended.fetch_add(1, Ordering::Relaxed);
                });
                assert_eq!(result.is_err(), place == 1 && i > 0);
                // A broken lane does not run again.
                let again = lane.run(Host, |_| ()).is_ok();
                assert_eq!(again, place == 2 || i == 0);
            }
            assert!(place != 2, "backend panic");
            Ok(())
        });
        let cause = ["kernel panic at -1", "closure panic 1", "backend panic"][place];
        assert!(
            matches!(&result, Err(Error::EngineBroken(found)) if found == cause),
            "{result:?}"
        );
        assert_eq!(ended.into_inner(), if place == 1 { 1 } else { 3 });

        // Broken: neither an op nor another split runs, until the recovery.
        let result = apply(&Fails, &mut engine, [&scalar(1.0)]);
        assert!(matches!(result, Err(Error::EngineBroken(found)) if found == cause));
        let result = engine.split(1, |_: &mut Host, _| -> Result<(), Error> { unreachable!() });
        assert!(matches!(result, Err(Error::EngineBroken(found)) if found == cause));
        engine.recover().unwrap();
        assert_eq!(engine.cache_usage().scratch_bytes, 0);
        assert_eq!(on_threads(&mut engine, 2, |i, _| i).unwrap().len(), 2);
    }
}

#[test]
fn a_lane_that_recovers_leaves_the_engine_usable() {
    let mut engine = Engine::new(Host);
    let results = on_threads(&mut engine, 2, |_, lane| {
        assert!(apply(&Fails, lane, [&scalar(-1.0)]).is_err());
        lane.recover().unwrap();
        value(&apply(&Fails, lane, [&scalar(3.0)]).unwrap())
    });
    assert!(results.unwrap().into_iter().all(|r| r.unwrap() == 3.0));
    assert!(apply(&Fails, &mut engine, [&scalar(1.0)]).is_ok());
}

#[test]
fn a_broken_lane_breaks_the_engine_also_if_its_engine_was_replaced() {
    thread_local!(static KEPT: RefCell<Option<Engine>> = const { RefCell::new(None) });
    let fail = |engine: &mut Engine| {
        let result = apply(&Fails, engine, [&scalar(-1.0)]);
        assert!(matches!(result, Err(Error::EngineBroken(_))));
    };
    // The broken engine is dropped, breaks after it was taken out, or recovers
    // there.
    for (place, breaks) in [(0, true), (1, true), (2, false)] {
        let mut engine = Engine::new(Host);
        let result = on_threads(&mut engine, 2, |i, lane| {
            if i == 0 {
                return;
            }
            if place == 0 {
                fail(lane);
                drop(mem::replace(lane, Engine::new(Host)));
            } else {
                let mut taken = mem::replace(lane, Engine::new(Host));
                fail(&mut taken);
                if place == 2 {
                    taken.recover().unwrap();
                }
                KEPT.set(Some(taken));
            }
            // The replacement itself is usable.
            apply(&Fails, lane, [&scalar(1.0)]).unwrap();
        });
        let cause = "kernel panic at -1";
        match result {
            Err(Error::EngineBroken(found)) => assert!(breaks && found == cause),
            result => assert!(!breaks && result.is_ok(), "{place}: {result:?}"),
        }
        assert_eq!(apply(&Fails, &mut engine, [&scalar(1.0)]).is_err(), breaks);
        engine.recover().unwrap();
        assert!(on_threads(&mut engine, 2, |_, _| ()).is_ok());
    }

    // What a kept engine does after its lane has ended is its own affair.
    let mut engine = Engine::new(Host);
    let split = engine.split(1, |_: &mut Host, lanes| {
        lanes[0].run(Host, |lane| {
            KEPT.set(Some(mem::replace(lane, Engine::new(Host))));
        })?;
        KEPT.with_borrow_mut(|kept| fail(kept.as_mut().unwrap()));
        lanes[0].run(Host, |_| ())
    });
    split.unwrap();
    KEPT.take();
    assert!(apply(&Fails, &mut engine, [&scalar(1.0)]).is_ok());
}

/// The payload of a panic whose destructor always panics as well, with another
/// one. The core has to leak it in the end; it has no size, so Miri finds no
/// memory missing.
struct Bomb;

impl Drop for Bomb {
    fn drop(&mut self) {
        panic_any(Bomb);
    }
}

/// Panics with a [`Bomb`].
#[derive(Debug)]
struct Explodes;

impl Op for Explodes {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, _: Call<'_>) -> Result<(), Error> {
        panic_any(Bomb)
    }
}

#[test]
fn a_panic_whose_payload_panics_when_dropped_still_only_breaks_the_engine() {
    // In a kernel, in the closure of the lane, and in the backend; then in
    // both of these after the lane was broken already.
    for place in 0..5 {
        let mut engine = Engine::new(Host);
        let result = engine.split(1, |_: &mut Host, lanes| {
            let result = lanes[0].run(Host, |lane| match place {
                0 => assert!(matches!(
                    apply(&Explodes, lane, [&scalar(1.0)]),
                    Err(Error::EngineBroken(_))
                )),
                1 => panic_any(Bomb),
                3 | 4 => {
                    assert!(apply(&Fails, lane, [&scalar(-1.0)]).is_err());
                    if place == 3 {
                        panic_any(Bomb);
                    }
                }
                _ => {}
            });
            let panicked = place == 1 || place == 3;
            assert_eq!(matches!(result, Err(Error::EngineBroken(_))), panicked);
            if place == 2 || place == 4 {
                panic_any(Bomb);
            }
            Ok(())
        });
        let cause = match place {
            3 | 4 => "kernel panic at -1",
            _ => "non-string kernel panic",
        };
        assert!(
            matches!(&result, Err(Error::EngineBroken(found)) if found == cause),
            "{place}: {result:?}"
        );
        let result = apply(&Fails, &mut engine, [&scalar(1.0)]);
        assert!(matches!(result, Err(Error::EngineBroken(found)) if found == cause));
        engine.recover().unwrap();
        assert!(apply(&Fails, &mut engine, [&scalar(1.0)]).is_ok());
    }
}

#[test]
fn only_a_host_engine_of_the_backend_is_split() {
    struct Other;
    impl Device for Other {}
    struct Gpu(Domain);
    impl Device for Gpu {
        fn target(&self) -> EngineTarget {
            EngineTarget::device(self.0)
        }
    }
    let mut host = Engine::new(Host);
    let result = host.split(1, |_: &mut Other, _| -> Result<(), Error> {
        unreachable!()
    });
    assert!(matches!(result, Err(Error::Unsupported)));
    assert!(host.host_device::<Host>().is_some() && host.host_device::<Other>().is_none());

    // The backend of a device is not lent outside a call (K3a).
    let mut gpu = Engine::new(Gpu(Domain::new()));
    let result = gpu.split(1, |_: &mut Gpu, _| -> Result<(), Error> { unreachable!() });
    assert!(matches!(result, Err(Error::Unsupported)));
    assert!(gpu.host_device::<Gpu>().is_none());
}

#[test]
fn a_lane_is_split_again_and_keeps_the_scratch_of_its_lanes() {
    let mut engine = Engine::new(Host);
    let op = Swap::default();
    for (new, old) in [(5.0, 0.0), (6.0, 5.0)] {
        let results = on_threads(&mut engine, 2, |_, lane| {
            let inner = on_threads(lane, 2, |_, inner| {
                value(&apply(&op, inner, [&scalar(new)]).unwrap())
            });
            inner.unwrap().into_iter().all(|r| r.unwrap() == old)
        });
        assert!(results.unwrap().into_iter().all(|r| r.unwrap()));
    }
    assert_eq!(engine.cache_usage().scratch_bytes, 4 * (32 + 128));
    assert_eq!(engine.usage().packed, 8);
}

#[test]
fn an_engine_taken_out_of_its_lane_stays_valid() {
    thread_local!(static KEPT: RefCell<Option<Engine>> = const { RefCell::new(None) });
    let op = Swap::default();
    let mut engine = Engine::new(Host);
    engine
        .split(1, |_: &mut Host, lanes| {
            lanes[0].run(Host, |lane| {
                apply(&op, lane, [&scalar(4.0)]).unwrap();
                let taken = mem::replace(lane, Engine::new(Host));
                KEPT.set(Some(taken));
            })
        })
        .unwrap();
    drop(engine);
    // It owns its scratch and shares the pool of the engine that is gone.
    let mut kept = KEPT.take().unwrap();
    assert_eq!(value(&apply(&op, &mut kept, [&scalar(0.0)]).unwrap()), 4.0);
}

/// Checks byte scratch of `len` bytes, and that typed scratch is elsewhere.
#[derive(Debug)]
struct Bytes(usize);

impl Op for Bytes {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        e.scratch(16, 0_u8)?.fill(3);
        let bytes = e.byte_scratch(self.0)?;
        assert_eq!((bytes.len(), bytes.as_ptr().addr() % 64), (self.0, 0));
        // Every byte is ours: Miri checks the bounds and that all are written
        // before the sum reads them.
        let sum: u64 = bytes.iter_mut().map(|b| u64::from(*b.write(1))).sum();
        assert_eq!(sum, self.0 as u64);
        assert_eq!(e.scratch(16, 0_u8)?, [3; 16]);
        let (_, mut work) = e.device_and_workspace::<Host>().ok_or(Error::Unsupported)?;
        assert_eq!(work.byte_scratch(self.0)?.len(), self.0);
        assert!(format!("{work:?}").contains("scratch_bytes"));
        y[0].acquire_fresh::<f64>()?.fill(read(&x[0])?)
    }
}

#[test]
fn byte_scratch_is_aligned_uninitialised_and_reused() {
    let mut engine = Engine::new(Host);
    let mut run = |len: usize| apply(&Bytes(len), &mut engine, [&scalar(1.0)]).map(|_| ());
    for len in [0, 1, 63, 64, 65, 1000, 10] {
        run(len).unwrap();
    }
    for len in [usize::MAX, isize::MAX as usize + 1, isize::MAX as usize] {
        let result = run(len);
        assert!(
            matches!(result, Err(Error::Tensor(TensorError::HostAllocation))),
            "{result:?}"
        );
    }
    // Neither broken nor smaller: 1000 bytes are 16 lines.
    run(1000).unwrap();
    assert_eq!(engine.cache_usage().scratch_bytes, 16 * 64 + 16);
    assert_eq!(engine.usage().scratch_bytes, 1000);
}

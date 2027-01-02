//! Engine resources: plan caches, nested calls, engine identity, recovery
//! (K3a, E1–E3, E5a).

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use tenferro_core::{
    engine::{CacheUsage, Device, Engine, PlanCache},
    op::{apply, Call, Dims, Error, Meta, Metas, Op, Operand, Shapes},
    storage::HostPool,
    tensor::{DType, Tensor, View},
};

struct Host;
impl Device for Host {}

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

struct Plan {
    factor: f64,
    destroyed: Arc<AtomicUsize>,
}

impl Drop for Plan {
    fn drop(&mut self) {
        self.destroyed.fetch_add(1, Ordering::Relaxed);
    }
}

/// Multiplies by `factor`, which it reads from a plan.
#[derive(Debug, Default)]
struct Scale {
    factor: usize,
    made: AtomicUsize,
    destroyed: Arc<AtomicUsize>,
}

impl Scale {
    fn by(factor: usize) -> Self {
        Self {
            factor,
            ..Self::default()
        }
    }

    fn made(&self) -> usize {
        self.made.load(Ordering::Relaxed)
    }

    fn destroyed(&self) -> usize {
        self.destroyed.load(Ordering::Relaxed)
    }
}

impl Op for Scale {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let plan = e.plan(self.factor, || {
            self.made.fetch_add(1, Ordering::Relaxed);
            Ok(Arc::new(Plan {
                factor: self.factor as f64,
                destroyed: self.destroyed.clone(),
            }))
        })?;
        y[0].acquire_fresh::<f64>()?
            .fill(plan.factor * read(&x[0])?)
    }
}

#[test]
fn plans_are_shared_bounded_and_evicted_least_recently_used_first() {
    let plans = PlanCache::new(2);
    let mut one = Engine::new(Host).with_plan_cache(plans.clone());
    let mut two = Engine::new(Host).with_plan_cache(plans.clone());
    let ops = [Scale::by(2), Scale::by(3), Scale::by(5)];
    let run = |op: &Scale, engine: &mut Engine| {
        assert_eq!(
            value(&apply(op, engine, [&scalar(7.0)]).unwrap()),
            7.0 * op.factor as f64
        );
    };
    run(&ops[0], &mut one);
    run(&ops[0], &mut two);
    assert_eq!(ops[0].made(), 1);
    assert_eq!((plans.stats().hits, plans.stats().misses), (1, 1));

    run(&ops[1], &mut one);
    // The first plan is used often, partly without a lookup, so the second
    // one is evicted.
    for _ in 0..5 {
        run(&ops[0], &mut one);
    }
    run(&ops[2], &mut one);
    let stats = plans.stats();
    assert_eq!((stats.cached, stats.evictions), (2, 1));
    assert_eq!([0, 1, 2].map(|i| ops[i].destroyed()), [0, 1, 0]);
    run(&ops[0], &mut two);
    assert_eq!(ops[0].made(), 1);
}

#[test]
fn a_removed_plan_is_not_found_again_even_by_an_engine_that_just_used_it() {
    let plans = PlanCache::new(4);
    let mut engine = Engine::new(Host).with_plan_cache(plans.clone());
    let op = Scale::by(2);
    let mut run = |calls: usize| {
        for _ in 0..calls {
            apply(&op, &mut engine, [&scalar(1.0)]).unwrap();
        }
        op.made()
    };
    assert_eq!(run(4), 1);
    plans.clear();
    assert_eq!((plans.stats().cached, run(4)), (0, 2));
    plans.set_limit(0);
    assert_eq!((plans.stats().cached, run(4)), (0, 6));
    drop(engine);
    // Without a limit nothing is kept, and every plan was destroyed.
    assert_eq!(op.destroyed(), op.made());
}

/// Calls other ops through the entry.
#[derive(Debug)]
struct Nested(Mutex<Vec<String>>);

#[derive(Debug)]
struct Panics;

impl Op for Panics {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, x, y) = call.open(self)?;
        y[0].acquire_fresh::<f64>()?.fill(read(&x[0])?)?;
        panic!("nested panic");
    }
}

impl Op for Nested {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let Operand::Read { view, .. } = x[0] else {
            return Err(Error::Shape);
        };
        let doubled = e.apply(&Scale::by(2), [view])?;
        if value(&doubled) < 0.0 {
            // The op ignores the failure and completes its output.
            let error = e.apply(&Panics, [&doubled]).unwrap_err();
            self.0.lock().unwrap().push(error.to_string());
        }
        let result = value(&doubled) + 1.0;
        y[0].acquire_fresh::<f64>()?.fill(result)
    }
}

#[test]
fn nested_calls_use_the_public_entry_and_a_nested_panic_fails_the_outer_call() {
    let mut engine = Engine::new(Host);
    let op = Nested(Mutex::default());
    let y = apply(&op, &mut engine, [&scalar(3.0)]).unwrap();
    assert_eq!(value(&y), 7.0);

    let result = apply(&op, &mut engine, [&scalar(-3.0)]);
    assert!(matches!(result, Err(Error::EngineBroken(cause)) if cause == "nested panic"));
    assert_eq!(*op.0.lock().unwrap(), ["engine broken: nested panic"]);
    assert_eq!(value(&y), 7.0);
    engine.recover().unwrap();
    assert_eq!(
        value(&apply(&op, &mut engine, [&scalar(3.0)]).unwrap()),
        7.0
    );
}

#[test]
fn recovery_discards_private_caches_and_keeps_a_shared_one() {
    for shared in [false, true] {
        let pool = HostPool::new(1 << 20);
        let mut engine = Engine::new(Host).with_host_pool(pool.clone());
        if shared {
            engine = engine.with_plan_cache(PlanCache::new(4));
        }
        let op = Scale::by(2);
        for _ in 0..3 {
            apply(&op, &mut engine, [&scalar(1.0)]).unwrap();
        }
        // Recovery of a usable engine changes nothing.
        engine.recover().unwrap();
        apply(&op, &mut engine, [&scalar(1.0)]).unwrap();
        assert_eq!((op.made(), pool.stats().idle_blocks), (1, 1));

        assert!(apply(&Panics, &mut engine, [&scalar(1.0)]).is_err());
        engine.recover().unwrap();
        assert_eq!(pool.stats().idle_blocks, 0);
        apply(&op, &mut engine, [&scalar(1.0)]).unwrap();
        assert_eq!(op.made(), if shared { 1 } else { 2 });
    }
}

#[test]
fn an_engine_alone_with_its_pool_reuses_blocks_that_other_threads_return() {
    let mut engine = Engine::new(Host);
    let op = Scale::by(2);
    let calls = if cfg!(miri) { 40 } else { 4000 };
    let (send, receive) = std::sync::mpsc::sync_channel::<Tensor>(2);
    std::thread::scope(|scope| {
        scope.spawn(move || {
            for (index, tensor) in receive.into_iter().enumerate() {
                assert_eq!(value(&tensor), 2.0 * index as f64);
            }
        });
        for index in 0..calls {
            let y = apply(&op, &mut engine, [&scalar(index as f64)]).unwrap();
            send.send(y).unwrap();
        }
        drop(send);
    });
    // Two wait in the channel, one is at each end and one is on its way.
    let stats = engine.host_pool().stats();
    assert!(stats.allocations <= 5, "{stats:?}");
    assert_eq!(stats.idle_blocks as u64, stats.allocations);
}

#[test]
fn a_second_pool_handle_takes_and_frees_blocks_of_the_engine() {
    let mut engine = Engine::new(Host);
    let op = Scale::by(3);
    let call = |engine: &mut Engine| {
        assert_eq!(value(&apply(&op, engine, [&scalar(1.0)]).unwrap()), 3.0);
    };
    call(&mut engine);
    let pool = engine.host_pool().clone();
    assert_eq!((pool.stats().idle_blocks, pool.stats().allocations), (1, 1));
    // The block goes to a tensor of the other handle, so the engine needs one
    // more. Then both are idle, and the handle frees them.
    let kept = Tensor::new_in([], &[5.0], &pool).unwrap();
    call(&mut engine);
    assert_eq!(pool.stats().allocations, 2);
    assert_eq!(kept.map().unwrap()[[]], 5.0);
    drop(kept);
    assert_eq!(pool.stats().idle_blocks, 2);
    pool.clear();
    assert_eq!(pool.stats().idle_blocks, 0);
    // Alone again.
    drop(pool);
    call(&mut engine);
    call(&mut engine);
    let stats = engine.host_pool().stats();
    assert_eq!((stats.idle_blocks, stats.allocations), (1, 3));
}

/// Uses one leased plan and scratch of two element types.
#[derive(Debug)]
struct Keeps;

impl Op for Keeps {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut engine, x, y) = call.open(self)?;
        let _lease = engine.lease("keeps", || Ok::<_, Error>(0_u8))?;
        engine.scratch(3, 0_u32)?;
        engine.scratch(2, 0.0_f64)?;
        y[0].acquire_fresh::<f64>()?.fill(read(&x[0])?)
    }
}

#[test]
fn an_engine_reports_and_clears_all_its_caches() {
    let shared = PlanCache::new(4);
    for (mut engine, plans_after) in [
        (Engine::new(Host), 0),
        (Engine::new(Host).with_plan_cache(shared.clone()), 1),
    ] {
        let op = Scale::by(2);
        for _ in 0..3 {
            apply(&op, &mut engine, [&scalar(1.0)]).unwrap();
        }
        apply(&Keeps, &mut engine, [&scalar(1.0)]).unwrap();
        let usage = engine.cache_usage();
        assert_eq!((usage.pool_blocks, usage.scratch_bytes), (1, 28));
        assert!(usage.pool_bytes >= 8);
        assert_eq!((usage.plans, usage.leases), (1, 1));

        engine.clear_caches();
        let expected = CacheUsage {
            plans: plans_after,
            ..CacheUsage::default()
        };
        assert_eq!(engine.cache_usage(), expected);
        // The engine itself no longer holds the plan it used last.
        shared.clear();
        assert_eq!(op.destroyed.load(Ordering::Relaxed), 1);
        assert_eq!(
            value(&apply(&op, &mut engine, [&scalar(1.0)]).unwrap()),
            2.0
        );
    }
}

/// Asks for scratch that no address space can hold, or for `f64` elements.
#[derive(Debug)]
struct Greedy(usize);

impl Op for Greedy {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let scratch = e.scratch(self.0, read(&x[0])?)?;
        let last = scratch[self.0 - 1];
        y[0].acquire_fresh::<f64>()?.fill(last)
    }
}

#[test]
fn scratch_that_cannot_exist_is_an_error_and_not_a_panic() {
    use tenferro_core::tensor::TensorError;
    let mut engine = Engine::new(Host);
    apply(&Greedy(4), &mut engine, [&scalar(1.0)]).unwrap();
    // The byte count of the second length wraps around to eight.
    for len in [usize::MAX, usize::MAX / 8 + 2, isize::MAX as usize / 8 + 1] {
        let result = apply(&Greedy(len), &mut engine, [&scalar(2.0)]);
        assert!(matches!(
            result,
            Err(Error::Tensor(TensorError::HostAllocation))
        ));
    }
    // The engine is not broken, and the scratch from before is still there.
    let y = apply(&Greedy(4), &mut engine, [&scalar(3.0)]).unwrap();
    assert_eq!(value(&y), 1.0);
    assert_eq!(engine.usage().scratch_bytes, 32);
    assert_eq!(engine.cache_usage().scratch_bytes, 32);
}

static OTHER: Mutex<Option<Box<dyn FnOnce() + Send>>> = Mutex::new(None);

/// Runs a call on another engine while its own is open.
#[derive(Debug)]
struct UsesAnother;

impl Op for UsesAnother {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, x, y) = call.open(self)?;
        if let Some(run) = OTHER.lock().unwrap().take() {
            run();
        }
        y[0].acquire_fresh::<f64>()?.fill(read(&x[0])?)
    }
}

#[test]
fn a_kernel_cannot_exchange_its_engine() {
    // `Execution` has no way to replace its engine (see its `compile_fail`
    // example); a second engine that breaks meanwhile leaves this one alone.
    *OTHER.lock().unwrap() = Some(Box::new(|| {
        let mut other = Engine::new(Host);
        assert!(apply(&Panics, &mut other, [&scalar(1.0)]).is_err());
    }));
    let mut engine = Engine::new(Host);
    let y = apply(&UsesAnother, &mut engine, [&scalar(4.0)]).unwrap();
    assert_eq!(value(&y), 4.0);
    assert!(apply(&Scale::by(1), &mut engine, [&y]).is_ok());
}

/// Uses `Target::load` for each kind of target, as the FFT kernel does.
#[derive(Debug)]
struct AddOne;

impl Op for AddOne {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn aliases(&self) -> &[tenferro_core::op::Alias] {
        &[tenferro_core::op::Alias {
            input: 0,
            output: 0,
            kind: tenferro_core::op::AliasKind::SameLayout,
        }]
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        use num_complex::Complex64;
        let (mut e, x, y) = call.open(self)?;
        y[0].load(x[0], |values: &mut [Complex64]| {
            let scratch = e.scratch(values.len(), Complex64::default())?;
            scratch.copy_from_slice(values);
            for (value, copy) in values.iter_mut().zip(scratch) {
                *value = *copy + 1.0;
            }
            Ok(())
        })
    }
}

#[test]
fn load_initialises_fresh_caller_and_donated_targets_and_conjugates() {
    use num_complex::Complex64;
    use tenferro_core::op::{run_into, Input};
    let c = Complex64::new;
    let data = [c(1.0, 1.0), c(2.0, 2.0), c(3.0, 3.0), c(4.0, 4.0)];
    let compact = Tensor::new([2, 2], &data).unwrap();
    // Transposed, reversed along the first axis: starts inside the storage.
    let strided = compact.t().slice(0, 0..2, -1).unwrap();
    let read = |t: &Tensor| {
        t.map()
            .unwrap()
            .host::<Complex64>()
            .unwrap()
            .data()
            .to_vec()
    };
    let straight = data.map(|v| v + 1.0);
    let turned = [data[2], data[0], data[3], data[1]].map(|v| v.conj() + 1.0);

    let mut engine = Engine::new(Host);
    let fresh = apply(&AddOne, &mut engine, [&compact]).unwrap();
    assert_eq!(read(&fresh), straight);
    let fresh = apply(&AddOne, &mut engine, [Input::from(&strided).conj()]).unwrap();
    assert_eq!(read(&fresh), turned);
    let mut y = [fresh];
    run_into(&AddOne, &mut engine, [&compact], &mut y).unwrap();
    assert_eq!(read(&y[0]), straight);
    run_into(&AddOne, &mut engine, [Input::from(&strided).conj()], &mut y).unwrap();
    assert_eq!(read(&y[0]), turned);
    let [y] = y;
    let donated = apply(&AddOne, &mut engine, [Input::from(y).conj()]).unwrap();
    assert_eq!(read(&donated), turned.map(|v| v.conj() + 1.0));
}

#[test]
fn load_takes_a_contiguous_operand_from_inside_its_storage_and_an_empty_one() {
    use num_complex::Complex64;
    use tenferro_core::op::{run_into, Input};
    let c = Complex64::new;
    let data = [c(1.0, 1.0), c(2.0, 2.0), c(3.0, 3.0), c(4.0, 4.0)];
    let matrix = Tensor::new([2, 2], &data).unwrap();
    let column = matrix.slice(1, 1..2, 1).unwrap();
    assert!(column.layout().is_contiguous() && !column.layout().is_compact());
    let straight = [data[2], data[3]].map(|v| v + 1.0);
    let conjugated = [data[2], data[3]].map(|v| v.conj() + 1.0);
    let read = |t: &Tensor| {
        let t = t.map().unwrap();
        t.host::<Complex64>().unwrap().data().to_vec()
    };

    let mut engine = Engine::new(Host);
    let empty = Tensor::new([0, 3], &[] as &[Complex64]).unwrap();
    for conj in [false, true] {
        let input = || match conj {
            true => Input::from(&empty).conj(),
            false => Input::from(&empty),
        };
        let y = apply(&AddOne, &mut engine, [input()]).unwrap();
        assert_eq!((y.layout().dims(), read(&y)), (&[0, 3][..], vec![]));
    }
    // The kernel asked for no elements of scratch, so nothing is kept.
    assert_eq!(engine.cache_usage().scratch_bytes, 0);
    assert_eq!(engine.usage().scratch_bytes, 0);

    let mut y = [apply(&AddOne, &mut engine, [&column]).unwrap()];
    assert_eq!(read(&y[0]), straight);
    run_into(&AddOne, &mut engine, [Input::from(&column).conj()], &mut y).unwrap();
    assert_eq!(read(&y[0]), conjugated);
    run_into(&AddOne, &mut engine, [&column], &mut y).unwrap();
    assert_eq!(read(&y[0]), straight);
    let fresh = apply(&AddOne, &mut engine, [Input::from(&column).conj()]).unwrap();
    assert_eq!(read(&fresh), conjugated);
    // Elements of another type are refused before anything is written.
    let real = Tensor::new([2, 1], &[1.0, 2.0]).unwrap();
    assert!(run_into(&AddOne, &mut engine, [&real], &mut y).is_err());
    assert_eq!(read(&y[0]), straight);
}

#[test]
fn a_view_is_an_operand_of_a_nested_call() {
    fn takes(view: View<'_>) -> Result<Tensor, Error> {
        apply(&Scale::by(3), &mut Engine::new(Host), [view])
    }
    assert_eq!(value(&takes(scalar(2.0).view()).unwrap()), 6.0);
}

/// Exercises `Workspace::byte_scratch_at_least` and `Workspace::byte_scratch`.
#[derive(Debug)]
struct ScratchProbe {
    min_len: usize,
    exact: bool,
    seen_len: AtomicUsize,
}

impl ScratchProbe {
    fn at_least(min_len: usize) -> Self {
        Self {
            min_len,
            exact: false,
            seen_len: AtomicUsize::new(usize::MAX),
        }
    }

    fn exact(len: usize) -> Self {
        Self {
            min_len: len,
            exact: true,
            seen_len: AtomicUsize::new(usize::MAX),
        }
    }
}

impl Op for ScratchProbe {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let (_, mut work) = e.device_and_workspace::<Host>().ok_or(Error::Unsupported)?;
        let bytes = if self.exact {
            work.byte_scratch(self.min_len)?
        } else {
            work.byte_scratch_at_least(self.min_len)?
        };
        self.seen_len.store(bytes.len(), Ordering::Relaxed);
        y[0].acquire_fresh::<f64>()?.fill(read(&x[0])?)
    }
}

#[test]
fn byte_scratch_at_least_exposes_kept_buffer_grows_on_demand_and_tracks_usage() {
    use tenferro_core::tensor::TensorError;
    let mut engine = Engine::new(Host);
    let one = scalar(1.0);

    // Cold engine with min_len = 0 allocates nothing and keeps usage at 0.
    let probe = ScratchProbe::at_least(0);
    apply(&probe, &mut engine, [&one]).unwrap();
    assert_eq!(probe.seen_len.load(Ordering::Relaxed), 0);
    assert_eq!(engine.usage().scratch_bytes, 0);
    assert_eq!(engine.cache_usage().scratch_bytes, 0);

    // Growing to 10 bytes rounds up to one 64-byte line and updates usage.
    let probe = ScratchProbe::at_least(10);
    apply(&probe, &mut engine, [&one]).unwrap();
    assert_eq!(probe.seen_len.load(Ordering::Relaxed), 64);
    assert_eq!(engine.usage().scratch_bytes, 64);
    assert_eq!(engine.cache_usage().scratch_bytes, 64);

    // A follow-up with min_len = 0 exposes all 64 kept bytes.
    let probe = ScratchProbe::at_least(0);
    apply(&probe, &mut engine, [&one]).unwrap();
    assert_eq!(probe.seen_len.load(Ordering::Relaxed), 64);
    assert_eq!(engine.usage().scratch_bytes, 64);

    // Growing further to 100 bytes rounds up to 128 bytes.
    let probe = ScratchProbe::at_least(100);
    apply(&probe, &mut engine, [&one]).unwrap();
    assert_eq!(probe.seen_len.load(Ordering::Relaxed), 128);
    assert_eq!(engine.usage().scratch_bytes, 128);
    assert_eq!(engine.cache_usage().scratch_bytes, 128);

    // Overflowing request fails cleanly and preserves the kept buffer.
    let huge = ScratchProbe::at_least(usize::MAX);
    assert!(matches!(
        apply(&huge, &mut engine, [&one]),
        Err(Error::Tensor(TensorError::HostAllocation))
    ));
    let probe = ScratchProbe::at_least(0);
    apply(&probe, &mut engine, [&one]).unwrap();
    assert_eq!(probe.seen_len.load(Ordering::Relaxed), 128);
    assert_eq!(engine.usage().scratch_bytes, 128);

    // An earlier exact request smaller than one line still has its usage
    // raised to the full lent slice when `byte_scratch_at_least` borrows it.
    let mut small = Engine::new(Host);
    let exact = ScratchProbe::exact(8);
    apply(&exact, &mut small, [&one]).unwrap();
    assert_eq!(small.usage().scratch_bytes, 8);
    assert_eq!(small.cache_usage().scratch_bytes, 64);
    let probe = ScratchProbe::at_least(0);
    apply(&probe, &mut small, [&one]).unwrap();
    assert_eq!(probe.seen_len.load(Ordering::Relaxed), 64);
    assert_eq!(small.usage().scratch_bytes, 64);
}

struct HostExecPanics;
impl Device for HostExecPanics {
    fn with_host_exec(&mut self, _: &mut dyn FnMut(strided_basic::Exec<'_>)) -> Result<(), Error> {
        panic!("host exec panic");
    }
}

/// A contraction-shaped op whose fresh 1 MiB output has reduction depth 65,
/// which is enough to ask the engine for the first-touch pass.
#[derive(Debug)]
struct DeepContraction;

impl Op for DeepContraction {
    fn infer(&self, _: &mut Shapes, _: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(Meta::new(DType::F64, Dims::new(&[131_072])));
        Ok(())
    }

    fn first_touch_depth(&self, _: &[Meta]) -> Option<usize> {
        Some(65)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, _, y) = call.open(self)?;
        y[0].acquire_fresh::<f64>()?.fill(0.0)
    }
}

#[test]
fn a_panic_in_with_host_exec_breaks_the_engine() {
    let mut engine = Engine::new(HostExecPanics).with_host_pool(HostPool::new(0));
    let x = scalar(1.0);
    let result = apply(&DeepContraction, &mut engine, [&x]);
    assert!(matches!(result, Err(Error::EngineBroken(cause)) if cause == "host exec panic"));
    assert!(matches!(
        apply(&DeepContraction, &mut engine, [&x]),
        Err(Error::EngineBroken(_))
    ));
}

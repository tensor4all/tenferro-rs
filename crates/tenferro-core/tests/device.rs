//! Device storage, domains, tokens, leases and recovery on a test device whose
//! work stays queued until it is drained (S2–S5, K2, K3b, E1–E5a).

mod queue_device;

use std::{
    cell::RefCell,
    rc::Rc,
    sync::{Arc, Mutex},
};

use num_complex::Complex64;
use tenferro_core::{
    engine::{Device, Engine, EngineTarget, Execution, Lease, Placement},
    layout::Layout,
    op::{
        apply, run_into, run_into_with_modes, Alias, AliasKind, Call, Combine, Error, Input, Meta,
        Metas, Op, Operand, Shapes, Support, NO_INPUTS,
    },
    storage::{AllocationId, Domain},
    target::{Coeff, SubmissionToken, Target, TargetMeta, TargetMode},
    tensor::{DType, Tensor, TensorError},
};

use queue_device::*;

struct Host;
impl Device for Host {}

/// `y = -x` as one queued job. The output may take over the operand.
#[derive(Debug)]
struct Negate;

impl Op for Negate {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [x] = x else { return Err(Error::Shape) };
        y.push(x.clone());
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        if y.iter().all(TargetMeta::is_compact_overwrite) {
            Support::Native
        } else {
            Support::WithTemporary
        }
    }

    fn aliases(&self) -> &[Alias] {
        &[Alias {
            input: 0,
            output: 0,
            kind: AliasKind::SameLayout,
        }]
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let source = match x[0] {
            Operand::Read { view, .. } => (
                view.device::<Memory>().ok_or(Error::Unsupported)?.clone(),
                offsets(view.layout()),
            ),
            Operand::InTarget { output, .. } => (
                y[output].device::<Memory>().unwrap().clone(),
                offsets(y[output].layout()),
            ),
        };
        let queue = e.device::<Gpu>().ok_or(Error::Unsupported)?.queue.clone();
        let token = e.submission_token(&mut y[0])?;
        enqueue(&queue, source, &y[0], |x, _| -x);
        // SAFETY: the job writes every logical element.
        unsafe { y[0].finish_enqueued(token) }
    }
}

#[test]
fn a_device_op_runs_after_submission_and_reuses_a_consumed_operand() {
    let mut gpu = gpu(true);
    assert_eq!(gpu.engine.target().placement(), Placement::Device);
    let x = Memory::new(gpu.domain, &[1.0, 2.0]);
    let y = apply(&Negate, &mut gpu.engine, [&x.tensor(compact(&[2]))]).unwrap();
    // The queued work keeps its source alive although the tensor is gone.
    gpu.queue.drain();
    assert_eq!(cells(&y), [-1.0, -2.0]);
    assert!(matches!(y.map(), Err(TensorError::NotHost)));

    let allocation = y.device::<Memory>().unwrap().allocation.clone();
    let z = apply(&Negate, &mut gpu.engine, [y]).unwrap();
    gpu.queue.drain();
    assert_eq!(z.device::<Memory>().unwrap().allocation, allocation);
    assert_eq!(cells(&z), [1.0, 2.0]);

    // A shared operand is not reused.
    let alias = z.cast::<f64, tenferro_core::tensor::Dyn>().unwrap();
    let w = apply(&Negate, &mut gpu.engine, [z]).unwrap();
    gpu.queue.drain();
    assert_eq!(
        (cells(&w), cells(&alias)),
        (vec![-1.0, -2.0], vec![1.0, 2.0])
    );
}

#[test]
fn padded_and_combined_device_destinations_are_staged_once() {
    let mut gpu = gpu(true);
    let x = Memory::new(gpu.domain, &[1.0, 2.0]);
    let out = Memory::new(gpu.domain, &[10.0, 99.0, 20.0]);
    let mut y = [out.tensor(Layout::new(&[2], &[2], 0).unwrap())];
    let mode = TargetMode::Combine {
        alpha: Coeff::real(3.0),
        beta: Coeff::real(1.0),
    };
    let x = x.tensor(compact(&[2]));
    run_into_with_modes(&Negate, &mut gpu.engine, [&x], &mut y, &[mode]).unwrap();
    gpu.queue.drain();
    assert_eq!(out.values(), [7.0, 99.0, 14.0]);
    assert_eq!(gpu.engine.usage().staged, 2);

    // Without a combine kernel the call is refused before anything runs.
    let mut plain = self::gpu(false);
    let x = Memory::new(plain.domain, &[1.0, 2.0]).tensor(compact(&[2]));
    let out = Memory::new(plain.domain, &[10.0, 99.0, 20.0]);
    let mut y = [out.tensor(Layout::new(&[2], &[2], 0).unwrap())];
    let result = run_into(&Negate, &mut plain.engine, [&x], &mut y);
    assert!(matches!(result, Err(Error::Unsupported)));
    assert!(plain.queue.0.borrow().is_empty());
}

#[test]
fn placement_and_domain_are_checked_for_operands_and_destinations() {
    let (mut one, two) = (gpu(true), gpu(true));
    let mut host = Engine::new(Host);
    let on_host = || Tensor::new([1], &[1.0]).unwrap().into_dyn();
    let here = Memory::new(one.domain, &[1.0]);
    let there = Memory::new(two.domain, &[2.0]);
    let (local, foreign) = (here.tensor(compact(&[1])), there.tensor(compact(&[1])));

    let refused = |result: Result<Tensor, Error>| result.map(|_| ()).unwrap_err();
    assert!(matches!(
        refused(apply(&Negate, &mut one.engine, [&on_host()])),
        Error::Placement
    ));
    assert!(matches!(
        refused(apply(&Negate, &mut host, [&local])),
        Error::Placement
    ));
    assert!(matches!(
        refused(apply(&Negate, &mut one.engine, [&foreign])),
        Error::Domain
    ));
    for (destination, domain_error) in [(on_host(), false), (foreign, true)] {
        let mut y = [destination];
        let error = run_into(&Negate, &mut one.engine, [&local], &mut y).unwrap_err();
        assert_eq!(matches!(error, Error::Domain), domain_error);
        assert_eq!(matches!(error, Error::Placement), !domain_error);
    }
    assert!(one.queue.0.borrow().is_empty());
    assert_eq!(there.values(), [2.0]);
}

#[test]
fn device_destinations_must_be_exclusive_writable_disjoint_and_not_quarantined() {
    let mut gpu = gpu(true);
    let x = Memory::new(gpu.domain, &[1.0]).tensor(compact(&[1]));
    let mut refused =
        |x: &Tensor, y: Tensor| run_into(&Negate, &mut gpu.engine, [x], &mut [y]).unwrap_err();
    let domain = x.device::<Memory>().unwrap().domain;

    let mut import = Memory::new(domain, &[5.0]);
    import.writable = false;
    assert!(matches!(
        refused(&x, import.tensor(compact(&[1]))),
        Error::Tensor(TensorError::ReadOnly)
    ));

    let shared = Memory::new(domain, &[5.0]).tensor(compact(&[1]));
    let _alias = shared.cast::<f64, tenferro_core::tensor::Dyn>().unwrap();
    assert!(matches!(
        refused(&x, shared),
        Error::Tensor(TensorError::SharedStorage)
    ));

    // Two descriptors of one allocation: overlapping, then disjoint.
    let whole = Memory::new(domain, &[5.0, 6.0, 7.0]);
    assert!(matches!(
        refused(
            &whole.part(0, 2).tensor(compact(&[2])),
            whole.part(1, 2).tensor(compact(&[2]))
        ),
        Error::Tensor(TensorError::SharedStorage)
    ));
    let mut y = [whole.part(1, 1).tensor(compact(&[1]))];
    let first = whole.part(0, 1).tensor(compact(&[1]));
    run_into(&Negate, &mut gpu.engine, [&first], &mut y).unwrap();
    gpu.queue.drain();
    assert_eq!(whole.values(), [5.0, -5.0, 7.0]);

    let lost = Memory::new(domain, &[5.0]);
    *lost.lost.lock().unwrap() = Some("stream error".into());
    let quarantined = lost.tensor(compact(&[1]));
    for result in [
        apply(&Negate, &mut gpu.engine, [&quarantined]).map(|_| ()),
        run_into(&Negate, &mut gpu.engine, [&x], &mut [quarantined]),
    ] {
        assert!(matches!(result, Err(Error::Quarantined(cause)) if cause == "stream error"));
    }
    // Proven completion ends the quarantine.
    *lost.lost.lock().unwrap() = None;
    apply(&Negate, &mut gpu.engine, [&lost.tensor(compact(&[1]))]).unwrap();
}

#[test]
fn a_live_descriptor_outside_the_call_prevents_writes_and_donation() {
    let mut gpu = gpu(true);
    let x = Memory::new(gpu.domain, &[1.0, 2.0]).tensor(compact(&[2]));

    // Each alias is the only one in its round, so it alone is the reason for
    // the refusals. All but the clone leave the handle count of `y` at one.
    type MakeAlias = fn(&Memory, &Tensor) -> Tensor;
    let aliases: [(&str, MakeAlias); 4] = [
        ("overlapping descriptor", |memory, _| {
            memory.part(1, 2).tensor(compact(&[2]))
        }),
        ("read-only descriptor", |memory, _| {
            let mut read_only = memory.part(1, 2);
            read_only.writable = false;
            read_only.tensor(compact(&[2]))
        }),
        ("layout shorter than its memory", |memory, _| {
            memory.tensor(compact(&[0]))
        }),
        ("clone of the handle", |_, y| y.cast().unwrap()),
    ];
    for (name, make_alias) in aliases {
        let memory = Memory::new(gpu.domain, &[5.0, 6.0, 7.0]);
        let mut y = [memory.part(0, 2).tensor(compact(&[2]))];
        let alias = make_alias(&memory, &y[0]);
        let error = run_into(&Negate, &mut gpu.engine, [&x], &mut y).unwrap_err();
        let shared = matches!(error, Error::Tensor(TensorError::SharedStorage));
        assert!(shared, "{name}: {error}");
        assert!(gpu.queue.0.borrow().is_empty(), "{name}");

        // A consumed operand is read, and the result gets storage of its own.
        let [consumed] = y;
        let result = apply(&Negate, &mut gpu.engine, [consumed]).unwrap();
        gpu.queue.drain();
        assert_eq!(cells(&result), [-5.0, -6.0], "{name}");
        assert_eq!(memory.values(), [5.0, 6.0, 7.0], "{name}");

        // Once the alias is gone, both the write and the donation happen.
        drop(alias);
        let mut y = [memory.part(0, 2).tensor(compact(&[2]))];
        run_into(&Negate, &mut gpu.engine, [&x], &mut y).unwrap();
        gpu.queue.drain();
        assert_eq!(memory.values(), [-1.0, -2.0, 7.0], "{name}");
        let [consumed] = y;
        apply(&Negate, &mut gpu.engine, [consumed]).unwrap();
        gpu.queue.drain();
        assert_eq!(memory.values(), [1.0, 2.0, 7.0], "{name}");
    }

    let memory = Memory::new(gpu.domain, &[5.0, 6.0, 7.0]);
    let mut y = [memory.part(0, 2).tensor(compact(&[2]))];

    // Descriptors of other bytes, of no bytes, and refused ones do not count.
    let _apart = memory.part(2, 1).tensor(compact(&[1]));
    let _empty = memory.part(1, 0).tensor(compact(&[0]));
    // SAFETY: the import is refused.
    let refused = unsafe {
        let layout = compact(&[4]);
        Tensor::from_device(layout, DType::F64, Box::new(memory.clone()))
    };
    assert!(matches!(refused, Err((TensorError::Length, _))));
    run_into(&Negate, &mut gpu.engine, [&x], &mut y).unwrap();
    gpu.queue.drain();
    assert_eq!(memory.values(), [-1.0, -2.0, 7.0]);

    // Without another descriptor the consumed operand gives its storage.
    let [y] = y;
    let result = apply(&Negate, &mut gpu.engine, [y]).unwrap();
    gpu.queue.drain();
    assert_eq!(
        result.device::<Memory>().unwrap().allocation,
        memory.allocation
    );
    assert_eq!(memory.values(), [1.0, 2.0, 7.0]);
}

#[test]
fn imports_are_checked_for_size_and_alignment_and_a_refusal_returns_the_memory() {
    let domain = Domain::new();
    let import = |alignment, first, dtype, layout| {
        let mut memory = Memory::new(domain, &[1.0, 2.0, 3.0, 4.0]);
        (memory.alignment, memory.first) = (alignment, first);
        let allocation = memory.allocation.clone();
        // SAFETY: every bit pattern of the cells is a valid `f64` or `C64`.
        match unsafe { Tensor::from_device(layout, dtype, Box::new(memory)) } {
            Ok(_) => None,
            Err((error, memory)) => {
                assert_eq!(memory.allocation(), allocation);
                Some(error)
            }
        }
    };
    let compact = |n| Layout::compact(&[n]).unwrap();
    // Eight bytes are enough for `f64` but not for `C64`.
    assert!(import(8, 0, DType::F64, compact(4)).is_none());
    assert!(import(16, 0, DType::C64, compact(2)).is_none());
    for alignment in [0, 8, 24] {
        let refused = import(alignment, 0, DType::C64, compact(2));
        assert!(matches!(refused, Some(TensorError::Alignment)));
    }
    // An empty tensor has no element to align.
    assert!(import(1, 0, DType::C64, compact(0)).is_none());
    let too_long = import(16, 1, DType::F64, compact(4));
    assert!(matches!(too_long, Some(TensorError::Length)));
    let external = DType::External(tenferro_core::tensor::ExternalType::of::<u8>());
    let external = import(16, 0, external, compact(1));
    assert!(matches!(external, Some(TensorError::DType)));
}

#[test]
fn an_engine_refuses_allocations_that_break_the_write_contract() {
    thread_local!(static IN_USE: AllocationId = AllocationId::new());
    let mut gpu = gpu(true);
    let mut used = Memory::new(gpu.domain, &[0.0, 0.0]);
    used.allocation = IN_USE.with(AllocationId::clone);
    let _used = used.tensor(compact(&[2]));
    let x = Memory::new(gpu.domain, &[1.0, 2.0]).tensor(compact(&[2]));
    let defects: [(Defect, &str); 6] = [
        (
            // Memory of an allocation that a tensor still uses.
            |m| m.allocation = IN_USE.with(AllocationId::clone),
            "destination storage is shared",
        ),
        (
            |m| m.alignment = 4,
            "device memory is not aligned for the dtype",
        ),
        (|m| m.writable = false, "destination storage is read-only"),
        (|m| m.first = 1, "backing length does not match shape"),
        (
            |m| m.domain = Domain::new(),
            "device operand belongs to another domain",
        ),
        (
            |m| *m.lost.lock().unwrap() = Some("reused too early".into()),
            "device storage is quarantined: reused too early",
        ),
    ];
    for (defect, message) in defects {
        gpu.defect.set(Some(defect));
        let error = apply(&Negate, &mut gpu.engine, [&x]).unwrap_err();
        assert_eq!(error.to_string(), message);
        // Nothing was submitted, and the engine is still usable.
        assert!(gpu.queue.0.borrow().is_empty());
    }
    gpu.defect.set(None);
    let y = apply(&Negate, &mut gpu.engine, [&x]).unwrap();
    gpu.queue.drain();
    assert_eq!(cells(&y), [-1.0, -2.0]);
}

/// Two outputs that try to finish with each other's and with stale tokens.
#[derive(Debug)]
struct TokenProbe;

static KEPT: Mutex<Option<SubmissionToken>> = Mutex::new(None);

impl Op for TokenProbe {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        y.push(x[0].clone());
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, _, y) = call.open(self)?;
        let [first, second] = y else {
            return Err(Error::Shape);
        };
        // SAFETY (all calls): the destinations are initialised already.
        let finish =
            |y: &mut Target<'_>, token| matches!(unsafe { y.finish_enqueued(token) }, Ok(()));
        if let Some(earlier) = KEPT.lock().unwrap().take() {
            let _current = e.submission_token(first)?;
            assert!(!finish(first, earlier), "token of an earlier call");
        }
        let (a, b) = (e.submission_token(first)?, e.submission_token(second)?);
        assert!(!finish(second, a), "token of the other target");
        assert!(!finish(first, b), "token of the other target");
        let stale = e.submission_token(first)?;
        let current = e.submission_token(first)?;
        assert!(!finish(first, stale), "token of an earlier acquisition");
        // A failed attempt ends the acquisition too.
        assert!(!finish(first, current), "acquisition already ended");
        let (a, b) = (e.submission_token(first)?, e.submission_token(second)?);
        assert!(finish(first, a) && finish(second, b));
        *KEPT.lock().unwrap() = Some(e.submission_token(second)?);
        let last = e.submission_token(second)?;
        assert!(finish(second, last));
        Ok(())
    }
}

#[test]
fn submission_tokens_bind_target_acquisition_and_call() {
    let mut gpu = gpu(true);
    let new = || Memory::new(gpu.domain, &[1.0]).tensor(compact(&[1]));
    let (x, mut y) = (new(), [new(), new()]);
    for _ in 0..2 {
        run_into(&TokenProbe, &mut gpu.engine, [&x], &mut y).unwrap();
    }
    // A host target has no submissions.
    let mut host = Engine::new(Host);
    let x = Tensor::new([1], &[1.0]).unwrap();
    let result = apply_two(&TokenProbe, &mut host, &x);
    *KEPT.lock().unwrap() = None;
    assert!(matches!(result, Err(Error::Placement)));
}

/// Keeps the first token of one engine and offers it to the next engine, whose
/// target it then leaves as the refusal left it.
#[derive(Debug, Default)]
struct ForeignToken(Mutex<Option<SubmissionToken>>);

impl Op for ForeignToken {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, _, y) = call.open(self)?;
        let first = e.submission_token(&mut y[0])?;
        let mut kept = self.0.lock().unwrap();
        if let Some(foreign) = kept.take() {
            // SAFETY: the destination is initialised already.
            let result = unsafe { y[0].finish_enqueued(foreign) };
            assert!(matches!(result, Err(Error::Token)), "{result:?}");
            return Ok(());
        }
        *kept = Some(first);
        let own = e.submission_token(&mut y[0])?;
        // SAFETY: the destination is initialised already.
        unsafe { y[0].finish_enqueued(own) }
    }
}

#[test]
fn a_submission_token_does_not_finish_a_target_of_another_engine_of_the_domain() {
    let domain = Domain::new();
    let (mut a, mut b) = (gpu_in(domain, true), gpu_in(domain, true));
    let new = || Memory::new(domain, &[1.0]).tensor(compact(&[1]));
    let (x, op) = (new(), ForeignToken::default());
    let run = |gpu: &mut Fixture| run_into(&op, &mut gpu.engine, [&x], &mut [new()]);
    run(&mut a).unwrap();
    // Both tokens are the first of their engine. The refused one leaves the
    // target of `b` unfinished.
    let result = run(&mut b);
    assert!(matches!(result, Err(Error::Unwritten)), "{result:?}");
    // A token of its own still finishes a target of `b`.
    run(&mut b).unwrap();
}

fn apply_two(op: &impl Op, e: &mut Engine, x: &Tensor) -> Result<Vec<Tensor>, Error> {
    tenferro_core::op::apply_outputs(op, e, [x])
}

/// Loses track of its device work.
#[derive(Debug)]
struct Lose(&'static str);

impl Op for Lose {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, _, y) = call.open(self)?;
        let _ = e
            .completion_unproven("a later cause is not reported")
            .to_string();
        let _ = e.completion_unproven(self.0);
        // A broken engine issues no more tokens; the error may be ignored.
        assert!(matches!(
            e.submission_token(&mut y[0]),
            Err(Error::EngineBroken(_))
        ));
        Ok(())
    }
}

#[test]
fn unproven_completion_breaks_the_engine_until_the_device_recovers() {
    let mut gpu = gpu(true);
    let x = Memory::new(gpu.domain, &[1.0]).tensor(compact(&[1]));
    let first = "a later cause is not reported";
    let broken =
        |result: Result<Tensor, Error>| matches!(result, Err(Error::EngineBroken(c)) if c == first);
    assert!(broken(apply(&Lose("event query"), &mut gpu.engine, [&x])));
    assert!(broken(apply(&Negate, &mut gpu.engine, [&x])));

    *gpu.recovery.borrow_mut() = Err("context is gone".into());
    let Err(Error::RecoveryFailed { cause, reason }) = gpu.engine.recover() else {
        panic!("the device refused to recover");
    };
    assert_eq!((&*cause, &*reason), (first, "context is gone"));
    assert!(broken(apply(&Negate, &mut gpu.engine, [&x])));

    *gpu.recovery.borrow_mut() = Ok(());
    gpu.engine.recover().unwrap();
    let y = apply(&Negate, &mut gpu.engine, [&x]).unwrap();
    gpu.queue.drain();
    assert_eq!(cells(&y), [-1.0]);
}

#[derive(Debug, Clone, PartialEq)]
enum Event {
    Completed(usize),
    Destroyed(usize),
}

/// A vendor plan with one mutable work area.
struct VendorPlan {
    id: usize,
    work_area: Vec<f64>,
    trace: Rc<RefCell<Vec<Event>>>,
    queue: Queue,
}

impl Drop for VendorPlan {
    fn drop(&mut self) {
        // The destructor needs the runtime: nobody may hold its queue now.
        assert!(self.queue.0.try_borrow_mut().is_ok());
        self.trace.borrow_mut().push(Event::Destroyed(self.id));
    }
}

// SAFETY: this test runs on one thread; a vendor plan is `Send` in earnest.
unsafe impl Send for VendorPlan {}

/// Holds a leased plan until the queued work that uses it completes.
#[derive(Debug)]
struct Planned {
    trace: *const RefCell<Vec<Event>>,
}

// SAFETY: this test runs on one thread.
unsafe impl Send for Planned {}
// SAFETY: this test runs on one thread.
unsafe impl Sync for Planned {}

impl Planned {
    fn lease(&self, e: &mut Execution<'_>, n: usize) -> Result<Lease<VendorPlan>, Error> {
        // SAFETY: the test keeps its `Rc` alive.
        let trace = unsafe {
            Rc::increment_strong_count(self.trace);
            Rc::from_raw(self.trace)
        };
        let queue = e.device::<Gpu>().ok_or(Error::Unsupported)?.queue.clone();
        let id = 10 * n
            + e.device::<Gpu>()
                .map_or(0, |gpu| gpu.queue.0.borrow().len());
        e.lease(n, || {
            Ok(VendorPlan {
                id,
                work_area: vec![0.0; n],
                trace,
                queue,
            })
        })
    }
}

impl Op for Planned {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let Operand::Read { view, .. } = x[0] else {
            return Err(Error::Shape);
        };
        let places = offsets(view.layout());
        let mut lease = self.lease(&mut e, places.len())?;
        let queue = lease.queue.clone();
        let token = e.submission_token(&mut y[0])?;
        let source = view.device::<Memory>().ok_or(Error::Unsupported)?.clone();
        enqueue(&queue, (source, places), &y[0], |x, _| x);
        queue.push(move || {
            lease.work_area[0] += 1.0;
            let done = Event::Completed(lease.id);
            lease.trace.borrow_mut().push(done);
        });
        // SAFETY: the first job writes every logical element.
        unsafe { y[0].finish_enqueued(token) }
    }
}

#[test]
fn leased_plans_are_exclusive_and_outlive_eviction_and_the_engine() {
    let trace = Rc::new(RefCell::new(Vec::new()));
    let op = Planned {
        trace: Rc::as_ptr(&trace),
    };
    let Fixture {
        engine,
        domain,
        queue,
        ..
    } = gpu(true);
    let mut engine = engine.with_lease_limit(1);
    let x = |n: usize| Memory::new(domain, &vec![1.0; n]).tensor(compact(&[n]));
    let take = || std::mem::take(&mut *trace.borrow_mut());

    // The plan returns with the completed work and is used again.
    for _ in 0..2 {
        apply(&op, &mut engine, [&x(1)]).unwrap();
        queue.drain();
    }
    assert_eq!(take(), [Event::Completed(10), Event::Completed(10)]);
    let stats = engine.lease_stats();
    assert_eq!((stats.hits, stats.misses, stats.cached), (1, 1, 1));

    // Its work area is busy while work is queued: the second call makes
    // another plan, which evicts the first from the table of one.
    apply(&op, &mut engine, [&x(1)]).unwrap();
    apply(&op, &mut engine, [&x(1)]).unwrap();
    assert_eq!(engine.lease_stats().evictions, 1);
    // A plan of another length evicts the second. Both are still in use.
    apply(&op, &mut engine, [&x(2)]).unwrap();
    assert_eq!(engine.lease_stats().evictions, 2);
    assert_eq!(engine.lease_stats().cached, 1);
    assert!(take().is_empty());

    // Every plan completes before it is destroyed, without its engine and
    // outside the borrow of the queue.
    drop(engine);
    assert!(take().is_empty());
    queue.drain();
    assert_eq!(
        take(),
        [
            Event::Completed(10),
            Event::Destroyed(10),
            Event::Completed(12),
            Event::Destroyed(12),
            Event::Completed(24),
            Event::Destroyed(24),
        ]
    );
}

/// `y = x` through a packed copy, with a plan that the device makes.
#[derive(Debug)]
struct Packed;

impl Op for Packed {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let Operand::Read { view, .. } = x[0] else {
            return Err(Error::Shape);
        };
        assert!(e.device_mut::<Host>().is_none());
        assert!(e.device_and_plans::<Host>().is_none());
        let places = offsets(view.layout());
        let count = places.len();

        // A plan is made with the device and found again without it.
        let (gpu, mut plans) = e.device_and_plans::<Gpu>().ok_or(Error::Unsupported)?;
        gpu.launches += 1;
        let lease = plans.lease(count, || {
            gpu.launches += 100;
            Ok(vec![0.0; count])
        })?;
        let table = plans.plan(count, || Ok(Arc::new(count)))?;
        assert_eq!((lease.len(), *table), (count, count));

        let scratch = e.device_scratch(8 * count)?;
        assert_eq!(scratch.byte_len(), 8 * count);
        let packed = scratch.device::<Memory>().unwrap().clone();
        assert!(packed
            .cells
            .lock()
            .unwrap()
            .iter()
            .all(|cell| cell.is_nan()));
        let token = e.submission_token(&mut y[0])?;
        let queue = e.device_mut::<Gpu>().unwrap().queue.clone();
        let source = view.device::<Memory>().unwrap().clone();
        let staged = packed.clone();
        queue.push(move || {
            let from = source.cells.lock().unwrap().clone();
            let mut to = staged.cells.lock().unwrap();
            for (index, place) in places.into_iter().enumerate() {
                to[index] = from[source.first + place];
            }
        });
        enqueue(&queue, (packed, (0..count).collect()), &y[0], |x, _| x);
        // The scratch goes before the work runs; the stream keeps its memory.
        drop(scratch);
        // SAFETY: the last job writes every logical element.
        unsafe { y[0].finish_enqueued(token) }
    }
}

/// Reports how often [`Packed`] used the device.
#[derive(Debug)]
struct Launches(Mutex<usize>);

impl Op for Launches {
    fn infer(&self, _: &mut Shapes, _: &[Meta], _: &mut Metas) -> Result<(), Error> {
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (e, ..) = call.open(self)?;
        *self.0.lock().unwrap() = e.device::<Gpu>().unwrap().launches;
        Ok(())
    }
}

#[test]
fn a_kernel_gets_the_device_its_plans_and_device_scratch() {
    let mut gpu = gpu(true);
    let memory = Memory::new(gpu.domain, &[1.0, 2.0, 3.0, 4.0]);
    let x = memory.tensor(Layout::new(&[2], &[-2], 3).unwrap());
    for _ in 0..2 {
        let y = apply(&Packed, &mut gpu.engine, [&x]).unwrap();
        gpu.queue.drain();
        assert_eq!(cells(&y), [4.0, 2.0]);
    }
    let launches = Launches(Mutex::new(0));
    tenferro_core::op::apply_outputs(&launches, &mut gpu.engine, [&x]).unwrap();
    assert_eq!(*launches.0.lock().unwrap(), 102);
    assert_eq!(gpu.engine.lease_stats().misses, 1);
    assert_eq!(gpu.engine.usage().scratch_bytes, 16);
}

/// Asks for scratch and reports the answer.
#[derive(Debug)]
struct AskScratch;

impl Op for AskScratch {
    fn infer(&self, _: &mut Shapes, _: &[Meta], _: &mut Metas) -> Result<(), Error> {
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, ..) = call.open(self)?;
        e.device_scratch(8).map(drop)
    }
}

#[test]
fn device_scratch_obeys_the_rules_of_an_allocation() {
    let ask =
        |e: &mut Engine| tenferro_core::op::apply_outputs(&AskScratch, e, NO_INPUTS).map(|_| ());
    assert!(matches!(ask(&mut Engine::new(Host)), Err(Error::Placement)));
    let mut gpu = gpu(true);
    gpu.defect.set(Some(|m| m.writable = false));
    assert!(matches!(
        ask(&mut gpu.engine),
        Err(Error::Tensor(TensorError::ReadOnly))
    ));
    gpu.defect.set(None);
    gpu.fault.set(Some(Fault::Refused));
    assert!(matches!(ask(&mut gpu.engine), Err(Error::Device(_))));
    ask(&mut gpu.engine).unwrap();
}

#[test]
fn a_device_combines_a_conjugated_operand_and_complex_coefficients() {
    let mut gpu = gpu(true);
    let c = Complex64::new;
    let x = Tensor::new(
        [2, 2],
        &[c(1.0, 2.0), c(3.0, 4.0), c(5.0, 6.0), c(7.0, 8.0)],
    )
    .unwrap();
    let there = x.to_device(&mut gpu.engine).unwrap();
    let y = apply(&Combine, &mut gpu.engine, [Input::from(&there.t()).conj()]).unwrap();
    let y = y.to_host(&mut gpu.engine).unwrap();
    let expected = [c(1.0, -2.0), c(5.0, -6.0), c(3.0, -4.0), c(7.0, -8.0)];
    assert_eq!(
        y.map().unwrap().host::<Complex64>().unwrap().data(),
        expected
    );

    // The host and the device agree, also when old values are NaN and beta = 0.
    let (alpha, nan) = (Coeff::complex(0.5, -2.0), c(f64::NAN, 1.0));
    for (beta, old) in [
        (Coeff::complex(1.0, 3.0), c(2.0, -1.0)),
        (Coeff::real(0.0), nan),
    ] {
        let mode = [TargetMode::Combine { alpha, beta }];
        let old = Tensor::new([2, 2], &[old; 4]).unwrap().into_dyn();
        let mut on_device = [old.to_device(&mut gpu.engine).unwrap()];
        let mut on_host = [old];
        let input = || [Input::from(&x).conj()];
        run_into_with_modes(
            &Combine,
            &mut Engine::new(Host),
            input(),
            &mut on_host,
            &mode,
        )
        .unwrap();
        let input = [Input::from(&there).conj()];
        run_into_with_modes(&Combine, &mut gpu.engine, input, &mut on_device, &mode).unwrap();
        let on_device = on_device[0].to_host(&mut gpu.engine).unwrap();
        assert_eq!(
            on_device.map().unwrap().host::<Complex64>().unwrap().data(),
            on_host[0]
                .map()
                .unwrap()
                .host::<Complex64>()
                .unwrap()
                .data()
        );
    }

    // The conjugate of a real operand is the operand; the device is not asked.
    let real = Memory::new(gpu.domain, &[1.0, 2.0]).tensor(compact(&[2]));
    let y = apply(&Combine, &mut gpu.engine, [Input::from(&real).conj()]).unwrap();
    gpu.queue.drain();
    assert_eq!(cells(&y), [1.0, 2.0]);
}

#[test]
fn a_device_failure_outside_a_kernel_breaks_the_engine_only_if_work_may_be_left() {
    // The hooks of a staged call: two allocations never fail alike, so the
    // fault hits the first hook, and `Combine` has the combine as its first.
    let staged = |gpu: &mut Fixture, fault| {
        let x = Memory::new(gpu.domain, &[1.0]).tensor(compact(&[1]));
        let mut y = [Memory::new(gpu.domain, &[5.0]).tensor(compact(&[1]))];
        gpu.fault.set(fault);
        run_into(&Combine, &mut gpu.engine, [&x], &mut y)
    };
    let allocated = |gpu: &mut Fixture, fault| {
        let x = Memory::new(gpu.domain, &[1.0]).tensor(compact(&[1]));
        gpu.fault.set(fault);
        apply(&Negate, &mut gpu.engine, [&x]).map(drop)
    };
    type Run<'a> = &'a dyn Fn(&mut Fixture, Option<Fault>) -> Result<(), Error>;
    for run in [&staged as Run<'_>, &allocated] {
        let mut gpu = gpu(true);
        let refused = run(&mut gpu, Some(Fault::Refused));
        assert!(matches!(refused, Err(Error::Device(_))), "{refused:?}");
        run(&mut gpu, None).unwrap();
        for (fault, first) in [
            (Fault::Unproven, "event is lost"),
            (Fault::Panic, "bug in the device"),
        ] {
            let broken = run(&mut gpu, Some(fault));
            assert!(matches!(broken, Err(Error::EngineBroken(c)) if c == first));
            let later = run(&mut gpu, None);
            assert!(matches!(later, Err(Error::EngineBroken(c)) if c == first));
            gpu.engine.recover().unwrap();
            run(&mut gpu, None).unwrap();
        }
    }
}

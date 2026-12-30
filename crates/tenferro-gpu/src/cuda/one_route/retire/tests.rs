use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use super::{Import, Imported, Imports, Retirement, Retiring, Uses};

/// Counts its drops.
struct Counting(Arc<AtomicUsize>);

impl Drop for Counting {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

fn counter() -> (Arc<AtomicUsize>, impl Fn() -> Counting) {
    let drops = Arc::new(AtomicUsize::new(0));
    let of = Arc::clone(&drops);
    (drops, move || Counting(Arc::clone(&of)))
}

fn count(drops: &AtomicUsize) -> usize {
    drops.load(Ordering::Relaxed)
}

#[test]
fn a_finished_value_is_destroyed_only_when_the_engine_drains() {
    let (drops, value) = counter();
    let retirement = Retirement::<Counting>::new();
    // The lock stands for the one that the runtime holds while it drops.
    let runtime = Mutex::new(vec![
        Retiring::new(Box::new(value()), &retirement),
        Retiring::new(Box::new(value()), &retirement),
    ]);
    runtime.lock().unwrap().clear();
    assert_eq!(count(&drops), 0);
    retirement.drain();
    assert_eq!(count(&drops), 2);
}

#[test]
fn a_destructor_may_take_the_lock_of_the_runtime_and_retire_more() {
    struct Plan {
        runtime: Arc<Mutex<usize>>,
        next: Option<Retiring<Counting>>,
    }
    impl Drop for Plan {
        fn drop(&mut self) {
            *self.runtime.try_lock().expect("the runtime lock is free") += 1;
            drop(self.next.take());
        }
    }
    let (drops, value) = counter();
    let retirement = Retirement::new();
    let runtime = Arc::new(Mutex::new(0));
    let plan = Plan {
        runtime: Arc::clone(&runtime),
        next: Some(Retiring::new(Box::new(value()), &retirement)),
    };
    let held = Retiring::new(Box::new(plan), &retirement);
    {
        let _runtime = runtime.lock().unwrap();
        drop(held);
    }
    retirement.drain();
    assert_eq!((*runtime.lock().unwrap(), count(&drops)), (1, 1));
}

/// An allocation, which goes back to `retirement` when it is dropped. Tensors
/// share it, as views do.
struct Allocation {
    uses: Uses,
    bytes: usize,
    buffer: Option<Counting>,
    retirement: Arc<Retirement<Counting>>,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        let buffer = self.buffer.take().unwrap();
        self.retirement.release(buffer, self.bytes, &self.uses);
    }
}

struct Engine {
    drops: Arc<AtomicUsize>,
    retirement: Arc<Retirement<Counting>>,
}

impl Engine {
    fn new() -> Self {
        Self {
            drops: Arc::default(),
            retirement: Retirement::new(),
        }
    }

    fn unused(&self, bytes: usize) -> Arc<Allocation> {
        Arc::new(Allocation {
            uses: Uses::default(),
            bytes,
            buffer: Some(Counting(Arc::clone(&self.drops))),
            retirement: Arc::clone(&self.retirement),
        })
    }

    /// Submits work that reads `x` and writes new memory.
    fn write(&self, bytes: usize, x: &[&Arc<Allocation>]) -> Arc<Allocation> {
        x.iter().for_each(|x| self.retirement.read(&x.uses));
        let y = self.unused(bytes);
        self.retirement.wrote(&y.uses, bytes);
        y
    }

    fn cause(&self, x: &Allocation) -> Option<String> {
        self.retirement.quarantine(&x.uses)
    }

    fn released(&self) -> usize {
        count(&self.drops)
    }
}

#[test]
fn only_what_unproven_work_may_have_written_is_quarantined() {
    let engine = Engine::new();
    let (x, unrelated) = (engine.write(1, &[]), engine.write(2, &[]));
    engine.retirement.completed();
    let y = engine.write(4, &[&x]);
    let alias = Arc::clone(&y);
    let z = engine.write(8, &[&alias]);
    let unused = engine.unused(16);
    assert_eq!(engine.retirement.quarantined(), (0, 0));

    // Two causes, and nobody has dropped anything.
    assert_eq!(engine.retirement.lose("first".into()), "first");
    assert_eq!(engine.retirement.lose("second".into()), "first");
    assert_eq!(engine.retirement.lost().as_deref(), Some("first"));
    assert_eq!(engine.retirement.quarantined(), (2, 12));
    for refused in [&y, &alias, &z] {
        assert_eq!(engine.cause(refused).as_deref(), Some("first"));
    }
    for valid in [&x, &unrelated, &unused] {
        assert_eq!(engine.cause(valid), None);
    }

    // What the work does not reach is released. An operand is kept.
    drop((unrelated, unused));
    assert_eq!(
        (engine.released(), engine.retirement.quarantined()),
        (2, (2, 12))
    );
    drop(x);
    assert_eq!(
        (engine.released(), engine.retirement.quarantined()),
        (2, (3, 13))
    );
    // A quarantined allocation counts once, with an owner and without.
    drop(y);
    drop(alias);
    assert_eq!(
        (engine.released(), engine.retirement.quarantined()),
        (2, (3, 13))
    );

    // The wait of a recovery is not enough while the engine is broken.
    engine.retirement.completed();
    assert_eq!(engine.retirement.quarantined(), (3, 13));
    engine.retirement.prove();
    assert_eq!(
        (engine.released(), engine.retirement.quarantined()),
        (4, (0, 0))
    );
    assert_eq!((engine.cause(&z), engine.retirement.lost()), (None, None));
    drop(z);
    assert_eq!(engine.released(), 5);
}

#[test]
fn an_allocation_counts_from_its_first_unproven_write_until_a_proof() {
    let engine = Engine::new();
    let y = engine.write(4, &[]);
    engine.retirement.wrote(&y.uses, 4);
    // Released in the order of the stream, so it is gone before the loss.
    drop(engine.write(8, &[]));
    engine.retirement.wrote(&engine.unused(0).uses, 0);
    engine.retirement.lose("lost".into());
    assert_eq!(engine.retirement.quarantined(), (1, 4));
    engine.retirement.prove();

    engine.retirement.lose("lost again".into());
    assert_eq!(engine.retirement.quarantined(), (0, 0));
    assert_eq!(engine.cause(&y), None);
    engine.retirement.prove();
    engine.retirement.wrote(&y.uses, 4);
    engine.retirement.lose("a later write".into());
    assert_eq!(engine.retirement.quarantined(), (1, 4));
    assert!(engine.cause(&y).is_some());
    assert_eq!(engine.released(), 2);
}

#[test]
fn a_quarantine_that_nobody_proves_is_leaked() {
    let engine = Engine::new();
    let y = engine.write(8, &[]);
    engine.retirement.lose("event is lost".into());
    drop(y);
    drop(engine.retirement);
    assert_eq!(count(&engine.drops), 0);
}

#[test]
fn values_retired_after_the_engine_is_gone_are_still_destroyed() {
    let (drops, value) = counter();
    let retirement = Retirement::<Counting>::new();
    let held = Retiring::new(Box::new(value()), &retirement);
    drop(retirement);
    std::thread::spawn(move || drop(held)).join().unwrap();
    assert_eq!(count(&drops), 1);
}

/// An import into `allocation`, with its buffer.
fn import(allocation: &Arc<Imported>) -> (Uses, Import) {
    (
        Uses::of_import(allocation),
        Import::new(Arc::clone(allocation)),
    )
}

#[test]
fn an_imported_allocation_counts_once_while_any_import_of_it_lives() {
    let all = Arc::<Imports>::default();
    let [one, other] = [64, 100].map(|bytes| Imported::new(bytes, &all));
    assert_ne!(one.id(), other.id());
    assert_eq!(all.live(), (0, 0), "nobody holds an import");
    let (_, first) = import(&one);
    assert_eq!(all.live(), (1, 64));
    let (_, second) = import(&one);
    assert_eq!(all.live(), (1, 64));
    let (_, third) = import(&other);
    assert_eq!(all.live(), (2, 164));
    drop(first);
    assert_eq!(all.live(), (2, 164));
    drop(second);
    assert_eq!(all.live(), (1, 100));
    // The identity is still known when the next import arrives.
    let (_, again) = import(&one);
    assert_eq!(all.live(), (2, 164));
    std::thread::spawn(move || drop((again, third)))
        .join()
        .unwrap();
    let (_, _empty) = import(&Imported::new(0, &all));
    assert_eq!(all.live(), (0, 0));
}

#[test]
fn the_quarantine_counts_an_imported_allocation_once() {
    let all = Arc::<Imports>::default();
    let retirement = Retirement::<Import>::new();
    let [one, other] = [64, 100].map(|bytes| Imported::new(bytes, &all));
    // The spans are smaller than the allocation.
    let release = |(uses, buffer): (Uses, Import)| retirement.release(buffer, 8, &uses);
    for round in 0..2 {
        let read = [&one, &one, &other].map(import);
        read.iter().for_each(|(uses, _)| retirement.read(uses));
        let unread = import(&one);
        retirement.lose("lost".into());
        assert_eq!(retirement.quarantined(), (0, 0), "round {round}");
        let [a, b, c] = read;
        release(a);
        assert_eq!(retirement.quarantined(), (1, 64));
        release(unread);
        release(b);
        assert_eq!(retirement.quarantined(), (1, 64));
        release(c);
        assert_eq!(retirement.quarantined(), (2, 164));
        assert_eq!(all.live(), (2, 164), "what is kept is not released");
        retirement.prove();
        assert_eq!(retirement.quarantined(), (0, 0));
        assert_eq!(all.live(), (0, 0));
    }
}

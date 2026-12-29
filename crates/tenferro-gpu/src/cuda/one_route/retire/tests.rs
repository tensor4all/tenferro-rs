use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use super::{Retirement, Retiring};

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

#[test]
fn memory_is_released_at_once_unless_completion_is_lost() {
    let (drops, buffer) = counter();
    let retirement = Retirement::new();
    retirement.release(buffer(), 8);
    assert_eq!(count(&drops), 1);

    assert_eq!(retirement.lose("first".into()), "first");
    assert_eq!(retirement.lose("second".into()), "first");
    retirement.release(buffer(), 8);
    retirement.release(buffer(), 16);
    assert_eq!(count(&drops), 1);
    assert_eq!(retirement.quarantined(), (2, 24));
    assert_eq!(retirement.lost().as_deref(), Some("first"));

    retirement.prove();
    assert_eq!(count(&drops), 3);
    assert_eq!(retirement.quarantined(), (0, 0));
    assert_eq!(retirement.lost(), None);
}

#[test]
fn a_quarantine_that_nobody_proves_is_leaked() {
    let (drops, buffer) = counter();
    let retirement = Retirement::new();
    retirement.lose("event is lost".into());
    retirement.release(buffer(), 8);
    drop(retirement);
    assert_eq!(count(&drops), 0);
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

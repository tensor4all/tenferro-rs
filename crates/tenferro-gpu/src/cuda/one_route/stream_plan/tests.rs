use std::sync::{Mutex, PoisonError};

use super::super::retire::Retiring;
use super::*;

type Log = Arc<Mutex<Vec<&'static str>>>;

/// Logs its drop.
struct Part(&'static str, Log);

impl Drop for Part {
    fn drop(&mut self) {
        let mut log = self.1.lock().unwrap_or_else(PoisonError::into_inner);
        log.push(self.0);
    }
}

struct Fixture {
    log: Log,
    retirement: Arc<Retirement<Buffer>>,
    /// Stands for the runtime: the shares of submissions that are not complete.
    pending: Vec<Retiring<Buffer>>,
}

impl Fixture {
    fn new() -> (Self, Uses<Part, Part>) {
        let log = Log::default();
        let retirement = Retirement::new();
        let part = |name| Part(name, Arc::clone(&log));
        let plan = Uses::new(part("plan"), part("area"), &retirement);
        let fixture = Self {
            log: Arc::clone(&log),
            retirement,
            pending: Vec::new(),
        };
        (fixture, plan)
    }

    fn submit(&mut self, plan: &mut Uses<Part, Part>) {
        let share = plan.share(1).unwrap().into_value();
        self.pending.push(Retiring::new(share, &self.retirement));
    }

    fn log(&self) -> Vec<&'static str> {
        self.log.lock().unwrap().clone()
    }
}

#[test]
fn an_evicted_plan_goes_after_its_last_submission_and_before_its_work_area() {
    let (mut fixture, mut plan) = Fixture::new();
    for _ in 0..3 {
        fixture.submit(&mut plan);
    }
    drop(plan);
    for left in [2, 1, 0] {
        fixture.retirement.drain();
        assert!(fixture.log().is_empty(), "{} are pending", left + 1);
        drop(fixture.pending.remove(0));
        assert_eq!(fixture.pending.len(), left);
    }
    // The last share went where the runtime holds its locks.
    assert!(fixture.log().is_empty());
    assert_eq!(fixture.retirement.plans(), 1);
    fixture.retirement.drain();
    assert_eq!(fixture.log(), ["plan", "area"]);
    assert_eq!(fixture.retirement.plans(), 0);
}

#[test]
fn a_plan_without_pending_work_stays_until_it_is_evicted() {
    let (mut fixture, mut plan) = Fixture::new();
    fixture.submit(&mut plan);
    fixture.pending.clear();
    fixture.retirement.drain();
    assert!(fixture.log().is_empty());
    fixture.submit(&mut plan);
    fixture.pending.clear();
    fixture.retirement.drain();
    drop(plan);
    assert_eq!(fixture.log(), ["plan", "area"]);
}

#[test]
fn a_lost_completion_refuses_the_plan_for_ever_and_keeps_it_until_the_proof() {
    let (mut fixture, mut plan) = Fixture::new();
    fixture.submit(&mut plan);
    fixture.retirement.lose("event is lost".into());
    assert!(matches!(plan.share(1), Err(Error::Device(_))));
    drop(plan);
    fixture.retirement.drain();
    assert!(fixture.log().is_empty());
    assert_eq!(fixture.retirement.plans(), 1);

    // A recovery observes the work first and then proves everything.
    fixture.pending.clear();
    fixture.retirement.drain();
    fixture.retirement.prove();
    assert_eq!(fixture.log(), ["plan", "area"]);

    let part = |name| Part(name, Arc::clone(&fixture.log));
    let mut old = Uses::new(part("plan"), part("area"), &fixture.retirement);
    assert!(old.share(1).is_ok(), "a plan made after the recovery");
    fixture.retirement.lose("again".into());
    fixture.retirement.prove();
    assert!(old.share(1).is_err(), "a plan made before the last one");
}

#[test]
fn a_plan_goes_when_its_own_work_is_seen_complete_on_a_broken_engine() {
    let (mut fixture, mut plan) = Fixture::new();
    fixture.submit(&mut plan);
    fixture.submit(&mut plan);
    fixture.retirement.lose("the runtime is broken".into());
    drop(plan);
    // The runtime gives up a share only for the event of its submission.
    for destroyed in [0, 1] {
        drop(fixture.pending.remove(0));
        fixture.retirement.drain();
        assert_eq!(fixture.retirement.plans(), 1 - destroyed);
    }
    assert_eq!(fixture.log(), ["plan", "area"]);
    assert!(fixture.retirement.lost().is_some(), "nothing is recovered");
}

#[test]
fn a_plan_whose_work_is_never_proven_is_never_destroyed() {
    let (mut fixture, mut plan) = Fixture::new();
    fixture.submit(&mut plan);
    fixture.retirement.lose("the runtime is broken".into());
    // The runtime leaks what it still keeps.
    std::mem::forget(std::mem::take(&mut fixture.pending));
    drop(plan);
    fixture.retirement.drain();
    assert!(fixture.log().is_empty());
    assert_eq!(fixture.retirement.plans(), 1);
}

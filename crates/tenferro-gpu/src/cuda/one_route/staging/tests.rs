use std::sync::Arc;

use super::{super::retire::Retirement, super::retire::Retiring, Chunk, Idle, Lent};

impl Chunk for Vec<u8> {
    fn len(&self) -> usize {
        self.len()
    }
}

#[test]
fn a_chunk_is_reused_only_after_its_work_is_complete() {
    let idle = Idle::new(16);
    let retirement = Retirement::<()>::new();
    let lent = Lent::new(vec![0_u8; 8], &idle);
    let submission = Retiring::new(Box::new(lent), &retirement);
    assert_eq!(idle.bytes(), 0);
    // The runtime sees the completion, and the engine drains later.
    drop(submission);
    assert_eq!(idle.bytes(), 0);
    retirement.drain();
    assert_eq!(idle.bytes(), 8);
    assert!(idle.take(9, 16).is_none(), "too small");
    assert!(idle.take(1, 7).is_none(), "more than may be pending");
    assert_eq!(idle.take(3, 8).map(|chunk| chunk.len()), Some(8));
    assert_eq!(idle.bytes(), 0);
}

#[test]
fn idle_chunks_stay_below_the_limit_and_a_recovery_frees_them() {
    let idle = Idle::new(16);
    let lent: Vec<_> = (0..3).map(|_| Lent::new(vec![0_u8; 8], &idle)).collect();
    drop(lent);
    assert_eq!(idle.bytes(), 16);
    idle.clear();
    assert_eq!(idle.bytes(), 0);
    // It works afterwards, also when only a submission is left.
    let last = Lent::new(vec![0_u8; 8], &idle);
    assert_eq!(Arc::strong_count(&idle), 2);
    drop(last);
    assert_eq!(idle.bytes(), 8);
}

#[test]
fn the_smallest_chunk_that_is_large_enough_is_taken() {
    let idle = Idle::new(64);
    for len in [32, 8, 16] {
        drop(Lent::new(vec![0_u8; len], &idle));
    }
    let taken = [9, 9, 9].map(|least| idle.take(least, 64).map(|chunk| chunk.len()));
    assert_eq!(taken, [Some(16), Some(32), None]);
    assert_eq!(idle.bytes(), 8);
}

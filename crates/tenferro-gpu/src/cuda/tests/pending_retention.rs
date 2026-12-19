//! CPU-only checks for the detached-package and failed-submission retention rules.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use crate::cuda::pending::settle_failed_submission;
use crate::cuda::transfer::validate_download_buffer;

struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[test]
fn a_failed_submission_before_enqueue_drops_the_package() {
    let dropped = Arc::new(AtomicBool::new(false));
    settle_failed_submission(false, DropFlag(Arc::clone(&dropped)), |_| {
        panic!("a failure before enqueue must not retain the package")
    });
    assert!(dropped.load(Ordering::SeqCst));
}

#[test]
fn a_failed_submission_after_enqueue_retains_the_package() {
    let dropped = Arc::new(AtomicBool::new(false));
    let mut retained = None;
    settle_failed_submission(true, DropFlag(Arc::clone(&dropped)), |package| {
        retained = Some(package);
    });
    assert!(!dropped.load(Ordering::SeqCst));
    drop(retained);
    assert!(dropped.load(Ordering::SeqCst));
}

struct DropCounter(Arc<AtomicUsize>);

impl Drop for DropCounter {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn a_completionless_detached_entry_waits_for_a_proven_stream_synchronize() {
    let source_drops = Arc::new(AtomicUsize::new(0));
    let destination_drops = Arc::new(AtomicUsize::new(0));
    let publication = Arc::new(DropCounter(Arc::clone(&source_drops)));
    let mut detached = Vec::new();
    settle_failed_submission(
        true,
        DropCounter(Arc::clone(&destination_drops)),
        |buffer| {
            detached.push(super::super::runtime::Detached {
                keepalive: Box::new((Arc::clone(&publication), buffer)),
                completion: None,
            });
        },
    );
    // The producer frontier can already be retired even though the D2H copy is not.
    drop(publication);
    let mut entry = detached.pop().unwrap();
    assert!(
        !entry.release_after(false),
        "a poll that did not synchronize cannot prove a completionless package done"
    );
    assert_eq!(source_drops.load(Ordering::SeqCst), 0);
    assert_eq!(destination_drops.load(Ordering::SeqCst), 0);
    assert!(
        entry.release_after(true),
        "a successful stream synchronize proves the queued work done"
    );
    drop(entry);
    assert_eq!(source_drops.load(Ordering::SeqCst), 1);
    assert_eq!(destination_drops.load(Ordering::SeqCst), 1);
}

#[test]
fn a_download_buffer_must_match_the_payload_length() {
    assert!(validate_download_buffer(16, 16, "test download").is_ok());
    let error = validate_download_buffer(8, 16, "test download")
        .expect_err("a short pinned buffer must be refused before enqueueing");
    assert!(error.to_string().contains("pinned buffer length"));
}

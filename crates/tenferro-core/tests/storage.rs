use std::{
    mem::MaybeUninit,
    ptr::NonNull,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};
use tenferro_core::storage::{ExternalPayload, ReadOnlyHost};

struct Release(Arc<AtomicUsize>);
impl Drop for Release {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn external_payload_releases_on_last_owner() {
    let releases = Arc::new(AtomicUsize::new(0));
    let payload = ExternalPayload::new(Release(releases.clone()));
    let other = payload.clone();
    assert!(payload.get::<Release>().is_some());
    assert!(payload.get::<u32>().is_none());
    drop(payload);
    assert_eq!(releases.load(Ordering::Relaxed), 0);
    std::thread::spawn(move || drop(other)).join().unwrap();
    assert_eq!(releases.load(Ordering::Relaxed), 1);
}

#[test]
fn read_only_mapping_rejects_uninitialised_padding() {
    let releases = Arc::new(AtomicUsize::new(0));
    let release = Release(releases.clone());
    let mut values = vec![
        MaybeUninit::new(2),
        MaybeUninit::uninit(),
        MaybeUninit::new(7),
    ];
    let ptr = NonNull::new(values.as_mut_ptr().cast::<i32>()).unwrap();
    // SAFETY: the allocation remains live and immutable until release;
    // the middle element is not initialised, as recorded by the witness.
    let storage = unsafe { ReadOnlyHost::new(ptr, 3, false, move || drop((values, release))) };
    assert_eq!(storage.span(0..3), None);
    std::thread::spawn(move || drop(storage)).join().unwrap();
    assert_eq!(releases.load(Ordering::Relaxed), 1);
}

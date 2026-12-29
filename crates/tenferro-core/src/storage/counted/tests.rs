use std::{
    cell::UnsafeCell,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use super::Counted;

#[test]
fn a_handle_is_exclusive_exactly_when_get_mut_says_so() {
    let mut handle = Counted::new(1);
    let agree = |handle: &mut Counted<i32>, expected: bool| {
        assert_eq!(handle.appears_exclusive(), expected);
        assert_eq!(handle.is_exclusive(), expected);
        assert_eq!(Arc::get_mut(&mut handle.0).is_some(), expected);
    };
    agree(&mut handle, true);
    let other = handle.clone();
    agree(&mut handle, false);
    drop(handle);
    // SAFETY: the pointer was just given up and is taken back once.
    let mut handle = unsafe { Counted::from_raw(Counted::into_raw(other)) };
    agree(&mut handle, true);
    assert_eq!(*handle, 1);

    let mut erased = Counted::erased(2_u8);
    assert!(erased.is_exclusive());
    let other = erased.clone();
    assert!(!erased.is_exclusive());
    assert_eq!(other.downcast_ref(), Some(&2_u8));
}

struct Cell(UnsafeCell<u64>);

impl Cell {
    fn get(&self) -> *mut u64 {
        self.0.get()
    }
}

// SAFETY: the test reads through any handle and writes only through one that
// proved to be exclusive.
unsafe impl Sync for Cell {}

/// The count is the only thing that orders the read of the other thread before
/// the write: the flag is relaxed, and the thread is joined after the write.
/// Miri reports a data race here if the fence is taken away.
#[test]
fn a_write_after_the_check_follows_the_last_use_on_another_thread() {
    for value in 0..if cfg!(miri) { 20 } else { 2000 } {
        let mut mine = Counted::new(Cell(UnsafeCell::new(value)));
        let other = mine.clone();
        let dropped = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&dropped);
        let reader = std::thread::spawn(move || {
            // SAFETY: nobody writes while this handle exists.
            let read = unsafe { *other.get() };
            drop(other);
            signal.store(true, Ordering::Relaxed);
            read
        });
        // Half of the rounds ask while the handle is being dropped, the others
        // right after it.
        while value % 2 == 0 && !dropped.load(Ordering::Relaxed) {
            std::thread::yield_now();
        }
        while !mine.is_exclusive() {
            std::thread::yield_now();
        }
        // SAFETY: `mine` is the only handle.
        unsafe { *mine.get() = value + 1 };
        assert_eq!(reader.join().unwrap(), value);
    }
}

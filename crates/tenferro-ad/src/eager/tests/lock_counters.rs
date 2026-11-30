//! Mutex acquisitions on the backward path, counted per thread so a test can
//! attribute them to its own backward (#2819). Test builds only: the release
//! build carries no shared counter on this path.

use std::cell::Cell;
thread_local! {
    pub(crate) static TABLE: Cell<u64> = const { Cell::new(0) };
    pub(crate) static PREPARED_MEMO: Cell<u64> = const { Cell::new(0) };
}
pub(crate) fn bump(counter: &'static std::thread::LocalKey<Cell<u64>>) {
    counter.with(|c| c.set(c.get() + 1));
}
pub(crate) fn read(counter: &'static std::thread::LocalKey<Cell<u64>>) -> u64 {
    counter.with(Cell::get)
}

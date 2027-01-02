//! Parallel first touch of fresh host outputs.

use std::{cell::Cell, env, mem::MaybeUninit, num::NonZeroUsize, sync::OnceLock};

use strided_basic::Exec;

/// Minimum fresh output size in bytes from which first touch applies.
///
/// Prototype measurement knob: override with `TENFERRO_FIRST_TOUCH_MIN_BYTES`.
const DEFAULT_FIRST_TOUCH_MIN_BYTES: usize = 1024 * 1024;
const FIRST_TOUCH_MIN_BYTES_ENV: &str = "TENFERRO_FIRST_TOUCH_MIN_BYTES";
const FIRST_TOUCH_MODE_ENV: &str = "TENFERRO_FIRST_TOUCH_MODE";
/// Minimum contraction reduction depth (product of contracted extents) above
/// which first touch applies.
const FIRST_TOUCH_MIN_DEPTH: usize = 64;

thread_local! {
    static FIRST_TOUCH_PASSES: Cell<u64> = const { Cell::new(0) };
}

pub(crate) fn touch_count() -> u64 {
    FIRST_TOUCH_PASSES.with(Cell::get)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FirstTouchMode {
    touch: bool,
    madvise: bool,
}

fn parse_first_touch_mode(value: Option<&str>) -> FirstTouchMode {
    match value {
        Some("off") | Some("none") => FirstTouchMode {
            touch: false,
            madvise: false,
        },
        Some("madvise") => FirstTouchMode {
            touch: false,
            madvise: true,
        },
        Some("touch+madvise") | Some("both") => FirstTouchMode {
            touch: true,
            madvise: true,
        },
        _ => FirstTouchMode {
            touch: true,
            madvise: false,
        },
    }
}

// Both environment knobs are read once per process on first use and latched
// in a `OnceLock`; later in-process changes are ignored.
fn first_touch_min_bytes() -> usize {
    static VALUE: OnceLock<usize> = OnceLock::new();
    *VALUE.get_or_init(|| {
        env::var_os(FIRST_TOUCH_MIN_BYTES_ENV)
            .and_then(|value| value.into_string().ok())
            .and_then(|value| value.parse().ok())
            .unwrap_or(DEFAULT_FIRST_TOUCH_MIN_BYTES)
    })
}

fn first_touch_mode() -> FirstTouchMode {
    static VALUE: OnceLock<FirstTouchMode> = OnceLock::new();
    *VALUE.get_or_init(|| parse_first_touch_mode(env::var(FIRST_TOUCH_MODE_ENV).ok().as_deref()))
}

fn page_size() -> usize {
    static VALUE: OnceLock<usize> = OnceLock::new();
    *VALUE.get_or_init(|| {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: sysconf has no preconditions.
            let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if size > 0 {
                size as usize
            } else {
                4096
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            4096
        }
    })
}

#[cfg(any(target_os = "linux", test))]
fn hugepage_range(base: usize, len: usize, page: usize) -> Option<(usize, usize)> {
    if len == 0 || page == 0 {
        return None;
    }
    debug_assert!(page.is_power_of_two(), "page size must be a power of two");
    let end = base.checked_add(len)?;
    let start = base.checked_add(page - 1)? & !(page - 1);
    let aligned_end = end & !(page - 1);
    (aligned_end > start).then_some((start, aligned_end))
}

#[cfg(target_os = "linux")]
fn madvise_hugepage(bytes: &mut [MaybeUninit<u8>]) {
    let page = page_size();
    let base = bytes.as_mut_ptr() as usize;
    let Some((start, end)) = hugepage_range(base, bytes.len(), page) else {
        return;
    };
    // SAFETY: `madvise` only advises the kernel about this mapped range, and
    // `hugepage_range` keeps the whole range inside this allocation's pages.
    let _ = unsafe { libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE) };
}

#[cfg(not(target_os = "linux"))]
fn madvise_hugepage(_bytes: &mut [MaybeUninit<u8>]) {}

/// Whether a fresh host output of `len` bytes and contraction reduction depth
/// `reduction_depth` should be first-touched at all.
///
/// This pass is for contraction outputs only. A destination at or below
/// reduction depth 64, below `TENFERRO_FIRST_TOUCH_MIN_BYTES` (1 MiB by
/// default), or with a mode that disables both touch and madvise is skipped.
pub(crate) fn eligible(len: usize, reduction_depth: usize) -> bool {
    if reduction_depth <= FIRST_TOUCH_MIN_DEPTH || len == 0 || len < first_touch_min_bytes() {
        return false;
    }
    let mode = first_touch_mode();
    mode.touch || mode.madvise
}

/// Touch each page of a fresh large contraction output once, split over the
/// workers of `exec`.
///
/// `reduction_depth` is the product of the contracted extents; elementwise and
/// other ops never call this function. A destination at or below depth 64,
/// below `TENFERRO_FIRST_TOUCH_MIN_BYTES` (1 MiB by default), or a mode that
/// disables both touch and madvise is skipped. A serial `exec` (budget 1)
/// skips only the touch loop; `madvise(MADV_HUGEPAGE)` still runs when the
/// selected mode asks for it. When the touch runs, the pages are split into contiguous ranges,
/// one per participant (threadteam's `for_ranges` assigns contiguous chunks),
/// which matches how the kernels partition their output. On a multi-node host
/// the per-NUMA-node engines pin their workers to one node, so first touch
/// places each engine's output on that node; a single engine spanning nodes
/// places each worker's pages on the worker's own node. When the selected mode
/// asks for it, `madvise(MADV_HUGEPAGE)` is applied before the touch; the
/// default mode is touch without madvise.
///
/// Only one byte per OS page intersecting the allocation is written: that is
/// enough to fault the page mapping, while the kernel fills the rest.
pub(crate) fn touch(bytes: &mut [MaybeUninit<u8>], exec: &mut Exec<'_>, reduction_depth: usize) {
    if !eligible(bytes.len(), reduction_depth) {
        return;
    }
    let mode = first_touch_mode();
    if mode.madvise {
        madvise_hugepage(bytes);
    }
    if !mode.touch || exec.budget().get() < 2 {
        return;
    }
    let len = bytes.len();
    let page = page_size();
    assert!(page > 0, "OS page size must be positive");
    let base_addr = bytes.as_mut_ptr() as usize;
    let offset_in_page = base_addr % page;
    let pages = len
        .checked_add(offset_in_page)
        .expect("allocation span exceeds address space")
        .div_ceil(page);
    #[derive(Clone, Copy)]
    struct SyncPtr(*mut MaybeUninit<u8>);
    // SAFETY: the pages are partitioned across the tasks; each task writes
    // only its own page offsets.
    unsafe impl Send for SyncPtr {}
    unsafe impl Sync for SyncPtr {}
    impl SyncPtr {
        /// # Safety
        /// `offset` must be within the allocation and unique to this task.
        unsafe fn touch(self, offset: usize) {
            // SAFETY: forwarded caller contract.
            unsafe { (*self.0.add(offset)).write(0) };
        }
    }
    let base = SyncPtr(bytes.as_mut_ptr());
    FIRST_TOUCH_PASSES.with(|count| count.set(count.get() + 1));
    exec.reborrow()
        .for_ranges(pages, NonZeroUsize::MIN, move |range| {
            for page_index in range {
                let offset = if page_index == 0 {
                    0
                } else {
                    page_index.checked_mul(page).expect("page offset overflow") - offset_in_page
                };
                // SAFETY: `offset < len` for every page in `0..pages`, and each
                // offset belongs to exactly one task's range.
                unsafe { base.touch(offset) };
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_first_touch_mode_maps_every_selector() {
        let off = FirstTouchMode {
            touch: false,
            madvise: false,
        };
        let madvise = FirstTouchMode {
            touch: false,
            madvise: true,
        };
        let both = FirstTouchMode {
            touch: true,
            madvise: true,
        };
        let touch = FirstTouchMode {
            touch: true,
            madvise: false,
        };
        assert_eq!(parse_first_touch_mode(Some("off")), off);
        assert_eq!(parse_first_touch_mode(Some("none")), off);
        assert_eq!(parse_first_touch_mode(Some("madvise")), madvise);
        assert_eq!(parse_first_touch_mode(Some("touch+madvise")), both);
        assert_eq!(parse_first_touch_mode(Some("both")), both);
        assert_eq!(parse_first_touch_mode(None), touch);
        assert_eq!(parse_first_touch_mode(Some("")), touch);
        assert_eq!(parse_first_touch_mode(Some("touch")), touch);
        assert_eq!(parse_first_touch_mode(Some("TOUCH")), touch);
        assert_eq!(parse_first_touch_mode(Some("madvise+touch")), touch);
    }

    #[test]
    fn hugepage_range_is_page_aligned_and_inside_the_allocation() {
        assert_eq!(hugepage_range(4096, 8192, 4096), Some((4096, 12288)));
        assert_eq!(hugepage_range(4097, 8192, 4096), Some((8192, 12288)));
        assert_eq!(hugepage_range(4096, 4096, 4096), Some((4096, 8192)));
        assert_eq!(hugepage_range(1, 4096, 4096), None);
        assert_eq!(hugepage_range(4096, 0, 4096), None);
        assert_eq!(hugepage_range(4096, 8192, 0), None);
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn madvise_hugepage_handles_empty_small_and_large_allocations() {
        let mut empty: [MaybeUninit<u8>; 0] = [];
        madvise_hugepage(&mut empty);

        let mut small = vec![MaybeUninit::<u8>::uninit(); 16];
        madvise_hugepage(&mut small);

        let page = page_size();
        let mut bytes = vec![MaybeUninit::<u8>::uninit(); 4 * page];
        let last = bytes.len() - 1;
        bytes[0].write(7);
        bytes[last].write(11);
        madvise_hugepage(&mut bytes);
        // SAFETY: both slots were initialized above.
        assert_eq!(unsafe { bytes[0].assume_init() }, 7);
        // SAFETY: this slot was initialized above.
        assert_eq!(unsafe { bytes[last].assume_init() }, 11);
    }

    #[test]
    fn touch_skips_ineligible_destinations() {
        let mut bytes = vec![MaybeUninit::<u8>::uninit(); 16];
        let before = touch_count();
        touch(&mut bytes, &mut Exec::serial(), FIRST_TOUCH_MIN_DEPTH);
        touch(&mut [], &mut Exec::serial(), FIRST_TOUCH_MIN_DEPTH + 1);
        assert_eq!(touch_count(), before);
    }

    #[test]
    fn serial_touch_does_not_run_the_touch_loop() {
        let mut bytes = vec![MaybeUninit::<u8>::uninit(); DEFAULT_FIRST_TOUCH_MIN_BYTES];
        let before = touch_count();
        touch(&mut bytes, &mut Exec::serial(), FIRST_TOUCH_MIN_DEPTH + 1);
        assert_eq!(touch_count(), before);
    }
}

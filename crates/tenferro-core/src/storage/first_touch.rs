//! Parallel first touch of fresh host outputs.

use std::{env, mem::MaybeUninit, num::NonZeroUsize, sync::OnceLock};

use strided_basic::Exec;

/// Minimum fresh output size in bytes from which first touch applies.
///
/// Prototype measurement knob: override with `TENFERRO_FIRST_TOUCH_MIN_BYTES`.
const DEFAULT_FIRST_TOUCH_MIN_BYTES: usize = 1024 * 1024;
const FIRST_TOUCH_MIN_BYTES_ENV: &str = "TENFERRO_FIRST_TOUCH_MIN_BYTES";
const FIRST_TOUCH_MODE_ENV: &str = "TENFERRO_FIRST_TOUCH_MODE";

#[derive(Clone, Copy)]
struct FirstTouchMode {
    touch: bool,
    madvise: bool,
}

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
    *VALUE.get_or_init(|| match env::var(FIRST_TOUCH_MODE_ENV).as_deref() {
        Ok("off") | Ok("none") => FirstTouchMode {
            touch: false,
            madvise: false,
        },
        Ok("madvise") => FirstTouchMode {
            touch: false,
            madvise: true,
        },
        Ok("touch+madvise") | Ok("both") => FirstTouchMode {
            touch: true,
            madvise: true,
        },
        _ => FirstTouchMode {
            touch: true,
            madvise: false,
        },
    })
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

/// Touch each page of a fresh large host output once, split over the workers
/// of `exec`.
///
/// A destination below `TENFERRO_FIRST_TOUCH_MIN_BYTES` (1 MiB by default), a
/// mode that disables touching, and a serial `exec` (budget 1) are skipped.
/// When the touch runs, the pages are split into contiguous ranges, one per
/// participant (threadteam's `for_ranges` assigns contiguous chunks), which
/// matches how the kernels partition their output. On a multi-node host the
/// per-NUMA-node engines pin their workers to one node, so first touch places
/// each engine's output on that node; a single engine spanning nodes places
/// each worker's pages on the worker's own node. When the selected mode asks
/// for it, `madvise(MADV_HUGEPAGE)` is applied before the touch.
///
/// Only one byte per OS page intersecting the allocation is written: that is
/// enough to fault the page mapping, while the kernel fills the rest.
pub(crate) fn touch(bytes: &mut [MaybeUninit<u8>], exec: &mut Exec<'_>) {
    if bytes.is_empty() || bytes.len() < first_touch_min_bytes() {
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
    if pages == 0 {
        return;
    }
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
    fn hugepage_range_is_page_aligned_and_inside_the_allocation() {
        assert_eq!(hugepage_range(4096, 8192, 4096), Some((4096, 12288)));
        assert_eq!(hugepage_range(4097, 8192, 4096), Some((8192, 12288)));
        assert_eq!(hugepage_range(4096, 4096, 4096), Some((4096, 8192)));
        assert_eq!(hugepage_range(1, 4096, 4096), None);
    }
}

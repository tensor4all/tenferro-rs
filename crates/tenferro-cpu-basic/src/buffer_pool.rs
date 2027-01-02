//! Typed host buffer pooling for reusable tensor allocations.
//!
//! # Examples
//!
//! ```rust
//! use tenferro_cpu_basic::buffer_pool::{BufferPool, PoolScalar};
//!
//! let mut pool = BufferPool::new();
//! let mut buf = pool.acquire_zeroed::<f64>(4);
//! buf.fill(1.0);
//! <f64 as PoolScalar>::pool_release(&mut pool, buf);
//! assert_eq!(pool.len(), 1);
//! ```

use std::env;
use std::ffi::OsString;
use std::fmt;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::sync::{Arc, Mutex, OnceLock};

use hostbuf::{Buffer as HostBuffer, Pool as HostPool, Stats as HostPoolStats, UninitBuffer};
use num_complex::{Complex32, Complex64};

use crate::CacheStats;

/// Environment variable overriding the CPU buffer-pool retention cap in bytes.
///
/// The value is parsed as an unsigned integer. Invalid values fall back to
/// [`DEFAULT_MAX_RETAINED_CAPACITY_BYTES`].
pub const BUFFER_POOL_MAX_RETAINED_BYTES_ENV: &str = "TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES";

/// Default retained CPU buffer capacity per backend.
///
/// The cap keeps long-running workloads from accumulating obsolete buffer
/// sizes as tensor shapes grow while still preserving reuse for hot working
/// sets.
pub const DEFAULT_MAX_RETAINED_CAPACITY_BYTES: usize = 100 * 1024 * 1024;

static DEFAULT_MAX_RETAINED_CAPACITY_FROM_ENV: OnceLock<usize> = OnceLock::new();

/// Minimum fresh output size in bytes from which first-touch applies.
///
/// Prototype measurement knob: override with `TENFERRO_FIRST_TOUCH_MIN_BYTES`.
const DEFAULT_FIRST_TOUCH_MIN_BYTES: usize = 1024 * 1024;
/// Minimum contraction reduction depth (product of contracted extents) above
/// which first touch applies.
pub(crate) const FIRST_TOUCH_MIN_DEPTH: usize = 64;
const FIRST_TOUCH_MIN_BYTES_ENV: &str = "TENFERRO_FIRST_TOUCH_MIN_BYTES";
const FIRST_TOUCH_MODE_ENV: &str = "TENFERRO_FIRST_TOUCH_MODE";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FirstTouchMode {
    pub(crate) touch: bool,
    pub(crate) madvise: bool,
}

fn parse_first_touch_min_bytes(value: Option<OsString>) -> usize {
    value
        .and_then(|value| value.into_string().ok())
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_FIRST_TOUCH_MIN_BYTES)
}

pub(crate) fn first_touch_min_bytes() -> usize {
    static VALUE: OnceLock<usize> = OnceLock::new();
    *VALUE.get_or_init(|| parse_first_touch_min_bytes(env::var_os(FIRST_TOUCH_MIN_BYTES_ENV)))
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

pub(crate) fn first_touch_mode() -> FirstTouchMode {
    static VALUE: OnceLock<FirstTouchMode> = OnceLock::new();
    *VALUE.get_or_init(|| parse_first_touch_mode(env::var(FIRST_TOUCH_MODE_ENV).ok().as_deref()))
}

pub(crate) fn page_size() -> usize {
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

/// Linux transparent hugepage size used for `MADV_HUGEPAGE` alignment.
#[cfg(any(target_os = "linux", test))]
pub(crate) const HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;

#[cfg(any(target_os = "linux", test))]
pub(crate) fn hugepage_range(base: usize, len: usize, page: usize) -> Option<(usize, usize)> {
    if len == 0 || page == 0 {
        return None;
    }
    let end = base.checked_add(len)?;
    let start = base.checked_add(page - 1)? & !(page - 1);
    let aligned_end = end & !(page - 1);
    (aligned_end > start).then_some((start, aligned_end))
}

#[cfg(target_os = "linux")]
pub(crate) fn madvise_hugepage(bytes: &mut [MaybeUninit<u8>]) {
    let page = HUGE_PAGE_BYTES;
    let base = bytes.as_mut_ptr() as usize;
    let Some((start, end)) = hugepage_range(base, bytes.len(), page) else {
        return;
    };
    // SAFETY: `madvise` only advises the kernel about this mapped range, and
    // `hugepage_range` keeps the whole range inside this allocation's pages.
    let result =
        unsafe { libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE) };
    if result != 0 {
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::EINVAL) {
            eprintln!("tenferro-cpu-basic: madvise(MADV_HUGEPAGE) failed: {error}");
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn madvise_hugepage(_bytes: &mut [MaybeUninit<u8>]) {}

/// Snapshot of host buffers retained by a [`BufferPool`].
///
/// `buffers` counts retained allocations, while `capacity_bytes` counts their
/// full original allocation sizes in bytes. Allocators may keep freed memory in
/// process-local arenas after a pool is cleared, so this reports memory that is
/// still live in the pool rather than operating-system RSS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferPoolStats {
    /// Number of retained allocations.
    pub buffers: usize,
    /// Total retained allocation bytes.
    pub capacity_bytes: usize,
}

/// Typed buffer pool backed by one hostbuf pool per owner.
///
/// The pool serves all seven supported scalar dtypes from one host buffer
/// store, so compatible cross-dtype allocations can be reused. Acquired buffers
/// are returned without zero-initialization so kernels can avoid redundant
/// writes when they fully overwrite the output. Use
/// [`PoolScalar::pool_acquire_zeroed`] when the caller may read the buffer
/// before writing every element.
///
/// A one-element buffer is not retained. Its payload is smaller than the pool
/// entry that would hold it, and the producers that allocate one on every run
/// do not check one out (#2759). Dropping one-element buffers keeps live memory
/// flat across repeated runs; larger buffers still reuse as before.
///
/// # Examples
///
/// ```rust
/// use tenferro_cpu_basic::buffer_pool::{BufferPool, PoolScalar};
///
/// let mut pool = BufferPool::new();
/// let buf = pool.acquire_zeroed::<f32>(8);
/// <f32 as PoolScalar>::pool_release(&mut pool, buf);
/// assert_eq!(pool.len(), 1);
/// ```
pub struct BufferPool {
    state: Arc<SharedPool>,
}

struct SharedPool {
    pool: HostPool,
    /// Serializes hostbuf checkouts and mutations so the misses delta around a
    /// checkout identifies that checkout's own hit/miss decision.
    checkout_lock: Mutex<()>,
}

impl SharedPool {
    fn lock_checkout(&self) -> std::sync::MutexGuard<'_, ()> {
        self.checkout_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Check out uninitialized storage and report whether this checkout
    /// allocated a new block (`fresh = true`) or reused a retained block.
    ///
    /// hostbuf 0.1.1 exposes no per-checkout reuse flag. Its only mutation of
    /// `misses` is `State::take`, called by the `acquire_*` methods; `put`
    /// (lease drops, donations, reclaims), `clear` and `set_byte_limit` never
    /// touch `misses`. Every `BufferPool` checkout path that can reach `take`
    /// holds `checkout_lock`, so the delta belongs to this checkout alone: a
    /// miss allocated a new block and a hit reused a retained one. `fresh`
    /// describes pool reuse, not whether the OS pages have been faulted; a
    /// newly allocated block may reuse pages from the process allocator.
    fn checkout_uninit<T: Copy + 'static>(
        &self,
        len: usize,
        retain_single: bool,
    ) -> Result<(UninitBuffer<T>, bool), hostbuf::Error> {
        let _checkout = self.lock_checkout();
        let misses_before = self.pool.stats().misses();
        let buffer = self
            .pool
            .acquire_uninit_with_retention::<T>(len, retain_single)?;
        let fresh = self.pool.stats().misses() != misses_before;
        Ok((buffer, fresh))
    }
}

impl fmt::Debug for SharedPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedPool").finish_non_exhaustive()
    }
}

impl fmt::Debug for BufferPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferPool")
            .field("stats", &self.stats())
            .field(
                "max_retained_capacity_bytes",
                &self.max_retained_capacity_bytes(),
            )
            .finish_non_exhaustive()
    }
}

/// Scalar types supported by [`BufferPool`].
///
/// The trait is sealed to the scalar dtypes that tenferro currently pools for
/// CPU execution: `f32`, `f64`, `i32`, `i64`, `bool`, [`num_complex::Complex32`] and
/// [`num_complex::Complex64`]. Because it is sealed, an extension cannot implement it for
/// its own type; it is public so a signature that names it (such as
/// [`crate::PooledUninitOutput`]'s) can be resolved, not as an extension point.
///
/// # Examples
///
/// ```rust
/// use tenferro_cpu_basic::buffer_pool::{BufferPool, PoolScalar};
///
/// let mut pool = BufferPool::new();
/// let mut buf = pool.acquire_zeroed::<f64>(2);
/// buf.copy_from_slice(&[3.0, 4.0]);
/// <f64 as PoolScalar>::pool_release(&mut pool, buf);
/// ```
pub trait PoolScalar:
    Copy + Sized + Send + Sync + tenferro_tensor::TensorScalar + private::Sealed
{
    /// Zero value used to initialize acquired buffers.
    fn pool_zero() -> Self;

    /// Acquire a buffer with length `len` and every element set to zero.
    ///
    /// This is the safe path for callers that may read the buffer before every
    /// element is overwritten. Full-overwrite kernels should use
    /// [`crate::PooledUninitOutput`] or an operation-specific uninitialized
    /// destination guard.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::buffer_pool::{BufferPool, PoolScalar};
    ///
    /// let mut pool = BufferPool::new();
    /// let buf = <f64 as PoolScalar>::pool_acquire_zeroed(&mut pool, 2);
    /// assert_eq!(buf, vec![0.0, 0.0]);
    /// ```
    fn pool_acquire_zeroed(pool: &mut BufferPool, len: usize) -> Vec<Self>;

    /// Return a buffer to the pool for later reuse.
    ///
    /// Zero-capacity and capacity-one buffers are ignored.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::buffer_pool::{BufferPool, PoolScalar};
    ///
    /// let mut pool = BufferPool::new();
    /// let buf = vec![1.0_f32; 4];
    /// <f32 as PoolScalar>::pool_release(&mut pool, buf);
    /// assert_eq!(pool.len(), 1);
    /// ```
    fn pool_release(pool: &mut BufferPool, buf: Vec<Self>);
}

/// Raw storage checked out for a full-overwrite output.
pub(crate) enum UninitStorage<T> {
    /// Storage leased from the hostbuf pool; dropping it returns the block.
    Pooled {
        buffer: UninitBuffer<T>,
        fresh: bool,
    },
    /// A fresh allocation above the retention cap; dropping frees it directly.
    Fresh(Vec<MaybeUninit<T>>),
}

impl<T: Copy + 'static> UninitStorage<T> {
    pub(crate) fn is_fresh(&self) -> bool {
        match self {
            Self::Pooled { fresh, .. } => *fresh,
            Self::Fresh(_) => true,
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [MaybeUninit<T>] {
        match self {
            Self::Pooled { buffer, .. } => buffer.as_mut_slice(),
            Self::Fresh(buffer) => buffer.as_mut_slice(),
        }
    }

    pub(crate) fn as_bytes_mut(&mut self) -> &mut [MaybeUninit<u8>] {
        // Erased scalar views require T's alignment even for empty slices.
        let data = self.as_mut_slice();
        let byte_len = std::mem::size_of_val(data);
        // SAFETY: this exclusively reborrows the same logical span as
        // MaybeUninit bytes, without reading or exposing uninitialized data.
        unsafe {
            std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<MaybeUninit<u8>>(), byte_len)
        }
    }

    /// # Safety
    /// Every element must be fully initialized as a valid `T`.
    pub(crate) unsafe fn into_host_buffer(self) -> HostBuffer<T> {
        match self {
            Self::Pooled { buffer, .. } => {
                // SAFETY: forwarded caller contract.
                unsafe { buffer.assume_init() }
            }
            Self::Fresh(buffer) => {
                let mut buffer = ManuallyDrop::new(buffer);
                // SAFETY: the caller guarantees full initialization, and
                // MaybeUninit<T> has the same layout as T.
                let data = unsafe {
                    Vec::from_raw_parts(
                        buffer.as_mut_ptr().cast::<T>(),
                        buffer.len(),
                        buffer.capacity(),
                    )
                };
                data.into()
            }
        }
    }
}

pub(crate) mod private {
    // INVARIANT: this sealed crate-private trait is the only implementation
    // boundary for tracked guard acquisition; it is not part of the public API.
    #[allow(private_interfaces)]
    pub trait Sealed {
        /// Checks out uninitialized storage for a full-overwrite output.
        ///
        /// # Errors
        /// Returns `Error::Validation` if retained-capacity byte accounting
        /// overflows, or `Error::BackendSource` if fresh allocation fails.
        fn pool_acquire_uninit(
            pool: &super::BufferPool,
            len: usize,
        ) -> crate::Result<super::UninitStorage<Self>>
        where
            Self: Sized;
    }
}

macro_rules! impl_pool_scalar {
    ($ty:ty, $zero:expr) => {
        // INVARIANT: this implementation is reachable only through the sealed
        // crate-private helper and cannot be named by sibling crates.
        #[allow(private_interfaces)]
        impl private::Sealed for $ty {
            fn pool_acquire_uninit(
                pool: &BufferPool,
                len: usize,
            ) -> crate::Result<UninitStorage<Self>> {
                let checkout = pool.state.checkout_uninit::<Self>(len, false);
                match checkout {
                    Ok((buffer, fresh)) => Ok(UninitStorage::Pooled { buffer, fresh }),
                    Err(hostbuf::Error::LimitExceeded) => {
                        let mut buffer = Vec::<MaybeUninit<Self>>::new();
                        buffer.try_reserve_exact(len).map_err(|err| {
                            crate::Error::backend_source("pooled_uninit_output", err)
                        })?;
                        // SAFETY: every bit pattern is valid for MaybeUninit.
                        unsafe { buffer.set_len(len) };
                        Ok(UninitStorage::Fresh(buffer))
                    }
                    Err(err) => Err(crate::Error::backend_source("pooled_uninit_output", err)),
                }
            }
        }

        impl PoolScalar for $ty {
            fn pool_zero() -> Self {
                $zero
            }

            fn pool_acquire_zeroed(pool: &mut BufferPool, len: usize) -> Vec<Self> {
                if len == 0 {
                    return Vec::new();
                }
                let acquired = {
                    let _checkout = pool.state.lock_checkout();
                    pool.state.pool.acquire_vec_filled(len, Self::pool_zero())
                };
                match acquired {
                    Ok(buffer) => buffer,
                    Err(_) => vec![Self::pool_zero(); len],
                }
            }

            fn pool_release(pool: &mut BufferPool, buf: Vec<Self>) {
                let _checkout = pool.state.lock_checkout();
                pool.state.pool.donate_with_retention(buf, false);
            }
        }
    };
}

impl_pool_scalar!(f64, 0.0);
impl_pool_scalar!(f32, 0.0);
impl_pool_scalar!(i32, 0);
impl_pool_scalar!(i64, 0);
// The pool has a slot for every dtype in every build. A slot is storage, not a kernel: the index,
// mask and real-part types (and downstream kernels such as FFT and einsum, which forward the
// features but do not gate their own code in phase 1) allocate them whatever `dtype-*` is on.
// Comparisons and masks produce `bool` whatever dtype features are on.
impl_pool_scalar!(bool, false);
impl_pool_scalar!(Complex64, Complex64::new(0.0, 0.0));
impl_pool_scalar!(Complex32, Complex32::new(0.0, 0.0));

impl BufferPool {
    /// Create an empty buffer pool.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::buffer_pool::BufferPool;
    ///
    /// let pool = BufferPool::new();
    /// assert!(pool.is_empty());
    /// ```
    pub fn new() -> Self {
        Self::with_max_retained_capacity_bytes(default_max_retained_capacity_bytes())
    }

    /// Create an empty buffer pool with a specific retention cap.
    ///
    /// A cap of zero disables retention. Use [`BufferPool::unbounded`] only for
    /// diagnostics or workloads that are externally memory-limited.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::buffer_pool::BufferPool;
    ///
    /// let pool = BufferPool::with_max_retained_capacity_bytes(1024);
    /// assert_eq!(pool.max_retained_capacity_bytes(), 1024);
    /// ```
    pub fn with_max_retained_capacity_bytes(max_retained_capacity_bytes: usize) -> Self {
        Self {
            state: Arc::new(SharedPool {
                pool: HostPool::new(max_retained_capacity_bytes),
                checkout_lock: Mutex::new(()),
            }),
        }
    }

    /// Create an empty buffer pool without a retention cap.
    ///
    /// This preserves the historical behavior and is mainly useful for
    /// diagnostics or controlled benchmarks.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::buffer_pool::BufferPool;
    ///
    /// let pool = BufferPool::unbounded();
    /// assert_eq!(pool.max_retained_capacity_bytes(), usize::MAX);
    /// ```
    pub fn unbounded() -> Self {
        Self::with_max_retained_capacity_bytes(usize::MAX)
    }

    /// Maximum retained host-buffer allocation bytes.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::buffer_pool::BufferPool;
    ///
    /// let pool = BufferPool::with_max_retained_capacity_bytes(4096);
    /// assert_eq!(pool.max_retained_capacity_bytes(), 4096);
    /// ```
    pub fn max_retained_capacity_bytes(&self) -> usize {
        self.state.pool.byte_limit()
    }

    /// Update the maximum retained host-buffer allocation bytes.
    ///
    /// Shrinking below the currently retained capacity immediately evicts
    /// retained buffers until the new cap is satisfied. A cap of zero disables
    /// retention.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu_basic::buffer_pool::{BufferPool, PoolScalar};
    ///
    /// let mut pool = BufferPool::with_max_retained_capacity_bytes(1024);
    /// <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(128));
    /// pool.set_max_retained_capacity_bytes(0);
    /// assert_eq!(pool.max_retained_capacity_bytes(), 0);
    /// assert!(pool.is_empty());
    /// ```
    pub fn set_max_retained_capacity_bytes(&mut self, max_retained_capacity_bytes: usize) {
        let _checkout = self.state.lock_checkout();
        self.state.pool.set_byte_limit(max_retained_capacity_bytes);
    }

    /// Number of retained buffers in the pool.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::buffer_pool::{BufferPool, PoolScalar};
    ///
    /// let mut pool = BufferPool::new();
    /// <f64 as PoolScalar>::pool_release(&mut pool, vec![0.0; 2]);
    /// assert_eq!(pool.len(), 1);
    /// ```
    pub fn len(&self) -> usize {
        self.stats().buffers
    }

    /// Total retained host-buffer allocation bytes.
    ///
    /// This counts the full original allocation size that is still live in the
    /// pool, including any unused tail bytes in a reused block. The operating
    /// system RSS may remain high after clearing the pool because the process
    /// allocator can keep freed pages for future allocations.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::buffer_pool::{BufferPool, PoolScalar};
    ///
    /// let mut pool = BufferPool::new();
    /// <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(2));
    /// assert_eq!(pool.retained_capacity_bytes(), 16);
    /// ```
    pub fn retained_capacity_bytes(&self) -> usize {
        self.stats().capacity_bytes
    }

    /// Snapshot retained-buffer count and capacity.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::buffer_pool::{BufferPool, PoolScalar};
    ///
    /// let mut pool = BufferPool::new();
    /// <f32 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(4));
    /// let stats = pool.stats();
    /// assert_eq!(stats.buffers, 1);
    /// assert_eq!(stats.capacity_bytes, 16);
    /// ```
    pub fn stats(&self) -> BufferPoolStats {
        let stats = self.state.pool.stats();
        BufferPoolStats {
            buffers: stats.idle_count(),
            capacity_bytes: stats.idle_bytes(),
        }
    }

    /// Return cache-style stats for the buffers retained by this pool.
    ///
    /// `entries` is the number of retained buffers, and `retained_bytes` is the
    /// total retained allocation bytes. `hits`, `misses`, `evictions` and
    /// `clears` forward the pool's cumulative counters.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu_basic::buffer_pool::{BufferPool, PoolScalar};
    ///
    /// let mut pool = BufferPool::new();
    /// <f32 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(4));
    /// let stats = pool.cache_stats();
    /// assert_eq!(stats.entries, 1);
    /// assert_eq!(stats.retained_bytes, 16);
    /// ```
    pub fn cache_stats(&self) -> CacheStats {
        let stats: HostPoolStats = self.state.pool.stats();
        CacheStats {
            entries: stats.idle_count(),
            retained_bytes: stats.idle_bytes(),
            hits: stats.hits(),
            misses: stats.misses(),
            evictions: stats.limit_evictions(),
            clears: stats.clears(),
        }
    }

    /// Acquire a typed vector with length 0 and at least `cap` capacity.
    ///
    /// Returned buffers come from the pool when possible and are ready
    /// for push-based population.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::buffer_pool::BufferPool;
    ///
    /// let mut pool = BufferPool::new();
    /// let mut buf = pool.acquire_with_capacity::<f64>(4);
    /// buf.extend_from_slice(&[1.0, 2.0]);
    /// assert_eq!(buf.len(), 2);
    /// assert!(buf.capacity() >= 4);
    /// ```
    pub fn acquire_with_capacity<T: PoolScalar>(&mut self, cap: usize) -> Vec<T> {
        if cap == 0 {
            return Vec::new();
        }
        let acquired = {
            let _checkout = self.state.lock_checkout();
            self.state.pool.acquire_vec::<T>(cap)
        };
        match acquired {
            Ok(buffer) => buffer,
            Err(_) => Vec::with_capacity(cap),
        }
    }

    /// Acquire a typed vector with length `len` initialized to zero.
    ///
    /// Use this only when the caller may read elements before overwriting the
    /// entire buffer. Full-overwrite kernels should use
    /// [`crate::PooledUninitOutput`] to avoid the initialization cost.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::buffer_pool::BufferPool;
    ///
    /// let mut pool = BufferPool::new();
    /// let buf = pool.acquire_zeroed::<f32>(3);
    /// assert_eq!(buf, vec![0.0, 0.0, 0.0]);
    /// ```
    pub fn acquire_zeroed<T: PoolScalar>(&mut self, len: usize) -> Vec<T> {
        T::pool_acquire_zeroed(self, len)
    }

    /// Whether all retained storage is empty.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::buffer_pool::BufferPool;
    ///
    /// let pool = BufferPool::new();
    /// assert!(pool.is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drop all retained buffers from the pool.
    ///
    /// This releases the buffers owned by the pool. The process allocator may
    /// still keep freed pages mapped for reuse, so operating-system RSS is not
    /// guaranteed to fall immediately. Cumulative hit, miss and clear counters
    /// are preserved.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu_basic::buffer_pool::{BufferPool, PoolScalar};
    ///
    /// let mut pool = BufferPool::new();
    /// <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(8));
    /// pool.clear();
    /// assert!(pool.is_empty());
    /// ```
    pub fn clear(&mut self) {
        let _checkout = self.state.lock_checkout();
        self.state.pool.clear();
    }

    /// Reclaim one host buffer without copying.
    ///
    /// A Global allocation is donated to this pool, a Pool allocation returns
    /// to its original pool, and a Foreign allocation runs its release action
    /// normally. Zero-capacity and capacity-one Global allocations are not
    /// retained (#2759); Global allocations with larger capacity are retained
    /// regardless of initialized length, and dropping a pooled lease still
    /// returns it to its original pool.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu_basic::buffer_pool::BufferPool;
    ///
    /// let mut pool = BufferPool::new();
    /// let buffer = vec![1.0_f64, 2.0].into();
    /// pool.reclaim_buffer(buffer);
    /// assert_eq!(pool.len(), 1);
    /// ```
    pub fn reclaim_buffer<T: Copy + 'static>(&mut self, buffer: HostBuffer<T>) {
        // Reject capacity-zero and capacity-one Global allocations (#2759)
        // without inspecting logical length or converting Pool/Foreign owners.
        let _checkout = self.state.lock_checkout();
        self.state.pool.reclaim_with_retention(buffer, false);
    }
}

fn default_max_retained_capacity_bytes() -> usize {
    *DEFAULT_MAX_RETAINED_CAPACITY_FROM_ENV.get_or_init(|| {
        parse_default_max_retained_capacity_bytes(env::var_os(BUFFER_POOL_MAX_RETAINED_BYTES_ENV))
    })
}

fn parse_default_max_retained_capacity_bytes(value: Option<OsString>) -> usize {
    value
        .and_then(|value| value.into_string().ok())
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_MAX_RETAINED_CAPACITY_BYTES)
}

impl Default for BufferPool {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;

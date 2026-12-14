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
use std::mem::{size_of, ManuallyDrop, MaybeUninit};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use tenferro_tensor::HostBufferRecycler;

use num_complex::{Complex32, Complex64};

use crate::CacheStats;

/// Non-Copy proof of a tracked pool checkout.
#[derive(Debug)]
pub(crate) enum UninitCheckoutToken {
    /// The allocation was freshly allocated.
    Fresh { actual_capacity: usize },
    /// Retained storage was removed, with its actual capacity.
    Reused { actual_capacity: usize },
}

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

/// Snapshot of typed host buffers retained by a [`BufferPool`].
///
/// `buffers` counts retained `Vec` allocations, while `capacity_bytes` counts
/// their total element capacity in bytes. Allocators may keep freed memory in
/// process-local arenas after a pool is cleared, so this reports memory that is
/// still live in the pool rather than operating-system RSS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferPoolStats {
    /// Number of retained vector allocations.
    pub buffers: usize,
    /// Total retained vector capacity in bytes.
    pub capacity_bytes: usize,
}

/// Typed buffer pool keyed by element capacity and separated by scalar type.
///
/// Each supported dtype has an independent best-fit pool. Acquired buffers are
/// returned without zero-initialization so kernels can avoid redundant writes
/// when they fully overwrite the output. Use [`PoolScalar::pool_acquire_zeroed`]
/// when the caller may read the buffer before writing every element.
///
/// A one-element buffer is not retained. Its payload is smaller than the pool
/// entry that would hold it (a `Vec` header plus a slot in the bin), so
/// retaining it costs more than it saves, and the producers that allocate one
/// on every run do not check one out: an inline scalar `Constant` is uploaded
/// through the CPU engine as a fresh one-element `Vec`, then reaches the pool
/// on release. Because nothing ever asks the pool for that
/// capacity, each prepared run would add another retained buffer
/// (tensor4all/tenferro-rs#2759). Dropping one-element buffers keeps live
/// memory flat across repeated runs; larger buffers still reuse as before.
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

#[derive(Debug)]
struct SharedPool {
    state: Mutex<PoolState>,
    /// Mirror of `PoolState::max_retained_capacity_bytes`, written under the
    /// lock, so reading the bound takes no lock (#2764).
    max_retained: std::sync::atomic::AtomicUsize,
}

#[derive(Debug)]
struct PoolState {
    f64_pool: TypedPool<f64>,
    f32_pool: TypedPool<f32>,
    i32_pool: TypedPool<i32>,
    i64_pool: TypedPool<i64>,
    bool_pool: TypedPool<bool>,
    c64_pool: TypedPool<Complex64>,
    c32_pool: TypedPool<Complex32>,
    retained_capacity_bytes: usize,
    max_retained_capacity_bytes: usize,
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

    /// Return a buffer to the typed pool for later reuse.
    ///
    /// Zero-capacity buffers are ignored.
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

pub(crate) mod private {
    use std::mem::MaybeUninit;

    // INVARIANT: this sealed crate-private trait is the only implementation
    // boundary for tracked guard tokens; it is not part of the public API.
    #[allow(private_interfaces)]
    pub trait Sealed {
        /// Checks out uninitialized storage with an exact cleanup token.
        ///
        /// # Errors
        /// Returns `Error::Validation` if retained-capacity byte accounting
        /// overflows, or `Error::BackendSource` if fresh allocation fails.
        fn pool_acquire_uninit_tracked(
            pool: &mut super::BufferPool,
            len: usize,
        ) -> crate::Result<(Vec<MaybeUninit<Self>>, super::UninitCheckoutToken)>
        where
            Self: Sized;
        fn pool_finish_recycled(
            pool: &mut super::BufferPool,
            checkout: super::UninitCheckoutToken,
        ) -> std::sync::Weak<dyn tenferro_tensor::HostBufferRecycler<Self>>
        where
            Self: Sized;
    }
}

const EXACT_BUCKET_LIMIT: usize = 16;
const SUB_BIN_BITS: usize = 2;
const SUB_BINS_PER_POW2: usize = 1 << SUB_BIN_BITS;
const NUM_BUCKETS: usize = 256;
const BITMAP_WORDS: usize = NUM_BUCKETS / 64;

/// Map a buffer capacity to its monotonic size-class bucket index in `0..NUM_BUCKETS`.
///
/// Capacities `0..16` map 1:1 to exact buckets `0..16`. Larger capacities use
/// 4 linear sub-bins per power of two, giving at most 25% width per bucket and
/// covering every `usize` without clamping on 32- and 64-bit targets.
#[inline]
pub(crate) fn bucket_index(cap: usize) -> usize {
    if cap < EXACT_BUCKET_LIMIT {
        return cap;
    }
    let exp = (usize::BITS - 1 - cap.leading_zeros()) as usize;
    let sub = (cap >> (exp - SUB_BIN_BITS)) & (SUB_BINS_PER_POW2 - 1);
    EXACT_BUCKET_LIMIT + (exp - 4) * SUB_BINS_PER_POW2 + sub
}

#[derive(Debug)]
struct TypedPool<T> {
    non_empty: [u64; BITMAP_WORDS],
    buckets: Box<[Vec<Vec<T>>; NUM_BUCKETS]>,
    count: usize,
}

impl<T> TypedPool<T> {
    fn new() -> Self {
        Self {
            non_empty: [0; BITMAP_WORDS],
            buckets: Box::new(std::array::from_fn(|_| Vec::new())),
            count: 0,
        }
    }

    #[inline]
    fn push(&mut self, buf: Vec<T>) {
        let idx = bucket_index(buf.capacity());
        self.buckets[idx].push(buf);
        self.non_empty[idx >> 6] |= 1u64 << (idx & 63);
        self.count += 1;
    }

    #[inline]
    fn next_non_empty_bucket(&self, start: usize) -> Option<usize> {
        if start >= NUM_BUCKETS {
            return None;
        }
        let word_idx = start >> 6;
        let bit_idx = start & 63;
        let masked = self.non_empty[word_idx] & (!0u64 << bit_idx);
        if masked != 0 {
            return Some((word_idx << 6) | (masked.trailing_zeros() as usize));
        }
        for (w, &word) in self.non_empty.iter().enumerate().skip(word_idx + 1) {
            if word != 0 {
                return Some((w << 6) | (word.trailing_zeros() as usize));
            }
        }
        None
    }

    #[inline]
    fn pop_from_bucket(&mut self, idx: usize) -> Option<Vec<T>> {
        let bucket = &mut self.buckets[idx];
        let buf = bucket.pop()?;
        self.count -= 1;
        if bucket.is_empty() {
            self.non_empty[idx >> 6] &= !(1u64 << (idx & 63));
        }
        Some(buf)
    }

    #[inline]
    fn take_min_at_least(&mut self, idx: usize, min_cap: usize) -> Option<Vec<T>> {
        if idx < EXACT_BUCKET_LIMIT {
            return self.pop_from_bucket(idx);
        }
        let bucket = &mut self.buckets[idx];
        if bucket.is_empty() {
            return None;
        }
        if bucket.len() == 1 {
            return if bucket[0].capacity() >= min_cap {
                self.pop_from_bucket(idx)
            } else {
                None
            };
        }
        // Scan from the back so equal-capacity ties reuse the most recently
        // released buffer (LIFO hot-buffer discipline).
        let mut best_pos: Option<(usize, usize)> = None;
        for (pos, buf) in bucket.iter().enumerate().rev() {
            let cap = buf.capacity();
            if cap >= min_cap && best_pos.is_none_or(|(_, best_cap)| cap < best_cap) {
                best_pos = Some((pos, cap));
                if cap == min_cap {
                    break;
                }
            }
        }
        let (pos, _) = best_pos?;
        let buf = if pos + 1 == bucket.len() {
            bucket.pop()?
        } else {
            bucket.swap_remove(pos)
        };
        self.count -= 1;
        if bucket.is_empty() {
            self.non_empty[idx >> 6] &= !(1u64 << (idx & 63));
        }
        Some(buf)
    }

    #[inline]
    fn take_best_fit(&mut self, len: usize) -> Option<Vec<T>> {
        if len == 0 || self.count == 0 {
            return None;
        }
        let b0 = bucket_index(len);
        if (self.non_empty[b0 >> 6] & (1u64 << (b0 & 63))) != 0 {
            if let Some(buf) = self.take_min_at_least(b0, len) {
                return Some(buf);
            }
        }
        let next = self.next_non_empty_bucket(b0 + 1)?;
        self.take_min_at_least(next, 0)
    }

    #[inline]
    fn len(&self) -> usize {
        self.count
    }

    fn clear(&mut self) {
        for (w, slot) in self.non_empty.iter_mut().enumerate() {
            let mut word = *slot;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                self.buckets[(w << 6) | bit].clear();
                word &= word - 1;
            }
            *slot = 0;
        }
        self.count = 0;
    }

    fn evict_one(&mut self) -> Option<usize> {
        let idx = self.next_non_empty_bucket(0)?;
        let bucket = &mut self.buckets[idx];
        let (pos, _) = bucket
            .iter()
            .enumerate()
            .min_by_key(|(_, buf)| buf.capacity())?;
        let buf = if pos + 1 == bucket.len() {
            bucket.pop()?
        } else {
            bucket.swap_remove(pos)
        };
        self.count -= 1;
        if bucket.is_empty() {
            self.non_empty[idx >> 6] &= !(1u64 << (idx & 63));
        }
        Some(buf.capacity().saturating_mul(size_of::<T>()))
    }

    fn smallest_candidate(&self, kind: TypedPoolKind) -> Option<(usize, TypedPoolKind)> {
        let idx = self.next_non_empty_bucket(0)?;
        let min_cap = self.buckets[idx].iter().map(Vec::capacity).min()?;
        Some((min_cap.saturating_mul(size_of::<T>()), kind))
    }

    #[cfg(test)]
    fn active_bucket_count(&self) -> usize {
        self.non_empty
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    #[cfg(test)]
    fn bitmap_mismatch_count(&self) -> usize {
        let mut mismatches = 0;
        for (i, bucket) in self.buckets.iter().enumerate() {
            let bit_set = ((self.non_empty[i >> 6] >> (i & 63)) & 1) != 0;
            if bit_set != !bucket.is_empty() {
                mismatches += 1;
            }
        }
        mismatches
    }

    #[cfg(test)]
    fn get(&self, cap: &usize) -> Option<&Vec<Vec<T>>> {
        let idx = bucket_index(*cap);
        let bucket = &self.buckets[idx];
        (!bucket.is_empty()).then_some(bucket)
    }
}

#[derive(Clone, Copy)]
enum TypedPoolKind {
    F64,
    F32,
    I32,
    I64,
    Bool,
    C64,
    C32,
}

macro_rules! impl_pool_scalar {
    ($ty:ty, $field:ident, $zero:expr) => {
        // INVARIANT: this implementation is reachable only through the sealed
        // crate-private helper and cannot be named by sibling crates.
        #[allow(private_interfaces)]
        impl private::Sealed for $ty {
            fn pool_acquire_uninit_tracked(
                pool: &mut BufferPool,
                len: usize,
            ) -> crate::Result<(Vec<MaybeUninit<Self>>, UninitCheckoutToken)> {
                let mut state = lock_pool(&pool.state);
                let pool = &mut *state;
                match pool.$field.take_best_fit(len) {
                    Some(buf) => {
                        let cap = buf.capacity();
                        let bytes = cap.checked_mul(size_of::<Self>()).ok_or_else(|| {
                            crate::Error::invalid_argument(
                                "pooled_uninit_output",
                                "length",
                                "pool capacity byte length overflow",
                            )
                        })?;
                        pool.retained_capacity_bytes -= bytes;
                        let mut buf = ManuallyDrop::new(buf);
                        // SAFETY: MaybeUninit<Self> has the same layout as Self and len <= cap.
                        let buf = unsafe { Vec::from_raw_parts(buf.as_mut_ptr().cast(), len, cap) };
                        Ok((
                            buf,
                            UninitCheckoutToken::Reused {
                                actual_capacity: cap,
                            },
                        ))
                    }
                    None => {
                        let mut buf = Vec::new();
                        buf.try_reserve_exact(len).map_err(|err| {
                            crate::Error::backend_source("pooled_uninit_output", err)
                        })?;
                        // SAFETY: every bit pattern is valid for MaybeUninit.
                        unsafe { buf.set_len(len) };
                        let actual_capacity = buf.capacity();
                        Ok((buf, UninitCheckoutToken::Fresh { actual_capacity }))
                    }
                }
            }

            fn pool_finish_recycled(
                pool: &mut BufferPool,
                checkout: UninitCheckoutToken,
            ) -> Weak<dyn HostBufferRecycler<Self>> {
                let _ = checkout;
                let owner: Arc<dyn HostBufferRecycler<Self>> = pool.state.clone();
                Arc::downgrade(&owner)
            }
        }

        impl PoolScalar for $ty {
            fn pool_zero() -> Self {
                $zero
            }

            fn pool_acquire_zeroed(pool: &mut BufferPool, len: usize) -> Vec<Self> {
                let mut state = lock_pool(&pool.state);
                let pool = &mut *state;
                match pool.$field.take_best_fit(len) {
                    Some(mut buf) => {
                        pool.retained_capacity_bytes = pool
                            .retained_capacity_bytes
                            .saturating_sub(buf.capacity().saturating_mul(size_of::<Self>()));
                        buf.resize(len, Self::pool_zero());
                        buf.fill(Self::pool_zero());
                        buf
                    }
                    None => vec![Self::pool_zero(); len],
                }
            }

            fn pool_release(pool: &mut BufferPool, buf: Vec<Self>) {
                pool.state.recycle(buf);
            }
        }

        impl HostBufferRecycler<$ty> for SharedPool {
            fn recycle(&self, buf: Vec<$ty>) {
                let mut state = lock_pool(self);
                let pool = &mut *state;
                let cap = buf.capacity();
                // One-element buffers are per-call scratch, not a reusable
                // working set: the pool entry costs more than the element it
                // would hold, and no checkout path ever asks for it in a
                // program whose constants are scalars (#2759). See the
                // `BufferPool` docs.
                if cap > 1 {
                    pool.retained_capacity_bytes = pool
                        .retained_capacity_bytes
                        .saturating_add(cap.saturating_mul(size_of::<$ty>()));
                    pool.$field.push(buf);
                    pool.enforce_retention_limit();
                }
            }
        }
    };
}

impl_pool_scalar!(f64, f64_pool, 0.0);
impl_pool_scalar!(f32, f32_pool, 0.0);
impl_pool_scalar!(i32, i32_pool, 0);
impl_pool_scalar!(i64, i64_pool, 0);
// The pool has a slot for every dtype in every build. A slot is storage, not a kernel: the index,
// mask and real-part types (and the `tenferro-fft` / `tenferro-einsum` kernels, which forward the
// features but do not gate their own code in phase 1) allocate them whatever `dtype-*` is on.
// Comparisons and masks produce `bool` whatever dtype features are on.
impl_pool_scalar!(bool, bool_pool, false);
impl_pool_scalar!(Complex64, c64_pool, Complex64::new(0.0, 0.0));
impl_pool_scalar!(Complex32, c32_pool, Complex32::new(0.0, 0.0));

impl BufferPool {
    pub(crate) fn checkout_handle(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
        }
    }

    /// Number of non-empty size-class buckets across all typed pools.
    #[cfg(test)]
    pub(crate) fn bin_count(&self) -> usize {
        let state = lock_pool(&self.state);
        state.f64_pool.active_bucket_count()
            + state.f32_pool.active_bucket_count()
            + state.i32_pool.active_bucket_count()
            + state.i64_pool.active_bucket_count()
            + state.bool_pool.active_bucket_count()
            + state.c64_pool.active_bucket_count()
            + state.c32_pool.active_bucket_count()
    }

    /// Number of buckets whose `non_empty` bit disagrees with `!bucket.is_empty()`.
    ///
    /// Bitmask-indexed buckets clear their bit immediately on becoming empty,
    /// so this is always zero when the bitmask invariant holds.
    #[cfg(test)]
    pub(crate) fn empty_bin_count(&self) -> usize {
        let state = lock_pool(&self.state);
        state.f64_pool.bitmap_mismatch_count()
            + state.f32_pool.bitmap_mismatch_count()
            + state.i32_pool.bitmap_mismatch_count()
            + state.i64_pool.bitmap_mismatch_count()
            + state.bool_pool.bitmap_mismatch_count()
            + state.c64_pool.bitmap_mismatch_count()
            + state.c32_pool.bitmap_mismatch_count()
    }

    /// Create an empty typed buffer pool.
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

    /// Create an empty typed buffer pool with a specific retention cap.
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
                max_retained: std::sync::atomic::AtomicUsize::new(max_retained_capacity_bytes),
                state: Mutex::new(PoolState {
                    f64_pool: TypedPool::new(),
                    f32_pool: TypedPool::new(),
                    i32_pool: TypedPool::new(),
                    i64_pool: TypedPool::new(),
                    bool_pool: TypedPool::new(),
                    c64_pool: TypedPool::new(),
                    c32_pool: TypedPool::new(),
                    retained_capacity_bytes: 0,
                    max_retained_capacity_bytes,
                }),
            }),
        }
    }

    /// Create an empty typed buffer pool without a retention cap.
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

    /// Maximum retained typed host-buffer capacity in bytes.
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
        self.state
            .max_retained
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Update the maximum retained typed host-buffer capacity in bytes.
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
        let mut state = lock_pool(&self.state);
        state.max_retained_capacity_bytes = max_retained_capacity_bytes;
        self.state.max_retained.store(
            max_retained_capacity_bytes,
            std::sync::atomic::Ordering::Release,
        );
        state.enforce_retention_limit();
    }

    /// Number of retained buffers across all typed pools.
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

    /// Total retained typed host-buffer capacity in bytes.
    ///
    /// This counts capacity that is still live in the pool. The operating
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
        let state = lock_pool(&self.state);
        BufferPoolStats {
            buffers: state.f64_pool.len()
                + state.f32_pool.len()
                + state.i32_pool.len()
                + state.i64_pool.len()
                + state.bool_pool.len()
                + state.c64_pool.len()
                + state.c32_pool.len(),
            capacity_bytes: state.retained_capacity_bytes,
        }
    }

    /// Return cache-style stats for the buffers retained by this pool.
    ///
    /// `entries` is the number of retained buffers, and `retained_bytes` is the
    /// total retained vector capacity in bytes.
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
        let stats = self.stats();
        CacheStats {
            entries: stats.buffers,
            retained_bytes: stats.capacity_bytes,
            hits: 0,
            misses: 0,
            evictions: 0,
            clears: 0,
        }
    }

    /// Acquire a typed vector with length 0 and at least `cap` capacity.
    ///
    /// Returned buffers come from the typed pool when possible and are ready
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

        let (data, _checkout) = <T as private::Sealed>::pool_acquire_uninit_tracked(self, cap)
            .expect("validated typed pool capacity must be acquirable");
        let mut data = ManuallyDrop::new(data);
        let ptr = data.as_mut_ptr().cast::<T>();
        let capacity = data.capacity();
        // SAFETY: `MaybeUninit<T>` and `T` have identical layouts, and the
        // returned vector has length zero, so no element is read before push.
        unsafe { Vec::from_raw_parts(ptr, 0, capacity) }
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

    /// Whether all typed pools are empty.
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
    /// This releases the vectors owned by the pool. The process allocator may
    /// still keep freed pages mapped for reuse, so operating-system RSS is not
    /// guaranteed to fall immediately.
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
        let mut state = lock_pool(&self.state);
        state.clear();
    }
}

// INVARIANT: no user callback or tensor destructor runs under this lock; it
// protects only scalar Vec bins and their accounting, never execution admission.
fn lock_pool(state: &SharedPool) -> MutexGuard<'_, PoolState> {
    state
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl PoolState {
    fn clear(&mut self) {
        self.f64_pool.clear();
        self.f32_pool.clear();
        self.i32_pool.clear();
        self.i64_pool.clear();
        self.bool_pool.clear();
        self.c64_pool.clear();
        self.c32_pool.clear();
        self.retained_capacity_bytes = 0;
    }

    fn enforce_retention_limit(&mut self) {
        while self.retained_capacity_bytes > self.max_retained_capacity_bytes {
            let Some(evicted_bytes) = self.evict_smallest_retained_buffer() else {
                self.retained_capacity_bytes = 0;
                return;
            };
            if evicted_bytes == 0 {
                if self.retained_capacity_bytes == 0 {
                    self.retained_capacity_bytes = 0;
                    return;
                }
                continue;
            }
            self.retained_capacity_bytes =
                self.retained_capacity_bytes.saturating_sub(evicted_bytes);
        }
    }

    fn evict_smallest_retained_buffer(&mut self) -> Option<usize> {
        let candidates = [
            self.f64_pool.smallest_candidate(TypedPoolKind::F64),
            self.f32_pool.smallest_candidate(TypedPoolKind::F32),
            self.i32_pool.smallest_candidate(TypedPoolKind::I32),
            self.i64_pool.smallest_candidate(TypedPoolKind::I64),
            self.bool_pool.smallest_candidate(TypedPoolKind::Bool),
            self.c64_pool.smallest_candidate(TypedPoolKind::C64),
            self.c32_pool.smallest_candidate(TypedPoolKind::C32),
        ];
        let (_, kind) = candidates
            .into_iter()
            .flatten()
            .min_by_key(|(bytes, _)| *bytes)?;
        match kind {
            TypedPoolKind::F64 => self.f64_pool.evict_one(),
            TypedPoolKind::F32 => self.f32_pool.evict_one(),
            TypedPoolKind::I32 => self.i32_pool.evict_one(),
            TypedPoolKind::I64 => self.i64_pool.evict_one(),
            TypedPoolKind::Bool => self.bool_pool.evict_one(),
            TypedPoolKind::C64 => self.c64_pool.evict_one(),
            TypedPoolKind::C32 => self.c32_pool.evict_one(),
        }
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

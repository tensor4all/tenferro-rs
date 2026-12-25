# DLPack interop for CUDA tensors (issue #2815)

## Status

Import is implemented: the runtime layer in `t4a-cuda-runtime` 0.1.3, the
`tenferro-gpu` import in `crates/tenferro-gpu/src/cuda/dlpack.rs`, and eager
leaves in `tenferro-ad`. Export (`export_dlpack`, `export_dlpack_owned`,
`ConsumerSync`), the legacy unversioned descriptor and writable borrows are
deferred; the sections that describe them are design only.

Where the implementation is simpler than the first design, this document gives
the implemented form:

- `StorageIdentity` has no `origin` field. The runtime's own
  `Buffer::is_read_only` says whether an allocation is foreign, so
  `CudaStorage::is_read_only` cannot disagree with it.
- The identity table keys on the reported base and is checked against the
  runtime's borrow record; see [Identity](#identity).
- `ForeignLease::outstanding` is the count of the whole allocation, not of one
  import; see [The caller's mutation contract](#the-callers-mutation-contract).
- `DlpackImportError::InvalidShape` carries a `reason`.
- Only the DLPack constants an import can accept are defined.

## Scope

### Goal

A contiguous device allocation owned by another library (a CUDA.jl `CuArray`, a
PyTorch or JAX array) is used as a tenferro tensor and as an eager AD leaf
without a device-to-device copy and without a fresh tenferro allocation, while
on-demand host download (`Array(t)` / `download_tensor`) continues to work. The
reverse direction exports a tenferro CUDA tensor to such a library without a
copy.

The boundary format is DLPack (`DLManagedTensorVersioned`, DLPack 1.x). The
managed tensor carries the pointer, device, dtype, shape, strides, byte offset,
an owner context and a deleter, so the owner and lifetime contract across
languages is the standard DLPack contract rather than a tenferro-specific
handle.

### Out of scope

- No `0.12` backport; this work targets `0.13`.
- No dependency on CUDA.jl, PyTorch, JAX, or any external DLPack crate;
  `tenferro-gpu` defines the `#[repr(C)]` DLPack ABI structs directly.
- No new CUDA kernels and no AD rule changes.
- No writable borrows inside tenferro (gradient out-parameters, `_into`
  destinations on foreign memory, in-place optimizer updates inside tenferro).
  Downstream bridges keep the existing D2D gradient copy until a separate
  writable-borrow design lands; see [Read-only borrows](#read-only-borrows).
- No `tenferro-capi` C wrapper symbols (`tfe_tensor_*_from_dlpack` /
  `tfe_tensor_*_to_dlpack` from [capi.md](./capi.md)); that crate does not
  exist in the workspace yet. Downstream Rust bridges (such as
  `Tenferro.jl/deps/rust`) link `tenferro-gpu` directly and cross the C ABI via
  `DLManagedTensorVersioned`, and a future `tenferro-capi` will wrap the same
  entry points.
- No host (`kDLCPU`), CUDA host-pinned (`kDLCUDAHost`), CUDA managed
  (`kDLCUDAManaged`), ROCm (`kDLROCM`), or Metal (`kDLMetal`) import in this
  design. Host borrowing already exists through `TypedTensorView::from_slice`;
  other GPU backends are separate follow-ups.
- No implicit copies, layout conversions, or cross-device transfers. Compact
  row-major (PyTorch default) and strided views are rejected with a typed
  error; importing compact row-major as an axis-reversed view is a later
  extension.
- No CUDA IPC / cross-process handle import (same-process CUDA primary context
  only) and no replacing tenferro's pool allocator with an external allocator.

## Where the work lands

| layer | crate | change |
|---|---|---|
| allocation | `t4a-cuda-runtime` (t4a-gpu-backend) | foreign `Buffer` that never frees, `Arc<AllocInner>` cycle-free export sharing, validated `import_foreign`, opaque `ReadyOn` external stream ordering, stream-ordered retirement and owner release, origin-aware quarantine, `cuPointerGetAttribute` in `REQUIRED_SYMBOLS`, separate foreign stats |
| storage and ABI | `tenferro-gpu` | `#[repr(C)]` DLPack 1.x ABI structs, `DlpackTensor`, opaque `ConsumerSync`, `CudaEngine` import/export, per-runtime identity table, `CudaStorage::is_read_only` and write-path checks |
| tensor core | `tenferro-tensor` | `BackendStorage::is_read_only`, `Error::ReadOnlyStorage { op }` (`ErrorKind::RuntimeState`), `HostAccessError::ReadOnlyStorage` (for host-mappable backends), write-path refusal without copy |
| eager AD | `tenferro-ad` | `read_is_engine_ready` and `StagedInputs` accept compact same-runtime CUDA tensors without copying in `EagerSession` (phase 0) |

The runtime change is required. Today a `t4a_cuda_runtime::Buffer` can only be
created by the runtime's allocator (`Buffer::from_parts` is `pub(crate)`), its
drop always enqueues `cuMemFreeAsync` through `Domain::release`, and every
launch takes device pointers only through `Arg::DevicePtr(&Buffer)` or
`RawScope::register(&Buffer)`, both of which check `Arc::ptr_eq` against the
runtime's `Domain`. A tenferro-side storage that bypassed `Buffer` would have
to bypass both launch paths; a foreign `Buffer` keeps both launch paths and
`RawScope::register` unchanged.

## Runtime layer: foreign buffers

### Allocation kinds

`Buffer` splits allocation ownership from domain ownership so export retirement
never forms an `Arc` cycle with `Domain`:

```rust
struct AllocInner {
    ptr: CUdeviceptr,
    bytes: usize,
    origin: AllocOrigin,
}

// Buffer holds `(Arc<AllocInner>, Arc<Domain>)`. `AllocInner` holds NO
// `Arc<Domain>`, so external-retirement records inside `Domain` can retain
// `Arc<AllocInner>` without creating a reference cycle.

enum AllocOrigin {
    /// Allocated by this domain's pool or its `DeviceAllocator` path; final
    /// release returns it through that owner's free path (`cuMemFreeAsync` for
    /// pool allocations) and the allocation is accounted as owned bytes.
    Owned,
    /// Owned by another library; drop never frees the pointer, never returns it
    /// to the pool or `DeviceAllocator` reuse lists, and never counts it as
    /// owned bytes.
    Foreign(Arc<ForeignAllocation>),
}

pub struct ForeignAllocation {
    base: u64,           // CU_POINTER_ATTRIBUTE_RANGE_START_ADDR (0 if empty)
    range_bytes: usize,  // CU_POINTER_ATTRIBUTE_RANGE_SIZE (0 if empty)
    owner: Mutex<Option<Box<dyn ForeignOwner>>>,
    released: Arc<AtomicBool>,
}

pub trait ForeignOwner: Send {
    /// Called at most once, after every launch that read the memory has
    /// completed, never on a CUDA driver callback thread. Runs on a host
    /// thread inside a runtime call while `Runtime` is alive (or on the thread
    /// dropping the last `Arc<Domain>` if a foreign buffer or exported capsule
    /// outlives `Runtime`).
    fn release(self: Box<Self>);
}
```

A foreign `Buffer` carries the slice `(ptr, bytes)` (where `ptr` is the device
pointer and `bytes` is the tensor's byte span) while `ForeignAllocation`
records the enclosing driver range `(base, range_bytes)`. Launch arguments and
transfers read `[ptr, ptr + bytes)`, while identity and overlap use `base`.
`Buffer::is_unique(&self) -> bool` checks `Arc::strong_count(&self.inner) == 1`
(narrowing write/owning-export authority whenever a read-only export or pending
external-retirement record shares `AllocInner`).

A foreign `Buffer` belongs to the importing runtime's `Domain`, so the
`ForeignDomain` checks in `RawScope::register` and `checked_device_ptr` pass
unchanged. `RawScope::register` registers the foreign buffer for the duration
of a launch without touching its owner; write-only registration is refused at
the `tenferro-gpu` layer (see [Read-only borrows](#read-only-borrows)).

### Import, validation, and errors

Phase 1 adds `cuPointerGetAttribute` to `REQUIRED_SYMBOLS` in
`t4a-cuda-runtime/src/context.rs` so missing-symbol probing reports a typed
`Unsupported` error at runtime initialization rather than failing lazily on
first import.

```rust
impl Runtime {
    /// # Safety
    /// If `bytes > 0`, `ptr..ptr + bytes` must remain valid device memory until
    /// `owner.release` is called.
    pub unsafe fn import_foreign<O: ForeignOwner + 'static>(
        &self,
        ptr: u64,
        bytes: usize,
        align: usize,
        ready: ReadyOn,
        owner: O,
    ) -> Result<(Buffer, Arc<ForeignAllocation>), ForeignImportRejected<O>>;
}

/// A rejected runtime import returns the unconsumed `owner` without calling
/// `owner.release` and without boxing it. Implements a summary `Debug` without
/// requiring `O: Debug` or exposing internal pointer state.
pub struct ForeignImportRejected<O> {
    pub error: ForeignImportError,
    pub owner: O,
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ForeignImportError {
    NullPointer,
    InvalidPointer,
    NotDeviceMemory { memory_type: u32 },
    DeviceMismatch { expected: usize, found: i32 },
    ContextMismatch,
    OutOfRange { ptr: u64, bytes: usize, base: u64, range_bytes: usize },
    InvalidAlignment { align: usize },
    Misaligned { ptr: u64, align: usize },
    Closed,
    Broken { detail: String },
    Driver { context: &'static str, #[source] source: DriverError },
}
```

On failure, `import_foreign` returns `Err(ForeignImportRejected { error, owner })`
before boxing `owner`, without invoking `owner.release` or dropping `owner`,
and without touching `ready`, so `CudaEngine` hands the unconsumed
`DlpackTensor` directly back to the caller inside `ImportRejected`.

Validation runs before any `ReadyOn` synchronization or `Buffer` construction:

| check | query / rule | error |
|---|---|---|
| runtime state | domain is open and healthy | `Closed` / `Broken { detail }` |
| alignment validity | `align > 0 && align.is_power_of_two()` (matching `validate_alignment` in `t4a-cuda-runtime/src/runtime.rs`) | `InvalidAlignment { align }` |
| empty tensor (`bytes == 0`) | skip driver pointer queries (`ptr` may be `0`) and skip `ReadyOn` waits; record `base = 0, range_bytes = 0`; still retire `owner` on drop | — |
| non-null (`bytes > 0`) | `ptr != 0` | `NullPointer` |
| registered pointer | `cuPointerGetAttribute` succeeds (not `CUDA_ERROR_INVALID_VALUE`) | `InvalidPointer` |
| device memory | `CU_POINTER_ATTRIBUTE_MEMORY_TYPE == CU_MEMORYTYPE_DEVICE` (rejects host, pinned, and managed/unified memory) | `NotDeviceMemory { memory_type }` |
| device | `CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL == runtime.device_ordinal()` (comparing as `i32` / checked `usize`) | `DeviceMismatch { expected, found }` |
| context | `CU_POINTER_ATTRIBUTE_CONTEXT == runtime primary context`, or the [pooled-pointer evidence](#pooled-pointer-context-evidence) when the attribute is null | `ContextMismatch` |
| range | `ptr >= base` and `ptr.checked_add(bytes as u64) <= base.checked_add(range_bytes as u64)` | `OutOfRange { .. }` |
| alignment | `ptr % align as u64 == 0` (`tenferro-gpu` passes `align = size_of::<T>().max(16)`) | `Misaligned { ptr, align }` |

#### Pooled-pointer context evidence

Stream-ordered allocations (`cuMemAllocAsync`, CUDA.jl's default pool) may
report a null `CU_POINTER_ATTRIBUTE_CONTEXT` while still belonging to the
same-process primary context. The #2815 decision accepts that path only when
these checks hold together:

- `CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE` is non-null;
- `CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL` equals the runtime's device ordinal;
- `cuMemPoolGetAccess` reports `PROT_READWRITE` for that device;
- the range, alignment, device and lifetime checks in the table above are
  unchanged.

Conflicting evidence (a non-null context that differs from the primary
context, or pool evidence that fails a check) is rejected with
`ContextMismatch`. `ReadyOn::from_raw_stream` and `ReadyOn::from_raw_event`
still verify the stream/event context with `cuStreamGetCtx`;
`ReadyOn::synchronized()` is accepted under the pool evidence because it is the
caller's assertion that the producer has completed. The recorded assumption is
that a non-null pool handle plus readable device access is evidence for the
same-process primary context; a producer on a non-primary context needs a
separate path.

`ptr >= base` with `ptr + bytes <= base + range_bytes` is allowed at the driver
query layer even when DLPack `byte_offset == 0`, because stream-ordered memory
pools (`cuMemAllocAsync`, CUDA.jl, PyTorch caching allocators) may return an
enclosing slab base from `CU_POINTER_ATTRIBUTE_RANGE_START_ADDR` while the
individual allocation starts inside the slab. The identity map keys on `base`
so two allocations sharing a slab are conservatively recognized as potentially
aliasing. At the DLPack layer, v1 rejects non-zero `dl_tensor.byte_offset` and
non-compact/strided views before `import_foreign` is called (matching #2815's
requirement to reject offset and strided views). For CUDA.jl's
stream-ordered pool `RANGE_START_ADDR` was measured to be the individual
allocation (#2815).

### Ordering at import

Raw CUDA stream and event handles are wrapped in an opaque `ReadyOn` value
whose raw-handle constructors are `unsafe`, so safe `CudaEngine` methods cannot
be handed arbitrary integers from safe Rust:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadyOn {
    // private inner enum: Synchronized | Stream(u64) | Event(u64)
}

impl ReadyOn {
    /// The caller has synchronized the producer; nothing to wait for.
    pub const fn synchronized() -> Self;

    /// Record an event on this foreign `CUstream` and make the runtime stream
    /// wait on it (`cuStreamWaitEvent`). Stream handle `0` denotes the CUDA
    /// legacy default stream.
    ///
    /// # Safety
    /// `stream` must be `0` or a valid `CUstream` usable in the importing
    /// runtime's primary context for the duration of the import call, and all
    /// producer writes to the imported memory must be ordered on or completed
    /// before `stream`.
    pub unsafe fn from_raw_stream(stream: u64) -> Self;

    /// Make the runtime stream wait on this foreign `CUevent`
    /// (`cuStreamWaitEvent`).
    ///
    /// # Safety
    /// `event` must be a valid `CUevent` usable in the importing runtime's
    /// primary context for the duration of the import call, and all producer
    /// writes to the imported memory must have been recorded before `event`.
    pub unsafe fn from_raw_event(event: u64) -> Self;
}
```

`ReadyOn::from_raw_stream` and `ReadyOn::from_raw_event` issue
`cuStreamWaitEvent` on the runtime's single stream (using `CtxScope`), so the
producer's pending writes complete before any tenferro launch reads the memory,
with no host synchronization. On validation rejection or empty tensors
(`bytes == 0`), `ReadyOn` is ignored and no CUDA stream/event call is issued. A
first caller-side integration may pass `ReadyOn::synchronized()` after
synchronizing at the boundary; `ReadyOn::from_raw_stream` is the steady-state
zero-sync path.

### Release, stream-ordered, and fail-closed quarantine

Dropping the last `Arc<AllocInner>` for a foreign `Buffer` never calls
`cuMemFreeAsync` and never calls `owner.release` synchronously: launches that
read the memory may still be queued on the runtime stream. Instead, release
activates the primary context via `CtxScope`, records an event on the runtime
stream, and pushes `(event, Arc<ForeignAllocation>)` onto the domain's
foreign-retirement queue (holding no `Arc<Domain>`).

At every poll point — any runtime entry, `checkpoint`, `synchronize`, or
`Domain::drop` (which synchronizes the stream first) — the domain drains
completed events. When a foreign-retirement entry's event has completed and
that entry holds the last strong `Arc<ForeignAllocation>`, the drain loop:

1. takes and invokes `owner.release()` on the calling thread while still
   holding that `Arc<ForeignAllocation>`,
2. stores `alloc.released.store(true, Ordering::Release)` only **after**
   `owner.release()` returns, and
3. drops the `Arc<ForeignAllocation>`.

`release` therefore:

- never runs before every tenferro launch reading the memory has completed,
- never runs on a CUDA driver callback thread, and
- runs on a host thread inside a runtime call while `Runtime` is alive (so a
  Julia owner may safely release a GC root from `release`). If a foreign
  `Buffer` or exported capsule outlives `Runtime`, final teardown runs inside
  `Domain::drop` on the thread that drops the last `Arc<Domain>`.

**Fail-closed quarantine and `copy_between`.** If the domain is already marked
`broken`, or if `CtxScope`, `cuEventCreate`, or `cuEventRecord` fails while
retiring a foreign `Buffer`, the domain marks itself `broken` and quarantines
the `Arc<ForeignAllocation>` without invoking `owner.release()` (leaving
`ForeignLease::released() == false`). Likewise, `Domain::quarantine` in
`t4a-cuda-runtime/src/memory.rs` and error paths in `copy_between`
(`t4a-cuda-runtime/src/transfer.rs`) must distinguish `AllocOrigin::Owned` from
`AllocOrigin::Foreign` (e.g., separate `quarantined_pool` and
`quarantined_foreign` lists) so `Domain::drop` **never** passes a foreign
pointer to `drv::free_sync(ptr)` (`cuMemFree`). A quarantined foreign
allocation is released only if completion is later proven (clean, non-broken
`Domain::drop` after `cuStreamSynchronize`) and otherwise leaked rather than
freed or prematurely released.

### Accounting

Foreign allocations are not pool allocations: they are excluded from
`live_allocations`, `live_bytes`, and the pool release threshold (#2706), and
are reported separately in `Stats::foreign_live` and
`Stats::foreign_live_bytes`.

## C ABI surface (`tenferro-gpu::cuda::dlpack`)

### DLPack 1.x `#[repr(C)]` types and constants

`tenferro_gpu::cuda::dlpack` defines exact `#[repr(C)]` mirrors of the DLPack
1.0 C header (`dlpack.h`) with no external crate dependency:

```rust
use std::ffi::c_void;

pub const DLPACK_MAJOR_VERSION: u32 = 1;
pub const DLPACK_MINOR_VERSION: u32 = 0;

pub const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 1 << 0;
pub const DLPACK_FLAG_BITMASK_IS_COPIED: u64 = 1 << 1;
pub const DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED: u64 = 1 << 2;

// DLDeviceType values (i32)
pub const K_DL_CPU: i32 = 1;
pub const K_DL_CUDA: i32 = 2;
pub const K_DL_CUDA_HOST: i32 = 3;
pub const K_DL_METAL: i32 = 8;
pub const K_DL_ROCM: i32 = 10;
pub const K_DL_ROCM_HOST: i32 = 11;
pub const K_DL_CUDA_MANAGED: i32 = 13;

// DLDataTypeCode values (u8)
pub const K_DL_INT: u8 = 0;
pub const K_DL_UINT: u8 = 1;
pub const K_DL_FLOAT: u8 = 2;
pub const K_DL_BFLOAT: u8 = 4;
pub const K_DL_COMPLEX: u8 = 5;
pub const K_DL_BOOL: u8 = 6;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DLPackVersion {
    pub major: u32,
    pub minor: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
pub struct DLManagedTensorVersioned {
    pub version: DLPackVersion,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    pub flags: u64,
    pub dl_tensor: DLTensor,
}
```

Every public type introduced by this design (`DLManagedTensorVersioned`,
`DlpackTensor`, `ImportRejected`, `ExportOwnedRejected`, `ForeignLease`,
`ForeignImportRejected`) implements `Debug` per `REPOSITORY_RULES.md` § Public
Surface Discipline, using hand-written summary `Debug` impls on FFI/handle
wrappers that never dereference device pointers or dump payloads. Note that
[capi.md](./capi.md) spells the device constants without underscores
(`KDLCPU`, `KDLCUDA`); this module uses Rust `SCREAMING_SNAKE_CASE`
(`K_DL_CPU`, `K_DL_CUDA`) with identical numeric values, to be unified when
`tenferro-capi` is implemented.

If a supported producer (such as an older `DLPack.jl`) emits the legacy
unversioned `DLManagedTensor` (`{ dl_tensor, manager_ctx, deleter }`), the same
module defines `DLManagedTensor` and an explicit `DlpackTensor::from_legacy_raw`
constructor; export always emits `DLManagedTensorVersioned` (1.0). See
[Open questions](#open-questions).

### ABI ownership, pointer lifetimes, and panic safety

- **Single `unsafe` FFI wrapper.** Following the #2815 API requirement that the
  primary public entry point takes an owner handle rather than a bare `u64`
  pointer, the raw C pointer is wrapped once, unsafely, in `DlpackTensor`, and
  raw CUDA stream/event handles are wrapped once, unsafely, in
  `ReadyOn::from_raw_stream` / `ReadyOn::from_raw_event` and
  `ConsumerSync::from_raw_stream`; all operations on `CudaEngine` are safe:

  ```rust
  /// Owns one managed DLPack tensor; dropping it calls the producer's non-null
  /// deleter. Implements summary `Debug`.
  pub struct DlpackTensor {
      raw: NonNull<DLManagedTensorVersioned>,
  }

  // SAFETY: DLPack ownership transfers across threads; the deleter may be
  // invoked from any host thread once device work is ordered.
  unsafe impl Send for DlpackTensor {}

  impl DlpackTensor {
      /// # Safety
      /// `raw` must be null (rejected with `NullManagedTensor`) or point to a
      /// valid, uniquely owned `DLManagedTensorVersioned` whose ownership moves
      /// to the returned `DlpackTensor`.
      pub unsafe fn from_raw(
          raw: *mut DLManagedTensorVersioned,
      ) -> Result<Self, DlpackImportError>;

      /// Transfer ownership back to the caller, who becomes responsible for
      /// invoking the producer's deleter.
      pub fn into_raw(self) -> *mut DLManagedTensorVersioned;
  }
  ```

  No bare `ptr: u64` constructor is added to `CudaEngine`; the low-level
  `unsafe fn Runtime::import_foreign` in `t4a-cuda-runtime` remains the only
  raw-pointer entry point, and it still requires a `ForeignOwner`.
- **`shape`, `strides`, and `data` pointers.** On import, tenferro validates
  and copies `shape` (and checks `strides`) into its own descriptor before
  returning, and never dereferences `dl_tensor.shape` or `dl_tensor.strides`
  afterwards. On export, tenferro heap-allocates the
  `DLManagedTensorVersioned`:
  - When `ndim > 0`, `manager_ctx` owns `Box<[i64]>` buffers for `shape` and
    explicit column-major `strides` (`[1, d_0, d_0*d_1, ...]`, non-null,
    matching [capi.md](./capi.md)); tenferro's deleter frees them together with
    the capsule.
  - When `ndim == 0` (scalar tensor), `dl_tensor.shape` and
    `dl_tensor.strides` are both set to `std::ptr::null_mut()` (never Rust's
    non-null dangling empty-slice pointer from `Box::<[i64]>::default()`).
  - When `bytes == 0` (zero-element tensor), `dl_tensor.data` is set to
    `std::ptr::null_mut()` (matching `t4a-cuda-runtime`'s zero-byte pointer
    `0`) and `dl_tensor.byte_offset` is `0`.
- **`deleter` contract.** A null `deleter` is representable in the C ABI
  struct, but v1 import requires a non-null deleter and rejects a descriptor
  with `deleter == None` using `DlpackImportError::MissingDeleter` before any
  runtime import (matching the #2815 decision that a missing deleter is an
  explicit error, not a silent no-op). On a rejected import, tenferro **never**
  calls `deleter` and hands the unconsumed `DlpackTensor` back in
  `ImportRejected`; dropping that returned tensor invokes its producer deleter
  only if the caller keeps and drops it. Tenferro's exported `extern "C"`
  deleter is always non-null, treats a null argument as a no-op, wraps its
  body in `std::panic::catch_unwind` so a panic never unwinds across C frames,
  and is safe to invoke from any thread (Julia finalizer, Python GC).
- **Relation to `tenferro-capi`.** This design does not add `tenferro-capi` or
  `tfe_*` C symbols. Bridges written in Rust (such as `Tenferro.jl/deps/rust`,
  which receives a `*mut DLManagedTensorVersioned` from `DLPack.jl`) call
  `DlpackTensor::from_raw` and `CudaEngine::import_dlpack` directly. When
  `tenferro-capi` ([capi.md](./capi.md)) is implemented, its `tfe_tensor_*`
  DLPack functions will wrap the same `DlpackTensor` and `CudaEngine` methods.

## `tenferro-gpu`: import, export, ownership, and lifetime

### Storage sharing model

Today `CudaBackend::Allocation` in `crates/tenferro-gpu/src/cuda/mod.rs` is a
move-only `t4a_cuda_runtime::Buffer`. With `Buffer` splitting
`(Arc<AllocInner>, Arc<Domain>)` inside `t4a-cuda-runtime` (and exposing a
crate-level read-only export ticket that clones `Arc<AllocInner>` plus
`Arc<Domain>` without creating a `Domain` reference cycle), `CudaStorage` keeps
`t4a_cuda_runtime::Buffer` and distinguishes these states:

- **Pool tensor with no active export:** runtime-owned,
  `buffer.is_unique()` (`Arc::strong_count(&alloc_inner) == 1`). Readable and
  writable in tenferro; eligible for `export_dlpack` and `export_dlpack_owned`.
- **Pool tensor with one or more active read-only exports (or pending external
  retirement):** runtime-owned, `!buffer.is_unique()`
  (`Arc::strong_count(&alloc_inner) > 1`). Readable in tenferro; write paths
  (`write_region_any`, `axpby_read_into_accum`, `raw::Session::tensor_mut`,
  `upload_pending`) and `export_dlpack_owned` refuse it until every exported
  DLPack deleter has run and its external-retirement event has completed and
  been drained.
- **Borrowed (foreign) tensor:** `buffer.is_foreign()`. Always read-only inside
  tenferro; eligible for `export_dlpack` (re-exporting read-only extends the
  `Arc<AllocInner>` and keeps `ForeignLease::outstanding() > 0` until the
  downstream consumer releases it and its stream work completes), never
  eligible for `export_dlpack_owned`.

`Arc::strong_count` (via `Buffer::is_unique()`) is used here only to *narrow*
authority: a count above one refuses a write (and `export_dlpack_owned` returns
`NotUnique`), and it never recovers ownership or grants write access. The
prohibition in
[storage-ownership-contracts.md](./storage-ownership-contracts.md) on
recovering ownership or write authority from a reference count is therefore not
violated.

### Import

```rust
impl CudaEngine {
    pub fn import_dlpack(
        &mut self,
        tensor: DlpackTensor,
        ready: ReadyOn,
    ) -> Result<(Tensor, ForeignLease), ImportRejected>;

    pub fn import_dlpack_typed<T: TensorScalar>(
        &mut self,
        tensor: DlpackTensor,
        ready: ReadyOn,
    ) -> Result<(TypedTensor<T>, ForeignLease), ImportRejected>;
}

/// A rejected import hands the managed tensor back unconsumed without calling
/// its deleter. Implements summary `Debug`.
#[derive(Debug)]
pub struct ImportRejected {
    pub error: DlpackImportError,
    pub tensor: DlpackTensor,
}
```

Accepted input matrix:

| field | accepted | error on rejection |
|---|---|---|
| `version.major` | `1` | `UnsupportedVersion { major, minor }` |
| `flags` | `0`, `READ_ONLY`, `IS_COPIED` (no unknown bits, no `IS_SUBBYTE_TYPE_PADDED`) | `UnsupportedFlags { flags }` |
| `device.device_type` | `K_DL_CUDA` (`2`) | `UnsupportedDevice { device_type, device_id }` |
| `device.device_id` | engine's ordinal (`>= 0`, compared without lossy cast to `usize`) | `DeviceMismatch { expected, found }` |
| `dtype` | `f32`, `f64`, `Complex32`, `Complex64`, `i32`, `i64` with `lanes == 1` (`bool` excluded because non-`0`/`1` device bytes would be UB on D2H; `f16`/`bf16` are not preset scalars) | `UnsupportedDType { code, bits, lanes }` (or `TypedMismatch` on `import_dlpack_typed`) |
| `ndim`, `shape` | `ndim >= 0`, `shape` non-null when `ndim > 0`, all extents `>= 0`, checked product fits `usize` and byte length fits `usize` | `InvalidShape` |
| `strides` | `null` only when row-major and column-major coincide (rank `<= 1`, at most one extent `> 1`, or any extent `0`), or explicit compact column-major strides `[1, d_0, d_0*d_1, ...]` (any stride allowed for axes of extent `<= 1`, and any strides accepted when any extent is `0`) | `NonCompactLayout { strides }` |
| `deleter` | non-null (`Some`) | `MissingDeleter` |
| `byte_offset` | `0` in v1 (matching #2815's requirement to reject offset views; ignored if `bytes == 0`) | `NonZeroByteOffset { byte_offset }` |
| `data` alignment & range | `data` aligned to `size_of::<T>().max(16)` (16 bytes for all supported preset scalars) and within `[base, base + range_bytes]` (skipped if `bytes == 0`) | `Runtime(Misaligned / OutOfRange)` |

**16-byte alignment invariant.** `crates/tenferro-gpu/src/cuda/cutensor.rs`
(`permute` and `contract`) hardcodes `alignmentRequirement = 16` in
`cutensorCreateTensorDescriptor`, and
`crates/tenferro-gpu/src/cuda/structural.rs` (`vendor_permutation_applies`)
checks `source_offset * element % 16 == 0` under the invariant that every
buffer base is at least 16-byte aligned. Requiring `align = size_of::<T>().max(16)`
at import preserves that invariant for every foreign tensor with zero runtime
staging overhead (every standard CUDA allocator returns `>= 256`-byte-aligned
base pointers). If a later extension enables non-zero `dl_tensor.byte_offset`,
it must compute `(data as u64).checked_add(byte_offset)` (returning
`PointerOverflow { data, byte_offset }` on overflow) and enforce the same
16-byte alignment (or update `cutensor.rs` and `vendor_permutation_applies` to
query actual buffer alignment).

**DLPack `strides == null` rule.** The DLPack specification defines
`strides == null` as compact **C-order (row-major)**. For rank 0, rank 1, or
higher-rank tensors with at most one extent `> 1`, row-major and column-major
element orders are identical, so `strides == null` is accepted. For a rank
`>= 2` tensor with two or more extents `> 1`, `strides == null` is row-major
(not column-major) and is rejected with `NonCompactLayout` rather than
silently misinterpreting transposed memory. Producers emitting column-major
tensors (including `DLPack.jl` for `CuArray` and tenferro's own export) set
explicit column-major `strides`.

The `DlpackTensor` becomes the `ForeignOwner`; its `release` invokes the
producer's `deleter`. On rejection the tensor is returned in `ImportRejected`
and the caller retains ownership, so a rejected import never leaks and never
calls the deleter behind the caller's back. [capi.md](./capi.md) states the same
contract for the C entry point (no deleter call on rejection; the caller keeps
and releases the `DLManagedTensorVersioned`), so the two documents agree.

### Export

Export uses its own opaque synchronization type rather than `ReadyOn` (because
an imported `ReadyOn::from_raw_event` has no meaning for ordering a consumer
stream, and raw `CUstream` handles require an `unsafe` constructor):

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConsumerSync {
    // private inner enum: Synchronized | Stream(u64)
}

impl ConsumerSync {
    /// Synchronize the tenferro runtime stream before returning the capsule;
    /// the consumer must synchronize all of its own GPU work reading/writing
    /// the exported buffer before invoking the deleter.
    pub const fn synchronized() -> Self;

    /// Record an event on the tenferro runtime stream and issue
    /// `cuStreamWaitEvent(consumer_stream, event)` before returning. When the
    /// consumer later invokes the deleter, the deleter records an event on
    /// `consumer_stream` and retires storage after that event completes.
    /// Stream handle `0` denotes the CUDA legacy default stream.
    ///
    /// # Safety
    /// `stream` must be `0` or a valid `CUstream` usable in the exporting
    /// runtime's primary context from this call until the exported deleter
    /// returns. All consumer GPU work reading or writing the exported buffer
    /// must be ordered on (or completed before) `stream` before the consumer
    /// invokes `deleter`.
    pub unsafe fn from_raw_stream(stream: u64) -> Self;
}

impl CudaEngine {
    /// Read-only export (`DLPACK_FLAG_BITMASK_READ_ONLY` set); `tensor` stays
    /// usable for reads in tenferro.
    pub fn export_dlpack(
        &mut self,
        tensor: &Tensor,
        consumer: ConsumerSync,
    ) -> Result<DlpackTensor, DlpackExportError>;

    /// Writable export of a uniquely owned, pool-allocated tensor
    /// (`READ_ONLY` clear); tenferro gives the value up.
    pub fn export_dlpack_owned(
        &mut self,
        tensor: Tensor,
        consumer: ConsumerSync,
    ) -> Result<DlpackTensor, ExportOwnedRejected>;
}

/// A rejected owning export returns the unchanged `Tensor` to the caller.
/// Implements summary `Debug`.
#[derive(Debug)]
pub struct ExportOwnedRejected {
    pub error: DlpackExportError,
    pub tensor: Tensor,
}
```

Export rules:

- Both entry points require a compact column-major CUDA tensor belonging to
  this engine's runtime domain and a supported DLPack dtype (excluding
  `DType::External(_)` and `DType::Bool`); views are materialized explicitly by
  the caller first, never implicitly.
- `export_dlpack` sets `DLPACK_FLAG_BITMASK_READ_ONLY` and places a read-only
  export ticket holding `(Arc<AllocInner>, Arc<Domain>)` into `manager_ctx`. It
  works on both pool tensors and already-borrowed `Foreign` tensors. While any
  read-only export or pending external-retirement record is alive
  (`!buffer.is_unique()`), tenferro write paths refuse to mutate the underlying
  buffer.
- `export_dlpack_owned` consumes `tensor`, leaves `READ_ONLY` clear, and
  requires both runtime-owned (refusing `Foreign` with `ReadOnlyStorage`)
  and `buffer.is_unique()` (refusing shared/exported buffers with `NotUnique`).
  On failure, `ExportOwnedRejected` hands `tensor` back unconsumed. This is the
  path for parameters that tenferro allocates and an external optimizer (such
  as `Optimisers.jl` via `DLPack.wrap`) updates in place.
- **Cross-thread deleter safety and cycle-free retirement.** The exported
  `deleter` may run on any host thread (a Julia finalizer or Python GC) and
  even after `CudaEngine` is dropped (because `manager_ctx` holds an
  `Arc<Domain>` while the capsule is live):
  - **While `Runtime` / `CudaEngine` is alive (normal path):** `deleter` never
    calls `cuMemFreeAsync`, never blocks, never acquires the runtime's
    submission lock, and never invokes `ForeignOwner::release`:
    - Under `ConsumerSync::from_raw_stream(s)`, it activates the runtime's
      primary context with `CtxScope` (`cuCtxGetCurrent` / `cuCtxSetCurrent`,
      `t4a-cuda-runtime/src/context.rs`), records a CUDA event `ev` on `s`,
      pushes `(Some(ev), Arc<AllocInner>)` — carrying **no `Arc<Domain>`**, so
      no reference cycle can form — onto `Domain`'s small mutex-guarded
      `external_retirement` queue (separate from the submission lock), and
      drops its `Arc<Domain>`.
    - Under `ConsumerSync::synchronized()`, it pushes `(None, Arc<AllocInner>)`
      onto `external_retirement` and drops its `Arc<Domain>`.
    - At poll points, the runtime drains ready entries from
      `external_retirement` (once `cuEventQuery(ev)` succeeds, or immediately
      for `None`). Dropping an `Arc<AllocInner>` whose strong count reaches `0`
      enqueues `cuMemFreeAsync` on the runtime stream for `Pool` allocations or
      pushes a stream-ordered retirement record for re-exported `Foreign`
      allocations.
  - **Failure path (fail-closed):** if `Domain` is already marked `broken`, or
    if `CtxScope`, `cuEventCreate`, or `cuEventRecord` fails inside `deleter`,
    the deleter marks the domain `broken` and quarantines the
    `Arc<AllocInner>` (without freeing or invoking `ForeignOwner::release`)
    before dropping its `Arc<Domain>`.
  - **Post-`Runtime`-drop path (orphaned export):** because
    `external_retirement` holds only `Arc<AllocInner>` (no `Arc<Domain>`), if
    `CudaEngine` / `Runtime` and all tenferro `Buffer`s were already dropped
    before `deleter` runs, dropping `manager_ctx`'s `Arc<Domain>` invokes
    `Domain::drop` on the thread running `deleter`. `Domain::drop` waits for
    any pending external-retirement events (`cuEventSynchronize(ev)`) in
    addition to synchronizing `self.stream`, frees pool buffers, releases any
    re-exported `ForeignOwner`, and destroys the pool and stream (or leaks
    fail-closed if synchronization fails or the domain is broken). Callers
    whose `ForeignOwner::release` must not execute on a foreign GC thread (such
    as Julia finalizers releasing GC roots) must keep `CudaEngine` alive until
    exported capsules are released.

### Error types (`tenferro-gpu`)

```rust
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DlpackImportError {
    NullManagedTensor,
    UnsupportedVersion { major: u32, minor: u32 },
    UnsupportedFlags { flags: u64 },
    UnsupportedDevice { device_type: i32, device_id: i32 },
    DeviceMismatch { expected: usize, found: i32 },
    UnsupportedDType { code: u8, bits: u8, lanes: u16 },
    TypedMismatch { expected: DType, found: DType },
    MissingDeleter,
    InvalidShape { reason: &'static str },
    NonCompactLayout { strides: Vec<i64> },
    NonZeroByteOffset { byte_offset: u64 },
    Runtime(#[from] ForeignImportError),
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DlpackExportError {
    NotCudaStorage,
    ForeignDomain,
    NonCompactLayout,
    UnsupportedDType { dtype: DType },
    ReadOnlyStorage,
    NotUnique,
    Closed,
    Broken { detail: String },
    Runtime(#[source] tenferro_tensor::BoxError),
}
```

### Identity

A foreign `CudaStorage` reports the importing runtime's `allocation_domain()`
(so launch and raw-session domain checks pass) and an `allocation_id()` that is
stable per underlying CUDA allocation while any import of it is live.

`t4a-cuda-runtime` gives every live import of one `(device, base)` the same
`Arc<ForeignBorrowRecord>` and starts a new record once all of them have been
released (`base` is `CU_POINTER_ATTRIBUTE_RANGE_START_ADDR`). Each
`CudaRuntime` keeps a table from `base` to `(AllocationId,
Weak<ForeignBorrowRecord>)`; the device is implied, because a runtime owns one.
An entry is used only when its record is the import's record. A base address
that the producer frees and allocates again therefore gets a fresh id, even
while an old `ForeignLease` still exists. Dead entries are swept when the table
has doubled, so the sweep is amortized over the imports.

Two imports of the same `CuArray`, or of two contiguous slices of one
allocation, share an `AllocationId`, so `tenferro-tensor`'s `storage_overlaps`
check conservatively sees them as potentially aliasing. A fresh id per import
would hide that aliasing. Empty imports (`bytes == 0`) receive a fresh unique
`AllocationId` and do not enter the table.

### Read-only borrows

Every borrowed tensor — and every pool tensor with an active read-only export
or pending external retirement — is read-only inside tenferro:

- `BackendStorage::is_read_only(&self) -> bool` (default `false`;
  `CudaStorage::is_read_only` returns the runtime buffer's `is_read_only()`,
  which is true for every foreign allocation; export will add the export-shared
  pool buffers).
- `tenferro_tensor::Error` gains the structured operational variant:

  ```rust
  #[error("{op}: storage is read-only")]
  ReadOnlyStorage { op: &'static str },
  ```

  mapped to `ErrorKind::RuntimeState` in `Error::kind()` (matching
  `REPOSITORY_RULES.md` § Structured Error Classification and all sibling
  operational variants in `crates/tenferro-tensor/src/error.rs`).
- **CUDA write gates (all check `storage.is_read_only()` before admitting work;
  none silently fall back to a copy):**
  - `CudaEngine::write_region_any` (covers `_into` / `Dest` destinations and
    structural writes) fails with `Error::ReadOnlyStorage { op }`.
  - `CudaEngine::axpby_read_into_accum` (which converts `y: TensorWrite` via
    `y.as_read()` and calls `read_operand`, bypassing `write_region_any`)
    explicitly checks destination writability and fails with
    `Error::ReadOnlyStorage { op }`.
  - `raw::Session::tensor_mut` refuses read-only or export-shared storage with
    `Error::ReadOnlyStorage { op }`.
  - `upload_pending` refuses read-only or export-shared destinations with
    `TransferSubmitError::Rejected`, returning the pinned source and
    destination unchanged.
  - `export_dlpack_owned` refuses foreign storage with
    `DlpackExportError::ReadOnlyStorage` and export-shared pool storage with
    `DlpackExportError::NotUnique` inside `ExportOwnedRejected`.
- **Host mapping (`TypedTensor::map_write` / `BackendStorage::map_write`):**
  `CudaStorage` is device-only and does not implement `map_write`;
  `TypedTensor::map_write` routes `DynamicStorage::Group` through
  `core.group.host_slice_mut`, which continues to return `Error::RuntimeState`
  ("backend storage cannot be borrowed as host data") for all CUDA tensors
  (owned or borrowed). `HostAccessError::ReadOnlyStorage` is added for future
  host-visible/shared-memory backends that implement `BackendStorage::map_write`
  on read-only borrows.

Reads, structural views (slice, permute, reshape, broadcast that alias), and
use as a kernel or AD operand are unrestricted. A view of a borrowed tensor is
a read-only view of the same storage with the same identity.
`to_contiguous_read` of a non-compact view materializes into fresh pool memory,
which is ordinary writable storage.

### The caller's mutation contract

tenferro values are immutable and carry no version counter, so tenferro cannot
detect a write made outside tenferro. The contract is:

> The producer must not write a borrowed allocation while any tenferro value
> that references it is alive: the imported tensor, its views, an eager leaf
> built from it, residuals saved for a backward pass, cached values, or any
> re-exported read-only DLPack capsule.

To make the contract checkable, `import_dlpack` and `import_dlpack_typed`
return the tensor together with a `ForeignLease`:

```rust
/// Implements summary `Debug`.
#[derive(Clone)]
pub struct ForeignLease {
    allocation: Arc<t4a_cuda_runtime::ForeignAllocation>,
}

impl ForeignLease {
    /// Live imports of the same allocation in this runtime. Zero only when no
    /// overlapping import is held by a tensor, view, leaf, residual or queued
    /// device work, and every deleter has returned.
    pub fn outstanding(&self) -> usize;

    /// Whether this import's own deleter has returned.
    pub fn released(&self) -> bool;
}
```

The lease does not hold the borrow: it keeps the bookkeeping record, not the
runtime `Buffer`. `outstanding() == 0` is the condition for writing the memory
again. `released()` alone is not, because an overlapping import may still be
read. If the domain breaks, completion cannot be proved: the owner is
quarantined, `outstanding()` stays above zero and `released()` stays `false`.

Both values change only when the runtime is entered. In a training step the
bridge imports parameters, runs `withgradient`, drops every value and the
context, calls `ExecutionEngine::synchronize` on the engine (which retires the
runs it still tracks), then `CudaRuntime::synchronize` (which completes the
releases those runs were holding back), and checks `outstanding() == 0` before
an in-place optimizer update.

### Deleters and garbage-collected producers

The deleter runs inside a runtime call, on whichever thread made it, while the
runtime's submission lock is held. It must not call tenferro, which would
deadlock, and a garbage-collected producer must not touch its collector there.
Such a producer queues a notification in the deleter and drops its root when it
drains that queue on a thread of its own. This is the scheme measured for
CUDA.jl in #2815, and `crates/tenferro-gpu/tests/support/dlpack_producer.rs`
follows it. tenferro provides no drain API: the queue belongs to the producer.

### Limits

The runtime admits at most `Config::max_pending_records` (1024 by default)
imports that are live or waiting for release. One more is refused with
`Runtime(ForeignImportError::Backpressure)`, which hands the descriptor back.

## Device transfer semantics

Zero-copy interop preserves tenferro's explicit-placement and
no-implicit-transfer rules across every transfer boundary:

- **Same-device import (`import_dlpack` / `import_dlpack_typed`):** Zero H2D
  copies, zero D2D copies, and zero pool allocations. Cross-stream ordering
  uses `cuStreamWaitEvent` (`ReadyOn::from_raw_stream` /
  `ReadyOn::from_raw_event`), not a copy or host sync.
- **On-demand host download (`download_tensor`, `raw::Session::download_tensor`,
  Julia `Array(t)`):** Because a foreign `Buffer` is a `t4a_cuda_runtime::Buffer`
  in the importing runtime's domain spanning `[ptr, ptr + bytes)`, on-demand
  D2H download works unchanged and copies only the tensor's `[ptr, ptr + bytes)`
  slice (not the full enclosing driver slab `[base, base + range_bytes)` when
  allocated from a stream-ordered memory pool).
- **Explicit host-to-device upload (`upload_pending`):** Writing into an
  existing `Tensor` destination checks writability before admission and refuses
  a foreign (or read-only-exported) destination with
  `TransferSubmitError::Rejected`, returning the pinned host source and
  destination tensor unchanged.
- **Explicit cross-runtime / cross-device copy (`CudaRuntime::copy_to`):** A
  borrowed tensor is a valid read-only *source* for `copy_to`, producing a
  fresh pool-owned writable tensor on the destination runtime. Its `t4a-cuda-runtime`
  `copy_between` error paths quarantine foreign sources without ever passing
  their pointer to `cuMemFree`.
- **No implicit transfers or fallback copies:** `import_dlpack` and
  `export_dlpack` never migrate tensors across devices, never upload `kDLCPU`,
  `kDLCUDAHost`, or `kDLCUDAManaged` memory, and never copy non-compact or
  row-major layouts. On rejection, `ImportRejected` returns the unconsumed
  `DlpackTensor` so downstream bridges (such as `Tenferro.jl`) can choose to
  fall back explicitly to their D2D copy or host upload path.

## `tenferro-ad`: borrowed leaves

Before phase 0, `read_is_engine_ready` and `StagedInputs` in
`crates/tenferro-ad/src/eager.rs` accepted only compact host storage on an
engine with `allocation_domain().is_none()`, so every CUDA leaf created via
`EagerSession::variable_from` / `constant_from` (and every CUDA residual staged
for backward) went through `to_contiguous_read`, which copies the CUDA tensor
into fresh pool memory.

Phase 0 changes the leaf and staging checks to:

- `StagedInputs` records `engine_domain: Option<AllocationDomainId>` instead of
  a host-only `can_borrow: bool`, and `read_is_engine_ready` accepts a compact
  column-major preset-dtype tensor whose storage belongs to the session
  engine's runtime (`read.allocation_domain() ==
  engine.target().allocation_domain()`, both `Some(domain)`), whether its
  origin is `Pool` or `Foreign`. Direct retention covers both compact
  `TensorRead::Tensor` (offset `0`) and compact same-runtime CUDA
  `TensorRead::View` (including non-zero offset, which
  `crates/tenferro-gpu/src/cuda/runtime_adapter.rs` already accepts as resident
  in `input_tensor`). `EagerSession::variable_from` and
  `EagerSession::constant_from` retain compact device leaves in the session's
  allocation domain via `retained_record_for_session_value`. The device leaf
  holds a pooled descriptor, not an `Owned` tensor: its `RetainedValue` keeps
  the descriptor in an allocation group, and eager reads expose it as a
  `TensorRead::View` without allocating device memory or copying data. The
  allocation group keeps any `ForeignAllocation` alive while the leaf, a view,
  or a saved backward residual references it. Compact host leaves on a host
  engine keep an `Owned` `RetainedValue`.
- Engine-free `EagerRuntime::variable_from` / `constant_from` (no engine
  session) remain unchanged and continue to reject device-resident tensors.
- A non-compact view or foreign-domain tensor still goes through
  `to_contiguous_read` (materializing into pool memory or returning a domain
  error).

This change removes a D2D copy and allocation for ordinary owned CUDA tensors
as well, independent of DLPack, and lands first as Phase 0.

## Semantics the owner asked to pin

| question | answer |
|---|---|
| dropping a borrowed tensor | drops its `Buffer` (`Arc<AllocInner>` share); never frees the pointer; when the last share drops, the runtime records a stream event and runs `ForeignOwner::release` (the DLPack deleter) at a host poll point once the runtime stream has passed every read (or on `Domain::drop` if the buffer outlives `Runtime`) |
| `Clone` / `duplicate()` / sharing | `Tensor` and `TypedTensor` (dynamic) do not implement `Clone`, and `duplicate()` returns `Error::RuntimeState` on device-only storage (same as owned CUDA tensors); sharing happens via `RetainedValue` (`EagerTensor` leaves, views, residuals) or `Arc<Tensor>`, sharing the `ForeignAllocation` with zero data copies |
| view and slice | a read-only view of the same `CudaStorage` with the same `AllocationDomainId` and `AllocationId`; `to_contiguous_read` of a non-compact view materializes into writable pool memory |
| `allocation_id()` | `Some(id)`, stable per `(device_ordinal, RANGE_START_ADDR)` while live, shared by every import of that allocation (fresh id for zero-byte imports) |
| `allocation_domain()` | `Some(importing_runtime.allocation_domain_id())`; the runtime buffer reports `is_foreign()` |
| wrong device | `DlpackImportError::DeviceMismatch { expected, found }` (with `found: i32`, handling negative ordinals without casting) or `Runtime(ForeignImportError::DeviceMismatch { .. })` |
| wrong context | `DlpackImportError::Runtime(ForeignImportError::ContextMismatch)`; a null `CONTEXT` is accepted only under the pooled-pointer evidence above |
| strided, offset, or row-major input | `DlpackImportError::NonCompactLayout { strides }` (including rank `>= 2` with `strides == null` and >1 non-singleton axis) or `DlpackImportError::NonZeroByteOffset { byte_offset }` |
| managed, pinned, or host memory | `DlpackImportError::UnsupportedDevice` at the DLPack header check, or `Runtime(ForeignImportError::NotDeviceMemory { memory_type })` at the driver check |
| zero-element (empty) tensor | accepted with any strides and null `data`; driver pointer queries and `ReadyOn` waits are skipped, owner is still released on drop |
| write attempt (`write_region_any` / `_into`, `axpby_read_into_accum`, `tensor_mut`, `upload_pending`, `export_dlpack_owned`, `map_write`) | refused with `Error::ReadOnlyStorage { op }` (or `TransferSubmitError::Rejected` for `upload_pending`, `DlpackExportError::{ReadOnlyStorage, NotUnique}` for `export_dlpack_owned`, and `Error::RuntimeState` for `TypedTensor::map_write` on device-only CUDA storage); never silently copies |
| on-demand host download (`Array(t)` / `download_tensor`) | copies `[ptr, ptr + bytes)` D2H on demand, identical to an owned CUDA tensor |

## Public API registration

`tenferro-gpu` has no `api_ops!` registry (`scripts/check-api-registry-conformance.py`
covers eager receivers in `tenferro-ad` and sibling `api_ops!` crates).
Instead, public items under `tenferro_gpu::cuda` are governed by the surface
gate in [cuda-surface.md](./cuda-surface.md):

- Add reviewed `public` verdicts for the new bridge items (`dlpack` ABI structs
  and constants, `DlpackTensor`, `CudaEngine::import_dlpack`,
  `import_dlpack_typed`, `export_dlpack`, `export_dlpack_owned`, `ReadyOn`,
  `ConsumerSync`, `ForeignLease`, `ImportRejected`, `ExportOwnedRejected`,
  `DlpackImportError`, `DlpackExportError`) to
  `docs/internals/cuda-surface-verdicts.json` and regenerate
  `docs/internals/cuda-surface-inventory.md`.
- Document every public item with rustdoc `# Examples`, `# Errors`, and
  `# Safety` sections (`scripts/check-public-error-docs.py`) and summary
  `Debug` impls.
- Pass `python3 scripts/cuda_surface_inventory.py --check` and
  `python3 scripts/cuda_surface_inventory.py --missing`.

## Phases and acceptance

Phase 0, `tenferro-ad` (no runtime change):
- Compact same-runtime CUDA leaves (and compact CUDA residuals, including
  non-zero-offset `TensorRead::View` residuals) are retained without a copy in
  `EagerSession` / `StagedInputs`.
- In-repo GPU test: a per-call counter (`Arc<AtomicUsize>` owned by the test
  instance, not a process-global static, per `ai/crate-rules/tenferro-ad.md`)
  confirms zero device copies at CUDA eager leaf creation and residual staging,
  passing under both default threads and `--test-threads=1`.
- Separate downstream check (outside this repository): measure `Tenferro.jl`'s
  D2D bridge device-copy and allocation counts per step before and after on the
  MNIST MLP (using primerose A100 as allocation-count/correctness evidence;
  published wall-clock timings follow `facts/machines.md` measurement rules).

Phase 1, `t4a-cuda-runtime`:
- `Arc<AllocInner>` split (cycle-free external retirement), `import_foreign`,
  opaque `ReadyOn`, `ForeignImportError` (`Closed`, `Broken`, `InvalidAlignment`,
  context-preserving `Driver`), `cuPointerGetAttribute` in `REQUIRED_SYMBOLS`,
  foreign drop through stream-ordered retirement, `ForeignOwner`, origin-aware
  `Domain::quarantine` / `copy_between` error paths, separate foreign stats.
- GPU tests: full validation matrix (including empty tensors, non-device
  memory, wrong device, wrong context, out-of-range, invalid alignment,
  misaligned, closed/broken domain), owner released at most once and only after
  a queued kernel reading the memory completes (a long kernel followed by an
  immediate drop), `ReadyOn::from_raw_stream` ordering against a producer
  kernel on another stream (including stream `0`), `ForeignLease::released()`
  never observing `true` before `owner.release()` returns (and staying `false`
  when quarantined), post-`Runtime`-drop teardown completing without leaking
  `Domain` or calling `cuMemFree` on foreign pointers, and pool stats / release
  threshold unchanged by imports.

Phase 2, `tenferro-gpu` and `tenferro-tensor`:
- `#[repr(C)]` DLPack 1.x ABI, `DlpackTensor`, opaque `ConsumerSync`,
  `CudaEngine` import and export (including `ndim == 0` null `shape`/`strides`
  and `bytes == 0` null `data`), `(device, base)` identity map,
  `BackendStorage::is_read_only` (`CudaStorage::is_read_only`),
  `Error::ReadOnlyStorage { op }` (`ErrorKind::RuntimeState`), write-path
  refusals (`write_region_any`, `axpby_read_into_accum`, `tensor_mut`,
  `upload_pending`, `export_dlpack_owned`), and `cuda-surface-verdicts.json`
  entries passing `scripts/cuda_surface_inventory.py --check` and `--missing`.
- CPU-only tests of ABI struct layout/offsets, version/flag/dtype/shape/stride
  /negative `device_id`/non-zero `byte_offset` parsing (including
  `strides == null` row-major rejection for rank `>= 2`), `ndim == 0` /
  `bytes == 0` export metadata pointers, and `ImportRejected` deleter
  non-invocation (no device needed).
- GPU tests: round trip export then import returns the same pointer; two
  imports of one allocation share an `allocation_id`; on-demand
  `download_tensor` on an imported tensor (including one allocated inside a
  driver pool slab where `ptr > base`) returns exact values; every CUDA write
  path (`write_region_any`, `axpby_read_into_accum`, `tensor_mut`,
  `upload_pending`, `export_dlpack_owned`) on a borrowed tensor or an
  export-shared pool tensor fails with the documented typed error (and
  `TypedTensor::map_write` fails with `Error::RuntimeState`);
  `ImportRejected` and `ExportOwnedRejected` return their unconsumed values;
  export deleter invoked from another host thread (both before and after
  `CudaEngine` drop) frees only after the consumer stream's queued work
  completes.

Phase 3, eager leaves from imports:
- A borrowed `CuArray`-like allocation (allocated in the test through the CUDA
  driver, wrapped as `DLManagedTensorVersioned`) is an eager leaf in a forward
  and backward pass with zero device copies at import and leaf creation,
  on-demand `download_tensor` matches host data, gradients match the owned path
  (bitwise on deterministic single-stream GPU ops at fixed reduction order per
  `ai/crate-rules/tenferro-ad.md` and `docs/spec/reproducibility.md`, or within
  documented tolerance with reported residual for non-deterministic kernels),
  and `ForeignLease::outstanding() == 0 && lease.released()` after the graph
  drops and the runtime polls.

Every GPU test runs in the GPU lane on primerose; no paid GPU CI. Owned CUDA
tensors, the CPU path, and the AD oracle tests are unchanged.

Downstream (`Tenferro.jl`, outside this repository): the bridge builds the
managed tensor with `DLPack.jl`, imports via `DlpackTensor::from_raw` and
`CudaEngine::import_dlpack(..., unsafe { ReadyOn::from_raw_stream(CUDA.stream()) })`,
falls back explicitly to D2D/host on `ImportRejected`, and keeps the D2D
gradient copy until a writable-destination design exists.

## Open questions

- `DLPack.jl` 0.3.1 emits the legacy `DLManagedTensor` for `CuArray`. The Julia
  bridge builds the versioned descriptor itself, so `from_legacy_raw` waits for
  another producer that needs it.
- Whether a later extension should accept non-zero `dl_tensor.byte_offset`
  (requiring checked `data.checked_add(byte_offset)` and 16-byte alignment, or
  updating `cutensor.rs` and `vendor_permutation_applies` to query actual
  buffer alignment).
- Writable borrows for gradient out-parameters: a later design, once read-only
  borrows have shipped.

# DLPack interop for CUDA tensors (issue #2815)

## Status

Design for issue #2815, pre-implementation review target. Targets `0.13` (not a
`0.12` backport). No code lands before the owner's review of this document.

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
| allocation | `t4a-cuda-runtime` (t4a-gpu-backend) | foreign `Buffer` that never frees, validated `import_foreign`, external stream ordering, stream-ordered retirement and owner release, separate foreign stats |
| storage and ABI | `tenferro-gpu` | `#[repr(C)]` DLPack 1.x ABI structs, `DlpackTensor`, `CudaEngine` import/export, `Arc<t4a_cuda_runtime::Buffer>` sharing in `CudaStorage`, `StorageOrigin` on `gpu::StorageIdentity`, `(device, base)` identity map, read-only and active-export write checks |
| tensor core | `tenferro-tensor` | `BackendStorage::is_read_only`, `HostAccessError::ReadOnlyStorage` and `Error::ReadOnlyStorage`, write-path refusal without copy |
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

`Alloc` gains an origin:

```rust
enum AllocOrigin {
    /// Allocated from this domain's pool; drop enqueues `cuMemFreeAsync`.
    Pool,
    /// Owned by another library; drop never frees the pointer.
    Foreign(Arc<ForeignAllocation>),
}

pub struct ForeignAllocation {
    base: u64,           // CU_POINTER_ATTRIBUTE_RANGE_START_ADDR (0 if empty)
    range_bytes: usize,  // CU_POINTER_ATTRIBUTE_RANGE_SIZE (0 if empty)
    owner: Mutex<Option<Box<dyn ForeignOwner>>>,
}

pub trait ForeignOwner: Send {
    /// Called at most once, after every launch that read the memory has
    /// completed, on a thread that is inside a runtime call (never on a CUDA
    /// callback thread).
    fn release(self: Box<Self>);
}
```

A foreign `Buffer` carries the slice `(ptr, bytes)` (where `ptr` is the
effective address `data + byte_offset` and `bytes` is the tensor's byte span)
while `ForeignAllocation` records the enclosing driver range
`(base, range_bytes)`. Launch arguments and transfers read `[ptr, ptr + bytes)`,
while identity and overlap use `base`.

A foreign `Alloc` belongs to the importing runtime's `Domain`, so the
`ForeignDomain` checks in `RawScope::register` and `checked_device_ptr` pass
unchanged. `RawScope::register` registers the foreign buffer for the duration
of a launch without touching its owner; write-only registration is refused at
the `tenferro-gpu` layer (see [Read-only borrows](#read-only-borrows)).

### Import, validation, and errors

```rust
impl Runtime {
    /// # Safety
    /// If `bytes > 0`, `ptr..ptr + bytes` must remain valid device memory until
    /// `owner.release` is called. If `ready` is `ReadyOn::Stream(s)` or
    /// `ReadyOn::Event(e)`, the handle must be a valid CUDA stream or event in
    /// the current context for the duration of this call.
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
/// `owner.release` and without boxing it.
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
    DeviceMismatch { expected: usize, found: usize },
    ContextMismatch,
    OutOfRange { ptr: u64, bytes: usize, base: u64, range_bytes: usize },
    Misaligned { ptr: u64, align: usize },
    DriverError(i32),
}
```

On failure, `import_foreign` returns `Err(ForeignImportRejected { error, owner })`
before boxing `owner` and without invoking `owner.release` or dropping `owner`,
so `CudaEngine` hands the unconsumed `DlpackTensor` directly back to the caller
inside `ImportRejected`.

Validation runs before the `Buffer` is constructed:

| check | query / rule | error |
|---|---|---|
| empty tensor (`bytes == 0`) | skip driver pointer queries (`ptr` may be `0`); record `base = 0, range_bytes = 0`; still retire `owner` on drop | — |
| non-null (`bytes > 0`) | `ptr != 0` | `NullPointer` |
| registered pointer | `cuPointerGetAttribute` succeeds (not `CUDA_ERROR_INVALID_VALUE`) | `InvalidPointer` |
| device memory | `CU_POINTER_ATTRIBUTE_MEMORY_TYPE == CU_MEMORYTYPE_DEVICE` (rejects host, pinned, and managed/unified memory) | `NotDeviceMemory { memory_type }` |
| device | `CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL == runtime.device_ordinal()` | `DeviceMismatch { expected, found }` |
| context | `CU_POINTER_ATTRIBUTE_CONTEXT == runtime primary context` | `ContextMismatch` |
| range | `ptr >= base` and `ptr.checked_add(bytes) <= base.checked_add(range_bytes)` | `OutOfRange { .. }` |
| alignment | `align > 0 && ptr % align == 0` (`align` = element size for scalar types) | `Misaligned { ptr, align }` |

`ptr` may point inside the allocation when a DLPack tensor carries a non-zero
`byte_offset` for a compact column-major sub-region; `OutOfRange` enforces that
the slice stays within the queried driver allocation, and the identity map keys
on `base` (`RANGE_START_ADDR`) so two slices of the same base allocation are
recognized as potentially aliasing. Non-compact or strided views are rejected
at the DLPack layout check before `import_foreign` is called. See
[Open questions](#open-questions) on `RANGE_START_ADDR` under CUDA.jl's
stream-ordered pool.

### Ordering at import

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadyOn {
    /// The caller has synchronized the producer; nothing to wait for.
    Synchronized,
    /// Record an event on this foreign `CUstream` and make the runtime stream
    /// wait on it (`cuStreamWaitEvent`).
    Stream(u64),
    /// Make the runtime stream wait on this foreign `CUevent`
    /// (`cuStreamWaitEvent`).
    Event(u64),
}
```

`ReadyOn::Stream` and `ReadyOn::Event` issue `cuStreamWaitEvent` on the
runtime's single stream, so the producer's pending writes complete before any
tenferro launch reads the memory, with no host synchronization. A first
caller-side integration may pass `ReadyOn::Synchronized` after synchronizing
at the boundary; `ReadyOn::Stream` is the steady-state zero-sync path.

### Release, stream-ordered

Dropping a foreign `Buffer` never calls `cuMemFreeAsync` and never calls
`owner.release` synchronously: launches that read the memory may still be
queued on the runtime stream. Instead, drop records an event on the runtime
stream and pushes `(event, Arc<ForeignAllocation>)` onto the domain's
retirement queue.

At every poll point — any runtime entry, `checkpoint`, `synchronize`, or
runtime drop (which synchronizes the stream first) — the domain drains
completed events. Once the event has completed and the last `Arc` to the
`ForeignAllocation` is gone, `owner.release` runs on that calling thread.

`release` therefore:

- never runs before every tenferro launch reading the memory has completed,
- never runs on a CUDA driver callback thread, and
- runs inside a call made by the host thread (so a Julia owner may safely
  release a GC root from `release`).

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

If a supported producer (such as an older `DLPack.jl`) emits the legacy
unversioned `DLManagedTensor` (`{ dl_tensor, manager_ctx, deleter }`), the same
module defines `DLManagedTensor` and an explicit `DlpackTensor::from_legacy_raw`
constructor; export always emits `DLManagedTensorVersioned` (1.0). See
[Open questions](#open-questions).

### ABI ownership, pointer lifetimes, and panic safety

- **Single `unsafe` FFI wrapper.** Following the #2815 API requirement that the
  primary public entry point takes an owner handle rather than a bare `u64`
  pointer, the raw C pointer is wrapped once, unsafely, in `DlpackTensor`; all
  operations on `CudaEngine` are safe:

  ```rust
  /// Owns one managed DLPack tensor; dropping it calls the producer's deleter
  /// (if `Some`).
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
      /// invoking `deleter` (if `Some`).
      pub fn into_raw(self) -> *mut DLManagedTensorVersioned;
  }
  ```

  No bare `ptr: u64` constructor is added to `CudaEngine`; the low-level
  `unsafe fn Runtime::import_foreign` in `t4a-cuda-runtime` remains the only
  raw-pointer entry point, and it still requires a `ForeignOwner`.
- **`shape` and `strides` pointers.** On import, tenferro validates and copies
  `shape` (and checks `strides`) into its own descriptor before returning, and
  never dereferences `dl_tensor.shape` or `dl_tensor.strides` afterwards. On
  export, tenferro heap-allocates the `DLManagedTensorVersioned` and stores
  owned `Box<[i64]>` buffers for `shape` and explicit column-major `strides`
  inside `manager_ctx` (setting `strides` to non-null explicit column-major
  strides for every rank `ndim > 0`, matching [capi.md](./capi.md)); tenferro's
  deleter frees them together with the capsule.
- **`deleter` contract.** `deleter: None` is legal on import and treated as a
  no-op release. On a rejected import, tenferro **never** calls `deleter` and
  hands the unconsumed `DlpackTensor` back in `ImportRejected`. Tenferro's
  exported `extern "C"` deleter treats a null argument as a no-op, wraps its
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
move-only `t4a_cuda_runtime::Buffer`. To support zero-copy read-only export
alongside uniquely owned writable export without copying data, `CudaStorage`
holds `Arc<t4a_cuda_runtime::Buffer>` (via `CudaBackend::Allocation =
Arc<t4a_cuda_runtime::Buffer>`) and `tenferro_gpu::gpu::StorageIdentity` gains
`origin: StorageOrigin` (`Pool | Foreign`):

- **Pool tensor with no active export:** `origin == Pool`,
  `Arc::strong_count == 1`. Readable and writable in tenferro; eligible for
  `export_dlpack` and `export_dlpack_owned`.
- **Pool tensor with one or more active read-only exports:** `origin == Pool`,
  `Arc::strong_count > 1`. Readable in tenferro; write paths (`tensor_mut`,
  `_into`, donation, `upload_pending`) and `export_dlpack_owned` refuse it
  until every exported DLPack deleter has run and released its `Arc` share.
- **Borrowed (foreign) tensor:** `origin == Foreign`. Always read-only inside
  tenferro; eligible for `export_dlpack` (re-exporting read-only extends the
  `Arc` and keeps `ForeignLease::outstanding() > 0` until the downstream
  consumer releases it), never eligible for `export_dlpack_owned`.

`Arc::strong_count` is used here only to *narrow* authority: a count above one
refuses a write (and `export_dlpack_owned` returns `NotUnique`), and it never
recovers ownership or grants write access. The prohibition in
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
/// its deleter.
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
| `device.device_id` | engine's ordinal (`>= 0`) | `DeviceMismatch { expected, found }` |
| `dtype` | `f32`, `f64`, `Complex32`, `Complex64`, `i32`, `i64` with `lanes == 1` (`bool` excluded because non-`0`/`1` device bytes would be UB on D2H; `f16`/`bf16` are not preset scalars) | `UnsupportedDType { code, bits, lanes }` (or `TypedMismatch` on `import_dlpack_typed`) |
| `ndim`, `shape` | `ndim >= 0`, `shape` non-null when `ndim > 0`, all extents `>= 0`, checked product fits `usize` and byte length fits `usize` | `InvalidShape` |
| `strides` | `null` only when row-major and column-major coincide (rank `<= 1`, at most one extent `> 1`, or any extent `0`), or explicit compact column-major strides `[1, d_0, d_0*d_1, ...]` (any stride allowed for axes of extent `<= 1`, and any strides accepted when any extent is `0`) | `NonCompactLayout { strides }` |
| `byte_offset` | checked `data + byte_offset` aligned to `size_of::<T>()` and within `[base, base + range_bytes]` (ignored if `bytes == 0`) | `Runtime(Misaligned / OutOfRange)` |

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

Export uses its own synchronization enum rather than `ReadyOn` (because an
imported `ReadyOn::Event` has no meaning for ordering a consumer stream):

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsumerSync {
    /// Synchronize the tenferro runtime stream before returning the capsule;
    /// the consumer must synchronize its own work before invoking the deleter.
    Synchronized,
    /// Record an event on the tenferro runtime stream and issue
    /// `cuStreamWaitEvent(consumer_stream, event)` before returning. When the
    /// consumer later invokes the deleter, the deleter records an event on
    /// `consumer_stream` and retires storage after that event completes.
    /// The consumer must keep `consumer_stream` valid until the deleter runs.
    Stream(u64),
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
- `export_dlpack` sets `DLPACK_FLAG_BITMASK_READ_ONLY` and clones the
  `Arc<t4a_cuda_runtime::Buffer>` into `manager_ctx`. It works on both pool
  tensors and already-borrowed `Foreign` tensors. While any read-only export is
  alive (`Arc::strong_count > 1`), tenferro write paths refuse to mutate the
  underlying buffer.
- `export_dlpack_owned` consumes `tensor`, leaves `READ_ONLY` clear, and
  requires both `origin == Pool` (refusing `Foreign` with `ReadOnlyStorage`)
  and `Arc::strong_count == 1` (refusing shared/exported buffers with
  `NotUnique`). On failure, `ExportOwnedRejected` hands `tensor` back
  unconsumed. This is the path for parameters that tenferro allocates and an
  external optimizer (such as `Optimisers.jl` via `DLPack.wrap`) updates in
  place.
- **Cross-thread deleter safety.** The exported `deleter` may run on any host
  thread (a Julia finalizer or Python GC) and even after `CudaEngine` is
  dropped (because `manager_ctx` holds an `Arc` to the runtime's `Domain`). The
  deleter never calls `cuMemFreeAsync`, never blocks, and never acquires the
  runtime's submission lock:
  - Under `ConsumerSync::Stream(s)`, it pushes the runtime's primary context
    (`cuCtxPushCurrent` / `cuCtxPopCurrent`), records a CUDA event on `s`, and
    pushes `(event, Arc<t4a_cuda_runtime::Buffer>)` onto a small mutex-guarded
    external-retirement queue on `Arc<Domain>` (separate from the submission
    lock, preventing deadlocks).
  - Under `ConsumerSync::Synchronized`, it pushes the `Arc<Buffer>` directly
    for immediate retirement at the next poll point (or drops it if no runtime
    work remains).
  - The runtime drains the external-retirement queue at poll points and drops
    each `Arc<Buffer>` once its event completes (which enqueues
    `cuMemFreeAsync` for pool buffers or schedules `ForeignOwner::release` for
    re-exported foreign buffers).

### Error types (`tenferro-gpu`)

```rust
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DlpackImportError {
    NullManagedTensor,
    UnsupportedVersion { major: u32, minor: u32 },
    UnsupportedFlags { flags: u64 },
    UnsupportedDevice { device_type: i32, device_id: i32 },
    DeviceMismatch { expected: usize, found: usize },
    UnsupportedDType { code: u8, bits: u8, lanes: u16 },
    TypedMismatch { expected: DType, found: DType },
    InvalidShape,
    NonCompactLayout { strides: Vec<i64> },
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
    DriverError(i32),
}
```

### Identity

A foreign `CudaStorage` reports the importing runtime's `allocation_domain()`
(so launch and raw-session domain checks pass) and an `allocation_id()` that is
stable per underlying CUDA allocation while any import of it is live: the
engine keeps a table mapping `(device_ordinal, base)` (where `base` is
`CU_POINTER_ATTRIBUTE_RANGE_START_ADDR`) to `(AllocationId,
Weak<ForeignAllocation>)`. Live entries share the same `AllocationId`; expired
entries (`Weak::strong_count() == 0`) are pruned on lookup or insert.

Two imports of the same `CuArray`, or of two contiguous slices of one
allocation, share an `AllocationId`, so `tenferro-tensor`'s `storage_overlaps`
check conservatively sees them as potentially aliasing. A fresh id per import
would hide that aliasing. Empty imports (`bytes == 0`) receive a fresh unique
`AllocationId` and do not enter the base-address map.

`tenferro_gpu::gpu::StorageIdentity` gains `pub origin: StorageOrigin` (`Pool |
Foreign`). Pool accounting and the release cap ignore `Foreign`.

### Read-only borrows

Every borrowed tensor is read-only inside tenferro:

- `BackendStorage::is_read_only(&self) -> bool` (default `false`; `true` for
  foreign `CudaStorage`, and write gates on `CudaStorage` also refuse pool
  buffers with `Arc::strong_count > 1` while a read-only DLPack export is live).
- `BackendStorage::map_write` returns `HostAccessError::ReadOnlyStorage`.
- `raw::Session::tensor_mut` refuses a read-only or export-shared storage with
  `tenferro_tensor::Error::ReadOnlyStorage`.
- In-place operations, `_into` / `Dest` destinations, buffer donation, and
  `upload_pending` check writability before admitting work and fail with
  `ReadOnlyStorage` (or `TransferSubmitError::Rejected` for `upload_pending`);
  they never silently fall back to a copy.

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
pub struct ForeignLease {
    alloc: Weak<ForeignAllocation>,
}

impl ForeignLease {
    /// Number of live references to the foreign allocation inside tenferro
    /// (including retired entries awaiting stream completion and active
    /// read-only re-exports).
    pub fn outstanding(&self) -> usize;

    /// True once every reference is gone and the owner's `release` has run.
    pub fn released(&self) -> bool;
}
```

In a training step the bridge imports parameters, runs `withgradient`, drops
the context, polls or synchronizes the runtime, and may assert
`lease.outstanding() == 0` (or `lease.released()`) before an in-place optimizer
update. A nonzero count names a tenferro value that still reads the memory
(typically a captured constant or an unretired stream read).

## Device transfer semantics

Zero-copy interop preserves tenferro's explicit-placement and
no-implicit-transfer rules across every transfer boundary:

- **Same-device import (`import_dlpack` / `import_dlpack_typed`):** Zero H2D
  copies, zero D2D copies, and zero pool allocations. Cross-stream ordering
  uses `cuStreamWaitEvent` (`ReadyOn::Stream` / `ReadyOn::Event`), not a copy
  or host sync.
- **On-demand host download (`download_tensor`, `raw::Session::download_tensor`,
  Julia `Array(t)`):** Because a foreign `Buffer` is a `t4a_cuda_runtime::Buffer`
  in the importing runtime's domain spanning `[ptr, ptr + bytes)`, on-demand
  D2H download works unchanged and copies only the tensor's `[ptr, ptr + bytes)`
  slice (not the full enclosing driver allocation when `byte_offset > 0`).
- **Explicit host-to-device upload (`upload_pending`):** Writing into an
  existing `Tensor` destination checks writability before admission and refuses
  a foreign (or read-only-exported) destination with
  `TransferSubmitError::Rejected`, returning the pinned host source and
  destination tensor unchanged.
- **Explicit cross-runtime / cross-device copy (`CudaRuntime::copy_to`):** A
  borrowed tensor is a valid read-only *source* for `copy_to`, producing a
  fresh pool-owned writable tensor on the destination runtime.
- **No implicit transfers or fallback copies:** `import_dlpack` and
  `export_dlpack` never migrate tensors across devices, never upload `kDLCPU`,
  `kDLCUDAHost`, or `kDLCUDAManaged` memory, and never copy non-compact or
  row-major layouts. On rejection, `ImportRejected` returns the unconsumed
  `DlpackTensor` so downstream bridges (such as `Tenferro.jl`) can choose to
  fall back explicitly to their D2D copy or host upload path.

## `tenferro-ad`: borrowed leaves

In `crates/tenferro-ad/src/eager.rs`, `read_is_engine_ready` and `StagedInputs`
currently accept only compact host storage on an engine with
`allocation_domain().is_none()`, so every CUDA leaf created via
`EagerSession::variable_from` / `constant_from` (and every CUDA residual staged
for backward) goes through `to_contiguous_read`, which copies the CUDA tensor
into fresh pool memory.

The leaf and staging checks change to:

- A compact column-major preset-dtype tensor whose storage belongs to the
  session engine's runtime (`read.allocation_domain() ==
  engine.target().allocation_domain()`, both `Some(domain)`) is retained
  directly without a copy, whether its origin is `Pool` or `Foreign`.
  `EagerSession::variable_from` and `EagerSession::constant_from` move the
  owned `Tensor` directly into the `Arc<RetainedValue>` (`RetentionContainer::Owned`),
  keeping its `ForeignAllocation` alive for as long as the leaf, any view, or
  any saved backward residual holds a clone of that `RetainedValue`.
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
| dropping a borrowed tensor | drops its `Arc<t4a_cuda_runtime::Buffer>` share; never frees the pointer; when the last share drops, the runtime records a stream event and runs `ForeignOwner::release` (the DLPack deleter) at a host poll point once the runtime stream has passed every read |
| `Clone` / `duplicate()` / sharing | `Tensor` and `TypedTensor` (dynamic) do not implement `Clone`, and `duplicate()` returns `Error::RuntimeState` on device-only storage (same as owned CUDA tensors); sharing happens via `RetainedValue` (`EagerTensor` leaves, views, residuals) or `Arc<Tensor>`, sharing the `ForeignAllocation` with zero data copies |
| view and slice | a read-only view of the same `CudaStorage` with the same `AllocationDomainId` and `AllocationId`; `to_contiguous_read` of a non-compact view materializes into writable pool memory |
| `allocation_id()` | `Some(id)`, stable per `(device_ordinal, RANGE_START_ADDR)` while live, shared by every import of that allocation (fresh id for zero-byte imports) |
| `allocation_domain()` | `Some(importing_runtime.allocation_domain_id())`; `gpu::StorageIdentity::origin = Foreign` |
| wrong device | `DlpackImportError::DeviceMismatch { expected, found }` (or `Runtime(ForeignImportError::DeviceMismatch { .. })`) |
| wrong context | `DlpackImportError::Runtime(ForeignImportError::ContextMismatch)` |
| strided or row-major input | `DlpackImportError::NonCompactLayout { strides }` (including rank `>= 2` with `strides == null` and >1 non-singleton axis) |
| managed, pinned, or host memory | `DlpackImportError::UnsupportedDevice` at the DLPack header check, or `Runtime(ForeignImportError::NotDeviceMemory { memory_type })` at the driver check |
| zero-element (empty) tensor | accepted with any strides and null `data`; driver pointer queries are skipped, owner is still released on drop |
| write attempt (`map_write`, `tensor_mut`, `_into`, `upload_pending`, `export_dlpack_owned`) | refused with `ReadOnlyStorage` (or `TransferSubmitError::Rejected` for `upload_pending`); never silently copies |
| on-demand host download (`Array(t)` / `download_tensor`) | copies `[ptr, ptr + bytes)` D2H on demand, identical to an owned CUDA tensor |

## Public API registration

The new items are an interop bridge, not tensor operations. They go into the
`tenferro-gpu` exceptions block of the API registry as one bridge row
(`dlpack` ABI structs and constants, `DlpackTensor`, `CudaEngine::import_dlpack`,
`import_dlpack_typed`, `export_dlpack`, `export_dlpack_owned`, `ReadyOn`,
`ConsumerSync`, `ForeignLease`, `ImportRejected`, `ExportOwnedRejected`,
`DlpackImportError`, `DlpackExportError`), with rustdoc examples, and
`scripts/check-api-registry-conformance.py` passes.

## Phases and acceptance

Phase 0, `tenferro-ad` (no runtime change):
- Compact same-runtime CUDA leaves and staged residuals are retained without a
  copy in `EagerSession`.
- A counter test on a CUDA eager leaf shows zero device copies at leaf creation.
- Measured with Tenferro.jl's current D2D bridge: device copies and allocations
  per step before and after, MNIST MLP on the primerose A100.

Phase 1, `t4a-cuda-runtime`:
- `import_foreign`, `ReadyOn`, `ForeignImportError`, foreign drop through
  stream-ordered retirement, `ForeignOwner`, separate foreign stats.
- GPU tests: full validation matrix (including empty tensors, non-device
  memory, wrong device, wrong context, out-of-range, misaligned), owner
  released at most once and only after a queued kernel reading the memory
  completes (a long kernel followed by an immediate drop), `ReadyOn::Stream`
  ordering against a producer kernel on another stream, pool stats and release
  threshold unchanged by imports.

Phase 2, `tenferro-gpu` and `tenferro-tensor`:
- `#[repr(C)]` DLPack 1.x ABI, `DlpackTensor`, `CudaEngine` import and export,
  `Arc<t4a_cuda_runtime::Buffer>` storage sharing, `(device, base)` identity
  map, `BackendStorage::is_read_only` and write-path refusals, registry row.
- CPU-only tests of ABI struct layout/offsets, version/flag/dtype/shape/stride
  parsing (including `strides == null` row-major rejection for rank `>= 2`),
  and `ImportRejected` deleter non-invocation (no device needed).
- GPU tests: round trip export then import returns the same pointer; two
  imports of one allocation share an `allocation_id`; on-demand
  `download_tensor` on an imported tensor (including non-zero `byte_offset`)
  returns exact values; every write path on a borrowed tensor or an
  export-shared pool tensor fails with `ReadOnlyStorage` / rejection;
  `ImportRejected` and `ExportOwnedRejected` return their unconsumed values;
  export deleter invoked from another host thread frees only after the consumer
  stream's queued work completes.

Phase 3, eager leaves from imports:
- A borrowed `CuArray`-like allocation (allocated in the test through the CUDA
  driver, wrapped as `DLManagedTensorVersioned`) is an eager leaf in a forward
  and backward pass with zero device copies at import and leaf creation,
  on-demand `download_tensor` matches host data, gradients equal the owned path
  bitwise, and `ForeignLease::outstanding() == 0` / `lease.released()` after
  the graph drops and the runtime polls.

Every GPU test runs in the GPU lane on primerose; no paid GPU CI. Owned CUDA
tensors, the CPU path, and the AD oracle tests are unchanged.

Downstream (`Tenferro.jl`, outside this repository): the bridge builds the
managed tensor with `DLPack.jl`, imports via `DlpackTensor::from_raw` and
`CudaEngine::import_dlpack(..., ReadyOn::Stream(CUDA.stream()))`, falls back
explicitly to D2D/host on `ImportRejected`, and keeps the D2D gradient copy
until a writable-destination design exists.

## Open questions

- Which DLPack version `DLPack.jl` emits for `CuArray` (versioned
  `DLManagedTensorVersioned` or legacy `DLManagedTensor`); if legacy, Phase 2
  ships `DlpackTensor::from_legacy_raw` alongside `from_raw`.
- Whether `CU_POINTER_ATTRIBUTE_RANGE_START_ADDR` returns the individual
  allocation or an enclosing pool slab for memory from CUDA.jl's stream-ordered
  pool (`cuMemAllocAsync`); if a slab, the identity map either keys on
  `(device_ordinal, ptr)` with interval overlap or restricts import to
  `byte_offset == 0`.
- Whether the `t4a-gpu-backend` maintainers prefer `AllocOrigin::Foreign`
  inside `Alloc` (this design) or a separate buffer type accepted by `Arg` and
  `RawScope::register`.
- Writable borrows for gradient out-parameters: a later design, once read-only
  borrows have shipped.

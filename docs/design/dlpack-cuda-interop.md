# DLPack interop for CUDA tensors (issue #2815)

## Status

Design for issue #2815, pre-implementation review target. No code lands before
the owner's review of this document.

## Goal

A contiguous device allocation owned by another library (a CUDA.jl `CuArray`, a
PyTorch or JAX array) is used as a tenferro tensor and as an eager AD leaf
without a device-to-device copy and without a fresh tenferro allocation. The
reverse direction exports a tenferro tensor to such a library without a copy.

The boundary format is DLPack (`DLManagedTensorVersioned`, DLPack 1.x). The
managed tensor carries the pointer, device, dtype, shape, strides, byte offset,
an owner context and a deleter, so the owner and lifetime contract below is the
DLPack contract and needs no tenferro-specific handle.

Non-goals:

- No dependency on CUDA.jl, PyTorch or any DLPack crate; the DLPack ABI structs
  are defined in tenferro.
- No new kernels and no AD rule changes.
- Writing into a borrowed allocation (gradient out-parameters, in-place
  optimizer steps inside tenferro) is not part of this design; see
  [Read-only borrows](#read-only-borrows).
- Host (`kDLCPU`) import is not covered; host borrowing already exists through
  `TypedTensorView::from_slice`.

## Where the work lands

| layer | crate | change |
|---|---|---|
| allocation | `t4a-cuda-runtime` (t4a-gpu-backend) | a foreign `Buffer` that never frees, validated import, external stream ordering, stream-ordered owner release |
| storage and ABI | `tenferro-gpu` | DLPack ABI structs, `CudaEngine` import and export, foreign identity, read-only enforcement |
| tensor core | `tenferro-tensor` | identity origin flag; write paths refuse read-only backend storage |
| eager AD | `tenferro-ad` | a compact same-runtime CUDA tensor becomes a leaf without a copy |

The runtime change is required. Today a `t4a_cuda_runtime::Buffer` can only be
made by the runtime's allocator (`Buffer::from_parts` is `pub(crate)`), its drop
always calls `cuMemFreeAsync` through `Domain::release`, and every launch takes
pointers only through `Arg::DevicePtr(&Buffer)` or `RawScope::register(&Buffer)`,
which check `Arc::ptr_eq` against the runtime's `Domain`. A tenferro-side storage
that bypasses `Buffer` would have to bypass both launch paths; a foreign
`Buffer` keeps them unchanged.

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
    base: u64,           // CU_POINTER_ATTRIBUTE_RANGE_START_ADDR
    range_bytes: usize,  // CU_POINTER_ATTRIBUTE_RANGE_SIZE
    owner: Mutex<Option<Box<dyn ForeignOwner>>>,
}

pub trait ForeignOwner: Send {
    /// Called exactly once, after every launch that read the memory has
    /// completed, on a thread that is inside a runtime call.
    fn release(self: Box<Self>);
}
```

A foreign `Alloc` belongs to the importing runtime's `Domain`, so the
`ForeignDomain` checks in `RawScope::register` and `checked_device_ptr` pass
unchanged and every kernel takes the pointer through the existing argument path.

### Import and validation

```rust
impl Runtime {
    /// # Safety
    /// `ptr..ptr + bytes` must stay valid until `owner.release` is called.
    pub unsafe fn import_foreign(
        &self,
        ptr: u64,
        bytes: usize,
        align: usize,
        ready: ReadyOn,
        owner: Box<dyn ForeignOwner>,
    ) -> Result<Buffer, ForeignImportError>;
}
```

Validation, all before the buffer exists:

| check | query | error |
|---|---|---|
| device memory | `CU_POINTER_ATTRIBUTE_MEMORY_TYPE == CU_MEMORYTYPE_DEVICE` | `NotDeviceMemory` (managed and host-pinned memory are rejected) |
| device | `CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL` equals the runtime's ordinal | `DeviceMismatch { expected, found }` |
| context | `CU_POINTER_ATTRIBUTE_CONTEXT` is the runtime's primary context | `ContextMismatch` |
| range | `ptr + bytes <= RANGE_START_ADDR + RANGE_SIZE` | `OutOfRange` |
| alignment | `ptr % align == 0`, `align` = element size | `Misaligned { align }` |

`ptr` may point inside the allocation (a DLPack `byte_offset`, or a contiguous
view of a larger array); identity and overlap use the allocation range from
`RANGE_START_ADDR`, not `ptr`.

### Ordering at import

```rust
pub enum ReadyOn {
    /// The caller has synchronized the producer; nothing to wait for.
    Synchronized,
    /// Record an event on this foreign stream and make the runtime stream wait on it.
    Stream(u64),
    /// Make the runtime stream wait on this foreign event.
    Event(u64),
}
```

`Stream` and `Event` issue `cuStreamWaitEvent` on the runtime's single stream,
so the producer's pending writes complete before any tenferro launch reads the
memory, without a host synchronization.

### Release, stream-ordered

Dropping a foreign `Buffer` does not free memory and does not call the owner
immediately: launches that read it may still be queued. Drop records an event on
the runtime stream and pushes `(event, Arc<ForeignAllocation>)` onto the
domain's retirement queue. The owner's `release` runs when the event has
completed and the last `Arc` is gone, at the next poll point: any runtime entry,
`checkpoint`, `synchronize`, or runtime drop (which synchronizes first).

`release` therefore never runs on a CUDA callback thread and never before the
reads finish. A Julia owner may release a GC root from `release`, because poll
points are inside calls the Julia thread made.

### Accounting

Foreign allocations are not pool allocations: they are excluded from
`live_allocations`, `live_bytes` and the release threshold (#2706), and are
counted separately in `Stats::foreign_live` and `Stats::foreign_live_bytes`.

## tenferro-gpu: DLPack ABI and engine entry points

### ABI

A `dlpack` module defines `#[repr(C)]` mirrors of `DLDevice`, `DLDataType`,
`DLTensor`, `DLPackVersion` and `DLManagedTensorVersioned` (DLPack 1.x, flags
`READ_ONLY` and `IS_COPIED`). The legacy `DLManagedTensor` is accepted on import
only if a supported producer emits it (see [Open questions](#open-questions)).

The raw pointer is wrapped once, unsafely, and everything after is safe:

```rust
/// Owns one managed tensor; dropping it calls the producer's deleter.
pub struct DlpackTensor { raw: NonNull<DLManagedTensorVersioned> }

impl DlpackTensor {
    /// # Safety
    /// `raw` is a valid managed tensor whose ownership moves to the result.
    pub unsafe fn from_raw(raw: *mut DLManagedTensorVersioned) -> Result<Self, DlpackError>;
    /// Ownership moves to the caller, who must call the deleter.
    pub fn into_raw(self) -> *mut DLManagedTensorVersioned;
}
```

This follows the owner's requirement that the primary entry point holds an owner
and the raw pointer form is the explicitly unsafe FFI step.

### Import

```rust
impl CudaEngine {
    pub fn import_dlpack(
        &mut self,
        tensor: DlpackTensor,
        ready: ReadyOn,
    ) -> Result<Tensor, ImportRejected>;

    pub fn import_dlpack_typed<T: TensorScalar>(
        &mut self,
        tensor: DlpackTensor,
        ready: ReadyOn,
    ) -> Result<TypedTensor<T>, ImportRejected>;
}

/// A rejected import hands the managed tensor back unconsumed.
pub struct ImportRejected { pub error: DlpackImportError, pub tensor: DlpackTensor }
```

Accepted input:

| field | accepted |
|---|---|
| version | major 1 |
| `device` | `(kDLCUDA, ordinal of this engine)` |
| `dtype` | `float32`, `float64`, `complex64`, `complex128`, `lanes == 1` |
| `strides` | null, or exactly the compact column-major strides of `shape` (a zero-extent shape is accepted with any strides) |
| `byte_offset` | any value keeping `data + byte_offset` aligned |
| `flags` | `READ_ONLY` honored by being read-only anyway |

Compact row-major input (PyTorch default) and other strided input are rejected
with `NonCompactLayout { strides }`, not silently copied. Importing compact
row-major as an axis-reversed view is a later extension.

The `DlpackTensor` becomes the `ForeignOwner`; its `release` calls the producer's
deleter. On rejection the tensor is returned in `ImportRejected` and the caller
keeps ownership, so a rejected import never leaks and never calls the deleter
behind the caller's back.

### Export

```rust
impl CudaEngine {
    /// Read-only export; the tensor stays usable in tenferro.
    pub fn export_dlpack(&mut self, tensor: &Tensor, consumer: ReadyOn)
        -> Result<DlpackTensor, DlpackExportError>;

    /// Writable export of a uniquely owned tensor; tenferro gives the value up.
    pub fn export_dlpack_owned(&mut self, tensor: Tensor, consumer: ReadyOn)
        -> Result<DlpackTensor, DlpackExportError>;
}
```

- Both require compact column-major layout; a view is materialized first by the
  caller (`to_contiguous`), never implicitly.
- `export_dlpack` sets `READ_ONLY`: tenferro values are immutable, so a consumer
  must not write them. The managed tensor holds a shared reference to the
  storage; the deleter drops it.
- `export_dlpack_owned` consumes the tensor, fails with `NotUnique` if any other
  tenferro value shares its storage, and leaves `READ_ONLY` clear. This is the
  path for parameters that tenferro allocates and an optimizer outside tenferro
  updates in place.
- `consumer` orders the consumer after tenferro: the runtime records an event on
  its stream and makes the consumer stream wait on it (`Stream`), or the caller
  synchronizes (`Synchronized`).
- The deleter may run on any thread (a Julia finalizer, a Python GC). It does not
  free memory: it records an event on the consumer stream given at export and
  queues the storage for stream-ordered release on the runtime, which frees it
  after that event. The queue is a mutex-protected list drained at poll points.

### Identity

A foreign storage reports the importing runtime's `allocation_domain()` (so
launch and raw-session domain checks pass) and an `allocation_id()` that is
stable per underlying CUDA allocation while any import of it is live: the engine
keeps a map from `(device, RANGE_START_ADDR)` to `AllocationId`. Two imports of
the same `CuArray`, or of two views of one allocation, share an id, so the
existing same-allocation and overlap checks (offsets and extents within one
allocation) see them as possibly aliasing. A fresh id per import would hide that
aliasing.

The `StorageIdentity` gains `origin: Pool | Foreign`. Pool accounting and the
release cap ignore `Foreign`.

### Read-only borrows

Every borrowed tensor is read-only inside tenferro:

- `BackendStorage::map_write` returns `ReadOnlyStorage`.
- `raw::Session::tensor_mut` refuses a read-only storage.
- In-place operations, donation and `_into` destinations check the flag before
  writing and fail with `ReadOnlyStorage`; they never fall back to a copy.

Reads, views (slice, permute, reshape that aliases) and use as an operand are
unrestricted. A view of a borrowed tensor is a read-only view of the same
storage with the same identity. `to_contiguous_read` of a non-compact view
materializes into pool memory, which is ordinary writable storage.

### The caller's mutation contract

tenferro values are immutable and carry no version counter, so tenferro cannot
detect a write made outside tenferro. The contract is:

> The producer must not write a borrowed allocation while any tenferro value
> that references it is alive: the imported tensor, its views, an eager leaf
> built from it, residuals saved for a backward pass, and cached values.

To make the contract checkable, import returns the tensor together with the
allocation's lease state:

```rust
pub struct ForeignLease { alloc: Weak<ForeignAllocation> }
impl ForeignLease {
    /// Number of live tenferro references to the allocation.
    pub fn outstanding(&self) -> usize;
    /// True once the owner's `release` has run.
    pub fn released(&self) -> bool;
}
```

In a training step the bridge imports parameters, runs `withgradient`, drops the
context, and the downstream optimizer may assert `lease.outstanding() == 0`
before its in-place update. A nonzero count names a tenferro value that still
reads the memory (typically a captured constant).

## tenferro-ad: borrowed leaves

`read_is_engine_ready` today accepts only compact host storage, so any CUDA leaf
goes through `to_contiguous_read`, which copies a borrowed CUDA read into fresh
pool memory. The leaf path changes to:

- A compact tensor whose storage belongs to the session engine's runtime
  (`allocation_domain()` equals the engine's domain) is retained without a copy,
  whether pool or foreign. `variable_from` and `constant_from` taking the tensor
  by value move it into the retained value.
- A non-compact view still materializes through `to_contiguous_read`.

This change also removes a copy for ordinary owned CUDA tensors, independent of
DLPack, and is the first PR (phase 0 below).

## Semantics the owner asked to pin

| question | answer |
|---|---|
| what does dropping a borrowed tensor do | drops its share of the `ForeignAllocation`; the owner's `release` runs after the last share is gone and the runtime stream has passed every read |
| clone | device tensors have no `Clone`; erased `Tensor` sharing shares the `ForeignAllocation` and never copies data |
| view and slice | a read-only view of the same storage, same identity |
| `allocation_id()` | `Some(id)`, stable per `(device, allocation base)` while live, shared by every import of that allocation |
| `allocation_domain()` | the importing runtime's domain; `origin = Foreign` in the identity |
| wrong device | `DeviceMismatch { expected, found }` |
| wrong context | `ContextMismatch` |
| strided or row-major input | `NonCompactLayout { strides }` |
| managed or host memory | `NotDeviceMemory { memory_type }` |

## Public API registration

The new items are not operations; they are an interop bridge. They go into the
`tenferro-gpu` exceptions block of the API registry as one bridge row
(`DlpackTensor`, `import_dlpack`, `import_dlpack_typed`, `export_dlpack`,
`export_dlpack_owned`, `ReadyOn`, `ForeignLease`, the error types), with rustdoc
examples, and `scripts/check-api-registry-conformance.py` passes.

## Phases and acceptance

Phase 0, tenferro-ad (no runtime change):
- Compact same-runtime CUDA leaves are retained without a copy.
- A counter test on a CUDA eager leaf shows zero device copies at leaf creation.
- Measured with Tenferro.jl's current D2D bridge: device copies and allocations
  per step before and after, MNIST MLP on the primerose A100.

Phase 1, `t4a-cuda-runtime`:
- `import_foreign`, `ReadyOn`, foreign drop through retirement, `ForeignOwner`,
  separate stats.
- GPU tests: validation matrix (each row of the table above), owner released
  exactly once and only after a queued kernel reading the memory completes
  (a long kernel followed by an immediate drop), `ReadyOn::Stream` ordering
  against a producer kernel on another stream, pool stats unchanged by imports.

Phase 2, `tenferro-gpu` and `tenferro-tensor`:
- DLPack ABI, import and export, identity map, read-only enforcement, registry row.
- CPU-only tests of the ABI parsing and layout validation (no device needed).
- GPU tests: round trip export then import returns the same pointer; two imports
  of one allocation share an `allocation_id`; every write path on a borrowed
  tensor fails with `ReadOnlyStorage`; `ImportRejected` returns the tensor and
  the deleter is not called; export deleter called from another thread frees
  only after the consumer stream's queued work.

Phase 3, eager leaves from imports:
- A borrowed `CuArray`-like allocation (allocated in the test through the CUDA
  driver, wrapped as DLPack) is an eager leaf in a forward and backward pass with
  zero device copies at import and leaf creation, gradients equal to the owned
  path bitwise, and `ForeignLease::outstanding() == 0` after the graph drops.

Every GPU test runs in the GPU lane on primerose; no paid GPU CI. Owned CUDA
tensors, the CPU path and the AD oracle tests are unchanged.

Downstream (Tenferro.jl, outside this repository): the bridge builds the managed
tensor with DLPack.jl, imports with `ReadyOn::Stream(CUDA.stream())`, and keeps
the D2D gradient copy until a writable-destination design exists.

## Open questions

- Which DLPack version DLPack.jl emits for `CuArray` (versioned or legacy
  `DLManagedTensor`); import must accept what it emits.
- Whether `CU_POINTER_ATTRIBUTE_RANGE_START_ADDR` returns the individual
  allocation for memory from CUDA.jl's stream-ordered pool (`cuMemAllocAsync`),
  which the identity map relies on.
- Whether the t4a-gpu-backend maintainers prefer the foreign origin inside
  `Alloc` (this design) or a separate buffer type accepted by `Arg` and
  `RawScope::register`.
- Writable borrows for gradient out-parameters: a later design, once read-only
  borrows have shipped.

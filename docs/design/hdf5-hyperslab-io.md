# Hyperslab (Partial) I/O and Parallel Transfer in `tenferro-hdf5` (#2654)

## Status

**Design record and Phase 2 proposal.** Tracks
[tensor4all/tenferro-rs#2654](https://github.com/tensor4all/tenferro-rs/issues/2654)
(extending the v1 scope of `tenferro-hdf5` from `#2611`; sibling to `tenferro-mpi`
collectives in `#2655`).

- **Baseline:** `tenferro-rs` `main` at `4ab2415a5c10` (`crates/tenferro-hdf5`
  `0.1.0`, `publish = true`, `default = []`, `hdf5` feature depending on
  `hdf5-rt = "0.1"` pinned to published `0.1.0` in `Cargo.lock`).
- **Part 1 (serial contiguous-box hyperslab I/O): shipped.** Implemented in
  PR `#3119` (`crates/tenferro-hdf5/src/hyperslab.rs`, `src/error.rs`,
  `src/schema.rs`, `tests/hyperslab.rs`, `tests/negative.rs`,
  `tests/allocations.rs`, `tests/interop.rs`).
- **Part 2 (parallel / MPI-IO transfer): deferred from `tenferro-hdf5` today.**
  Recommended path is an MPI-agnostic `DatasetTransfer` (DXPL) pass-through once
  `hdf5-rt` publishes its DXPL/MPIO release (`hdf5-rt#44`/`#46`), with zero MPI
  dependency in `tenferro-hdf5`.
- **Scope of this document:** consolidates the durable design contract under
  `docs/design/` (alongside [mpi-transport.md](./mpi-transport.md) and
  [hdf5-io.md](../guides/hdf5-io.md), superseding the working note
  `ai/design/hdf5-hyperslab-io.md` from PR `#3162`, which is now a pointer to
  this document). Contains no code, test, or Cargo changes, and makes no
  unmeasured performance claims.

---

## 1. Hyperslab (Partial) I/O API Shape

`tenferro-hdf5` preserves all v1 invariants from `#2611`:

- **No hidden device transfer:** backend-resident tensors fail with
  `Error::NotHostResident`.
- **No hidden copy or compaction:** non-compact views fail with
  `Error::NotCompact`; writes read straight from host storage, allocating reads
  allocate one payload buffer, and `_into` reads perform zero payload
  allocations.
- **No numeric conversion:** dtypes, shapes, and bit patterns round-trip
  unchanged.
- **No overwrite or path policy:** the caller owns `hdf5::File` and
  `hdf5::Group` handles; a taken link name fails with `Error::AlreadyExists`.
- **Single backend, optional edge:** `default = []`; `--features hdf5` enables
  `hdf5-rt` (re-exported as `tenferro_hdf5::hdf5`), which loads `libhdf5` at
  run time via `dlopen`. Handles from a statically or dynamically linked
  `hdf5-metno` cannot be mixed with `hdf5-rt` in one process.

### 1.1 Shipped Serial Contiguous-Box API (Phase 1, PR `#3119`)

Defined in `crates/tenferro-hdf5/src/hyperslab.rs` and re-exported from
`crates/tenferro-hdf5/src/lib.rs` behind `#[cfg(feature = "hdf5")]`:

```rust
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CreateOptions {
    /// Column-major chunk shape (stored reversed in HDF5).
    /// `None` uses contiguous layout without filters, or HDF5 default chunking with filters.
    pub chunk: Option<Vec<usize>>,
    /// Deflate (gzip) compression level, 0..=9.
    pub deflate: Option<u8>,
    /// Enable the shuffle filter (applied strictly before deflate).
    pub shuffle: bool,
}

pub fn create_dataset<T>(
    group: &Group,
    name: &str,
    shape: &[usize],
    options: &CreateOptions,
) -> Result<Dataset, Error>
where
    T: TensorScalar + H5Type;

pub fn create_dataset_dtype(
    group: &Group,
    name: &str,
    dtype: DType,
    shape: &[usize],
    options: &CreateOptions,
) -> Result<Dataset, Error>;

pub fn write_hyperslab<T, R, D>(
    group: &Group,
    name: &str,
    offset: &[usize],
    view: TypedTensorView<'_, T, R, D>,
) -> Result<(), Error>
where
    T: TensorScalar + H5Type,
    R: TensorRank,
    D: Representation;

pub fn write_hyperslab_tensor(
    group: &Group,
    name: &str,
    offset: &[usize],
    tensor: &Tensor,
) -> Result<(), Error>;

pub fn read_hyperslab<T, R>(
    group: &Group,
    name: &str,
    offset: &[usize],
    count: &[usize],
    options: &ReadOptions,
) -> Result<TypedTensor<T, R, Host>, Error>
where
    T: TensorScalar + H5Type,
    R: TensorRank;

pub fn read_hyperslab_tensor(
    group: &Group,
    name: &str,
    offset: &[usize],
    count: &[usize],
    options: &ReadOptions,
) -> Result<Tensor, Error>;

pub fn read_hyperslab_into<T, R, D>(
    group: &Group,
    name: &str,
    offset: &[usize],
    destination: &mut TypedTensorViewMut<'_, T, R, D>,
) -> Result<(), Error>
where
    T: TensorScalar + H5Type,
    R: TensorRank,
    D: Representation;
```

Design notes on the shipped surface:

- `create_dataset` / `create_dataset_dtype` allocate the dataset dataspace and
  write the three v1 schema attributes (`type = "tenferro.Tensor"`,
  `version = 1`, `dtype`) immediately, unlinking the dataset on attribute write
  failure. Any whole-dataset call (`read_info`, `read_typed`, `read_tensor`)
  works immediately afterwards; unwritten elements read as HDF5's zero fill
  value (`false` for `bool`).
- On `write_hyperslab*` and `read_hyperslab_into`, `count` is implicit from the
  source view's or destination view's logical shape, eliminating a redundant
  length-mismatch failure mode.
- On `read_hyperslab*`, `ReadOptions::max_elements` bounds the selected box
  (`count`), not the global dataset shape.

### 1.2 Selection Type and Additive Extensions (API Sketch)

Phase 1 intentionally takes bare `offset: &[usize]` (and `count: &[usize]` on
allocating reads) for contiguous boxes. Two additive extensions fit cleanly
without breaking Phase 1:

1. **Phase 2 — MPI-agnostic transfer property pass-through** (blocked on
   `hdf5-rt` releasing `DatasetTransfer`, see §2):

   ```rust
   pub fn write_hyperslab_with_transfer<T, R, D>(
       group: &Group,
       name: &str,
       offset: &[usize],
       view: TypedTensorView<'_, T, R, D>,
       transfer: &hdf5::plist::DatasetTransfer,
   ) -> Result<(), Error>
   where
       T: TensorScalar + H5Type,
       R: TensorRank,
       D: Representation;

   pub fn write_hyperslab_tensor_with_transfer(
       group: &Group,
       name: &str,
       offset: &[usize],
       tensor: &Tensor,
       transfer: &hdf5::plist::DatasetTransfer,
   ) -> Result<(), Error>;

   pub fn read_hyperslab_with_transfer<T, R>(
       group: &Group,
       name: &str,
       offset: &[usize],
       count: &[usize],
       options: &ReadOptions,
       transfer: &hdf5::plist::DatasetTransfer,
   ) -> Result<TypedTensor<T, R, Host>, Error>
   where
       T: TensorScalar + H5Type,
       R: TensorRank;

   pub fn read_hyperslab_tensor_with_transfer(
       group: &Group,
       name: &str,
       offset: &[usize],
       count: &[usize],
       options: &ReadOptions,
       transfer: &hdf5::plist::DatasetTransfer,
   ) -> Result<Tensor, Error>;

   pub fn read_hyperslab_into_with_transfer<T, R, D>(
       group: &Group,
       name: &str,
       offset: &[usize],
       destination: &mut TypedTensorViewMut<'_, T, R, D>,
       transfer: &hdf5::plist::DatasetTransfer,
   ) -> Result<(), Error>
   where
       T: TensorScalar + H5Type,
       R: TensorRank,
       D: Representation;
   ```

   Whether `Dataset`-borrowing overloads should also be provided so collective
   callers avoid repeated `H5Dopen`/`H5Dclose` and attribute reads is tracked in
   [Open Question 1](#5-open-questions-for-the-owner).

2. **Phase 3 (optional, on demand) — File-side strided selection (`step >= 1`):**

   If a caller later needs strided file selections into/from a compact host
   tensor, `hdf5-rt 0.1.0` already supports `step >= 1` on the file dataspace
   via `SliceOrIndex::SliceCount`. An additive selection descriptor suffices:

   ```rust
   #[derive(Debug, Clone, Copy, PartialEq, Eq)]
   #[non_exhaustive]
   pub struct HyperslabSelection<'a> {
       /// Column-major start index per axis.
       pub offset: &'a [usize],
       /// Column-major number of selected elements per axis.
       pub count: &'a [usize],
       /// Optional column-major file stride per axis (`None` means `1` on every axis).
       pub step: Option<&'a [usize]>,
   }
   ```

   Validation per axis `i`: `step[i] >= 1` (else a new `Error::InvalidStep`);
   if `count[i] == 0`, require `offset[i] <= shape[i]`; if `count[i] > 0`,
   require checked `offset[i] + (count[i] - 1) * step[i] < shape[i]`.
   `block > 1` and multi-slab unions stay out of scope (not needed by
   `pencil-rs`).

### 1.3 Dtype, Shape, Layout, and `bool` Handling

- **Supported dtypes:** `f32`, `f64`, `c32`, `c64`, `i32`, `i64`, `bool` (v1
  schema table in [hdf5-io.md](../guides/hdf5-io.md)). `DType::External` is
  rejected with `Error::UnsupportedDType`.
- **Column-major ↔ HDF5 C-order dimension reversal:**
  Tenferro stores dense buffers in column-major order (axis `0` varies fastest),
  while HDF5 dataspaces are C-order (last axis varies fastest). Storing the
  shape, chunk shape, offset, count, and optional step **reversed** makes a
  column-major box `[o_0..o_0+c_0, ..., o_{n-1}..o_{n-1}+c_{n-1}]` identical in
  memory order to the C-order HDF5 box
  `[o_{n-1}..o_{n-1}+c_{n-1}, ..., o_0..o_0+c_0]`. Both write and read directions
  transfer directly without transposition or staging copies. In `h5py`, the
  logical tensor is `np.asarray(dataset).T`.
- **Rank 0:** stored as an HDF5 scalar dataspace (`Extents::Scalar`). Only an
  empty `offset = &[]` and `count = &[]` are valid; the HDF5 selection is
  `Selection::All`.
- **Compact host sub-views vs. non-compact strided views:**
  - Compact column-major host views at a non-zero buffer offset pass
    `is_col_major_contiguous()` and work zero-copy (`view.as_slice()` on write;
    `host_storage_mut()[start..start + elements]` on `read_hyperslab_into`).
  - Non-compact strided views (permuted, non-unit, negative, or broadcast
    strides) remain rejected with `Error::NotCompact`. Neither `hdf5-rt 0.1.0`
    nor its unreleased `main` exposes strided memory dataspaces, `hdf5_rt::sys`
    is `#[doc(hidden)]`, and raw C `H5Sselect_hyperslab` cannot express negative
    strides, broadcast strides, or axis permutations without copying anyway.
    Callers compact explicitly when needed.
- **`bool` safety (zero-copy, UB-free):**
  `bool` is encoded as an `i8` enum `{FALSE = 0, TRUE = 1}`.
  - `write_hyperslab` writes `&[bool]` directly (`bool` and `i8` have matching
    size/alignment and `0`/`1` representation).
  - `read_hyperslab` reads into `Vec<i8>`, checks every byte is `0 | 1` (else
    `Error::InvalidBool { flat_index, byte }`), and reinterprets that single
    allocation into `Vec<bool>`.
  - `read_hyperslab_into` reinterprets the destination slice as `&mut [i8]`
    behind an RAII `ZeroOnDrop` guard, reads into it, validates every byte, and
    disarms the guard only on success. On any HDF5 failure mid-read, invalid
    byte, or unwind, the guard fills the target slice with `0` (`false`) so no
    invalid `bool` bit pattern is ever observable.

### 1.4 Error Cases and Pre-Transfer Validation

Metadata, dtype, rank, hyperslab bounds, compactness, host-residency, overflow,
and `ReadOptions::max_elements` checks execute before any payload write, payload
read, or payload allocation. A call rejected during these pre-transfer checks
leaves the dataset and (for `read_hyperslab_into`) the caller's destination
unchanged; on `create_dataset*`, an attribute-write failure after dataset
creation unlinks the dataset (`group.unlink(name)`).

Payload validation and mid-transfer HDF5 errors are **not** pre-transfer:

- **`bool` payload validation runs only after the transfer** (`validate_bools`
  in `crates/tenferro-hdf5/src/hyperslab.rs`). On allocating reads
  (`read_hyperslab*`), the payload is read into a `Vec<i8>` and validated before
  reinterpreting as `Vec<bool>`, returning `Error::InvalidBool` on any byte
  outside `{0, 1}`. On `read_hyperslab_into`, HDF5 reads directly into the
  destination slice under `ZeroOnDrop`, and **both** post-transfer
  `Error::InvalidBool` **and** a mid-read `Error::Hdf5` (or unwind) drop the
  guard armed and **reset the entire destination slice to `false`**, overwriting
  its prior contents so no invalid `bool` bit pattern is ever observable.
- **Non-`bool` mid-transfer HDF5 failures** (`Error::Hdf5` from
  `write_slice_raw` or `read_slice_into_raw`) occur during the HDF5 call itself
  and do not guarantee that the dataset or destination slice was left untouched.
- **`Error::InvalidName` applies only to dataset creation** (`create_dataset*`
  calls `schema::validate_name`). Hyperslab lookups (`write_hyperslab*`,
  `read_hyperslab*`, `read_hyperslab_into`) go through `read::load`, which
  passes `name` straight to `group.dataset(name)` and maps any open failure to
  `Error::Hdf5 { op: "group.dataset", .. }`.

| Condition | Error variant (`crates/tenferro-hdf5/src/error.rs`) |
| --- | --- |
| Empty, `.`, `..`, `/`, or NUL in `name` on `create_dataset*` (hyperslab lookups pass `name` straight to `group.dataset`, yielding `Error::Hdf5`) | `Error::InvalidName { name }` |
| Dataset rank `> 32` (`H5S_MAX_RANK`) on `create_dataset*` | `Error::RankTooLarge { rank }` |
| Link `name` already exists on `create_dataset*` | `Error::AlreadyExists { name }` |
| Missing/foreign/malformed v1 attributes, null dataspace, HDF5 datatype mismatch | `Error::Schema { name, violation }` |
| `version != 1` | `Error::UnsupportedVersion { found, supported }` |
| `DType::External` | `Error::UnsupportedDType { dtype }` |
| Dataset dtype differs from requested `T` or tensor dtype | `Error::DTypeMismatch { expected, found }` |
| Static `Rank<N>` differs from `count.len()` | `Error::RankMismatch { expected, found }` |
| `offset.len() != shape.len()` or `count.len() != shape.len()` | `Error::HyperslabRankMismatch { expected, actual }` |
| Any axis fails checked `offset[i] + count[i] <= shape[i]` (including overflow) | `Error::HyperslabOutOfBounds { offset, count, shape }` |
| Non-compact column-major view/destination | `Error::NotCompact { shape, strides }` |
| Backend/GPU-resident tensor or destination | `Error::NotHostResident { op, source }` |
| Element or byte count overflows `usize` / `isize::MAX` | `Error::ShapeOverflow { dims }` |
| Selected box elements exceed `ReadOptions::max_elements` | `Error::ElementLimit { elements, limit }` |
| Stored `bool` byte not in `{0, 1}` (validated **after** payload read; resets destination slice to `false` in `read_hyperslab_into`) | `Error::InvalidBool { flat_index, byte }` |
| Text attribute value cannot be encoded as an HDF5 string on `create_dataset*` | `Error::InvalidAttributeValue { name, value }` |
| Underlying HDF5 failure (e.g. `group.dataset` lookup failure, bad chunk rank, zero chunk extent, missing filter, read-only file, or mid-transfer read/write error) | `Error::Hdf5 { op, source }` |
| Tensor layout-check or constructor rejection | `Error::Tensor { source }` |
| *(Phase 3, if added)* `step[i] == 0` | `Error::InvalidStep { axis, step }` |

### 1.5 Mapping onto HDF5 Dataspaces, Selections, and Existing Reader/Writer

| Step | Existing / target `hdf5-rt` surface | Dataspace / selection behavior |
| --- | --- | --- |
| Dataset creation | `group.new_dataset::<T>().chunk(rev_chunk).shuffle().deflate(lvl).shape(file_extents(shape)).create(name)` + `schema::write_attributes` | File dataspace uses reversed extents (`Extents::Scalar` for rank 0); filters added in strict order `shuffle` then `deflate`. |
| Metadata load & validation | `read::load(group, name, op)` → `group.dataset(name)`, `schema::read_attributes`, `space().extents()`, `schema::check_datatype` | Shared identically with whole-dataset `read_info` / `read_typed` / `read_tensor`. |
| File selection construction | `Selection::All` (rank 0) or `Selection::Hyperslab(Hyperslab::from(slices))` with reversed `SliceOrIndex::SliceCount { start, step: 1, count, block: 1 }` | Selects the exact C-order box in the file dataspace (`H5Sselect_hyperslab`). |
| Box write (serial) | `dataset.as_writer().write_slice_raw(data, selection)` | `hdf5-rt` builds a 1-D dense memory dataspace (`Dataspace::try_new([npoints])`), checks `data.len() == npoints`, and calls `H5Dwrite`. |
| Box read (alloc / into, serial) | `dataset.as_reader().read_slice_into_raw(selection, buf)` | Same 1-D dense memory dataspace (`buf.len() == npoints`) and `H5Dread`; no `ndarray` allocation. |
| Future DXPL transfer (Phase 2) | `dataset.as_writer().dxpl(transfer).write_slice_raw(...)` / `dataset.as_reader().dxpl(transfer).read_slice_into_raw(...)` (exact builder name per released `hdf5-rt`) | Passes caller's `DatasetTransfer` (`H5P_DATASET_XFER`) to `H5Dwrite`/`H5Dread`; **must not** short-circuit empty counts (see below). |

**Why raw-slice `hdf5-rt` hooks instead of alternatives:**

- Calling `hdf5_rt::sys::H5Dread`/`H5Dwrite` directly would depend on a
  `#[doc(hidden)]` module and require manually acquiring `hdf5_rt::sync`'s
  global lock.
- Going through `hdf5-rt`'s `ndarray` methods (`write_slice` / `read_slice`)
  cannot support zero-allocation `read_hyperslab_into` (`read_slice` always
  allocates an `ndarray::Array`) and couples `tenferro-hdf5`'s `ndarray`
  version to `hdf5-rt`.

**Empty-count semantics and the collective deadlock hazard:**

In serial mode (`crates/tenferro-hdf5/src/hyperslab.rs`, lines 276, 502, 596),
an empty box (`elements == 0`, e.g. `count[i] == 0` with `offset[i] <= shape[i]`)
is validated and then returns `Ok(...)` without calling `hdf5-rt`. That is safe
and fast serially, **but under `H5FD_MPIO_COLLECTIVE`, skipping `H5Dread` or
`H5Dwrite` on any rank with `0` elements deadlocks every other rank in the file
communicator.** Phase 2's `*_with_transfer` entry points must therefore bypass
the empty-count early return and enter `hdf5-rt` with an empty selection
(`H5S_SEL_NONE`, handled by `hdf5-rt`'s `ParticipateEmpty` contract).

---

## 2. Parallel Transfer (MPI-IO): Options, Costs, and Recommendation

The central design question in `#2654` is whether `tenferro-hdf5` should offer a
parallel (MPI-IO) transfer path — e.g. a `parallel` feature exposing collective
MPI-IO transfers — or remain serial / MPI-free.

### 2.1 Options Evaluated

| Option | Description | Dependency & build cost | Maintenance & correctness cost |
| --- | --- | --- | --- |
| **A. `parallel` feature in `tenferro-hdf5` (MPI + FAPL + DXPL)** | Add an optional `parallel` feature pulling `rsmpi-rt` and parallel `hdf5-rt`, plus communicator/FAPL/collective helpers in `tenferro-hdf5`. | Adds an MPI dependency edge to `tenferro-hdf5`; requires a parallel `libhdf5` build (`libhdf5-mpich` / `libhdf5-openmpi`) and multi-rank CI arms; **blocked today** because published `hdf5-rt 0.1.0` has no `mpio` FAPL or `DatasetTransfer` API. | Re-introduces MPI crate identity and `links = "mpi"` constraints (see [mpi-transport.md](./mpi-transport.md)); blurs ownership with `tenferro-mpi` (`#2655`) and `pencil-io`; must handle cross-rank error agreement to avoid collective deadlocks. |
| **B. Serial-only `tenferro-hdf5` permanently** | `tenferro-hdf5` never accepts a DXPL; `pencil-io` implements all parallel HDF5 I/O directly on `hdf5-rt` or `hdf5-metno`. | Zero new dependencies in `tenferro-hdf5`. | Forces `pencil-io` to duplicate tenferro v1 schema validation, dimension reversal, `bool` `ZeroOnDrop` checks, and `TypedTensorView` compactness checks, or to mix linked `hdf5-metno` with `dlopen`-loaded `hdf5-rt` (incompatible handles in one process). |
| **C. Keep `tenferro-hdf5` MPI-free now; add thin MPI-agnostic DXPL pass-through after `hdf5-rt` releases it (Recommended)** | Keep `tenferro-hdf5` completely MPI-free today (`hdf5-rt 0.1.0`). Once `hdf5-rt` publishes its `DatasetTransfer` + `mpio` release (`hdf5-rt#44`/`#46`, e.g. `0.2.0`), add `*_with_transfer(..., transfer: &hdf5::plist::DatasetTransfer)` entry points without any MPI dependency in `tenferro-hdf5`. | Zero MPI dependency in `tenferro-hdf5` now and in Phase 2; only a semver bump to `hdf5-rt` when published. | Preserves one single `hdf5-rt` handle identity, reuses all v1 schema/layout/bool validation in `tenferro-hdf5`, and keeps MPI lifecycle, FAPL creation, and cross-rank preflight strictly in the caller (`pencil-io`). |

### 2.2 Independent vs. Collective Transfers (Chunked Parallel HDF5 vs. Serial/Independent Path)

Once a caller opens a file with `hdf5-rt`'s `mpio` FAPL, `DatasetTransfer`
(`H5FD_MPIO_INDEPENDENT` vs. `H5FD_MPIO_COLLECTIVE`) controls **only the dataset
payload transfer** (`H5Dread`/`H5Dwrite`), **not** HDF5 metadata operations
(`H5Dopen`/`H5Dclose`, and attribute reads when collective metadata reads are
enabled). The table below describes payload-transfer behavior on an
already-opened dataset handle; metadata synchronization depends on the handle
granularity tracked in [Open Question 1](#5-open-questions-for-the-owner):

| Property | Serial path (non-MPIO file) | Parallel file, independent DXPL (`H5FD_MPIO_INDEPENDENT`) | Parallel file, collective DXPL (`H5FD_MPIO_COLLECTIVE`) |
| --- | --- | --- | --- |
| Payload-transfer synchronization (already-opened dataset) | Single process; none. | None for `H5Dread`/`H5Dwrite` on an already-opened dataset handle (subset or empty-count ranks cannot deadlock the payload call). **Does not** make `(&Group, &str)` wrappers safe for subset-rank calls, because each wrapper still opens/closes the dataset (`H5Dopen`/`H5Dclose`) and reads schema attributes inside the call. | Strict lockstep across **all** ranks in the file communicator for `H5Dread`/`H5Dwrite`, including `0`-element ranks (`H5S_SEL_NONE`). |
| Local pre-validation error on one rank | Returns typed `Error` locally. | On an already-opened handle, returns typed `Error` on the failing rank only (all ranks still close the dataset collectively later). Through a `(&Group, &str)` wrapper, an early return on one rank before/during internal `H5Dopen`/`H5Dclose` or collective attribute reads can still deadlock peers unless preflight runs first. | **Deadlocks peers** if the failing rank returns before `H5Dread`/`H5Dwrite` (or before internal `H5Dopen`/`H5Dclose` on a `(&Group, &str)` wrapper) unless callers run cross-rank preflight first. |
| Chunked + filtered/compressed datasets | Supported for reads and writes. | **Allowed by HDF5 for reads**; disallowed by HDF5 for parallel filtered writes. | Supported for reads and **required by HDF5 for parallel filtered writes** (note: must be tested against Open MPI 4.1.6 collective-write data loss documented in `pencil-rs`). |
| Parallel-FS access pattern | N/A (single writer; multi-rank requires file-per-rank or gather-to-root). | Each rank issues independent POSIX/MPI-IO operations; simple when boxes align with chunks or disjoint contiguous ranges. | Enables MPI-IO/ROMIO two-phase aggregation across ranks for strided or shared-chunk access, at the cost of collective synchronization. |

**Independent payload transfer vs. collective metadata, and preflight ordering:**

- In parallel HDF5, dataset open/close (`H5Dopen`/`H5Dclose`) and collective
  attribute reads are collective metadata operations, independent of the DXPL
  transfer mode. Passing `H5FD_MPIO_INDEPENDENT` to a `(&Group, &str)` wrapper
  therefore does **not** make that wrapper safe for subset-rank calls, because
  every call opens the dataset via `group.dataset(name)`, reads the three schema
  attributes, and drops (closes) the `Dataset` handle inside the call.
- The distributed caller's cross-rank preflight (all-reducing local validation
  status across the file communicator) must precede **whichever collective HDF5
  operation is entered next**:
  1. Before any collective metadata operation (dataset creation, opening/closing,
     and attribute reads — which for a `(&Group, &str)` wrapper means before
     calling the wrapper at all, even with an independent DXPL).
  2. Before any collective payload transfer (`H5FD_MPIO_COLLECTIVE`
     `H5Dread`/`H5Dwrite`, including having `0`-element ranks participate with
     `H5S_SEL_NONE`).
  Only on an already-opened dataset handle (whose open/validation and later
  close are matched collectively across all ranks) can `H5FD_MPIO_INDEPENDENT`
  payload transfers run on a subset of ranks without per-transfer cross-rank
  preflight.

No throughput or latency numbers are claimed here; whether independent or
collective partial reads are faster for a given pencil decomposition depends on
chunk layout, MPI-IO implementation, and parallel filesystem, and must be
measured on the target machine before choosing collective reads over independent
reads.

### 2.3 Recommendation and Ownership Boundary with `tenferro-mpi` (`#2655`)

**Recommendation: adopt Option C.**

1. **Do not add a `parallel` feature or MPI dependency to `tenferro-hdf5`.**
   Published `hdf5-rt 0.1.0` lacks `mpio` and `DatasetTransfer`, and keeping
   `tenferro-hdf5` MPI-free preserves `#2611`'s single-responsibility boundary
   and avoids duplicating `tenferro-mpi`'s `rsmpi-rt` backend/ABI selection
   machinery ([mpi-transport.md](./mpi-transport.md)).
2. **Add only a thin, MPI-agnostic `DatasetTransfer` pass-through in Phase 2**
   once `hdf5-rt` publishes its DXPL/MPIO release (`hdf5-rt#44`/`#46`), with
   the empty-count early-return bypassed so `H5S_SEL_NONE` participates cleanly
   in collective calls.
3. **Clear layered ownership across the stack:**
   - **`tenferro-mpi` (`#2655`):** owns blocking point-to-point and per-rank
     collective tensor transport (`alltoallv`, `allreduce`, `gatherv`) on a
     borrowed `rsmpi-rt` communicator, including always-on collective preflight
     so a local error on one rank never hangs peers.
   - **`tenferro-hdf5` (`#2654`):** owns the v1 tensor schema, column-major ↔
     C-order reversal, pre-transfer validation, zero-copy/UB-safe host payload
     transfer (including `bool`), and (in Phase 2) passing a caller-supplied
     `DatasetTransfer` straight through to `hdf5-rt`.
   - **Distributed caller (`pencil-io`):** owns MPI initialization/finalization,
     communicator/`MPI_Info` handles and `mpio` FAPL, collective HDF5 metadata
     operations (creating/opening/closing groups and datasets with matching
     shape/chunk/filters), non-overlapping write ranges, cross-rank preflight
     agreement before any collective metadata operation or collective payload
     transfer, and transfer-mode selection
     (defaulting partial reads to `H5FD_MPIO_INDEPENDENT` and opting into
     `H5FD_MPIO_COLLECTIVE` for parallel filtered writes or benchmark-justified
     all-rank redistributions).

---

## 3. Phased Plan and First Follow-Up Implementation PR

### 3.1 Phases

| Phase | Scope | Prerequisite | Status |
| --- | --- | --- | --- |
| **Phase 0** | Whole-dataset v1 adapter (`write_typed`, `write_tensor`, `read_typed[_with]`, `read_tensor[_with]`, `read_info`), schema v1, allocation & h5py interop tests (`#2611`). | `hdf5-rt` | Shipped |
| **Phase 1** | Serial contiguous-box hyperslab I/O (`CreateOptions`, `create_dataset*`, `write_hyperslab*`, `read_hyperslab*`, `read_hyperslab_into`), `HyperslabRankMismatch` / `HyperslabOutOfBounds`, round-trip / negative / allocation / h5py tests (`#2654` part 1). | `hdf5-rt 0.1.0` (`hdf5-rt#38`) | Shipped (PR `#3119`) |
| **Phase 2** | MPI-agnostic DXPL pass-through (`*_with_transfer`), bypassing empty-count early return so `H5S_SEL_NONE` (`ParticipateEmpty`) works under collective MPI-IO. Zero MPI dependency in `tenferro-hdf5`. | Published `hdf5-rt` release carrying `DatasetTransfer` + `ParticipateEmpty` (`hdf5-rt#44`/`#46`) | **Next implementation PR** |
| **Phase 3 (optional)** | File-side strided selection (`HyperslabSelection` with `step >= 1`, `Error::InvalidStep`). | Concrete caller requirement (no `hdf5-rt` bump needed) | Deferred (YAGNI) |

### 3.2 First Follow-Up Implementation PR (Phase 2)

Because Phase 1 is already merged on `main` (PR `#3119`), the first unimplemented
PR for `#2654` is **Phase 2: MPI-agnostic DXPL pass-through**.

**Gate to start:** `hdf5-rt` publishes a crates.io release containing
`DatasetTransfer` and the `ParticipateEmpty` (`H5S_SEL_NONE`) empty-selection
contract (no git dependency in `crates/tenferro-hdf5/Cargo.toml`, preserving
`publish = true`).

**Files touched (expected):**

- `crates/tenferro-hdf5/Cargo.toml` and root `Cargo.lock`: bump `hdf5-rt`
  version requirement to the published DXPL-capable release.
- `crates/tenferro-hdf5/src/hyperslab.rs`: add `write_hyperslab_with_transfer`,
  `write_hyperslab_tensor_with_transfer`, `read_hyperslab_with_transfer`,
  `read_hyperslab_tensor_with_transfer`, and `read_hyperslab_into_with_transfer`
  (plus `Dataset`-borrowing overloads if Open Question 1 settles on them),
  sharing one internal helper path with the serial entry points and bypassing
  the `elements == 0` early-return whenever a `DatasetTransfer` is supplied.
- `crates/tenferro-hdf5/src/lib.rs`: re-export the new functions and document
  collective participation / caller preflight rules in crate-level docs and `# Errors`.
- `crates/tenferro-hdf5/tests/hyperslab.rs`, `tests/negative.rs`,
  `tests/allocations.rs`: Phase 2 acceptance tests below.
- `docs/guides/hdf5-io.md` and `docs/design/hdf5-hyperslab-io.md`: update user
  guide and move Phase 2 status to shipped.

**Acceptance tests for the Phase 2 PR:**

1. **DXPL round-trip (`tests/hyperslab.rs`):** exercise all five
   `*_with_transfer` functions with `hdf5::plist::DatasetTransfer::default()`
   across all 7 dtypes (`f32`, `f64`, `c32`, `c64`, `i32`, `i64`, `bool`),
   ranks 0 to 3, partial last blocks, chunked + shuffled + deflated datasets,
   and compact non-zero-offset sub-views.
2. **Empty-count participation (`tests/hyperslab.rs`):** verify that an
   empty-count (`count[i] == 0` with `offset[i] <= shape[i]`) call through
   `*_with_transfer` succeeds on both empty and non-empty datasets via `hdf5-rt`'s
   `H5S_SEL_NONE` / `ParticipateEmpty` path (not short-circuited), leaves file
   contents unchanged on write, and returns an empty tensor of shape `count` on
   read.
3. **Negative, pre-transfer atomicity, and `bool` reset (`tests/negative.rs`):**
   on the `*_with_transfer` entry points, verify pre-transfer rejections
   (out-of-bounds, `offset + count` overflow, rank mismatch, dtype mismatch,
   non-compact source/destination, backend-resident tensor), asserting the exact
   `Error` variant and unchanged dataset/destination contents; separately verify
   post-transfer `Error::InvalidBool` (and mid-read `bool` failure) on
   `read_hyperslab*_with_transfer` and `read_hyperslab_into_with_transfer`,
   asserting `Error::InvalidBool` (or `Error::Hdf5`) and that
   `read_hyperslab_into_with_transfer` resets the destination slice to `false`
   via `ZeroOnDrop` rather than preserving its prior contents.
4. **Allocation budget (`tests/allocations.rs`):** assert `0` payload-sized
   allocations for `write_hyperslab_with_transfer` and
   `read_hyperslab_into_with_transfer`, and exactly `1` payload-sized allocation
   for `read_hyperslab_with_transfer` (for both `f64` and `bool`, matching the
   existing Phase 1 allocation tests).
5. **Multi-rank collective acceptance test (in `pencil-io`, or optional MPI-HDF5
   harness if Open Question 2 opts in):** `>= 2` ranks open one file with `mpio`
   FAPL, collectively create a chunked + shuffled + deflated dataset, write
   disjoint hyperslabs collectively (including one rank with an empty box
   `count = 0`), and verify one rank reads back the exact global tensor; run
   against Open MPI (covering the Open MPI 4.1.6 collective-write bug noted in
   `pencil-rs`) and MPICH.

---

## 4. Testing Strategy

All `tenferro-hdf5` tests live behind `required-features = ["hdf5"]` so default
workspace runs require neither `libhdf5` nor MPI, and run in the dedicated
`hdf5-adapter` CI lane (`cargo test -p tenferro-hdf5 --features hdf5`, plus
`TENFERRO_HDF5_INTEROP=1` for `h5py`).

- **Functional round-trip (`tests/hyperslab.rs`):** small fixed-size tensors
  (ranks 0–3, all 7 dtypes, tiled disjoint boxes, partial last blocks, empty
  boxes, chunking + shuffle/deflate order, static `Rank<N>`, `ReadOptions`
  element limit, compact offset sub-views).
- **Negative & refusal checks (`tests/negative.rs`):** `Error` and
  `SchemaViolation` variants, asserting pre-transfer rejections leave the
  dataset and destination unchanged, `create_dataset*` failures leave no link
  behind, and `bool` validation failures never leak an invalid `bool` (resetting
  the `read_hyperslab_into` destination slice to `false`).
- **Allocation counting (`tests/allocations.rs`):** custom `GlobalAlloc`
  wrapper proving `0` payload allocations on writes and `_into` reads and
  exactly `1` owned payload allocation on allocating reads.
- **Cross-tool interop (`tests/interop.rs` + `tests/interop/h5py_check.py`):**
  round-trips chunked/shuffled/deflated hyperslab-assembled datasets with `h5py`
  (`np.asarray(ds).T`) and verifies malformed `bool` / UTF-8 rejection.

---

## 5. Open Questions for the Owner

1. **Handle granularity for Phase 2 (`(&Group, &str)` vs. `&Dataset` / validated-dataset handle):**
   Today's `write_hyperslab*` and `read_hyperslab*` call `group.dataset(name)`
   (`H5Dopen`), re-read the three schema attributes, and drop the `Dataset`
   (`H5Dclose`) on every invocation. In parallel HDF5, `H5Dopen`/`H5Dclose` (and
   attribute reads when collective metadata reads are enabled) are collective
   metadata operations, distinct from the payload transfer (`H5Dread`/`H5Dwrite`)
   governed by `DatasetTransfer`. An independent DXPL (`H5FD_MPIO_INDEPENDENT`)
   therefore does **not** make `(&Group, &str)` wrappers safe for subset-rank
   calls or avoid collective metadata synchronization: callers must still run
   cross-rank preflight before entering the wrapper (preceding its collective
   open/attribute-read/close). A pre-opened `&Dataset` or validated-dataset
   handle instead separates collective metadata (one collective open/validate
   and one collective close, preceded by metadata preflight) from per-slab
   payload transfer — allowing `H5FD_MPIO_INDEPENDENT` payload transfers on a
   subset of ranks without per-slab collective synchronization, while
   `H5FD_MPIO_COLLECTIVE` payload transfers remain preceded by per-transfer
   cross-rank preflight. Keeping the handle choice open: should Phase 2 add a
   validated-dataset handle or `&Dataset`-taking `*_with_transfer` API alongside
   (or instead of) the `(&Group, &str)` signatures?
2. **Where multi-rank MPIO collective tests live:**
   With Option C, `tenferro-hdf5` has no MPI dependency, so its own test suite
   can only exercise `DatasetTransfer::default()` serially unless an optional
   parallel-HDF5 + MPI test target/CI job is added here. Should multi-rank
   collective verification (including empty-count ranks and the Open MPI 4.1.6
   regression check) live exclusively in `hdf5-rt` and `pencil-io`, or should
   `tenferro-rs` also carry an opt-in multi-rank test lane?
3. **Scope of `#2654` closure and Phase 3 (`step > 1`):**
   Should `#2654` be closed once this design is accepted (opening a dedicated
   implementation issue for Phase 2 blocked on `hdf5-rt`'s DXPL release), or
   kept open until Phase 2 lands? And is there any near-term caller needing
   file-side strided selections (`HyperslabSelection` with `step > 1`), or
   should Phase 3 stay deferred indefinitely?

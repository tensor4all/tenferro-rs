# Design Note: Hyperslab (Partial) I/O and Parallel Transfer in `tenferro-hdf5`

**Refs:** `tensor4all/tenferro-rs#2654` (extends v1 scope from `#2611`)
**Baseline:** `tenferro-rs` `main` at `163d3b361` (with serial contiguous-box hyperslab I/O merged in PR `#3119`), `hdf5-rt` `0.1.0` (`b35ec843`, pinned in `Cargo.lock`), and unreleased `hdf5-rt` `main` (`fcdda512`, containing `hdf5-rt#44` and `#46`).

---

## 1. Current State & Design Constraints

`crates/tenferro-hdf5` already implements serial contiguous-box hyperslab I/O behind `--features hdf5` against published `hdf5-rt 0.1.0` (`crates/tenferro-hdf5/src/hyperslab.rs`, `schema.rs`, `error.rs`):

- **Schema v1:** one dataset per tensor with scalar attributes `type = "tenferro.Tensor"`, `version = 1`, `dtype` in `{f32, f64, c32, c64, i32, i64, bool}`. Tenferro's column-major shape is stored **reversed** as HDF5's C-order extents so payload buffers transfer without transposition.
- **v1 invariants (`#2611`):** no hidden device transfers (`Error::NotHostResident`), no hidden copies/compaction (`Error::NotCompact`), no numeric conversion, no link overwrite (`Error::AlreadyExists`), no runtime/MPI dependency in default builds (`default = []`), and single backend (`hdf5-rt`, re-exported as `tenferro_hdf5::hdf5`; never mixed with linked `hdf5-metno`, whose handles cannot cross `dlopen` boundaries).

---

## 2. Proposed API Surface & Semantics

### 2.1 Shipped Serial Contiguous-Box API (PR `#3119`)

| Function | Signature / Role |
| --- | --- |
| `create_dataset<T>` / `create_dataset_dtype` | `(group, name, [dtype,] shape, &CreateOptions) -> Result<Dataset, Error>` — allocates dataspace + writes v1 attributes immediately; `CreateOptions { chunk, deflate, shuffle }` (chunk reversed like shape; filter order strictly `shuffle` then `deflate`). |
| `write_hyperslab` / `write_hyperslab_tensor` | `(group, name, offset, TypedTensorView / &Tensor) -> Result<(), Error>` — `count` is the view's shape. |
| `read_hyperslab<T, R>` / `read_hyperslab_tensor` | `(group, name, offset, count, &ReadOptions) -> Result<TypedTensor / Tensor, Error>` — exactly one payload allocation; `ReadOptions::max_elements` bounds `count`, not the global dataset. |
| `read_hyperslab_into` | `(group, name, offset, &mut TypedTensorViewMut) -> Result<(), Error>` — zero payload allocations; `count` is the destination's shape. |

### 2.2 Strided Views vs. Compact Sub-Views

- **Compact host sub-views (supported today, zero-copy):** A `TypedTensorView` / `TypedTensorViewMut` with column-major contiguous strides at a non-zero offset into a larger host buffer passes `is_col_major_contiguous()`; `write_hyperslab` passes `view.as_slice()` and `read_hyperslab_into` slices `host_storage_mut()[start..start + elements]` directly into HDF5.
- **Non-compact strided views (keep rejected with `Error::NotCompact`):** Arbitrary strided views (non-unit/permuted strides, negative strides, or zero/broadcast strides) must **not** be accepted with hidden staging buffers.
  1. Neither `hdf5-rt 0.1.0` (`read_slice_into_raw` / `write_slice_raw` always build a 1-D `Dataspace::try_new([npoints])`) nor `hdf5-rt` `main` (`read_bytes_into` / `write_bytes` enforce `ensure_dense_zero_offset_memory_space`; `write_slice` requires `is_standard_layout()`) exposes strided memory dataspaces, and `hdf5_rt::sys` is `#[doc(hidden)]`.
  2. Even raw C `H5Sselect_hyperslab` on a memory dataspace cannot represent negative strides, zero/broadcast strides, or permuted axes without copying.
  3. Rejecting non-compact views preserves `#2611`'s zero-hidden-copy guarantee; callers explicitly compact before writes or scatter after `read_hyperslab`.

### 2.3 File Selection & Step Semantics

- **Contiguous boxes (default):** `offset` and `count` are column-major and reversed into `hdf5_rt::Selection::Hyperslab` of `SliceOrIndex::SliceCount { start, step: 1, count, block: 1 }` (`Selection::All` for rank-0 scalars).
- **Optional strided file selection (additive extension if needed):** Because `hdf5-rt 0.1.0` already accepts `step >= 1` on the file dataspace while reading/writing a dense 1-D memory buffer in C (= reversed col-major) order, strided file reads/writes require **no `hdf5-rt` change**:
  - A `HyperslabSelection<'a> { offset: &'a [usize], count: &'a [usize], step: Option<&'a [usize]> }` (default `step = 1` per axis) maps reversed `(offset, count, step)` to `SliceCount { start, step, count, block: 1 }`.
  - Validation per axis `i`: `step[i] >= 1` (else `InvalidStep`); if `count[i] == 0`, require `offset[i] <= shape[i]`; if `count[i] > 0`, require checked `offset[i] + (count[i] - 1) * step[i] < shape[i]`.
  - `block > 1` and multi-slab unions stay out of scope (no `pencil-rs` requirement).
- **Empty selections & unwritten regions:** Empty `count` (any axis `0`) is validated against rank/bounds/dtype and returns without touching payload in serial mode. Unwritten dataset elements read back as HDF5's zero fill value (`false` for `bool`).

### 2.4 Dtype Coverage & Error Cases

- **Dtypes:** `f32`, `f64`, `c32`, `c64`, `i32`, `i64`, `bool`; `DType::External` returns `Error::UnsupportedDType`.
  - `bool` is stored as an `i8` enum `{FALSE=0, TRUE=1}`. `read_hyperslab` reads into `Vec<i8>`, validates every byte is `0 | 1`, and reinterprets the single allocation. `read_hyperslab_into` reads via an `&mut [i8]` view guarded by `ZeroOnDrop`, zeroing the entire target slice on any HDF5 failure, invalid byte (`Error::InvalidBool`), or unwind so no invalid `bool` bit pattern is ever observable.
- **Pre-transfer validation (atomic rejection — file left untouched on error):** `InvalidName`, `RankTooLarge` (`> 32`), `AlreadyExists`, `Schema(SchemaViolation)`, `UnsupportedVersion`, `UnsupportedDType`, `DTypeMismatch`, `RankMismatch` (static `Rank<N>`), `HyperslabRankMismatch`, `HyperslabOutOfBounds` (including checked-add overflow), `NotCompact`, `NotHostResident`, `ShapeOverflow`, `ElementLimit` (checked against `count`), `InvalidBool`, `Tensor`, and `Hdf5 { op, source }`.

---

## 3. Mapping onto `hdf5-rt` & Caller Ownership

| `tenferro-hdf5` step | `hdf5-rt` call |
| --- | --- |
| Dataset creation | `group.new_dataset::<T>().chunk(rev).shuffle().deflate(lvl).shape(file_extents(shape)).create(name)` + v1 scalar attributes (`unlink` on attribute failure) |
| Metadata check | `group.dataset(name)` → validate `type`/`version`/`dtype` attrs, `space().extents()`, and `dtype().to_descriptor()` |
| Box write | `dataset.as_writer().write_slice_raw(data, selection)` |
| Box read (alloc / into) | `dataset.as_reader().read_slice_into_raw(selection, buf)` |
| Future DXPL pass-through (post `hdf5-rt 0.2`) | `dataset.as_writer().dxpl(plist)` / `dataset.as_reader().dxpl(plist)` (or `.transfer(plist)`) |

**Caller ownership:** The caller owns `hdf5::File` and `hdf5::Group` handles, open/create flags, overwrite policy (`group.unlink`), host residency, and explicit compaction of non-compact views. In any parallel-HDF5 caller (`pencil-io`), the caller also owns MPI initialization (`MPI_Init*`..`MPI_Finalize`), communicator/`MPI_Info` handles and FAPL (`FileAccessBuilder::mpio`), collective metadata agreement (all ranks creating/opening/closing datasets with identical shape/chunk/filters), non-overlapping write ranges, and cross-rank error agreement before entering collective transfers.

---

## 4. Recommendation: Parallel-Transfer Path for Partial Reads (and Writes)

**Question:** Should partial reads be offered with a parallel-transfer path at all (independent-chunk reads over MPI/hyperslab vs. one collective transfer)?

### What the Code Can Support Today

`tenferro-hdf5` pins published **`hdf5-rt 0.1.0`**, which has **no** `mpio` feature, no `DatasetTransfer` (DXPL) type, and no `H5Pset_fapl_mpio`/`H5Pset_dxpl_mpio` bindings. Meanwhile, `hdf5-rt` `main` (`fcdda512`, PRs `#44`/`#46`, unreleased) has already added runtime-loaded `mpio` FAPL, `DatasetTransfer` (`MpioTransferMode::{Independent, Collective}`), `Reader/Writer::{dxpl, transfer}`, and the collective empty-selection contract (`SelectionTransferPlan::ParticipateEmpty` calling `H5Dread`/`H5Dwrite` with `H5S_SEL_NONE`).

Note one concrete hazard in current `crates/tenferro-hdf5/src/hyperslab.rs` (lines 276, 502, 596): empty-count calls short-circuit and return `Ok(...)` *before* calling `hdf5-rt`. Under `H5FD_MPIO_COLLECTIVE`, if any rank selects `0` elements on a non-empty global dataset and skips `H5Dread`/`H5Dwrite`, the other ranks deadlock.

### Trade-Off: Independent Reads vs. Collective Transfer

| Aspect | Independent partial reads (`H5FD_MPIO_INDEPENDENT`) | Collective partial reads (`H5FD_MPIO_COLLECTIVE`) |
| --- | --- | --- |
| Synchronization | None; subset of ranks or empty-count ranks can read freely without deadlock. | Strict lockstep across **all** ranks in the file communicator, including `0`-element ranks (`H5S_SEL_NONE`). |
| Error handling | Local validation failure affects only the calling rank. | A local pre-check error on one rank before `H5Dread` deadlocks peers unless errors are all-reduced first. |
| Chunked / compressed datasets | **Allowed by HDF5 for reads** (unlike parallel filtered writes, which require collective mode). | Allowed and avoids redundant chunk decompression when ranks share chunks. |
| Parallel FS throughput | Good when boxes align with chunks or disjoint contiguous ranges; degrades on many small strided/transposed slabs (OST contention). | ROMIO two-phase aggregation merges small/strided/pencil slabs into aligned FS reads; subject to MPI implementation quirks (cf. Open MPI 4.1.6 collective-write bug noted in `pencil-rs`). |

### Recommendation

1. **Do not add a `parallel` feature or MPI dependency to `tenferro-hdf5` now.** Keep `#2654` part (2) out of `tenferro-hdf5` while `hdf5-rt 0.1.0` lacks DXPL/MPIO, preserving `tenferro-hdf5` as a pure, MPI-free adapter.
2. **After `hdf5-rt` releases its DXPL/MPIO API (`hdf5-rt#44`/`#46`, e.g. `0.2.0`), expose only a thin, MPI-agnostic `DatasetTransfer` pass-through** (e.g., `*_with_transfer(..., transfer: &hdf5::plist::DatasetTransfer)`) — still with **zero MPI dependency** in `tenferro-hdf5` — and bypass the empty-count early-return whenever a DXPL is supplied so `hdf5-rt`'s `ParticipateEmpty` (`H5S_SEL_NONE`) participates cleanly.
3. **For partial reads specifically:** `pencil-io` should default to **independent reads** (works today on any chunked/compressed dataset opened with MPIO, safe for subset/empty ranks and local validation) and opt into a **collective DXPL** only when all ranks participate in a synchronized redistribution (e.g., transposed pencil reads) or for parallel compressed writes where HDF5 requires collective mode.

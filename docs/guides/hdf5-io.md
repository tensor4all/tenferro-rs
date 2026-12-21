# HDF5 payload I/O

`tenferro-hdf5` (`crates/tenferro-hdf5`) stores ordinary tenferro tensor values in
HDF5 datasets: `TypedTensor<T, R, Host>`, the same tensor once it became `Dynamic`
while still host-resident, and the dtype-erased `Tensor`.

It is an **optional adapter crate**. No tenferro compute crate depends on it, and
it adds no HDF5 edge to `tenferro-tensor`. It is a workspace member with
`default = []`, so the root `cargo test --workspace` graph contains no HDF5 edge;
the adapter is behind the `hdf5` feature. Until it is released, add it by path or
git revision:

```toml
[dependencies]
tenferro-hdf5 = { features = ["hdf5"], git = "https://github.com/tensor4all/tenferro-rs", rev = "<rev>" }
```

The crate is publishable (`publish = true`) and declares its one adapter
dependency, `hdf5-rt`, by version (`0.1`, published on crates.io), as crates.io
requires: a path or git dependency would block publishing.

## Backend

One backend: [hdf5-rt](https://github.com/tensor4all/hdf5-rt), re-exported as
`tenferro_hdf5::hdf5`. Callers open files and groups through that re-export, so
their handles are always the ones the adapter expects.

`hdf5-rt` loads `libhdf5` at **run time** and needs nothing at build time. Install
it on Linux with `apt-get install libhdf5-dev`, or use a conda-forge `hdf5`. The
loader tries the bare `libhdf5.so` and `libhdf5_serial.so` first (so
`LD_LIBRARY_PATH` and `ld.so.conf` are honoured), then the usual serial-install
paths. If nothing loads, the library panics inside the first HDF5 call; the
adapter never initializes HDF5 itself.

## I/O ownership

The caller owns the `File` and the `Group`, and the adapter touches exactly one
link name inside the group you pass:

```rust,no_run
use tenferro_hdf5::{hdf5, read_typed, write_typed};
use tenferro_tensor::{DynRank, Host, TypedTensor};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let file = hdf5::File::create("tensors.h5")?;
let group = file.create_group("tensors")?;

let tensor: TypedTensor<f64, DynRank, Host> =
    TypedTensor::from_host_vec_col_major(vec![2, 3], (0..6).map(f64::from).collect())?;
write_typed(&group, "a", tensor.as_view())?;

let back: TypedTensor<f64, DynRank, Host> = read_typed(&group, "a")?;
assert_eq!(back.as_slice(), tensor.as_slice());
# Ok(())
# }
```

Each call takes a group and a single link name. There is no path syntax, no
archive mode and no hidden policy.

- **No hidden transfer.** Backend-resident storage is rejected
  (`Error::NotHostResident`). Nothing is downloaded, uploaded, synchronized or
  materialized; transfer and canonicalization are yours to make explicit.
- **No hidden copies.** A compact column-major view is written straight from its
  host buffer, and a read allocates exactly one payload buffer, which the
  returned tensor adopts. A non-compact view is rejected (`Error::NotCompact`).
- **No numeric conversion.** dtype, shape and values round-trip unchanged, bit
  patterns included.
- **No overwrite.** A taken link name fails with `Error::AlreadyExists`. To
  replace a payload, `group.unlink(name)` first — the group is yours.

## Schema, version 1

One dataset per tensor, with three scalar attributes:

| attribute | written as | value |
|---|---|---|
| `type` | variable-length UTF-8 string | `"tenferro.Tensor"` |
| `version` | `i64` | `1` |
| `dtype` | variable-length UTF-8 string | `f32`, `f64`, `c32`, `c64`, `i32`, `i64`, `bool` |

The HDF5 dataspace holds the shape **reversed**: logical column-major
`[d0, d1, ..., dn-1]` is stored as extents `[dn-1, ..., d1, d0]`. HDF5 extents are
C-order (last dimension fastest) while tenferro storage is column-major, so the
reversed extents make the stored payload identical to the column-major buffer and
both directions are copy-free. In a generic HDF5 reader the logical tensor is
therefore the transpose:

```python
import h5py
import numpy as np

with h5py.File("tensors.h5", "r") as handle:
    dataset = handle["tensors/a"]
    assert dataset.attrs["type"] == "tenferro.Tensor"
    assert dataset.attrs["version"] == 1
    logical = np.asarray(dataset).T          # column-major logical tensor
```

Rank 0 becomes a scalar dataspace, and a zero-sized axis becomes a zero extent
with no payload write. A whole-tensor write (`write_typed`, `write_tensor`) is
contiguous and unfiltered. A non-empty tensor is stored in one contiguous chunk;
a tensor with zero elements has nothing to store, so `hdf5-rt` gives it a
one-element chunk shape instead. Readers do not care either way, but a tool that
inspects the layout will see chunking on empty tensors only. Chunking, the
shuffle filter and deflate are available through
[`create_dataset`](#partial-io-hyperslabs).

| dtype | HDF5 datatype | h5py reads it as |
|---|---|---|
| `f32`, `f64` | `H5T_IEEE_F32LE`, `F64LE` | `float32`, `float64` |
| `i32`, `i64` | `H5T_STD_I32LE`, `I64LE` | `int32`, `int64` |
| `c32`, `c64` | compound `{"r": F @0, "i": F @sizeof(F)}` | `complex64`, `complex128` |
| `bool` | int8 enum `{FALSE=0, TRUE=1}` | `bool` |

Complex is the h5py compound convention, which is also what `tensor4all-hdf5`
writes: `num_complex::Complex<T>` is byte-identical to that compound, so complex
is copy-free as well. `bool` is the h5py enum convention, the same one TRIQS
writes.

Known interoperability limits, all rejected with a typed error rather than
silently mis-read:

- HDF5 2.x's native `H5T_COMPLEX` class is **not** read in v1; `hdf5-rt` cannot
  yet decode it.
- HDF5.jl writes complex as a `re`/`im` compound and `bool` as an
  `H5T_NATIVE_B8` bitfield, so its complex and bool payloads are rejected;
  numeric dtypes interoperate in both directions.
- A TRIQS/ALPS trailing-dimension-of-2 complex encoding carries a `__complex__`
  attribute and is rejected.
- Attributes must be variable-length strings, as written above; a fixed-length
  `type` or `dtype` attribute is rejected.
- `DType::External` payloads are rejected (`Error::UnsupportedDType`); a Rust
  `TypeId` is never persisted, so an external scalar set needs an explicit codec
  that v1 does not have.

## Partial I/O (hyperslabs)

A whole-dataset call transfers everything. A **hyperslab** call addresses a box of
an existing dataset instead, so a caller can reserve a dataset and fill it block
by block — the pattern a distributed array library uses when each rank writes its
own range.

| call | what it does |
|---|---|
| `create_dataset::<T>(group, name, shape, &CreateOptions)`, `create_dataset_dtype(..)` | reserve a dataset of that logical shape and dtype without writing a payload |
| `write_hyperslab(group, name, offset, view)`, `write_hyperslab_tensor(..)` | write `view` into the box that starts at `offset`; `count` is the view's shape |
| `read_hyperslab::<T, R>(group, name, offset, count, &ReadOptions)`, `read_hyperslab_tensor(..)` | read the box into a new tensor; exactly one payload allocation |
| `read_hyperslab_into(group, name, offset, &mut view)` | read into the caller's destination; `count` is the destination's shape and nothing is allocated for the payload |

`CreateOptions` is `chunk: Option<Vec<usize>>` (column-major like `shape`),
`deflate: Option<u8>` (0 to 9) and `shuffle: bool`; only libhdf5's built-in
filters are offered, applied as shuffle then deflate. `create_dataset` writes the
three schema attributes at once, so `read_info`, `read_typed` and `read_tensor`
work on the whole dataset immediately afterwards; a taken link name still fails
with `Error::AlreadyExists`.

```rust,no_run
use tenferro_hdf5::{
    create_dataset, hdf5, read_hyperslab_into, read_typed, write_hyperslab, CreateOptions,
};
use tenferro_tensor::{DynRank, Host, TypedTensor};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let file = hdf5::File::create("tensors.h5")?;
let group = file.create_group("tensors")?;

// Reserve a 4 x 3 dataset; the file stores the extents reversed.
create_dataset::<f64>(&group, "a", &[4, 3], &CreateOptions::default())?;

// Two 2 x 3 column-major blocks, each written by its own offset.
let blocks = [
    ([0, 0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    ([2, 0], [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
];
for (offset, values) in blocks {
    let block = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![2, 3], values.to_vec())?;
    write_hyperslab(&group, "a", &offset, block.as_view())?;
}

// One row back into a caller-owned buffer: no payload allocation.
// A box keeps the dataset's rank, so a row is a 1 x 3 box, not a 3-element one.
let mut row = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![1, 3], vec![0.0; 3])?;
read_hyperslab_into(&group, "a", &[2, 0], &mut row.as_view_mut())?;
assert_eq!(row.as_slice(), &[7.0, 9.0, 11.0]);

// The whole dataset reads as the assembled tensor, column-major: (i, j) is at i + 4 * j.
let whole: TypedTensor<f64, DynRank, Host> = read_typed(&group, "a")?;
assert_eq!(whole.shape(), &[4, 3]);
assert_eq!(whole.as_slice()[1 + 4], 4.0);
assert_eq!(whole.as_slice()[2 + 8], 11.0);
# Ok(())
# }
```

**Dimension mapping.** `offset` and `count` are column-major like every tenferro
shape, and both are stored **reversed**, exactly as the extents are (§Schema). A
column-major box `[o_0..o_0+c_0, ..., o_n-1..o_n-1+c_n-1]` is therefore the C-order
box `[o_n-1..o_n-1+c_n-1, ..., o_0..o_0+c_0]` of the file dataspace, so the compact
host buffer goes to HDF5 with no transposition and no staging copy. In a generic
reader, a transposed slice in the same order is the box: for the example above,
`offset = [2, 0]` and `count = [1, 3]` become the file slice `[0:3, 2:3]`.

```python
with h5py.File("tensors.h5", "r") as handle:
    dataset = handle["tensors/a"]          # file dataspace: 3 x 4, extents reversed
    logical = np.asarray(dataset).T        # 4 x 3, the tenferro tensor
    # offset [2, 0], count [1, 3]: reverse both lists to get the file slice.
    box = np.asarray(dataset[0:3, 2:3]).T  # 1 x 3: [[7.0, 9.0, 11.0]]
```

**Boundaries and errors.** `offset` and `count` must have the dataset's rank — a
read never drops an axis — and every axis must satisfy checked
`offset[i] + count[i] <= shape[i]`, otherwise `Error::HyperslabRankMismatch` or
`Error::HyperslabOutOfBounds` (overflow included). An empty `count` (any extent
0) is validated and returns without touching the file, and elements that no write
reached read as the fill value, zero (`false` for `bool`). The source view and
the destination must be compact and host-resident (`Error::NotCompact`,
`Error::NotHostResident`). All of these checks run before any payload HDF5 call,
so a rejected call leaves the dataset unchanged; a `bool` payload with a byte
other than 0 or 1 fails with `Error::InvalidBool`, and `read_hyperslab_into`
zeroes that destination before returning it. `ReadOptions::max_elements` caps the
selected box, not the dataset. Only contiguous boxes are expressed today
(`step = 1`, `block = 1`); file-side strides are deferred in the design note
[`design/hdf5-hyperslab-io.md`](../design/hdf5-hyperslab-io.md), and parallel
(MPI-IO) transfer is out of scope for this crate.

## Validation before allocation

A read validates everything it can before allocating: the `type`/`version`/`dtype`
attributes, the dataspace (a null dataspace is rejected), the shape product and
byte count against `isize::MAX`, the requested dtype and static rank, and the
HDF5 datatype against the declared dtype (byte order is ignored, so a
big-endian file converts and reads normally). Only then does it allocate the
payload once.

Attributes are treated as untrusted input of their own: each must be one scalar
element, `version` must be an integer datatype (`1.5` is not silently converted
to `1`), and text attributes must hold valid UTF-8 — HDF5 checks a string's
declared character set, never its bytes.

`ReadOptions::max_elements(n)` caps the element count for files you do not trust:

```rust,no_run
use tenferro_hdf5::{read_typed_with, ReadOptions};
# use tenferro_hdf5::hdf5;
# use tenferro_tensor::{DynRank, Host, TypedTensor};
# fn run(group: &hdf5::Group) -> Result<(), tenferro_hdf5::Error> {
let options = ReadOptions::default().max_elements(1 << 20);
let tensor: TypedTensor<f64, DynRank, Host> = read_typed_with(group, "a", &options)?;
# let _ = tensor;
# Ok(())
# }
```

## Errors

Failures are typed: `Error::DTypeMismatch`, `RankMismatch`, `NotCompact`,
`NotHostResident`, `UnsupportedDType`, `RankTooLarge`, `InvalidName`,
`AlreadyExists`, `UnsupportedVersion`, `ElementLimit`, `ShapeOverflow`,
`Schema { violation }` (missing/foreign/unknown attributes, datatype
disagreement, null dataspace), `HyperslabRankMismatch`, `HyperslabOutOfBounds`,
`InvalidBool`, `InvalidAttributeValue`, `Hdf5` (any underlying HDF5 call) and
`Tensor` (a tensor constructor rejection).

## Testing this adapter

Its tests need a runtime `libhdf5`, so they only build behind the `hdf5` feature
and are not part of the root workspace test run. The dedicated `hdf5-adapter` CI
job installs `libhdf5-dev` and runs:

```bash
cargo fmt -p tenferro-hdf5 -- --check
cargo clippy -p tenferro-hdf5 --features hdf5 --all-targets -- -D warnings
cargo test -p tenferro-hdf5 --features hdf5
TENFERRO_HDF5_INTEROP=1 cargo test -p tenferro-hdf5 --features hdf5 interop
```

The h5py interoperability test uses `python3` with `h5py` (override with
`TENFERRO_HDF5_PYTHON`).

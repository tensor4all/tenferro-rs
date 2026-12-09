# Pitfalls

## Column-major input

tenferro owns compact dense buffers in column-major order. For shape `[2, 3]`,
the physical sequence `[a00, a10, a01, a11, a02, a12]` is correct. A row-major
literal has the wrong values in the right shape; construction does not detect
that semantic mistake. Reorder external NumPy/PyTorch/JAX buffers explicitly
before `from_vec_col_major`. The checked column-major example is in the [API
cheatsheet](api-cheatsheet.md#direct-concrete-tensors).

## Einsum syntax

**Warning:** use the explicit arrow in every equation: `"ij,jk->ik"`.
Omitting it returns `Error::InvalidSubscripts` during parsing. Flat notation
supports one right-aligned, broadcastable `...` ellipsis per term, and
`EinsumNotation` is the programmatic form. Parenthesized contraction order
containing ellipsis is also rejected during parsing; `"i->ii"` is a tenferro
extension rather than a general NumPy spelling. Read the `tenferro-einsum`
guide before porting a large equation.

## Extension registration

A traced extension operation needs both sides of the runtime boundary:

1. register `tenferro_cpu::runtime_engine_registration(&backend)`;
2. install the matching operation module, for example
   `tenferro_einsum::extension_module::<CpuEngine>(runtime_engine_id()?)`.

A missing module is a runtime error, not a signal to silently construct another
backend or fall back to a concrete implementation. The complete checked setup
is in the [traced API example](api-cheatsheet.md#traced-tensors-and-extensions).

## Cargo setup traps

- A scratch crate inside the checkout needs an empty `[workspace]` table.
- The CPU crates declare no backend feature: every build uses faer. A copied
  dependency line with `native` or `blas` fails with "feature does not exist".
- Use `CpuEngine::new(Pool::builder().threads(n).build()?)` for CPU work; the
  pool's width is the only thread control. `Pool` comes from `tenferro-cpu`;
  no separate `threadteam` dependency is needed (see
  [Threading traps](#threading-traps)).
- CUDA is explicit: enable `tenferro-gpu`'s `cuda` feature and upload CPU
  tensors before CUDA operations. There is no implicit transfer.

## Threading traps

- **A serial engine everywhere.** `CpuEngine::serial()` runs every GEMM, `inv`,
  `solve`, `eigh` and `svd` on one thread. Build one
  `CpuEngine::new(Pool::builder().threads(n).build()?)` for the computation and
  pass it down; keep `serial()` for a job inside a pool you already forked or
  for tiny work. A serial engine inside a forked job discards that job's share
  of the threads, so for a large inner operation keep the loop serial and give
  the pool to the engine instead (see
  [Threading](performance-idioms.md#threading)).
- **Engines built per call.** Constructing an engine for every call discards
  its pool, plan cache and buffer pool. Build it once per computation, or once
  per task of a forked loop.
- **A separate `threadteam` dependency.** Use the re-exports:
  `tenferro_cpu::Pool`, `tenferro_cpu::PoolBuilder` and the crate itself as
  `tenferro_cpu::threadteam` (for `threadteam::Exec`). Do not add your own
  `threadteam` dependency. If you must, pin the version that `tenferro-cpu`
  resolves and check that `cargo tree -d` lists no second `threadteam`. A
  second version builds silently, and its `Pool` and `Exec` are different
  types that cannot be handed to tenferro.

## Copies and materialization

- **A hand-built adjoint.** `A^H B` written as a conjugate-transpose loop
  followed by `matmul` copies `A` on every call. Use `dot_general_with` with
  `DotGeneralOptions::lhs`/`rhs(Conj::Yes)`, or `EinsumOptions::conj`; see
  [Conjugated products](api-cheatsheet.md#conjugated-products).
- **Hand-written small kernels.** Complex axpy loops that are really small
  matrix products belong in one einsum or GEMM call; see
  [Small hot kernels](performance-idioms.md#small-hot-kernels) for the
  strided-rs / cpueinsum route when the per-call cost matters.

### Copy round trips with your own matrix type

A crate that keeps its own column-major matrix type should not copy it into
`from_vec_col_major(.., data.clone())` and back out with `as_slice()?.to_vec()`
around each call. Borrow inputs with `TypedTensorView::from_slice`, and keep
results as `TypedTensor` or write them into your own buffer through an `_into`
operation with a `TypedTensorViewMut` destination:

<!-- snippet-source: docs/tutorial-code/src/bin/tenferro_compute_skill.rs#owned-matrix-interop -->
```rust
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_einsum::{EinsumOps, EinsumOptions};
use tenferro_runtime::TypedTensorView;
use tenferro_tensor::{Dest, TypedTensorViewMut};

// A crate's own column-major matrix type, kept across calls.
struct Mat { rows: usize, cols: usize, data: Vec<f64> }

let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
let a = Mat { rows: 2, cols: 2, data: vec![1.0, 2.0, 3.0, 4.0] };
let b = Mat { rows: 2, cols: 2, data: vec![2.0, 0.0, 0.0, 2.0] };
let mut out = Mat { rows: 2, cols: 2, data: vec![0.0; 4] };
for _step in 0..3 {
    // Borrow the inputs instead of `from_vec_col_major(.., data.clone())`.
    let a_view = TypedTensorView::from_slice([a.rows, a.cols], [1, a.rows as isize], 0, &a.data)?;
    let b_view = TypedTensorView::from_slice([b.rows, b.cols], [1, b.rows as isize], 0, &b.data)?;
    // Write into the caller's buffer instead of `as_slice()?.to_vec()`.
    let out_view = TypedTensorViewMut::from_slice([out.rows, out.cols], [1, out.rows as isize], 0, &mut out.data)?;
    [&a_view, &b_view].einsum_into(
        "ij,jk->ik",
        &EinsumOptions::default(),
        &mut engine,
        Dest::overwrite(out_view),
    )?;
}
assert_eq!(out.data, [2.0, 4.0, 6.0, 8.0]);
```
<!-- end-snippet-source -->

`matmul` has no `_into` form; `einsum_into` covers the matrix product. The
rules behind this are in
[Materialization And Copies](https://github.com/tensor4all/tenferro-rs/blob/main/PERFORMANCE_TIPS.md#materialization-and-copies).

## Per-origin traps

Same traps, keyed by the priors you arrived with.

### If you come from ndarray / NumPy

- Your buffers are row-major; passing them to `from_vec_col_major` silently
  reinterprets them as column-major (no error, permuted/wrong values). Reorder
  explicitly or wrap with
  `TypedTensorView::from_slice` (see the [API cheatsheet](api-cheatsheet.md#borrowing-external-memory)).
- `cargo add tenferro` fails: there is no facade crate. Add
  `tenferro-runtime` + `tenferro-cpu` (plus operation crates).
- `Array2::dot` is a free-standing habit; tenferro direct ops run inside an
  explicit engine: `a.matmul(&b, &mut engine)?`.
- Your priors do not include a dtype-erased tensor; `Tensor` (runtime dtype)
  has no ndarray counterpart — use `TypedTensor<T>`.

### If you come from nalgebra

- nalgebra is column-major like tenferro, so `.data` / `as_slice()` buffers map
  directly to `from_vec_col_major`.
- `Matrix::dot` / `gemm` are methods without an execution context; tenferro
  direct ops take the caller's engine as the last argument
  (`a.matmul(&b, &mut engine)`). Eager and traced tiers drop it: eager
  operations are `EagerSession` methods (`s.matmul(&a, &b)`) inside
  `EagerRuntime::with_eager_session`, traced methods build a graph.
- A single `DMatrix<T>` maps to `TypedTensor<T>`; there is no separate runtime
  dtype type unless you actually need runtime dtype selection.

### If you come from PyTorch / JAX

- Trace one level of `?`: traced operators return `Result`; `a.matmul(&b)` is
  a `Result`, unlike `torch.matmul` / `jnp.matmul`.
- Einsum needs the explicit arrow; omitting it is a parse-time
  `Error::InvalidSubscripts`. Flat `...` ellipsis is supported, while
  parenthesized ellipsis is rejected during parsing (see
  [Einsum syntax](#einsum-syntax)).
- The backend is not ambient: eager code must own an `EagerRuntime`, traced
  code must register an engine plus extension modules (see
  [Extension registration](#extension-registration)).

## Retired names

Searching for the retired `TypedStridedTensorView` (tenferro-rs#886) leads
nowhere: the name survives only in the obsolete-names vocabulary test. The
zero-copy view API is `TypedTensorView::from_slice` / `TypedTensorViewMut::from_slice`
(see the [API cheatsheet](api-cheatsheet.md#borrowing-external-memory)).

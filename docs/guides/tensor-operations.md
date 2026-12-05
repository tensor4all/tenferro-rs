# Tensor Operations

This guide covers everyday tensor operations: elementwise math, shape changes,
broadcasting, reductions, and concrete backend execution. These operations are
available through different tensor APIs depending on whether you need
computation without autodiff, eager forward execution with optional
`backward()` or functional `grad`/`vjp`/`jvp`, or traced graph execution.

## Setup

```toml
[dependencies]
tenferro-runtime = { path = "../crates/tenferro-runtime" }
tenferro-cpu = { path = "../crates/tenferro-cpu" }
tenferro-tensor = { path = "../crates/tenferro-tensor" }
tenferro-ad = { path = "../crates/tenferro-ad" }
```

## Layer Coverage

Choose the tensor API first, then choose the operation entry point.

| Layer | Start here when | Operation entry point | AD |
| --- | --- | --- | --- |
| `TypedTensor<T, R>` | No autodiff, scalar type known at compile time | direct typed accessors; `CoreOps` methods (engine last) for dynamic-rank `TypedTensor<T>` and `TypedTensorView<T>` | No |
| `Tensor` | No autodiff, dtype selected at runtime or passed through backend dispatch | `CoreOps` methods (engine last) on `Tensor` and `TensorRead` | No |
| `EagerTensor` | Immediate execution in an `EagerRuntime`, optionally with `backward()` or functional `grad`/`vjp`/`jvp` | `EagerSession` methods inside `EagerRuntime::with_eager_session` | Yes, for tracked values |
| `TracedTensor` | Graph transforms, compilation, `grad`, `vjp`, `jvp`, or graph reuse | `TracedTensor` methods and associated functions | Yes, through graph transforms |

For most code without autodiff, start with `TypedTensor<T, R>` when the scalar type is
known in Rust, and use `Tensor` when the dtype must remain dynamic. `Tensor`
is the concrete runtime-dtype value type underneath eager and traced execution,
but AD workflows should normally enter through `EagerTensor` or
`TracedTensor`, not by using `Tensor` directly.

CUDA is a backend/device choice for supported operations on `Tensor`,
`EagerTensor`, and `TracedTensor`; it is not a separate tensor API.
Owned runtime tensors are compact column-major. Arbitrary strides live on
views. Operations that require compact storage may copy a view into compact
storage on the same device, without silently transferring CPU/GPU data.

## Common Concepts And Differences

All tensor APIs use the same basic tensor vocabulary: shape, rank, dtype or
scalar type, column-major dense storage for owned runtime tensors, explicit
backend execution, explicit CPU/GPU transfers, and NumPy-style broadcasting
where the operation supports it. The difference is which facts are represented
in Rust's type system and when computation happens.

| Capability | `TypedTensor<T, R>` | `Tensor` | `EagerTensor` | `TracedTensor` |
| --- | --- | --- | --- | --- |
| Scalar type in Rust type | Yes, `T` | No, runtime dtype enum | No, wraps `Tensor` | No, graph metadata |
| Rank in Rust type | Optional, `R = DynRank` or `Rank<N>` | Dynamic | Dynamic | Dynamic or symbolic metadata |
| Host typed slice access | Direct `&[T]` on host tensors | Fallible `as_slice::<T>()` | Through concrete data | Only after graph execution |
| Host iteration | Direct `iter()` and `iter_mut()` on host tensors | Fallible `iter::<T>()` and `iter_mut::<T>()` | Through concrete data | Not a concrete-data API |
| Backend math | Selected typed wrappers | Broad concrete backend API | Eager runtime API | Graph-building API |
| AD | No | No | Stateful reverse mode plus functional transforms for tracked values | Transform AD and graph reuse |

Use this distinction when reading operation examples:

- direct typed accessors are `TypedTensor`-specific conveniences;
- backend elementwise, structural, reduction, and dot operations are concrete
  execution concepts shared by the non-autodiff, eager, and traced APIs;
- AD-only operations such as `backward`, `grad`, `vjp`, and `jvp` live on the
  eager or traced layers.

## TypedTensor For Fixed Scalar Types

`TypedTensor<T, R = DynRank>` is the fixed-scalar-type runtime tensor. Use it
when ordinary Rust code knows the element type and you do not need AD.
`R` defaults to dynamic rank; use `Rank<N>` when the rank itself should be
validated and carried in the Rust type.

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#tensor_operations_14 -->
```rust
use tenferro_tensor::{Rank, TypedTensor};

let mut x = TypedTensor::<f64>::from_vec_col_major(
    vec![2, 2],
    vec![1.0, 2.0, 3.0, 4.0],
)
.unwrap();
assert_eq!(x.shape(), &[2, 2]);
assert_eq!(*x.get(&[1, 0]).unwrap(), 2.0);

*x.get_mut(&[0, 1]).unwrap() = 5.0;
assert_eq!(*x.get(&[1, 1]).unwrap(), 4.0);

let sum: f64 = x.host_data().unwrap().iter().copied().sum();
assert_eq!(sum, 12.0);

let static_rank = TypedTensor::<f64, Rank<2>>::from_vec_col_major(
    [2, 2],
    vec![1.0, 2.0, 3.0, 4.0],
)
.unwrap();
assert_eq!(static_rank.rank(), 2);
```
<!-- end-snippet-source -->

The flat slice and host-buffer APIs expose the physical column-major host buffer.
They are useful for host-side inspection, small manual edits, and
interoperability with code that expects slices. They are not backend kernels
and they do not configure CPU parallelism.

## TypedTensor Backend Operations

For typed math without autodiff, `CoreOps` (`tenferro_runtime::CoreOps`) is
the same trait as for `Tensor`: it accepts dynamic-rank `TypedTensor<T>` and
`TypedTensorView<T>` receivers, takes the engine as the last argument, and
returns typed results (`TypedTensor<T>`, `TypedTensor<bool>` for
comparisons). Axis arguments are `isize`; `-1` is the last axis.

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#tensor_operations_15 -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{
    CompareDir, TypedTensor, CoreOps};

let mut engine = CpuEngine::serial();
let x = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![1.0, 2.0, 3.0]).unwrap();
let y = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![4.0, 5.0, 6.0]).unwrap();

let sum = x.add(&y, &mut engine).unwrap();
let product = x.mul(&y, &mut engine).unwrap();
let total = product.reduce_sum(Some(&[0]), &mut engine).unwrap();
let mask = sum.compare(&product, CompareDir::Lt, &mut engine).unwrap();
let selected = mask
    .where_select(&sum, &product, &mut engine)
    .unwrap();

assert_eq!(sum.as_slice().unwrap(), &[5.0, 7.0, 9.0]);
assert_eq!(product.as_slice().unwrap(), &[4.0, 10.0, 18.0]);
assert_eq!(total.as_slice().unwrap(), &[32.0]);
assert_eq!(mask.as_slice().unwrap(), &[false, true, true]);
assert_eq!(selected.as_slice().unwrap(), &[4.0, 7.0, 9.0]);
```
<!-- end-snippet-source -->

`CoreOps` covers elementwise arithmetic and analytic operations, comparisons
and selection (`compare`, `clamp`, and `where_select`, whose receiver is the `bool`
condition; a typed condition must be `TypedTensor<bool>`), reductions,
structural operations, indexing, `matmul` and `dot_general` (with
`dot_general_with` and `DotGeneralOptions` for per-operand conjugation), and
`add_into` for a preallocated destination. The generated
[operation registry](../spec/generated/api-ops.md#core) lists every operation
with its layout and dtype rules. `convert` and `cast` take the target `DType`
at run time and therefore return a dtype-erased `Tensor`.

Use the eager/traced layer that matches the workflow when you need AD. Prefer
backend-aware `CoreOps` methods for tensor reductions and shape operations; reserve `host_data()` and `as_slice()` for
host-side inspection, small assertions, or interoperability with ordinary Rust
slice code.

## Map, Iteration, And Parallelism

`TypedTensor` exposes explicit host-buffer access for slice-style iteration:

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#tensor_operations_16 -->
```rust
use tenferro_tensor::TypedTensor;

let mut x = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![1.0, 2.0, 3.0]).unwrap();
for value in x.host_data_mut().unwrap() {
    *value *= 2.0;
}
assert_eq!(x.as_slice().unwrap(), &[2.0, 4.0, 6.0]);
```
<!-- end-snippet-source -->

There is no public closure-style `TypedTensor::map` or `mapv` method in the
current public API. For host-only transformations, use `host_data`,
`host_data_mut`, `as_slice`, or `as_slice_mut`. For tensor math,
reductions, or shape operations that should use backend execution, use
`CoreOps` or the eager or traced operation API.

Host-buffer iteration uses ordinary Rust slice iterators. Backend CPU parallelism is
controlled by the backend execution context, not by host slice iteration. See
[Parallelism and Caching](parallelism-and-caching.md) for CPU thread-count
controls.

## Scalar Types

`TypedTensor<T, R>` is generic enough to hold host data for many Rust element
types when you only need construction, shape/layout metadata, and host access.
The tenferro operation and dtype system is intentionally narrower. Backend
operations and runtime-dtype `Tensor` conversion require `T: TensorScalar`,
which is the supported scalar set:

- `f32` and `f64`;
- `i32` and `i64`;
- `bool`;
- `num_complex::Complex32` and `num_complex::Complex64`.

`bool` is a supported dtype for masks, comparisons, and selection. It does
not mean every numeric or analytic operation is valid for boolean tensors.
Arbitrary non-numeric Rust structs can be useful as host-side typed storage,
but they are not part of backend math, CUDA execution, AD, or the runtime-dtype
`Tensor` operation API.

Runtime-dtype `convert` is checked against tenferro's dtype-promotion lattice.
It accepts promotion-compatible conversions such as real-to-wider-real,
real-to-complex, integer-to-promoted numeric dtype, and `bool` to numeric dtype.
It returns a typed error for lossy projections such as float or complex to
integer, complex to real, integer to `bool`, and precision narrowing. Use
explicit `cast` when that lossy projection is intended.

## Runtime-DType Tensor Example

Use `Tensor` with a backend when you want direct computation without autodiff but the dtype
should remain dynamic.

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#tensor_operations_17 -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Tensor, CoreOps};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
let b = Tensor::from_vec_col_major(vec![3], vec![4.0_f64, 5.0, 6.0])?;

let sum = a.add(&b, &mut engine).unwrap();
let product = a.mul(&b, &mut engine).unwrap();

assert_eq!(sum.as_slice::<f64>().unwrap(), &[5.0, 7.0, 9.0]);
assert_eq!(product.as_slice::<f64>().unwrap(), &[4.0, 10.0, 18.0]);
```
<!-- end-snippet-source -->

Filled tensors of a runtime dtype have one spelling on every layer:
`zeros(dtype, shape)`, `ones(dtype, shape)` and `full(dtype, shape, value)`
on `Tensor`, `TraceContext` and `EagerSession`.
A ones-like of a traced value is `trace.ones(x.dtype(), x.concrete_shape()?)`.
The traced form holds one element broadcast to `shape`, so it allocates no
full-size host buffer. `EagerSession::full` does the same, except that while
gradient recording is off and `dtype` is float or complex it returns the
session's cached rank-0 constant (rank 0) or has the engine fill the tensor
directly (rank > 0), with no host-to-device copy per call.

## Eager Forward And Autodiff Example

Use `EagerTensor` when the same immediate computation should stay in an
`EagerRuntime`. Create tracked variables when a scalar loss should accumulate
gradients or when a derivative transform should return another eager tensor.

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#tensor_operations_18 -->
```rust
use tenferro_ad::{EagerRuntime, Tensor};
use tenferro_cpu::CpuEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
let ctx = EagerRuntime::new()?;
let mut engine = CpuEngine::serial();
let x = ctx.variable_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap()).unwrap();
let y = ctx.with_eager_session(&mut engine, |s| {
    let squared = s.mul(&x, &x)?;
    s.reduce_sum(&squared, Some(&[0]))
})?;

ctx.with_eager_session(&mut engine, |s| s.backward(&y)).unwrap();
assert_eq!(x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(), &[2.0, 4.0, 6.0]);
Ok(())
}
```
<!-- end-snippet-source -->

## Traced Tensor Example

Use `TracedTensor` when operations should build a graph first and execute later.

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#tensor_operations_19 -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{TraceContext, ExecutionEngine, GraphCompiler, Runtime, TracedTensor};
let trace = TraceContext::new();

let a = trace.from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap();
let b = trace.from_vec_col_major(vec![3], vec![4.0_f64, 5.0, 6.0]).unwrap();
let sum = (&a + &b).unwrap();
let product = (&a * &b).unwrap();

let mut compiler = GraphCompiler::new();
let program = compiler.compile_with_inputs(&[&sum, &product], &[]).unwrap();
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder
    .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
    .unwrap();
let runtime = builder.build().unwrap();
let prepared = runtime.prepare(&program, &[], &[engine.target()]).unwrap();
let outputs = runtime.run(&mut [&mut engine], &prepared, &[]).unwrap();
let outputs: Vec<_> = outputs
    .into_iter()
    .map(|output| output.into_tensor(&mut engine).unwrap())
    .collect();

assert_eq!(outputs[0].as_slice::<f64>().unwrap(), &[5.0, 7.0, 9.0]);
assert_eq!(outputs[1].as_slice::<f64>().unwrap(), &[4.0, 10.0, 18.0]);
```
<!-- end-snippet-source -->

### Fallible operator chains

The overloaded operators are fallible: `a + b` returns a
`Result<TracedTensor, Error>`. Therefore `a + b + c` parses as `(a + b) + c`,
and the second operator receives a `Result`, not a tensor. It is not a
composable chain for dynamic tensors.

Unwrap each step with `?`, or use the explicit fallible method chain:

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#tensor_operations_20 -->
```rust
use tenferro_runtime::{Error, TracedTensor};

fn add_three(
    a: &TracedTensor,
    b: &TracedTensor,
    c: &TracedTensor,
) -> Result<TracedTensor, Error> {
    let ab = (a + b)?;
    let sum = (&ab + c)?;
    let canonical = a.add(b)?.add(c)?;
    let _ = canonical;
    Ok(sum)
}
```
<!-- end-snippet-source -->

Tenferro prioritizes robust error handling over concise chained operator
notation, so explicit fallible methods are the canonical choice for longer
sequences and code that needs deferred graph errors to remain visible.

## Elementwise Math Functions

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#tensor_operations_21 -->
```rust
use tenferro_ad::{EagerRuntime, Tensor};
use tenferro_cpu::CpuEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
let ctx = EagerRuntime::new()?;
let mut engine = CpuEngine::serial();
let x = ctx.variable_from(Tensor::from_vec_col_major(vec![3], vec![0.0_f64, 1.0, 2.0]).unwrap()).unwrap();
let y = ctx.with_eager_session(&mut engine, |session| session.exp(&x))?;

let y_tensor = ctx.with_eager_session(&mut engine, |s| s.duplicate_value(&y)).unwrap();
let data = y_tensor.as_slice::<f64>().unwrap();

assert!((data[0] - 1.0).abs() < 1e-12);
assert!((data[1] - std::f64::consts::E).abs() < 1e-12);
assert!((data[2] - 7.38905609893065).abs() < 1e-12);
Ok(())
}
```
<!-- end-snippet-source -->

## Reshape And Transpose

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#tensor_operations_22 -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Tensor, CoreOps};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(
    vec![2, 3],
    vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
)?;
let reshaped = a.reshape(&[6], &mut engine).unwrap();
let transposed = a.transpose(&[1, 0], &mut engine).unwrap();

assert_eq!(reshaped.shape(), &[6]);
assert_eq!(reshaped.as_slice::<f64>().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
assert_eq!(transposed.shape(), &[3, 2]);
assert_eq!(transposed.as_slice::<f64>().unwrap(), &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
```
<!-- end-snippet-source -->

## Explicit Broadcast

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#tensor_operations_23 -->
```rust
use tenferro_ad::{EagerRuntime, Tensor};
use tenferro_cpu::CpuEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
let ctx = EagerRuntime::new()?;
let mut engine = CpuEngine::serial();
let v = ctx.variable_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap()).unwrap();
let repeated = ctx.with_eager_session(&mut engine, |s| s.broadcast_in_dim(&v, &[3, 2], &[0]))?;

assert_eq!(repeated.shape(), &[3, 2]);
assert_eq!(ctx.with_eager_session(&mut engine, |s| s.duplicate_value(&repeated)).unwrap().as_slice::<f64>().unwrap(), &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
Ok(())
}
```
<!-- end-snippet-source -->

## Reduce Over Axes

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#tensor_operations_24 -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{Tensor, CoreOps};

let mut engine = CpuEngine::serial();
let a = Tensor::from_vec_col_major(
    vec![2, 3],
    vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
)?;
// Logical matrix:
// [[1.0, 3.0, 5.0],
//  [2.0, 4.0, 6.0]]
let row_sums = a.reduce_sum(Some(&[1]), &mut engine).unwrap();
let total = a.reduce_sum(Some(&[0, 1]), &mut engine).unwrap();

assert_eq!(row_sums.shape(), &[2]);
assert_eq!(row_sums.as_slice::<f64>().unwrap(), &[9.0, 12.0]);
assert_eq!(total.shape(), &[] as &[usize]);
// Rank-0 tensors hold one scalar element; as_slice() returns a length-1 slice.
assert_eq!(total.as_slice::<f64>().unwrap(), &[21.0]);
```
<!-- end-snippet-source -->

## Contraction Output Layout

`dot_general` returns `[lhs free..., rhs free..., batch...]`: the batch axes
come **last**, unlike PyTorch's batch-leading `matmul`/`bmm`. With column-major
storage this keeps each batch slice contiguous. When porting attention or GQA
code written for `(B, H, L, D)`, store tensors as `[D, L, H, B]` (or flatten
`H, B` into one batch axis) and expect `[Lq, Lk, batch...]` scores; transpose
only where a consumer needs batch first.

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#tensor_operations_dot_general_layout -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{DotGeneralConfig, Tensor, CoreOps};

// Attention scores: q[d, lq, b] and k[d, lk, b] (column-major, batch last).
let (d, lq, lk, b) = (2, 3, 4, 2);
let q_data: Vec<f64> = (0..d * lq * b).map(|v| v as f64).collect();
let k_data: Vec<f64> = (0..d * lk * b).map(|v| 0.5 * v as f64).collect();
let q = Tensor::from_vec_col_major(vec![d, lq, b], q_data.clone())?;
let k = Tensor::from_vec_col_major(vec![d, lk, b], k_data.clone())?;
let config = DotGeneralConfig {
    lhs_contracting_dims: [0].as_slice().into(),
    rhs_contracting_dims: [0].as_slice().into(),
    lhs_batch_dims: [2].as_slice().into(),
    rhs_batch_dims: [2].as_slice().into(),
};
let mut engine = CpuEngine::serial();
let scores = q.dot_general(&k, config, &mut engine)?;
// Output is [lhs free..., rhs free..., batch...] = [lq, lk, b].
// Move batch first only if a consumer needs [b, lq, lk].
let batch_leading = scores.transpose(&[2, 0, 1], &mut engine)?;
assert_eq!(scores.shape(), &[lq, lk, b]);
assert_eq!(batch_leading.shape(), &[b, lq, lk]);

// scores[i, j, n] = sum_c q[c, i, n] * k[c, j, n]
let at = |data: &[f64], dims: [usize; 3], idx: [usize; 3]| {
    data[idx[0] + dims[0] * (idx[1] + dims[1] * idx[2])]
};
let s = scores.as_slice::<f64>()?;
for n in 0..b {
    for j in 0..lk {
        for i in 0..lq {
            let expected: f64 = (0..d)
                .map(|c| at(&q_data, [d, lq, b], [c, i, n]) * at(&k_data, [d, lk, b], [c, j, n]))
                .sum();
            assert_eq!(s[i + lq * (j + lk * n)], expected);
        }
    }
}
```
<!-- end-snippet-source -->

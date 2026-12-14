# Performance idioms

## Reuse owners

Construct one engine for a related sequence of operations. A `CpuEngine` owns
the plan cache, the buffer pool and the extension caches, and it computes on the
pool you built; repeatedly constructing it throws away those resources. For
traced work, likewise reuse the compiler, runtime and prepared program across
executions when their shape and registration contracts match.

## Repeated FFTs

Use `FftExecutor` with caller-owned overwrite destinations for repeated concrete
FFTs. Reuse the executor and CPU engine, and warm the same request before the
inner loop. Owned dtype-erased `Tensor` inputs and destinations in plain host storage require no
Rust heap allocations while their plans and working buffers remain retained.
A higher axis gathers lanes, not the whole tensor; noncompact input views keep
a full same-placement gather and are outside this guarantee. See the
[FFT destination contract](../../../../docs/design/cpu-fft-output-reuse.md#caller-owned-fft-destinations-2653)
for cache limits, layout and CUDA behavior. Eager and traced calls retain their
existing allocation behavior.

To transform a compact complex CPU or CUDA buffer you own (a grid or a slice of a
larger allocation), use `FftExecutor::fftn_in_place` / `ifftn_in_place` (or the
one-axis `fft_in_place` / `ifft_in_place`) on a `TensorWrite`. They keep no
full-size intermediate per axis, unlike `fftn_into`, and warmed CPU calls
allocate nothing. See the
[borrowed in-place contract](../../../../docs/design/cpu-fft-output-reuse.md#borrowed-in-place-c2c-2985)
and, for CUDA, its
[work-area limit](../../../../docs/design/fft-backend-execution.md#cuda-in-place-c2c-3025).

## Ordinary versus prepared einsum

Use ordinary `EinsumOps::einsum` (`[&a, &b].einsum(spec, exec)`) by default. Reuse a `ConcreteEinsumPlan`
when equation, operand order, input count, dtypes and shapes match; values may
change. The plan retains metadata/tree, not inputs or the engine. Execution
still validates and allocates; engine capabilities still apply.
`EinsumSubscripts` is a programmatic representation, not a cache. Strings are
fine for one-time preparation. Preserve explicit contraction order rather than
flattening parentheses into labels.

<!-- snippet-source: docs/tutorial-code/src/bin/tenferro_compute_skill.rs#ordinary-and-prepared-einsum -->
```rust
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_einsum::{ConcreteEinsumPlan, EinsumSubscripts, EinsumOps};
use tenferro_tensor::Tensor;

let lhs = Tensor::from_vec_col_major([2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
let rhs = Tensor::from_vec_col_major([2, 2], vec![2.0_f64, 0.0, 1.0, 2.0])?;
let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
// Ordinary execution: no explicit preparation needed.
let ordinary = [&lhs, &rhs].einsum("ij,jk->ik", &mut engine)?;
assert_eq!(ordinary.as_slice::<f64>()?, &[2.0, 4.0, 7.0, 10.0]);

// Strings are fine for one-time preparation. The plan does not retain inputs.
let plan = ConcreteEinsumPlan::prepare(&[&lhs, &rhs], "ij,jk->ik", &tenferro_einsum::EinsumOptions::default())?;
// Borrow the same engine for the whole batch. The engine holds the plan cache
// and buffer pool, so reusing it is what makes the per-call cost the numerical
// operation alone.
for (data, expected) in [
    (vec![1.0_f64, 2.0, 3.0, 4.0], [2.0, 4.0, 7.0, 10.0]),
    (vec![2.0_f64, 4.0, 6.0, 8.0], [4.0, 8.0, 14.0, 20.0]),
] {
    let next_lhs = Tensor::from_vec_col_major([2, 2], data)?;
    let result = plan.execute(&[&next_lhs, &rhs], &mut engine)?;
    assert_eq!(result.as_slice::<f64>()?, &expected);
}

// Integer labels describe the equation; this ordinary call still plans.
let equation = EinsumSubscripts::new(&[&[0, 1], &[1, 2]], &[0, 2]);
let structured = [&lhs, &rhs].einsum(&equation, &mut engine)?;
assert_eq!(structured.as_slice::<f64>()?, &[2.0, 4.0, 7.0, 10.0]);
```
<!-- end-snippet-source -->

See [Ordinary calls and prepared execution](../../../../docs/guides/ordinary-and-prepared-execution.md)
for typed, borrowed and `_into` variants and historical measurements with exact provenance.
Do not interpret ten-op chain times as one-call costs or CPU measurements as GPU
budgets. `1 ms = 1000 us`; measure the complete caller-visible workflow, including
final result observation. For overhead diagnosis explicitly configure and verify
one worker separately from CPU affinity; do not change production defaults based
on tiny-work measurements.

## Amortize session entry

Reuse a backend **and** group related operations inside one explicit session.
Pool reuse alone does not remove each external worker handoff. An M5 Max
microbenchmark measured about 26 us for an external install into 18 Rayon
workers, while the same-pool path was negligible; these are machine-specific
measurements, not a per-operation constant. For unavoidable tiny single calls,
measure the one-thread backend, which executes inline. Do not reopen a backend
inside a session or substitute an ambient global pool.

Read [CPU Session Entry and Rayon Dispatch Cost](https://tensor4all.org/tenferro-rs/guides/session-entry-cost.html)
for the conditions, historical session comparison, reproducible probes, batching,
and direct-provider limitations. Direct faer use does not remove Rayon's
handoff if it still enters a pool.

## Compile once, run many

A traced graph is a reusable program. Build its input metadata, compile once,
register the backend and extensions once, and reuse the compiled program,
backend, and runtime while passing new concrete inputs:

<!-- snippet-source: docs/tutorial-code/src/bin/tenferro_compute_skill.rs#compile-once-run-many -->
```rust
use tenferro_cpu::{runtime_engine_id, runtime_engine_registration, CpuEngine, Pool};
use tenferro_einsum::TracedEinsumOps;
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, Tensor, TraceContext};

let trace = TraceContext::new();
let input = trace.input_concrete_shape(tenferro_runtime::DType::F64, &[2])?;
let output = trace.einsum(&[&input], "i->i")?;
// Compile the shape-specialized program once.
let program = GraphCompiler::new().compile(&[&output], &[])?;

// Reuse one engine, extension registration, runtime and prepared program for
// repeated inputs: `prepare` runs once, `run` replays it.
let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
let mut builder = Runtime::builder();
builder.register_engine(runtime_engine_registration(&engine)?)?;
builder.install_extension_module(tenferro_einsum::extension_module::<CpuEngine>(
    runtime_engine_id()?,
)?)?;
let runtime = builder.build()?;
let target = engine.target();
let first = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
let prepared = runtime.prepare(
    &program,
    &[tenferro_runtime::TensorRead::from_tensor(&first)],
    &[target],
)?;
for (input, expected) in [
    (vec![1.0_f64, 2.0], vec![1.0, 2.0]),
    (vec![3.0_f64, 4.0], vec![3.0, 4.0]),
] {
    let value = Tensor::from_vec_col_major(vec![2], input)?;
    let read = tenferro_runtime::TensorRead::from_tensor(&value);
    let outputs = runtime.run(&mut [&mut engine], &prepared, &[read])?;
    let result = outputs.into_iter().next().expect("one output");
    assert_eq!(result.into_tensor(&mut engine)?.as_slice::<f64>()?, &expected);
}
```
<!-- end-snippet-source -->

The compiled program is shape-specialized. Recompile when the input shape or
other compile-time metadata changes.

## Threading

Build the pool yourself with `tenferro_cpu::Pool::builder().threads(n)`
and hand it to `CpuEngine::new`; build that engine once and pass it down.
tenferro never builds threads and never enters an ambient pool. Every CPU
kernel follows the engine's pool, so the pool's width is the whole thread
control. `CpuEngine::serial()` has no pool at all: use it for a job that already
runs inside a pool you forked, or for tiny work, not as the default engine.

For a loop of independent items with a tenferro call inside:

- **Large inner operation** (for example a GEMM, `inv`, `solve` or `eigh` of
  order around 1000 or more): keep the loop serial and give the pool to one
  engine reused for every item.
- **Many small items**: fork the loop on your own `Pool` through
  `tenferro_cpu::threadteam::Exec` and give each task one
  `CpuEngine::serial()`, reused for its items and sharing one plan cache through
  `CpuEngine::with_plan_cache`.
- **Mixed**: `CpuEngine::with_lanes` gives each lane a share of the threads for
  `svd`, `svdvals`, `qr`, `eigh`, `eigvalsh` and `eigvals` only. There is no
  supported way to give a forked job a share of the threads for `matmul`,
  `einsum`, `inv` or `solve`; pick one of the two patterns above.

The checked example and the reasoning are in the
[outer-loop decision guide](../../../../docs/guides/cpu-execution.md#outer-loops-around-tenferro-calls).

## Small hot kernels

Express large loops and contractions as one einsum or GEMM: tenferro's per-call
cost is negligible against the numerical work, and one call gets the tuned,
threaded path. A hand-written scalar loop, or a loop of tiny calls, does not.
For a small kernel called so often that the per-call cost of
[dispatch and engine cost](../../../../docs/guides/dispatch-and-engine-cost.md)
matters (an axis gather, a copy or permutation, a tiny contraction), call
[strided-rs](https://github.com/tensor4all/strided-rs) (copy, permute, map) or
[cpueinsum](https://docs.rs/cpueinsum) directly inside
`engine.with_exec(|exec| ..)`: pass `exec` to cpueinsum and its placement token
`exec.token()` to strided-rs, so the kernel still runs on the engine's threads.
Depend on the strided-rs and cpueinsum versions that `tenferro-cpu` resolves
(`cargo tree -d` must list no second `threadteam` or `tcontract-exec`), or the
token types do not match. Measure before and after.

For long-running processes, use the documented engine/runtime cache stats and
clear operations. Do not defeat cache ownership by constructing a fresh engine
for every iteration.

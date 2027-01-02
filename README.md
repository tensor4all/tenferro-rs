<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tensor4all/tensor4all-meta/main/branding/tenferro/svg/tenferro-wordmark-dark.svg">
  <img alt="tenferro" src="https://raw.githubusercontent.com/tensor4all/tensor4all-meta/main/branding/tenferro/svg/tenferro-wordmark.svg" height="64">
</picture>

# tenferro-rs

> **[Where tenferro-rs fits in the tensor4all Rust stack →](https://tensor4all.org/tensor4all-meta/stack/)**
> The layer map, from the tensor-network frontends above this crate down to the
> numerical providers below it.

**A Rust-native tensor computation stack with opt-in autodiff for scientific workloads.**

[![CI](https://github.com/tensor4all/tenferro-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/tensor4all/tenferro-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/tenferro-runtime.svg)](https://crates.io/crates/tenferro-runtime)
[![docs](https://img.shields.io/badge/docs-tensor4all.org-blue)](https://tensor4all.org/tenferro-rs/)
[![benchmarks](https://img.shields.io/badge/benchmarks-vs%20PyTorch%20%2F%20JAX-orange)](https://github.com/tensor4all/tenferro-benchmark)
[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](LICENSE-MIT)

tenferro-rs provides typed and dynamic dense tensors, explicit backend
dispatch, linear algebra, and extensible automatic differentiation
native to Rust. Use it as an ordinary tensor library first: direct
`TypedTensor` and `Tensor` APIs run through a chosen CPU or CUDA backend,
while `EagerTensor` and `TracedTensor` add automatic
differentiation when a workflow needs it. Both eager and traced modes support
VJP and JVP. Eager mode also supports PyTorch-style `backward()` for scalar
losses, while traced mode is the main surface for reusable graph transforms and
HVP-style higher-order composition. A first Metal slice (f32 and Complex32
elementwise operations behind the `metal` feature) shares memory with the CPU
engine on macOS; see
[Devices and GPU](https://tensor4all.org/tenferro-rs/guides/devices-and-gpu.html#metal).

tenferro-rs is the tensor engine behind the
[tensor4all](https://github.com/tensor4all) scientific-computing stack and is
dogfooded in its core product,
[tensor4all-rs](https://github.com/tensor4all/tensor4all-rs), and the related
Julia wrapper [Tensor4all.jl](https://github.com/tensor4all/Tensor4all.jl).

## Why tenferro-rs

- **A missing layer.** Moving tensor-network engines from Julia to Rust exposed
  a gap between ndarray, faer and the deep-learning frameworks: a tensor stack
  that is column-major, dynamic-shape, autodiff-capable and extensible.
  tenferro-rs fills that layer. The background story is in the introduction
  post,
  [From Julia to Rust](https://tensor4all.org/blog/introducing-tenferro-rs/).
- **The whole stack, down to the kernels.** CPU threads
  ([threadteam-rs](https://github.com/tensor4all/threadteam-rs)), strided
  kernels ([strided-rs](https://github.com/tensor4all/strided-rs)), binary
  contraction ([tcontract-rs](https://github.com/tensor4all/tcontract-rs)) and
  batched linear algebra ([tlinalg-rs](https://github.com/tensor4all/tlinalg-rs)
  on [colmat](https://github.com/tensor4all/colmat-rs), tensor4all's fork of faer)
  are developed together, so performance can be tuned across layers instead of
  stopping at a black box.
- **One base for Rust scientific code.** Rust scientific crates each manage
  threads in their own way, while C++ and Fortran codes share LAPACK and
  OpenMP. We build the stack as one piece, from threads to tensors. colmat
  already runs on par with MKL and AOCL on the hardware we have tested; what
  vendor libraries cannot give is one owner of the threads through every
  layer. Any crate that takes its threads from
  [threadteam-rs](https://github.com/tensor4all/threadteam-rs) shares that
  owner. See
  [Why pure Rust](https://github.com/tensor4all/tensor4all-meta/blob/main/docs/why_pure_rust.md).
- **For Julia users too.** Julia packages can call these kernels precompiled,
  which avoids long precompilation, and the same kernels can be shared across
  languages and research groups
  ([Tensor4all.jl](https://github.com/tensor4all/Tensor4all.jl) does this for
  tensor4all-rs).
- **Built for AI-assisted development.** We assume that many developers of
  tenferro-rs and of downstream projects use AI agents. Human coders are
  welcome, but we observe that most young people entering computational
  physics already use AI heavily. Issues and work logs are partly working notes
  for agents and are not written for humans to read directly; human readers
  should start from this README, the [documentation](https://tensor4all.org/tenferro-rs/),
  the [design documents](docs/design/) and the release notes.

Positioning: tenferro-rs sits between low-level array crates and full
deep-learning frameworks for Rust scientific code that needs column-major
storage, LAPACK/Fortran/Julia-friendly layouts, dynamic-shape traced programs,
explicit device control, and operation families whose AD rules can live outside
the core tensor type.

Performance is tracked openly: the
[tenferro-benchmark](https://github.com/tensor4all/tenferro-benchmark) suite
publishes reproducible CPU and GPU comparisons against PyTorch and JAX,
including the published result tables, for every workload class tenferro
targets.

![tenferro-rs architecture overview](docs/assets/tenferro-architecture.svg)

## Conventions you must know before writing code

- **Column-major storage.** Dense buffers are column-major: the leftmost
  dimension varies fastest. Row-major data passed to `from_vec_col_major` is
  silently reinterpreted as column-major — permuted/wrong values, never
  rejected.
- **No facade crate.** `cargo add tenferro` fails by design; depend on the
  crates you need (`tenferro-runtime`, `tenferro-cpu`, and operation crates).
- **Explicit backend.** Direct operations take an explicit backend argument;
  construct the backend/runtime once and reuse it — per-call construction
  discards the buffer pool.
- **Result-returning operators.** Traced operators return `Result`; propagate
  with `?`.

## Quickstart A: Direct Tensor Compute

Add the runtime, CPU backend, and linear algebra extension crates:

```toml
[dependencies]
tenferro-runtime = "0.19.1"
tenferro-cpu = "0.19.1"
tenferro-linalg = "0.19.1"
```

<!-- snippet-source: docs/tutorial-code/src/bin/direct_linalg_quickstart.rs -->
```rust
use tenferro_cpu::CpuEngine;
use tenferro_linalg::prelude::*;
use tenferro_runtime::prelude::*;

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (actual - expected).abs();
        assert!(
            error < 1.0e-12,
            "value {index}: actual={actual}, expected={expected}, error={error}"
        );
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut engine = CpuEngine::serial();

    let a = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![3.0, 0.0, 0.0, 1.0])?;
    let identity = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0])?;
    let rhs = TypedTensor::<f64>::from_vec_col_major(vec![2, 1], vec![6.0, 2.0])?;

    // One borrowed engine carries every operation, the plan cache and the
    // buffer pool.
    let product = a.matmul(&identity, &mut engine)?;
    let solution = product.solve(&rhs, &mut engine)?;
    let singular_values = product.svdvals(&mut engine)?;
    assert_eq!(product.shape(), &[2, 2]);
    assert_close(product.host_data()?, &[3.0, 0.0, 0.0, 1.0]);
    assert_close(solution.as_slice()?, &[2.0, 2.0]);
    assert_close(singular_values.as_slice()?, &[3.0, 1.0]);

    Ok(())
}
```
<!-- end-snippet-source -->

## Quickstart B: Traced AD

Add `tenferro-ad` when the same tensor stack needs graph-based `grad`, `vjp`,
or `jvp`:

```toml
[dependencies]
tenferro-runtime = "0.19.1"
tenferro-cpu = "0.19.1"
tenferro-ad = "0.19.1"
```

<!-- snippet-source: docs/tutorial-code/src/bin/traced_autodiff_jax_style.rs -->
```rust
use tenferro_ad::TracedTensorAdExt;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext, TracedTensor};

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (actual - expected).abs();
        assert!(
            error < 1.0e-12,
            "value {index}: actual={actual}, expected={expected}, error={error}"
        );
    }
}

fn run(
    tensor: &TracedTensor,
    engine: &mut CpuEngine,
) -> Result<tenferro_runtime::Tensor, Box<dyn std::error::Error>> {
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[tensor], &[])?;
    let mut builder = Runtime::builder();
    builder.register_engine(tenferro_cpu::runtime_engine_registration(engine)?)?;
    let runtime = builder.build()?;
    let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
    let mut outputs = runtime.run(&mut [engine], &prepared, &[])?;
    assert_eq!(outputs.len(), 1);
    Ok(outputs.remove(0).into_tensor(engine)?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let trace = TraceContext::new();
    let x = trace.from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
    let y = (&x * &x)?.reduce_sum(Some(&[0]))?;

    let mut engine = CpuEngine::serial();
    let y_value = run(&y, &mut engine)?;
    assert_eq!(y_value.shape(), &[] as &[usize]);
    assert_close(y_value.as_slice::<f64>().unwrap(), &[14.0]);

    let grad = y.grad(&x)?;
    let grad_value = run(&grad, &mut engine)?;
    assert_eq!(grad_value.shape(), &[3]);
    assert_close(grad_value.as_slice::<f64>().unwrap(), &[2.0, 4.0, 6.0]);

    let tangent = trace.from_vec_col_major(vec![3], vec![0.1_f64, 1.0, -2.0])?;
    let directional = y.jvp(&x, &tangent)?;
    let directional_value = run(&directional, &mut engine)?;
    assert_eq!(directional_value.shape(), &[] as &[usize]);
    assert_close(directional_value.as_slice::<f64>().unwrap(), &[-7.8]);

    Ok(())
}
```
<!-- end-snippet-source -->

For PyTorch-style eager autodiff with `backward()` and functional
`EagerRuntime` transforms, see the
[eager autodiff tutorial](https://tensor4all.org/tenferro-rs/tutorials/eager-autodiff-pytorch-style.html).
Setup notes, including local-checkout builds and the single CPU backend, are
in [Getting Started](https://tensor4all.org/tenferro-rs/getting-started/index.html).

## Examples

Larger runnable applications live in
[tensor4all/tenferro-examples](https://github.com/tensor4all/tenferro-examples):
physics-informed neural networks (Korteweg–de Vries, Burgers, Allen–Cahn, and
a Poisson problem trained with Levenberg–Marquardt), a neural ODE, a DeepONet,
neural-network quantum states, and DMFT with the IPT impurity solver. They
build against the crates released on crates.io and are also checked daily
against tenferro-rs `main`. New examples are welcome, especially ones compared
against a PyTorch, JAX or Julia implementation, with what the comparison finds
reported back as issues.

## Is tenferro for You?

tenferro-rs is a good fit when:

- **Shapes are only known at runtime.** A traced program is compiled once and
  reused while ranks, truncation thresholds, and data-dependent iteration
  counts resolve at execution time — the daily reality of tensor networks and
  much of adaptive scientific computing (see
  [dynamic and symbolic shapes](https://tensor4all.org/tenferro-rs/design/dynamic-symbolic-shapes.html)).
- **You want autodiff in Rust without a Python runtime.** `backward()` on eager
  scalar losses; VJP and JVP in both eager and traced modes; HVP-style
  higher-order composition on reusable traced graphs; shipped as a single
  binary.
- **Your data lives in the column-major world.** Storage matches Fortran,
  Julia, MATLAB, and LAPACK/BLAS conventions, and strided views bridge
  row-major data without eager copies (see
  [memory order](https://tensor4all.org/tenferro-rs/guides/memory-order.html)).
- **You need operations the core does not ship.** Operations and their AD
  rules live outside the core tensor type, so an external crate can add an
  operation family — even a different algebra, such as the
  [tropical semiring](https://github.com/tensor4all/tenferro-sci-rs)
  extension — and it flows through the same eager and traced autodiff (see
  [custom operations](https://tensor4all.org/tenferro-rs/guides/custom-operations.html)).

tenferro-rs builds on the tensor4all numerical crates described above, on
[`faer`](https://github.com/sarah-quinones/faer-rs) for dense linear algebra
(through tensor4all's fork, colmat, formerly published as `t4a-faer`), on
native CUDA and Metal backends for GPU kernels, and on
[`num-traits`](https://github.com/rust-num/num-traits) /
[`num-complex`](https://github.com/rust-num/num-complex) for generic
numerics.

Where else to look: [ndarray](https://github.com/rust-ndarray/ndarray) for
general N-dimensional arrays without autodiff or traced graphs;
[faer](https://github.com/sarah-quinones/faer-rs) directly for pure dense
linear algebra; [Burn](https://github.com/tracel-ai/burn) and
[candle](https://github.com/huggingface/candle) for deep-learning workloads.
If your host language is Python, JAX and PyTorch are the natural choice —
tenferro-rs is for projects that want this kind of stack natively in Rust.

## Which API Should I Use?

| If your workflow needs | Start with |
| --- | --- |
| Fixed scalar type, ordinary tensor computation, no autodiff | `TypedTensor<T, R>` |
| Runtime dtype selection or direct backend dispatch | `Tensor` with an explicit backend |
| Immediate execution in one runtime, optionally with `backward()`, VJP, or JVP | `EagerTensor` and `EagerRuntime` |
| Reusable graph transforms, including `grad`, VJP/JVP, and HVP-style composition | `TracedTensor`, `GraphCompiler`, and `Runtime::prepare` / `Runtime::run` |
| CUDA execution | The same tensor API plus explicit GPU upload/download and supported provider backend features |
| Apple GPU (Metal, first slice) | `tenferro_gpu::metal` behind the `metal` feature; f64 and Complex64 work stays on the paired CPU engine |
| Static-shaped StableHLO and PJRT plugin experiments | `GraphCompiler` plus `tenferro-xla` |

## Crates

tenferro-rs is a multi-crate workspace. There is intentionally no `tenferro` facade crate;
depend directly on the crates you need, starting with the smallest API that
solves your problem.

![tenferro-rs dependency footprint](docs/assets/dependency-footprint.svg)

### Core User Crates

| Crate | Use when you need |
| --- | --- |
| `tenferro-tensor` | Tensor values, typed tensors, views, dtype/runtime tensor contracts, and backend traits |
| `tenferro-cpu` | CPU backend execution |
| `tenferro-gpu` | CUDA and Metal backends and explicit device transfers |
| `tenferro-runtime` | Eager/traced execution, graph compilation, and extension runtime support |
| `tenferro-ad` | Automatic differentiation |
| `tenferro-xla` | Experimental StableHLO lowering and runtime-loaded PJRT plugin support for static-shaped traced graphs |

### Standard Operation Extensions

| Crate | Use when you need |
| --- | --- |
| `tenferro-linalg` | Linear algebra operations |

Einsum (`tenferro-einsum`), FFT (`tenferro-fft`) and the tropical semiring
(`tenferro-ext-tropical`) are published from
[tenferro-sci-rs](https://github.com/tensor4all/tenferro-sci-rs).
Pair tenferro 0.19 with tenferro-sci-rs 0.19.0 (matching 0.x versions),
tenferro 0.17 with tenferro-sci-rs 0.18.0 (published to crates.io on
2026-12-25 JST; tag `v0.18.0` at `b60fccb8637ca6656607bfe6f13f2baf6cffe08d`),
and tenferro 0.16 with tenferro-sci-rs 0.17.

### Implementation Crates

The crates `tenferro-tensor-core`, `tenferro-core-ops`,
`tenferro-cpu-basic`, `tenferro-internal-cpu-kernels`, `tenferro-cpu-fused`,
`tenferro-internal-ops`, `tenferro-internal-extension-macros`, and
`cbrng` (the dependency-free counter-based random number
algorithms and sample transforms, meant to be the building block of the
random primitives (in progress, #2714), are published building blocks for the
crates above; most users never depend on them directly.
The workspace also holds two optional adapters, published on crates.io at
0.19.0: `tenferro-mpi` (point-to-point MPI transport for host tensors) and
`tenferro-hdf5` (HDF5 payloads).
The CPU ownership split is documented in
[`docs/design/cpu-kernel-boundaries.md`](docs/design/cpu-kernel-boundaries.md).
For current backend operation coverage, start with the hand-written
[Devices and GPU coverage table](https://tensor4all.org/tenferro-rs/guides/devices-and-gpu.html#coverage).

## Documentation

The full guides, tutorials, API reference, architecture notes, and
specifications live at <https://tensor4all.org/tenferro-rs/>. Start with
[Getting Started](https://tensor4all.org/tenferro-rs/getting-started/index.html);
PyTorch/JAX users can also jump in through the
[PyTorch and JAX mapping](https://tensor4all.org/tenferro-rs/getting-started/pytorch-jax-mapping.html),
and Rust users coming from ndarray, nalgebra, or ndarray-linalg through the
[ndarray/nalgebra mapping](https://tensor4all.org/tenferro-rs/getting-started/ndarray-nalgebra-mapping.html).
Agents and users writing downstream Rust should load the bundled
[tenferro-compute skill](https://github.com/tensor4all/tenferro-rs/blob/main/.agents/skills/tenferro-compute/SKILL.md)
for API-tier, crate, import, and pitfall guidance. For downstream
implementation, review, debugging, or benchmarking of code that consumes
`tenferro-*` crates, also load the cross-repository
[using-tenferro skill](https://github.com/tensor4all/tensor4all-meta/blob/main/skills/using-tenferro/SKILL.md)
for API discovery in the resolved source, numerical validation, FFTs, peak
memory, performance, and CUDA guidance. Or start from the
[llms.txt index](docs/llms.txt) — the single machine-oriented router whose
entries (including the skill's [API cheatsheet](https://tensor4all.org/tenferro-rs/skill-references/api-cheatsheet.md),
[crate selection](https://tensor4all.org/tenferro-rs/skill-references/crate-selection.md),
[performance idioms](https://tensor4all.org/tenferro-rs/skill-references/performance-idioms.md),
and [pitfalls](https://tensor4all.org/tenferro-rs/skill-references/pitfalls.md)
recipes) are one fetch away.

Selected deep dives:

- [Dispatch and engine cost](docs/guides/dispatch-and-engine-cost.md)
  — what one call costs with a caller-held engine, and the supported ways to
  amortize it.

- [Storage ownership](https://tensor4all.org/tenferro-rs/storage-ownership.html)
  — one physical owner, borrowed views, explicit copies/transfers, and prepared
  access boundaries.
- [Ordinary calls and prepared execution](https://tensor4all.org/tenferro-rs/guides/ordinary-and-prepared-execution.html)
  — reuse one engine and prepared programs, and interpret measured overhead with its actual timing scope.
- [Views and slicing](https://tensor4all.org/tenferro-rs/guides/views-and-slicing.html)
  — static-rank views, mutable disjointness, and explicit `duplicate()`.
- [Devices and GPU](https://tensor4all.org/tenferro-rs/guides/devices-and-gpu.html)
  — explicit CPU and CUDA control; tensors never move
  between devices silently. Its [CUDA compatibility matrix](https://tensor4all.org/tenferro-rs/guides/devices-and-gpu.html#cuda-and-nvidia-library-compatibility)
  lists the supported and CI-tested driver, runtime, cuTENSOR, cuBLAS,
  and cuSOLVER combinations.
- [Dynamic and symbolic shapes](https://tensor4all.org/tenferro-rs/design/dynamic-symbolic-shapes.html)
  — how runtime-dependent dimensions work in traced programs.
- [XLA and PJRT](https://tensor4all.org/tenferro-rs/guides/xla.html)
  — experimental StableHLO lowering and PJRT plugin loading for static-shaped
  graphs via `tenferro-xla`.
- [Custom operations](https://tensor4all.org/tenferro-rs/guides/custom-operations.html)
  — extension operations and AD rules from external crates.

## Binary size

A release binary that goes through `&mut dyn Engine` carries the whole engine vtable
(every op for every dtype) unless the compiler can see through the trait object. The
supported way to remove it is **fat LTO in the downstream crate's own manifest** (a
library's `[profile]` does not apply to its consumers):

```toml
[profile.release]
lto = "fat"
codegen-units = 1
```

`lto = "thin"` does not help: it does not devirtualise, so the vtable stays.

Measured effect (`__text` on macOS, `.text` + rodata on Linux; the full record, with
the probes' shape, per-crate and per-dtype breakdowns, is in
[`docs/benchmarks/2764-binary-size-and-small-blocks.md`](docs/benchmarks/2764-binary-size-and-small-blocks.md)):

| probe | host, commit | stock release | `lto = "fat"`, `codegen-units = 1` |
|---|---|---:|---:|
| `dyn Engine` cholesky | Apple M2, `61e0a108` | 19.5 MB | 2.5 MB |
| SDP-like mix | Apple M2, `61e0a108` | 21.0 MB | 7.4 MB |

On Linux x86_64 at `bbe33d754` the same SDP-like mix measures 38.7 MB → 8.2 MB
(`.text` + rodata).

**Cost.** Fat LTO is a release-profile setting, not a development one: on an M2
(8 cores) an incremental rebuild after a one-line leaf change takes about 98 s instead
of 1.9 s, and peak RSS is 2.3 GB instead of 0.9 GB.

**Next step: dtype features.** What fat LTO leaves is mostly f32/c32 code. A build that
needs only some dtypes can drop the rest with `default-features = false`; see
[Cargo features](https://docs.rs/tenferro-cpu) of `tenferro-cpu`.

**Limit.** The fat-LTO result holds only while the engine trait object does not escape,
that is, is not stored or passed through `black_box`. A trait object that escapes keeps
the vtable (15.0 MB in the `black_box`ed `&mut dyn Engine` coercion probe on M2). It was not measured on the AD or graph
runtime path, which takes `&mut dyn ExecutionEngine`.

## Project

**Stability.** tenferro-rs is a pre-1.0 experimental research platform;
public APIs may change substantially, including across 0.x releases. Pin
exact versions or commits, and follow the current documentation as the
primary reference — migration notes accompany major breaking changes. The
stack is dogfooded in
[tensor4all-rs](https://github.com/tensor4all/tensor4all-rs) and related
tensor4all projects.

**Engineering discipline.** Numerical correctness — especially automatic
differentiation — is validated against reference oracles (finite-difference
and Torch reference data in
[tensor-ad-oracles](https://github.com/tensor4all/tensor-ad-oracles); see the
[oracle support table](https://tensor4all.org/tenferro-rs/oracle/tensor-ad-oracles-support.html)),
enforced per-file coverage thresholds, and the reproducible
[tenferro-benchmark](https://github.com/tensor4all/tenferro-benchmark) suite.
Every documentation example compiles and runs in CI. The AD replay also runs as
an [oracle replay nightly](.github/workflows/oracle-replay-nightly.yml) job at
17:37 UTC, on days when the default branch got a commit in the last 24 hours (or
when dispatched with `force=true`). A failing night files one issue labelled
`nightly-oracle-failure` that names the failing oracle `case_id`s, and a later
replay that actually ran and passed comments its run and closes that issue; see
[the oracle support notes](docs/oracle/tensor-ad-oracles-support.md#nightly-replay-failure-reporting-and-recovery).

**AI-assisted development.** tenferro-rs assumes AI-assisted and agentic
coding for development, migration, and review. AI output is never accepted as
authority by itself: changes are validated against repository rules
([REPOSITORY_RULES.md](REPOSITORY_RULES.md), [PERFORMANCE_TIPS.md](PERFORMANCE_TIPS.md)),
oracle checks, CI, reproducible
benchmarks, and maintainer review, with design records under
[docs/design/](docs/design/) and [docs/worklogs/](docs/worklogs/) keeping the
process coherent. Why we work this way is part of the
[introduction post](https://tensor4all.org/blog/introducing-tenferro-rs/).

## Community

Questions, design discussions, and contributor coordination happen in the
tenferro Matrix room:

- [#tenferro-tensor4all:matrix.org](https://matrix.to/#/#tenferro-tensor4all:matrix.org)

Use GitHub issues for bug reports, feature requests, and decisions that need
tracking; use Matrix for lightweight discussion before filing or implementing
changes. The broader tensor4all community uses the
[tensor4all mailing list](https://groups.google.com/g/tensor4all) for
announcements, and the community entry point is <https://tensor4all.org/>.

## Acknowledgments

tenferro-rs stands on excellent work across several ecosystems, and aims to
integrate with and contribute back to them.

- **GPU.** The CUDA backend builds on the NVIDIA CUDA toolkit,
  cuTENSOR, cuSOLVER, and cuBLAS, all loaded at run time; the driver
  and runtime bindings come from [`cudarc`](https://github.com/coreylowman/cudarc).
  The Metal backend loads
  Apple's Metal framework at run time.
- **CPU / numerics.** Dense CPU linear algebra builds on
  [`faer`](https://github.com/sarah-quinones/faer-rs) through tensor4all's
  fork [colmat](https://github.com/tensor4all/colmat-rs), with numeric
  foundations from [`num-traits`](https://github.com/rust-num/num-traits) and
  [`num-complex`](https://github.com/rust-num/num-complex).
- **Design heritage.** Operation semantics and AD rules living outside an
  all-in-one tensor type follow the Julia numerical-computing community
  (ChainRules). Autodiff is implemented by `tenferro-ad` and
  `tenferro-internal-ops`, with extension families registering semantic AD
  rules rather than embedding formulas in an all-in-one tensor type.
- **JAX.** The traced-graph compilation and trace-then-transform autodiff
  architecture follow JAX: linearize-then-transpose AD, the `dot_general`
  contraction primitive and StableHLO-style op vocabulary, and individual AD-rule conventions such as
  the complex SVD gauge correction and gradient seed conventions.
- **PyTorch.** Eager execution with `backward()` follows PyTorch's API
  shape. PyTorch's manual autograd formulas (`derivatives.yaml`,
  `FunctionsManual.cpp`, the `handle_r_to_c` convention) serve as comparison
  baselines for AD rules, and the
  [tensor-ad-oracles](https://github.com/tensor4all/tensor-ad-oracles)
  reference data is generated by running PyTorch and cross-checking against
  independent finite differences. No source code from either project is
  copied; the oracle data contains numeric values and provenance metadata
  only.

Thanks to these projects, communities, and their maintainers.

A per-component table of which external projects each crate builds on, and
the algorithm-origin references, is maintained in the
[Provenance and Citation Policy](docs/PROVENANCE_AND_CITATION_POLICY.md).

## How to Cite

If you use tenferro-rs in research, please read the
[Provenance and Citation Policy](docs/PROVENANCE_AND_CITATION_POLICY.md)
and cite the original papers of the algorithms your work relies on, and
check the citation policies of the upstream projects the components you use
build on, applying them recursively. This is the permanent citation style
for this project: a future tenferro-rs software paper will add to, not
replace, these upstream citations. Until then, reference tenferro-rs
directly by repository URL and version or commit.

## Contributing

Bug reports, minimal reproducers, proposed regression tests, feature
requests, design discussions, documentation improvements, benchmark reports,
prototype branches, and pull requests are welcome. Pull requests are accepted
from any account, forks included; a prior issue is recommended for substantial
work, not required.

### Contributions we are looking for

- **Examples in [tenferro-examples](https://github.com/tensor4all/tenferro-examples).**
  An application from your field, compared against a PyTorch, JAX or Julia
  implementation, with what the comparison finds reported back to tenferro-rs
  as issues or PRs.
- **colmat on more hardware.** Tuning [colmat](https://github.com/tensor4all/colmat-rs)
  kernels and benchmarking them on CPUs we do not have.
- **More GPU backends.** ROCm (see the
  [design](https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/rocm-backend.md)),
  Intel GPUs, and extending the first Metal slice
  ([design](https://github.com/tensor4all/tensor4all-meta/blob/main/docs/design/metal-backend.md)).

### Software paper: join as a co-author

We plan to submit a software paper on tenferro at the end of January 2027 (the
journal is not fixed and acceptance is not guaranteed). People who make a
substantial contribution to tenferro-rs, its upstream crates (strided,
tcontract, tlinalg, threadteam, colmat, ...),
[tenferro-sci-rs](https://github.com/tensor4all/tenferro-sci-rs) or
[tenferro-examples](https://github.com/tensor4all/tenferro-examples) can join
the author list. The criteria and how to apply are in
[tensor4all/tenferro-paper](https://github.com/tensor4all/tenferro-paper)
([AUTHORS-NOTES.md](https://github.com/tensor4all/tenferro-paper/blob/main/AUTHORS-NOTES.md));
contributors coordinate in the tenferro Matrix room
[#tenferro-tensor4all:matrix.org](https://matrix.to/#/#tenferro-tensor4all:matrix.org).

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution policy and the
supported AI-assisted workflows, and [GOVERNANCE.md](GOVERNANCE.md) for
maintainer roles, merge authority, and the project-direction decision model.
Maintainers are listed in [CONTRIBUTORS.md](CONTRIBUTORS.md).

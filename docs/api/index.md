# API Reference

## Rustdoc

The public API is split by responsibility. Start with
[`tenferro-runtime`](./tenferro_runtime/index.html) for concrete tensors,
traced graphs, compilation, execution, and extension runtime registration; add
[`tenferro-ad`](./tenferro_ad/index.html) when you need eager execution or
automatic differentiation.

For contributors, internal crate APIs are also available in the
[full workspace Rustdoc index](./index.html).

## Workspace Crates

- [tenferro-runtime](./tenferro_runtime/index.html): concrete tensor helpers,
  traced tensors, graph compilation/execution, extension runtime registration,
  and extension cache storage
- [tenferro-ad](./tenferro_ad/index.html): eager runtime, eager tensors, and
  traced AD extension traits
- [tenferro-xla](./tenferro_xla/index.html): experimental StableHLO lowering
  and runtime-loaded PJRT plugin support for static-shaped traced programs
- [tenferro-tensor](./tenferro_tensor/index.html): dense runtime tensors,
  typed views, backend traits, and backend-independent contracts
- [tenferro-cpu](./tenferro_cpu/index.html): public CPU backend, CPU execution
  sessions, execution context, provider selection, thread policy, and
  resource-pool controls
- [tenferro-gpu](./tenferro_gpu/index.html): CUDA backend and GPU
  transfer helpers
- [tenferro-linalg](./tenferro_linalg/index.html): linear algebra traced APIs,
  eager helpers, extension runtime, and optional linalg AD rules

Einsum (`tenferro-einsum`), FFT (`tenferro-fft`) and the tropical semiring
(`tenferro-ext-tropical`) are published from
[tenferro-sci-rs](https://github.com/tensor4all/tenferro-sci-rs).
Pair tenferro 0.19 with tenferro-sci-rs 0.19.0 (matching 0.x versions),
tenferro 0.17 with tenferro-sci-rs 0.18.0 (published to crates.io on
2026-12-25 JST; tag `v0.18.0` at `b60fccb8637ca6656607bfe6f13f2baf6cffe08d`),
and tenferro 0.16 with tenferro-sci-rs 0.17.

## Optional Adapter Crates

These are workspace members whose system bindings are opt-in features; a default
build contains no MPI or HDF5 edge.

- [tenferro-mpi](./tenferro_mpi/index.html): blocking point-to-point MPI
  transport for host tensors, with `system` and `runtime` backends (published
  on crates.io at 0.19.0)
- [tenferro-mpi-capi](./tenferro_mpi_capi/index.html): C entry points that attach the
  transport to a communicator an MPI.jl or mpi4py host already owns (not published
  on crates.io; empty without its `runtime` feature)
- [tenferro-hdf5](./tenferro_hdf5/index.html): HDF5 payload adapter behind the
  `hdf5` feature (published on crates.io at 0.19.0)

## Extension and Consumer Crates

These crates are not published. They show how an application adds a scalar
tenferro does not declare and how it composes that support with the canonical
one, and their tests are the executable evidence for those boundaries. The
[adding an external scalar](../guides/external-scalars.md) guide runs the path
end to end and names the test behind every claim.

- [tenferro-df16-proof](./tenferro_bf16_proof/index.html): standard bfloat16
  carried as a stored scalar, with the shared elementwise path, directed
  bfloat16/f32 conversions, and a reduction whose accumulation rule is stated and
  measured
- [tenferro-df64-proof](./tenferro_df64_proof/index.html): an externally defined
  scalar with its own arithmetic, QR factorisation, extension operations, and
  first-order AD rules
- [tenferro-scalar-consumer-algorithm](./tenferro_scalar_consumer_algorithm/index.html):
  the algorithm role, which states the capabilities it needs and never names a
  scalar, a provider, or a dtype
- [tenferro-scalar-consumer-application](./tenferro_scalar_consumer_application/index.html):
  the application role, which binds those capabilities to canonical support and
  to the external scalar

## Internal Implementation Crates

These crates are documented for contributors and crate-boundary review. They
are not the recommended application-facing API surface.

- [tenferro-core](./tenferro_core/index.html): backend-independent one-route
  tensor, storage, layout, target and validated entry primitives
- [tenferro-one-route-fft](./tenferro_one_route_fft/index.html): stage 1
  host complex FFT test-support operation
- [tenferro-one-route-linalg](./tenferro_one_route_linalg/index.html): stage 2
  factorisations and solves of the one-route redesign, on the host
- [tenferro-route-ad](./tenferro_route_ad/index.html): stage 3 one-route
  automatic differentiation crate (placeholder in O1, unpublished)
- [tenferro-tensor-core](./tenferro_tensor_core/index.html): host-only tensor
  data model, dtype tags, scalar traits, rank metadata, and metadata-only views
- [tenferro-core-ops](./tenferro_core_ops/index.html): internal primitive
  operation catalog metadata
- [tenferro-cpu-basic](./tenferro_cpu_basic/index.html): shared CPU buffer
  pool, full-overwrite guard, and host strided adapters
- [tenferro-internal-cpu-kernels](./tenferro_internal_cpu_kernels/index.html):
  ordinary CPU dtype-dispatch kernels and pool-aware read-into replay
- [tenferro-cpu-fused](./tenferro_cpu_fused/index.html): runtime-DAG fused
  elementwise CPU adapter
- [tenferro-internal-ops](./tenferro_ops/index.html): graph operation
  vocabulary, shared primitive-rule vocabulary and metadata
- [tenferro-ops](./tenferro_route_ops/index.html): stage 2 one-route elementwise,
  analytic, conversion, structural, indexing, dynamic-extent, contraction,
  reduction, softmax, normalization and random operations (unpublished)
- [tenferro-internal-extension-macros](./tenferro_extension_macros/index.html):
  internal extension-op registration macros
- [cbrng](./cbrng/index.html): counter-based
  random number algorithms (Philox4x32-10, Threefry2x32-20), key derivation, and
  the bit-reproducible sample transforms

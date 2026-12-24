# XLA Backend Design

Date: 2026-06-14
Status: Experimental implementation
Related issue: https://github.com/tensor4all/tenferro-rs/issues/984

## Summary

The XLA path is a peer executor over `CompiledGraph` lowering views. It is
implemented in `tenferro-xla`, not in `tenferro-runtime`, and it does not
implement `TensorBackend`. Public graph users should pass `CompiledGraph`
directly through `lower_compiled_to_stablehlo` or
`XlaExecutor::run_compiled_*`; the lower-level `SemanticProgram` APIs remain
available for operation crates and internal lowering tests.

```text
CompiledGraph lowering view
  |
  v
tenferro_xla::lower_compiled_to_stablehlo()
  |
  v
StableHLO MLIR text
  |
  v
OpenXLA execution check or runtime-loaded PJRT plugin
```

The native path remains:

```text
CompiledGraph -> Runtime::run_compiled
```

## Runtime Dependency Boundary

XLA and PJRT are optional runtime dependencies. The `pjrt` feature enables
dynamic loading with `libloading`, but tenferro does not link a PJRT library at
compile time.

The loader contract is:

- `TENFERRO_PJRT_PLUGIN` points at the default PJRT plugin shared library.
- `TENFERRO_PJRT_GPU_PLUGIN` is available for GPU-specific scripts.
- The plugin must export `GetPjrtApi`.
- Missing variables, empty variables, missing files, and missing symbols return
  explicit errors.

This keeps the XLA boundary out of `tenferro-runtime` and avoids introducing
XLA as a transitive dependency for users who only need native execution. The
Phase 8 `CompiledGraph` wrappers are intentionally thin: they do not add a
runtime-owned `SubgraphCompiler` implementation or a PJRT executable cache.

## StableHLO Subset

The Phase 1 lowering implementation supports exact static shapes, `F32`, `F64`,
and this operation set:

- `Constant`
- `Add`
- `Subtract`
- `Multiply`
- `Negate`
- `Divide`
- `Abs`
- `Exp`
- `Log`
- `Sin`
- `Cos`
- `Tanh`
- `Sqrt`
- `Rsqrt`
- `Pow`
- `Expm1`
- `Log1p`
- `Maximum`
- `Convert`
- `Reshape`
- `BroadcastInDim`
- `Transpose`
- `ReduceSum`
- `ReduceMax`
- `DotGeneral`

Unsupported dtypes, non-exact extents, extension operations without a
fixed-shape standard-op lowering, and unsupported `ExecOp` variants fail
before PJRT compilation.

Operation-family APIs can still reach this path when they build or expose a
fixed-shape lowering to supported standard operations. For example,
fixed-shape N-ary einsum plans that `tenferro-einsum` expands into
`dot_general` operations lower like any other standard traced graph.

Phase 2 is reserved for operations that need additional dtype or semantic
contracts: `Compare`, `Select`, `Minimum`, `Clamp`, `Sign`, and
complex-oriented `Conj`. `Maximum` lowers to `stablehlo.maximum` (IEEE-754
maximum, which propagates NaN), and `ReduceMax` lowers to a
`stablehlo.reduce` with `stablehlo.maximum` and a `-inf` identity, so the
unmasked `Softmax` semantic op (softmax and log-softmax, which use `ReduceMax`,
`Maximum` and `Subtract`) lowers through standard ops, and so does its row VJP
`SoftmaxVjp`. A `ReduceMax` over a zero-length axis is refused at lowering with
the native CPU backend's `InvalidArgument` error, because an extremum has no
empty-domain value; softmax along an empty axis still lowers, since no element of
its empty output reads that statistic. `NormRow` and its two VJPs (layer and RMS
norm) also lower through standard ops. The masked softmax forms are refused at
their `Bool` mask; they still need `Compare`/`Select` lowering. `Erf` and `Erfc` are rejected with an explicit
`UnsupportedOp` until the emitter produces the CHLO ops `chlo.erf`/`chlo.erfc`,
and `Xlogy` is rejected explicitly until `Compare`/`Select` lowering lands. The
activation semantic ops lower directly: `Sigmoid` to `stablehlo.logistic`,
`Silu` to `x * logistic(x)` and `GeluTanh` to its `tanh` formula with splat
constants. `Gelu` (needs `chlo.erf`) and `Softplus` (its stable decomposition is
not emitted by this lowering) are rejected with an explicit `UnsupportedOp`.

## Shape and Layout

StableHLO tensor types encode logical dimension order, not physical host memory
order. tenferro's host tensors are compact column-major. PJRT host transfers may
expect or return C-contiguous host bytes, so `tenferro-xla` owns the layout
boundary. Input upload passes column-major `byte_strides` to
`PJRT_Client_BufferFromHostBuffer` so PJRT can read the tenferro host buffer
directly. Output download passes a column-major `host_layout` to
`PJRT_Buffer_ToHostBuffer` and constructs the tenferro tensor directly from the
returned buffer.

`dot_general` also has a logical ordering mismatch. StableHLO batched
`dot_general` produces `[batch..., lhs_free..., rhs_free...]`, while tenferro's
`DotGeneralConfig` produces `[lhs_free..., rhs_free..., batch...]`. The lowering
emits a StableHLO `transpose` after batched `dot_general` so the result shape
matches tenferro's existing contract.

## Verification

The implementation has four verification layers:

- Rust lowering tests for emitted StableHLO structure and unsupported errors.
- `pjrt` feature tests for runtime plugin env-var loading and `dlopen` errors.
- Rust API tests for the `run_with_inputs` / `run_many_with_inputs` execution
  boundary when no plugin is loaded.
- An environment-gated execution test that writes generated StableHLO to a
  temporary file and runs OpenXLA's `run_hlo_module` when
  `TENFERRO_XLA_RUN_HLO_MODULE` is set. This includes a direct static graph, a
  Phase 1 elementwise graph, and a fixed-shape N-ary einsum module after
  extension standard-op lowering.

The external execution test is intentionally environment-gated. Normal CI does
not require a local OpenXLA checkout or GPU, but a configured developer machine
can run the same generated StableHLO through `Host` or `CUDA` platforms.

### Fusion report (#3183)

Fusion on XLA is observed, not required (#3181 D6). `tenferro_xla::kernel_count`
gives the two numbers of the report for one graph:

- `count_unfused_stablehlo_ops` (before): one kernel per non-constant StableHLO
  op of the lowered module, scalar broadcasts included. The NN chains on a
  `[4, 8]` f64 input are pinned in `tests/integration/kernel_count_report.rs`:
  `sigmoid` 1, `silu` 2, `gelu_tanh` 9, `softmax` 11, `log_softmax` 12,
  `layer_norm` 14, `rms_norm` 9, `-softmax(tanh(x))` 13.
- `count_optimized_hlo_kernels` (after): a static HLO estimate of the launches
  left, read from the `ENTRY` computation of XLA's `*after_optimizations.txt`
  dump (fusions, custom calls, and unfused ops; parameters, constants, tuples
  and bitcasts are free). It is not a measured GPU launch count.

`XlaExecutor::compile` / `XlaExecutor::compile_compiled` (under the `pjrt`
feature) compile a program once into a reusable `XlaExecutable`, whose `run` /
`run_many` methods execute without recompiling.
`optimized_kernel_counts_report_when_configured` uses `compile_compiled` + `run`
to print both kernel counts alongside compile time and steady-state median
execution time per chain when `TENFERRO_PJRT_PLUGIN`,
`TENFERRO_XLA_KERNEL_REPORT_DUMP=<dir>` and
`XLA_FLAGS="--xla_dump_to=<dir> --xla_dump_hlo_as_text"` are set. The GPU
numbers and steady-state timings remain to be recorded on a GPU PJRT host.

On an A100 host, with `XLA_ROOT` pointing to the site-packages directory
holding `jax_plugins/xla_cuda12`, `nvidia/cudnn/lib` and `nvidia/cuda_nvcc`
(defaulting to the active Python environment's `platlib`), and `DUMP_DIR`
set to a fresh empty directory (both `XLA_ROOT` and `DUMP_DIR`, including
`TMPDIR` if set, must not contain whitespace, quotes, or backslashes because
XLA parses `XLA_FLAGS` on its own; the script rejects such paths before
running Cargo):

```bash
set -euo pipefail
XLA_ROOT="${XLA_ROOT:-$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')}"
DUMP_DIR="$(mktemp -d)"
case "${XLA_ROOT}${DUMP_DIR}" in
  *[[:space:]]* | *\'* | *\"* | *\\*)
    printf 'error: XLA_ROOT (%s) and DUMP_DIR (%s) must not contain whitespace, quotes, or backslashes\n' "${XLA_ROOT}" "${DUMP_DIR}" >&2
    rmdir "${DUMP_DIR}" 2>/dev/null || true
    exit 1
    ;;
esac
export TENFERRO_PJRT_PLUGIN="${XLA_ROOT}/jax_plugins/xla_cuda12/xla_cuda_plugin.so"
export TENFERRO_XLA_KERNEL_REPORT_DUMP="${DUMP_DIR}"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=${XLA_ROOT}/nvidia/cuda_nvcc --xla_dump_to=${DUMP_DIR} --xla_dump_hlo_as_text"
export LD_LIBRARY_PATH="${XLA_ROOT}/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo test --release -p tenferro-xla --features pjrt --test integration optimized_kernel_counts -- --nocapture
```

#### XLA CPU observation (not the GPU report)

The same `[4, 8]` f64 modules, lowered at `d92ff4834`, all compile with the XLA
CPU client of `jax[cpu]` 0.12.2 on macOS arm64. `count_optimized_hlo_kernels`
on the resulting optimized HLO gives the values below. Every counted op is a
fusion, with no custom calls. XLA's CPU and GPU pipelines fuse differently, so
these numbers do not predict the GPU counts.

| chain | before | after (XLA CPU) |
| --- | ---: | ---: |
| `sigmoid` | 1 | 1 |
| `silu` | 2 | 1 |
| `gelu_tanh` | 9 | 1 |
| `softmax` | 11 | 4 |
| `log_softmax` | 12 | 3 |
| `layer_norm` | 14 | 3 |
| `rms_norm` | 9 | 2 |
| `-softmax(tanh(x))` | 13 | 5 |

## Future Work

- Verify `run_with_inputs` against a standalone CPU PJRT plugin in an
  environment-gated value test. The CUDA path is covered by the prebuilt
  OpenXLA/JAX CUDA PJRT plugin check.
- Add executable cache entries keyed by StableHLO fingerprint, plugin identity,
  platform, compiler options, and layout policy.
- Extend dtype and operation coverage after each new lowering is verified by
  OpenXLA execution.
- Add direct native CPU-vs-XLA value comparisons once the Rust PJRT execution
  wrappers are complete.

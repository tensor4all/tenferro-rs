# One route, stage 2: T9 linalg entry overhead repairs (A+B+C)

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453). Base branch: `one-route/s2-t9-linalg` (`21bbc8360`, stacked on [#3500](https://github.com/tensor4all/tenferro-rs/pull/3500)).

## Decisions

- **A — Lean path for an operand read in place.** When a borrowed operand is not conjugated and has no negative strides (and is contiguous where the provider takes a slice), kernels bypass the 416-byte `Source` builder, `Layout` reconstruction, and scratch-copy staging, and take the raw host descriptor directly. The copied/conjugated/negative-stride path stays intact in a `#[cold] #[inline(never)]` fallback (`host_copied`). This covers `run_into`, `Uplo::Upper` (stack-allocated transposed metadata for rank <= 8 with heap fallback for spilled ranks in `Eigh`/`Eigvalsh`; compact adjoint copy in `Cholesky`), and `VectorGauge::CanonicalPivot`.
- **A — Direct serial dispatch in `CpuExt::with_exec` and hot-path inlining.** Calling `kernel(Exec::serial(), workspace)` directly inside `#[inline(always)] CpuExt::with_exec` (removing the extra closure through `Cpu::with_token`) together with `#[inline(always)]` on `provide`, `run_workspace`, and `Slots::new` eliminates two 200-byte `memcpy` copies of the `threadteam::Exec` token and out-of-line `Slots::new` calls in `Svd::host<f64>`. No public API in `tenferro-cpu` changes.
- **B — Pass the kept byte scratch without `*_workspace` queries.** Every `tlinalg::*::*_workspace` size query is removed from `tenferro-one-route-linalg` (spectral, solve, QR, LU, and `HouseholderQr`). `run_workspace` and `run_with_parts` pass the engine's kept byte scratch directly to `tlinalg::*::*_into`, relying on `tlinalg`'s contract that `InsufficientWorkspace { needed, .. }` is returned before writing any output or in-place operand; the `#[cold] #[inline(never)]` retry helper grows the kept buffer once and retries. `Scratch::bytes_at_least` updates `Usage::scratch_bytes` to the full lent buffer length so usage accounting stays exact.
- **Workspace scratch method.** `Workspace::byte_scratch_at_least` is added as a documented `pub` method on `tenferro-core::engine::Workspace` (matching `Workspace::byte_scratch` in the `publish = false` `tenferro-core` crate). Zero public items are added to published crates (`tenferro-cpu`) or to `tenferro-one-route-linalg`.
- **C — Do not re-validate a `Layout` when constructing `RawStridedRef`/`RawStridedMut`.** `Layout::raw_ref`, `raw_mut`, `raw_span_ref`, and `raw_span_mut` check only the backing slice length (`self.count != 0 && self.end > data.len()`, or `self.end - self.start > data.len()`) and construct `RawStridedRef`/`RawStridedMut` via `new_unchecked`, preserving identical error and empty-layout semantics because `Layout::new`/`set_compact` already validated rank, dimensions, strides, and reachable index bounds. The same applies to internal `Source::read`, `copy`, `adjoint_into`, and `Solve` descriptors.
- **D intentionally omitted.** Caching or memoising the last call on the engine (`Op` equality / hidden state) is outside this change.

## Public surface

- **Only one new public item:** `Workspace::byte_scratch_at_least` (`pub fn` in `tenferro-core::engine`, crate `publish = false`). It is a documented `pub fn`, not `#[doc(hidden)]`, because `scripts/ci/check_hidden_pub.py --check` rejects new hidden `pub` items and the check must pass. The owner accepted it ($mJ-8MfaJ, 2027-01-01) on the ground that `tenferro-core` is not published.
- **Other new items are not public:** `Layout::checked_span_offset` is a private `fn`; `Scratch::bytes_at_least` is `pub(crate)`; the new `tenferro-one-route-linalg` helpers `batch_of`, `in_place_view`, `contiguous_view`, `Bytes`, `AttemptError`, `run_workspace`, and `run_with_parts` are `pub(crate)`. `Layout::raw_ref` and `Layout::raw_mut` are pre-existing `pub` methods whose bodies changed. No public item is added to any published crate (`tenferro-cpu`) or to `tenferro-one-route-linalg`.
- **Promotion requirement:** `Workspace::byte_scratch_at_least` MUST be removed or made private when `tenferro-core` is promoted to main (and before any publish). Any new `pub(crate)` helper that is promoted to `pub` at that time carries the same requirement.

## Verification conclusions and constraints

- **Attribution basis (evo-w10, core cycles on evo, mean over 8 link layouts, n = 2 SVD / Cholesky ns above bare `tlinalg`):** A = 59 / 27 ns, B = 58 / 12 ns, C = 6 / 4 ns, A+B+C together = 102 / 49 ns (projecting SVD ~265 ns vs 200 ns limit and Cholesky ~49 ns vs 60 ns limit on evo2).
- **Local paired overhead measurements (`minisforum`, 13th Gen Intel Core i9-13900HX, `no_turbo=1`, `powersave`, baseline release build, 1 thread pinned to P-core `cpu2` with `cpu2` 0.00% busy before/after, 3 valid runs each):**

| Benchmark (median of 3 runs, ns above bare) | Before (`21bbc8360`) | After (A+B+C) | Ratio | Delta |
| --- | --- | --- | --- | --- |
| SVD n = 2 (`allocs` 1 vs 3) | 572.0 (563.7, 575.2, 572.0) | 427.9 (430.3, 423.7, 427.9) | 0.748x | -144.1 ns |
| SVD n = 8 | 578.6 (578.6, 580.8, 536.6) | 344.7 (378.9, 344.7, 342.3) | 0.596x | -233.9 ns |
| Cholesky n = 2 (`allocs` 0 vs 1) | 188.4 (190.0, 188.4, 164.9) | 95.6 (83.1, 118.2, 95.6) | 0.507x | -92.8 ns |
| Cholesky n = 8 | 214.0 (214.0, 214.0, 190.8) | 114.9 (97.1, 133.5, 114.9) | 0.537x | -99.1 ns |
| FFT n = 4 (non-regression check) | 79.45 (80.60, 78.95, 79.45) | 76.60 (76.65, 72.64, 76.60) | 0.964x | -2.85 ns |
| FFT n = 64 | 73.28 (74.03, 73.28, 68.10) | 72.93 (72.93, 67.45, 73.07) | 0.995x | -0.35 ns |

- **Gate constraint:** `minisforum` runs with boost disabled at 2.2 GHz, so absolute nanoseconds exceed the evo2 limits (200 ns SVD, 60 ns Cholesky, 60 ns FFT) and only before/after ratios establish the local improvement (0.748x SVD n = 2, 0.507x Cholesky n = 2, no FFT n = 4 regression). The authoritative evo2 gates remain to be run by the benchmark lead after merge; the owner's limits are unchanged.
- **Correctness and soundness:** Unit and integration tests cover too-small kept scratch triggering `InsufficientWorkspace` and retrying with exact `Usage::scratch_bytes` tracking (`run_workspace`, `run_with_parts`, `Workspace::byte_scratch_at_least`, and end-to-end `Cholesky`/`Svd`/`Eigh` including `Uplo::Upper`, `CanonicalPivot`, and `run_into`), bit-for-bit/numeric agreement between in-place and copied operand paths across all four dtypes and rank > 8 `Uplo::Upper`, and layout descriptor bounds parity for signed, broadcast, empty, spilled, and offset layouts. All five one-route host crates pass unit/integration/doc tests, strict lints, formatting, repository invariant checks, and Miri over `tenferro-core` and `tenferro-cpu`'s `one_route` module.

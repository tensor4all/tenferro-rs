# One route: the slower rows of the T14 comparison, and what is left before `main`

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453), sections 13 and 14. The comparison is the [T14 run](https://github.com/tensor4all/tenferro-benchmark/tree/probe/p455.3-t14-412-e28b504c/data/probes/p455.3-t14-412-e28b504c) on evo2 (jobs 11207 and 11208): 412 frozen rows, tenferro 0.19.1 from crates.io against `redesign/one-route` at `e28b504c`.

## Conclusions

- **The T14 run did not measure the new route.** Its rows call the published API (`tenferro-linalg`, `tenferro-cpu`), which the branch still contains. The crates `tenferro-one-route-linalg` and `tenferro-one-route-fft` are not in the build log of either side. The run shows that the published API on the branch is as fast as 0.19.1 apart from the rows below. It does not close row 6 of the [closing work log](2027-01-01-one-route-stage2-closing.md#needs-evo2).
- **LU, `det`, `slogdet` and the batched triangular solve are slower because the compiler produces different machine code from the same `tlinalg` source.** It is not a pin, a copy or another route. `main` has the same slowdown.
- **The repair belongs in `tlinalg`.** It is written and tested, and is attached as a [patch](2027-01-02-one-route-t14-slower-rows/tlinalg-factor-fill.patch) against `tlinalg-rs` at `69ee0af`. Nothing in tenferro-rs changes until `tlinalg` is released with it.
- **For the Frobenius norm no cause in the code was found.** The samples of the two sides overlap on evo2, and the slowdown does not appear on evo.

## What was ruled out

- **Pins.** The committed lock files differ, but T14 resolved its own: both sides were built with colmat 0.37.2, tlinalg 0.17.2, strided 0.19.7, threadteam 0.7.6 and tcontract-exec 0.18.1. The only extra crate on the branch side is `tenferro-core`. The git pin of strided on this branch was therefore not part of the run.
- **A copy, or another route.** `lu` still goes straight to `tlinalg::lu::lu_into`, and `det` and `slogdet` read the same factors. `crates/tenferro-linalg/src` at `e28b504c` is identical to `main`; its changes since 0.19.1 came from `main` (#3478, #3484, #3491).

## Cause of each group

| Group | T14, change | Cause |
| --- | --- | --- |
| `lu`, `det`, `slogdet`, 1024 | +8.6 to +10.8 % at 4 and 8 threads, samples separated | After the parallel factorisation, one thread writes P, L and U element by element. In 0.19.1 the compiler made vector code of these loops; on the branch `lu_item::<f64>` has no packed store and reloads the output position for every element (1,048 bytes of code instead of 1,646). The loss is a constant 0.5 to 0.6 ms at both thread counts, as expected of serial work |
| `batched_triangular_solve`, 1024x2x2 (and 8x8) | +7.7 % (+3.4 to +3.7 %), samples separated | Same kind of change: the function that fills the right-hand side is inlined in 0.19.1 and called once per item on the branch |
| `norm_fro`, 2048x2048 | +10.1 % at 4 and 8 threads, samples overlap | None found. The inner kernels have the same machine code on both sides. At 4 threads the samples are 0.149 to 0.171 ms and 0.141 to 0.187 ms, and the frozen reference (0.166 ms) equals the branch. The input is exactly 32 MiB, so the placement of its pages in the last-level cache may decide the row; that is a guess, not checked |

`tlinalg` is generic, so its kernels are compiled inside `tenferro-linalg`. Any change to that crate can move the optimiser's decisions. The patch removes the dependence: it writes the factors by whole columns from 8 rows up, keeps the element loop below that, and forces the one inlining.

Not investigated: `eigh` 1024 and `conj_dot` of length 100. `cholesky` 1536 was 1 to 9 % slower on evo without the patch and level with it in the last two builds, but an earlier build of the patch did not help it. Its kernel is not touched, so treat that row as unexplained.

## Effect of the patch

Medians of five alternating launches on evo, relative to 0.19.1. evo is shared and had boost on, so **this is an indication, not a gate result**.

| Row | Branch, 4T | Patched, 4T | Branch, 8T | Patched, 8T |
| --- | --- | --- | --- | --- |
| `lu` 1024 | 1.025 | 0.896 | 1.077 | 0.834 |
| `det` 1024 | 1.024 | 0.905 | 1.061 | 0.834 |
| `slogdet` 1024 | 1.028 | 0.899 | 1.074 | 0.829 |
| `batched_triangular_solve` 1024x2x2 | 1.073 | 0.966 | 1.073 | 0.960 |
| `batched_triangular_solve` 1024x8x8 | 1.055 | 0.985 | 1.053 | 0.996 |
| `cholesky` 1536 | 1.014 | 0.985 | 1.027 | 0.987 |
| `norm_fro` 2048 | 1.003 | 0.996 | 0.996 | 0.978 |

- Batched LU at 4 threads (15 launches) is 0.66 to 0.82 for orders 32 to 128 and 0.93 to 1.01 for orders 2 to 8. Against the unpatched branch, 1024x2x2 is 6 % slower. Batched QR is 0.94 to 1.02, except 1024x2x2 at 1.04.
- An earlier form without the 8-row limit made batched LU of 1024x2x2 16 % slower, which is why the limit exists.
- The `tlinalg` tests pass with the patch (418 passed, 4 ignored), and formatting and clippy are clean. The tenferro tests were not run with it.

The [new route on its harness inputs](2027-01-02-one-route-t14-slower-rows/new-route-rows.rs), without the patch, on evo, in ms. The harness synthesizes its own inputs, so they are not identical to T14's. The row labels below are the script's CSV labels. These launches were not alternated with the 0.19.1 ones:

| Row | 0.19.1, 4T | New route, 4T | 0.19.1, 8T | New route, 8T |
| --- | --- | --- | --- | --- |
| `lu 1024x1024` | 5.31 | 4.98 | 6.09 | 6.04 |
| `det 1024x1024` | 5.31 | 3.64 | 6.17 | 3.66 |
| `slogdet 1024x1024` | 5.33 | 3.44 | 6.14 | 3.30 |
| `norm_fro 2048x2048` | 0.408 | 0.407 | 0.568 | 0.556 |
| `batched_triangular_solve 1024x2x2,rhs=1` | 0.0212 | 0.0216 | 0.0339 | 0.0332 |
| `cholesky 1536x1536` (other input values) | 7.15 | 7.18 | 6.38 | 6.44 |

## Rows to measure again on evo2

Protocol and scripts of the T14 run, with `rows.csv` reduced to these rows. Sides: 0.19.1, `e28b504c`, `e28b504c` with the patched `tlinalg`, and `main`.

| Suite | Rows, `f64` unless noted | Threads | Launches per side |
| --- | --- | --- | --- |
| `cpu/public_api` | `lu`, `det`, `slogdet` 1024x1024 | 4, 8 | 5 |
| `cpu/public_api` | `batched_triangular_solve` 1024x2x2 and 1024x8x8, rhs=1 | 4, 8 | 5 |
| `cpu/public_api` | `norm_fro` 2048x2048 | 4, 8 | 15, because the samples overlap |
| `cpu/public_api`, guards for the patch | `batched_lu` and `batched_qr` 1024x2x2, `batched_lu` 1x32x32 | 4, 8 | 15 |
| `cpu/public_api`, optional | `cholesky` 1536x1536 | 4, 8 | 15 |
| `cpu/cpu_ops`, optional | `eigh` 1024x1024 | 4 | 5 |
| `cpu/perf_issues`, optional | `conj_dot` len100, `f64` and `c64` | 1, 4, 8 | 5 |

## Proposal: what stands between `redesign/one-route` and `main`

The contract allows one merge, at the end of stage 7. Stage 1 is done and stage 2 is nearly done. Sizes are counts at `e28b504c` (`tenferro-sci-rs` at `50d51c0`); lines are Rust lines with tests.

### To finish stage 2

| # | Item | Size |
| --- | --- | --- |
| 1 | Release `tlinalg` with the patch, then update the version here and on `main` | 6 files in tlinalg, +137/-76; one version bump in each branch |
| 2 | Core and linalg rows on the new route (row 6) | A harness for the new route, then one evo2 run. Today no frozen row can call it |
| 3 | `matmul` 2x2, 101 ns against a limit of 60 (row 5) | tcontract-rs#301 is open and not in 0.24.0; then a change of one call here |
| 4 | Remove the git pin of strided (row 12), which must not reach `main` | Possible now: strided 0.19.7 contains strided-rs#655, and `main` already uses 0.19.7. `Cargo.toml` and lock files; not built here |
| 5 | Overhead of reductions, softmax, norms and the ops of T5 and T8 (row 5) | The harnesses for reductions, softmax, norm rows, `Reshape` and `Slice` are now in `crates/tenferro-ops/examples`; their evo2 numbers after #3539 are not recorded in the repository. The random ops of T8 have none |
| 6 | Rows 13 to 16: factor LU once and solve many times, five allocations above four outputs, workspace of packed contractions, `Workspace::byte_scratch_at_least` | Four small items. Only the last is a condition for publishing; 13 to 15 have no owning stage |
| 7 | Open PRs #3530 and #3541 into the branch | 996 and 517 changed lines |

### Stages 3 to 7

| Stage | What is left | Size |
| --- | --- | --- |
| 3, AD (#3519) | O2 to O12. `tenferro-route-ad` is an empty crate | 11 PRs; 868 old AD tests in 107 files to map, 9,653 oracle records, 1,579 tracked rows, 26 kinds of linalg rule. The old `tenferro-ad` has 79,000 lines |
| 4, programs | Tracing, prepare and run, `Map` fusion, sub-programs, callee AD (#3345, #3456), constant fusion (#3384), several engines, checkpoint | No child issue yet. The old `tenferro-runtime` has 109,000 lines |
| 5, GPU | Core and linalg on CUDA, then ROCm and Metal to their present level | No child issue yet. Only the FFT of stage 1 has run on a device. The old `tenferro-gpu` has 66,000 lines |
| 6, families and bindings | fft, einsum, nn, special, krylov, tropical and tsci in tenferro-sci-rs; hdf5, mpi, C API, xla and `ext/sparse` here | No child issue and no matching branch in tenferro-sci-rs yet. 90,000 lines in the six tenferro families there, 230,000 in the four tsci crates |
| 7, delete and merge | Remove the old crates, migration guide, specs, the full comparison of section 14 on both repositories | No child issue yet. Includes the benchmark against the `main` of that day at every thread count |

### Keeping up with `main`

The branch is 134 commits ahead and 22 behind. A trial merge conflicts in four files: `Cargo.toml`, two lock files and `docs/guides/parallelism-and-caching.md`. Merging `main` in at the start of each stage keeps this small.

### Proposed order

1. Now, at the same time: items 1, 2, 4 and 7, and O2 of stage 3.
2. Merge `main` into the branch after item 4, which removes part of the `Cargo.toml` conflict.
3. Open the child issues of stages 4 to 6 while stage 3 runs. Stages 5 and 6 have the largest old code and no inventory yet.

### Questions for the owner

- Row 6: run the new route now (item 2), or move the family to the comparison of stage 7? Running it now is recommended, because a slow op is cheaper to repair before rules and programs are built on it.
- Should stages 4 and 5 run at the same time after stage 3? The contract starts each stage when the previous one has merged.
- Is `main` to get the `tlinalg` repair as soon as it is released? It has the same slowdown.

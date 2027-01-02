# One route, stage 2: closing gate run and deferred rows (T12)

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453), sections 13 and 14. State: `redesign/one-route` at `0edec2ca`, with the closing evo2 run (jobs 10712/10713) and the doc-link fix at `2191d852` in this PR. No production code changes here.

## Conclusions

- The correctness gates pass on the development host; the one `cargo doc` link at `0edec2ca` is repaired at `2191d852` in this PR (row 9).
- All 86 core names of the frozen inventory have an op on the new route, and the five random ops too. All 23 linalg names have one: T13 added `eig`, `eigvals` and `slogdet` after the closing run ([T13, PR #3524](2027-01-01-one-route-stage2-eig-slogdet.md)).
- On evo2 the closing run at `0edec2ca` (jobs 10712/10713, boost off, ten launches each, all valid, ns above the bare call, `0edec2ca` against `1b426e72`) read: FFT n = 4 52 (52), Cholesky n = 2 62 with range 45 to 75 (69), SVD n = 2 222 (244). The FFT at n = 4 (52 ns; 52 ns at `1b426e72`) is within the 60 ns limit; the Cholesky at n = 2 (62 ns, range 45 to 75; 69 ns at `1b426e72`) is above the 60 ns limit at this run but is accepted by the owner as within the spread of the measurement (45 to 75, limit 60) (row 2); the SVD at n = 2 (222 ns; 244 ns at `1b426e72`) is the maintainer-approved exception under section 14.4 of #3453 (200 ns stays the rule for other operations with three outputs). 222 ns is the reference for the SVD (it replaces the 232 ns at `1b426e72`), and the closing evo2 run at `0edec2ca` is the reference for later stages (not slower beyond noise).
- The SVD at n = 2 over the 200 ns goal is DECIDED: accepted as a maintainer-approved exception under section 14.4 of #3453 with the measured number (232 ns at `1b426e72`; now 222 ns in the closing run); the 200 ns stay the rule for other operations with three outputs; no more work for the missing ns. `Det` is accepted without a condition: the det n = 256/512 cells were dropped, sizes above 64 were not compared with main, and the rough probe of #3512 saw 4 to 13 % for the exact product at n = 512.
- **The T12 overhead repair, PR #3523, is merged into `redesign/one-route` (merge commit `b1d778f6a`; branch head `1ea475cd`; evo2 rows 10826/10827).** `neg` passes the 60 ns limit at n = 4 (185 -> 9 ns); n = 64 (200 -> 8 ns) and n = 1024 (555 -> 87 ns) are report-only rows (no gate limit) and are reported as improved, with long arrays as fast as the plain loop or faster. `matmul` 2 x 2 is 387 -> 101 ns and does not pass the 60 ns limit yet: it is the ONE OPEN ROW of T12 (the M3 part, which needs the uninitialised output of tcontract-rs#301 in 0.24.1). `(400x12)(12x4)` at 1 thread is f64 659 -> 339 ns and c64 595 -> 278 ns; no row is slower. The frozen benchmark rows remain open (row 6): the owner decided (2027-01-02 18:45) that the new route runs now, and the row stays open until those rows exist.
- The owner decided the open rows as recorded below; the rows still open are in the deferred list.

## Gates at `0edec2ca`

Host: evo, rustc 1.99.0. Miri uses the nightly of the CI job.

| Gate | Result |
| --- | --- |
| Tests of `tenferro-core`, `tenferro-cpu`, `tenferro-one-route-fft`, `tenferro-one-route-linalg`, `tenferro-ops`, with doctests | 1464 passed, 0 failed, 4 ignored |
| Tests of `tenferro-linalg` against `tlinalg` 0.17.2 from the registry | 733 passed, 0 failed, 1 ignored |
| `check-pr-fast.sh` over the difference to `main` (`39797dbbe`): formatting, doc snippets, self-test of the API registry check, engine entries, twin paths, hidden `pub`, single versions, clippy of the workspace, of the CUDA and ROCm features and of `ext/sparse` | pass |
| One-route inventory, ISA rules, docs of public errors | pass |
| CUDA code and tests of `tenferro-gpu` and `tenferro-one-route-fft`: check and clippy, without a device | pass |
| Miri: `tenferro-core`; `one_route` of `tenferro-cpu` | 407 passed; 10 passed |
| Repository rules, deterministic part | pass; warns that the three unpublished crates are missing from the first dependency diagram (known: they are in the second) |
| `cargo doc` with `-D warnings` for the five packages and `tenferro-linalg` | **repaired in this PR**: one link at `0edec2ca` (`Execution::with_exec` at `crates/tenferro-core/src/engine.rs:412`, repaired at `2191d852`; row 9) |
| API registry conformance on the compiled public surface (`api-snapshot.sh`) | pass |

There is no instruction-count gate on this branch. Not run: coverage, the docs site, anything on a GPU.

The one `cargo doc` link (`Execution::with_exec` at `crates/tenferro-core/src/engine.rs:412`) is repaired at `2191d852` in this PR.

## Overhead

ns above the bare call of the provider, measured on evo2 by the benchmark lead ([report on #3500](https://github.com/tensor4all/tenferro-rs/pull/3500)).

| Row | `437bf944` | `1b426e72` | Limit | State |
| --- | --- | --- | --- | --- |
| FFT, n = 4 | 51 | 57 and 58 | 60 | met, with 2 ns to spare |
| Cholesky, n = 2 | 96 | 51 (median of ten launches) | 60 | met in the median |
| SVD, n = 2 | 256 | 232 (median of ten launches) | 200 | **not met**; accepted exception (row 3) |

- The FFT calls nothing that changed between the two commits. The 6 ns are attributed to the placement of the code, so one binary cannot decide this row: it needs several links or launches.
- From `1b426e72` to `0edec2ca` neither `tenferro-core` nor the FFT crate changed. For Cholesky and the SVD, the code around the kernels (`kernel.rs`, the shape rule of `Cholesky`) and the version of `tlinalg` did, so their rows were measured again in the closing run below.

The closing evo2 run, jobs 10712/10713 (evo2, boost off, ten launches each, all valid, ns above the bare call, `0edec2ca` against `1b426e72`):

| Row | `0edec2ca` | `1b426e72` | Limit | State |
| --- | --- | --- | --- | --- |
| FFT, n = 4 | 52 | 52 | 60 | met |
| Cholesky, n = 2 | 62 (range 45 to 75) | 69 | 60 | **not met** at this run (above the 60 ns limit); accepted by the owner as within the spread of the measurement (45 to 75, limit 60) (row 2) |
| SVD, n = 2 | 222 | 244 | 200 | not met; accepted exception under section 14.4 of #3453 (row 3) |

The FFT at n = 4 (52 ns; 52 ns at `1b426e72`) is within the 60 ns limit; the Cholesky at n = 2 (62 ns, range 45 to 75; 69 ns at `1b426e72`) is above the 60 ns limit at this run but is accepted by the owner as within the spread of the measurement (45 to 75, limit 60) (row 2); the SVD at n = 2 (222 ns; 244 ns at `1b426e72`) is the maintainer-approved exception under section 14.4 of #3453 (200 ns stays the rule for other operations with three outputs). 222 ns at `0edec2ca` is the reference for the SVD (it replaces the 232 ns at `1b426e72`), and the closing evo2 run at `0edec2ca` is the reference for later stages (not slower beyond noise). The paired run read 244 ns at `1b426e72`; the earlier single-commit row above recorded 232 ns there.

### Rows added to the end-of-stage-2 frozen list (T14)

The owner's comment on #3453 of 2027-01-01 adds three row families to the gate
harnesses and to the frozen rows at the end of stage 2. They are reported only;
the harness rows and their baselines are in the [T14 row list](2027-01-01-one-route-stage2-t14-frozen-rows.md).

| Row | Shapes and dtypes | Threads | Bare baseline | Limit |
| --- | --- | --- | --- | --- |
| `Eigh` | n = 10, 20, 40, 60, `f64` and `c64` | 1, 2, 4 | `tlinalg::eigh::eigh_into` with a kept workspace and a reserved `threadteam::Team` (`Exec::from_token`); at 2 and 4 threads both the kept-team-over-loop and new-token-per-call modes | — |
| `MatMul` | `(400x12)(12x4)`, `f64` and `c64`, with 1, 8 and 64 shapes in turn (the plan cache) | 1, 2, 4 | colmat `matmul_with_conj_uninit`; at 2 and 4 threads both the kept-team-over-loop and new-token-per-call modes | — |
| `DotGeneral` `A^H B` with a conjugated input | A 400x12, B 400x4 and A 400x60, B 400x60, `c64` | 1, 2, 4 | colmat `matmul_with_conj_uninit` with `Conj::Yes` on `A`; at 2 and 4 threads both the kept-team-over-loop and new-token-per-call modes | — |

At 2 and 4 threads the three families report both baseline modes, labelled
`baseline=team-kept` and `baseline=token-per-call`; at 1 thread they report
`baseline=seq`. Each bare token is dropped before the route arm runs, the worker
pools of both arms are dedicated and built once per thread count, and both
harnesses assert that the route engine has the labelled thread count, and
their pools use a short spin budget (1024 polls) so an idle arm parks before
the other arm's block on the same cores.

For orientation, the same harnesses on the development host at `0edec2ca`: one build, 40 launches in turns on one small core. The host is shared and had boost on, so this is no gate result ([samples](2027-01-01-one-route-stage2-closing-overhead-raw.txt)).

| Row | Median, ns | Range, ns | Launches with an invalid control, left out | Limit |
| --- | --- | --- | --- | --- |
| FFT, n = 4 | 47 | 45 to 51 | 0 | 60 |
| Cholesky, n = 2 | 47 | -565 to 82 | 2 (launches 1 and 3, invalid controls, 45.7 and 49.6 ns) | 60 |
| SVD, n = 2 | 198 | 172 to 214 | 8 | 200 |
| `neg`, n = 4 | **166** | 156 to 198 | 0 | 60 |
| `matmul`, 2 x 2 | **339** | 331 to 360 | 0 | 60 |

For Cholesky the median and range are over the 38 valid launches. The two launches left out (1 and 3, invalid controls 714.9 and 680.4 ns) read 45.7 and 49.6 ns. Valid launches read e.g. 50.7 ns (launch 2), -565.4 ns (launch 4), 49.6 ns (launch 5), 34.4 ns (launch 6) and 81.7 ns (launch 19). The -565.4 ns launch is valid (control 0.8 ns) because its bare reference is the outlier, 849.7 ns against 211.7 to 239.9 ns in the other launches.

`neg` and `matmul` are far above the limit in every launch, with valid controls. Load does not explain that. The causes were not looked for here.

### T12 result: PR #3523 (evo2 rows 10826/10827)

PR #3523 is merged into `redesign/one-route` (merge commit `b1d778f6a`; branch head `1ea475cd`). The evo2 rows 10826/10827 (ns above the bare call):

| Row | Before | After | Limit | State |
| --- | --- | --- | --- | --- |
| `neg`, n = 4 | 185 | 9 | 60 | met |
| `neg`, n = 64 | 200 | 8 | — | reported |
| `neg`, n = 1024 | 555 | 87 | — | reported |
| `matmul`, 2 x 2 | 387 | 101 | 60 | **not met**; the ONE OPEN ROW of T12 (M3) |
| `matmul`, `(400x12)(12x4)`, f64, 1 thread | 659 | 339 | — | no row slower |
| `matmul`, `(400x12)(12x4)`, c64, 1 thread | 595 | 278 | — | no row slower |

The `neg` n = 4 row passes the 60 ns limit; `neg` at n = 64 (200 -> 8 ns) and n = 1024 (555 -> 87 ns) are report-only rows (no gate limit) and are reported as improved; long arrays are as fast as the plain loop or faster. `matmul` 2 x 2 does not pass the 60 ns limit yet and is the ONE OPEN ROW of T12: it is the M3 part, which needs the uninitialised output of tcontract-rs#301 in 0.24.1. `(400x12)(12x4)` at 1 thread is f64 659 -> 339 ns and c64 595 -> 278 ns; no row is slower.

## Deferred rows

### Needs evo2

| # | Row | What is known | Needed |
| --- | --- | --- | --- |
| 5 | Overhead of the ops of T4 to T8 | PR #3523 (evo2 rows 10826/10827): `neg` passes the 60 ns limit at n = 4 (185 -> 9 ns), and the report-only rows improved at n = 64 (200 -> 8 ns) and n = 1024 (555 -> 87 ns); `matmul` 2 x 2 is 387 -> 101 ns and does not pass the limit yet; `(400x12)(12x4)` at 1 thread f64 659 -> 339 ns, c64 595 -> 278 ns; no row slower. Older probes under load: `reduce_sum` 100, `softmax` 79, `layer_norm` 97 | `matmul` 2 x 2 is the ONE OPEN ROW of T12 (the M3 part, which needs the uninitialised output of tcontract-rs#301 in 0.24.1). The harnesses for reductions, softmax, norm rows, `Reshape` and `Slice` are in `crates/tenferro-ops/examples`; their evo2 numbers after #3539 are not recorded. Only the random ops of T8 have no harness |
| 6 | Core and linalg rows of the frozen benchmark, which the [ledger](../design/one-route-stage2/README.md#deferred-rows-and-the-stage-that-closes-them) closes in stage 2 | No row was run on the new route, with any number of threads. The T14 comparison of 2027-01-02 ran all 412 rows on the published API of this branch, not on the new route: 12 rows are more than 5 % slower than 0.19.1 ([causes and repair](2027-01-02-one-route-t14-slower-rows.md)) | Owner decided (2027-01-02 18:45): run the new route now (not stage 7); the row stays open until those rows exist |

### Decided or repaired in this step

| # | Row | Outcome |
| --- | --- | --- |
| 1 | FFT, n = 4; goal 60 ns | Closed by the closing evo2 run at `0edec2ca`: 52 ns (52 at `1b426e72`), within the 60 ns limit |
| 2 | Cholesky, n = 2; goal 60 ns | DECIDED — the closing evo2 run at `0edec2ca` measured 62 ns (range 45 to 75; 69 ns at `1b426e72`) against the 60 ns limit; accepted by the owner (2027-01-01) as within the spread of the measurement (45 to 75, limit 60); no more work |
| 3 | SVD, n = 2; goal 200 ns | DECIDED — accepted as a maintainer-approved exception under section 14.4 of #3453 with the measured number (232 ns at `1b426e72`; now 222 ns in the closing run); the 200 ns stay the rule for other operations with three outputs; no more work for the missing ns |
| 4 | `Det` of order 2 | DECIDED — accepted without a condition. The det n = 256/512 cells were dropped; sizes above 64 were not compared with main; the rough probe of #3512 saw 4 to 13 % for the exact product at n = 512. Earlier probe under load: exact products raised it from 133 to 184 ns (`f64`, +39 %; `Complex64`, +12 %) |
| 7 | Orders of `Norm` | DECIDED — the owner agreed: an order `p` is refused only if `p` or `1 / p` is zero or not finite in the real dtype; every other order is computed as before. Recorded on the stage-7 migration-guide difference list; no open point on norms |
| 8 | `eig`, `eigvals`, `slogdet` | CLOSED by T13, PR #3524 ([work log](2027-01-01-one-route-stage2-eig-slogdet.md)) |
| 9 | Broken link `Execution::with_exec` at `crates/tenferro-core/src/engine.rs:412` | REPAIRED in this PR by the doc-link fix at `2191d852`; removed from the open rows |
| 11 | Values kept from the published route | DECIDED (owner, 2027-01-01): both stay as the published route has them in stage 2 — `NaN` in a zero component of a complex determinant that overflows, and Frobenius and p-norms without scaling; a change of the algorithm would be an issue of its own later (none opened now) ([T11](2027-01-01-one-route-stage2-derived-linalg.md#kept-as-they-are-for-the-owner-to-judge)) |

### Work left, with its condition

| # | Row | Closes |
| --- | --- | --- |
| 10 | Table of old tests for T4 to T9 | ADDED in this PR: the "Where the old tests went" tables are in the [T4](2026-12-31-one-route-stage2-t4-elementwise.md#where-the-old-tests-went), [T5](2026-12-31-one-route-stage2-t5-structural-indexing.md#where-the-old-tests-went), [T6](2026-12-31-one-route-stage2-t6-contractions.md#where-the-old-tests-went), [T7](2026-12-31-one-route-stage2-t7-reductions-softmax-norm.md#where-the-old-tests-went), [T8](2026-12-31-one-route-stage2-t8-random.md#where-the-old-tests-went) and [T9](2026-12-31-one-route-stage2-linalg.md#where-the-old-tests-went) work logs. Documentation work required by section 14, item 1 of #3453, not an owner decision: a counterpart or a reason for every old numerical test |
| 12 | Six `strided-*` crates are patched to commit `05e1942e` | Possible now: strided 0.19.7 contains strided-rs#655, and `main` already uses 0.19.7. Never into `main`. Until then the closing run is not one against registry versions |
| 13 | LU that is factored once and solved with several times | Open since T9, no owning step |
| 14 | Five allocations for each call of an op with more than four outputs | Open since T9, in the core |
| 15 | Packed contractions allocate their workspace in each call | Open since T6 |
| 16 | `Workspace::byte_scratch_at_least` is public | Before `tenferro-core` is published |

The rows of later stages are unchanged: derivatives (3), programs and fusion (4), GPU (5), FFT and einsum families (6). They are in the [ledger](../design/one-route-stage2/README.md#deferred-rows-and-the-stage-that-closes-them) and in the work logs of each step.

Closed since it was recorded: the git pin of `tlinalg`, and the gauge of the Householder state that lost a finite entry. Both came with 0.17.2 (#3514).

# One route, stage 2: closing gate run and deferred rows (T12)

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453), sections 13 and 14. State: `redesign/one-route` at `0edec2ca`. No production code changes here.

## Conclusions

- The correctness gates pass on the development host, except `cargo doc` with `-D warnings` (row 9 below).
- All 86 core names of the frozen inventory have an op on the new route, and the five random ops too. Of the 23 linalg names, 20 have one; `eig`, `eigvals` and `slogdet` do not.
- On evo2 the FFT and Cholesky are within their limits and the SVD is not. Those numbers are of `1b426e72`, not of `0edec2ca`.
- **`neg` and `matmul` are far above the limit of 60 ns on the development host: 166 and 339 ns.** No op of T4 to T8 was measured on evo2, and no row of the frozen benchmark was run on the new route. What evo2 measured for those steps was the FFT, as a check that the entry did not get slower.
- Whether stage 2 closes with these rows open is for the owner to decide.

## Gates at `0edec2ca`

Host: evo, rustc 1.99.0. Miri uses the nightly of the CI job.

| Gate | Result |
| --- | --- |
| Tests of `tenferro-core`, `tenferro-cpu`, `tenferro-one-route-fft`, `tenferro-one-route-linalg`, `tenferro-ops`, with doctests | 1464 passed, 0 failed, 4 ignored |
| Tests of `tenferro-linalg` against `tlinalg` 0.17.2 from the registry | 733 passed, 0 failed, 1 ignored |
| `check-pr-fast.sh` over the difference to `main` (`39797dbbe`): formatting, doc snippets, self-test of the API registry check, engine entries, twin paths, hidden `pub`, single versions, clippy of the workspace, of the CUDA and ROCm features and of `ext/sparse` | pass |
| One-route inventory, ISA rules, docs of public errors | pass |
| CUDA code and tests of `tenferro-gpu` and `tenferro-one-route-fft`: check and clippy, without a device | pass |
| Miri: `tenferro-core`; `one_route` of `tenferro-cpu` | 270 passed; 10 passed |
| Repository rules, deterministic part | pass; warns that the three unpublished crates are missing from the first dependency diagram (known: they are in the second) |
| `cargo doc` with `-D warnings` for the five packages and `tenferro-linalg` | **fails**, one link |
| API registry conformance on the compiled public surface (`api-snapshot.sh`) | pass |

There is no instruction-count gate on this branch. Not run: coverage, the docs site, anything on a GPU.

## Overhead

ns above the bare call of the provider, measured on evo2 by the benchmark lead ([report on #3500](https://github.com/tensor4all/tenferro-rs/pull/3500)).

| Row | `437bf944` | `1b426e72` | Limit | State |
| --- | --- | --- | --- | --- |
| FFT, n = 4 | 51 | 57 and 58 | 60 | met, with 2 ns to spare |
| Cholesky, n = 2 | 96 | 51 (median of ten launches) | 60 | met in the median |
| SVD, n = 2 | 256 | 232 (median of ten launches) | 200 | **not met** |

- The FFT calls nothing that changed between the two commits. The 6 ns are attributed to the placement of the code, so one binary cannot decide this row: it needs several links or launches.
- From `1b426e72` to `0edec2ca` neither `tenferro-core` nor the FFT crate changed. For Cholesky and the SVD, the code around the kernels (`kernel.rs`, the shape rule of `Cholesky`) and the version of `tlinalg` did, so their rows have to be measured again.

For orientation, the same harnesses on the development host at `0edec2ca`: one build, 40 launches in turns on one small core. The host is shared and had boost on, so this is no gate result ([samples](2027-01-01-one-route-stage2-closing-overhead-raw.txt)).

| Row | Median, ns | Range, ns | Launches with an invalid control, left out | Limit |
| --- | --- | --- | --- | --- |
| FFT, n = 4 | 47 | 45 to 51 | 0 | 60 |
| Cholesky, n = 2 | 47 | -565 to 82 | 2 | 60 |
| SVD, n = 2 | 198 | 172 to 214 | 8 | 200 |
| `neg`, n = 4 | **166** | 156 to 198 | 0 | 60 |
| `matmul`, 2 x 2 | **339** | 331 to 360 | 0 | 60 |

`neg` and `matmul` are far above the limit in every launch, with valid controls. Load does not explain that. The causes were not looked for here.

## Deferred rows

### Needs evo2

| # | Row | What is known | Needed |
| --- | --- | --- | --- |
| 1 | FFT, n = 4; goal 60 ns | 57 and 58 ns at `1b426e72` | `0edec2ca`, several links or launches |
| 2 | Cholesky, n = 2; goal 60 ns | 51 ns at `1b426e72` | `0edec2ca`, ten launches |
| 3 | SVD, n = 2; goal 200 ns | 232 ns at `1b426e72`. An op that calls the provider directly had 184 ns on the development host | `0edec2ca`, ten launches, with the check of the 97 ns that the lead attributes to the provider |
| 4 | `Det` of order 2 | Exact products raised it from 133 to 184 ns (`f64`, +39 %; `Complex64` +12 %), in a rough probe under load | Before and after on evo2, then a decision whether the cost is accepted |
| 5 | Overhead of the ops of T4 to T8 | Never measured on evo2. On the development host `neg` has 166 ns and `matmul` 339 ns (above). Older probes under load: `reduce_sum` 100, `softmax` 79, `layer_norm` 97 | The two harnesses of `tenferro-ops` on evo2, then a repair or a decision on the limit. The reductions, softmax and norms have no harness in the repository, nor do the ops of T5 and T8 |
| 6 | Core and linalg rows of the frozen benchmark, which the [ledger](../design/one-route-stage2/README.md#deferred-rows-and-the-stage-that-closes-them) closes in stage 2 | No row was run on the new route, with any number of threads | Either the run, or the owner's agreement to move the family to the full comparison of stage 7 |

### Needs a decision of the owner

| # | Row | State |
| --- | --- | --- |
| 7 | Orders of `Norm` | The new route refuses an order `p` if `p` or `1 / p` is zero or not finite in the real dtype; the published route computes with it. The narrower contract is not agreed yet |
| 8 | `eig`, `eigvals`, `slogdet` | No op and no owning step. They belong to the 23 linalg ops of stage 2, so they need a step here or a later stage |
| 9 | Broken link `Execution::with_exec` at `crates/tenferro-core/src/engine.rs:412` | There since #3497. The method is `tenferro_cpu::one_route::CpuExt::with_exec`, which the core cannot link to. A one-line change of a comment, not made here because this step changes no production file |
| 10 | Table of old tests for T4 to T9 | Section 14, item 1 asks for a counterpart or a reason for every old numerical test. T10 and T11 have such tables; T4 to T9 describe their coverage in prose only |
| 11 | Values kept from the published route | `NaN` in a zero component of a complex determinant that overflows; Frobenius and p-norms without scaling ([T11](2027-01-01-one-route-stage2-derived-linalg.md#kept-as-they-are-for-the-owner-to-judge)) |

### Work left, with its condition

| # | Row | Closes |
| --- | --- | --- |
| 12 | Six `strided-*` crates are patched to commit `05e1942e` | When a strided release has strided-rs#655; 0.19.6 is the newest and does not. Never into `main`. Until then the closing run is not one against registry versions |
| 13 | LU that is factored once and solved with several times | Open since T9, no owning step |
| 14 | Five allocations for each call of an op with more than four outputs | Open since T9, in the core |
| 15 | Packed contractions allocate their workspace in each call | Open since T6 |
| 16 | `Workspace::byte_scratch_at_least` is public | Before `tenferro-core` is published |

The rows of later stages are unchanged: derivatives (3), programs and fusion (4), GPU (5), FFT and einsum families (6). They are in the [ledger](../design/one-route-stage2/README.md#deferred-rows-and-the-stage-that-closes-them) and in the work logs of each step.

Closed since it was recorded: the git pin of `tlinalg`, and the gauge of the Householder state that lost a finite entry. Both came with 0.17.2 (#3514).

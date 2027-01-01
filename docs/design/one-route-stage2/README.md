# One-route stage 2: frozen inventories and baseline

This directory freezes the reference inventories required by
[#3453](https://github.com/tensor4all/tenferro-rs/issues/3453) section 13 for
stage 2 (CPU breadth), and records the section 14 speed baseline. The contract
is #3453; the stage gates are in #3454. The inventories are checked in CI by
`scripts/check-one-route-inventory.py`.

## Base commits and stage-2 line

- `tenferro-rs`: `99666418ed3522d8b4369101ccf3826fdb006a39` (`99666418e`)
- `tenferro-sci-rs`: `87032c786a7ef05f03e3ffacdb7f90518b463217` (`87032c7`)
- Stage 2 line of #3453 section 13: **CPU breadth.** All core ops, linalg and
  the CPU thread pool. Apply the untracked gates in section 14 to the migrated
  CPU rows, including the stage 1 FFT. Inventory deferred rows and their owning
  stages.
- Stage 2 scope recorded here: **86 core ops**, **23 linalg ops**, and the CPU
  thread pool. The op names come from the frozen capability inventory
  (`capabilities.json`); the counts match the section 13 stage line.

## Frozen inventories

| File | Contents |
| --- | --- |
| `tests.json` | Every `#[test]` annotation at the base commits: 4,786 tests in 588 files of `tenferro-rs` at `99666418e`, and 2,485 tests in 353 files of `tenferro-sci-rs` at `87032c7`. The `tenferro-rs` part is regenerated from the base commit in CI. |
| `capabilities.json` | The `api_ops!` registries at `99666418e` (core 86, linalg 23, eager AD 21) with their surfaces, suffixes and destination-policy rows; the CUDA capability table rendered in the guide; and SHA-256 digests of the CPU/CUDA capability descriptors and capability/spec pages at the base commit. |
| `benchmarks.json` | The CPU benchmark inventory and measured baseline at `99666418e` on the maintained `evo2-zen5-16c` profile (tenferro-benchmark `67ff54bf`): 5,304 tenferro rows with frozen medians/IQRs, all thread counts, reference-backend row counts, and the fused-program rows. |
| `stage2.json` | Machine-readable stage-2 scope, base commits, counterpart table, deferred-row ledger and SHA-256 digests of the frozen files. |

### Counterpart table for the four stage-2 rows

These are the four stage-2 items approved by the maintainer on 2026-12-30 in
#3453 ("What moves to lower crates together with the redesign"). The
counterpart table records where the tensor-free part moves; it is not a change
to sections 1 to 14.

| Stage | Part | Counterpart owner | Old location | Status |
| --- | --- | --- | --- | --- |
| 2 | gauges of SVD, eigh and rank-revealing QR; normalization of eigenvectors | `tlinalg` | `crates/tenferro-linalg/src/options/gauge.rs`, `crates/tenferro-linalg/src/options/gauge/svd.rs`, `crates/tenferro-linalg/src/rank_revealing_qr.rs` | Frozen; stage 2 counterpart |
| 2 | state of the compact Householder QR (factor, append, apply Q). `tlinalg` says today that it stays in the host; that decision is to be changed then | `tlinalg` | `crates/tenferro-linalg/src/householder.rs`, `crates/tenferro-linalg/src/cpu/linalg/faer_linalg.rs` | Frozen; stage 2 counterpart |
| 2 | checked conversion between dtypes | `strided-kernel` | `crates/tenferro-tensor/src/validate/mod.rs`, `crates/tenferro-tensor/src/backend.rs` | Frozen; stage 2 counterpart |
| 2 | `alpha * op + beta * out` over strided layouts that does not read `out` for beta = 0 (K4) | `strided-basic` | `crates/tenferro-core/src/combine.rs`, `crates/tenferro-tensor/src/dest.rs` | Frozen; stage 2 counterpart |

## Speed baseline (section 14)

Section 14 sets the baseline at the head of `main` on the final merge day, or
`99666418e` where that is faster. At the start of stage 2 the frozen reference
baseline is `99666418e`. The maintained `evo2-zen5-16c` campaign already has a
complete CPU run at that commit (tenferro-benchmark `67ff54bf`, Slurm jobs
8676-8685 and 9566 on EVO-X2, 16 physical CPUs, SMT off, boost off, performance
governor, 3.0 GHz cap). The rows below are those measured rows; the full frozen
rows and medians are in `benchmarks.json`.

| Suite | Tenferro rows | Thread counts |
| --- | ---: | --- |
| `cpu/cpu_ops` | 1794 | 1, 4, 8 |
| `cpu/einsum` | 288 | 1, 4, 8 |
| `cpu/fft` | 80 | 1, 4 |
| `cpu/latency` | 8 | 1, 8 |
| `cpu/linalg_jvp_vjp` | 480 | 1, 4, 8 |
| `cpu/overhead_smoke` | 12 | 1 |
| `cpu/perf_issues` | 677 | 1, 4, 8 |
| `cpu/public_api` | 1650 | 4, 8 |
| `cpu/session_matrix` | 99 | 1, 4, 8 |
| `cpu/small_work` | 216 | 1, 4, 8 |
| **Total** | **5304** | |

The baseline has 10,339 rows in total including the reference backends. The
fused-program rows in the baseline are `tanh_chain_f32_compiled-prepared_k10_1024x64`,
`tanh_chain_f32_compiled-prepared_k100_1024x64` and
`tanh_chain_f32_compiled-prepared_k200_1024x64` (each at 1, 4 and 8 threads in
`cpu/perf_issues`); `layer_norm_f32_pytorch-fused_*` and
`rms_norm_f32_pytorch-fused_*` are reference arms.

### Deferred rows and the stage that closes them

At T1 the branch has no migrated new-route CPU benchmark rows other than the
stage-1 FFT, so no candidate row is yet measured slower than this baseline.
The families whose counterpart arrives in a later stage are recorded here with
the stage that closes them; any row measured slower once stage 2 implements it
is added to this ledger with the same rule.

| Row family | Closing stage | Reason |
| --- | --- | --- |
| Core and linalg CPU rows in `cpu/cpu_ops`, `cpu/linalg_jvp_vjp`, `cpu/public_api`, `cpu/small_work`, `cpu/session_matrix`, `cpu/overhead_smoke`, `cpu/perf_issues` | 2 | Stage 2 migrates CPU breadth (86 core ops, 23 linalg ops, thread pool) |
| Tracked / AD rows (`grad_sum_*`, `cpu/linalg_jvp_vjp`, eager-tracked rows) | 3 | AD port |
| Fused programs (`tanh_chain_f32_compiled-prepared_*`) | 4 | P5 `Map` fusion and programs |
| `cpu/fft` and `cpu/einsum` family rows | 6 | Family crates in `tenferro-sci-rs` |
| GPU rows (not in the CPU baseline) | 5 | GPU breadth |

What was still open at the end of stage 2 is in the [closing work log](../../worklogs/2027-01-01-one-route-stage2-closing.md#deferred-rows). The paired-harness rows frozen at the end of stage 2, including the `Eigh`, `MatMul` and conjugated `DotGeneral` families added on #3453, are in the [T14 row list](../../worklogs/2027-01-01-one-route-stage2-t14-frozen-rows.md).

### Intervening main changes since the base commit

Main commits after `99666418e` and up to the sync merge (`9dea992b5`) were
checked at the merge. None adds a new-route benchmark row. Their old-crate
tests, functions and benchmark-adjacent behavior stay with the old crates and
close in the owning stage:

| Main change | Closing stage | Reason |
| --- | --- | --- |
| AD: extension sub-program differentiation (#3456) | 4 | callee AD and sub-programs |
| AD: sequential `Div` denominator derivatives (#3455), wide QR and rectangular LU AD with `Slice`/`Pad`/`Concatenate` (#3440), symbolic structural VJPs (#3464, #3465), per-op `residual_mask_for_op` (#3467), bounded VJP runtime shapes (#3469), SVD and eigh AD speedups (#3478) | 3 | AD port; old `tenferro-ad` and linalg AD rules and their tests |
| AD: eager inline storage and allocation tests (#3452, #3451) | 3 | AD port; old eager inline-storage functions and allocation tests (`crates/tenferro-ad/src/eager.rs`, `crates/tenferro-ad/src/eager/tests.rs`, `crates/tenferro-ad/tests/eager_percall_allocs.rs`) |
| CPU: positive-diagonal QR through `tlinalg::qr::qr_positive_into` (#3491), safe erased strided descriptor constructors (#3492) | 2 | stage 2 CPU breadth (linalg CPU rows and `tenferro-cpu` descriptors) |
| GPU: cuTENSOR plan tracking (#3457, #3472), unused cuBLAS GEMM wrapper deletion (#3485), zero-column LU permutation (#3484), Forge doctest pin (#3490) | 5 | GPU breadth; the CPU baseline has no GPU rows |
| Proof: compact column-major stride contract (#3489) and exact reachable bounds with Creusot/Kani byte-range trial (#3496) | 1 | no port: stage 1 owns the new-route coverage (`tenferro-core` `Layout::compact`/`Layout::new`/`span` and `crates/tenferro-core/tests/layout.rs`); the old-crate proof modules and Rust tests (`strides_tests.rs`, `reachable_tests.rs`) are not ported and stay as reference tests until the old crates retire in stage 7 |

The frozen `tests.json`, `capabilities.json` and `benchmarks.json` remain at
`99666418e` as `scripts/check-one-route-inventory.py` requires: `tests.json` is
regenerated from the base commit, the capability op names are checked against
the generated ops page, and the benchmark baseline is frozen there. `#3452`
(`23b468cf`) is the merge base with `redesign/one-route` and still after the
frozen base, so its tests are listed above rather than in `tests.json`. The release and dependency commits
(#3470, #3487), the docs commit (#3460) and the CI-only commits (#3483, #3494:
workflows and Python tests under `scripts/ci/tests`) add no deferred row: none
adds an old-crate Rust test, function or benchmark row.

The follow-up sync also reviewed #3501 (`d9ef9a7b7`) and #3502 (`08519cf6b`).
#3501 documents the manual ROCm release check when no runner is registered;
#3502 adds ROCm Slurm jobs and updates the recorder, CI tests, and documentation.
Neither changes old-crate Rust behavior or adds a product benchmark row, so
neither needs a deferred row or a change to the frozen inventories.

## CI coverage

`scripts/one-route-ci-packages.py` lists the packages the `host` job of
`.github/workflows/ci-one-route.yml` tests. It always covers `tenferro-core`,
`tenferro-one-route-fft` and `tenferro-cpu`, and automatically adds every new
crate under `crates/` relative to the base commit (for example `tenferro-ops`
when it lands) as well as any `tenferro-one-route*` crate. `scripts/check-one-route-inventory.py`
runs in that job and checks the frozen files against their digests, the base
commit inventories, the stage-2 scope, the counterpart table and the host-job
package coverage.

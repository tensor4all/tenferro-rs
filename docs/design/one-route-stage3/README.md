# One-route stage 3: frozen inventories

This directory freezes the reference inventories required by
[#3453](https://github.com/tensor4all/tenferro-rs/issues/3453) section 13 at the
start of stage 3 (AD on the new core), as scoped by the stage 3 child issue
[#3519](https://github.com/tensor4all/tenferro-rs/issues/3519). The contract is
#3453; the stage gates are in #3454. The inventories are checked in CI by
`scripts/check-one-route-inventory.py`.

## Base commits and stage-3 line

- `redesign/one-route` at the start of O1:
  `0edec2cab3abc6dd0b389f2231221c32a8b64c69` (`0edec2cab`)
- `main` at the start of O1: `39797dbbe1e7f9bee944c6672a69f06e577c036b`
  (`39797dbbe`)
- Last `main` commit touching the old `tenferro-ad` crate:
  `c86b7f13d505f183db97e896f4cf1eb9f6f41641` (`c86b7f13d`)
- Last `main` commit touching `crates/tenferro-linalg/src/ad`:
  `ec5bba99d9d6d0fc5ecb98dfe62b1576753c28dd` (`ec5bba99d`)
- Stage 3 line of #3453 section 13: **AD on the new core.** `Var`, tape and
  transforms, core and linalg rules, oracle replay, tracked gate. Old
  `tenferro-ad`, old linalg AD and old eager/traced AD stay as reference until
  stage 7; stage 3 adds nothing to them.

## Frozen inventories

| File | Contents |
| --- | --- |
| `tests.json` | Every `#[test]` annotation in the old AD code on `main` at `39797dbbe`: **868 tests in 107 files** (846 tests in 102 files under `crates/tenferro-ad/`, 22 tests in 5 files under `crates/tenferro-linalg/src/ad/`). Regenerated from the frozen `main` commit in CI. |
| `oracle_support.json` | Reference to `third_party/tensor-ad-oracles` and the linalg AD replay/support harness at `39797dbbe`: oracle tree `9153448db` and cases tree `d52a546b8`, 183 case files with 9,653 records (9,651 success and 2 expected-error), the replay harness file digests, the 26 `LinalgAdOpKind` entries of `ad_support_manifest.rs`, the 20 replay kinds, the 27 tolerance exceptions (12 SVD, 7 LSTSQ, 8 x86 atol), and the expected snapshot counts (2,158 supported, 7,493 unsupported, 1,347 HVP-supported). |
| `benchmarks.json` | The tracked/AD rows frozen from the stage-2 baseline at `99666418e` (`evo2-zen5-16c`, tenferro-benchmark `67ff54bf`): **1,579 rows** in three selections. `grad_sum_*`: 16 cases, 882 rows in `cpu/cpu_ops` and 480 rows in `cpu/linalg_jvp_vjp` (the same 480 rows as the whole `cpu/linalg_jvp_vjp` suite). `cpu/linalg_jvp_vjp`: 10 cases, 480 rows. Eager-tracked `cpu/perf_issues`: cases whose name contains `eager` or `trace` (83 cases, 217 rows). |
| `stage3.json` | Machine-readable stage-3 bases, scope, new-crate registration, tracked/AD row selection, deferred ledger and SHA-256 digests of the three frozen files. |

## Tracked/AD benchmark rows

`benchmarks.json` keeps the full frozen row records (case, group, backend,
threads, status, median, IQR, verification) from
`docs/design/one-route-stage2/benchmarks.json`, so O11 can compare the migrated
tracked rows against the same baseline rule. The three selections are disjoint
by suite; the `grad_sum_*` rows in `cpu/linalg_jvp_vjp` are also the whole of
that suite. Stage 3 closes these rows in the stage-2 deferred ledger.

## Deferred ledger

Stage 3 implements `Var`, tape, transforms, core and linalg rules, the oracle
replay and the tracked gate. The following stay deferred and are recorded in
`stage3.json`:

| Closing stage | Items |
| --- | --- |
| 4 | tracing/prepare/run, `Map` fusion, sub-programs, callee AD (#3345, #3456), several engines and checkpoint. Stage 3 lands only the core `Program`/`Callee` interfaces |
| 5 | GPU AD and device tests |
| 6 | families and bindings, including family rules in `tenferro-sci-rs` |

## CI coverage

The new unpublished crate `crates/tenferro-route-ad` (library
`tenferro_route_ad`) is registered in the workspace and in the one-route host
CI. `scripts/one-route-ci-packages.py` lists it explicitly together with
`tenferro-core`, `tenferro-one-route-fft` and `tenferro-cpu`, and
`scripts/check-one-route-inventory.py` requires it in the host package list.
The crate contains only a placeholder `Cargo.toml` and `src/lib.rs` in O1; O2
and O3 fill it. No behaviour changes in this step.

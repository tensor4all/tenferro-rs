# Tensor AD Oracles Support Coverage

This file is a checked-in support snapshot derived from the vendored
`third_party/tensor-ad-oracles` subtree. The crate-local replay entrypoint lives
under `crates/tenferro-linalg/tests/integration/oracle_replay.rs`, with helpers
under `crates/tenferro-linalg/tests/oracle_replay`, and is env-gated for local
or nightly execution rather than default PR CI.

## Summary

- Total published records: 9653
- Supported success records: 2158
- Supported success records with HVP payloads: 1347
- Expected error records: 2
- Unsupported success records: 7493

## Solve Size And Conditioning Coverage

`solve/identity` and `solve_triangular/identity` each include an additive
deterministic `float64` cohort of four profiles (`<op>_f64_identity_axis_<profile>`),
each carrying JVP, VJP, and HVP probes plus typed `coverage` metadata (`profile`,
`min_cond_2`, `max_cond_2`):

| profile | matrix `a` core | batch | RHS cols | declared κ₂ gate |
| --- | --- | --- | ---: | --- |
| `n33_b2` | 33 × 33 | 2 lanes | 3 | ≤ 10 per lane |
| `n100` | 100 × 100 | unbatched | 3 | ≤ 10 |
| `n10_k1e3` | 10 × 10 | unbatched | 3 | 5e2–2e3 |
| `n10_k1e6` | 10 × 10 | unbatched | 3 | 1e6–4e6 |

`oracle_support_snapshot_counts` enforces the presence, HVP payloads, core/batch
dimensions, and declared κ₂ bands for all eight records, and failure diagnostics
on tagged records report the profile, matrix size, batch shape, and recorded κ₂
bounds.

## Local Replay

The default test target validates the harness and representative cases without
replaying the whole database. Full replay is opt-in:

```console
RUST_TEST_THREADS=1 RUN_ORACLE_REPLAY=1 ORACLE_REPLAY_JOBS=48 \
  cargo test -p tenferro-linalg --features autodiff --test integration \
  oracle_replays_supported_db_cases_when_requested -- --nocapture
```

`ORACLE_REPLAY_JOBS` controls record-level parallelism. The harness uses plain
OS worker threads instead of an outer Rayon pool because replayed cases execute
CPU backend kernels that may use backend-owned Rayon scopes internally.

## Nightly Replay, Failure Reporting And Recovery

`.github/workflows/oracle-replay-nightly.yml` runs the full replay on a schedule:

- Cron `37 17 * * *` (UTC), on the default branch only.
- A 24-hour commit gate: the `recent-commits` job writes `run_oracle=true` only when `main`
  has a commit in the last 24 hours. Otherwise the run is an auditable no-op that prints
  `Oracle replay not required` and replays nothing.
- Manual runs: `gh workflow run oracle-replay-nightly.yml --ref main -f force=true` replays
  even when the last 24 hours are quiet. Without `force=true` a manual run obeys the gate.

On failure:

- The `notify` job (`if: always() && github.ref == 'refs/heads/main'`, with `issues: write` on
  that job only) opens one issue titled `oracle-replay-nightly is failing`, labelled
  `nightly-oracle-failure`; a later failure comments on the same issue instead of opening a
  second one. An issue filed before the label existed is still found by its exact title and
  adopts the label.
- A tracker is identified by the label, then by its exact title, then — when exactly one issue
  carries the label — by the label alone, so a renamed tracker is still found. When several
  labelled issues exist and none has the title, or when a search returns a full page of 1000
  results without a title match, the run refuses to act: it fails with the candidate issue
  numbers instead of filing a third tracker.
- The issue body carries the run URL, the commit, the failed job names, the failing oracle
  `case_id`s parsed from the `oracle-replay-<run id>` log artifact, and the identity of the
  replayed database. Every later failing night adds the same body as a comment, so the tracker's
  comments are its failure history; the `- Commit:` line in them is what recovery reads back.
  Case IDs are matched as whole tokens, so a longer record name, a `__`-prefixed op name or a
  path that merely looks like one is not reported. When a run fails before replaying a record (a
  build, infrastructure or gate failure, or a missing artifact) there is no case ID, and the
  body says so instead of omitting the field.
- The database identity is the vendored `third_party/tensor-ad-oracles` tree recorded in the
  commit (`git rev-parse <commit>:third_party/tensor-ad-oracles`) plus the `torch==` pin in
  `third_party/tensor-ad-oracles/pyproject.toml`. No upstream revision of the oracle repository
  is pinned in this repository, so the issue states that instead of naming a revision.

On recovery:

- Only a replay that actually ran and passed closes the issue: `recent-commits` reported
  `run_oracle=true` **and** the `oracle-replay` job concluded `success`. The recovery comment
  records the run URL, the commit and the database identity before the issue is closed, so the
  provenance survives the close.
- Recovery evidence must not be older than the failure it would close. The script reads the
  newest `- Commit:` marker the tracker records (body first, then every comment) and requires
  the recovering commit to be that commit or a descendant of it. A re-run of an older `main`
  commit — still `refs/heads/main`, but older evidence — therefore comments that its evidence is
  older than the tracked failure and leaves the issue open.
- A run that skipped the replay (24-hour gate), a cancelled run, and any run whose replay was
  not requested leave the issue open.

The reporting logic lives in `scripts/ci/report_oracle_nightly.sh`; the workflow only hands it the
job results. `scripts/ci/tests/test_report_oracle_nightly.py` covers the skipped, cancelled, recovered,
duplicate and missing-case-ID paths.

## Crate-Local AD Coverage Outside Replay

The support tables below describe the active env-gated oracle replay adapter
snapshot. Some AD manifest entries are also guarded by crate-local
finite-difference tests because the public oracle family is not yet replayable.

| manifest op | coverage type | public path | test |
| --- | --- | --- | --- |
| Einsum extension | finite-difference | `einsum_with(..., "ij,jk->ik", ...)` | `cargo test -p tenferro-einsum --features autodiff --test integration grad_einsum_matmul_real_matches_finite_diff_for_both_inputs` |
| FFT C2C extension | finite-difference | `fft(...).jvp(...)` | `cargo test -p tenferro-fft --features autodiff --test fft_ops fft_c64_jvp_matches_finite_diff` |
| FFT R2C/C2R extension | finite-difference + c2c composite | `rfft`, `irfft`, `rfftn`, `irfftn`, real-input `fft`/`fftn` JVP and VJP | `cargo test -p tenferro-fft --features autodiff --test real_fft_ad` |
| Rem | finite-difference | `rem(x, y)` JVP/VJP away from `y == 0` and exact integer quotients (#2454) | `cargo test -p tenferro-ad --test integration semantic_core_rem_jvp_and_vjp_match_a_finite_difference` |
| Lu | finite-difference | `grad(sum(l) + sum(u))` | `cargo test -p tenferro-linalg --features autodiff --test integration lu_qr_sum_grads_match_finite_diff` |
| Qr | finite-difference | `grad(sum(q) + sum(r))` | `cargo test -p tenferro-linalg --features autodiff --test integration lu_qr_sum_grads_match_finite_diff` |
| Incremental Householder QR | Torch JVP/VJP + finite-difference replay | factor, append, factor import, selected Q, and R | `RUN_ORACLE_REPLAY=1 ORACLE_REPLAY_OP=incremental_householder_qr cargo test -p tenferro-linalg --features autodiff --test integration oracle_replays_supported_db_cases_when_requested -- --nocapture` |
| SvdVals | finite-difference | `norm(..., ord=2)` | `cargo test -p tenferro-linalg --features autodiff --test integration spectral_norm_jvp_matches_finite_diff_through_values_only_svd` |
| Eigh | finite-difference | `grad(sum(values) + sum(vectors))` | `cargo test -p tenferro-linalg --features autodiff --test integration full_eigh_sum_grad_matches_finite_diff` |
| EighVals | finite-difference | `eigvalsh` | `cargo test -p tenferro-linalg --features autodiff --test integration eigvalsh_jvp_matches_finite_diff_through_values_only_eigh` |
| EigVals | finite-difference | `eigvals` | `cargo test -p tenferro-linalg --features autodiff --test integration eigvals_jvp_matches_finite_diff` |

## Supported

| op | family | observable | sample count |
| --- | --- | --- | ---: |
| cholesky | identity | identity | 48 |
| cholesky_ex | identity | identity | 48 |
| det | identity | identity | 36 |
| eigh | values_vectors_abs | eigh_values_vectors_abs | 32 |
| full_pivot_lu | identity | identity | 4 |
| incremental_householder_qr | append_qr | identity | 12 |
| incremental_householder_qr | factor_qr | identity | 12 |
| incremental_householder_qr | from_factors_qr | identity | 12 |
| incremental_householder_qr | r | identity | 12 |
| incremental_householder_qr | selected_q_columns | identity | 12 |
| inv | identity | identity | 24 |
| inv_ex | identity | identity | 24 |
| lstsq_grad_oriented | identity | identity | 42 |
| lu | identity | identity | 80 |
| matrix_norm | identity | identity | 40 |
| norm | identity | identity | 176 |
| pinv | identity | identity | 72 |
| qr | identity | identity | 36 |
| slogdet | identity | identity | 36 |
| solve | identity | identity | 28 |
| solve_ex | identity | identity | 24 |
| solve_triangular | identity | identity | 436 |
| svd | s | svd_s | 216 |
| svd | u_abs | svd_u_abs | 216 |
| svd | uvh_product | svd_uvh_product | 216 |
| svd | vh_abs | svd_vh_abs | 216 |
| vector_norm | identity | identity | 48 |

## Expected Errors

| op | family | observable | sample count |
| --- | --- | --- | ---: |
| eigh | gauge_ill_defined | eigh_values_vectors_abs | 1 |
| svd | gauge_ill_defined | svd_uvh_product | 1 |

## Unsupported

| op | family | observable | sample count | reason |
| --- | --- | --- | ---: | --- |
| __radd__ | identity | identity | 36 | tenferro replay does not implement this oracle family yet |
| __rdiv__ | identity | identity | 36 | tenferro replay does not implement this oracle family yet |
| __rmod__ | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| __rmul__ | identity | identity | 36 | tenferro replay does not implement this oracle family yet |
| __rpow__ | identity | identity | 22 | tenferro replay does not implement this oracle family yet |
| __rsub__ | identity | identity | 36 | tenferro replay does not implement this oracle family yet |
| abs | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| acos | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| acosh | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| add | identity | identity | 44 | tenferro replay does not implement this oracle family yet |
| amax | identity | identity | 40 | tenferro replay does not implement this oracle family yet |
| amin | identity | identity | 40 | tenferro replay does not implement this oracle family yet |
| angle | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| asin | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| asinh | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| atan | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| atan2 | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| atanh | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| cdouble | identity | identity | 20 | tenferro replay does not implement this oracle family yet |
| ceil | identity | identity | 2 | tenferro replay does not implement this oracle family yet |
| cholesky | identity | identity | 16 | tenferro replay currently supports this family only for float64/complex64/complex128 |
| cholesky_ex | identity | identity | 16 | tenferro replay currently supports this family only for float64/complex64/complex128 |
| clamp_max | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| clamp_min | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| complex | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| cond | identity | identity | 12 | tenferro has no public traced condition-number API to replay this oracle family yet |
| conj | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| conj_physical | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| copysign | identity | identity | 20 | tenferro replay does not implement this oracle family yet |
| cos | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| cosh | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| cross | identity | identity | 12 | tenferro has no matching public traced linalg API to replay this oracle family yet |
| deg2rad | identity | identity | 2 | tenferro replay does not implement this oracle family yet |
| diagonal | identity | identity | 60 | tenferro replay does not implement this tensor-construction oracle family yet |
| digamma | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| div_no_rounding_mode | identity | identity | 36 | tenferro replay does not implement this oracle family yet |
| double | identity | identity | 20 | tenferro replay does not implement this oracle family yet |
| eig | values_vectors_abs | eig_values_vectors_abs | 32 | tenferro Eig AD support is values-only; eigenvector observables are unsupported by the manifest |
| eigvals | identity | identity | 32 | tenferro replay does not implement this scalar-output oracle family yet |
| eigvalsh | identity | identity | 32 | tenferro replay does not implement this scalar-output oracle family yet |
| erf | identity | identity | 2 | tenferro replay does not implement this oracle family yet |
| erfc | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| erfinv | identity | identity | 2 | tenferro replay does not implement this oracle family yet |
| exp | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| exp2 | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| expm1 | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| fill | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| float_power | identity | identity | 36 | tenferro replay does not implement this oracle family yet |
| floor | identity | identity | 2 | tenferro replay does not implement this oracle family yet |
| fmax | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| fmin | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| frac | identity | identity | 2 | tenferro replay does not implement this oracle family yet |
| frexp | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| full_pivot_lu | identity | identity | 8 | tenferro replay currently supports this family only for square float32/float64/complex64/complex128 inputs |
| householder_product | identity | identity | 32 | tenferro has no matching public traced linalg API to replay this oracle family yet |
| hypot | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| i0 | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| imag | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| inv | identity | identity | 8 | tenferro replay currently supports this family only for float64/complex64/complex128 |
| inv_ex | identity | identity | 8 | tenferro replay currently supports this family only for float64/complex64/complex128 |
| ldexp | identity | identity | 36 | tenferro replay does not implement this oracle family yet |
| lgamma | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| log | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| log10 | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| log1p | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| log2 | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| logaddexp | identity | identity | 36 | tenferro replay does not implement this oracle family yet |
| logit | identity | identity | 8 | tenferro replay does not implement this oracle family yet |
| lstsq_grad_oriented | identity | identity | 102 | tenferro replay currently supports only the real-valued m>=n least-squares subset excluding unsupported driver-specific oracle cases |
| lu_factor | identity | identity | 80 | tenferro lu_factor is a prepared factor carrier whose AD rule is intentionally unsupported |
| lu_factor_ex | identity | identity | 80 | tenferro lu_factor is a prepared factor carrier whose AD rule is intentionally unsupported |
| lu_solve | identity | identity | 1248 | tenferro has no public traced lu_solve replay adapter for this oracle family yet |
| matrix_norm | identity | identity | 216 | tenferro replay currently supports only the rank-2 scalar-output matrix_norm slice accepted by the current NormKind adapter; complex inputs are further restricted to ord=Fro |
| matrix_power | identity | identity | 72 | tenferro has no public traced matrix_power API to replay this oracle family yet |
| max_binary | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| maximum | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| mean | identity | identity | 80 | tenferro replay does not implement this oracle family yet |
| min_binary | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| minimum | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| mul | identity | identity | 36 | tenferro replay does not implement this oracle family yet |
| multi_dot | identity | identity | 28 | tenferro has no matching public traced linalg API to replay this oracle family yet |
| mvlgamma_mvlgamma_p_1 | identity | identity | 20 | tenferro replay does not implement this oracle family yet |
| mvlgamma_mvlgamma_p_3 | identity | identity | 20 | tenferro replay does not implement this oracle family yet |
| mvlgamma_mvlgamma_p_5 | identity | identity | 20 | tenferro replay does not implement this oracle family yet |
| nan_to_num | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| nanmean | identity | identity | 70 | tenferro replay does not implement this oracle family yet |
| nansum | identity | identity | 70 | tenferro replay does not implement this oracle family yet |
| neg | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| nn_functional_celu | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| nn_functional_elu | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| nn_functional_hardshrink | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| nn_functional_hardsigmoid | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| nn_functional_hardtanh | identity | identity | 10 | tenferro replay does not implement this oracle family yet |
| nn_functional_logsigmoid | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| nn_functional_mish | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| nn_functional_prelu | identity | identity | 50 | tenferro replay does not implement this oracle family yet |
| nn_functional_relu | identity | identity | 8 | tenferro replay does not implement this oracle family yet |
| nn_functional_relu6 | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| nn_functional_rrelu | identity | identity | 10 | tenferro replay does not implement this oracle family yet |
| nn_functional_selu | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| nn_functional_silu | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| nn_functional_softplus | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| nn_functional_softshrink | identity | identity | 10 | tenferro replay does not implement this oracle family yet |
| nn_functional_softsign | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| nn_functional_tanhshrink | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| nn_functional_threshold | identity | identity | 8 | tenferro replay does not implement this oracle family yet |
| norm | identity | identity | 232 | tenferro replay currently supports only the whole-tensor torch.linalg.norm subset expressible by current NormKind AD rules; remaining dim-aware and unsupported ord/rank cases are not replayed yet |
| pinv | identity | identity | 24 | tenferro replay currently supports this family only for float64/complex64/complex128 |
| pinv_hermitian | identity | identity | 32 | tenferro has no matching public traced linalg API to replay this oracle family yet |
| pinv_singular | identity | identity | 192 | tenferro replay does not expose the two-input pinv_singular oracle family |
| polar | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| polygamma_polygamma_n_0 | identity | identity | 20 | tenferro replay does not implement this oracle family yet |
| polygamma_polygamma_n_1 | identity | identity | 20 | tenferro replay does not implement this oracle family yet |
| polygamma_polygamma_n_2 | identity | identity | 20 | tenferro replay does not implement this oracle family yet |
| polygamma_polygamma_n_3 | identity | identity | 20 | tenferro replay does not implement this oracle family yet |
| polygamma_polygamma_n_4 | identity | identity | 20 | tenferro replay does not implement this oracle family yet |
| positive | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| pow | identity | identity | 36 | tenferro replay does not implement this oracle family yet |
| prod | identity | identity | 156 | tenferro replay does not implement this oracle family yet |
| qr | identity | identity | 108 | tenferro replay currently supports this family only for float64 |
| rad2deg | identity | identity | 2 | tenferro replay does not implement this oracle family yet |
| real | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| reciprocal | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| round | identity | identity | 2 | tenferro replay does not implement this oracle family yet |
| round_decimals_0 | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| round_decimals_3 | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| round_decimals_neg_3 | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| rsqrt | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| rsub | identity | identity | 44 | tenferro replay does not implement this oracle family yet |
| sgn | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| sigmoid | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| sign | identity | identity | 2 | tenferro replay does not implement this oracle family yet |
| sin | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| sinc | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| sinh | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| solve | identity | identity | 72 | tenferro replay currently supports this family only for float64 |
| solve_ex | identity | identity | 72 | tenferro replay currently supports this family only for float64 |
| solve_triangular | identity | identity | 1296 | tenferro replay currently supports this family only for float64 |
| special_entr | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| special_erfcx | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| special_i0e | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| special_i1 | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| special_i1e | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| special_log_ndtr | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| special_ndtr | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| special_ndtri | identity | identity | 6 | tenferro replay does not implement this oracle family yet |
| special_polygamma_special_polygamma_n_0 | identity | identity | 20 | tenferro replay does not implement this oracle family yet |
| special_xlog1py | identity | identity | 18 | tenferro replay does not implement this oracle family yet |
| sqrt | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| square | identity | identity | 12 | tenferro replay does not implement this oracle family yet |
| std | identity | identity | 56 | tenferro replay does not implement this oracle family yet |
| std_unbiased | identity | identity | 8 | tenferro replay does not implement this oracle family yet |
| sub | identity | identity | 44 | tenferro replay does not implement this oracle family yet |
| sum | identity | identity | 80 | tenferro replay does not implement this oracle family yet |
| svdvals | identity | identity | 144 | tenferro replay does not implement this scalar-output oracle family yet |
| tan | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| tanh | identity | identity | 4 | tenferro replay does not implement this oracle family yet |
| tensorinv | identity | identity | 8 | tenferro has no matching public traced linalg API to replay this oracle family yet |
| tensorsolve | identity | identity | 16 | tenferro has no matching public traced linalg API to replay this oracle family yet |
| tropical_einsum_maxplus | identity | identity | 1 | tenferro replay does not implement this oracle family yet |
| true_divide | identity | identity | 36 | tenferro replay does not implement this oracle family yet |
| trunc | identity | identity | 2 | tenferro replay does not implement this oracle family yet |
| vander | identity | identity | 40 | tenferro has no matching public traced linalg API to replay this oracle family yet |
| var | identity | identity | 56 | tenferro replay does not implement this oracle family yet |
| var_unbiased | identity | identity | 8 | tenferro replay does not implement this oracle family yet |
| vecdot | identity | identity | 176 | tenferro has no matching public traced linalg API to replay this oracle family yet |
| vector_norm | identity | identity | 672 | tenferro replay currently supports only the rank-1 scalar-output vector_norm slice accepted by the current NormKind adapter; complex inputs are further restricted to ord=P(2) |
| xlogy | identity | identity | 18 | tenferro replay does not implement this oracle family yet |

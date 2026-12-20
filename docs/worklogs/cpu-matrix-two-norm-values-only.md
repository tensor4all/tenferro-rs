# Values-only SVD for the concrete CPU matrix 2-norm

## Decisions

- Compute the singular values with the existing `svd_values` hook for
  nonempty, supported CPU matrix views at order `2`, then reduce to the
  maximum. Keep leading-axis borrowing and the existing axis staging.
- Retry the full SVD on a numerical failure. The full-SVD route also
  provides order `-2` and preserves the established error for a
  compiled-out CPU dtype.

## Verification conclusions and constraints

- The reference checks cover real and complex inputs, rectangular matrices,
  batches with non-leading axes, empty inputs, rank-deficient inputs,
  repeated largest singular values, fallback behavior and the temporary
  buffer bound. Reduced-dtype tests check the public SVD-shaped error.
- The fixed Float64 comparison measures public `norm_with` on one physical
  core at `d4fb9882` and `f6c296b6` under one lockfile. All 24 processes
  and all 136 cross-arm output comparisons passed the numerical checks.
  The descriptive ratios for the square, rectangular and batched cases
  were 2.64×, 2.28× and 1.96×.
- Ten of 120 pre/post load windows exceeded the 10% threshold on L3 peers.
  The campaign remains inconclusive under the predeclared guard. The
  archival evidence includes all measurements and a diagnostic for
  case-matched pairs that met the guard.

### Load qualification repeats

- CPU 62 full rerun. Square, rectangular and batch ratios were 2.66×, 2.31×, 1.95×. The reported load verdict was **INCONCLUSIVE** with 7 of 120 guard windows over the limit.
- CPU 54 full rerun. Square, rectangular and batch ratios were 2.65×, 2.33×, 1.92×. The reported load verdict was **INCONCLUSIVE** with 1 of 120 guard windows over the limit.
- CPU 48 full rerun. Square, rectangular and batch ratios were 2.66×, 2.33×, 1.91×. The reported load verdict was **INCONCLUSIVE** with 5 of 120 guard windows over the limit.

All runs used the same checked binaries and fixtures. The diagnostic ratios from any inconclusive run remain separate from the promotion decision.

### Qualified repeat

- The complete repeat on physical CPU 25 met all numerical and performance
  criteria. The square, rectangular and batch ratios were 2.65×, 2.28× and
  1.96×. All 120 official load windows met the predeclared 10% threshold.
- Each scheduled process ran once when its four consecutive pre-run
  observations met the threshold. The immediate post-run observation and
  the original analysis were retained. Earlier inconclusive comparisons
  and all pre-launch observations remain in the archived evidence.

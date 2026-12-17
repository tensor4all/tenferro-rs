# Householder `Q * B` left apply (tensor4all/tensor4all-rs#1830, slice 1)

## Decisions
- `HouseholderQr<Tensor>::apply_q_left(block, options, session)` takes a block with `min(m, n)`
  rows, the thin `Q`. A full-height block was rejected: the truncated SVD composition needs only the
  thin factor, and a wider contract would be a larger public promise.
- The method takes `QrOptions`. `Q` depends on the gauge, so `apply_q_left(r(options), options)`
  rebuilds the input, and the truncated SVD composition uses one gauge throughout.
- The kernel reuses the existing reflector application. The gauge is applied as a row scaling of the
  block before the reflectors, because `Q_gauge B = Q_raw (D B)`.
- Slice 1 has no eager or traced form and no automatic differentiation rule, as the maintainer
  scoped it. The registry omissions record this.
- The provider hook `householder_qr_apply_q_left` is `#[doc(hidden)] pub` on `LinalgBackend`, like its
  siblings. The hidden-item ratchet does not accept a new baseline entry, so the hook is listed in
  `api/allowlist.txt`. Its approval is open for the maintainer.

## Verification conclusions and constraints
- `Q * B` agrees with the explicit thin `Q` times `B` for f32, f64, c32 and c64, for tall, wide and
  square shapes, under both gauges. `Q * R` rebuilds the input under both gauges. Disabling the gauge
  phase makes the parity test fail.
- The truncated composition agrees with the leading part of the thin SVD for tall aspect ratios 2, 4
  and 8, and for wide inputs through their adjoint.
- The timing evidence is inconclusive: the host was saturated by other jobs during both runs, so the
  validity gate failed. The zero-regression check at `r/n = 1` is therefore not established. Details and
  raw data are in `docs/benchmarks/1830-householder-apply-q-left.md`.

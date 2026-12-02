# Sampled einsum v0: per-sample cost on n30m14 (#2850)

Work in progress: the profile and the fix land in later commits on this branch.

## Decisions

- (pending) Root cause from a per-instruction profile of the v0 executor.

## Verification conclusions and constraints

- Workload: `Fanerst/sampled-einsum@c482b79` `data/n30m14` (byte-identical to
  the benchmark repository's vendored fixture), complex64, `SampledEinsumPlan::prepare`
  untimed, `execute` timed, the exporter's SSA path as `EinsumOptimize::Path`.
- Machine: AMD Ryzen AI 9 HX 470 (24 threads, 58 GiB), governor `performance`,
  boost off, release profile, sccache off.

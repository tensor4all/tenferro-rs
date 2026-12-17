# Bucketed CPU eager sampled einsum

## Decisions

- Keep rectangular packing when it stays within its padding bound. Group
  matrices by sample count when that bound would otherwise force the generic
  per-pair gather. Use the existing eager contraction and restore the pair
  order before the existing sample selection.
- Bound temporary sizes and decline bucket packing when the estimated matrix
  cotangent writes reach the generic gather count. Use a constant zero vector
  for padding so padded lanes preserve the existing non-finite derivative
  behavior. See the [sampled einsum design](../design/einsum.md).

## Verification conclusions and constraints

- The performance evidence linked in the PR compares `52861eea99e5` with
  `d1b2fdd26dbe6` using one physical CPU core. For the synthetic 2,048-vector
  fixture with 75% of vectors selecting one matrix, the load-qualified
  revalidation measured 4.18× for one-shot sampled execution and 4.34× with
  plan reuse. Both uniform fixtures met the 5% non-regression threshold.
  All output, loss, and matrix-gradient comparisons passed.
- The archived earlier paired runs exceeded their load thresholds and remain
  inconclusive. The submitted source is replayed on the newer main. The
  benchmark ratios apply to the measured revisions, the recorded Float64
  workload, and serial CPU eager execution.

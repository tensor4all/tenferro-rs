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

### Corrected pair order on AIFB

- Gather vectors once in generic pair order, then select distinct pair
  positions for each bucket. The transpose of the first gather accumulates
  cotangents into shared vectors in generic order. A zero column on the pair
  tensor supplies padding, and the pad derivative discards its cotangent.
  The forward bound includes the initial gather and pad while both are live.
- The frozen Float64 AIFB projection compares official base
  `b0b9ad9996435f3863b764a3a684e88f79db1110`, reviewed head
  `578bcf7b29940a526c992ba4d91057639248d3b5`, and corrected head
  `14c1f2539eaf476ce9dd7abda1637f835f9e997b` on one physical CPU core.
  Every sampled and prepared process matched the fixture's output, vector
  gradient, and matrix gradient within the unchanged probe tolerances.
  The corrected release binary executed 12 buckets in both modes, covering
  84 active matrices and 27,367 packed slots. Its logical forward-step
  temporary bound was 742,032 elements. The planner's generic bound for the
  same step was 1,947,792 elements.
- The six-block timing comparison is **inconclusive**. Four L3 load
  observations in block 3 crossed the predeclared 10% threshold and peaked at
  56%. The descriptive all-block total medians for base, reviewed, and
  corrected were 36.66, 18.52, and 27.23 ms for one-shot execution and
  35.40, 17.58, and 26.09 ms with plan reuse. The local `task2-aifb` run
  record contains the frozen protocol, raw observations, debugger traces, and
  the diagnostic summary for the five guard-qualified blocks.

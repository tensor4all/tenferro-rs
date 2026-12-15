# Eager sampled matrix-vector products

## Decisions

- Group vectors by the matrix they select for eligible single-chunk CPU
  `f64` steps. A batched dot then reads the selected matrices without
  gathering a copy for each pair. Store only the row maps in the plan.
  Packing the current inputs on each tape lets a caller change either operand.
- Keep the generic schedule when packing would more than double the number
  of slots, exceed the chunk budget or raise the step's logical peak.
  `execute_eager_with_stats` also keeps that schedule so its counts match the
  [plan report](../design/einsum.md#sampled-planning-and-execution-2675).

## Verification conclusions and constraints

- Dense comparisons covered outputs and both operands' JVPs and VJPs on
  fresh tapes, including a duplicate pair and an unselected matrix. Counters
  confirmed one grouped dot and zero per-pair matrix gathers on the test case.
- Both release builds used the recorded four build jobs. Each timed call
  included any packing and reordering, squared loss and the matrix
  gradient. Only the prepared calls excluded planning. All 80 processes
  passed scalar reference checks before timing.
- **INCONCLUSIVE.** At batch size 2048 the observed median time ratios
  (base over candidate) were 5.07× for one-shot calls and 5.36× with plan reuse.
  Four of 128 idle observations exceeded 10% busy across the suite. All eight
  same-binary controls stayed within 15% drift. The timing result is provisional.
- The [PR for the measured change](https://github.com/tensor4all/tenferro-rs/pulls?q=is%3Apr+0a2b9484e8bb6da1b702667538825b6ebf35569b)
  records the single-thread comparison across three sizes and a skewed
  control. It covers CPU eager execution only.

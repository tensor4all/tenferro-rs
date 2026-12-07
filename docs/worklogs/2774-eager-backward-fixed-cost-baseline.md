# Eager backward fixed cost: baseline at `af518f822` (#2774)

## Decisions
- No code change. The leaf-copy, residual-copy and seed-copy sites named in #2774
  were already removed or narrowed by #2771 (#2860), #2793 B1/B3 (#2891, #2932) and
  #2764 (#2964). The one seed copy left in `eager/variants.rs` runs only when a
  requested leaf is the loss itself, which neither reproducer case does, so
  removing it would not move the measured number.
- The remaining non-GEMM cost is about 60 us on the MLP-shaped graph and about 15 us
  on `sum(x + c)`. Splitting it further needs a profile of the tape replay and
  scheduling frames, which is a separate piece of work.

## Verification conclusions and constraints
- Baseline measured with the issue's own reproducer (path dependencies, release,
  default features), on a host with the performance governor and boost off.
  Numbers are in the PR description.
- On this head the reproducer prints `prepared-derivative cache: entries 0 hits 0
  misses 0`, so that counter no longer describes this backward path.

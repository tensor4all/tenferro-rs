# Residual-mask completion (tenferro-rs#2782): eager backward, before and after

Bench: `crates/tenferro-ad/benches/eager_residual_rules.rs`, single thread, pinned to CPU 8
(`taskset -c 8`); builds ran on CPUs 0-3,12-15. Baseline `e8ef5fa8b` (origin/main), candidate
= that plus this PR. Criterion `--warm-up-time 1..2 --measurement-time 3..6`, builds alternated
B/C. Graph: `rem`, `sqrt`, `rsqrt`, `pow`, `maximum`, `minimum`, `reduce_prod/max/min`, with the
`x + y` handle dropped.

## Correctness

Gradients of all four leaves at n = 16 and n = 1024 (4160 values): **bit-identical**
(`2782raw/grad_bits_base.txt` vs `grad_bits_candidate.txt`, max relative difference 0).

## Timing (median, microseconds per backward)

| graph | n | baseline | candidate |
| --- | --- | --- | --- |
| each rule alone (9 graphs) | 16 | 38.9 - 141 | -0.5% .. +2.4% (rsqrt +2%); `rem` 57.1 -> 46.8 |
| all rules **except `rem`** | 16 | 367 | 356 |
| all rules **except `rem`** | 1024 | 449 | 414 |
| all rules **with `rem`** | 16 | 361 | 408 |
| all rules **with `rem`** | 1024 | 463 | 480 |

The last two rows are slower, and the cause is not residual bookkeeping. On the baseline `Rem`
declares no residual, so with the `x + y` handle dropped the per-node path gives up and the
whole backward runs as one whole-journal replay (`semantic_replay_count() == 1`, measured on the
baseline). The candidate runs the same graph per node, as every other graph already does. At
n = 16 the per-node path costs more than one cached replay of the whole program; at n = 1024 the
difference is within 4%. Without `rem` the candidate is faster, because the output-reading rules no
longer recompute their primal.

Recording the output meta moved nothing: it was already recorded at trace time by #2814
(`SemanticValue::op_with_meta`); this PR changes no recording code.

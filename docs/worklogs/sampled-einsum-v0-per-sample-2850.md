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

## Reproduction (milestone 1)

- Runner: the benchmark repository's `benchmark_cpu_sampled_einsum` runner
  (prepare untimed, `execute` timed, amplitudes checked against the export's
  reference outside the timer), built as a standalone crate with path
  dependencies on this branch's `tenferro-einsum`, `tenferro-tensor` and
  `tenferro-cpu`; release profile (line tables only added for profiling),
  `RUSTC_WRAPPER` unset.
- Command:

  ```
  bench2850 --case n30m14 --threads 16 \
    --params '{"bitstrings":10,"dtype":"c64","threads":16,"warmups":0,"runs":1,"fixture":"<sampled-einsum>/data/n30m14"}'
  ```

- Machine: AMD Ryzen AI 9 HX 470 (24 threads), governor `performance`,
  `cpufreq/boost` = 0.

| tree | samples | threads | execute s | per sample | total flops | planned peak | RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| base 8e85f1729 | 10 | 16 | 25.98 | 2.60 s | 3.99e11 | 16.0 GiB (2^31 elements) | 16.2 GiB |

- Correctness: fidelity 0.9999999996, max rel diff 1.8e-5 (passes).
- The planned peak of 2^31 elements and 39.9 GFLOP per sample are both
  far beyond what a per-sample (sliced) evaluation of a 30-qubit circuit
  should need: the prototype's 0.088 s per sample at 16 threads cannot
  be 40 GFLOP of work. The cost is in what the plan asks for, not only
  in how the executor runs it; the profile below separates the two.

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

## Same sample count, same machine: no 48x gap

The plan's own report (`SampledEinsumPlan::report`) splits the work:

| samples | total multiply-adds | of which sample-independent `Dense` steps | planned peak |
|---:|---:|---:|---:|
| 10 | 3.99e11 | ~3.4e11 (step 123 alone 1.37e11, eight 2^30-element results) | 2^31 elements |
| 1000 | 4.72e11 | the same ~3.4e11 | 3 * 2^30 elements |

About 85 % of the 10-sample plan is dense contraction over labels no sample
touches; it costs the same at 10 and at 1000 samples. Dividing a 10-sample
run by 10 and a 1000-sample run by 1000 compares that fixed cost amortised
over 10 against the same cost amortised over 1000. The prototype's 88 s
(worklog `2026-11-28-cpu-plan-cache-bound-2742`) is for **1000** bitstrings.

Measured here, both at 1000 bitstrings, 16 threads, complex64, one run each,
same machine and state as above:

| executor | command | execute s | per sample | fidelity |
|---|---|---:|---:|---:|
| port (v0, this branch base) | `bench2850 ... '{"bitstrings":1000,...}'` | 84.5 | 84 ms | 0.99999999978 |
| prototype `Fanerst/sampled-einsum@c482b79` (its pinned tenferro) | `circuit_amplitudes data/n30m14 16 c64 1` | 93.5 | 94 ms | 0.99999999978 |

At equal samples the port is not 48x slower; it is ~10 % faster than the
prototype on this machine. The issue's 48x is 4.2 s/sample at 10 samples vs
0.088 s/sample at 1000 samples. The remaining question for this issue is
whether v0 itself has a removable cost; the profile below answers that.

## Profile of the execute path (milestone 2)

- Turn start (2026-12-02): profiling `bench2850` n30m14, 10 bitstrings,
  16 threads, c64 under `perf record -g --freq 200` (cap 60 s), to name the
  root cause at file:line.

# Householder `Q * B` for truncated SVD: microbenchmark

Evidence for `HouseholderQr::apply_q_left` (tensor4all/tensor4all-rs#1830, slice 1).
Bench: `crates/tenferro-linalg/benches/householder_apply_q_left.rs`.

## Protocol (fixed before the run)

- Baseline arm: `thin_svd`, which is `svd(A)` and the leading `r` columns of `U`. This is what
  the truncated path does today.
- Candidate arm: `qr_svd_apply`, which is `householder_qr(A)`, `r(options)`, `svd(R)`, then
  `apply_q_left` on the leading `r` columns of `U_R`.
- Reference arm: `qr_svd_explicit_q`, which materializes `Q` with `q_columns(0..n)` before the
  product. It is not gated; it shows what `apply_q_left` avoids.
- Noise floor: `thin_svd_repeat` is the same code as `thin_svd`, measured again (an A/A pair).
- Statistic: per case, `median_ns(candidate) / median_ns(baseline)`, from the per-call median over
  9 samples. Each sample batches calls to about 20 ms.
- Zero-regression gate (r/n = 1.0): every case with `r_over_n = 1.0` must have a ratio at most 1.05.
- Validity gate: the pinned core (`taskset`) is idle before and after each process, sampled from
  `/proc/stat` over the 1 s window that precedes and the 1 s window that follows it, at most 10% busy
  in each. A run that fails this gate makes the whole paired experiment `INCONCLUSIVE`. Individual
  cases are not dropped.
- Repetition: the full 36-case grid runs 3 times, in a fixed order, with no retries.
- Thread count: serial engine, asserted to have one thread. Build: release profile.
- Grid: `n` in {32, 64, 128}, `m / n` in {2, 4, 8}, `r / n` in {1/4, 1/2, 3/4, 1}.
- Scope: real `f64` only. Complex and f32 are covered by the correctness tests.

## Host

- CPU: Intel Core i5-11500 (12 logical CPUs, 2 threads per core).
- The host ran other jobs during the measurement, so the validity gate is the check that matters.

## Run A: discarded, wrong validity observable

The first full run (3 repetitions, 108 processes) measured the pinned core's busy fraction
during each process. That observable is wrong: the benchmark process itself keeps its core busy,
so every process read close to 100% and the validity gate failed by construction. The gate was
written as "busy during the run", which is not the observable the performance protocol asks for
(the core must be idle immediately before and after each measurement). Run A's timings are kept as
raw data, but Run A is not used for a verdict. The corrected gate is below and was fixed before
Run B.

## Run B: verdict INCONCLUSIVE

Raw data: `docs/benchmarks/1830-householder-apply-q-left-run-b.tsv` (Run A: `...-run-a.tsv`).
Command: `taskset -c 3 <release bench binary> <n>:<ratio>:<num>:<den>` for each of the 36 cases, three
times in a fixed order (the runner sampled `/proc/stat` for core 3 over the 1 s windows before and
after each process).

- Validity gate: 90 of 108 processes exceeded 10% busy on the pinned core in at least one of the two
  windows (maximum 100%). The host was running other jobs on every core (9% to 59% busy on each core
  at the time of the check), so no idle core was available. The gate fails, so the protocol classifies
  this paired experiment as `INCONCLUSIVE`. The numbers below describe what was measured. They are
  not a verdict on either implementation.
- Zero-regression gate (r/n = 1, mean ratio at most 1.05): not established. Three of nine r/n = 1
  cases have means above 1.05 (`n=32, m/n=4`: 1.10; `n=32, m/n=8`: 1.21; `n=64, m/n=2`: 1.03 passes). The
  A/A pairs reach 1.10 at `n=32, m/n=8`, so the noise floor at that size is as large as the gap. A rerun
  on an idle host is required before anyone reads these cases as a regression.
- Descriptive pattern, which needs the rerun to confirm: the candidate was faster than the baseline in
  most cases with `r/n < 1`, most clearly at `m/n = 8` and `n >= 64` (ratios 0.61 to 0.79). At `n = 32`
  the difference is inside the A/A noise floor.

| n | m/n | r | r/n | candidate / baseline (reps 1, 2, 3; mean) | reference: explicit Q / baseline (mean) | A/A: repeat / baseline (mean) |
|---:|---:|---:|---:|---|---:|---:|
| 32 | 2 | 8 | 0.25 | 0.74, 0.93, 0.96; mean 0.88 | 0.99 | 0.96 |
| 32 | 2 | 16 | 0.50 | 0.98, 0.97, 1.01; mean 0.99 | 1.11 | 1.00 |
| 32 | 2 | 24 | 0.75 | 0.98, 1.00, 1.03; mean 1.01 | 1.01 | 0.99 |
| 32 | 2 | 32 | 1.00 | 0.83, 1.14, 1.00; mean 0.99 | 1.00 | 0.88 |
| 32 | 4 | 8 | 0.25 | 1.01, 0.99, 0.96; mean 0.99 | 1.05 | 1.00 |
| 32 | 4 | 16 | 0.50 | 0.98, 1.05, 0.98; mean 1.00 | 1.00 | 0.97 |
| 32 | 4 | 24 | 0.75 | 0.99, 0.98, 0.91; mean 0.96 | 1.01 | 0.99 |
| 32 | 4 | 32 | 1.00 | 1.10, 1.03, 1.17; mean 1.10 | 1.15 | 1.00 |
| 32 | 8 | 8 | 0.25 | 0.95, 0.88, 0.78; mean 0.87 | 1.00 | 0.97 |
| 32 | 8 | 16 | 0.50 | 0.94, 1.00, 0.96; mean 0.97 | 1.14 | 0.95 |
| 32 | 8 | 24 | 0.75 | 0.83, 1.32, 1.04; mean 1.06 | 0.95 | 1.02 |
| 32 | 8 | 32 | 1.00 | 1.03, 1.38, 1.20; mean 1.21 | 1.11 | 1.10 |
| 64 | 2 | 16 | 0.25 | 0.92, 0.96, 1.01; mean 0.96 | 1.01 | 1.00 |
| 64 | 2 | 32 | 0.50 | 0.93, 0.97, 0.99; mean 0.96 | 1.08 | 1.00 |
| 64 | 2 | 48 | 0.75 | 1.03, 1.24, 1.06; mean 1.11 | 1.13 | 1.02 |
| 64 | 2 | 64 | 1.00 | 1.00, 1.01, 1.07; mean 1.03 | 1.07 | 1.00 |
| 64 | 4 | 16 | 0.25 | 0.62, 0.91, 0.90; mean 0.81 | 0.92 | 0.98 |
| 64 | 4 | 32 | 0.50 | 0.90, 0.91, 0.84; mean 0.88 | 0.88 | 0.98 |
| 64 | 4 | 48 | 0.75 | 1.15, 0.88, 0.95; mean 0.99 | 1.08 | 0.98 |
| 64 | 4 | 64 | 1.00 | 1.23, 0.99, 0.78; mean 1.00 | 1.17 | 1.04 |
| 64 | 8 | 16 | 0.25 | 0.88, 0.54, 0.81; mean 0.74 | 0.90 | 0.99 |
| 64 | 8 | 32 | 0.50 | 0.76, 0.71, 0.60; mean 0.69 | 0.81 | 1.00 |
| 64 | 8 | 48 | 0.75 | 0.99, 0.86, 0.78; mean 0.87 | 1.01 | 0.99 |
| 64 | 8 | 64 | 1.00 | 0.68, 0.83, 0.82; mean 0.78 | 0.93 | 0.98 |
| 128 | 2 | 32 | 0.25 | 0.87, 0.86, 0.86; mean 0.86 | 0.94 | 1.00 |
| 128 | 2 | 64 | 0.50 | 0.73, 0.73, 0.88; mean 0.78 | 0.98 | 1.00 |
| 128 | 2 | 96 | 0.75 | 0.94, 0.84, 0.71; mean 0.83 | 0.90 | 1.04 |
| 128 | 2 | 128 | 1.00 | 0.93, 0.98, 0.91; mean 0.94 | 1.08 | 1.01 |
| 128 | 4 | 32 | 0.25 | 0.61, 0.74, 0.77; mean 0.71 | 0.84 | 0.97 |
| 128 | 4 | 64 | 0.50 | 0.79, 0.73, 0.76; mean 0.76 | 0.91 | 0.98 |
| 128 | 4 | 96 | 0.75 | 0.65, 0.79, 0.84; mean 0.76 | 0.85 | 0.99 |
| 128 | 4 | 128 | 1.00 | 0.88, 0.73, 0.86; mean 0.82 | 0.90 | 0.99 |
| 128 | 8 | 32 | 0.25 | 0.60, 0.60, 0.78; mean 0.66 | 0.85 | 1.09 |
| 128 | 8 | 64 | 0.50 | 0.66, 0.64, 0.69; mean 0.66 | 0.86 | 1.06 |
| 128 | 8 | 96 | 0.75 | 0.72, 0.73, 0.65; mean 0.70 | 0.87 | 1.03 |
| 128 | 8 | 128 | 1.00 | 0.79, 0.75, 0.79; mean 0.78 | 0.83 | 1.07 |

## Reading the numbers

- Candidate mean below 1.0 in 23 of the 27 cases with `r/n < 1`. The four exceptions are at
  `n = 32`, where the A/A pairs show the same size of difference.
- Reference arm (`qr_svd_explicit_q`) mean below 1.0 in 20 of 36 cases. The candidate is
  below the reference in most cases with `r/n < 1`; this is a count from the table, not a tested
  difference.
- Single-run ratios: A/A 0.78 to 1.30, candidate 0.54 to 1.38, reference 0.65 to 1.50. A ratio
  inside the A/A band is not evidence of a difference.
- The timed region is the composed truncated factor only. It excludes the `tensor4all-core` call
  path that slice 2 wires, and the reference arm's `svd(R)` is included in both composed arms.

# full_piv_lu_truncated: wiring tlinalg 0.13 and what the route costs (#2488 step 2)

Date: 2026-12-01. Branch `feat/2488-wire-truncated-full-piv-lu`, base `71fa8d5e9` (main).

## What `tlinalg 0.13.0` already covered

`full_piv_lu_truncated[_into]`, `FullPivLuTruncation { max_rank, abs_tol, rel_tol }`, the
per-item `rank` output, tolerance validation (non-negative, finite in the scalar's real type),
and the "default options are bitwise `full_piv_lu`" contract. #2488 step 1 (rectangular input)
was already merged as #2725. So no truncating LU is written in tenferro; this change is the
host side only: options and result types, one backend method, the CPU route, the concrete
`LinalgOps` entry, tests and docs.

## Residual sweep: partial-pivot `lu` vs complete-pivot (existing and new route)

`||P A - L U||_F / ||A||_F` for `lu`; `||P A Q^T - L U||_F / ||A||_F` for the two complete-pivot
routes. f64, `CpuEngine::serial()`, `cargo test ... full_piv_lu_truncated::partial_vs_full -- --nocapture`.
`bound` = 8 n eps, fixed before the run; it is asserted for the complete-pivot columns only.

```
family           n   partial_lu  full_piv_lu    truncated     bound
random           4    5.050e-17    1.052e-16    1.052e-16  7.11e-15
wilkinson        4      0.000e0      0.000e0      0.000e0  7.11e-15
graded           4    1.201e-22    1.201e-22    1.201e-22  7.11e-15
hilbert          4    1.838e-17      0.000e0      0.000e0  7.11e-15
tiny_leading     4      0.000e0    7.157e-17    7.157e-17  7.11e-15
rank_half        4    7.625e-17    2.749e-17    2.749e-17  7.11e-15
row_scaled       4    1.907e-22    8.445e-20    8.445e-20  7.11e-15
random           8    9.954e-17    8.571e-17    8.571e-17  1.42e-14
wilkinson        8      0.000e0      0.000e0      0.000e0  1.42e-14
graded           8    5.877e-17    5.877e-17    5.877e-17  1.42e-14
hilbert          8    3.780e-17    3.419e-17    3.419e-17  1.42e-14
tiny_leading     8    1.031e-16    1.009e-16    1.009e-16  1.42e-14
rank_half        8    9.399e-17    7.915e-17    7.915e-17  1.42e-14
row_scaled       8    3.247e-18    3.247e-18    3.247e-18  1.42e-14
random          16    1.140e-16    1.557e-16    1.557e-16  2.84e-14
wilkinson       16      0.000e0      0.000e0      0.000e0  2.84e-14
graded          16    3.908e-17    3.908e-17    3.908e-17  2.84e-14
hilbert         16    4.308e-17    5.621e-17    5.621e-17  2.84e-14
tiny_leading    16    1.361e-16    1.748e-16    1.748e-16  2.84e-14
rank_half       16    8.719e-17    1.207e-16    1.207e-16  2.84e-14
row_scaled      16    7.012e-18    7.111e-18    7.111e-18  2.84e-14
random          32    2.429e-16    2.537e-16    2.537e-16  5.68e-14
wilkinson       32      0.000e0      0.000e0      0.000e0  5.68e-14
graded          32    1.992e-17    1.709e-17    1.709e-17  5.68e-14
hilbert         32    4.993e-17    8.054e-17    8.054e-17  5.68e-14
tiny_leading    32    2.223e-16    2.408e-16    2.408e-16  5.68e-14
rank_half       32    1.156e-16    1.662e-16    1.662e-16  5.68e-14
row_scaled      32    5.724e-17    3.385e-17    3.385e-17  5.68e-14
random          64    3.637e-16    3.904e-16    3.904e-16  1.14e-13
wilkinson       64     6.831e-2      0.000e0      0.000e0  1.14e-13
graded          64    4.559e-17    4.565e-17    4.565e-17  1.14e-13
hilbert         64    6.113e-17    1.056e-16    1.056e-16  1.14e-13
tiny_leading    64    3.566e-16    3.933e-16    3.933e-16  1.14e-13
rank_half       64    1.804e-16    2.541e-16    2.541e-16  1.14e-13
row_scaled      64    6.282e-17    5.575e-17    5.575e-17  1.14e-13
random         128    6.564e-16    6.017e-16    6.017e-16  2.27e-13
wilkinson      128     9.395e-2      0.000e0      0.000e0  2.27e-13
graded         128    9.755e-17    8.987e-17    8.987e-17  2.27e-13
hilbert        128    8.036e-17    1.386e-16    1.386e-16  2.27e-13
tiny_leading   128    7.216e-16    6.176e-16    6.176e-16  2.27e-13
rank_half      128    2.829e-16    3.938e-16    3.938e-16  2.27e-13
row_scaled     128    1.225e-16    9.599e-17    9.599e-17  2.27e-13
```

The `full_piv_lu` and `truncated` columns are equal on every row (asserted), and the maximum
complete-pivot residual over the 42 matrices is 6.2e-16 (random, n = 128), 0.0027 of its bound.

## Cost

Complete pivoting searches the whole trailing block at every step: O(n^2) comparisons per step,
O(n^3) overall, memory-bound level-2 work. Partial pivoting searches one column. The route is
for robustness, not speed.

`cargo test --release -p tenferro-linalg --features autodiff --test integration
full_piv_lu_truncated::cost -- --ignored --nocapture`, pinned with `taskset -c 0`, f64 `n x n`,
`CpuEngine::serial()`, minimum of 9 (n <= 256) or 3 repeats, AMD Ryzen AI 9 HX 470 (preliminary:
not the EPYC host of #2139, and another cargo job was running on other cores). Two runs:

```
test full_piv_lu_truncated::cost ...     n      lu [ms]    full [ms]   trunc [ms]   full/lu trunc(r=n/8)/full
   64        0.059        0.104        0.104      1.75           0.38
  128        0.234        0.543        0.545      2.32           0.33
  256        1.100        3.702        3.737      3.37           0.29
  512        5.873       27.084       27.137      4.61           0.28
 1024       35.739      172.121      173.252      4.82           0.30
ok
test full_piv_lu_truncated::cost ...     n      lu [ms]    full [ms]   trunc [ms]   full/lu trunc(r=n/8)/full
   64        0.060        0.104        0.104      1.75           0.39
  128        0.237        0.535        0.536      2.26           0.33
  256        1.081        3.705        3.723      3.43           0.29
  512        5.937       26.590       27.068      4.48           0.28
 1024       36.125      171.412      172.590      4.75           0.30
ok
```

`full/lu` is 1.75x at n = 64 and grows to 4.8x at n = 1024. `truncated` at default options costs
the same as `full_piv_lu` (the factor copy-out differs by < 1 %). Stopping at `max_rank = n / 8`
takes 0.28-0.39 of the full-pivot time: truncation saves the trailing steps, it does not make
a step cheaper.

## Decision on the default

The default routes are **not changed**. On the swept set, partial pivoting is as accurate as
complete pivoting on every family except the growth-factor-2^(n-1) Wilkinson matrix
(n = 64: 6.8e-2 vs 0; n = 128: 9.4e-2 vs 0), at 1.75-4.8x the cost. That is evidence for an
opt-in robust route, not for a behaviour change in `lu`/`full_piv_lu` for every caller.

## Findings on the way

- `Lu` is documented `P A = L U` (`results.rs`), but the `lu` registry summary reads
  `a = p l u`. The numbers follow `P A = L U` (the other form leaves a residual of order 1 on
  a random matrix). Not changed here; the registry summary is wrong.
- Truncated and untruncated complete-pivot runs do not give the same column order past the
  rank (a stopped run leaves the non-pivot columns in their original order), so only the first
  `rank` pivot columns are compared with `full_piv_lu`; the test asserts that and that
  `L U` reproduces `P A Q^T` outside the trailing Schur block.
- The existing borrowed `full_piv_lu` route returns the parity in the input dtype for complex
  input while the owned route returns it real (#2552 Q21). The new route returns it real on
  both, so it has no typed-complex omission.

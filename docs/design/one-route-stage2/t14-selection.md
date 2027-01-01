# T14 frozen-benchmark selection (core + linalg)

This is the stage-2 core + linalg selection of the frozen CPU benchmark
inventory in `benchmarks.json`, produced by the T14 row-selection method. The
CSV `t14-selection.csv` has one row per `(op, dtype, size cell, threads)` and
records the source suite/case/group, the chosen backend row, the frozen median,
and the median converted to milliseconds.

## Method

1. Start from the stage-2 core + linalg rows of `benchmarks.json` (5,304
   tenferro rows) and remove the rows owned by later stages: `grad_sum_*` rows
   (882 in `cpu/cpu_ops` and 480 in `cpu/linalg_jvp_vjp`), the tracked/AD
   `cpu/perf_issues` cases (217 rows whose case name carries eager/trace
   arms), the nine `tanh_chain_f32_compiled-prepared_*` rows (stage 4), the
   `cpu/fft` and `cpu/einsum` suites (368 rows, stage 6), and `cpu/latency`
   (8 rows). This leaves 3,340 rows.
2. Map case names to the 109 capability op names (`capabilities.json` core 86
   + linalg 23), applying the aliases: `*_into`/`*_view`/`*_read_into` to the
   base op, `batched_*` to the base op, `axis`/`all`/`contiguous`/`strided`
   reduce variants to `reduce_*`, `compare_lt` to `compare`,
   `cast_f64_f32` to `cast`, `embed_diagonal` to `embed_diag`,
   `extract_diagonal` to `extract_diag`, `norm_fro` to `norm`,
   `masked_log_softmax_axis1` to `masked_log_softmax`, and `tensordot` to
   `dot_general`. GEMM families map to `matmul`. Unmapped rows are ignored.
3. Keep only `status=ok` and `verified=true` rows. Per cell pick one backend
   row by priority `tenferro-direct` > `tenferro-eager` > `tenferro-rs` >
   the case backend (alphabetical fallback).
4. Known sizes come from the rows whose group labels a shape
   (`cpu/cpu_ops` and `cpu/public_api`). Per op/dtype select up to three
   distinct shapes: smallest, median, largest (all if <= 3), by shape element
   count, and take every thread count present for those shapes.
   For `matmul`, `qr`, `solve`, `svd` and `eigh` in f64 the clean
   `cpu/cpu_ops` sweep is used instead: 2x2 (small), 64x64 (medium),
   1024x1024 (large), at 1/4/8T.
5. Add one representative unlabelled `cpu/perf_issues` case per op/dtype
   (lexicographically first case name), taking its rows at all thread counts.
   Rows whose `(op, dtype, size_label, threads)` cell already exists are
   deduplicated against the known-size rows.
6. Cover every thread count that exists in the ok stage-2 rows of each
   op/dtype with a thread-fill row when the selected cells lack it (for
   example `lu` at 1T).
7. Convert units to milliseconds per suite: `cpu/cpu_ops` and
   `cpu/public_api` are ms; `cpu/perf_issues` is ns/op; `cpu/small_work`,
   `cpu/session_matrix` and `cpu/overhead_smoke` are ns; `cpu/latency` is
   us/op.

`size_label` is the selected shape label (or the case-derived label for a
perf-issues row); `size_bucket` is the rank bucket `small`/`medium`/`large`
for selected known sizes and `unlabelled` for perf-issues/thread-fill cells.

## Counts in this CSV

| Group | Rows |
| --- | ---: |
| Total | **412** |
| Ops covered | **81** (62 core, 19 linalg) |
| `f64` | 288 |
| `f32` | 72 |
| `c64` | 46 |
| `c32` | 4 |
| `f64->f32` | 2 |
| 1T | 65 |
| 4T | 176 |
| 8T | 171 |

By size bucket: small 198, medium 29, large 69, unlabelled 116.
By suite: `cpu/public_api` 244, `cpu/perf_issues` 121, `cpu/cpu_ops` 45,
`cpu/overhead_smoke` 2. By origin: known sizes 289, perf-issues
representative 116, thread-fill 7.

## Time estimate

The sum of the selected medians is **2.607 s** at one pass (2,607.39 ms).
Repeated passes give approximately R=5 13.0 s, R=10 26.1 s, R=30 78.2 s,
before warmup/startup and data generation.

## Gaps

- 28 of the 109 ops have no row anywhere in the frozen inventory:
  - core (24): `erfc`, `xlogy`, `convert`, `scale_real`, `scale_complex`,
    `stack`, `index_select`, `slice_axis`, `take_axis`, `take_rows`,
    `take_cols`, `take_block`, `dynamic_truncate`, `pad_to_match`,
    `reduce_sum_keepdims`, `reduce_mean_keepdims`, `reduce_max_keepdims`,
    `reduce_min_keepdims`, `reduce_prod_keepdims`, `expand_dims`, `squeeze`,
    `moveaxis`, `zeros_like`, `ones_like`;
  - linalg (4): `full_piv_lu`, `full_piv_lu_truncated`, `full_piv_lu_solve`,
    `outer`.
- 58 of the 81 covered ops have fewer than 3 distinct size labels.
- 36 of the 81 covered ops have no 1T row.
- 13 ops have both `f64` and `c64` rows.

## Difference from the expected verification numbers

The brief's expected verification numbers were 424 rows; 3,022 mapped rows;
f64 294, f32 72, c64 52, c32 4, f64->f32 2; 1T 75, 4T 177, 8T 172; sum of
medians 2.545 s; 63 of 81 ops with fewer than 3 size labels; 38 ops with no
1T row; 13 ops with both f64 and c64. This reproduction differs in the
following counts (reported rather than forced): mapped rows 3,029 vs 3,022;
total rows 412 vs 424; f64 288 vs 294; c64 46 vs 52; 1T 65 vs 75, 4T 176 vs
177, 8T 171 vs 172; sum of medians 2.607 s vs 2.545 s; fewer-than-3-labels
58 vs 63; no-1T 36 vs 38. Ops covered (81; 62 core + 19 linalg), f32 (72),
c32 (4), f64->f32 (2), the 28 missing ops, and 13 ops with both f64 and c64
match.

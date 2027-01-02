# T14 frozen-benchmark selection (core + linalg)

This is the stage-2 core + linalg selection of the frozen CPU benchmark
inventory in `benchmarks.json`, produced by the T14 row-selection method. The
CSV `t14-selection.csv` has one row per `(op, dtype, size cell, threads)` and
records the source suite/case/group, the chosen backend row, the frozen median,
the median converted to milliseconds, and a `source` column
(`frozen` or `added`). Frozen rows come from the frozen inventory. Added rows
are cells requested by the owner's decisions of 2027-01-01; they have no frozen
median (`median`, `unit`, `median_ms`, and the frozen-inventory columns `suite`,
`case`, `group`, `backend`, and `shape` are blank). After decisions a) and b)
the CSV has **756 rows** (412 frozen + 344 added).

## Method

1. Start from the stage-2 core + linalg rows of `benchmarks.json` (5,304
   tenferro rows) and remove the rows owned by later stages: `grad_sum_*` rows
   (882 in `cpu/cpu_ops` and 480 in `cpu/linalg_jvp_vjp`), the tracked/AD
   `cpu/perf_issues` cases (217 rows whose case name carries eager/trace
   arms), the nine `tanh_chain_f32_compiled-prepared_*` rows (stage 4), the
   `cpu/fft` and `cpu/einsum` suites (368 rows, stage 6), and `cpu/latency`
   (8 rows). This leaves 3,340 rows.
2. Map case names to the 109 capability op names (`capabilities.json` core 86
   + linalg 23). The matcher is token-based: split the case name on `_` and
   `-`, and match the first capability op (ordered by descending token count,
   then capability-list order) whose name tokens occur contiguously in the
   case-name tokens. The aliases covered by this rule include
   `*_into`/`*_view`/`*_read_into` to the base op, `batched_*` to the base op,
   `axis`/`all`/`contiguous`/`strided` reduce variants to `reduce_*`,
   `compare_lt` to `compare`, `cast_f64_f32` to `cast`,
   `embed_diagonal` to `embed_diag`, `extract_diagonal` to `extract_diag`,
   `norm_fro` to `norm`, `masked_log_softmax_axis1` to `masked_log_softmax`,
   and `tensordot` to `dot_general`; GEMM families map to `matmul`. Compound
   case names are therefore attributed to their first matching capability
   token: for example `chain_log1p_exp_mul` maps to `exp` and the
   `prepared_mul_add_*` cases map to `mul`. Unmapped rows are ignored.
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
5. Add one representative `cpu/perf_issues` case per op/dtype
   (lexicographically first case name), taking its rows at all thread counts;
   its `size_label` is derived from the case name (or `unlabelled` when none is
   derived). Rows whose `(op, dtype, size_label, threads)` cell already exists
   are deduplicated against the known-size rows.
6. Cover every thread count that exists in the ok stage-2 rows of each
   op/dtype with a thread-fill row when the selected cells lack it (for
   example `lu` at 1T). Candidates come from all ok stage-2 suites of that
   op/dtype, preferring `cpu/perf_issues`, then any suite; this admits the two
   `cpu/overhead_smoke` 1T rows (`concatenate` and `mul`) as thread-fill rows,
   not as perf-issues representatives.
7. Convert units to milliseconds per suite: `cpu/cpu_ops` and
   `cpu/public_api` are ms; `cpu/perf_issues` is ns/op; `cpu/small_work`,
   `cpu/session_matrix` and `cpu/overhead_smoke` are ns; `cpu/latency` is
   us/op.
8. Apply the owner's decisions of 2027-01-01 (all marked `source=added`):
   - **a) 1T coverage.** For every covered op/dtype that has no 1T row in the
     frozen rows, add one 1T cell. At op level 36 of the 81 frozen-covered ops
     had no 1T row; across dtypes that is 47 op/dtype groups (ops with both
     f64 and c64 can lack 1T in one or both), so 47 rows are added. The added
     cell is unlabelled (`size_bucket=size_label=unlabelled`). After this
     addition every covered op has rows at 1, 4 and 8 threads.
   - **b) Paired cells for the computing ops without a frozen row.** For the
     18 computing ops among the 28 with no frozen row, add cells for
     `small`, `medium` and `large` (`size_bucket=size_label=<bucket>`) and for
     `f64` and `c64` where the op supports that dtype, at 1, 4 and 8 threads.
     `erfc` and `xlogy` are f64-only; `scale_complex` is c64-only; the other
     15 ops have both dtypes. That is 33 op/dtype pairs x 3 sizes x 3 threads =
     297 rows. One keepdims reduction (`reduce_sum_keepdims`) is enough for
     the keepdims family per the decision.

`size_label` is the selected shape label, or the case-derived label for a
`cpu/perf_issues` row. `size_bucket` is the rank bucket `small`/`medium`/`large`
for selected known sizes; for perf-issues and thread-fill rows it is
`unlabelled`, except when the case-derived `size_label` equals a selected
known-size shape for the same op/dtype (7 perf-issues rows), which carries that
shape's bucket (`small`). Added cells carry no frozen shape, so their
`size_label` is the bucket name (for b) or `unlabelled` (for a).

## Counts in this CSV

| Group | Frozen | Added a) | Added b) | Total |
| --- | ---: | ---: | ---: | ---: |
| Rows | **412** | 47 | 297 | **756** |
| Ops with rows | 81 (62 core, 19 linalg) | 44 | 18 | 99 (76 core, 23 linalg) |

Frozen rows by dtype: `f64` 288, `f32` 72, `c64` 46, `c32` 4, `f64->f32` 2.
Frozen rows by threads: 1T 65, 4T 176, 8T 171.
Frozen rows by size bucket: small 198, medium 29, large 69, unlabelled 116.
Frozen rows by suite: `cpu/public_api` 244, `cpu/perf_issues` 121,
`cpu/cpu_ops` 45, `cpu/overhead_smoke` 2. By origin: known sizes 289,
perf-issues representative 116, thread-fill 7. The cross-tab is:
`cpu/cpu_ops` 45 = 45 known; `cpu/public_api` 244 = 244 known;
`cpu/perf_issues` 121 = 116 perf-issues representative + 5 thread-fill;
`cpu/overhead_smoke` 2 = 2 thread-fill. The 7 thread-fill rows are the two
1T `overhead_smoke` rows (`concatenate`, `mul`), the four 4T `perf_issues`
rows for `dot_general`/`matmul` in c32 and f32, and the 1T `softmax` f64
`perf_issues` row.

Added rows (344 total: 47 from a, 297 from b) by dtype: `f64` 186,
`c64` 154, `f32` 3, `f64->f32` 1. By threads: 1T 146, 4T 99, 8T 99. By size
bucket: unlabelled 47, small 99, medium 99, large 99. All added rows have
blank frozen medians/units and blank frozen-inventory columns.

Total CSV (756 rows) by dtype: `f64` 474, `c64` 200, `f32` 75, `c32` 4,
`f64->f32` 3. By threads: 1T 211, 4T 275, 8T 270. By source: frozen 412,
added 344.

## Time estimate

The sum of the frozen selected medians is **2.607 s** at one pass (2,607.39 ms).
Repeated passes give approximately R=5 13.0 s, R=10 26.1 s, R=30 78.2 s,
before warmup/startup and data generation. Added rows have no frozen median
and do not contribute to this estimate.

## Gaps

- 28 of the 109 ops have no row in the frozen inventory:
  - core (24): `erfc`, `xlogy`, `convert`, `scale_real`, `scale_complex`,
    `stack`, `index_select`, `slice_axis`, `take_axis`, `take_rows`,
    `take_cols`, `take_block`, `dynamic_truncate`, `pad_to_match`,
    `reduce_sum_keepdims`, `reduce_mean_keepdims`, `reduce_max_keepdims`,
    `reduce_min_keepdims`, `reduce_prod_keepdims`, `expand_dims`, `squeeze`,
    `moveaxis`, `zeros_like`, `ones_like`;
  - linalg (4): `full_piv_lu`, `full_piv_lu_truncated`, `full_piv_lu_solve`,
    `outer`.
- After the added rows, 10 ops still have no row: the accepted-not-covered ops
  `expand_dims`, `squeeze`, `moveaxis`, `slice_axis`, `dynamic_truncate`,
  `ones_like`, and the four additional keepdims reductions
  (`reduce_mean_keepdims`, `reduce_max_keepdims`, `reduce_min_keepdims`,
  `reduce_prod_keepdims`) that are represented by the one
  `reduce_sum_keepdims` cell.
- Counting distinct `size_label` values per op across all dtypes, with
  `unlabelled` counted as one value, 58 of the 81 frozen-covered ops have fewer
  than 3 labels. Counting only labelled shapes (`size_label != unlabelled`,
  equivalently the non-empty frozen `shape` values), 65 of the 81 have fewer
  than 3.
- 36 of the 81 frozen-covered ops have no 1T row (47 op/dtype groups).
- 13 frozen-covered ops have both `f64` and `c64` rows.

## Difference from the expected verification numbers

The brief's expected verification numbers were 424 rows; 3,022 mapped rows;
f64 294, f32 72, c64 52, c32 4, f64->f32 2; 1T 75, 4T 177, 8T 172; sum of
medians 2.545 s; 63 of 81 ops with fewer than 3 size labels; 38 ops with no
1T row; 13 ops with both f64 and c64. This reproduction follows the method
above and yields 412 frozen rows; the difference is not a dropped frozen cell:
all selected shapes, thread counts, perf-issues representatives and
thread-fills are present. The delta is entirely f64/c64 (+6 f64, +6 c64) and
concentrated at 1T (+10), with one extra public-api shape pair (+1 at 4T and
+1 at 8T); f32 (72), c32 (4), f64->f32 (2), the 81 covered ops, the 28 missing
ops and the 13 ops with both f64 and c64 match. Under steps 4-6 the method
selects at most three shapes per op/dtype and one perf-issues representative
per op/dtype, so those 12 extra cells (10 extra 1T cells, mostly c64
perf-issues cells, plus one 4T/8T shape pair) are not selectable from the
frozen inventory without adding cells beyond the method; they appear to come
from a superset/earlier count rather than from omitting frozen cells. The
other count differences follow from the same row set and from how the gap
statistics are counted: 3,029 mapped rows vs 3,022 (the generic case-name
matcher also maps a few compound cases such as `chain_log1p_exp_mul` and
`prepared_mul_add`), sum of medians 2.607 s vs 2.545 s, fewer-than-3 labels
58 vs 63 under the CSV's `size_label` metric (with `unlabelled` counted as a
label; 65 if only labelled shapes are counted; the expected 63 matches neither
definition), and no-1T 36 vs 38 (ours counts the 36 op-level gaps in the frozen
rows). The frozen selection is reported as 412 rather than forced to 424.

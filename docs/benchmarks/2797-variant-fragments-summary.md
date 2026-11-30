# #2797 per-variant derived fragments: before/after

Host i9-13900HX (hybrid), P-cores. 1 thread: `taskset -c 2`; 8 threads: `taskset -c 0-7` with a pool of 8.
Release profile, one process per case, same harness as #2813 (`d3raw/d3_ad.rs.txt`, `d3raw/d3_svd.rs.txt`; cases and warm-up/sample counts as in
`2793-d3-end-to-end-summary.md`). Raw: `2797raw/*.csv`. 3 interleaved reps at 1 thread (all three revisions), 2 at 8 threads (main and #2797).
Three revisions: `6e8f333e` (pre-campaign, the base of #2813), `ee12a659` (main, the base of this PR) and `6be19fd6` (this PR's head).
`churn` = 11 exp/tanh ops on [2,2] whose sequence differs on every call (0 warm-up, every call a new structure).
`backward` = forward built outside the timer; `fwd+bwd` = tracked forward ops plus backward.


### threads=1 (median of per-run medians, us)

| case | mode | 6e8f333e (pre-campaign) | ee12a659 (main) | 6be19fd6 (#2797) | after/main | after/pre-campaign | spread main | spread after |
|---|---|---|---|---|---|---|---|---|
| tiny | backward | 30.0 | 26.4 | 17.8 | 0.677 | 0.595 | 26.2–26.7 | 17.8–18.1 |
| tiny | fwd+bwd | 39.9 | 35.5 | 27.3 | 0.767 | 0.684 | 35.4–35.9 | 27.2–27.4 |
| mlp | backward | 1069.8 | 657.5 | 589.0 | 0.896 | 0.551 | 656.6–660.1 | 586.3–589.9 |
| mlp | fwd+bwd | 1861.8 | 1146.9 | 1076.2 | 0.938 | 0.578 | 1146.5–1147.5 | 1073.4–1078.4 |
| chain | backward | 12648.3 | 11564.1 | 10433.4 | 0.902 | 0.825 | 11465.1–11631.9 | 10195.6–10481.0 |
| chain | fwd+bwd | 21292.3 | 17350.4 | 16393.9 | 0.945 | 0.770 | 17347.9–17505.7 | 16264.1–16494.6 |
| churn | backward | 1234.6 | 1222.1 | 126.9 | 0.104 | 0.103 | 1219.7–1226.6 | 126.3–128.2 |
| churn | fwd+bwd | 1168.2 | 1158.2 | 161.1 | 0.139 | 0.138 | 1151.3–1159.2 | 159.8–161.9 |
| svd64 | backward | 625.7 | 616.6 | 604.6 | 0.981 | 0.966 | 616.1–618.7 | 604.3–606.8 |
| svd64 | fwd+bwd | 1407.9 | 1391.6 | 1372.1 | 0.986 | 0.975 | 1390.8–1397.2 | 1368.8–1373.2 |
| svd512 | backward | 124739.4 | 124440.9 | 123928.5 | 0.996 | 0.993 | 124140.9–124648.9 | 123447.1–124126.4 |
| svd512 | fwd+bwd | 228419.7 | 226772.0 | 226317.5 | 0.998 | 0.991 | 226053.9–226903.6 | 226003.4–226317.9 |

### threads=8 (median of per-run medians, us)

| case | mode | ee12a659 (main) | 6be19fd6 (#2797) | after/main | after/pre-campaign | spread main | spread after |
|---|---|---|---|---|---|---|---|
| tiny | backward | 29.1 | 19.3 | 0.661 | - | 28.9–29.4 | 19.2–19.3 |
| tiny | fwd+bwd | 39.0 | 29.9 | 0.766 | - | 38.8–39.2 | 29.7–30.1 |
| mlp | backward | 296.2 | 234.5 | 0.792 | - | 295.3–297.1 | 233.6–235.5 |
| mlp | fwd+bwd | 482.3 | 417.4 | 0.866 | - | 481.6–483.0 | 416.9–418.0 |
| chain | backward | 2048.1 | 1413.2 | 0.690 | - | 2044.4–2051.8 | 1405.5–1420.9 |
| chain | fwd+bwd | 2987.3 | 2315.1 | 0.775 | - | 2987.2–2987.5 | 2312.0–2318.2 |
| churn | backward | 1321.0 | 144.5 | 0.109 | - | 1318.9–1323.2 | 143.2–145.8 |
| churn | fwd+bwd | 1243.9 | 181.9 | 0.146 | - | 1243.6–1244.2 | 180.6–183.3 |
| svd64 | backward | 789.1 | 767.9 | 0.973 | - | 788.2–790.0 | 766.2–769.6 |
| svd64 | fwd+bwd | 1584.6 | 1557.6 | 0.983 | - | 1578.7–1590.5 | 1557.3–1557.8 |
| svd512 | backward | 19805.7 | 19553.5 | 0.987 | - | 19768.6–19842.9 | 19499.1–19607.9 |
| svd512 | fwd+bwd | 124187.6 | 123603.9 | 0.995 | - | 123890.4–124484.8 | 123414.4–123793.3 |

## First use per variant (1 thread, median of 30 fresh runtimes)

`first` = the first backward on a fresh `EagerRuntime` (empty variant table and prepared caches); `second` = the same graph again. `first - second` is what the first sighting costs.
Raw: `2797raw/first-use-*.txt`; harness `2797raw/d3_first_use.rs.txt`. Each graph is one node plus the final `reduce_sum` (the SVD graph has six nodes).

| graph | variants | main first (us) | main first-second (us) | #2797 first (us) | #2797 first-second (us) |
|---|---|---|---|---|---|
| `reduce_sum[64]` | 1 | 68.1 | 38.8 | 70.6 | 57.2 |
| `exp[64]` | 2 | 114.2 | 85.4 | 147.8 | 124.1 |
| `tanh[64]` | 2 | 191.6 | 154.6 | 238.2 | 206.2 |
| `add[64]+[64]` | 2 | 161.9 | 124.1 | 184.5 | 154.9 |
| `mul[64]*[64]` | 2 | 207.8 | 166.2 | 238.8 | 206.3 |
| `matmul[64,64]` | 2 | 311.3 | 203.4 | 320.5 | 230.5 |
| `svd[64,64] (3 sums, 2 adds)` | 6 | 2410.7 | 1746.9 | 2614.6 | 1968.4 |

## Reading

- The changing-structure backward (`churn`) is where per-variant fragments help. Its graph is new on every call but its variants (exp and tanh on a rank-2 f32 input, plus `reduce_sum`) are not, so after the first sighting no call derives, transforms, lowers or prepares anything. #2813 recorded 0.99 against the pre-campaign base; it is 0.104 against main and 0.103 against the pre-campaign base (backward alone, 1 thread; 0.109 at 8 threads against main).
- MLP and SVD, the acceptance floor from #2813 (MLP 0.62, SVD 0.99/1.00 against the pre-campaign base), do not regress: MLP 0.551, SVD64 0.966, SVD512 0.993 (backward alone, 1 thread); fwd+bwd 0.578, 0.975, 0.991.
- The price is paid once per variant, and for a graph seen exactly once it is **higher** than the old whole-program first use in every row above: +18 to +52 us for graphs of one or two variants (+13% to +47%), +221 us (+13%) for the six-node SVD graph. The old path derived one program for the whole graph; this one derives, lowers and prepares a program per node variant. A process that runs each graph once pays this and gets no reuse back.
- The benchmark graphs have no extent-1 axis and no concatenate/pad/slice, so none of them is shape-keyed; a graph that does have them pays a derivation per distinct shape (LRU-bounded, see `crates/tenferro-ad/src/eager/variants.rs`).

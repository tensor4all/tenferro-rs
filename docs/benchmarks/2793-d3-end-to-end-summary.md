# #2793 D3 end-to-end cases: main `adcc6fa0` vs pre-campaign `6e8f333e`

Host i9-13900HX (hybrid), P-cores (CPUs 0-7). 1 thread: `taskset -c 2`; 8 threads: `taskset -c 0-7` with `CpuEngine` pool of 8.
Release profile, one process per case and mode set, warm-up and sample counts below (per run: median of N samples after W warm-ups).
3 repeated runs at 1 thread, 2 at 8 threads, base and main interleaved. Raw: `d3raw/*.csv`; harness sources `d3raw/*.rs.txt`; scripts `d3raw/*.sh`.
`backward`: forward built outside the timer, backward timed. `fwd+bwd`: forward ops on tracked leaves (recording) plus backward timed; leaf creation outside the timer.
Cases: tiny `sum(x+c)` f32 [2,2]; MLP `sum(((xW1)W2)W3)` f32 x[128,784] const, W1[784,128] W2[128,64] W3[64,10] (the #2774 reproducer);
chain `sum(tanh(exp(x*x+c)))` f32 [1<<20]; churn = 11 exp/tanh ops on [2,2] whose sequence differs on every call (bits of the call index; 0 warm-up, every call a new structure);
SVD f64 [64,64] and [512,512], loss `sum(u)+sum(s)+sum(vh)`, so all three outputs are differentiated.
"cold first backward" = the first backward in a fresh process/runtime (includes transform, compile, prepare of that program).


### threads=1 (median of per-run medians; reps=3); us

| case | mode | base 6e8f333e | main adcc6fa0 | main/base | spread base | spread main | cold first backward base→main |
|---|---|---|---|---|---|---|---|
| tiny | backward | 29.6 | 26.4 | 0.893 | 29.5–29.8 | 26.4–26.5 | 540→526 |
| tiny | fwd+bwd | 39.6 | 35.6 | 0.900 | 39.2–39.9 | 35.4–35.7 | n/a (same runtime, already warm) |
| mlp | backward | 1066.4 | 658.8 | 0.618 | 1065.3–1067.2 | 654.8–659.0 | 2479→2062 |
| mlp | fwd+bwd | 1861.0 | 1147.1 | 0.616 | 1855.7–1872.9 | 1143.6–1148.5 | n/a (same runtime, already warm) |
| chain | backward | 12634.0 | 11788.2 | 0.933 | 12608.6–12881.9 | 11516.8–11814.0 | 23880→21451 |
| chain | fwd+bwd | 21176.8 | 17546.1 | 0.829 | 21151.8–21457.2 | 17280.3–17582.8 | n/a (same runtime, already warm) |
| churn | backward | 1236.0 | 1228.3 | 0.994 | 1234.2–1240.0 | 1227.3–1236.4 | 1924→1918 |
| churn | fwd+bwd | 1168.5 | 1163.0 | 0.995 | 1163.4–1170.1 | 1160.5–1166.1 | n/a (same runtime, already warm) |
| svd64 | backward | 625.3 | 617.7 | 0.988 | 622.5–626.3 | 617.1–621.1 | 4009→3995 |
| svd64 | fwd+bwd | 1409.2 | 1397.7 | 0.992 | 1403.9–1409.6 | 1388.5–1399.5 | n/a (same runtime, already warm) |
| svd512 | backward | 124539.9 | 124359.3 | 0.999 | 124139.9–124745.3 | 124276.1–124428.9 | 138154→138679 |
| svd512 | fwd+bwd | 227475.7 | 226861.1 | 0.997 | 226222.7–227764.4 | 225984.4–227267.5 | n/a (same runtime, already warm) |

samples/warm-up per case: {'tiny': ('200', '2000'), 'mlp': ('100', '1000'), 'chain': ('5', '60'), 'churn': ('0', '400'), 'svd64': ('50', '500'), 'svd512': ('3', '15')}

### threads=8 (median of per-run medians; reps=2); us

| case | mode | base 6e8f333e | main adcc6fa0 | main/base | spread base | spread main | cold first backward base→main |
|---|---|---|---|---|---|---|---|
| tiny | backward | 32.4 | 28.9 | 0.892 | 32.2–32.7 | 28.9–28.9 | 563→550 |
| tiny | fwd+bwd | 43.5 | 39.1 | 0.899 | 43.2–43.8 | 39.0–39.2 | n/a (same runtime, already warm) |
| mlp | backward | 574.2 | 295.6 | 0.515 | 573.9–574.5 | 295.0–296.1 | 2005→1644 |
| mlp | fwd+bwd | 991.3 | 482.3 | 0.487 | 991.0–991.6 | 481.5–483.1 | n/a (same runtime, already warm) |
| chain | backward | 2589.9 | 2058.5 | 0.795 | 2585.2–2594.6 | 2055.7–2061.4 | 6327→4356 |
| chain | fwd+bwd | 14134.8 | 3002.4 | 0.212 | 14129.2–14140.4 | 3001.0–3003.9 | n/a (same runtime, already warm) |
| churn | backward | 1330.7 | 1321.4 | 0.993 | 1324.8–1336.6 | 1319.9–1323.0 | 2010→1990 |
| churn | fwd+bwd | 1254.7 | 1245.8 | 0.993 | 1254.4–1254.9 | 1244.0–1247.5 | n/a (same runtime, already warm) |
| svd64 | backward | 799.3 | 786.8 | 0.984 | 791.5–807.1 | 786.7–786.9 | 4326→4306 |
| svd64 | fwd+bwd | 1608.5 | 1584.2 | 0.985 | 1602.6–1614.5 | 1578.6–1589.9 | n/a (same runtime, already warm) |
| svd512 | backward | 19966.7 | 19762.2 | 0.990 | 19928.5–20004.9 | 19742.4–19782.0 | 27799→27701 |
| svd512 | fwd+bwd | 124206.3 | 123991.5 | 0.998 | 123848.7–124563.9 | 123445.9–124537.1 | n/a (same runtime, already warm) |

samples/warm-up per case: {'tiny': ('200', '2000'), 'mlp': ('100', '1000'), 'chain': ('5', '60'), 'churn': ('0', '400'), 'svd64': ('50', '500'), 'svd512': ('3', '15')}

## Not measured / limits
- **#2797 (per-node derivative programs, variant table, fused per-rule blocks) is open and not implemented.** Section 7's gate compares that path to the current warm VJP, so it cannot be evaluated yet. The numbers here are the merged machinery (#2803 #2804 #2805 #2806 #2811 etc.) against `6e8f333e`; both sides run the whole-journal replay path. No per-variant first-use cost exists to report; the cold-first column is the first-use price of the replay path.
- **Recording hash:** I found none computed while recording in `crates/tenferro-ad/src/eager.rs` (only `semantic_fingerprint` of the replayed program; #2785 was dropped). `fwd+bwd` therefore contains no record-time hash.
- **Fusion count (chain):** `chain-fusion-count.txt` is read from a `Prepared` built from `semantic_vjp` of the same graph (x active), not from the eager runtime's own prepared program (not exposed): 1 elementwise region covering 5 instructions, 1 fused execution, 0 fallbacks, 8 commands. It is a whole-backward fused region, not a per-node block.
- The `fwd+bwd` cold column is not meaningful (same runtime already warm from the backward-only phase).
- Different host from the campaign's M2 numbers in #2774; compare ratios, not absolutes.

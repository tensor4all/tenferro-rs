# #2830 backward/JVP node loop through `run_cached`

Host: AMD Ryzen AI 9 HX 470 (24 logical CPUs), release. Base = `origin/main` (does not include #2829's snapshot table, so the
8-thread absolute numbers are higher than #2829's 8.58; the comparison is base vs this change on the same host).
Harness: `crates/tenferro-ad/tests/node_cost.rs` (200-node `sin` chain + `reduce_sum`, warm backward, mean of 3 rounds;
counting global allocator, 1 thread, backward phase only). Raw: `2830raw/node_cost_{base,lean}.txt`, D3 CSVs `2830raw/{main,lean}-t*-r*.csv`
(harness `d3raw/d3_ad.rs.txt`, `d3_svd.rs.txt`, 3 interleaved reps at 1 thread pinned to cpu 2, 2 at 8 threads on cpus 0-7).

| | base | `run_cached` | delta |
|---|---|---|---|
| 1 thread, µs/node | 7.96 | 7.15 | -0.81 (-10%) |
| 8 threads shared runtime, µs/node | 12.20 | 11.32 | -0.88 (-7%) |
| allocations/node | 20.62 | 17.62 | -3.00 |
| bytes/node | 8765 | 8653 | -112 |

Gradient of the chain is bit-identical (same printed `f64` vector; `warm_backward_gradient_is_deterministic`).

D3 floor, lean / main (median of per-run medians): mlp backward 0.997 (t1) 0.983 (t8); svd64 backward 0.973 / 0.978; svd512 backward 0.999 / 1.004;
tiny backward 0.907 / 0.915. Nothing is slower beyond noise, so the published ratios against the pre-campaign revision
(mlp 0.551, svd64 0.966, svd512 0.993, see `2797-variant-fragments-summary.md`) hold.

## What is left in the node (17.6 allocations/node)

From a throwaway backtrace-bucketing allocator (not committed), roughly 14 of 17.6 are inside `run_cached` + `into_tensor`:
4 for the immediate event domain (driver `Arc`, run `Box`, `Box<[Run;1]>`, ready token), the input `to_vec`, the slot vector,
the output vector, the `into_tensor` collect, and a few per-instruction vectors; the other ~4 are the plan phase
(`Vec<bool>` activity masks x2, `reads`/`taken`/`results` vectors). The event-domain objects and the consumed input `Vec` belong to
the run design (`execute_scheduled_slots_into` takes `Vec<TensorRead>` by value), so removing them is a runtime design change, not a hoist.

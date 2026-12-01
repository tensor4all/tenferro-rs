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

## After rebase onto #2829 (`bf302fd5`)

#2829 changed the same loop bodies: the fragment consult is now `local_prepared.get(..)` returning a borrowed `&Prepared` from the
`Snapshot`. The only conflict was those two call sites in `eager/variants.rs` (backward and JVP). Resolution keeps #2829's
`local_prepared.get` borrow and this PR's `run_prepared_proved_on` (`run_cached`) call. #2829 did not remove the need for `run_cached`:
it changed how the prepared plan is found, not how it is dispatched, so no call site was dropped.

Same host and session, `main` (= #2829) vs this branch, alternating, 2 passes x 3 rounds (`2830raw/node_cost_rebased_pairs.txt`):

| | main (#2829) | rebased PR | delta |
|---|---|---|---|
| 1 thread, µs/node | 7.86-7.96 (7.93) | 7.13-7.19 (7.16) | -0.77 (-10%) |
| 8 threads shared, µs/node | 11.13-11.60 (11.50) | 10.40-10.76 (10.57) | -0.93 (-8%) |
| allocations/node | 20.68 | 17.68 | -3.00 |
| bytes/node | 8795 | 8683 | -112 |

The 7.73 / 8.58 quoted for #2829 and the 7.15 / 11.32 of the pre-rebase PR came from other sessions; the figures in this table are the only
ones taken back to back on one host state. Allocations went 17.62 -> 17.68 (+0.06/node, from #2829's snapshot borrow), so ~17.7 not 17.6.
Gradient of the chain is bit-identical to main (same printed `f64` vector).

D3 backward, median of per-run medians, rebased / main (1 thread pinned cpu 2, 3 reps; 8 threads cpus 0-7, 2 reps;
`2830raw/d3_rebased_t{1,8}.txt`, `d3_ad`/`d3_svd` harness from `d3raw`): mlp 0.995 (t1) 0.968 (t8); svd64 0.977 / 0.975;
svd512 0.995 / 1.011 (noise). Nothing is slower beyond noise, so the published floor (mlp 0.551, svd64 0.966, svd512 0.993) holds.

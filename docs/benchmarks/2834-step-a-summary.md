# #2834 step A: per-node buffers on the engine

Implements step A of `docs/design/node-buffers-on-the-engine-2834.md`: engine-held driver `Arc`, inline single run,
driver-held ready token, no input `to_vec`. Base: `origin/main` at `e43073b3`. Host `minisforum`
(different from the issue's host: compare ratios, not absolutes). Raw per-run output: `2834raw/`.

## node_cost (200-node `sin` chain, counting allocator, backward, mean of 3 rounds, A/B interleaved x3)

| | main | step A |
| --- | --- | --- |
| allocations/node | 17.68 | **13.69** (target <= 13.7) |
| bytes/node | 8683 | 7172 |
| µs/node, 1 thread | 4.60-4.64 | 4.40-4.46 |
| µs/node, 8 threads shared | 6.04-6.26 | 5.38-5.84 |
| gradient | `[0.05274850989718443, 0.012650142358062133, 0.004523485147900727]` | bit-identical |

## D3 backward median µs (`d3raw` harness, 3 reps t1 pinned cpu 2, 2 reps t8; step A / main)

| case | t1 | t8 |
| --- | --- | --- |
| MLP | 236.7 / 235.4 (x1.006) | 118.1 / 119.5 (x0.988) |
| SVD64 | 240.7 / 241.8 (x0.996) | 277.0 / 279.0 (x0.993) |
| SVD512 | 44709 / 44722 (x1.000) | 7510 / 7470 (x1.005) |

The campaign floor (0.551 / 0.966 / 0.993) is against the pre-campaign base, so an unchanged floor means a
ratio of ~1.0 against main here. MLP at one thread is 0.6% above main, the one case beyond its ~0.1% run spread; it is
the opposite sign at 8 threads and the node loop itself is 4% faster, so it is reported, not explained.

## Not done: step B

The slot vector (`RunSlots::staged`) and the run `Box` stay per call. Step B needs `ExecutionEngine::run_scratch`, a
trait contract change plus an `unsafe` lifetime-erased vector, which the note leaves to a maintainer. Step A met its
bound without it. Signature, unchanged from the note:

```rust
pub trait ExecutionEngine: Engine {
    fn run_scratch(&mut self) -> &mut RunScratch; // opaque, lifetime-free, empty between calls
}
```

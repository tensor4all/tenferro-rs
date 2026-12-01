# #2834 step A: per-node buffers on the engine

Implements step A of `docs/design/node-buffers-on-the-engine-2834.md`: engine-held driver `Arc`, inline single run,
driver-held ready token, no input `to_vec`. Base: `origin/main` at `e43073b3`. Host `EVO-X2`
(different from the issue's host: compare ratios, not absolutes). Raw output: `2834raw/` (`node_cost_main_e43073b3.txt`, `node_cost_step-a_c54180ff.txt`, `{main,new}-t*-r*.csv`). The `node_cost` captures record label, rev and host only and are **not CPU-pinned** (libtest `--test-threads=1` is not pinning; the 8-thread row uses the whole machine) and the observer shared the host. Only the D3 CSVs record `taskset=`. The node_cost runs are 5 interleaved main/step A runs (3 rounds each), captured at the head's own build.

## node_cost (200-node `sin` chain, counting allocator, backward, mean of 3 rounds, 5 runs each, interleaved main/step A)

| | main | step A |
| --- | --- | --- |
| allocations/node | 17.68 | **13.69** (target <= 13.7) |
| bytes/node | 8683 | 7172 |
| µs/node, 1 thread | 4.614-4.674 | 4.429-4.498 |
| µs/node, 8 threads shared | 6.203-6.502 | 5.471-6.641 (overlaps main) |
| gradient | `[0.05274850989718443, 0.012650142358062133, 0.004523485147900727]` | bit-identical |

## D3 backward µs, mean of the per-rep medians (`docs/benchmarks/d3raw/d3_ad.rs.txt` and `d3_svd.rs.txt`, built as examples of `tenferro-linalg --features autodiff`; 3 reps t1 pinned cpu 2, 2 reps t8; step A / main)

| case | t1 | t8 |
| --- | --- | --- |
| MLP | 236.7 / 235.4 (x1.006) | 118.1 / 119.5 (x0.988) |
| SVD64 | 240.7 / 241.8 (x0.996) | 277.0 / 279.0 (x0.993) |
| SVD512 | 44709 / 44722 (x1.000) | 7510 / 7470 (x1.005) |

The t8 cells are 2 reps each, so the x0.988 "faster" for MLP rests on two samples.

The campaign floor (0.551 / 0.966 / 0.993) is against the pre-campaign base, so an unchanged floor means a
ratio of ~1.0 against main here.

**The note's criterion ("no case slower beyond noise") is NOT met for MLP at one thread:** it is 0.6% above main
against a ~0.1% run spread. SVD512 at 8 threads is +0.5% (x1.005, 2 reps), which is within its rep-to-rep spread (0.37% main, 0.47% step A). The
`fwd+bwd` rows in the CSVs, not tabulated above, move the same way: mean µs main -> step A, MLP t1 419.0 -> 422.1
(x1.007), t8 217.2 -> 215.7; SVD64 t1 602.9 -> 600.0, t8 645.3 -> 640.3; SVD512 t1 94102 -> 94264 (x1.002), t8 24864 -> 24999
(x1.005). The others are within noise or faster. The sign flips at 8 threads (x0.988) and the node
loop itself is 4% faster, so the likely reading is layout/cache noise, but that is a guess, not a measurement.

## Caveats

- The 1-thread µs gap (about 4%) separates cleanly; the 8-thread step A range overlaps main's (one noisy run), so no 8-thread µs claim is made beyond "not slower" on the median runs. The D3 CSVs were captured interleaved per rep; the earlier `aa23bfc0` node_cost captures were replaced by these.
- On an engine that takes the default `ExecutionEngine::event_domain_driver` (a fresh driver per call), a non-coalescing run now allocates the ready token eagerly in `begin_run`, one allocation main did not pay. `CpuEngine`/`RecordingEngine` are unaffected; `CudaEngine` still builds its driver per call.
- **Acceptance status:** allocations met; gradient bit-identical; residual audit passes; re-entry `compile_fail` present. The D3 "no case slower beyond noise" criterion is **not met** for MLP t1 (+0.6%, disjoint from main's reps) and step A is therefore not closed as passing on D3 until a maintainer waives it or it is explained.
- The D3 t8 cells record `taskset=0-7` only: no L3 topology or observer placement was recorded.
- `ImmediateEventDomainDriver` was a public `Copy` unit struct and now carries the token, so it is no longer `Copy` and
  `ImmediateEventDomainDriver` is not a value expression any more (`::new()` and `Default` still work). This is the one
  public change, and it follows the note's "driver holds a `OnceLock`".
- The driver caches one `(domain, token)`. A driver that serves a second `EventDomainId` falls back to the old per-run
  lazy token for it, so 13.69 is the single-domain case the harness measures.
- `CudaEngine` still builds its driver per call; only `CpuEngine` (and `RecordingEngine`, by delegation) holds one.
- The `bytes/node` figure is the harness's, not re-derived per site.

## Not done: step B

The slot vector (`RunSlots::staged`) and the run `Box` stay per call. Step B needs `ExecutionEngine::run_scratch`, a
trait contract change plus an `unsafe` lifetime-erased vector, which the note leaves to a maintainer. Step A met its
bound without it. Signature, unchanged from the note:

```rust
pub trait ExecutionEngine: Engine {
    fn run_scratch(&mut self) -> &mut RunScratch; // opaque, lifetime-free, empty between calls
}
```

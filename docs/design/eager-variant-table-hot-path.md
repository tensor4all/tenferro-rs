# Eager Variant Table: No Shared Writes Per Node

## Status

Proposed for [#2826](https://github.com/tensor4all/tenferro-rs/issues/2826). **Not implemented.** This note is
the strategy only. The change is about 150–200 lines in `crates/tenferro-ad/src/eager/variants.rs` plus tests,
more than a handful, so it lands in its own PR after the maintainer accepts this note. Code described as current
is `origin/main` at `71fa8d5e`.

**Criterion (maintainer).** Per-node cost comparable to C++ eager: **≤ 3 µs/node at 1 thread**; **8 threads no
slower than 1 thread**; **0 table consults on the hot path**; a written upper bound on re-derivation. The design
must state where it breaks as the graph, the variants, the threads and the plan lifetime grow. **Finding:** this
design is necessary for the 8-thread criterion but does not meet it alone, and it does not reach 3 µs. The
[floor](#floor-against-the-target) section gives the numbers.

## Which concurrency, measured

#2820's "8 threads" was never labelled. Two readings need different fixes: **(a)** one backward on an engine with
an 8-thread pool, or **(b)** 8 backwards at once on one `EagerRuntime`. Instrumentation (thread ids calling
`fragment_for`, backwards in flight, `Mutex` wait), host AMD Ryzen AI 9 HX 470, release, 200-node `sin` chain
plus `reduce_sum`, 3 runs. Raw data and patch: `docs/benchmarks/2826raw/`.

| Configuration | µs/node | Threads calling `fragment_for` | Backwards in flight |
|---|---|---|---|
| 1 thread, serial engine | 8.24 | 1 | 1 |
| **#2820's harness, 8 threads: (b)**, one shared runtime | **10.13** | 8 | 8 |
| (b) control: 8 threads, **8 separate runtimes** | **8.39** | — | 1 each |
| (a) one backward, 8-thread pool engine | 8.90 | 1 | 1 |

- **#2820's number is (b).** The harness spawns 8 threads, each running its own backward against one runtime.
- **(b) is caused entirely by shared runtime state.** The same work on unshared runtimes costs 8.39 vs 8.24 (+2%,
  so clock and L3 explain nothing more). Of the +1.9 µs/node: `fragment_for` +0.30 (lock wait +0.14),
  `prepared_for` (memo lock) +0.25, `run_prepared_on` +0.60, binding and accumulation +0.12, setup +0.07, and
  outside `backward_by_variants` +0.6. **The table and memo are ~0.55 µs (29%) of it.**
- **(a) does not involve the table.** Lock wait stays at the timer floor (62 ns). The +0.65 µs/node is in
  `run_prepared_on`, from entering the pool for a 3-element kernel.

**We guard (b)**, concurrent backwards on one runtime. That is the configuration measured and the one the
soundness constraint is about. This note makes no claim about (a); its cost is pool dispatch and belongs to a
separate issue.

## Floor against the target

Per-node cost at 1 thread, by component (same runs, timer overhead ~20–30 ns per timer included):

| Component | ns/node | Share | After this design |
|---|---|---|---|
| `run_prepared_on` (`Runtime::run` + output wrap) | 5,050 | 63% | unchanged |
| Binding and accumulation in the execution loop | 1,480 | 18% | unchanged |
| Plan loop (key build, masks, checks) | 380 | 5% | unchanged |
| `fragment_for` (lock, LRU, `Arc`) | 320 | 4% | → key build + one probe (~100–150) |
| `prepared_for` (memo lock, signature match) | 520 | 6% | → plan-local check (~100) |
| Setup (`post_order`, saved residuals) | 320 | 4% | unchanged |
| **Total** | **8,070** | | **≈ 7,500** |

**The floor after this design is ≈ 7.5 µs/node on this host (≈ 5.0 scaled to #2820's EPYC 5.3 baseline).**
`run_prepared_on` alone (5.05) is above 3 µs. Reaching 3 µs needs the lean run entry
([#2796](https://github.com/tensor4all/tenferro-rs/issues/2796), its own estimate ~1.5 µs plus 0.25 µs per
instruction) **and** cutting the binding (1.48). The table is not on that path. For 8 threads in (b), this design
removes ~0.55 of the +1.9 µs. The remaining ~1.3 µs comes from shared state that this design does not touch, in
`Runtime::run` and outside `backward_by_variants`. It must be found before "8 threads no slower" can be
promised.

## Design

**The table publishes an immutable snapshot. Each backward takes it once and borrows from it**, so the table
belongs to the backward for its duration. This is the "table on the plan side, independent per backward" shape
that (b) calls for.

```text
VariantTable (behind the existing Mutex; writers only)
  current: Arc<Snapshot>             Snapshot = HashMap<Arc<VariantKey>, TableEntry>   (never mutated once shared)
  order:   VecDeque<Arc<VariantKey>> insertion order, for eviction
  limit, stats                       (unchanged meaning)
```

1. **Per backward:** lock once, `Arc::clone(&table.current)`, unlock.
2. **Per node (plan):** build the `VariantKey` as today, then `snapshot.get(&key)`, a read of memory that no thread
   writes. There is no lock, no recency write and no refcount write. On a hit, `PlannedNode` holds
   `&'s VariantFragment`. On a miss, derive outside any lock as today. The plan owns that fragment
   (`FragmentRef::{Shared(&'s _), Owned(Arc<_>)}`) and queues the entry. `NeedsShapes` and `Unsupported` work as
   now, inside the snapshot.
3. **Per backward with misses:** lock once and publish all queued entries. `Arc::make_mut` mutates in place when
   no backward holds the snapshot; otherwise it copies the map (refcount increments only, because keys are
   `Arc`). Evict from the front of `order` while `len > limit`.
4. **Per node (execution): a load and a call.** The `Prepared` memo follows the same rule. A plan-local
   `(fragment ptr, InputSignature, Arc<Prepared>)` list is checked first, so the memo mutex is taken once per
   distinct (variant, signature) per backward.
5. **Accounting:** hits and misses are summed locally and added under the per-backward lock, so `cache_stats()`
   keeps its fields and meaning. The #2819 counter at `VariantTable::get` (a locked consult) reads **0** per
   warm backward. A test-only `probes` counter reports the snapshot reads.

**Q1. What is carried:** a **borrow** `&VariantFragment` out of the backward's `Arc<Snapshot>`. Not a per-node
`Arc`: that is a refcount write on a shared line (334 ns at 8 threads, D3). Not a slab index: reusing slot *i*
while a thread holds *i* needs reclamation machinery.

**Q2. Lifetime without a lock:** the plan owns its snapshot, and a shared snapshot is never mutated, so eviction
and `clear_caches` affect only later snapshots. When A and B execute a fragment while C evicts it, the old map and
the fragment are freed after the last of A and B finishes. The borrow checker enforces this, with no `unsafe` and
no generation counter. The epoch is already in `VariantKey`.

**Q3. Eviction without recency:** **FIFO, run only at publish.** `clear_caches` publishes an empty snapshot and
resets stats as today. In-flight backwards finish on their old snapshot, as they finish on their `Arc` clones
today.

**Re-derivation upper bound:**
- While the working set W ≤ `limit` (4096), each variant is derived **once** per `clear_caches` and epoch. When T
  backwards miss the same new variant at the same moment, it is derived at most T times; the same is true today.
- When W > 4096: re-derivations ≤ evictions ≤ insertions − 4096. A variant still in use is re-derived once per
  4096 insertions, so the amortized cost is `H·c/4096` first uses per backward (H variants in use, c new variants
  per backward). For example, H = 300 and c = 1 give ≈ 4 µs per backward.

## Scaling: where it breaks

| Axis | Per-node hot path | Breaks at (numbers) |
|---|---|---|
| 1. Nodes N (17 → 1,000+) | Key build and one private probe per node; no shared write. 1 lock and 1 `Arc` per backward. | Does not break. The key build (op clone, boxed signature) plus SipHash costs ~100–150 ns/node, constant. |
| 2. Variants V (5 → hundreds → 4096) | O(1) probe; no recency list. | The map is ~V × 200 B. One extra cache miss (~50–100 ns) per probe once it outgrows L2, around V ≈ 2,000 (estimate). |
| 3. Concurrent backwards T, case (b) | No shared mutable state per node from the table. Per backward: one contended lock plus `Arc` (1.33 µs at 8 threads on this host, measured). | Adds ≤ 1.33 µs ÷ N per node: +17% for a 1-node backward, +1% at N = 17. The lock saturates (≈ 0.17 µs of serialized hold per acquisition) only when **T ≳ 48·N** (64 threads: 1-node backwards). **Not fixed by this design:** the other ~1.3 µs/node of (b) shared state in `Runtime::run` and the backward entry. |
| 4. Re-derivation | Zero after first use while W ≤ 4096. A miss returns to the plan at first-use cost (~28–57 µs). | **W > 4096 with cyclic reuse** misses every time under FIFO, as under LRU: ~5 µs/node becomes ~60 µs/node. A shared publish copy adds ~10 ns × V ≈ 40 µs per missing backward at V = 4096 (estimate). Only shape-keyed variants and open attributes can grow W that far; the remedy is a larger `limit`. |
| 5. Plan lifetime | Plans are per backward and never shared; they cannot outlive their snapshot (borrow-checked). | A future persisted plan would pin one snapshot each and keep pre-`clear_caches` fragments until rebuilt. That changes what `clear_caches` frees, so it must be decided then. |

## Rejected alternatives

| Alternative | Reason |
|---|---|
| Cheaper lock (spin, `parking_lot`) | The contended cost is moving the lock word's line between cores, which any lock has. The LRU write and the `Arc` refcount stay. |
| `RwLock` | Readers CAS the reader count: 1,664 ns at 8 threads, worse than `Mutex` (D3). `LruCache::get` needs `&mut` anyway. |
| Sharding | (b) contends on *one* variant, which is one shard. Adds a layer and gains nothing where it hurts. |
| Per-thread entry caches | Memory grows with threads × 4096. `clear_caches` must reach every thread. Each thread re-derives, or a shared table backs the caches, which brings the lookup back. |
| Approximate LRU (sampled timestamps) | Still a store per read on the hot entry's line. |
| CLOCK | Viable, since with test-before-set a read writes only after a sweep. FIFO's bound suffices at 4096 and keeps reads write-free. CLOCK is the fallback if the churn measurement shows variants still in use being re-derived. |
| Freeze after warm-up | Eager has no warm-up boundary. A late variant needs a second path. `clear_caches` must unfreeze. |
| Lock once per backward, keep exact LRU | A small patch, but reads still write recency, plus one `Arc` per distinct variant. A stepping stone only. |
| Resolve at record time (#2797 / D3 wording) | Activity masks are known only at backward. Predicting them either promotes one variant to another (#2785) or needs a fallback lookup. It moves the probe into the forward pass rather than removing it. |
| Slab index + generation | Slot reuse needs epoch-based reclamation. `Arc`s in the slots bring the refcount write back. |

## What breaks if the design is wrong

- A stale snapshot misses a variant that another thread has just published: it is derived twice, and the result is
  the same, because derivation is a pure function of the key.
- FIFO evicts a variant still in use: one re-derivation, within the bound above.
- The publish copy is O(V).

All three only make a first use slower. **A wrong result needs `VariantKey` equality to be wrong, and the key is
unchanged. A use-after-free needs `unsafe`, and the implementation is forbidden to use it.**

## Acceptance (written before implementation)

Hosts: this host and #2820's EPYC 7713P. Measure with `env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS` and the
`docs/benchmarks/2826raw/instrumentation.patch.txt` harness.

1. **Counters (warm 17-node backward):** locked table consults **0**; table mutex **1 per backward**, 0 per node;
   memo mutex **= distinct (variant, signature) pairs** (2, not 17); snapshot probes = 17, reported. The same for
   `jvp_by_variants`.
2. **(b), the part this design owns:** the 8-thread − 1-thread delta of `fragment_for` + `prepared_for` is
   **≤ 0.05 µs/node** (today 0.55). Also reported: whole-backward µs/node for 1 thread, 8 threads shared, and
   8 threads on separate runtimes. The program goal, shared ≤ separate within noise, is reported with the
   remaining gap per component; it is **not claimed** by this design.
3. **1 thread:** µs/node is reported against the 3 µs goal with the component table above. The expected value is
   ≈ 7.5 on this host (≈ 5.0 on the EPYC). Anything above that is a regression in this change.
4. **Scaling (reported):** N = 17, 200 and 1,000; T = 1, 8 and 32 in (b); V pre-filled to 6, 500 and 4096. The
   per-node table cost must not grow beyond the row 2 bound.
5. **First use:** `reduce_sum` first use ≤ 57.2 µs + 5%, both on an empty table and at V = 4096 while another
   thread holds the snapshot. Re-derivation counts are asserted under a forced `set_limit_for_test` (an evicted
   variant re-derives exactly once).
6. **Soundness:** A and B run backwards over the same variant while C loops `clear_caches` and forced evictions;
   the gradients equal the serial reference.

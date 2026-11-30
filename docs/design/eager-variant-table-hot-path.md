# Eager Variant Table: No Shared Writes Per Node

## Status

Proposed for [#2826](https://github.com/tensor4all/tenferro-rs/issues/2826). **Not implemented.** This note is
the strategy only. The change is about 150–200 lines in `crates/tenferro-ad/src/eager/variants.rs` plus tests,
which is more than a handful, so it lands in its own PR after the maintainer accepts this note. Code described as
current is `origin/main` at `71fa8d5e`.

**Criterion (maintainer):**
- per-node cost comparable to C++ eager: **≤ 3 µs/node at 1 thread**;
- **8 threads no slower than 1 thread**;
- **0 table lookups on the hot path**;
- a written upper bound on re-derivation.

The design must also say where it breaks as the graph, the variants, the threads and the plan lifetime grow.

**Finding.** This design removes every shared write per node. It is necessary for the 8-thread criterion but not
sufficient. It does not reach 3 µs. It leaves one private hash probe per node, so it meets "0 lookups" only in
the sense of 0 locked table consults. The [floor](#floor-against-the-target) section and the
[trade-off](#trade-off-one-private-probe-per-node) section give the numbers.

## Which concurrency, measured

#2820's "8 threads" never said what ran in parallel. The two readings call for different fixes:
- **(a)** one backward on an engine with an 8-thread pool;
- **(b)** 8 backwards at once on one `EagerRuntime`.

The instrumentation records which threads call `fragment_for`, how many backwards are in flight, and how long
each `Mutex` wait takes. Setup: AMD Ryzen AI 9 HX 470, release build, a chain of 200 `sin` nodes plus
`reduce_sum`, means of 3 runs (the 8-thread rows average 24 per-thread lines). Raw data and the patch are in
`docs/benchmarks/2826raw/`.

| Configuration | µs/node | Threads calling `fragment_for` | Backwards in flight |
|---|---|---|---|
| 1 thread, serial engine | 8.25 | 1 | 1 |
| **#2820's harness at 8 threads, i.e. (b)**, one shared runtime | **10.13** | 8 | 8 |
| (b) control: 8 threads, **8 separate runtimes** | **8.39** | — | 1 each |
| (a): one backward on an engine with an 8-thread pool | 8.90 | 1 | 1 |

- **#2820's number is (b).** Its harness spawns 8 threads, and each runs its own backward against one runtime.
- **All of the (b) slowdown comes from sharing one runtime.** The same work on separate runtimes costs 8.39 against
  8.25 (+2%), so clock speed and L3 explain almost none of it. The +1.89 µs/node breaks down as:

  | Component | Added at 8 threads |
  |---|---|
  | `fragment_for` (lock wait alone: +0.21) | +0.38 |
  | `prepared_for` (memo lock) | +0.35 |
  | `run_prepared_on` | +0.72 |
  | Binding and accumulation | +0.21 |
  | Rest of the plan loop | +0.08 |
  | Setup | +0.07 |
  | Outside `backward_by_variants` | +0.07 |

  **The table and the memo account for 0.74 µs of it (39%).**
- **(a) does not involve the table.** The lock wait stays at the timer floor (62 ns). The +0.65 µs/node is spent in
  `run_prepared_on`, entering the pool for a 3-element kernel.

**We guard (b), concurrent backwards on one runtime.** It is the configuration #2820 measured and the one the
soundness constraint is about. This note makes no claim about (a): that cost is pool dispatch and belongs in a
separate issue.

## Floor against the target

Per-node cost at 1 thread, by component. Each timer adds about 20–30 ns, which is included.

| Component | ns/node | Share | After this design |
|---|---|---|---|
| `run_prepared_on` (`Runtime::run` and the output wrap) | 5,050 | 63% | unchanged |
| Binding and accumulation in the execution loop | 1,480 | 18% | unchanged |
| Plan loop (key build, masks, availability checks) | 380 | 5% | unchanged |
| `fragment_for` (lock, LRU get, `Arc` clone) | 320 | 4% | one probe, ~50–100 |
| `prepared_for` (memo lock, signature match) | 520 | 6% | plan-local check, ~100 |
| Setup (`post_order`, saved residuals) | 320 | 4% | unchanged |
| **Total** | **8,070** | | **≈ 7,400** |

**After this design the floor is ≈ 7.4 µs/node on this host, ≈ 4.8 µs when scaled to #2820's EPYC baseline of
5.3.** `run_prepared_on` alone, at 5.05 µs, is above 3 µs. Reaching 3 µs needs two other changes, and the table is
on neither path:
- the lean run entry, [#2796](https://github.com/tensor4all/tenferro-rs/issues/2796), whose own estimate is about
  1.5 µs plus 0.25 µs per instruction;
- cutting the binding step (1.48 µs).

For 8 threads in (b), this design removes the table and memo share, ~0.74 of the +1.89 µs. The rest is ~1.15 µs,
mostly in `run_prepared_on` (+0.72) and the binding (+0.21). It has to be traced to the shared state in
`Runtime::run` before "8 threads no slower" can be promised.

## Design

**The table publishes an immutable snapshot, and each backward takes it once and borrows from it.** For the
duration of the backward, the table effectively belongs to that backward. This is the "table on the plan side,
independent per backward" shape that (b) calls for.

```text
VariantTable (behind the existing Mutex; writers only)
  current: Arc<Snapshot>             Snapshot = HashMap<Arc<VariantKey>, TableEntry>   (never mutated once shared;
                                     same hasher as today's LruCache)
  order:   VecDeque<Arc<VariantKey>> insertion order, for eviction; one element per key
  hits, misses: AtomicU64            added once per backward
  limit, other stats                 (unchanged meaning)
```

1. **Once per backward:** lock, `Arc::clone(&table.current)`, unlock.
2. **Per node, in the plan:**
   - Build the `VariantKey` exactly as today.
   - Probe the snapshot with `get(&key)`. The snapshot is memory no thread writes, so the probe takes no lock and
     writes neither recency nor a refcount.
   - **On a miss**, check a plan-local `pending: HashMap<VariantKey, TableEntry>` first. Only if the key is not
     there either, derive it outside any lock, as today, and store the entry in `pending`. A variant is therefore
     derived once per backward, never once per node. `NeedsShapes` and `Unsupported` entries go into `pending` the
     same way.
   - `PlannedNode` carries a `FragmentRef<'s, F>`: `Shared(&'s F)` borrowed from the snapshot, or `Owned(Arc<F>)`
     from `pending`. `F` is `VariantFragment` for backward and `JvpFragment` for forward mode.
3. **Publish:** once, at the end of planning and before execution, if `pending` is non-empty. The publish is a
   drop guard, so it also runs on every early return (`Unsupported`, or an error). Without that, negative entries
   would be lost and re-derived on every backward. Steps:
   - Lock.
   - Call `Arc::make_mut(&mut current)`. The publishing backward still holds its own snapshot, so in practice this
     always copies the map (found in the #2829 review); because keys and entries are `Arc`, the copy is refcount
     increments only, O(V), and happens on a miss only. A `generation` counter, bumped by `clear_caches`, makes a
     backward that planned before a clear skip its publish.
   - Insert only the keys not already present, so `order` never holds duplicates.
   - Evict from the front of `order` while `len > limit`.
4. **Per node, in execution: a load and a call.** `node.fragment` is a reference. The `Prepared` memo follows the
   same rule: a plan-local list of `(fragment ptr, InputSignature, Arc<Prepared>)` is checked first. The fragment's
   memo mutex is then taken once per distinct (variant, signature) pair per backward, not once per node.
5. **Accounting:** hits and misses are counted locally and added once per backward with a relaxed `fetch_add`
   (one shared write per backward, no lock). `cache_stats()` keeps its fields and meaning, so `hits` still counts
   one per probed node. A backward that is in flight when `clear_caches` runs adds its counts after the reset.
   Today that window is one node; here it is one backward.

### Trade-off: one private probe per node

Each node still builds its key (including an `op` clone) and does one hash probe. The probe reads memory no
thread writes, so its cost does not depend on the thread count, but it is a lookup. Measured against the
criterion:

- **What reaches 0:** locked consults per node, the #2819 counter at `VariantTable::get` (that function is gone
  from the hot path), recency writes, and refcount writes.
- **What does not:** `cache_stats().hits` still grows by one per node.

**A strict 0 needs the fragment resolved at record time**, which is rejected below for two reasons. Activity masks
are known only at backward. And the probe would only move into the forward pass. The cost of the probe that
stays is the ~50–100 ns in the floor table.

### Q1. What is carried from plan to execution

A **borrow** `&VariantFragment` out of the backward's `Arc<Snapshot>`, or for a miss, the plan's own `Arc`. Not a
per-node `Arc` clone: that is a refcount write on a cache line every thread shares (334 ns at 8 threads, Apple
M2, measured in D3 of `docs/design/eager-ad-derivative-fragments.md`). Not a slab index: reusing slot *i* while a
thread still holds *i* needs reclamation machinery.

### Q2. How a fragment stays alive without a lock

**The plan owns its snapshot.** A snapshot that anyone holds is never mutated, so eviction and `clear_caches`
change only later snapshots. When A and B execute a fragment while C evicts it, the old map and the fragment are
freed after the last of A and B finishes. The borrow checker enforces this, so there is no `unsafe` and no
generation counter. The epoch is already part of `VariantKey`.

### Q3. Eviction without recency, and the re-derivation bound

**FIFO, run only at publish.** `clear_caches` publishes an empty snapshot and resets the stats, as today.
Backwards in flight finish on their old snapshot, just as today they finish on their `Arc` clones.

**Upper bound on re-derivation:**
- **Per backward:** each variant is derived at most once, through `pending`.
- **Stale window:** a variant that is new to the table can be derived by every backward whose snapshot was taken
  before the first publish of that variant. With T backwards in flight, that is at most T derivations, one per
  backward. The window is one planning phase, which is longer than today's window of one derivation.
- **No eviction:** while the number of distinct keys inserted since the last `clear_caches` stays ≤ `limit`
  (4096), each variant is derived once (plus the stale window). That count is distinct insertions, not the
  working set: a stream of one-off shape-keyed variants counts against it.
- **Beyond 4096:** re-derivations ≤ evictions. FIFO evicts a variant that is still in use once per lap of
  `limit − H` insertions. Re-derivations are themselves insertions, so with H variants in use and c new variants
  per backward, the cost is `r = H·c/(4096 − H)` first uses per backward. At H = 300 and c = 1 that is
  r ≈ 0.08, about 4.5 µs per backward. LRU would keep those variants. CLOCK is the fallback if that cost is
  measured to matter.

## Scaling: where it breaks

| Axis | Per-node hot path | Breaks at (numbers) |
|---|---|---|
| 1. Nodes N (17 → 1,000+) | One private probe per node with no shared write, plus one lock, one `Arc` and one `fetch_add` per backward. | Does not break. The probe is a constant ~50–100 ns/node. |
| 2. Variants V (5 → hundreds → 4096) | The probe is O(1), with no recency list to update. | The map is about V × 200 B. Past L2 (around V ≈ 2,000, an estimate), a probe costs one extra cache miss, ~50–100 ns. |
| 3. Concurrent backwards T, case (b) | No shared write per node from the table. Per backward: 1 lock and 1 `Arc` (≤ 1.33 µs, the saturated lock+unlock throughput at 8 threads here). | Adds ≤ 1.33 µs ÷ N per node: +17% for a 1-node backward, +1% at N = 17. The lock saturates only at **T ≳ 48·N**. **A publish under contention copies the map under the lock**, about 10 ns × V, so ~40 µs at V = 4096 (estimate). Other backwards wait that long at step 1, but only while misses occur. **Not fixed here:** the other ~1.15 µs/node of (b). |
| 4. Re-derivation | None after first use while distinct insertions stay ≤ 4096. A miss costs one first use (~28–57 µs) per backward, not per node. | **A working set W > 4096 with cyclic reuse** misses on every use under FIFO, as it would under LRU. The per-node cost then grows from ~5 µs to ~60 µs. Only shape-keyed variants and open attributes reach that; the remedy is a larger `limit`. |
| 5. Plan lifetime | A plan lives for one backward and is never shared. It cannot outlive its snapshot (borrow-checked). | A future plan persisted across backwards would pin one snapshot, and would keep fragments from before a `clear_caches` until rebuilt. That changes what `clear_caches` frees, and must be decided then. |
| 6. Memory | Each backward in flight pins its snapshot. | At most T + 1 maps, each ≤ `limit` entries, sharing their fragments. Evicted fragments live until the last backward holding them ends. |

## Rejected alternatives

| Alternative | Reason |
|---|---|
| Cheaper lock (spin, `parking_lot`) | The contended cost is moving the lock word's cache line between cores, and any lock has that. The LRU write and the `Arc` refcount write stay. |
| `RwLock` | Readers CAS the reader count: 1,664 ns at 8 threads, worse than `Mutex` (D3, Apple M2). `LruCache::peek` would allow `&self` reads, but it gives up recency, and that is this design minus the snapshot. |
| Sharding | In (b) all threads contend on *one* variant, which lives in one shard. Sharding adds a layer and gains nothing where it hurts. |
| Per-thread entry caches | Memory grows as threads × 4096. `clear_caches` must reach every thread. Each thread re-derives on its own, unless a shared table backs it, which brings the lookup back. |
| Approximate LRU (sampled timestamps) | Still a store per read on the hot entry's cache line. |
| CLOCK | Viable, since with test-before-set a read writes only after a sweep. FIFO's bound is enough at 4096 and keeps reads write-free. CLOCK is the fallback if the churn measurement shows variants still in use being re-derived. |
| Freeze after warm-up | Eager has no warm-up boundary. A variant first seen after the freeze needs a second path, and `clear_caches` must unfreeze. |
| Lock once per backward, keep exact LRU | A small patch, but reads still write recency, and each distinct variant still costs an `Arc` clone. A stepping stone only. |
| Resolve at record time (#2797, D3 wording) | Activity masks are known only at backward. Predicting them either promotes one variant to another (#2785) or needs a fallback lookup. Either way the probe moves into the forward pass rather than disappearing. |
| Slab index plus generation | Reusing a slot needs epoch-based reclamation. Storing `Arc`s in the slots brings back the refcount write. |

## What breaks if the design is wrong

Each failure mode makes a first use slower, and nothing else:

- **Stale snapshot:** a variant is derived once per backward in the stale window. Derivation is a pure function of
  the key, so the result is the same.
- **FIFO evicts a variant still in use:** one re-derivation each, within the bound above.
- **Publish copy:** costs O(V).

A wrong result would need `VariantKey` equality to be wrong, and the key is unchanged. A use-after-free would need
`unsafe`, and the implementation is forbidden from using it.

## Acceptance (written before implementation)

Run on this host and on #2820's EPYC 7713P, with `env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS` and the
`docs/benchmarks/2826raw/instrumentation.patch.txt` harness.

1. **Counters, warm 17-node backward.**
   - Locked consults (#2819 counter): **0**.
   - Table mutex: **1 per backward**, 0 per node.
   - Memo mutex: **the number of distinct (variant, signature) pairs**, which is 2 here, not 17.
   - `cache_stats().hits`: +17, reported as probes.
   - The same for `jvp_by_variants`.
   - **Cold** 17-node backward: derivations = distinct variants (2), not 17.
2. **(b), the part this design owns.** The delta of `fragment_for` + `prepared_for` from 1 to 8 threads must be
   **≤ 0.05 µs/node**; today it is 0.74. Also reported: whole-backward µs/node at 1 thread, at 8 threads on one
   shared runtime, and at 8 threads on separate runtimes. The program goal, shared ≤ separate within noise, is
   reported with the remaining gap per component; this design does **not claim** it.
3. **1 thread.** µs/node is reported against the 3 µs goal with the component table above. Expected: ≈ 7.4 on this
   host, ≈ 4.8 on the EPYC. Anything above that is a regression in this change.
4. **Scaling, reported.** N = 17, 200, 1,000; T = 1, 8, 32 in (b); V prefilled to 6, 500, 4096. The table's
   per-node cost must stay within the bound in scaling row 2.
5. **First use.**
   - `reduce_sum` first use ≤ 57.2 µs + 5%, both on an empty table and at V = 4096 while another thread holds a
     snapshot.
   - Under a forced `set_limit_for_test`, an evicted variant re-derives exactly once.
   - An `Unsupported` variant is derived once across repeated backwards, which checks that the drop-guard publish
     runs.
6. **Soundness.** A and B run backwards over the same variant while C loops `clear_caches` and forced evictions.
   Gradients must equal the serial reference.

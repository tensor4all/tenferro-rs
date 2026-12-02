# #2772 / #2796: prepare on a prepared-plan cache hit, and the cached run entry

Host: AMD Ryzen AI MAX+ 395 (32 logical CPUs), `7.0.0-42-generic`, release bench profile,
`CARGO_BUILD_JOBS=4`, measurements pinned with `taskset -c 4` (governor `performance`, load ≤ 0.5).
Base = `origin/main` at `d36a669a2` plus this PR's benchmark harness only; the "after" numbers are this
branch on the same host state, measured in the same interleaved session.

## #2772: `Runtime::prepare` when the prepared-plan cache already has the plan

Harness: `crates/tenferro-runtime/benches/prepare_hit.rs` (one fixed small program: three `dot_general`s
`[8x4]·[4x3]·[3x3]·[3x2]` and a `reduce_sum`, f32, four inputs — the shape of the issue's training step).
`prepare` is called once outside the timed region, then timed over 21 × 50 calls (median of the 21 means).
The second column clears the prepared cache before every call, i.e. a true miss, for reference. The
printed counters are read after the hit arm and before the miss arm starts clearing, so they describe the
arm the hit number comes from (`hits` = 1,250 memo answers and `misses` = 2 producer starts: the
once-only prepare outside the timed region is a polymorphic prepare that redirects and then produces).

```bash
CARGO_BUILD_JOBS=4 cargo bench -p tenferro-runtime --bench prepare_hit --no-run
taskset -c 4 target/release/build/tenferro-runtime/<hash>/out/prepare_hit-<hash>   # x5
```

| | base `d36a669a2` | this branch | delta |
|---|---|---|---|
| `prepare` on a cache hit, ns | 24,300 (24,223–24,370) | 1,666 (1,588–1,713) | −22.6 µs (−93%) |
| `prepare` on a cleared cache, ns | 37,149 (37,075–37,262) | 32,828 (32,707–32,905) | −4.3 µs (−12%) |

Median of 5 runs each, quoted with the full range; raw `2772raw/prepare_hit_base.txt` and
`2772raw/prepare_hit_branch_final.txt`, 5 runs each, interleaved run-by-run.

### Where the time went, measured against a third binary

`2772raw/prepare_hit_branch_memo_disabled.txt` is this branch with the memo switched off in the binary
(the memo `get` returns nothing and `insert` returns early; nothing of that is committed). It keeps the
rest of the change, so it separates the two things this PR does:

| binary | hit, ns | miss, ns | retired instructions (callgrind, whole process) |
|---|---|---|---|
| base `d36a669a2` | 24,300 | 37,149 | 767.2M, 46.56% of it `sip::Hasher::write` |
| this branch, memo off | 19,247 (19,222–19,337) | 32,017 (31,943–32,063) | 573.6M, 32.74% SipHash |
| this branch | 1,666 | 32,828 | 382.6M, 25.97% SipHash |

(Instruction counts from `2772raw/run_entry_instruction_counts.txt`, § 1.)

So the **miss path** (−4.3 µs) is the digest work, not the memo: with the memo off it already drops
37.1 → 32.0 µs. The memo costs a miss about **+0.8 µs** back (32.0 → 32.8 µs): a memo key clone, one
failed lookup through a global `Mutex` and a linear scan, and the insert. That is the honest split — this
diff removes one of the two whole-key digest passes (`PreparedCacheKey::summary_with` takes the digest the
probe already computes instead of hashing the key a second time) and adds a per-miss memo cost; the −12%
of the miss column is the former minus the latter.

The **hit path** (24.3 → 1.7 µs) is the memo. On the base each hit was *two* cache hits and two digest
passes: the 1,250 hit-arm prepares report `hits=2500` and `redirects=1250`, because each one probes the
polymorphic key's retained redirect record, loops, and probes the specialized key's retained ready entry.
With the memo the whole sequence is one memo lookup, and the same 1,250 prepares report `hits=1250`, no
cache hits and no redirect hops.

### What was removed from a hit

- The whole resolution on a repeated prepare: `resolve_preparation_context` (engine/placement selection,
  the CPU `dot_general` planner, `ScheduledGraph::from_exec_program`).
- The whole-identity digest of the key that only the resolution can produce (`compact_digest_half`, two
  SipHash passes) and the cache probes that digest indexes — two of them, for the reason above.

The memo that answers the hit (`runtime/prepare_memo.rs`) is keyed on what exists *before* the resolution:
the program object, the runtime id, the snapshot epoch, the compiler options, the input signature and the
prepare options. It holds the program and the plan weakly, so the prepared-plan cache remains the owner of
every plan: a memo hit can still answer after an entry or byte bound evicted the cache's copy, while the
caller that prepared the plan still holds its `Arc`, and a hit does not refresh the cache's LRU recency.
Its lookup is one runtime-global `Mutex` plus a linear scan bounded by the prepared cache's entry limit
(128 by default). It is cleared by the same `clear_prepared_cache` / `clear_caches` as the cache.

### What must stay on a hit (1.7 µs)

`Runtime::prepare` still resolves the caller's input reads against the program and still builds the
`InputSignature` that proves the plan applies to these dtypes, shapes, strides and layouts; the memo
lookup compares that signature and the options. callgrind puts `InputSignature::from_reads` at 2.66M of the 382.6M instructions of the whole run (0.70%,
~1.1k per prepare over the 2,500 prepares the harness performs) and `PreparedPlanMemo::get` at 150k. Building the
signature is what makes the answer sound — the plan is only valid for the input layouts it was prepared
for — so it cannot move behind the memo without an allocation-free comparison of the reads against the
memo's signature, which is the remaining follow-up for this path.

## #2796: the lean run entry

`Runtime::run_cached` already exists on `d36a669a2` (added by #2811 with the numbers in
`2796-run-entry-after.txt`); this change adds no run entry and does not touch it — it only re-measures
here, on the same host state, so the report is one table (`run_entry` bench,
`2796-run-entry-branch.txt`, 3 runs; each column is the median of that column's own 3 runs, so a delta
column is the median of the per-run deltas rather than the difference of the medians, ns):

| ops | `run` | `run_cached` | direct kernels | `run` − direct | `run_cached` − direct |
|---|---|---|---|---|---|
| 1 | 1,371 | 1,086 | 555 | 816 | 522 |
| 4 | 3,982 | 3,682 | 2,261 | 1,721 | 1,437 |
| 16 | 13,145 | 12,921 | 8,981 | 4,193 | 4,074 |

The lean entry is worth ~0.29 µs per call on the 1-op and 4-op chains (816 − 522 and 1,721 − 1,437) and
~0.12 µs on the 16-op chain (4,193 − 4,074), so it is a small fixed-ish saving, not a per-instruction one.
Its remaining margin over the kernels is ~0.5 µs fixed plus ~0.24 µs per instruction (522 ns at 1 op
against 4,074 ns at 16). That per-instruction cost is *not* in the run entry: a per-call instruction count
on a 16-op chain puts 112.9k instructions in one `run_cached` against 80.2k for the same 16 `exp`/`tanh`
calls made through the engine API directly (`2772raw/run_entry_instruction_counts.txt`, § 2) — so the entry
adds ~33k per 16-instruction run, and ~2.1k of it per instruction. Inside the call,
`EngineSet::execute_slot_instruction` is 85.11% and `exec::execute_backend_op` 70.47% of the total, i.e. the
overhead sits in the dispatch both arms share. `tenferro_tensor::capability::capability_entry` is the same
absolute count (5,200 per 16-instruction call) in *both* arms — 9.68% of the whole `run_entry` bench, which
runs 1/4/16-op chains plus the direct arm — because every operation linearly scans the static capability
table; it is not run-entry overhead. Cutting any of that means changing the dispatch that `run` uses too,
so it is a separate work item rather than a new entry point.

# #2772 / #2796: prepare on a prepared-plan cache hit, and the cached run entry

Host: AMD Ryzen AI MAX+ 395 (32 logical CPUs), `7.0.0-42-generic`, release build, `CARGO_BUILD_JOBS=4`,
measurements pinned with `taskset -c 4` (governor `performance`, load ~0.1). Base = `origin/main` at
`d36a669a2`; the "after" numbers are this branch on the same host state.

## #2772: `Runtime::prepare` when the prepared-plan cache already has the plan

Harness: `crates/tenferro-runtime/benches/prepare_hit.rs` (one fixed small program: three `dot_general`s
`[8x4]·[4x3]·[3x3]·[3x2]` and a `reduce_sum`, f32, four inputs — the shape of the issue's training step).
`prepare` is called once outside the timed region, then timed over 21 × 50 calls (median of the 21 means).
The second column clears the prepared cache before every call, i.e. a true miss, for reference.

```bash
CARGO_BUILD_JOBS=4 cargo bench -p tenferro-runtime --bench prepare_hit --no-run
taskset -c 4 target/release/build/tenferro-runtime/<hash>/out/prepare_hit-<hash>   # x5
```

| | base `d36a669a2` | this branch (`4cff1f167`) | delta |
|---|---|---|---|
| `prepare` on a cache hit, ns | 24,374 (24,328-24,426) | 1,617 (1,601-1,701) | −22.8 µs (−93%) |
| `prepare` on a cleared cache, ns | 37,213 (37,033-37,412) | 32,756 (32,655-32,926) | −4.5 µs (−12%) |

Raw: `2772raw/prepare_hit_base.txt`, `2772raw/prepare_hit_branch.txt`, `2772raw/prepare_hit_branch_final.txt`
(5 runs each, median of the 5 quoted).

Callgrind over the same harness (2,500 hits + 2,500 misses), retired instructions: 767.6M base → 382.9M.
On the base, 46.5% of all instructions were `core::hash::sip::Hasher::write` over the freshly resolved
`PreparedRootIdentity`, and 16% page-fault-free malloc/free for the resolution's plans.

### What was removed

- The whole resolution on a repeated prepare: `resolve_preparation_context` (engine/placement selection,
  the CPU `dot_general` planner, `ScheduledGraph::from_exec_program`) — ~57M + ~47M + ~40M instructions
  over the 5,000 prepares above.
- The whole-identity digest of the key that only the resolution can produce (`compact_digest_half`, two
  SipHash passes, ~193M instructions) and the cache probe that digest indexes.
- One of the two digest passes also on the miss path: the preparation stack frame's summary now reuses the
  digest the probe needs instead of hashing the key a second time (`PreparedCacheKey::summary_with`). That
  is the 37.2 → 32.7 µs above.

The memo that answers the hit (`runtime/prepare_memo.rs`) is keyed on what exists *before* the resolution:
the program object, the runtime id, the snapshot epoch, the input signature and the prepare options. It
holds the program and the plan weakly, so the prepared-plan cache remains the owner of every plan.

### What must stay on a hit (1.6 µs, ~12k instructions)

`Runtime::prepare` still resolves the caller's input reads against the program and still builds the
`InputSignature` (~6.3k instructions per call) that proves the plan applies to these dtypes, shapes,
strides and layouts; the memo lookup compares that signature and the options. Building the signature is
what makes the answer sound — the plan is only valid for the input layouts it was prepared for — so it
cannot move behind the memo without an allocation-free comparison of the reads against the memo's
signature, which is the remaining follow-up for this path.

## #2796: the lean run entry

`Runtime::run_cached` already exists on `d36a669a2` (added by #2811 with the numbers in
`2796-run-entry-after.txt`); this change does not touch it. Re-measured here on the same host state so the
report is one table (`run_entry` bench, `2796-run-entry-branch.txt`, 3 runs, median quoted):

| ops | `run` | `run_cached` | direct kernels | `run` − direct | `run_cached` − direct |
|---|---|---|---|---|---|
| 1 | 1,371 | 1,086 | 555 | 816 | 522 |
| 4 | 3,984 | 3,682 | 2,261 | 1,721 | 1,437 |
| 16 | 13,145 | 12,921 | 8,981 | 4,051 | 4,074 |

The lean entry is worth ~0.3 µs per call and its remaining margin over the kernels is ~0.5 µs fixed plus
~0.22 µs per instruction. That per-instruction cost is *not* in the run entry: callgrind on the 16-op case
puts 112.9k instructions in one `run_cached` against 60.0k in the same 16 kernels called directly, and the
per-instruction overhead sits in the shared execution path — `EngineSet::execute_slot_instruction` →
`exec::execute_backend_op` (~12.1k instructions per instruction, of which ~9.2k are the kernel itself),
with `tenferro_tensor::capability::capability_entry` at 9.5% of the whole run because it linearly scans the
static capability table on every operation. Cutting that means changing the dispatch that `run` uses too,
so it is a separate work item rather than a new entry point.

# Stage 4 draft — Programs

> Draft for owner review — not an issue; no label is applied.

Draft files for owner review (2027-01-02). No GitHub issue or label has been
created from this file.

## Proposed issue

**Title (tenferro-rs#N once opened):** `[Stage 4] Programs: tracing, prepare and run, Map fusion, sub-programs and callee AD, constant fusion, several engines, checkpoint`

**Suggested labels:** `ai-ready` (only after owner approval), `design`

### Status (2027-01-02, draft)

Draft for owner review; `ai-ready` is not added. Stage 4 of #3453 (contract),
following #3519 (stage 3). Starts after #3519 lands the core `Program`/`Callee`
interfaces (O2) and tape/transforms (O3); stages 4 and 5 may run in parallel
after stage 3 (decided; the owner is asked when stage 3 is near its end).

### Blocking points

1. #3519 O2 (`Program`/`Callee` interfaces, `Op::{callees, effects, key}`) and
   O3 (tape/transforms) must be merged; full prepare/run and callee AD tests
   need them.
2. #3384: `strided-fused` has no constant operands yet (no upstream issue
   found); track the prerequisite and keep the constant-fusion item open until
   CPU and CUDA both demonstrate fused `x * 0.5 + 1`.
3. Stage 3 boundary: stage 3 lands only the core `Program`/`Callee`
   interfaces and core/linalg AD. Stage 4 owns tracing/prepare/run, `Map`
   fusion, sub-programs/callee AD (#3345, #3456), several engines and
   checkpoint.
4. Owner decisions: parallel stage 4/5 start is decided — allowed after stage 3,
   with the owner asked when stage 3 is near its end; whether stage 4 is one
   issue with parts S4-1..S4-4 (this draft, like #3519) or separate issues.

### What and why

Programs are the traced and prepared execution layer of #3453 section 9
(P1–P7). Stage 3 lands the interfaces and tape; stage 4 makes them usable:
trace without running kernels, prepare once, run with checked bindings and
donations, fuse elementwise regions through `Map`, run and differentiate
callee sub-programs, execute prepared programs over several engines, and keep
checkpoint semantics. It closes the stage-3 deferred ledger items for stage 4
and the fused-program rows of the stage-2 baseline.

### Scope (one stage issue; parts = PRs)

- **S4-1 — Trace, prepare, run and several engines (P1–P4, P7).** `Program::trace`
  (P2); `prepare(targets, input signature)` and `run(&mut [&mut Engine],
  inputs, destinations)` (P3); single-engine program as an `Op` and rejection
  of multi-engine programs at that boundary; prepared top-level program over
  several engines; signature/guard checks, last-use donation candidates and
  non-donating alternatives; dynamic extents/guards resolved at prepared use
  sites; P7 direct destination write vs staged temporary and unchanged caller
  destinations on validation/support refusal; transform cache keys/limits and
  checkpoint graph transformation (P4).
- **S4-2 — `Map` fusion (P5, #3384).** One `Map` op with a shared expression
  graph; CPU `strided-fused` where its instruction set and dtype/layout rules
  apply; CUDA existing region emitter
  (`cuda/structural/elementwise_region.rs`: compact equal shapes, F32/F64,
  supported instructions and budgets); supported singleton uses the same
  emitter; split at unsupported boundaries and fall back to the existing
  primitive; decide before execution, no retry; preserve rounding, NaN and
  signed-zero semantics; reductions, `SoftmaxRow` and `NormRow` keep their
  own kernels; constant fusion with distinct identity for different embedded
  constant bits.
- **S4-3 — Sub-programs and callee AD (P6, #3345, #3456).** Exercise the
  stage-3 callee interface: pure, shape-determined, inline host callees;
  callees specialised before their parent and owned by the parent's prepared
  step; captures as explicit trailing operands in primal and derivative
  programs; parameter/capture activity, shape guards and cache identity
  preserved; reject unsupported effects, shapes, placement and recursive
  callee cycles before execution; immediate call keeps bounded keyed prepared
  specialisations. Port #3456 sub-program AD semantics and #3345
  attach/prepare/run. `cond`, `while` and `scan` remain future ops.
- **S4-4 — Destinations coverage and stage gates.** Carry the #3349 inventory
  (106 operations, 87 overwrite targets, 19 exclusions with reasons); verify
  all three destination modes for `MatMul` and `DotGeneral`; distinguish
  result temporaries from packing and scratch; close the deferred ledger rows
  (`tanh_chain_f32_compiled-prepared_*` at 1/4/8 threads and any row stage 4
  makes slower); update the worklog and inventories.

### Already there in the new core

`tenferro-core` has `Op`, `Engine`, `Call`, targets/combine, scratch, plan
cache, leases, lanes, transfers and quarantine/recovery from stages 1–2.
`tenferro-ops` has `Map` without fusion, contractions, reductions, softmax,
norm, structural, indexing, dynamic and random ops. #3519 adds `Var`/tape/
transforms, `Program`/`Callee` interfaces, core/linalg AD rules and oracle
replay. Old runtime code is reference only and is not ported wholesale.

### Size in the old crates

At `redesign/one-route` `e28b504c` (worklog count: ~109k lines):
`tenferro-runtime` **108,756 Rust lines, 210 files, 920 tests** (worklog
109,000). Relevant parts: `runtime/` 33,143/49, `api/` 13,323/17, `program/`
8,095/15, `compiler/` 7,315/12, `exec/` 2,476/4, `traced/` 1,774/3, `graph/`
1,561/6, `shape_constraint/` 1,511/3, `fusible_body` 947/2, `checkpoint`
140/1. `tenferro-cpu-fused` 1,462/3/14. Old `tenferro-ad` sub-program AD
(`semantic_extension/subprogram_ad.rs`) 145 lines; old `tenferro-ad` total
79,426/157/846 stays stage 3/7. Old `api`, extension registry/cache,
eager/session and composite layers disappear (section 10) and are not ported.

### Dependencies

#3453 sections 8–9 and 15; #3519 (stage 3 O2/O3 interfaces and rules);
#3345 and #3456 (sub-programs/callee AD); #3384 (constant fusion, upstream
`strided-fused`); #3349 (destinations inventory); #3138/#3181 (call form only);
stages 1–2 merged.

### Acceptance

- P1–P7 tests: trace runs no kernel and keeps constant-only ops/effect order;
  prepare fixes placement, transfers, slots, last uses, donation and reusable
  validation; run checks signature and remaining guards without graph-wide
  planning; donation happens only for a unique input and not with a live
  alias; a dynamic guard failure leaves caller destinations unchanged;
  single-engine program as `Op`, multi-engine rejected there, prepared
  top-level over several engines; warm prepared/tracked allocations and cache
  reuse recorded.
- #3345/#3456: eager and traced JVP/VJP/HVP for real and complex parameters
  and captures against finite differences under the existing complex
  convention; warm iteration allocations and cache reuse measured;
  recursive/effectful/non-inline callees rejected before execution.
- P5/#3384: `Map` fusion on CPU and CUDA; fused and unfused results bitwise
  equal (NaN and signed zero included); `x * 0.5 + 1` genuinely fused on both
  devices with distinct identity for different constant bits; if
  `strided-fused` constant support is unavailable, track the upstream
  prerequisite and keep the item open until demonstrated; fused-program
  benchmark rows at 1/4/8 threads no slower than baseline beyond A/A noise or
  with a listed exception.
- P7 test with a direct first output and a second output whose dynamic guard
  fails; all three destination modes verified for `MatMul` and `DotGeneral`;
  #3349 inventory with reasons.
- Stage gates: `cargo fmt --check`, `cargo clippy -- -D warnings`,
  rustdoc/doctests, relevant package tests, `check-one-route-inventory.py`,
  host CI on the integration PR head; CUDA fusion evidence on the project's
  A100 locally (no paid GPU CI); worklog and deferred-ledger rows closed.

### Open questions for the owner

- Stages 4 and 5 may run in parallel after stage 3 (decided; the owner is asked
  when stage 3 is near its end). Stage 4 needs #3519 O2/O3.
- One stage issue with parts S4-1..S4-4, or separate child issues for
  programs, fusion, and sub-programs/callee AD?
- For #3384, if `strided-fused` constant support is not available, track the
  upstream prerequisite and leave the item open, or implement the provider
  support here?

# One derivative-program representation for eager grad, VJP and JVP

Working design note for [tensor4all/tenferro-rs#3235](https://github.com/tensor4all/tenferro-rs/issues/3235).
Code facts below are checked against `afccae1808ea571f8baeb058d4c0abdc2ea82a63`
(0.16.0 plus its first CI commit); line numbers are from that head. This note
changes no code behaviour.

The per-variant recorded implementation of the first three items of #3235 has
already landed (`#3262`, `#3270`, `#3271`, `#3273`). This note records the
resulting three paths, where they still diverge, the single derivative-program
representation the higher-order design wants, the caching rule for recorded JVP,
and the LibTorch CPU parity table the issue tracks.

## Current three paths

### 1. Eager primal recording and `backward`

Primal eager ops record a semantic node only while gradient recording is on:
`eager_grad_recording_enabled()` is true when the thread-local `no_grad` depth is
zero (`crates/tenferro-ad/src/eager.rs:92-94`), and `nary_op_in_session` checks it
together with `capture_trace` or any tracked input
(`crates/tenferro-ad/src/eager/ops.rs:368-371`). Otherwise the op returns an
untracked result (`crates/tenferro-ad/src/eager/ops.rs:372-382`); when recording,
it attaches trace and semantic value to the result
(`crates/tenferro-ad/src/eager/ops.rs:402-411`). `no_grad` suppresses recording
only; differentiating a graph built before entry is allowed, and guarded
functional results are value-only (`crates/tenferro-ad/src/eager.rs:100-117`;
`docs/guides/eager-operations.md:511-524`).

`backward` / `backward_with`
(`crates/tenferro-ad/src/eager.rs:2532`, `:2573`) go through
`backward_from_seed` (`crates/tenferro-ad/src/eager.rs:6501`), which tries
`backward_by_variants` (`crates/tenferro-ad/src/eager/variants.rs:951`; called at
`crates/tenferro-ad/src/eager.rs:6567`) and falls back to
`semantic_eager_vjp_many` (`crates/tenferro-ad/src/eager.rs:4723`, called at
`:6596`). `backward` is accumulate-only: variant gradients are wrapped as
untracked tensors (`crates/tenferro-ad/src/eager.rs:6583-6590`) and leaf slots
are written only after a complete result
(`crates/tenferro-ad/src/eager.rs:6610-6632`). It never records a derivative
graph.

### 2. Functional VJP (`vjp` / `vjp_optional`, and `grad` / `grad_optional`)

`grad` and `grad_optional` build an untracked unit seed and call
`vjp_optional` (`crates/tenferro-ad/src/eager.rs:2207`, `:2244-2255`). After
validation, `vjp_optional` chooses by the calling thread's guard
(`crates/tenferro-ad/src/eager.rs:2342-2385`):

- inside `no_grad`: `vjp_value_by_variants`
  (`crates/tenferro-ad/src/eager.rs:2353`; `crates/tenferro-ad/src/eager/variants.rs:1807`)
  runs the per-variant optimized backward and returns a value-only tensor;
- recording on: `vjp_recorded_by_variants`
  (`crates/tenferro-ad/src/eager.rs:2373`; `crates/tenferro-ad/src/eager/variants.rs:2408`)
  plans the same per-variant walk and executes each derived semantic program
  op by op as ordinary eager nodes;
- if the variant walk is `Unsupported`, the whole-journal
  `semantic_eager_vjp_many` runs (`crates/tenferro-ad/src/eager.rs:2382`).

### 3. Functional JVP (`jvp` / `jvp_optional`)

`jvp` delegates to `jvp_optional`
(`crates/tenferro-ad/src/eager.rs:2427`, `:2477-2488`), which calls
`semantic_eager_jvp_optional` (`crates/tenferro-ad/src/eager.rs:4983`). Its
dispatch mirrors VJP (`crates/tenferro-ad/src/eager.rs:4999-5025`):

- inside `no_grad`: `jvp_by_variants`
  (`crates/tenferro-ad/src/eager.rs:5005`; `crates/tenferro-ad/src/eager/variants.rs:1586`);
- recording on: `jvp_recorded_by_variants`
  (`crates/tenferro-ad/src/eager.rs:5019`; `crates/tenferro-ad/src/eager/variants.rs:2559`);
- on `Unsupported`: `semantic_eager_jvp_whole_journal`
  (`crates/tenferro-ad/src/eager.rs:5026-5029`).

Both functional entry points require the `wrt` value to be a leaf
(`crates/tenferro-ad/src/eager/variants.rs:2418-2420`, `:2569-2571`).

## Where the paths diverge

| Concern | Per-variant reverse | Per-variant forward | Whole-journal fallback |
|---|---|---|---|
| Planning | `plan_vjp_by_variants` (`crates/tenferro-ad/src/eager/variants.rs:845`), shared by `backward_by_variants`, `vjp_value_by_variants`, `vjp_recorded_by_variants` | `plan_jvp_by_variants` (`crates/tenferro-ad/src/eager/variants.rs:1488`), shared by `jvp_by_variants`, `jvp_recorded_by_variants` | Replays the journal on each call (`crates/tenferro-ad/src/eager.rs:4747`, `:5038`) |
| Value-only execution | Optimized `Prepared` per variant (`crates/tenferro-ad/src/eager/variants.rs:112-125`) | Optimized `Prepared` per variant (`crates/tenferro-ad/src/eager/variants.rs:1359-1372`) | Compiled and run as one frozen program (`crates/tenferro-ad/src/eager.rs:4833`, `:4892`) |
| Recorded execution | Derived `SemanticProgram` executed op by op via `exec_recorded_fragment` (`crates/tenferro-ad/src/eager/variants.rs:2023`, called at `:2516`) | Same (`crates/tenferro-ad/src/eager/variants.rs:2682`) | Whole derivative recorded as one opaque `SemanticValue::program` (`crates/tenferro-ad/src/eager.rs:5164`, `:5210`) |
| Result | Ordinary eager node graph (`finish_recorded_derivative`, `crates/tenferro-ad/src/eager/variants.rs:2369`); functional calls leave leaf slots untouched | Same (`crates/tenferro-ad/src/eager/variants.rs:2698`) | Program node rejected by the next variant walk (`crates/tenferro-ad/src/eager/variants.rs:799`), so the next derivative falls back again |
| Seeds | Independent leaf via `bind_independent_seed` (`crates/tenferro-ad/src/eager/variants.rs:1897`, used at `:2466`) | Same (`crates/tenferro-ad/src/eager/variants.rs:1897`, used at `:2625`) | Seed leaf recorded inside the derivative program (`crates/tenferro-ad/src/eager.rs:4916-4924`) |
| Caching | Variant table (`crates/tenferro-ad/src/eager/variants.rs:161`) plus whole-journal `PreparedDerivativeCache` (`crates/tenferro-ad/src/eager.rs:4551`) | Variant table only; whole-journal path has no prepared cache | VJP cached; JVP recompiles and re-prepares (`crates/tenferro-ad/src/eager.rs:5091`, `:5123` → `:4225-4228`) |

Two consequences matter for higher-order use:

1. A derivative that took the recorded per-variant path is an ordinary eager
   graph, so the next forward or reverse pass reuses the same variant walk. This
   is pinned by `crates/tenferro-ad/src/eager/tests/higher_order.rs` (for example
   `:311`, `:384`), `crates/tenferro-ad/src/eager/tests/saved_value_provenance.rs:108-330`,
   and the per-call entry-point counters in
   `crates/tenferro-ad/src/eager/tests/higher_order_entry_counts.rs:1-120`.
2. A derivative that took the whole-journal fallback is an opaque program node
   (`crates/tenferro-ad/src/eager.rs:5210`) that the shared walk rejects (`crates/tenferro-ad/src/eager/variants.rs:799`). Its next
   derivative therefore also takes the whole-journal path. The fallback is
   intentionally kept for uncovered cases (`docs/design/eager-ad-derivative-fragments.md:254-260`).

## Proposed single derivative-program representation

Use one derivative-fragment representation per `(Direction, VariantKey)` and
consume it in all three paths:

- **Key.** `VariantKey` already carries direction, op, input metadata, activity
  masks, optional shape specialization, runtime epoch and engine target
  (`crates/tenferro-ad/src/eager/variants.rs:85-109`), and `TableEntry` already
  stores VJP and JVP entries in one table (`crates/tenferro-ad/src/eager/variants.rs:127-139`, `:161`).
- **Payload.** One fragment value should carry both halves of the contract:
  the derived semantic program (for recorded op-by-op execution and
  higher-order reuse) and the optimized execution program with its prepared
  handles (for value-only execution). Today these live in two parallel structs,
  `VariantFragment` (`crates/tenferro-ad/src/eager/variants.rs:112-125`) and `JvpFragment` (`crates/tenferro-ad/src/eager/variants.rs:1359-1372`),
  each with a `CompiledGraph` program plus a `prepared` cache; the
  whole-journal fallback has a third shape, `PreparedDerivative`
  (`crates/tenferro-ad/src/eager.rs:4541-4549`).
- **Two execution modes, one structure.** Value-only mode runs the optimized
  program; recorded mode executes the derived semantic operations as ordinary
  eager nodes with concrete output metadata (`crates/tenferro-ad/src/eager/variants.rs:2023-2370`), so the
  next pass traverses the result. This is the existing D3 higher-order contract
  (`docs/design/eager-ad-derivative-fragments.md:226-247`).
- **Recording rules (item 3 of #3235).** Saved values bind to their producer's
  semantic node and output index (`crates/tenferro-ad/src/eager/variants.rs:2500-2506`, `:2666-2672`);
  reverse fan-in is recorded as an ordinary `Add` (`crates/tenferro-ad/src/eager/variants.rs:2532-2540`);
  seeds are independent unowned leaves (`crates/tenferro-ad/src/eager/variants.rs:1897-1916`); functional
  calls do not write leaf slots (`crates/tenferro-ad/src/eager/variants.rs:2369-2400`, `crates/tenferro-ad/src/eager.rs:6610-6632`).
  These are asserted structurally in `saved_value_provenance.rs`.
- **Fallback.** Keep the whole-journal route for uncovered cases, but let it
  produce/consume the same fragment representation where possible instead of a
  second prepared-cache shape. Whether the recorded fallback may keep emitting
  an opaque program node is an owner decision below.

## Caching rule

**Rule: a JVP that records gradients must cache its reusable derivative program
like VJP does ([#3230](https://github.com/tensor4all/tenferro-rs/issues/3230)).**

- Per-variant recorded JVP already follows this rule: `Direction` is part of
  `VariantKey` (`crates/tenferro-ad/src/eager/variants.rs:85-101`), and `jvp_recorded_by_variants` plans from
  the same `VariantTable` snapshot as value-only `jvp_by_variants`
  (`crates/tenferro-ad/src/eager/variants.rs:2559-2625`). The table is bounded (`VARIANT_TABLE_LIMIT = 4096`,
  `crates/tenferro-ad/src/eager/variants.rs:76`), cleared by `clear_caches` (`crates/tenferro-ad/src/eager.rs:3998-4003`), and
  reported as `cache_stats().variant_fragments`
  (`crates/tenferro-ad/src/eager.rs:399-407`, `:4046-4052`).
- Whole-journal recorded VJP caches its prepared derivative
  (`crates/tenferro-ad/src/eager.rs:4530-4538`, `:4551-4625`): the 128-bit fingerprint is only a
  pre-filter and a hit is confirmed with exact structural equality
  (`semantic_eq`, `crates/tenferro-ad/src/eager.rs:4585-4598`, keeping #2899's rule). Public limits,
  clear and stats cover it (`crates/tenferro-ad/src/eager.rs:4023-4026`, `:4134`, `:4157-4162`,
  `:4046-4052`).
- Whole-journal recorded JVP does **not** follow the rule today: it calls
  `compile_frozen_program` (`crates/tenferro-ad/src/eager.rs:5091`) and `ctx.run_program`
  (`crates/tenferro-ad/src/eager.rs:5123`), which calls `Runtime::prepare` every time
  (`crates/tenferro-ad/src/eager.rs:4225-4228`). #3230 tracks this and explicitly leaves a new
  whole-program JVP cache outside #3235. The #3230 audit measured the cacheable
  part at about 1.1 µs of a 6.76 µs (n=4) / 9.02 µs (n=4096) warm call on an
  Apple M5 Max; those numbers are from #3230, not measured for this note.
- **What may be cached.** Structure only: keys, compiled/prepared programs and
  index maps. Current call values, seeds and residuals are bound on every
  invocation (`crates/tenferro-ad/src/eager.rs:4875-4891`; recorded binding at `crates/tenferro-ad/src/eager/variants.rs:2470-2515`,
  `:2635-2680`), and `PreparedDerivative` stores no tensor data
  (`crates/tenferro-ad/src/eager.rs:4541-4549`).
- If #3230 is implemented, the #3230 audit recommends one shared cache with a
  JVP/VJP discriminant in the key and separate per-kind stats; the entry already
  has the fields a JVP needs.

## LibTorch CPU parity tracking (carried from #3082)

Historical measurements from [tensor4all/tenferro-rs#2775](https://github.com/tensor4all/tenferro-rs/issues/2775#issuecomment-7646744553)
(2026-12-12, `8d22b3dd` vs LibTorch 2.7.0+cpu). **Current status is not measured
at `afccae1808ea`; a comparable run is still required.** "Eight fixed cases" means
the four rows across both thread counts.

| Fixed case | 1 thread | 8 threads |
|---|---:|---:|
| Forward, compute only | 0.79× · guard | 1.18× · gap |
| Forward, eager untracked | 1.42× · gap | 1.77× · gap |
| Forward, eager tracked | 1.14× · gap | 1.32× · gap |
| Backward, graph built outside timer | 0.84× · guard | 0.96× · guard |

Tracking obligations from #3235:

- **Gate:** all eight cells must reach Tenferro / LibTorch ≤ 1.00× before
  closure; resolve the five historical gaps and check the three guard cells for
  regressions. Report each cell separately.
- **Protocol:** the maintained fixed case in
  [tensor4all/tenferro-benchmark#614](https://github.com/tensor4all/tenferro-benchmark/issues/614#issuecomment-7647205674)
  on evo2, f32 `[2,2]` exp chains of length 10 and 100, slope in µs/op. Publish
  the first run in #3235 with commit, host, timestamp, LibTorch build, settings,
  absolute times, ratios and evidence link; repeat for the final candidate.
- **Required functional AD comparison** (also in #3235, mandatory before
  closure; numbers not measured for this note): pinned LibTorch C++ CPU at
  verified 1 and 8 threads on the
  [latency harness](https://github.com/tensor4all/tenferro-benchmark/issues/548),
  for contiguous f64 `sum(x*x)` n=4 and 4096 (tracked primal, functional `grad`,
  explicit-seed `vjp`, with and without derivative recording), forward + JVP
  (recorded and value-only separately, including LibTorch forward-AD setup and
  teardown), and the higher-order `grad(jvp(f,x,v),x)` composition on
  `sum(x*x*x)`. Report warm median µs/call, spread, delta, ratio, paired
  increment over primal, and separate first-use costs. The 1.00× threshold
  applies only to the eight fixed #614 cells.
- **Counter rule for the gates:** assert per-call counters owned by the call or
  thread-local counters only for proven same-thread work; do not assert on
  process-global test statics (`ai/crate-rules/tenferro-ad.md:35-49`). The
  current higher-order gate uses the thread-local runtime counters
  (`crates/tenferro-runtime/src/lib.rs:112`, `:121`, `:130`;
  `crates/tenferro-ad/src/eager/tests/higher_order_entry_counts.rs:61-88`).

## Scope boundaries from neighbouring designs

- [tensor4all/tenferro-rs#3198](https://github.com/tensor4all/tenferro-rs/issues/3198)
  owns DLPack import and its eager-AD checklist in #3199; extension API and
  DLPack changes stay there.
- [tensor4all/tenferro-rs#3181](https://github.com/tensor4all/tenferro-rs/issues/3181)
  owns moving NN ops out of core and fusion across the extension boundary.
  Recorded derivatives reuse the registered extension rules
  (`crates/tenferro-ad/src/eager/variants.rs:2023-2370`); no extension surface change is proposed here.
- Traced/JIT AD, language bindings, cross-repository changes, dependencies,
  feature flags and new public AD switches are out of scope for #3235.

## Decisions needed from the owner

1. For #3230, one shared prepared-derivative cache with a JVP/VJP discriminant (the audit's recommendation), or separate JVP and VJP entries and limits?
2. Should the whole-journal recorded-JVP cache (#3230) land before the replay fallback is retired, or independently?
3. May the recorded fallback keep emitting an opaque program node (so a second derivative of a fallback result falls back again), or must it record op-by-op too?
4. Who runs the #614 evo2 parity protocol and the #548 functional AD comparison, and is an unavailable evo2 slot a blocker for closing #3235?
5. Open the follow-up implementation issues listed in the PR now, or keep them tracked only in #3235 until this note is accepted?

## Follow-up implementation issues implied

1. **#3230:** cache the prepared derivative program of whole-journal recorded
   JVP like VJP (transform discriminant in the key, limits, clear, stats, and
   entry-point counter tests).
2. Retire the remaining whole-journal fallback gaps (missing metadata/residuals,
   mask limits, unsupported fragments, missing tangents, program nodes) with
   full fallback tests and no partial gradient writes; update D3 and the eager
   guide and tests that assume the old cache.
3. Consolidate `VariantFragment` / `JvpFragment` / `PreparedDerivative` into the
   single derivative-fragment representation and route the recorded fallback
   through it.
4. Full higher-order coverage on supported CPU and CUDA cases, complex
   cotangents, einsum/linalg extension rules, residual lifetimes, and cache
   eviction/clear/target/epoch/direction tests with retained-byte accounting.
5. D3 performance gates and the required functional AD overhead comparison
   against pinned LibTorch C++ CPU at 1 and 8 threads on the #548 harness.
6. LibTorch CPU parity run for the eight #614 cells on evo2, first run posted in
   #3235 and repeated for the final candidate.

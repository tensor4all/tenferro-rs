# Ordinary calls and prepared execution

Start with the ordinary API: call the operation on concrete tensors with the
caller's `&mut engine` last. Use traced execution when a computation is repeated
with compatible shapes. Build the engine and the runtime once and reuse them.
This page uses CPU tensors with **column-major** data. Einsum contraction plans
are documented with `tenferro-einsum` in
[tenferro-sci-rs](https://github.com/tensor4all/tenferro-sci-rs/blob/main/docs/guides/einsum.md).

## Choose by need

| Need | Supported recipe |
|---|---|
| Execute concrete tensors now, without AD | `CoreOps` / `LinalgOps` methods such as `lhs.matmul(&rhs, &mut engine)` |
| Execute eager tensors with AD | `ctx.with_eager_session(&mut engine, \|s\| s.matmul(&lhs, &rhs))?` |
| Repeat a traced computation | Compile once, `prepare` once and `run` with new inputs on the same runtime |

Concrete calls take the engine the caller holds. Borrow it for the whole
sequence of compatible operations instead of rebuilding it per call; nothing is
entered or locked. Eager tensors instead retain their `EagerRuntime`, and each
eager session borrows the same engine; keep inputs in the same runtime and
preserve AD/capture semantics. Do not replace eager work with concrete
operations when gradients are needed.

For repeated traced work, keep the compiled program, the prepared program and
the configured runtime, pass new concrete inputs to `Runtime::run`, and
recompile if the program's input metadata contract changes; register extension
modules before preparation. See the tested
[compile-once example](https://tensor4all.org/tenferro-rs/skill-references/performance-idioms.md).

## One engine across ordinary, eager and prepared work

Concrete operations, eager sessions and prepared runs all borrow the same
engine, so a stage that mixes them keeps one value instead of one per layer:

```text
let mut engine = CpuEngine::serial();
let eager = EagerRuntime::new()?;
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
let runtime = builder.build()?;

let product = lhs.matmul(&rhs, &mut engine)?;
let loss = eager.with_eager_session(&mut engine, |s| s.matmul(&x, &y))?;
let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
let outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
```

Nothing is entered or locked, so there is no scope to nest and no reentry error
to avoid: the `&mut` borrow is the whole exclusion contract. Returned outputs
remain usable after the borrow ends. The ownership rules behind this shape are
in [execution engine ownership](../design/execution-engine-ownership.md).

For steady-state measurement, create inputs, build the engine, compile and
prepare graphs and warm up **before** starting the clock. Stop the clock before
cleanup. Allocation-returning operations still allocate outputs; a shared engine
is not an output-reuse API (the `_into` forms are). Thread count and CPU affinity
remain pool properties. Reusing one engine removes repeated construction, not
every high-level per-call cost, and is not a promise that four threads outperform
one.

## Interpret overhead without inventing a budget

`1 ms = 1000 us = 1,000,000 ns`. Repeated cost is `N × per-call cost`.
For illustration only, 5 us of setup contributes `5 / (1000 + 5) ≈ 0.5%`
beside 1 ms of useful work, but `5 / (1 + 5) ≈ 83%` beside 1 us.
These are arithmetic examples, not measured tenferro constants.

A fixed historical Linux record informs this guidance, not a maintained
“latest benchmark” table:

- [Eager/session attribution, 2026-09-06](https://github.com/tensor4all/tenferro-rs/blob/552b4793/docs/worklogs/issue-1762-eager-session.md):
  library `7dfc0112`, Linux `primerose`, AMD EPYC 7713P, Rust 1.97.1,
  release/faer, explicit one worker and separate affinity to CPU 32. Ten dependent
  2x2 F64 matmuls took median 25.182 us in one shared concrete session versus
  191.056 us through ordinary no-AD eager, **per ten-op chain**, not per call.
  Seven process medians had CV 2.5% and 2.4%; paired eager/shared ratio was
  7.572 [7.414, 7.734] (95% CI). Initial input/backend/leaf construction was
  excluded, final owned result observation included. The gap includes different
  execution/ownership work, not just AD or session entry; production changes
  were deferred.

Follow the linked record for exact source and normalization. For broader or
newer measurements consult [tenferro-benchmark](https://github.com/tensor4all/tenferro-benchmark).
Neither these numbers nor historical Apple measurements are latency promises,
execution thresholds, default-thread results or GPU budgets. GPU transfer and
synchronization require their own measurements. Performance validity is separate
from numerical correctness: INCONCLUSIVE demonstrates neither speedup nor
non-regression. Revalidate examples and measurement provenance when upgrading.
For overhead measurements explicitly configure and verify worker count; CPU
pinning alone does not set it. See [parallelism and caching](parallelism-and-caching.md).

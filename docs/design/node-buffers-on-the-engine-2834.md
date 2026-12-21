# Per-node buffers on the engine (#2834)

**Status:** proposed for [#2834](https://github.com/tensor4all/tenferro-rs/issues/2834). **Design only; nothing is
implemented.** Code described as current is `origin/main` at `d87a554b` (#2831). Refs #2830, #2831, #2206, #2796, #2829.

## Contract this note stays inside

[`execution-engine-ownership.md`](./execution-engine-ownership.md) (#2206), quoted:

> The model is three sentences: the caller owns the computation (graphs, compiled programs, prepared programs, values
> and gradients); the caller owns the execution resources (pools, streams, buffers, scratch, plans tied to device
> handles) through an engine it keeps; and execution is one `run` of a prepared program over borrowed engines, or an
> operation called directly on one borrowed engine.

and its table: *engine* owns "thread pool, buffer pool, N-ary contraction scratch, graph run slots, plan cache";
*caller* owns "values, gradients". **No session, no new lifetime on a public signature.** A session is a scope that
stores caller state across calls; every item below is either deleted, or lives in the engine and is gone between calls.

## The 17.6, item by item

Baseline reproduced on `d87a554b`, this host: **17.68 allocations/node**, 7.10–7.18 µs/node (1 thread), 10.69–10.77
(8 threads shared runtime) (`docs/benchmarks/2834raw/node_cost_main_d87a554b.txt`; issue figures 17.62 / 7.15 / 11.32
come from other sessions). Per #2831's backtrace bucketing ~14 are in `run_cached` + `into_tensor`, ~4 in the plan
phase (AD-side `Vec<bool>` masks, `reads`/`taken`/`results`). The table below is **read from the code**; per-site
counts are step 0 of the measurement.

| Allocation | Code | Is it engine scratch or a value? | Disposition |
| --- | --- | --- | --- |
| driver `Arc` | `ExecutionEngine::event_domain_driver` default: `Arc::new(ImmediateEventDomainDriver)` per run | **Engine state, built per call.** The driver is `&self`, `Send + Sync` and keeps no per-call state (step A gives it the ready token below); it is the engine's, not the call's | `CpuEngine` (`tenferro-cpu/src/runtime_adapter.rs`, which today takes the default) keeps one `Arc` and overrides `event_domain_driver` to clone it; `RecordingEngine` does the same unless it delegates. Refcount only. **Removed** |
| `vec![run]` / `Box<[Run;1]>` | `ScheduledEventDomains::build`, `runs` | Neither: a one-element list inside a private runtime type | Inline small vector (`tinyvec`, already a dependency). **Removed** |
| ready token `Arc` | `ImmediateEventDomainRun::enqueue`, `shared_token` | Per-call object that carries only the domain id | Driver holds a `OnceLock<(EventDomainId, Arc<dyn EventToken>)>`; `begin_run` hands out a clone when the domain matches. **Removed** |
| run `Box` | `Driver::begin_run` → `Box<dyn EventDomainRun>` | **Per-call, and genuinely per-call:** the run is what `retire_run` hands back to the engine, and a CUDA run owns stream events that outlive the call. A domain is an `EventDomainId`, a `Copy` value frozen in the prepared schedule (identity, not state); the *run* is the per-call token | **Stays allocated** in step A (see step B) |
| input `to_vec` | `run_cached`: `inputs.to_vec()` → `RuntimeInputReads` | **Neither scratch nor value: a redundant copy.** `RunSlots::initialize` immediately maps the `Vec` into `ExecSlot::Read` without collecting | `execute_scheduled` takes `&[TensorRead]` and clones each read (a borrow/refcount) into the slots. Nothing is pooled, so no engine involved. **Removed** |
| slot vector | `RunSlots::staged`, one `Vec<Option<ExecSlot<'input>>>` per run | **Engine-owned by the contract** ("graph run slots"), but its element type carries the call's `'input` | Needs engine storage with the lifetime erased. No existing surface holds it (below). **Step B** |
| output vector | `collect_outputs` → `Vec<Output<'a>>`, the return value of public `run_cached` | **A value in disguise: the caller's.** It is moved out to the caller | **Not poolable. Stays.** |
| `into_tensor` collect | `eager.rs::run_prepared_proved_on`: `.map(into_tensor).collect::<Vec<Tensor>>()` | **A value** (`Vec<Tensor>`), AD-internal, and `Output`→`Tensor` changes size so no in-place reuse | The AD loop owns it: collect into a small inline vector it owns (≤2 outputs on this path). Not engine. Optional, gated on measurement |
| per-instruction vectors (~6) | inside `execute_backend_op` and the fusion/transfer helpers | Kernel scratch: the engine's | Out of scope; step 0 attributes them |

**Values stay values.** The payload of a computed `Tensor` is already pooled correctly: `HostAllocation` holds one
`hostbuf::Buffer` owner (`tenferro_tensor::HostBuffer`), so a pooled block returns to the engine's `BufferPool` when
the *caller* drops the last owner, and is simply freed or released if the pool or foreign owner is gone. What the
caller owns is the handle; the engine owns the memory behind it. This note does not touch that.

## Borrowing shape

- **After the call** a node's output is `Output::Owned(Tensor)`, moved to the caller, who owns it exactly as today.
  Nothing is "taken from the engine": there is no engine-backed buffer handed over, so the contract needs no new
  sentence about post-call ownership.
- **Next node's input is that output:** the AD loop lends it as `TensorRead::from_tensor(&t)` (borrow of the caller's
  value). If the next node returns it unchanged, the result is `Output::Borrowed` with the same `'a`; the existing
  lifetime already ties it to the caller's tensor.
- **A second thread cannot re-enter, structurally.** `run_cached(&self, engine: &mut dyn ExecutionEngine, ..)` and every
  `Engine` operation take `&mut`. Everything step A adds is a local, a field of the engine, or a private runtime type;
  step B's scratch lives in the engine. Reaching the same scratch from two threads needs two live `&mut` to one engine,
  which the borrow checker rejects; moving the engine to the other thread ends the first borrow. `Runtime` is shared
  (`&self`) but keeps none of it. The acceptance includes a `compile_fail` doctest asserting that two scoped threads
  cannot both call `run_cached` on one engine, so this is checked rather than promised.

## Where it is implemented

1. **Step A: what exists, one public type changes** (`ImmediateEventDomainDriver` stops being a `Copy` unit struct: it owns the ready token; no function or trait signature changes. Implemented in #2840; D3 MLP t1 is +0.6% against a "no case slower beyond noise" criterion, recorded in `docs/benchmarks/2834-step-a-summary.md`.) (runtime-private edits in `execution.rs`, `event_domain.rs`; one override in
   `tenferro-cpu` (and `RecordingEngine` if it does not delegate); est. 60–90 lines with tests, so it lands separately). Removes four:
   driver `Arc`, `Box<[Run;1]>`, ready token, `to_vec`: **17.68 → ≤ 13.7**. It uses `event_domain_driver`, `retire_run` and
   `tinyvec`, all existing.
2. **Step B: not implemented, signature only (stop here).** Reusing the slot vector (and the run `Box`) needs engine
   storage the runtime can reach through the trait. `ExtensionCacheStore` is not it: it is a bounded LRU with limits and
   statistics for extension executors. The only honest form is one accessor:

   ```rust
   // tenferro_runtime, additive. RunScratch is an opaque, lifetime-free struct; the slot Vec inside is lifetime-erased
   // and always empty between calls. No session, no lifetime parameter, no value crosses it.
   pub trait ExecutionEngine: Engine {
       fn run_scratch(&mut self) -> &mut RunScratch;
   }
   ```

   It is a **contract change** (every implementor, including CUDA and extension engines, must carry the field, and the
   erased-lifetime vector is an `unsafe` boundary), so it is a maintainer decision, and it buys one malloc (~25 ns of
   7.1 µs). Recommendation: **do not take step B unless step A's measurement shows the allocator still matters.**
3. **Not proposed:** pooling `Vec<Output>` or `Vec<Tensor>`; a run-recycling free list behind `retire_run`.

## Acceptance measurement (fixed before implementation)

Harness: `crates/tenferro-ad/tests/node_cost.rs` unchanged (200-node `sin` chain + `reduce_sum`, counting global
allocator, backward phase, mean of 3 rounds), A/B interleaved against `origin/main` on one host state, command:
`env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS cargo test -p tenferro-ad --release --test node_cost -- --ignored --nocapture --test-threads=1`.

| Metric | Baseline (issue / this host) | Step A passes when |
| --- | --- | --- |
| allocations/node | 17.62 / 17.68 | **≤ 13.7** |
| µs/node, 1 thread | 7.15 / 7.10–7.18 | **not above the paired main run by more than its 0.08 spread** |
| µs/node, 8 threads, one shared runtime | 11.32 / 10.69–10.77 | **same rule** |
| D3 floor, ratio vs main (MLP / SVD64 / SVD512 backward) | 0.551 / 0.966 / 0.993 | **unchanged, no case slower beyond noise** (`d3raw` harness, 3 reps t1, 2 reps t8) |
| gradient | `[0.05274850989718443, 0.012650142358062133, 0.004523485147900727]` | bit-identical |
| re-entry | n/a | `compile_fail` doctest present and failing to compile |

**Expected effect, stated as an estimate:** four malloc/free pairs at 20–40 ns is 0.1–0.2 µs of 7.1, about 2%, near
the measurement noise. The deliverable of step A is the allocation count and the removal of redundant per-call
objects; a µs claim is made only if the paired runs separate. Step 0, before any code: rerun with the throwaway
backtrace-bucketing allocator to turn the table's "read from the code" into counted sites.

## What does not move

The prepared program (`Prepared`, schedule, regions); AD fragments and the variant table; `Runtime::run` and `run_cached`
signatures and their `Vec<Output<'a>>` return; `ExecutionEngine` and `Engine` trait signatures in step A; every
`Tensor` and gradient the caller owns, and the `HostBuffer` pooled-return payload path.

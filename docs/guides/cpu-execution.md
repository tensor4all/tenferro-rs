# CPU Execution and Thread Pools

tenferro never builds threads. The caller builds a `Pool` (or decides to use
none), hands it to `CpuEngine::new`, and keeps the engine for as long as the
computation needs it. Thread count, affinity and nesting are properties of the
pool you build.

One mechanism decides where CPU work runs and how many tasks run at once: the
placement token `threadteam::Exec`, a reference to the engine's pool plus a
thread budget. The engine mints one token for each operation; every kernel that
can fan out takes it as its last parameter and splits it (`fork`,
`for_ranges`, `external`). A token cannot be copied and every parallel entry
consumes it, so the number of tasks running at once under one operation is at
most its budget, at every nesting depth. `threadteam` is the only crate of the
stack that starts tasks; `tenferro-cpu` re-exports `Pool` and `PoolBuilder`, and the
`threadteam` crate itself, so the token is named
`tenferro_cpu::threadteam::Exec` and you need no separate dependency. (It is
not re-exported at the root: `CpuEngine::exec` returns the different
`tcontract_exec::Exec` bundle.)

Do not add your own `threadteam` dependency: name the pool and token through
`tenferro_cpu::Pool` and `tenferro_cpu::threadteam`. A second `threadteam`
version builds silently, and its `Pool` and `Exec` are different types that
cannot be handed to tenferro. If you must depend on it directly, pin the
version that `tenferro-cpu` resolves and check that `cargo tree -d` lists no
second `threadteam`.

For the dispatch cost of an operation once the engine exists, see
[Dispatch and Engine Cost](dispatch-and-engine-cost.md).

## The Caller Owns The Pool

`CpuEngine` has three constructors covering two execution modes:

- `CpuEngine::new(pool)` takes over a `tenferro_cpu::Pool` you built
  (best-effort). Every operation may use all of its workers; a pool of two or
  more workers becomes a `threadteam::Team` owned by the engine. If its members
  cannot all be reserved within the 10-second retry budget, `CpuEngine::new`
  emits one diagnostic warning to `stderr` (naming the requested width, elapsed
  retry duration, refusal reason, `has_team() == false`, and
  `num_threads() == 1`), drops the pool, and returns a usable serial engine
  (never on Rayon).
- `CpuEngine::try_new(pool)` takes over the same `Pool`, applies the same
  10-second retry budget, and returns `Err(TeamReservationError)` instead of
  falling back to serial execution. It writes nothing to `stderr` and hands the
  pool back unchanged through `TeamReservationError::into_pool()`. Benchmarks
  and strict callers that cannot accept silent or logged serial degradation
  should use `CpuEngine::try_new(pool)` (or assert `engine.has_team()` after
  `CpuEngine::new`). A one-worker pool needs no team and succeeds immediately
  as a serial engine (`has_team() == false`, `num_threads() == 1`).
- `CpuEngine::serial()` has no pool at all: every operation runs on the calling
  thread, and no pool is started or entered.

**Why team reservation retries for 10 seconds.** A `threadteam::Pool`'s default
per-attempt acquisition timeout is 2 ms, so a reservation made immediately
after the workers were started or on a momentarily busy host can be refused
even when the pool is healthy. Both `CpuEngine::new` and `CpuEngine::try_new`
retry `Pool::into_team` every 5 ms for up to **10 seconds** — matching the
acquisition timeout used by the provider test suites — so brief contention
recovers without warning or error instead of degrading a measurement or
production run to serial execution, while still bounding the wait when the
workers genuinely cannot be reserved. `CpuEngine::new` warns once per failed
construction (not once per process) because construction is coarse-grained and
already bounded by the 10-second budget, so a second failed engine construction
later in the process is never hidden.

Build the pool with `Pool::builder()`. You set the width, optionally name or pin
the workers (`thread_name`, `on_start`), and build. The builder reserves a 16 MiB
worker stack by default, which the CPU providers need:

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#cpu_execution_28 -->
```rust
use tenferro_cpu::{Pool, CpuEngine};

// The caller owns the pool: tenferro builds no threads of its own.
let pool = Pool::builder().threads(4).build()?;
let engine = CpuEngine::new(pool);
println!("workers={}", engine.num_threads());
```
<!-- end-snippet-source -->

To fail with a typed error (and keep ownership of the pool) instead of falling
back to serial execution, use `CpuEngine::try_new`:

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#cpu_execution_try_new -->
```rust
use tenferro_cpu::{CpuEngine, Pool};

// Fail fast instead of falling back to serial execution if the pool's workers
// cannot be reserved within the 10-second retry budget.
let pool = Pool::builder().threads(4).build()?;
let engine = CpuEngine::try_new(pool)?;
assert!(engine.has_team());
assert_eq!(engine.num_threads(), 4);
```
<!-- end-snippet-source -->

The worker stack size matters: provider code recurses with large private
frames, and the 2 MiB `std::thread` default aborts with a stack overflow at
moderate matrix sizes. That is why `PoolBuilder` defaults to 16 MiB; lower it
with `stack_size` only for pools that never run provider code.

## Affinity, NUMA, And Nesting

Because the pool is yours, affinity and NUMA locality are your decision. The
portable ways to express them are:

- build the pool on a thread whose CPU affinity mask is already the set you
  want (`taskset`, `sched_setaffinity`, a cgroup cpuset, a scheduler), so every
  worker it creates inherits that mask;
- pin the whole process, or run one process per locality domain;
- choose a smaller pool instead of oversubscribing an outer one.

Pinning workers restricts where computation may run. It does **not** make tensor
allocation NUMA-local, choose a first-touch policy, migrate existing pages, or
configure page interleaving. Applications that require memory locality must
arrange allocation/first-touch or OS memory policy separately and measure the
result on their deployment topology.

A serial engine is the safe way to run inside a pool you already own, because
it never enters a pool:

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#cpu_execution_29 -->
```rust
use tenferro_cpu::CpuEngine;

// A serial engine has no pool at all: every operation runs on the calling
// thread, so it is safe to use from inside a pool the caller already owns.
let engine = CpuEngine::serial();
assert_eq!(engine.num_threads(), 1);
```
<!-- end-snippet-source -->

## Direct faer calls on the engine's team

Downstream code that needs a faer routine not exposed by tenferro calls faer on
the host slices it borrows from the tensor. A multi-thread `CpuEngine` moves its
pool into a `threadteam::Team` at construction, so its members stay reserved
for the engine's lifetime. `CpuEngine::exec` lends the engine's provider bundle;
its token carries the team, and faer runs on it as `Par::Team`. A serial or
one-worker engine carries no team and stays `Par::Seq`. tenferro never uses
`Par::rayon`:

```text
let mut exec = engine.exec()?;
let mut token = exec.token();
if token.carries_team() {
    token.team(|team| faer_operation(..., Par::Team(team)))?;
} else {
    faer_operation(..., Par::Seq);
}
```

This keeps direct faer work on the same threads as tenferro's own operations.
tenferro hands out no `faer::Par`; spell the types with `tenferro_cpu::faer`
(the build tenferro links) to avoid compiling a second faer into one binary.

Work that should keep the engine's guarantees runs inside
`engine.with_exec(|exec| ..)?` rather than on `engine.exec()?`: the closure gets
the same bundle, a panic
inside it marks the engine broken, a broken engine refuses the call with
`CpuEngineError::Broken`, and the engine cannot be re-entered from the closure.

An engine is single-threaded by contract: operations take `&mut CpuEngine`, and
the token minted for an operation borrows the engine's team exclusively
(`threadteam::Team::exec_mut`). A second token of the same engine cannot exist
while the first lives — the compiler rejects re-entry and concurrent calls — so
there is no leader gate, thread id read, or Condvar at token creation. Build
one engine per thread (for example one per lane) and let each thread lead its
own engine; an engine moves between threads freely, one thread at a time.

Token creation and team activation differ. The exclusive root defers its team
setup to the first entry with two or more participants; a width-1 operation
mints the token, runs inline, and never activates the team, while a large
operation activates that root once. Idle team members spin for 200 ms after the
last operation, then park without using CPU; they stay reserved until the
engine is dropped.

## Lanes

`CpuEngine::with_lanes(&shares, &mut pools, |index, lane| ..)` splits the
engine's thread budget into one lane per entry of `shares` (the shares must be
nonzero and sum to at most the budget), pairs each lane with a caller-owned
`BufferPool`, and runs the closure once per lane, concurrently. The `lane` it
receives is a `&mut dyn Engine`, so the ordinary `tenferro_linalg::LinalgOps`
grammar runs on it unchanged.

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#cpu_execution_lanes -->
```rust
use tenferro_cpu::{linalg_interop::BufferPool, CpuEngine, Pool};
use tenferro_linalg::{LinalgOps, Svd};
use tenferro_tensor::Tensor;

let mut engine = CpuEngine::new(Pool::builder().threads(2).build()?);
// One pool per lane, owned by the caller and reused across calls.
let mut pools = [BufferPool::new(), BufferPool::new()];
let a = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, 0.0, 1.0])?;
let b = Tensor::from_vec_col_major(vec![2, 2], vec![3.0_f64, 0.0, 0.0, 1.0])?;
let results = engine.with_lanes(&[1, 1], &mut pools, |index, lane| {
    let input = if index == 0 { &a } else { &b };
    input.svd(lane)
})?;
for result in results {
    let Svd { s, .. } = result?;
    assert_eq!(s.shape(), &[2]);
}
```
<!-- end-snippet-source -->

Only `svd`, `svdvals`, `qr`, `eigh`, `eigvalsh` and `eigvals` run in a lane.
Every other operation, linalg or not, returns `Unsupported` on a lane; use a
`CpuEngine` for those. A lane draws every output and the provider workspace
from its own pool, and the engine's own pool is untouched. Reusing the same
pools across calls is what makes the steady state allocation-free: a cold first
call allocates, later calls with the same shapes make no host allocation for
operands of rank 8 or less. A negative-stride input is gathered once into a
buffer taken from the lane's pool and handed back afterwards, so the zero
steady-state allocation promise holds only for inputs without negative strides.
The results are bit-identical to the engine entries on the same logical matrix.

## Scratch and materialization in CPU extensions

Use the executor and buffer pool already borrowed from the engine; do not
create another pool inside an operation. `with_borrowed_cpu_engine` gives the
callback the lane's executor and buffer pool. If the engine is not a borrowed
CPU lane, the helper returns `None` without calling the callback.

`with_materialized_tensor_read` borrows an owned tensor directly. Passing a
view instead can allocate a temporary host buffer and copy the view on the
supplied executor. The helper returns the temporary buffer to the pool on
success or an ordinary error. Prefer a provider that accepts strided reads
when one is available.

`ContractionWorkspaces` is separate from the buffer pool and the plan cache.
It retains initialized contraction scratch by scalar type so repeated calls can
reuse storage. A request can grow or allocate scratch even when the retention
limit is zero; the limit applies after the callback, not to peak memory.
Callbacks should not reenter the same workspace store.

## Outer Loops Around tenferro Calls

Programs often loop over independent items (k-points, frequencies, samples)
and call tenferro inside the loop. Which level gets the threads depends on the
size of the inner operation:

| Inner work | Pattern |
| --- | --- |
| Large: a GEMM, `inv`, `solve` or `eigh` of order around 1000 or more | Keep the loop serial. Hand the pool to one `CpuEngine::new(pool)` and reuse that engine for every item; each call uses every worker. |
| Many small items | Fork the loop on your own `Pool` and give each task one `CpuEngine::serial()`, reused for every item of that task. Share one plan cache through `CpuEngine::with_plan_cache`. |
| Mixed: each item is large enough to want a few threads | Only the decompositions can take a share of the threads: [lanes](#lanes) run `svd`, `svdvals`, `qr`, `eigh`, `eigvalsh` and `eigvals`. There is no supported way to give a forked job a share of the threads for `matmul`, `einsum`, `inv` or `solve`; use one of the two patterns above. |

The order of 1000 is a starting point, not a threshold; measure your own sizes.
A forked job's token cannot become an engine's pool, so a serial engine inside
a fork discards that job's share of the threads. That is right for small items
and wrong for a large inner operation, where the loop should stay serial
instead. Do not build a pooled engine inside each job either: every job would
then start its own workers on top of the outer pool.

The many-small-items pattern keeps the pool for the loop and forks it through
`tenferro_cpu::threadteam::Exec`:

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#cpu_execution_outer_loop -->
```rust
use std::num::NonZeroUsize;
use std::sync::Mutex;
use tenferro_cpu::threadteam::Exec;
use tenferro_cpu::{CpuEngine, CpuPlanCache, Pool};
use tenferro_runtime::{CoreOps, TypedTensor};

// Many small, independent items: the outer loop owns the threads, so keep the
// pool for the loop instead of handing it to an engine.
let pool = Pool::builder().threads(2).build()?;
let items = (0..8)
    .map(|k| TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![k as f64, 0.0, 0.0, 1.0]))
    .collect::<Result<Vec<_>, _>>()?;
let plans = CpuPlanCache::new();
let slots: Vec<Mutex<Option<tenferro_tensor::Result<TypedTensor<f64>>>>> =
    items.iter().map(|_| Mutex::new(None)).collect();
Exec::new(&pool, pool.width().get())?.for_ranges(items.len(), NonZeroUsize::MIN, |range| {
    // One serial engine per task, reused for every item of its range and
    // sharing one plan cache. A serial engine never enters a pool, so the
    // outer loop is not oversubscribed.
    let mut engine = CpuEngine::serial().with_plan_cache(plans.clone());
    for i in range {
        let square = items[i].matmul(&items[i], &mut engine);
        *slots[i].lock().expect("no job panicked") = Some(square);
    }
});
for (k, slot) in slots.into_iter().enumerate() {
    let square = slot.into_inner().expect("no job panicked").ok_or("every item ran")??;
    assert_eq!(square.host_data()?, &[(k * k) as f64, 0.0, 0.0, 1.0]);
}
```
<!-- end-snippet-source -->

`for_ranges` hands each task one contiguous range of items, so each task
builds one engine and reuses it for the whole range.

## Batched Operation Strategy

Lane selection, batching, and the per-item route for batched work
(strided-batched GEMM, packed LU factor/solve, and the batched linalg families)
belong to the lower numerical libraries: cpueinsum and tlinalg.
tenferro passes one `tcontract_exec::Exec` bundle (the placement token, the
engine's workspace and a batch policy), and the lower library decides its own
lanes within the token's budget by forking it.

The policy vocabulary is re-exported from `tcontract-exec`: `CpuBatchPolicy` is
`tcontract_exec::BatchPolicy`, `CpuBatchStrategy` is `BatchStrategy`, and
`CpuBatchThresholds` is `WorkModel`. The old `OuterParallel`/`ProviderItems`
spellings are now `Outer`/`Inner`; `Sequential` and `Auto` are unchanged (the old
vendor-dimension cutoff is not restored).

Precedence is the innermost scope, then the engine default:

1. `tenferro_cpu::with_batch_policy(engine, policy, |engine| ...)` scopes an
   override to the callback and restores the previous policy on return, error
   and unwind. Wrapping a single operation expresses a per-operation choice; a
   non-CPU engine is rejected with a typed unsupported error.
2. `CpuEngine::with_batch_policy(policy)` sets the engine default when the
   engine is built. The default is `Auto`.

`Auto` is resolved inside the lower library and keeps that library's route rule
until the shared work model lands (tcontract-rs#123 step 3): `tlinalg`'s
64-extent RHS cutoff in the linalg lane and `cpueinsum`'s width rule in the
contraction lane. A forced strategy is honored or refused, never silently
downgraded to `Auto`.

A contraction whose axes are all batch axes is an elementwise product and never
lowers to per-element GEMMs.

## Where Parallel Work Runs

An operation starts on the calling thread. Its exclusive token is minted for
every operation, but the team is activated and the token enters the engine's
pool only when an entry splits the work into more than one task, so small
operations never pay a pool entry or activate the team, and a serial engine
never touches a pool. A fork divides the budget among its children, so nested
work inside a partition stays within that partition's share.

Every kernel that can fan out takes the same token, so an operation adjacent to
a GEMM still runs on the engine's pool, never on an unconstrained global one.

Supported Host instructions and session-capable GEMM instructions share one
engine. Extension runtimes that cannot execute through `Engine` remain explicit
boundaries.

## Diagnostics

Use `CpuEngine::num_threads()`,
`CpuEngine::batch_policy()`, `CpuEngine::buffer_pool_stats()`, and
`CpuEngine::plan_cache()` for logs:

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#cpu_execution_30 -->
```rust
let engine = tenferro_cpu::CpuEngine::new(
    tenferro_cpu::Pool::builder().threads(2).build()?,
);
println!(
    "workers={} batch_policy={:?}",
    engine.num_threads(),
    engine.batch_policy()
);
```
<!-- end-snippet-source -->

`tenferro_cpu::runtime_engine_id()` names the engine kind the runtime
registration binds to, and `runtime_engine_registration_with_id` lets one
process register two CPU engines under distinct IDs. The engine carries no
placement or domain identity: two engines differ by the pool they own and by
the ID the caller registered them under.

### Releasing the plan cache

`CpuEngine::plan_cache()` is more than a log source: it is the handle that
releases the memory a long-running process accumulates.

**What the cache holds.** Plan tables: compiled contraction plans with their
metadata and scatter maps, which are O(rank) since tcontract-rs#222. It does
not hold operand buffers, and it is not the buffer pool.
`CpuEngine::reset_buffer_pool()` therefore does **not** touch plans. This is
also why the CPU has no counterpart of the GPU release threshold (#2706): the
GPU side tunes a workspace *pool*, the CPU side retains plan *tables*, and the
two are different memory with different knobs.

**How to release it, in two levels.**

- `engine.plan_cache().clear()` drops plans only. Call it between independent
  phases of a long-running process. It takes `&self`, and it drops the plans
  of every engine that shares the cache (`CpuPlanCache` clones share).
- `engine.clear_runtime_caches()` drops plans, the buffer pool and the
  extension caches together. It is `#[doc(hidden)]`, an internal convenience
  rather than a supported entry point, so do not build on it. Its public
  pieces are `plan_cache().clear()` and `reset_buffer_pool()`; the extension
  caches have no public handle on the engine, so only `clear_runtime_caches()`
  releases them.

<!-- snippet-source: docs/tutorial-code/src/bin/core_tensor_snippets.rs#cpu_execution_plan_cache_release -->
```rust
let mut engine = tenferro_cpu::CpuEngine::serial();
// ... run one phase of work ...
engine.plan_cache().clear(); // plan tables only
engine.reset_buffer_pool(); // buffers only; plans are untouched
assert_eq!(engine.plan_cache().stats().entries, 0);
```
<!-- end-snippet-source -->

**Why the bound is bytes, not a count.** Before tcontract-rs#222 a plan carried
one `i64` per index of each role group, so a plan with large free groups
reached 0.4 to 7 GiB and plans differed by five orders of magnitude; on n30m14,
128 entries with no byte limit held 15.1 GiB and 32 entries 4.5 GiB. #222
replaced those tables with an O(rank) scatter map, so a plan is now a few KiB
even for a two-qubit gate on a 26-qubit complex64 state. The bound stays in
bytes because what a plan retains still scales with its size, not with an entry
count.

**What the 1 GiB default means.** `CpuPlanCache::contraction_limit_bytes()`
defaults to 1 GiB (`set_contraction_limit_bytes` changes it). Since #222 it is
a safety cap rather than a working limit: the eight-plan reproducer of #2742
reports 683,680 B and n30m14's 122 plans 1,851,744 B, both `retained_bytes`
including the slot table, so no ordinary workload reaches 1 GiB and the bound
does not evict. The bound itself counts only the plans' own bytes;
`stats().retained_bytes` also counts the slot table and the key layouts, so it
is the larger of the two.

The pre-#222 measurements are in
[`docs/worklogs/2026-11-28-cpu-plan-cache-bound-2742`](../worklogs/2026-11-28-cpu-plan-cache-bound-2742/README.md).
The post-#222 rerun is in tenferro-rs#2742 (2026-12-01, tcontract-exec 0.14 /
tcontract 0.15 on main `b7107143`).

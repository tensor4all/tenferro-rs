# Parallelism and Caching

tenferro keeps CPU parallelism and execution caches explicit. Use this page to
control CPU thread counts, avoid provider oversubscription, and release cached
memory in long-running processes.

The caller owns the pool, so thread count and affinity are pool properties. For
how to build the pool, affinity/NUMA guidance, and the location of elementwise
Rayon work, see
[CPU Execution and Thread Pools](cpu-execution.md).

For tensor memory layout and column-major buffers, see
[Memory Order](memory-order.md). That is part of the tensor data model, not the
parallelism contract.

For measured per-call dispatch and Rayon worker handoff costs, batching and
one-thread alternatives, see [Dispatch and Engine Cost](dispatch-and-engine-cost.md).

## CPU Backend Provider

There is one CPU provider and no feature combination that changes it; thread
ownership is described in [Choosing A Backend](choosing-a-backend.md). This page
keeps the runtime mechanics below.

## CPU Thread Count

Build one pool with the width you want when one engine should carry a fixed CPU
parallelism policy:

<!-- snippet-source: docs/tutorial-code/src/bin/execution_snippets.rs#parallelism_and_caching_1 -->
```rust
use tenferro_cpu::{Pool, CpuEngine};

let pool = Pool::builder().threads(4).build()?;
let engine = CpuEngine::new(pool);
assert_eq!(engine.num_threads(), 4);
```
<!-- end-snippet-source -->

A `Pool` built without an explicit `threads` uses the process-visible CPU count;
no environment variable changes it, so the width of a pool is always visible at
the call that builds it. Pass the width you want:

```text
let threads = std::env::var("MY_APP_THREADS")?.parse()?;
let engine = CpuEngine::new(Pool::builder().threads(threads).build()?);
```

The operation's placement token hands the engine's worker count to faer-backed
kernels as a plain width (`Exec::external`). A serial engine uses sequential
faer execution; a pooled engine uses faer's parallelism with that width, on the
engine's pool.

## CPU Operation Parallelism

The `CpuEngine` owns the workspace and the buffer pool; the pool it computes on
is the `Pool` the caller passed to `CpuEngine::new`. Each operation mints one
placement token (`threadteam::Exec`) from that pool. The operation starts on
the calling thread and the token enters the pool only when an entry splits the
work into more than one task. No ambient pool is ever an implicit fallback, and
`CpuEngine::serial` never enters any pool.

| Operation family | Threading behavior |
| --- | --- |
| Elementwise and analytic ops | Shared typed paths use `strided-basic`, ordinary dtype dispatch uses `strided-kernel`, and erased fused replay uses `strided-fused`; all take the operation's token as their last argument and run on the engine's pool within its budget. |
| Reductions | sum/product erased replay and typed max/min reductions take the same token and never use an ambient pool. Upstream strided plan coverage determines whether a specific multi-axis reduction shape can actually partition work. |
| View materialization, transpose/permute, broadcast, convert, and diagonal extraction | Strided copy/map kernels take the same token; layout fallback and linalg input materialization are included. |
| `dot_general` | faer receives `Par::Team` only for a width above one on a team token (a multi-thread engine); a plain or serial token receives `Par::Seq`. Direct downstream faer calls use `CpuEngine::exec()?` and `token.team(..)` when `token.carries_team()`; tenferro hands out no `faer::Par`. |
| Indexed gather/scatter and dynamic slice/update | These delegate to strided erased plans with the operation's token; upstream strided plan coverage determines whether a specific indexed plan can actually partition work. |
| Slicing, padding, concatenation, reverse, triangular masks, and `embed_diagonal` | These are dedicated sequential CPU loops today because their per-output indexing patterns do not yet have a strided-kernel/backend-native parallel primitive. They still run on the engine, and source comments mark the intentional sequential path. |

CPU affine-strided copy, permutation, broadcast, map, zip-map, and axis
reduction delegate to `strided-rs`, while tenferro supplies operation semantics,
validation, dtype and placement checks, error translation, and execution
resources. Einsum/dot-general is the benchmark-backed tenferro exception:
tenferro owns its planning, optimized preparation, and provider integration.

Even a host-to-host materialization goes through the engine. The engine owns a
persistent buffer pool, can allocate an uninitialized output when the copy fully
overwrites it, and runs the kernel on the caller's pool through the operation's token. A pool-free copy, a
temporary buffer pool, or a process-global pool would create a second
memory and threading policy. Memory reuse and thread policy are execution
resources, not tensor metadata.

Use the engine's canonicalization operation when a metadata-only view must
become compact:

<!-- snippet-source: docs/tutorial-code/src/bin/execution_snippets.rs#parallelism_and_caching_2 -->
```rust
use tenferro_cpu::{Pool, CpuEngine};
use tenferro_tensor::{TensorStructural, TypedTensor};

let tensor = TypedTensor::<f64>::from_vec_col_major(
    vec![2, 3],
    vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
)?;
let transposed = tensor.as_view().transpose_view([1, 0])?.into_tensor_read()?;
let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
let compact = engine.to_contiguous_read(transposed)?;

assert_eq!(compact.shape(), &[3, 2]);
assert_eq!(compact.as_slice::<f64>()?, &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
```
<!-- end-snippet-source -->

Canonicalization preserves placement; it does not silently upload host data or
download device data.

## CPU Library Threads

tenferro passes `Sequential` or the selected pool with a thread budget to the
lower numerical library (cpueinsum, tcontract, tlinalg), and the lower library
decides its own lanes within that budget. There is no vendor-internal thread
pool to configure.

## Avoid Oversubscription

Do not accidentally multiply outer application parallelism by inner kernel
parallelism. Before you parallelize an outer loop, decide which level gets the
threads: when the inner operation is large (a GEMM, `inv`, `solve` or `eigh`
of order around 1000 or more), keep the loop serial and give the pool to one
engine instead. The
[outer-loop decision guide](cpu-execution.md#outer-loops-around-tenferro-calls)
covers that case, many small items, and the mixed case. If an outer loop already
runs many independent tenferro calls in parallel, give each task a serial engine:

<!-- snippet-source: docs/tutorial-code/src/bin/execution_snippets.rs#parallelism_and_caching_3 -->
```rust
use tenferro_cpu::CpuEngine;

// One serial engine per task of an outer loop that already runs on your pool:
// it never enters a pool, so it cannot oversubscribe the outer one.
let engine = CpuEngine::serial();
assert_eq!(engine.num_threads(), 1);
```
<!-- end-snippet-source -->

Name the pool and the token through `tenferro_cpu::Pool` and
`tenferro_cpu::threadteam`; do not add your own `threadteam` dependency. A
second version builds silently, and its pool cannot be handed to tenferro. If
you must depend on it directly, pin the version that `tenferro-cpu` resolves
(`cargo tree -d` lists no second `threadteam`).

For benchmarks, pin all relevant thread counts and report them with the result.
Bitwise-identical results are promised at a fixed thread count only, never across
thread counts: see [Reproducibility](../spec/reproducibility.md).

When the host already partitions coarse work across caller-owned pools,
give each partition its own `CpuEngine` over its own pool. One computation uses
one engine at a time (every operation takes `&mut`), so a partition must admit
at most one coarse tenferro operation per pool and account for any physical CPU
oversubscription itself. This is a static split of the host into separate
pools, sized by you up front; it does not hand a job of one forked loop a share
of that loop's threads. See
[CPU Execution and Thread Pools](cpu-execution.md).

## Reuse Runtime State

Reuse execution objects when you repeat related work:

- `tenferro_runtime::Runtime` retains immutable engine/extension registration
  snapshots, prepared-plan cache entries, and registered runtime cache owners
  for the `Runtime::prepare` / `Runtime::run` pipeline.
- `EagerRuntime` retains eager extension plans and compiled inner extension
  programs across immediate operations. It stores no engine: every eager call
  takes the one the caller holds and registers it with the runtime on first
  use.
- `GraphCompiler` retains graph lowering and static extension planning caches.
  Its compiled artifact keeps semantic program plus compiler options, not
  backend staging.
- `Runtime` owns prepared-plan caching and registered runtime cache owners.
  CPU buffer pools and extension caches remain owned by the caller-held engine
  that the registration describes.

<!-- snippet-source: docs/tutorial-code/src/bin/execution_snippets.rs#parallelism_and_caching_4 -->
```rust
use tenferro_cpu::{Pool, CpuEngine};
use tenferro_runtime::{GraphCompiler, Runtime};

let mut compiler = GraphCompiler::new();
let engine = CpuEngine::new(Pool::builder().threads(4).build()?);
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
let runtime = builder.build()?;
```
<!-- end-snippet-source -->

Short-lived scripts can usually ignore cache tuning. Services, notebooks, and
benchmark harnesses should treat caches as part of runtime resource management.

## Cache Limits

Runtime, compiler, eager, and CPU backend caches are bounded by default and can be
configured independently.

<!-- snippet-source: docs/tutorial-code/src/bin/execution_snippets.rs#parallelism_and_caching_5 -->
```rust
use std::num::NonZeroUsize;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::ExtensionCacheLimits;

let mut engine = CpuEngine::serial();
let limits = ExtensionCacheLimits::new(
    NonZeroUsize::new(128).ok_or("positive cache-entry limit")?,
)
.with_max_retained_bytes(
    NonZeroUsize::new(64 * 1024 * 1024).ok_or("positive cache-byte limit")?,
);
engine.set_extension_cache_limits(limits);
assert_eq!(engine.extension_cache_limits(), limits);
```
<!-- end-snippet-source -->

The extension cache store defaults to 256 entries and 64 MiB of logical
retained bytes (`DEFAULT_EXTENSION_CACHE_RETAINED_BYTES`), on CPU and CUDA
engines alike; it counts the bytes entries report, not allocator overhead or
RSS, and a CUDA entry may include an explicit estimate for a device-resident
vendor table it keeps. Set the limit in one call with
`set_extension_cache_limits` and read it with `extension_cache_limits`;
shrinking evicts least-recently-used entries immediately. Taking the store,
calling `set_limits`, and restoring it still works for standalone stores but is
no longer needed for the engine limit. An entry that alone exceeds the byte
bound is dropped at insertion: `put` returns `false` and the store increments
`over_limit_insertions`. Raise the byte bound when an extension's retained
plans or reusable execution state exceed 64 MiB and rebuilding them on every
call costs measurable time; per-node scratch belongs to the engine's buffer
pool instead.

For CPU engines, the buffer pool has its own retention limit:

<!-- snippet-source: docs/tutorial-code/src/bin/execution_snippets.rs#parallelism_and_caching_6 -->
```rust
use tenferro_cpu::CpuEngine;

let mut engine = CpuEngine::serial();
engine.set_buffer_pool_limit_bytes(32 * 1024 * 1024);
```
<!-- end-snippet-source -->

The limit is a byte cap on recycled capacity and defaults to 100 MiB. An output
larger than the cap cannot come back through the pool, so every call allocates a
fresh destination and can fault on first write inside the operation; a fresh
large contraction output is pre-touched by the parallel pass below, but
elementwise outputs such as `sqrt` are not. On one x86-64 core a fresh 256 MiB
`f64` destination costs roughly 110 ms of page faults, where the same `sqrt`
over a reused destination takes about 22 ms. Size the limit to
the outputs a run keeps cycling through, and leave it small when it only serves
small scratch. The cap stays a bound either way; only its value is
workload-specific, and `TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES` sets it once for
every engine the process creates.

## Pooled Buffers and Owned Results

An operation's output is backed by the engine's buffer pool. Taking it out as
an owned `Vec` with `into_vec_col_major()` transfers the whole pooled
allocation, not just the logical result: a 32 KiB result can carry a 1 MiB
allocation into the `Vec`, leaving the next large operation without the buffer
it could have reused. Borrowing the values and dropping the tensor returns the
buffer to the pool, but a consumer that needs an owned `Vec` copies in that
case.

To keep the large buffers in the pool and still end with an owned `Vec`, write
the small result into memory you own with `dot_general_into` and
`Dest::overwrite`:

<!-- snippet-source: docs/tutorial-code/src/bin/execution_snippets.rs#parallelism_and_caching_9 -->
```rust
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{
    Dest, DotGeneralConfig, DotGeneralOptions, TypedTensorView, TypedTensorViewMut,
};

let mut cpu = CpuEngine::serial();
cpu.set_buffer_pool_limit_bytes(1 << 20);
let cfg = DotGeneralConfig {
    lhs_contracting_dims: [1].as_slice().into(),
    rhs_contracting_dims: [1].as_slice().into(),
    lhs_batch_dims: Default::default(),
    rhs_batch_dims: Default::default(),
};

// A large complex contraction leaves a 1 MiB buffer in the pool when dropped.
let a = vec![Complex64::new(1.0, 0.0); 256 * 2];
let x = TypedTensorView::from_col_major(&[256, 2], &a)?;
drop(x.dot_general(&x, cfg.clone(), &mut cpu)?);
let retained_before = cpu.buffer_pool_cache_stats().retained_bytes;

// Write the small result into caller-owned memory so no pool buffer leaves.
let b = vec![1_f64; 64 * 2];
let y = TypedTensorView::from_col_major(&[64, 2], &b)?;
let mut out = vec![0_f64; 64 * 64];
let small = TypedTensorViewMut::from_col_major(&[64, 64], &mut out)?;
y.dot_general_into(
    &y,
    cfg.clone(),
    &DotGeneralOptions::default(),
    &mut cpu,
    Dest::overwrite(small),
)?;
assert!(out.iter().all(|&v| v == 2.0));
assert_eq!(out.capacity(), out.len());
assert_eq!(cpu.buffer_pool_cache_stats().retained_bytes, retained_before);

// The next large contraction reuses the buffer that stayed in the pool.
let hits_before = cpu.buffer_pool_cache_stats().hits;
drop(x.dot_general(&x, cfg, &mut cpu)?);
let after = cpu.buffer_pool_cache_stats();
assert_eq!(after.hits - hits_before, 1);
assert_eq!(after.retained_bytes, retained_before);
```
<!-- end-snippet-source -->

`out` is an ordinary `Vec` whose capacity matches its length, the 1 MiB buffer
stays in the pool and the next large contraction reuses it (the pool's `hits`
counter increases by one), and the same `out` can be reused between steps to
save its allocation as well.

## First Touch of Fresh Large Outputs

A first write to a host allocation can incur a minor page fault for each page
that is not mapped yet. For an engine-allocated contraction output
(`dot_general` or a matmul-style contraction such as `matmul`) that is at
least 1 MiB and whose reduction depth, the product of the contracted extents,
is greater than 64, tenferro runs a parallel pass on the engine's pool before
the kernel: each worker touches a contiguous range of pages once, spreading
those faults over the pool's threads. The pass is selected by pool freshness,
not by OS page state: only blocks the pool allocated fresh (a pool miss or an
allocation above the retention cap) are touched, and a block reused from the
pool is skipped. Only contraction outputs are pre-touched; elementwise and
other operations are not, and a serial engine skips the pass as well, leaving
the faults to the kernel's writes. Environment overrides: `TENFERRO_FIRST_TOUCH_MODE`
selects `off`/`none` (no touch pass), `madvise` (madvise only), or
`touch+madvise`/`both` (madvise plus touch), and `TENFERRO_FIRST_TOUCH_MIN_BYTES`
changes the 1 MiB size threshold; by default the pass touches without madvise
at 1 MiB.

The one case tenferro cannot know about is an output the caller allocated and
never wrote: when `dot_general_into` writes into caller-owned memory, tenferro
does not know whether the caller has touched it, so it skips the parallel pass
and the caller owns the first touch. Keep the destination buffer between calls
so later contractions reuse the memory you already touched (the pattern of the
`dot_general_into` example above), pre-touch a new buffer before the
contraction, or let the engine allocate the output and raise the buffer-pool
limit above the output size so the pooled allocation is reused.

## Clearing Cached Memory

Clear caches when a long-running process changes workload phase, when a
notebook has finished a large experiment, or when memory pressure matters more
than reusing old plans and buffers.

<!-- snippet-source: docs/tutorial-code/src/bin/execution_snippets.rs#parallelism_and_caching_7 -->
```rust
use tenferro_ad::EagerRuntime;
use tenferro_runtime::{GraphCompiler, Runtime};

fn main() -> Result<(), Box<dyn std::error::Error>> {
let eager = EagerRuntime::new()?;
let runtime = Runtime::builder().build()?;
let mut compiler = GraphCompiler::new();

runtime.clear_prepared_cache()?;
runtime.clear_caches()?;
compiler.clear_caches();
eager.clear_caches()?;
Ok(())
}
main()?;
```
<!-- end-snippet-source -->

For CPU engines, clear the buffer pool through the engine:

<!-- snippet-source: docs/tutorial-code/src/bin/execution_snippets.rs#parallelism_and_caching_8 -->
```rust
use tenferro_cpu::CpuEngine;

let mut engine = CpuEngine::serial();
engine.reset_buffer_pool();
```
<!-- end-snippet-source -->

`retained_bytes` in cache stats is tenferro's logical retained-data
estimate. It is not operating-system RSS and does not include allocator arena
slack, thread stacks, or provider-owned memory.

`CacheStats` also reports cache events when the owner can observe them:
`hits`, `misses`, `evictions`, and explicit `clears`. Extension cache
selectors scope event counters the same way they scope `entries` and
`retained_bytes`, so `ExtensionCacheSelector::Family` and
`ExtensionCacheSelector::Cache` report only the selected family or cache.

## CUDA Transfer Boundaries

CUDA transfers are explicit. Upload once near the boundary of a CUDA workload,
run supported operations on CUDA tensors, then download only when host
inspection or CPU execution is needed. Repeated upload/download inside tight
loops usually dominates runtime. See [Devices and GPU](devices-and-gpu.md) for
the current CUDA coverage and setup commands.

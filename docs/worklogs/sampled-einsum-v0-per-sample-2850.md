# Sampled einsum v0: per-sample cost on n30m14 (#2850)

Fix: a buffer-pool retention limit scoped to one sampled-plan execution (milestone 3).

## Decisions

- Root cause (milestone 2): the CPU buffer pool's 100 MiB retention cap
  (`crates/tenferro-cpu-basic/src/buffer_pool.rs:47`) makes every recycled
  2^30-element (8 GiB) temporary an immediate serial `munmap`
  (`buffer_pool.rs:397` -> `:740` -> `:777` -> `:268`) on the calling thread
  while the 16-thread team idles, and the next step re-faults a fresh
  8 GiB buffer. Not a per-sample cost: it is per large `Dense` step.

## Verification conclusions and constraints

- Workload: `Fanerst/sampled-einsum@c482b79` `data/n30m14` (byte-identical to
  the benchmark repository's vendored fixture), complex64, `SampledEinsumPlan::prepare`
  untimed, `execute` timed, the exporter's SSA path as `EinsumOptimize::Path`.
- Machine: AMD Ryzen AI 9 HX 470 (24 threads, 58 GiB), governor `performance`,
  boost off, release profile, sccache off.

## Reproduction (milestone 1)

- Runner: the benchmark repository's `benchmark_cpu_sampled_einsum` runner
  (prepare untimed, `execute` timed, amplitudes checked against the export's
  reference outside the timer), built as a standalone crate with path
  dependencies on this branch's `tenferro-einsum`, `tenferro-tensor` and
  `tenferro-cpu`; release profile (line tables only added for profiling),
  `RUSTC_WRAPPER` unset.
- Command:

  ```
  bench2850 --case n30m14 --threads 16 \
    --params '{"bitstrings":10,"dtype":"c64","threads":16,"warmups":0,"runs":1,"fixture":"<sampled-einsum>/data/n30m14"}'
  ```

- Machine: AMD Ryzen AI 9 HX 470 (24 threads), governor `performance`,
  `cpufreq/boost` = 0.

| tree | samples | threads | execute s | per sample | total flops | planned peak | RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| base 8e85f1729 | 10 | 16 | 25.98 | 2.60 s | 3.99e11 | 16.0 GiB (2^31 elements) | 16.2 GiB |

- Correctness: fidelity 0.9999999996, max rel diff 1.8e-5 (passes).
- The planned peak of 2^31 elements and 39.9 GFLOP per sample are both
  far beyond what a per-sample (sliced) evaluation of a 30-qubit circuit
  should need: the prototype's 0.088 s per sample at 16 threads cannot
  be 40 GFLOP of work. The cost is in what the plan asks for, not only
  in how the executor runs it; the profile below separates the two.

## Same sample count, same machine: no 48x gap

The plan's own report (`SampledEinsumPlan::report`) splits the work:

| samples | total multiply-adds | of which sample-independent `Dense` steps | planned peak |
|---:|---:|---:|---:|
| 10 | 3.99e11 | ~3.4e11 (step 123 alone 1.37e11, eight 2^30-element results) | 2^31 elements |
| 1000 | 4.72e11 | the same ~3.4e11 | 3 * 2^30 elements |

About 85 % of the 10-sample plan is dense contraction over labels no sample
touches; it costs the same at 10 and at 1000 samples. Dividing a 10-sample
run by 10 and a 1000-sample run by 1000 compares that fixed cost amortised
over 10 against the same cost amortised over 1000. The prototype's 88 s
(worklog `2026-11-28-cpu-plan-cache-bound-2742`) is for **1000** bitstrings.

Measured here, both at 1000 bitstrings, 16 threads, complex64, one run each,
same machine and state as above:

| executor | command | execute s | per sample | fidelity |
|---|---|---:|---:|---:|
| port (v0, this branch base) | `bench2850 ... '{"bitstrings":1000,...}'` | 84.5 | 84 ms | 0.99999999978 |
| prototype `Fanerst/sampled-einsum@c482b79` (its pinned tenferro) | `circuit_amplitudes data/n30m14 16 c64 1` | 93.5 | 94 ms | 0.99999999978 |

At equal samples the port is not 48x slower; it is ~10 % faster than the
prototype on this machine. The issue's 48x is 4.2 s/sample at 10 samples vs
0.088 s/sample at 1000 samples. The remaining question for this issue is
whether v0 itself has a removable cost; the profile below answers that.

## Profile of the execute path (milestone 2)

- Turn start (2026-12-02): profiling `bench2850` n30m14, 10 bitstrings,
  16 threads, c64 under `perf record -g --freq 200` (cap 60 s), to name the
  root cause at file:line.

- Tool: `perf` is unavailable on this worker (`perf_event_paranoid` = 4, no
  sudo), so the profile is gdb stack sampling: the runner under gdb, SIGINT
  every ~0.7 s, `thread apply all bt` per stop; 60 stops spread over the
  correctness `execute` and the timed `execute` (10 bitstrings, 16 threads,
  c64), 1020 thread stacks (17 threads per stop). Same binary as milestone 1
  (built from this branch's base, release + line tables).

### Top symbols by self time (share of all 1020 thread stacks)

| % | symbol (source) |
|---:|---|
| 59.9 | `syscall` futex wait: idle team members parked (`threadteam` `park_member`, rayon `sleep`) |
| 12.9 | `planar` GEMM micro-kernel (`src/kernels/macros.rs`, via `tcontract` `tile_call`) |
| 11.6 | `writeback_rows` (`tcontract-kernel-0.14.0/src/pack/writeback.rs:452`) |
| 3.7 | `pack_panel_fmt` (`tcontract-kernel-0.14.0/src/pack/pack.rs`) |
| 2.3 | `__GI_munmap` (main thread only, see below) |
| 1.9 | `strided-basic` `map_view.rs` pointwise kernel |
| 1.1 | `planar_edge` GEMM edge kernel |
| 0.9 | `ptr::write` |
| 0.8 | `slice::index` |
| 0.6 | `Range::spec_next` |
| 0.5 | `emit_fmt` (`tcontract-kernel` `pack.rs`) |
| 0.5 | `strided-basic` `gather_plan.rs:984` (IndexSelect gather) |
| 0.4 | `compute_block` (`tcontract-0.15.0/src/driver/tile.rs`) |
| 0.3 | `cmp::lt` |
| 0.3 | `fill` (`src/pack/scatter/map.rs`) |
| 0.3 | `ptr::read` |
| 0.3 | `cmp::clamp` |
| 0.3 | `tinyvec` `deref` |
| 0.2 | `tcontract-kernel` `pack/scatter.rs:329` (plan-time `unbroken_fraction`) |
| 0.2 | `advance_replay_state` (`strided-basic` `gather_plan.rs:1048`) |

Of the 386 non-idle stacks: GEMM micro-kernel 34 %, `writeback_rows` 31 %,
`pack_panel_fmt` 10 %, pointwise map 5 %. The per-thread view hides the
serial part, so the wall-clock view is per stop:

- main thread in `__GI_munmap` in **23 of 60 stops (38 %)**, and in every one
  of those 23 stops **0 of 16** team members is running (all parked);
- in most other stops 7-15 members run the dense GEMM
  (`tcontract` `static_grid.rs:276` `run_strip` -> `compute_block` -> micro-kernel
  / `writeback_rows`).

### Hot paths

- Serial path (38 % of stops): `bench2850 main` -> `SampledEinsumPlan::execute`
  (`tenferro-einsum/src/sampled.rs:607`) -> `execute_with_stats` (`sampled.rs:645`)
  -> `execute_concrete` (`sampled/exec.rs:289`, frame as reported; the drop of a
  slot temporary) -> `Tensor` drop (`tenferro-tensor/src/types.rs:2736`) ->
  `HostBufferRecycler::recycle` (`tenferro-cpu-basic/src/buffer_pool.rs:397`) ->
  `enforce_retention_limit` (`:740`) -> `evict_smallest_retained_buffer` (`:777`)
  -> `evict_one_from_pool` (`:268`) -> `free` -> `munmap`.
- Parallel path: `tcontract` `driver/mod.rs:1087` -> `static_grid.rs:276`
  `run_strip` -> `tile.rs:417` `compute_block` -> micro-kernel `planar`, and
  `emit_tile` -> `writeback.rs:265/364/452` `writeback_rows`. `writeback_rows`
  at 31 % of busy time is consistent with first-touch page faults on freshly
  mapped 8 GiB outputs (the profile cannot separate faults from stores).

### Root cause

`DEFAULT_MAX_RETAINED_CAPACITY_BYTES = 100 MiB`
(`crates/tenferro-cpu-basic/src/buffer_pool.rs:47`), enforced on every recycle at
`buffer_pool.rs:397`. The n30m14 10-sample plan has eight sample-independent
`Dense` steps with 2^30-element (8 GiB at c64) results (steps 123-145 in the
plan report). Each such temporary, when freed by `execute_concrete`, is recycled
into the pool, exceeds the cap, and is evicted at once: `munmap` of 8 GiB on the
calling thread while the whole team waits. The next large step gets no reuse,
maps a fresh 8 GiB buffer and page-faults it in again inside the GEMM writeback.

A/B, same binary, same machine state, only the existing env override changed
(10 bitstrings, 16 threads, c64, timed `execute`, two runs each):

| `TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES` | execute s | peak RSS | fidelity |
|---|---:|---:|---:|
| unset (100 MiB) | 26.43, 27.11 | 16.2 GiB | 0.9999999996 |
| 25769803776 (24 GiB) | 14.43, 15.01 | 19.4 GiB | 0.9999999996 |

The cap alone is worth 1.8x (about 12 s of 26-27 s). It is a per-large-step
cost, not a per-sample one: it scales with the number of 2^30-element
temporaries in the plan, which is the same at 10 and 1000 samples. What remains
after it (~14.5 s for 3.99e11 multiply-adds) is the plan's dense work.

Minimal fix: none is a one-line change that is unmistakably right. Raising the
global default cap changes memory policy for every CPU caller (here +3.2 GiB
RSS); the alternatives (the sampled executor reusing or pre-sizing its own
large temporaries, or the pool not evicting a buffer that its next acquire will
want) are design decisions for the lead, not taken this turn. No code changed.

## Plan-scoped pool retention (milestone 3)

- Turn start (2026-12-02): lead decision: keep the 100 MiB global default;
  give the pool a retention limit scoped to one `SampledEinsumPlan` execution
  (k x largest intermediate), restored on every exit.
- Design: `TensorBuffer::buffer_retention_limit_bytes` /
  `set_buffer_retention_limit_bytes` (default: no pool, no-op; `CpuEngine`
  maps them to its pool limit). `SampledEinsumPlan::prepare` records
  `retention_bytes` = min(2 x largest slot, planned peak) x element size;
  `execute_with_stats` enters a `RetentionScope` guard that only raises the
  limit (never lowers it, never re-enables a zero limit) and restores the
  caller's limit in `Drop`, so an early `?` return and an unwind restore it
  too. The restore trims what the scope kept. The global default is unchanged.
  n30m14 10 samples asks for 2 x 2^30 c64 = 16 GiB.
- Tests (`sampled::retention::tests`): the scoped limit keeps a freed
  oversized output and the next same-size step reuses its allocation (same
  data pointer), then the caller's limit and pool size come back; restore on
  error return and on unwind; a plan execution restores the caller's limit
  after a clean and a refused run.
- Verification: same machine and state as milestone 1 (governor
  `performance`, boost 0), release, `RUSTFLAGS`/`RUSTC_WRAPPER` unset, the
  milestone 1 runner and command (10 bitstrings, 16 threads, c64):

| tree | execute s | peak RSS | fidelity |
|---|---:|---:|---:|
| base d01e90425 | 24.67 | 16.16 GiB | 0.9999999996 |
| this branch | 13.46, 13.34 | 19.41 GiB | 0.9999999996 |

  Same speed-up as the 24 GiB env override of milestone 2 (14.4-15.0 s) and
  the same peak RSS (19.4 GiB), now without changing the global default.

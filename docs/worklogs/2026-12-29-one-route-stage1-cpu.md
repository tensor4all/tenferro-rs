# One-route stage 1: host part and CPU FFT

The contract is [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453). The implemented clauses, their tests and the soundness arguments are in [one-route.md](../design/one-route.md).

## Decisions

- **Outputs are completed where they stay.** The entry keeps layout, storage and elements of one result in one place and lends it to the kernel. Building a result and moving it through several containers was the largest part of the overhead after the allocations were gone.
- **A target borrows its tensor.** A donated operand moves into the output before the kernel runs, so the kernel has no second path to its elements. The earlier form kept both reachable.
- **Descriptors are narrowed to the span they reach.** Two disjoint parts of one foreign allocation may now be operand and destination of one call. Only overlap of the enclosing spans is refused. This replaces an earlier test that expected a refusal for disjoint layouts.
- **Layout facts are computed once.** Span, element count and contiguity are stored with the layout. Layouts with more than `isize::MAX` elements are refused, which makes the later arithmetic infallible.
- **Results that may still be refused are staged.** This covers every output whose extents are only known after the run, and all destinations of a call without native support. All shapes are compared before the first destination is written.
- **Conjugation belongs to the operand.** The FFT applies it while it gathers the input, so it costs no extra pass.
- **Rank has no upper limit** in the FFT. An earlier draft refused rank 9.
- **Pool slot.** One small block per pool is returned without a lock, larger or further blocks use a list behind a lock. The slot exists only if the pool may keep at least 128 KiB.
- **The last plan stays with its engine** after two equal lookups. A generation counter ends that when any plan is removed from the cache.
- **Records are built in place and read as they were written.** A record that is completed elsewhere and then moved, or written word by word and then read as a block, waits for the store buffer. These waits, and not the checks, were most of the overhead.
- **A plan is lent, not counted.** `plan_with_workspace` borrows plan and scratch from different parts of the engine, so the plan stays in the engine during the call.
- **The entry containers decide by their length alone** whether the elements are inline. The compiler then removes the heap case for the usual counts.
- **The engine takes a pool block without the lock while it holds the only pool handle.** A shared pool takes blocks under its lock, so `stats` can count the block in the slot without removing it. Returning a block stays lock-free.
- **Cached values carry their type.** The backend, plans, plan keys and scratch buffers are tested by comparing a stored `TypeId`. `dyn Any` makes a call through the vtable for each test, four per warm call.
- **`Arc::get_mut` is not used for the uniqueness test**, although S2 names it. The type `Counted` rules out a `Weak` instead. The reasons are in the design document, the cost is measured below.
- **A cold block keeps two allocations**, because the `Arc` variant meets the 5 ns condition of #3453 on the development host. The maintainer later kept `Counted` without the evo2 comparison ([decision](https://github.com/tensor4all/tenferro-rs/issues/3453#issuecomment-8199521446)).
- **Actual shapes are decided on like exact ones.** Guards and support are asked again after a kernel that chose extents, before the first caller write.
- **Device memory is checked at the import**, once, instead of trusting the backend: `DeviceMemory` must now state its alignment and whether it may be written.
- **Exclusive device storage is decided per allocation.** The descriptors of one allocation share the list of live byte ranges in its `AllocationId`, which is therefore no longer `Copy`. A process-wide registry was the alternative. Refusing overlapping imports was rejected, because a tensor that is exported and imported again would be refused while the original lives.
- **Retirement is tested on the core's own leases**, with a device whose work runs when it is drained. The earlier fixture tested only its own mock.

## Verification conclusions and constraints

- The host suite, its doctests and the core tests under Miri pass. The FFT is compared with a direct DFT for lengths 1 to 64 and with `rustfft` for larger ones, on every axis of ranks 1 to 8.
- Device clauses have evidence from a test device only. Nothing was run on CUDA.
- **The 60 ns gate at n = 4 is open: evo2 decides, and has not measured this state.** `a98a918c3` failed it there in both valid runs (first table). On the development host (Ryzen AI 9 HX 470) `f3c60774a` is below the limit on both kinds of core, with a valid A/A control. Scaled to evo2, by its clock or by the ratio of the two hosts at `a98a918c3`, that is 54 to 61 ns, so it can still come out on either side.
- The entry allocates nothing per warm call; the bare call allocates its output.
- No check was removed. The largest single item left is the atomic exchange that returns the block: about 20 cycles, and the stores after it wait about as long again. Avoiding it needs another ownership protocol for blocks (S2), which was not tried.
- The compiler's inlining moves the result by up to 40 cycles between two callers of the same code. Only the harness counts.

Paired difference to bare `rustfft` on evo2 at `a98a918c3`, the state before the reductions (2.98 GHz without boost, 0 allocations per call against 1):

| n | jobs 9318 to 9320 | jobs 9312 to 9314 |
| ---: | ---: | ---: |
| 4 | 121.62 ns | 128.63 ns |
| 64 | 119.91 ns | 126.65 ns |
| 1024 | 151.53 ns | 154.95 ns |

The development host at `f3c60774a`. At n = 1024 the difference varies by several 10 ns between runs, so its sign means nothing:

| n | core | this entry | bare `rustfft` | paired difference |
| ---: | --- | ---: | ---: | ---: |
| 4 | fast | 43.2 ns | 12.2 ns | 31.0 ns |
| 64 | fast | 80.1 ns | 54.6 ns | 25.4 ns |
| 1024 | fast | 1169 ns | 1169 ns | 1.5 ns |
| 4 | small, 3.3 GHz | 68.5 ns | 19.5 ns | 49.1 ns |
| 64 | small, 3.3 GHz | 125.9 ns | 87.3 ns | 39.4 ns |
| 1024 | small, 3.3 GHz | 1858 ns | 1910 ns | -46.1 ns |

Cycles per call at n = 4, sampled on the fast core. The two columns come from different loops, so only large differences mean something. From `e71b00bd1` to `f3c60774a` the backend downcast disappears and the plan lookup falls from 21 to 8 or 9 cycles; the total falls by about 15:

| Part | `53c5fb90c` | `e71b00bd1` |
| --- | ---: | ---: |
| operand metadata, `infer` | 34 | 23 |
| output layout | 14 | 11 |
| support query | 36 to 53 | 5 |
| take a pool block | 26 | 7 |
| target and operand records | 51 | 9 |
| call record, `catch_unwind` | 32 | 6 |
| backend downcast | 10 | 10 |
| plan lookup | 43 | 21 |
| input copy, scratch, rest of the kernel | 42 | 47 |
| `rustfft` | 12 | 22 |
| result to the caller | 38 to 46 | 15 |
| drop the output, return the block | 27 | 27 |
| drop the entry's containers | 17 | 12 |
| other checks | 21 | 26 |
| **total** | **417** | **241** |

Three ways to count the handles of a block, development host, n = 4, paired difference to bare `rustfft` in three runs:

| variant | fast core, ns | small core, ns |
| --- | ---: | ---: |
| `Counted` (this code) | 30.5 / 31.2 / 31.6 | 48.7 / 49.2 / 50.0 |
| intrusive count, one allocation | 31.1 / 31.4 / 31.7 | 51.4 / 48.4 / 49.5 |
| `Arc::get_mut` in the three checks | 39.2 / 39.6 / 38.9 | 62.8 / 63.0 / 63.0 |

All arms ran interleaved with valid A/A controls. The code is `f52021ed0`; the intrusive variant changes only its block type, and the `get_mut` variant only the three checks of `a07c8cd9f`. The [raw data](2026-12-29-one-route-block-count-raw.txt) also has the first comparison of #3453 (`7c35f7060`), which includes a pool behind a mutex.

Raw samples of the development host: [fast core](2026-12-29-one-route-cpu-fft-gate-raw-f3c60774a-fast-core.txt), [small core](2026-12-29-one-route-cpu-fft-gate-raw-f3c60774a-small-core.txt). An [earlier state](2026-12-29-one-route-cpu-fft-gate-raw-in-place.txt) on the same host gave 66 ns. Samples of two earlier states come from another host (i9-13900HX) and cannot be compared with it: [after the first refactor](2026-12-29-one-route-cpu-fft-gate-raw-after-entry-refactor.txt), [first draft](2026-12-29-one-route-cpu-fft-gate-raw.txt).

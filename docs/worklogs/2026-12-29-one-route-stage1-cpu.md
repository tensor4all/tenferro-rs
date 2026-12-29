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
- **Pool slot without a lock.** One small block per pool is exchanged atomically, larger or further blocks use a list behind a lock. The slot exists only if the pool may keep at least 128 KiB.
- **The last plan stays with its engine** after two equal lookups. A generation counter ends that when any plan is removed from the cache.
- **Records are built in place and read as they were written.** A record that is completed elsewhere and then moved, or written word by word and then read as a block, waits for the store buffer. These waits, and not the checks, were most of the overhead.
- **A plan is lent, not counted.** `plan_with_workspace` borrows plan and scratch from different parts of the engine, so the plan stays in the engine during the call.
- **The entry containers decide by their length alone** whether the elements are inline. The compiler then removes the heap case for the usual counts.
- **The engine takes a pool block without an exchange while it holds the only pool handle.** A shared pool keeps the exchange, so `clear` and `stats` of another handle work as before.
- **`Arc::get_mut` is not used for the uniqueness test**: it costs about 27 cycles per call. The reasons are in the design document.
- **Actual shapes are decided on like exact ones.** Guards and support are asked again after a kernel that chose extents, before the first caller write.
- **Device memory is checked at the import**, once, instead of trusting the backend: `DeviceMemory` must now state its alignment and whether it may be written.
- **Retirement is tested on the core's own leases**, with a device whose work runs when it is drained. The earlier fixture tested only its own mock.

## Verification conclusions and constraints

- The host suite, its doctests and the core tests under Miri pass. The FFT is compared with a direct DFT for lengths 1 to 64 and with `rustfft` for larger ones, on every axis of ranks 1 to 8.
- Device clauses have evidence from a test device only. Nothing was run on CUDA.
- **The 60 ns gate at n = 4 is open: evo2 decides, and has not measured this state.** On the development host (Ryzen AI 9 HX 470) `e71b00bd1` is below the limit on both kinds of core, with a valid A/A control. For `a98a918c3` evo2 gave 121.6 and 128.6 ns in two valid runs (jobs 9318 to 9320 and 9312 to 9314, 2.98 GHz without boost), which fails the gate; this host gave 66 ns. Scaled by that, this state is near the limit there, on either side.
- The entry allocates nothing per warm call; the bare call allocates its output.
- No check was removed. A warm call executes about 1,360 instructions; after the first of the reductions it was 1,840. What remains is spread over the whole path. The largest single item is the atomic exchange that returns the block, at about 20 cycles.
- The compiler's inlining moves the result by up to 40 cycles between two callers of the same code. Only the harness counts.

| n | core | this entry | bare `rustfft` | paired difference |
| ---: | --- | ---: | ---: | ---: |
| 4 | fast | 46.6 ns | 12.2 ns | 34.4 ns |
| 64 | fast | 83.8 ns | 54.7 ns | 29.5 ns |
| 1024 | fast | 1143 ns | 1154 ns | -12.5 ns |
| 4 | small, 3.3 GHz | 73.0 ns | 19.4 ns | 53.7 ns |
| 64 | small, 3.3 GHz | 131.0 ns | 86.3 ns | 44.9 ns |
| 1024 | small, 3.3 GHz | 1907 ns | 1875 ns | 34.6 ns |

Cycles per call at n = 4, sampled on the fast core. The two columns come from different loops, so only large differences mean something:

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

Raw samples of the first table: [fast core](2026-12-29-one-route-cpu-fft-gate-raw-e71b00bd1-fast-core.txt), [small core](2026-12-29-one-route-cpu-fft-gate-raw-e71b00bd1-small-core.txt). An [earlier state](2026-12-29-one-route-cpu-fft-gate-raw-in-place.txt) on the same host gave 66 ns. Samples of two earlier states come from another host (i9-13900HX) and cannot be compared with it: [after the first refactor](2026-12-29-one-route-cpu-fft-gate-raw-after-entry-refactor.txt), [first draft](2026-12-29-one-route-cpu-fft-gate-raw.txt).

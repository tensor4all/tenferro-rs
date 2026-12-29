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
- **Retirement is tested on the core's own leases**, with a device whose work runs when it is drained. The earlier fixture tested only its own mock.

## Verification conclusions and constraints

- The host suite, its doctests and the core tests under Miri pass. The FFT is compared with a direct DFT for lengths 1 to 64 and with `rustfft` for larger ones, on every axis of ranks 1 to 8.
- Device clauses have evidence from a test device only. Nothing was run on CUDA.
- **The 60 ns gate at n = 4 is not met.** On the development host (Ryzen AI 9 HX 470, load 8, one pinned CPU, valid A/A control) two runs of the current state gave 66 and 67 ns; the state before outputs were completed in place gave 249 ns there. This host only gives orientation. evo2 decides, and has not measured this state. Its last result, for an earlier state, was 401 ns.
- The entry allocates nothing per warm call; the bare call allocates its output.
- What remains is spread over the whole path. The four atomic operations per call (taking and returning the pool block, holding the plan) are the largest single item, at about 15 ns.

| n | this entry | bare `rustfft` | paired difference |
| ---: | ---: | ---: | ---: |
| 4 | 78.2 ns | 12.3 ns | 65.9 ns |
| 64 | 120.8 ns | 55.4 ns | 65.6 ns |
| 1024 | 1253 ns | 1172 ns | 81.2 ns |

Raw samples of the table: [this state](2026-12-29-one-route-cpu-fft-gate-raw-in-place.txt). Samples of two earlier states come from another host (i9-13900HX) and cannot be compared with it: [after the first refactor](2026-12-29-one-route-cpu-fft-gate-raw-after-entry-refactor.txt), [first draft](2026-12-29-one-route-cpu-fft-gate-raw.txt).

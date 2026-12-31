# One route: cost of the entry, of host copies and of the token

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453). The limits are 60 ns for one output and 200 ns for three, on evo2.

## Decisions

- **The pool has four slots without a lock instead of one**, as many as the entry keeps outputs inline. With one slot, two of three blocks were taken and returned under the mutex. This is 85 to 90 % of the gain for three outputs. The slots take 256 KiB instead of 64 KiB out of the byte limit, and a pool below 512 KiB (before: 128 KiB) uses only its locked list.
- **`apply_outputs` builds its tensors in the allocation of the result.** `Vec::push` is not used there, because it builds the 256 bytes elsewhere and copies them, which cost 5 ns for each output.
- **The code that takes the lock is a function of its own.** Inlined, it made the FFT gate about 9 ns slower at n = 4, although it never ran.
- Rejected: to empty a slot before looking at its block, and to put an unfit block back. It is as fast, but a block that another thread returns in between would be lost.

- **Host copies make no strided plan** (this repairs #3497). Elements in the same order on both sides are copied by `memcpy`, or in one loop if they are conjugated or scaled. On an engine with a pool this holds up to 4096 elements, so that larger blocks still use its threads. Every other layout is replayed once without a plan. The arithmetic is that of the plans before: `beta == 0` reads no old value, and with `alpha == 1` nothing is multiplied.
- **Axes are fused only above 64 elements.** See the table below.
- **`with_exec` calls the kernel directly on a serial engine.** The token of `threadteam` has 200 bytes. The kernel was called from three places, one for each kind of engine, so it was not inlined and got a copy of a token that had just been written. One call after a `match` was no better, because the `match` makes the same copy. An engine with a pool still pays for it.
- The byte scratch is borrowed inline, and the code that makes it larger is a function of its own.
- **`load` copies a contiguous operand without a token**, for the same reason. It made a serial token for the traversal, which such an operand does not need, and the copy of it was the largest single cost of a transform of four elements.
- **The FFT asks for no scratch if its plan needs none.** Rejected: to return early inside the core. That made a request with elements 4 ns slower on the small core.
- Rejected for now: a slot of the pool that belongs to one thread and needs no locked instruction. It is about 5 ns faster at n = 4, but takes about 150 lines of `unsafe` code, and `run_into` with one output became slower (82 to 92 ns on the fast core).

## Where the time goes

`examples/entry_breakdown.rs` stops an op that does no work at one stage after the other. Nanoseconds on the small core, mean of two runs, before and after. The host is shared and had boost on, so this shows proportions and is no gate result.

| Stage | One output | Three outputs |
| --- | --- | --- |
| Checks of engine and operand, shape inference | 24.8, 26.2 | 29.2, 30.1 |
| Output construction and `support` | 7.4, 16.4 | 26.5, 33.1 |
| Blocks from the pool, targets, blocks back to the pool | 26.2, 35.3 | 135.0, 75.7 |
| Kernel that writes four zeros for each output, publication, result `Vec` | 28.6, -2.0 | 34.0, 5.8 |
| **`apply_outputs`** | **86.8, 75.9** | **224.6, 144.6** |
| `run_into`, with checks of the destinations instead of allocation | 58.2, 50.9 | 113.0, 83.3 |

- The allocation of the result `Vec` moved from the last stage to the second. The stages end in an error, whose path differs a little from that of a complete call; this explains the negative value.
- Inference takes about 2 ns for each output. The checks before it take about 23 ns and do not depend on the number of outputs.
- On the fast core the totals are 56.2 and 51.6 ns for one output, 147.1 and 98.5 ns for three.

### Copies between unlike layouts

Nanoseconds for `f64` into a contiguous target, with `strided-basic` 0.19.3, on the fast core:

| Source | Make a `CopyPlan` | Plan and copy | Replay, axes as given | Replay, axes fused |
| --- | --- | --- | --- | --- |
| Transposed 2 x 2 | 54 | 93 | 54 | 103 |
| 8 x 8 with gaps | 55 | 106 | 69 | 118 |
| 2 x 2 x 2 x 2, axes reversed | 75 | 136 | 77 | 132 |
| 4 x 4 x 4 x 4, pairs of axes swapped | 75 | 182 | 211 | 177 |
| Transposed 64 x 64 | 54 | 1049 | 1006 | 1090 |
| 16 x 16 x 16 x 16, pairs of axes swapped | 78 | 43732 | 52821 | 44189 |

To fuse the axes inside the replay costs as much as the plan. It pays off only for more elements.

### Token and scratch

`crates/tenferro-cpu/examples/kernel_breakdown.rs` adds the steps to an op that writes zeros. Ranges of three runs, before and after:

| Added to the call, ns | Small core | Fast core |
| --- | --- | --- |
| `with_exec` | 12 to 15, 1 to 3 | 7 to 10, 1 to 3 |
| Byte scratch | below 1, below 1 | below 1, below 1 |

The 13 ns that #3500 measured for its scratch are not in the core: they include its own split into parts.

### FFT of four elements after #3504

On evo2, #3504 had 63.3 and 63.0 ns at n = 4. The values here are from another host, a Core i9-13900HX that is shared and has boost off, so they are much larger and only their ratio counts. Medians in ns above bare `rustfft`, before (`852e15354`) and after (`9646e64d9`), six runs each, all valid:

| | Small core | Fast core |
| --- | --- | --- |
| n = 4 | 194.7, 160.8 | 103.3, 80.6 |
| n = 64 | 187.2, 160.4 | 80.7, 67.8 |
| n = 1024, mostly noise | 449.9, 387.6 | 3.9, -3.1 |

What each step adds, medians of four runs. The rows for copy and plan come from a probe that is not in the repository, the others from the two breakdown examples:

| Step | Small core | Fast core |
| --- | --- | --- |
| Validation and inference | 59.8, 64.4 | 46.0, 44.9 |
| Whole entry with one output | 205.9, 208.3 | 128.9, 129.6 |
| `load` of four elements | 28.4, 5.6 | 18.7, 2.3 |
| Lease of the plan | 12.5, 14.5 | 5.0, 4.7 |
| `with_exec` | 8.0, 7.9 | 5.5, 5.3 |
| Byte scratch | 2.7, 2.5 | 1.4, 1.4 |
| Typed scratch, with elements | 5.8, 5.8 | 0.5, 0.8 |

Only `load` and the call of the FFT changed. The other differences are within the spread of the runs, except for the lease on the small core, whose code is the same.

## Verification conclusions and constraints

- **The gates are not decided here.** They need evo2 without load.
- **FFT, n = 4, above bare `rustfft`** (limit 60 ns), three runs each, all valid. Stage 1 (`3fb760724`) had 51 ns on the small core and 33 ns on the fast one.

| | Small core | Fast core |
| --- | --- | --- |
| Before, `0f840eee3` | 203, 208, 198 | 130, 125, 129 |
| After, `8c3b9531e` | 58, 59, 58 | 40, 37, 37 |

- The small core is only just below the limit. At n = 1024 the difference went from 267 to 296 ns to below zero.
- **SVD of [#3500](https://github.com/tensor4all/tenferro-rs/pull/3500), n = 2**, merged locally (limit 200 ns). Fast core: 232, 229 and 229 ns before, 166, 171 and 180 ns after. Small core: 382 ns before in the only valid run, 275 and 315 ns after. The other runs there were invalid because of load.
- **Its Cholesky, n = 2, shows no gain** (limit 60 ns). Fast core: 73, 61 and 83 ns before, 81, 80 and 65 ns after. The copies of the token are gone from its machine code, but one build differs from the next by as much as they cost.
- Five and more outputs still allocate their records in each call.

[Samples](2026-12-31-one-route-entry-several-outputs-raw.txt) of the final runs. The breakdown of the entry is from `d9b3daac3`, the rest from `8c3b9531e`. The last section has those of the step after #3504.

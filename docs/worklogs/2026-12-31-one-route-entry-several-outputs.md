# One route: cost of the entry for several outputs

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453). The limits are 60 ns for one output and 200 ns for three, on evo2.

## Decisions

- **The pool has four slots without a lock instead of one**, as many as the entry keeps outputs inline. With one slot, two of three blocks were taken and returned under the mutex. This is 85 to 90 % of the gain for three outputs. The slots take 256 KiB instead of 64 KiB out of the byte limit, and a pool below 512 KiB (before: 128 KiB) uses only its locked list.
- **`apply_outputs` builds its tensors in the allocation of the result.** `Vec::push` is not used there, because it builds the 256 bytes elsewhere and copies them, which cost 5 ns for each output.
- **The code that takes the lock is a function of its own.** Inlined, it made the FFT gate about 9 ns slower at n = 4, although it never ran.
- Rejected: to empty a slot before looking at its block, and to put an unfit block back. It is as fast, but a block that another thread returns in between would be lost.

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

## Verification conclusions and constraints

- **The gates are not decided here.** They need evo2 without load.
- The SVD of [#3500](https://github.com/tensor4all/tenferro-rs/pull/3500) at n = 2, merged locally with this change, goes from 333 and 341 ns above the bare call to 252 to 282 ns. It is still above 200 ns; the rest is outside the entry. Its Cholesky does not change measurably (88 to 120 ns, limit 60 ns).
- **The FFT gate fails before this change already.** At n = 4 on the small core stage 1 (`3fb760724`) has 51 ns, #3495 (`2fee68c67`) 98 ns and #3497 (`0f840eee3`) 196 ns above bare `rustfft`. This change does not make it worse (208 and 210 ns before, 192 and 200 ns after, in the final runs). The probable reason for the last step, not verified, is that `gather` compiles a `CopyPlan` in each call, where it copied a contiguous operand with one `memcpy` before.
- Five and more outputs still allocate their records in each call.

[Samples](2026-12-31-one-route-entry-several-outputs-raw.txt) of the final runs.

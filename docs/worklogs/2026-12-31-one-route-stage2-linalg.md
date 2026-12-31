# One route, stage 2: factorisations and solves on the host

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453). What the crate does is in the [design record](../design/one-route.md#factorisations-and-solves-on-the-host).

## Decisions

- `HouseholderQr` is a type with private ops. Public ops on two bare tensors would make the provider's packing a contract.
- A failure is `Error::Kernel` in the core, which holds any error. The core thus knows nothing of linear algebra, and a caller can downcast to `LinalgError`.
- Output shapes are changed in the list of the entry instead of being built and moved there. This saved 27 to 35 ns for three outputs.
- Rejected after measurement: to keep the rarely used layouts of an operand outside its wrapper. It made no difference.

## Overhead: the gate for three outputs is not met

The development host (Ryzen AI 9 HX 470) was shared and fully loaded, with boost on. These numbers show where the time goes and are no published benchmark. The gate has to be repeated on evo2.

All runs of the harness failed their control at n = 2, so its verdict is INVALID and never PASS. The two runs of the final code show +324 and +315 ns for the SVD against a limit of 200 ns ([samples](2026-12-31-one-route-linalg-gate-raw.txt)). The rows whose control held also exceed 200 ns, with +391 ns at n = 8. The Cholesky factorisation has one output and a limit of 60 ns. It shows -726 and +93 ns at n = 2 (both controls failed), +134 and +101 ns at n = 8 (the first control held), and is 270 to 312 ns faster than the bare call at n = 32. This gate is open too.

The fastest of many short samples suffers less from the load. By that measure, for the SVD at n = 2:

| Part | ns |
| --- | --- |
| Entry with three outputs of equal shape and a kernel that only writes zeros | 235 |
| The same with one output | 46 |
| Three output allocations of the bare call, which the limit does not count | -31 |
| Shape rule of the SVD | 37 |
| `svd_workspace`, which the bare arm does not repeat | 50 |

So the entry alone uses the whole limit: each further output costs about 65 ns, or 32 ns if the caller brings the destinations. Two likely reasons are not verified. The pool has one slot without a lock, so two of three blocks go through its mutex; and `apply_outputs` moves each finished tensor, of 256 bytes, into its `Vec`. Work on them belongs to the core and is left open.

Five and more outputs cost five allocations for each call, because the entry keeps its records inline only for four.

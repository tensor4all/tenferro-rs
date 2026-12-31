# One route, stage 2: factorisations and solves on the host

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453). What the crate does is in the [design record](../design/one-route.md#factorisations-and-solves-on-the-host).

## Decisions

- `HouseholderQr` is a type with private ops. Public ops on two bare tensors would make the provider's packing a contract.
- A failure is `Error::Kernel` in the core, which holds any error. The core thus knows nothing of linear algebra, and a caller can downcast to `LinalgError`.
- Output shapes are changed in the list of the entry instead of being built and moved there. This saved 27 to 35 ns for three outputs.
- Rejected after measurement: to keep the rarely used layouts of an operand outside its wrapper. It made no difference.

## Overhead: the gates are not met

Measured on the development host (Ryzen AI 9 HX 470), which is shared and had boost on. These numbers show where the time goes and are no published benchmark; the gates have to be repeated on evo2. The control held in every row of both runs ([samples](2026-12-31-one-route-linalg-gate-raw.txt)). Earlier runs, while the host was fully loaded, were invalid at n = 2.

| Difference to the bare call, ns | n = 2 | n = 8 | n = 32 | Limit at n = 2 |
| --- | --- | --- | --- | --- |
| SVD, three outputs | +372, +389 | +503, +494 | +1732, +1581 | 200 |
| Cholesky, one output | +120, +100 | +139, +119 | -292, -334 | 60 |

The parts, each as the fastest of many short samples, for the SVD at n = 2:

| Part | ns |
| --- | --- |
| Entry with three outputs of equal shape and a kernel that only writes zeros | 235 |
| The same with one output | 46 |
| Three output allocations of the bare call, which the limit does not count | -31 |
| Shape rule of the SVD | 37 |
| `svd_workspace`, which the bare arm does not repeat | 50 |

These parts explain about 290 ns; the rest is in the kernel wrapper of the crate and was not found by the two changes tried. The entry alone uses the whole limit: each further output costs about 65 ns, or 32 ns if the caller brings the destinations. Two likely reasons are not verified. The pool has one slot without a lock, so two of three blocks go through its mutex; and `apply_outputs` moves each finished tensor, of 256 bytes, into its `Vec`. Work on them belongs to the core and is left open.

Five and more outputs cost five allocations for each call, because the entry keeps its records inline only for four.

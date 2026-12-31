# One route, stage 2: factorisations and solves on the host

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453). What the crate does is in the [design record](../design/one-route.md#factorisations-and-solves-on-the-host).

## Decisions

- `HouseholderQr` is a type with private ops. Public ops on two bare tensors would make the provider's packing a contract.
- A failure is `Error::Kernel` in the core, which holds any error. The core thus knows nothing of linear algebra, and a caller can downcast to `LinalgError`.
- Output shapes are changed in the list of the entry instead of being built and moved there. This saved 27 to 35 ns for three outputs.
- Every op refuses a combine mode, because the frozen contract gives linalg an overwrite only. The default `Op::support` would stage and combine.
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

### The Cholesky factorisation, one output

Measured on the same shared host, with boost on, at `d57f702f`: `f64`, n = 2, one core. Each line adds one step to an op that otherwise writes zeros. The numbers are medians over 40 launches of the process, because one launch differs from the next by up to 20 ns through the placement of code and memory. Five further runs of the gate gave +87 to +107 ns.

| Step | ns for the call | Added |
| --- | --- | --- |
| Entry, with its output from the pool | 69 | 69; the `Vec` of the bare call costs 12, so 57 net |
| Map the operand | 74 | 5 |
| `with_exec`: engine to CPU, workspace, token, `Exec` | 91 | 17 |
| Borrow the scratch | 104 | 13 |
| `cholesky_workspace` | 113 | 9 (19 when called alone) |
| `cholesky_into` | 301 | 188; the bare call with its `Vec` is 218 |
| `Cholesky` of this crate instead of the direct op | 353 | 51 here, 27 in a second harness |

- The entry alone uses 57 of the 60 ns. `C2c` calls neither `with_exec` nor a size query.
- The direct op, with no code of this crate, is already 85 to 90 ns above the bare call. As long as an op has to go through these steps, a change in this crate alone cannot meet the limit.
- Seven variants of the wrapper were compared over 60 launches: building `Source` in place instead of moving its 408 bytes, forced inlining, one function per dtype, a separate path for `Uplo::Lower`, and combinations. The best gained 7 ns, less than the spread, and most were slower. None was kept.
- `cholesky_into` works out the workspace size again that `cholesky_workspace` has just returned. One call for both would have to come from `tlinalg`.

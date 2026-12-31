# One route, stage 2: factorisations and solves on the host

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453). What the crate does is in the [design record](../design/one-route.md#factorisations-and-solves-on-the-host).

## Decisions

- `HouseholderQr` is a type with private ops. Public ops on two bare tensors would make the provider's packing a contract.
- A failure is `Error::Kernel` in the core, which holds any error. The core thus knows nothing of linear algebra, and a caller can downcast to `LinalgError`.
- Output shapes are changed in the list of the entry instead of being built and moved there. This saved 27 to 35 ns for three outputs.
- Every op refuses a combine mode, because the frozen contract gives linalg an overwrite only. The default `Op::support` would stage and combine.
- A call that succeeds makes no `Error`: `ok_or` with a value builds one and drops it each time.
- `Svd` acquires three fresh outputs directly and uses `Slots` only for the other cases. `Slots` in every call cost about 10 ns.
- Rejected after measurement: to keep the rarely used layouts of an operand outside its wrapper. It made no difference.

## Overhead: the gates are not met

The newest numbers are in [Where Cholesky and the FFT differ](#where-cholesky-and-the-fft-differ). The tables before it are older states of the code.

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
- The direct op, with no code of this crate, was then 85 to 90 ns above the bare call.
- Seven variants of the wrapper were compared over 60 launches: building `Source` in place instead of moving its 408 bytes, forced inlining, one function per dtype, a separate path for `Uplo::Lower`, and combinations. The best gained 7 ns, less than the spread, and most were slower. None was kept.
- `cholesky_into` works out the workspace size again that `cholesky_workspace` has just returned. One call for both would have to come from `tlinalg`.

### Where Cholesky and the FFT differ

On evo2, at `437bf944`, Cholesky at n = 2 was 96 ns above its bare call and the FFT at n = 4 51 ns (medians of ten launches; SVD at n = 2: 256 ns). This section looks for the difference on the development host, which is shared and had boost on.

**How it was measured.** All steps are ops in one binary and take turns. Placement moves a result more than most of the changes: linking the same objects in another order moved the SVD by 35 to 60 ns, and moving the stack by 16 bytes moved the direct Cholesky op by about 20 ns. So each number is a mean over 8 random orders of the code sections, with 4 launches each ([samples](2026-12-31-one-route-linalg-steps-raw.txt)). A comparison of two single binaries showed gains of 28 ns that were not there.

ns above the bare call. The `Vec` of the bare call (12) and its `Exec::serial()` (13) are subtracted where they belong.

| Step | FFT, n = 4 | Cholesky, n = 2, before | after |
| --- | --- | --- | --- |
| Entry with one output, net of the `Vec` | 51, with the copy of the operand | 60, rank 2 and square | 60 |
| Map the operand | in the entry | 5 | 5 |
| `with_exec`, net of `Exec::serial()` | not used | 7 | 7 |
| Borrow the scratch | not used | 2 | 2 |
| Plan, or provider, against the bare arm | 5 | -4 | -7 |
| Code of this crate | - | 7 | -1 |
| **Sum** | **56** | **77** | **66** |

In long loops of one op, as in the gate, the means are 55 for the FFT, 79 before and 71 after for Cholesky.

- After the changes `Cholesky` costs as much as an op that calls the provider directly. What is left of the difference to the FFT, about 10 to 15 ns, is the shape rule for a square matrix, the map of the operand, and the token.
- On this host the two ops were 20 to 24 ns apart, not 45. The rest of the difference on evo2 was not reproduced and is not explained.
- `cholesky_into` takes about 204 or 216 ns, depending on whether its stack frame starts at a multiple of 32 bytes. The two arms call it from different depths, so one launch can show up to 28 ns more or less than another for the same code. The FFT does not have this. It is inside `tlinalg`.
- There is no second read of a triangle, no retry of the workspace and no allocation in a warm call. The zeros above the diagonal are written by `tlinalg`, in both arms.

The SVD at n = 2 had more waste in this crate. Means of long loops above the bare call, with an uncertainty of about 4 ns:

| State | ns |
| --- | --- |
| Before | 254 |
| Extents that an output already has are not written again; `min(n, n)` does not call the core | 226 |
| Fresh outputs without `Slots` | 216 |
| For comparison: an op that calls `svd_into` directly | 184 |

- The gain in the shape rule is for square matrices. For others only the outputs that have the shape of the operand gain.
- The direct op is close to the limit already, so the SVD cannot get far below 200 ns without the core.
- An `Error` that was made and dropped in every call, and a second copy of the 200 bytes of the token, are gone from the machine code. Neither had an effect above the noise.
- Seen in `tlinalg`, in both arms and thus not in the gate: `*_into` decides the route twice, once for the size of the workspace and once to run. The size query alone takes 13 ns for Cholesky.

The gate itself, ten launches of each binary in turns, median and range:

| Row | Before | After |
| --- | --- | --- |
| SVD, n = 2 | 226 (214 to 239) | 219 (209 to 233) |
| SVD, n = 8 | 229 (202 to 276) | 204 (156 to 244) |
| Cholesky, n = 2 | 60 (41 to 70) | 47 (37 to 65) |
| Cholesky, n = 8 | 59 (36 to 83) | 54 (35 to 71) |
| FFT, n = 4, not changed | 47 (46 to 52) | |

The SVD is still above its limit here. Whether Cholesky meets its limit has to be measured on evo2.

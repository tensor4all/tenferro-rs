# One route: implementation status of stages 1 and 2

The contract is [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453); the scope and gates are in [#3454](https://github.com/tensor4all/tenferro-rs/issues/3454). The integration branch starts at `23b468cf9`. The host part is merged ([#3458](https://github.com/tensor4all/tenferro-rs/pull/3458)). The CUDA part has what the core needs for a device, an engine, and a first cuFFT kernel whose plans retire on the device, instead of a wait for the device in every call. CI only compiles the CUDA code. **The device tests are run by hand on an A100**; the table below says which clauses they cover. All other device behaviour is tested on a simulated device only, which is no evidence about a real one.

## Where things are

| Module of `tenferro-core` | Content |
| --- | --- |
| `layout` | Extents, strides, offset; the span, element count and contiguity are computed once, when a layout is made |
| `storage` | Host blocks and their pool, the `DeviceMemory` trait and the checks of its imports, external payloads, read-only imports |
| `tensor` | `Tensor`, claims, host mapping, metadata transforms |
| `target` | Destinations: write guards, submission tokens, `load`, extent publication |
| `op` | The `Op` trait, operands, `Call`, symbolic shapes |
| `engine` | `Engine`, `Execution`, `Workspace`, the `Device` trait, device scratch, plan cache, leases, recovery |
| `lane` (private) | `Engine::split` and `Lane`: what one lane of a split engine is made of (E4) |
| `scratch` (private) | The typed buffers and the byte buffer of an engine, and those of its lanes |
| `transfer` (private) | `Tensor::to_device` and `Tensor::to_host` |
| `entry` (private) | The one validated invocation behind `apply`, `apply_outputs`, `run_into`, `run_into_with_modes` |

`tenferro_cpu::one_route` constructs CPU engines and splits them into lanes, and `tenferro_gpu::cuda::one_route` CUDA engines. `tenferro-one-route-fft` (unpublished) holds the C2C FFT and the overhead harness, and `tenferro-one-route-linalg` (unpublished) the factorisations and solves.

## One invocation

Before any call, device memory is checked once where it becomes a tensor or an output: size, address range, alignment for the dtype and the domain. Memory that an engine allocates for an output must also be writable, unshared and not quarantined. Two device tensors may describe bytes of one allocation; a call that finds both alive when it is admitted neither writes nor donates either of them if their memory overlaps. A refused import returns the memory to the caller.

1. The engine must be usable, and every operand must be memory it may use: host or its own device domain, initialised, not quarantined.
2. `infer` writes dtype and extents of every output. A layout is computed once. If all extents are exact, a guard that `infer` could not decide refuses the call here, because no later shape will decide it (O3).
3. Caller destinations are checked as a set: arity, dtype, extents, injectivity, bounds, writability, exclusive ownership, coefficients, and overlap of the enclosing byte spans with every operand and every other destination. Nothing has been written when any of these refuses.
4. `support` decides between a direct write and a staged result. The result is also staged when the final extents of any output are still open (O3).
5. A consumed operand that an output may alias moves its storage into that output (S2). Its elements are then reachable only through that target; `load` refuses the operand in any other one.
6. The kernel runs once, inside `catch_unwind`. Every target must be finished.
7. If an extent was open (O3), the actual shapes are now decided on: the guards of `infer` are evaluated for them, they are compared with all destinations, and `support` is asked again with exact shapes. This also holds for fresh outputs.
8. The combine kernel must support every staged pair. Only then is the first destination written.

Outputs are completed where they stay: first the layout, then the storage, then the elements. Warm calls aim to reuse storage; some ops still allocate shape metadata.

A kernel gets its plan and its scratch together from `Execution::plan_with_workspace`. The engine lends the plan it has at hand, so nothing is counted; `Execution::plan` returns an `Arc` for a kernel that keeps the plan. A scratch request that cannot be served is `TensorError::HostAllocation` and not a panic.

**Host copies.** `load`, `Combine` and the staged results use one element loop. Elements in the same order on both sides are walked directly, on an engine with a pool up to 4096 of them. A `load` copies a contiguous operand of any size without a token for the threads. Other layouts go through a one-shot replay of `strided-basic`. No call compiles a plan, because it would be used once.

## CPU threads, scratch and lanes

**Threads (E1, E2).** `serial()` runs on the calling thread. `engine(pool)` takes the caller's pool and reserves its workers as a `threadteam::Team` for as long as it lives, under the threading contract of [`PERFORMANCE_TIPS.md`](../../PERFORMANCE_TIPS.md). If they stay busy for ten seconds it prints a warning and runs on the calling thread; `CpuEngineExt::threads` tells which. The pool itself is not lent, because a token made from it would compete with the reserved team. A kernel calls `CpuExt::with_exec` and gets the token for all threads of the engine together with its scratch.

**Scratch.** `scratch` lends initialised elements of one type. `byte_scratch` lends uninitialised bytes, aligned to 64, for a provider that takes raw memory; they are `MaybeUninit` (S6) and separate from the typed buffers. `Workspace::byte_scratch_at_least` lends the whole kept byte buffer (growing only when smaller than the minimum), so a provider that validates its own workspace can try the kept buffer first without a separate size query. Both keep the largest request.

**Lanes (E4).** `engine.with_lanes(&shares, f)` runs `f(i, lane)` for all lanes at the same time and returns the results in order. A lane is a `&mut Engine` with `shares[i]` threads, so every op runs in it unchanged, and it can be split again.

| Part of a lane | Whose it is |
| --- | --- |
| Threads | A share of the split engine's, forked by `threadteam`. tenferro creates none, and the shares may not exceed what there is |
| Scratch | Its own. The split engine keeps it for the lane of the same index in the next split; `cache_usage`, `clear_caches` and `recover` include it |
| Host pool, plan cache | Shared with the split engine, so one bound holds for all lanes. If two lanes make the same plan at once, the first is kept |
| Leased plans | Its own; they end with the lane |
| `usage` | Added to that of the split engine at the end |

E4 is one sentence, and these are the conservative readings of it:

- Only scratch is said to be a lane's own, so nothing else is duplicated.
- Only a CPU engine is split, and only through `&mut Engine`, not from inside a kernel. A kernel splits its token.
- Wrong shares are refused with `Error::Lanes` before any lane is made, so a refused request changes nothing that the engine keeps. They are never rounded or clamped. A broken or foreign engine is reported first.
- A panic in a lane is a panic during a run (E5). All lanes finish, then the split engine is broken, with the cause of the first such lane. A lane that called `recover` itself does not break it. What counts is the engine that the lane was given, also if `f` put another one in its place. An ordinary error of an op breaks nothing and is a result of `f`.

## Device access and transfers

A backend implements `Device`. The engine calls its hooks for output memory, the combine of K4 and the transfers. `Execution` lends the backend to a kernel:

- `device_mut` borrows it exclusively, because the right to submit belongs to the running call (E2). `device_and_plans` lends the plans next to it, so that a plan can be made on the device.
- `device_scratch` allocates device memory for the kernel, for example for a packed operand. It passes the checks of a fresh output. The kernel drops it once the work is submitted, and the stream orders the release (S3).

**The backend cannot be replaced (K3a), but its own crate has to see to that.** `&mut D` would let safe code swap two values of a public type. A backend type therefore has no public constructor, and its crate never hands out a value. A transfer between two engines shows the backend of the source to that of the destination. That one cannot carry the borrow to where a second value of the type is borrowed, because ops and backends are `'static`.

`to_device`, `to_host` and `to_engine` copy exactly the elements of the view into a compact tensor (S4). A tensor that is already on the right side is shared.

| Direction | Elements with gaps | When the call returns |
| --- | --- | --- |
| `to_device` | Packed once on the host | The copy may be queued; it reads a staging copy, never the caller's memory |
| `to_host` | Gathered on the device by the combine kernel | All elements have arrived |
| `to_engine` | Gathered on the source by the combine kernel | The copy may be queued; both devices order it, so the source may be dropped at once |

The first two take one engine and refuse memory of another domain. `x.to_engine(&mut source, &mut destination)` borrows both engines and is the only way across domains. The backend of the destination does the copy in its hook `Device::copy_from`. It gets the backend of the source as `&mut dyn Device`, and refuses one that it does not know.

A hook that returns an ordinary error leaves the engine usable; `Error::Device` carries the message of the driver. A panic, or `Error::EngineBroken` for completion that the backend cannot prove, breaks the engine. This holds outside a kernel too (E5). If it happens in a transfer between two engines, both are broken, and each has to recover: neither can tell whether the other one still reaches its memory.

## The CUDA engine

`one_route::open` makes an engine that owns one runtime of the pinned `t4a-cuda-runtime`, with a stream and memory of its own. It shares nothing with `CudaEngine` and takes no submission lock (E2).

**Memory.** `Memory` owns one allocation. Dropping it on any thread enqueues the release on the stream, after all earlier work (S3). It may outlive the engine.

**Submissions.** A kernel enqueues work through `CudaExt::with_raw`, which lends the stream while the context is current (E6). The kernel passes along every host resource that the work needs after the call. The runtime reserves all of them before the closure runs, or refuses the submission before anything is enqueued (S5).

E6 also says (maintainer decision, 2026-12-30):

> the first use of a kernel on an engine may compile and load a module and may wait for work already queued in the same device context. Warm calls, imports and transfers with loaded kernels do not wait, except under S5 or E3.

| The closure | What the engine does |
| --- | --- |
| Returns | The submission is published; nothing waits |
| Fails | It waits until the stream is idle, because part of the work may be enqueued. The engine stays usable |
| Panics | The panic is caught inside the scope of the runtime and continues after the scope is closed. The engine is broken and can recover in place (E5a) |

If the wait fails as well, completion is unproven and the engine is broken.

**Destruction outside the locks (E3a).** The runtime drops a finished resource under its own lock. That drop only moves the value to a list; the engine destroys the values of the list at its next submission or wait, when it holds no lock of the runtime. A kept value may own memory of the same engine.

**Waiting.** Version 0.1.3 of the runtime looks for finished work before its stream barrier and not after it. The engine therefore looks a second time after the barrier, and then destroys what was kept. Only then do the counters show an idle engine.

**Quarantine.** While completion is unproven, the engine refuses all work, and all memory of its domain is refused as an operand. Memory dropped in this state is kept and counted. A recovery that proves the stream idle releases it. If the engine is dropped without that proof, the memory is leaked.

**Transfers.** An upload is copied to pinned memory of the engine first, in chunks of at most 8 MiB, each of them one submission. A chunk is used again once its copy is complete, and the engine keeps at most 64 MiB of idle ones. Those of the runtime are not used, because version 0.1.3 offers no way to free them. A download goes through one pinned buffer in chunks of at most 8 MiB, and waits for each of them. The engine keeps that buffer for the next download. A successful recovery frees all of this memory (E5a).

**Two engines.** A transfer uses `Runtime::copy_between`. The copy runs on the stream of the destination, after the earlier work of the source; the later work of the source waits for it on the device. Nothing waits on the host while the runtime has room (S5) and the kernels it needs are loaded (E6).

- The runtime copies whole buffers that are marked as initialised. If the tensor covers its allocation, the engine marks the allocation in place: all of it was written by work on its stream (S6). Contiguous elements that are only a part of their allocation are copied out on the source first. That is one more launch, which `Usage::packed` does not count because nothing is rearranged.
- `DeviceStats` counts direct copies and copies that the runtime stages through the host. The second kind happens between two physical GPUs and is **not verified**: no test has run on two. It leaves up to 64 MiB of idle pinned memory in the runtime of the destination, which a recovery cannot free with version 0.1.3. E5a ([#3453](https://github.com/tensor4all/tenferro-rs/issues/3453)) permits that; draining it is tracked in [t4a-gpu-backend#44](https://github.com/tensor4all/t4a-gpu-backend/issues/44).
- After a failed copy both streams have to be proven idle. If one cannot, both engines are broken.

**Imports (S1).** `CudaExt::import` borrows memory of another library without a copy, on the stream of the engine and after the writes of the producer. It returns a `Memory` that is never writable, so it is neither a destination nor donated. All live imports that reach into one allocation, by the base address that the driver reports, have the same `AllocationId`. Once the last of them is released, the same address starts a new identity. `DeviceStats` counts such an allocation once, with its whole size, however many imports reach into it, and so does the quarantine (E3a); `live_imports` counts the imports. The runtime calls the owner's `release` once, after the last work that uses the memory. A refused import returns the owner. This is the storage contract only; DLPack for the new tensor type follows in #3453.

**Combine (K4).** An update of a target is one submission of launches from the kernel catalogue, and nothing waits for it once its kernels are loaded (E6). A kernel uses the same updates through `CudaExt::update`, to pack an operand or to scale its result.

| Mode | Launches | Reads the old values |
| --- | --- | --- |
| `Overwrite` | A strided copy, or a strided conjugation | No |
| `Combine` with `beta == 0` | A product with `alpha`, which is broadcast from device memory | No |
| `Combine` otherwise | An axpby in place | Yes |

- **Conjugates.** The catalogue does not scale a conjugate. `alpha * conj(x) + beta * y` is therefore computed as the conjugate of `conj(alpha) * x + conj(beta) * conj(y)`. This rounds in the same way, needs no temporary, and takes one or two launches more.
- **Layouts.** Axes along which both operands continue are merged first. The catalogue then checks that every element is inside its memory. More than 25 axes that cannot be merged are `Unsupported`.
- **Kept between calls.** The engine keeps the functions it has bound, at most four, and the device memory of the last pair of coefficients, 32 bytes. That memory is counted as one live allocation. The first use of a mode compiles and loads its module, which blocks the call. On the A100 it also waited for work that was queued on a stream of somebody else. E6 allows both.

**Limits (S5, S5a).** Those of the runtime: 256 MiB of pending host bytes, which loaded modules share, and 1024 records. `DeviceStats` reports both limits and what is used. Device memory such as a work area is not charged. A submission that can never fit is refused before its first enqueue; one that does not fit now waits for older work, which `pressure_polls` counts.

**Failures (E5, E5a).** If completion cannot be proven, the engine is broken and quarantines the memory of its whole domain, so an input that the failure did not touch is refused too until a recovery. `recover()` proves the stream idle and continues with the same domain and stream. With runtime 0.1.3 any failure of submitted work breaks the runtime for good. A recovery that succeeds therefore proves all work, and after a terminal failure `recover()` always fails. While an engine is broken its `DeviceStats` cannot be read.

**Test hooks.** The feature `test-hooks` is off in production. With it a test can fail the engine's proofs of completion, break the runtime through its own closure, read the quarantine of a broken engine, and fail a launch in the call table of cuFFT.

**Vendor plans.** `Cuda::memory` allocates device memory that a kernel owns, `Cuda::context` lends the context to a destructor that may run after the engine is gone, and `CudaExt::wait` waits until the stream is idle. None of them needs a lock of the runtime at the time a plan is destroyed. `Cuda::stream_plan` binds a vendor plan and its work area to the stream of the engine for good, and `CudaExt::with_plans` submits work that uses such plans. This is the separate type that E3 asks for: each submission holds its own share of plan and work area until its work is complete, so a plan may be submitted again, or evicted, while earlier work is queued.

### The FFT on cuFFT

`C2c` in `tenferro-one-route-fft` has a CUDA kernel behind the feature `cuda`. It loads cuFFT at run time; `TENFERRO_CUFFT_PATH` names libraries to try first. It supports what the host supports: a compact overwrite is written directly, and every other target gets a staged result, which the engine combines (O1, K4).

- **Operands.** cuFFT reads a contiguous operand where it is. An operand with gaps, or a conjugate, is copied once into the target and transformed there, so packing needs no extra memory. A donated operand is transformed in place, after a conjugation in place if there is one. `Usage::packed` counts the elements with gaps, as on the host.
- **Scaling.** One launch after the transform multiplies the real and imaginary parts by the factor of the normalisation.
- **Without cuFFT.** An empty batch launches nothing. A line of one element is copied, without a plan and without a wait.

- **Key.** Precision, direction, length, batch, stride, distance, in place or not, and the limit of the work area. The number of blocks is not in it: axis 1 of `[3,5,1]` and `[3,5,2]` use one plan, once and twice.
- **Batches.** A cuFFT batch has one distance, but the lines of a middle axis need two. The larger of the extents before and after the axis becomes the batch, and the other one is the number of launches. A batch whose work area would exceed 256 MiB is split, and what is left over gets a plan of its own. If a single line of a batch needs more, the call fails before it launches anything.
- **Ownership.** A plan owns its work area and its context, and cuFFT is never unloaded. The kernel leases the plans, launches everything including the scaling, and drops the leases without a wait (E3). A later call may take the same plan and enqueue it behind that work, on the same stream. Each submission keeps its own share of the plan until its work is complete, so an evicted plan is destroyed only after the last submission that used it (E3a). The leases of the core are unchanged. NVIDIA's documentation does not say whether a plan may be destroyed while its work is pending, so nothing here relies on that.
- **Failure.** If a launch fails, the raw scope proves the stream idle once, and the plan stays usable. If completion cannot be proven, the plans are never found again, also after a recovery. They are destroyed once all their own work is proven complete: by a recovery (E5a), or by the completion event of each submission, which a broken engine still looks at because retirement goes on (E5). Without such a proof they are never destroyed.

`cuda::plan_stats` counts the plans that the process created, that it destroyed, and that cuFFT failed to destroy; `DeviceStats::stream_plans` has the plans of an engine that are not destroyed yet, and `Engine::lease_stats` counts reuses. `Engine::with_lease_limit` sets how many plans an engine keeps.

### Decision: cuFFT plans are retired, not waited for (E3)

E3 lets a family wait for completion before it returns a plan if a recorded measurement shows that not waiting gains little, and leaves the choice for cuFFT to stage 1. The owner decided on 2026-12-30: "the RETIRE form of the cuFFT plans is kept, the WAIT form is deleted. Both allocators (vmm and pool) stay; the question was never about them."

The measurement (M1) compared a `C2c` that waited at the end of every call with one that did not, at `3049a327b` on an A100 80 GB PCIe with cuFFT 11.3.0, once with each allocator ([run report](https://github.com/tensor4all/tenferro-rs/pull/3468#issuecomment-8209795623)). A sample was the wall time of 101 dependent transforms in place, `C64` with orthonormal scaling, up to the final synchronisation; "combine" adds one `Combine` after each transform. Each case had 30 valid blocks and none was rejected. Speedup is `1 - median(retire / wait)`. The band is the 95th percentile of the relative difference between two samples of the waiting form.

| Case | Speedup / band, `vmm` | Speedup / band, `pool` | Outcome with both |
| --- | --- | --- | --- |
| n = 1024, batch 1, alone | 0.3577 / 0.0335 | 0.3581 / 0.0128 | Gains |
| n = 1024, batch 1, combine | 0.0633 / 0.0388 | 0.0344 / 0.0396 | Within |
| n = 1024, batch 1024, alone | 0.1448 / 0.0206 | 0.1482 / 0.0207 | Gains |
| n = 1024, batch 1024, combine | 0.0425 / 0.0112 | 0.0438 / 0.0092 | Within |
| n = 2^20, batch 1, alone | 0.0601 / 0.0042 | 0.0595 / 0.0039 | Within |
| n = 2^20, batch 1, combine | 0.0169 / 0.0265 | 0.0177 / 0.0204 | Within |

"Gains" is a speedup of at least 0.10, and "Within" a smaller one that is no regression beyond the band. The rule was fixed before the run: the plans are retired if at least one case gains, none regresses, and no band reaches 0.10. Both allocators met it. The host had boost on and the governor `schedutil`, so these numbers support this decision only and are no published benchmark.

The harness and the form that waited were deleted with the decision; both are in the history at `3049a327b`, under `crates/tenferro-one-route-fft/examples/cuda_wait_or_retire`.

## Factorisations and solves on the host

`tenferro-one-route-linalg` has `Svd`, `Svdvals`, `Eigh`, `Eigvalsh`, `Eig`, `Eigvals`, `Qr`, `RankRevealingQr`, `Lu`, `FullPivLu`, `FullPivLuTruncated`, `FullPivLuSolve`, `Cholesky`, `Solve`, `TriangularSolve`, `Det`, `Slogdet`, `Inv`, `Pinv`, `Lstsq`, `Norm`, `Outer` and the state `HouseholderQr`, for `f32`, `f64`, `Complex32` and `Complex64`. All 23 linalg names of the frozen inventory have an op here. The numerical work and the loop over a batch belong to `tlinalg`. The crate has the shape rules, the reading of operands, and the results for matrices without elements.

- **Shapes.** The first two axes are those of a matrix; all others count matrices.
- **Operands.** The provider reads any strides that are not negative, so such an operand is not copied. One with negative strides, or a conjugate, is copied once into the scratch through strided. The pivoted QR and the Householder state read contiguous operands only and copy the others.
- **Destinations.** Overwrite only, as the frozen contract says (`capabilities.json`). A destination with gaps is staged. A combine mode on any output is `Error::Unsupported`, before anything is written. `Outer` is the exception: its contract has the combine modes, so a combine is staged like a destination with gaps.
- **In place.** `Solve` takes over a consumed right-hand side, and `HouseholderQr::factor` a consumed matrix (S2).
- **Failures.** They arrive as `Error::Kernel`, which holds a `LinalgError`: no convergence, an element that is not finite, a singular matrix, an invalid argument. The engine stays usable (E5). One bad matrix of a batch fails the call.

**Ops that the provider does not have.** `tlinalg` has none of `Det`, `Slogdet`, `Inv`, `Pinv`, `Lstsq`, `Norm` and `Outer`. They are built from what it has, and from strided and `cpueinsum`; no loop here contracts anything.

| Op | Built from |
| --- | --- |
| `Det` | packed LU, then the exact product of the pivots: an integer of as many bits as it takes, for each component, in units of one power of two. Each component is rounded to the dtype once, at the end, to the nearest number with ties to even. So components that cancel are exactly zero, and one is lost only if it is outside the range of the dtype itself. The integers lie in the scratch of the engine; for `n` pivots they take `O(n^2)` steps, after an LU of `O(n^3)`. The element itself for order one |
| `Slogdet` | the same LU, then the product of the phases of the pivots and the sum of the logarithms of their magnitudes, in `f64` for every dtype. The magnitude of a complex pivot is taken relative to its larger part, so it does not overflow. A singular matrix gives the sign zero and the logarithm negative infinity |
| `Inv` | `Solve` with the identity as the right-hand side, in the destination |
| `Pinv` | thin SVD, then the product of the scaled factors through a `cpueinsum` plan that the engine keeps |
| `Lstsq` | Householder QR, `q^H b` through the reflectors, triangular solve. `m >= n`. A negligible diagonal element of `r` is `LinalgError::Singular` |
| `Norm` | reductions of strided; singular values for the orders 2 and -2 of a matrix. An order `p` is refused only if the real dtype does not hold `p` and `1 / p` as finite numbers that are not zero |
| `Outer` | the outer product of strided |

**General eigenproblems.** The outputs of `Eig` and `Eigvals` are complex also for a real matrix, in the precision of the operand. The eigenvectors of `Eig` are the right ones, normalised to the 2-norm one by `tlinalg::gauge::normalize_eig_vectors`; a column without a direction or with an element that is not finite is `LinalgError::NonFinite`. Their phase and the order of the eigenvalues are the provider's and not promised, so `Eig` has no gauge option.

**The Householder state (Q5).** `tlinalg` has functions on slices for it and no type. `HouseholderQr` is that type: an opaque pair of tensors, with the methods `factor`, `from_factors`, `append`, `r`, `q_columns` and `apply_q`. Its ops are private, because what the two tensors contain is the provider's choice and no caller should depend on it. Each method is one call of the public entry.

**Gauges (Q4).** `QrGauge::PositiveDiagonal` of `Qr` and `RankRevealingQr` follows the table in `tlinalg::gauge`, as the owner decided on #3453: the diagonal is exactly real and never `-0.0`; a finite entry whose magnitude overflows becomes `+inf` and keeps its phase; an entry off the real axis that is not finite has phase one. The published route differs in these rows, and in the last bit of ordinary complex values. The CUDA kernel follows later ([t4a-cuda-kernels#92](https://github.com/tensor4all/t4a-cuda-kernels/issues/92)); until then the two backends differ there. The Householder state keeps the rule of the published route, in which a complex entry that is not finite spreads through its row and column. `VectorGauge::CanonicalPivot` of the SVD and of `Eigh` has the arithmetic of the published route.

**Provider version.** The gauges and the state are not in the released `tlinalg` 0.17.1, so the workspace takes a fixed commit through `[patch.crates-io]`. The pin is removed when `tlinalg` 0.17.2 is published and never goes into `main`; before that promotion the tests of `tenferro-linalg` have to pass against the registry version.

## Storage of a host block

A host block is a counted record that points to the payload. A cold block therefore takes **two allocations**, as S1 says: the payload, aligned to 64 bytes, and the record with its count (`Counted`, an `Arc`). The pool keeps the two together, so a warm block reuses both and a warm call allocates neither.

The owner chose the standard `Arc` over a count inside the payload allocation (the intrusive variant), which would need only one allocation. The condition was that `Arc` is at most 5 ns slower at n = 4 of the overhead gate, measured on evo2. **At `61cf4202` it is 3.5 ns faster there (-3.5 ns), so the condition holds and the intrusive variant does not come back.** The repository has the samples of the earlier comparison on the development host ([raw data](../worklogs/2026-12-29-one-route-block-count-raw.txt)), which also stayed within the limit; it does not have those of evo2.

**Reuse (K = 2).** A block of `S` bytes serves a request of `R` bytes only if `R <= S <= 2R`. The owner decided on 2027-01-01 that the factor 2 is a fixed part of the contract and not an option. A small result therefore never takes a much larger block: in the pattern of [#3516](https://github.com/tensor4all/tenferro-rs/issues/3516), a 1 MiB block stays in the pool while the caller keeps results of 32 KiB, and the next large request finds it. A live result holds at most twice the memory that it asked for. An empty payload counts as a request of one byte. The contract does not say which of several blocks that fit is taken.

**Owned `Vec`.** `Tensor::into_vec` copies the elements, in column-major order, into a new `Vec` with room for exactly these elements, and drops the tensor. The `Vec` never takes over the storage, so a pooled block goes back to its pool, at once or with the last handle that shares it. No other way out of pooled storage gives its allocation to the caller. The price is one copy on the calling thread; `map` reads without it, and an operation can write straight into a destination of the caller.

**Large outputs.** The limit counts idle payload and is 64 MiB by default, of which 256 KiB are set aside for the slots (see [Caches](#caches)). A block above the rest is freed when its tensor goes, so every call that makes such an output allocates it again and pays for the first touch of its pages. Two large sizes that exceed the limit together evict each other and are not reused either, unless one block serves both under the rule above. The remedy in both cases is a larger limit, `Engine::with_host_pool(HostPool::new(bytes))`; the default stays 64 MiB (owner, 2027-01-01).

## Clauses and tests

"Host" means implemented and tested on the CPU. "Test device" means that the core's part is tested with the queue device of `tests/queue_device`, whose work runs only when it is drained; the real device part is open. "A100" means that the tests named after it passed on an A100 with both allocators (`vmm` and `pool`) at `14d9db924163261e91827265d5ca155a4d90bd21`; those of the engine are in `crates/tenferro-gpu/tests/one_route_engine.rs`, those of transfers and imports in `one_route_transfer.rs` and those of limits and failures in `cuda_failures.rs` next to it, those of cuFFT plans (E3, E3a) in `fft/cuda_lifetime.rs` and `fft/cuda_retire.rs`, and those of the targets of the FFT in `fft/cuda_fft_matrix.rs`. All seven device suites passed at that commit (Slurm jobs 18950-18963 on `primerose`). `cuda_failures.rs` passed 14 of 14 tests, unfiltered, including three that had never run on a device before: `a_recovery_gives_up_the_staging_of_uploads_and_downloads`, `uploads_reuse_their_staging_once_it_is_complete` and `two_imports_of_one_allocation_are_one_in_the_quarantine`. `cuda_retire.rs` passed 16 of 16. `C2c` itself retires its plans at that commit, so the device tests of the FFT cover that. Earlier runs, as history: all suites but `cuda_retire.rs` at `f7bf6ed5` ([run report](https://github.com/tensor4all/tenferro-rs/pull/3468#issuecomment-8204598175)), `cuda_retire.rs` at `af1ce672` ([run report](https://github.com/tensor4all/tenferro-rs/pull/3468#issuecomment-8206329084)), and `a_full_cache_destroys_every_evicted_plan_once` there at `ecb6ec12` ([run report](https://github.com/tensor4all/tenferro-rs/pull/3468#issuecomment-8206804272)), after a fix of the test. `gpu/` is `crates/tenferro-gpu/src/cuda/one_route`. File names without a directory are in `crates/tenferro-core/tests`; `fft/` is `crates/tenferro-one-route-fft/tests`.

| Clause | State | Tests |
| --- | --- | --- |
| S1 storage variants | Host, test device | `native_storage.rs`, with `a_large_block_stays_in_the_pool_when_small_results_are_kept` and `an_owned_vec_has_its_exact_size_and_leaves_the_block_in_the_pool`; `a_block_serves_from_its_size_down_to_half_of_it` in `src/storage/native/tests.rs`; `storage.rs`, `external_payloads_pass_the_entry_and_are_released_once`; A100, for imports: `overlapping_imports_share_one_read_only_allocation_until_their_last_use`, `a_refused_import_returns_its_owner_and_leaves_nothing_behind`, `an_import_crosses_to_another_engine_and_may_outlive_its_own` |
| S2 donation | Host, test device | `donation_*`, `a_kernel_cannot_keep_or_read_a_donated_operand`, `load_accepts_a_donated_operand_only_in_the_target_that_holds_it`, `compact_relabel_donates_between_different_shapes`, `a_permuted_operand_with_equal_extents_is_not_taken_over`, `a_device_op_runs_after_submission_and_reuses_a_consumed_operand` |
| S3 device memory | Test device | `device_destinations_must_be_exclusive_writable_disjoint_and_not_quarantined`, `a_kernel_gets_the_device_its_plans_and_device_scratch`, `device_scratch_obeys_the_rules_of_an_allocation`; A100: `queued_work_does_not_read_memory_that_the_caller_changes_or_reuses`, `tensors_outlive_their_engine_and_then_return_their_memory` |
| S4 domains | Test device | `placement_and_domain_are_checked_for_operands_and_destinations`; `transfer.rs`, with `a_transfer_between_engines_is_ordered_on_both_and_keeps_dropped_sources` and `exactly_the_elements_of_a_view_cross_and_gaps_are_gathered_on_the_source`; A100: `an_operand_of_another_engine_is_refused_before_any_work`, `a_transfer_goes_directly_and_does_not_wait_for_either_engine`, `a_dropped_source_is_not_reused_before_the_copy_has_read_it`, `a_chain_over_three_engines_and_back_is_ordered_by_the_devices`; `warm_calls_do_not_wait_for_a_stream_that_is_held` |
| S5, S5a bounded work | Test device: quarantine check. A100: reservation before the first enqueue, exact limits, pressure and groups | `memory_is_released_at_once_unless_completion_is_lost`, `a_submission_keeps_its_resources_until_it_is_complete_or_is_refused_whole`, `all_counters_return_to_the_warmed_baseline`; A100: `host_bytes_are_admitted_up_to_the_exact_limit`, `records_are_admitted_up_to_the_exact_limit`, `a_large_work_area_is_not_a_charge_on_host_bytes`, `a_group_refused_after_another_one_leaves_that_one_to_retire_normally`, `pressure_waits_for_older_work_and_destroys_what_it_kept` |
| S6 initialisation | Host | `padded_foreign_tensor_requires_span_initialisation_before_mapping`, `unfinished_reacquired_and_forgotten_guards_leave_outputs_unwritten`, `load_initialises_fresh_caller_and_donated_targets_and_conjugates` |
| T1–T4 claims and casts | Host | `tensor_claims.rs`, doctests with `compile_fail` twins |
| T5 dtypes | Host | `external_payloads_pass_the_entry_and_are_released_once` |
| T6 layouts | Host | `layout.rs`, `transforms_share_storage_and_select_the_right_elements` |
| T7 mapping and transfer | Host, test device | `a_mutable_map_needs_exclusive_writable_and_distinct_elements`, doctests of `Tensor::map`; `transfer.rs` for `to_host`, `to_device` and `to_engine`; A100: `exactly_the_elements_of_a_view_arrive_for_every_dtype` |
| K1 one entry | Host | `entry.rs` |
| K2 finish and tokens | Host, test device | `unfinished_*`, `submission_tokens_bind_target_acquisition_and_call`, `a_submission_token_does_not_finish_a_target_of_another_engine_of_the_domain` |
| K3 validation before writes | Host, test device | `k3_*`, `fft/host_spans.rs`, `a_destination_that_cannot_match_is_refused_before_the_kernel_runs`, `imports_are_checked_for_size_and_alignment_and_a_refusal_returns_the_memory` |
| K3a the validated op and engine | Host | `call_open_rejects_another_type_or_instance_but_accepts_zero_sized_ops`, `configuration_changed_after_inference_cannot_change_validated_target`, `nested_calls_use_the_public_entry_and_a_nested_panic_fails_the_outer_call`, `compile_fail` of `Execution` |
| K3b exclusive destinations | Host, test device | `k3_rejects_shared_read_only_and_non_injective_destinations_before_writing`, `a_live_descriptor_outside_the_call_prevents_writes_and_donation`, `an_engine_refuses_allocations_that_break_the_write_contract` |
| K4 modes | Host, test device | `combine.rs`, `native_combine_*`, `overwrite_and_beta_zero_*`, `invalid_coefficient_*`, `padded_and_combined_device_destinations_are_staged_once`, `a_device_combines_a_conjugated_operand_and_complex_coefficients`; `gpu/combine/tests.rs` compares the planned launches with the host; A100: `a_combine_agrees_with_the_host_for_every_dtype_layout_and_mode`, `a_combine_with_beta_zero_never_reads_and_an_empty_one_never_launches`, `a_thousand_delayed_combines_keep_their_dropped_operands`, `every_target_agrees_with_the_cpu_and_keeps_its_gaps`, `beta_zero_never_reads_the_old_values` |
| K5 failures | Host | `error_halfway_*`, `two_output_failure_*` |
| E1, E2 engine | Host, test device | `device.rs`, `engine.rs`, `cpu_resources_and_pool_accessors` in `tenferro-cpu` |
| E3 plans and leases | Host, test device | `an_engine_reports_and_clears_all_its_caches`, `plans_are_shared_bounded_and_evicted_least_recently_used_first`, `a_removed_plan_is_not_found_again_even_by_an_engine_that_just_used_it`; A100: `extents_that_differ_only_in_blocks_share_one_plan`, `a_chain_of_transforms_in_place_reuses_its_plans_and_allocates_nothing`, `a_hundred_dependent_calls_are_queued_on_one_plan`, `a_warm_transform_never_waits` |
| E3a retirement | Test device | `leased_plans_are_exclusive_and_outlive_eviction_and_the_engine`; `gpu/retire/tests.rs` for destruction outside the locks; A100: `a_shutdown_with_queued_work_destroys_what_it_kept_and_returns_its_memory`, `a_full_cache_destroys_every_evicted_plan_once`, `an_engine_destroys_its_plans_when_it_goes_without_a_current_context`, `an_evicted_plan_lives_until_the_last_of_its_submissions_is_complete`, `a_thousand_queued_transforms_outlive_their_operands_and_their_evicted_plan`, `the_last_owner_of_a_plan_goes_*`; for imports `gpu/retire/tests.rs` and `two_imports_of_one_allocation_are_one_in_the_quarantine` |
| E4 lanes | Host | `lanes.rs`: `lanes_have_their_own_scratch_which_the_engine_keeps`, `lanes_share_plans_and_the_host_pool_and_their_tensors_outlive_them`, `a_panic_in_a_lane_breaks_the_engine_after_all_lanes_have_ended`, `an_engine_taken_out_of_its_lane_stays_valid`, `a_broken_lane_breaks_the_engine_also_if_its_engine_was_replaced`, `byte_scratch_is_aligned_uninitialised_and_reused`; the unit tests of `one_route` in `tenferro-cpu`, with `lanes_have_the_threads_of_their_shares_and_run_at_the_same_time` and `an_engine_kept_after_its_lane_has_no_threads_any_more`; `splitting_an_engine_creates_no_threads` in `one_route_lanes.rs` and `refused_shares_make_no_lane_and_leave_nothing_behind` in `one_route_refused_lanes.rs` there; `fft/lanes.rs`; `compile_fail` examples of `with_lanes`, `with_exec`, `scratch` and `byte_scratch` |
| E5, E5a broken engines | Host, test device | `panic_halfway_*`, `a_panic_whose_payload_panics_when_dropped_still_only_breaks_the_engine`, `pool_worker_panic_*`, `unproven_completion_breaks_the_engine_until_the_device_recovers`, `a_device_failure_outside_a_kernel_breaks_the_engine_only_if_work_may_be_left`, `a_failed_transfer_leaves_the_engine_usable_unless_completion_is_unproven`, `an_unproven_transfer_breaks_both_engines_and_a_refused_one_neither`, `recovery_discards_private_caches_and_keeps_a_shared_one`; A100: `unproven_completion_quarantines_until_the_engine_recovers_in_place`, `results_of_unproven_work_are_refused_until_a_recovery_proves_them`, `a_terminal_failure_of_the_runtime_is_never_recovered`, `a_source_that_fails_for_good_never_gives_its_allocation_back`, `fft/cuda_fft_failures.rs`, and the module `failures` of `fft/cuda_retire.rs`; for staging `gpu/staging/tests.rs`, `a_recovery_gives_up_the_staging_of_uploads_and_downloads` and `uploads_reuse_their_staging_once_it_is_complete` |
| E6 raw vendor access | A100 | `work_before_inside_and_after_a_raw_scope_runs_in_order`, `a_panic_inside_a_raw_scope_breaks_the_engine_until_it_recovers_in_place`, `an_error_after_the_first_enqueue_waits_once_and_leaves_the_engine_usable`, `memory_of_another_engine_is_refused_inside_a_raw_scope`; for warm calls `warm_calls_do_not_wait_for_a_stream_that_is_held`, see below |
| O1 op trait | Host | every test op uses public items only; `a_device_supports_what_the_host_supports` in `fft/cuda_fft_matrix.rs` |
| O2 shapes | Host | `shapes.rs`, `o2_concrete_alloc.rs`, `symbolic_and_concrete_inference_agree` in `fft/cpu_fft.rs` |
| O3 extents | Host | `outputs.rs`, with `guards_and_support_are_decided_for_the_actual_shapes_before_any_caller_write` and `an_exact_call_with_an_undecided_guard_is_refused_before_the_kernel_runs` |

FFT correctness is in `fft/cpu_fft_matrix.rs`; that a strided input is gathered once and a donated one is transformed in place is in `fft/allocations.rs`. The arithmetic of batches and the making of plans are tested without a device in `crates/tenferro-one-route-fft/src/cuda`; unscaled transforms on the device are compared with the CPU in `fft/cuda_lifetime.rs`, which passed on the A100 too. All normalisations, operands with gaps, conjugates and all targets are compared in `fft/cuda_fft_matrix.rs`, in 1728 cases on the A100.

**First uses and held streams.** A first use of a kernel may wait for a stream that somebody else holds (E6). `an_import_crosses_to_another_engine_and_may_outlive_its_own` and `warm_calls_do_not_wait_for_a_stream_that_is_held` therefore open the second engine and make the first update, which compiles and loads a module, before any stream is held. They log the times of these cold steps and do not limit them. While a stream is held they make only imports, transfers and updates with loaded kernels, and they fail if one of these waits. Both passed on the A100 at `f7bf6ed5` with both allocators ([run report](https://github.com/tensor4all/tenferro-rs/pull/3468#issuecomment-8204598175)). The first update took 3 to 11 ms with no stream held; behind the gates an import with a transfer, and the same update again, took about 0.1 ms each.

The import test failed on the A100 before that, with both allocators, for two reasons. Both were in the test, and the engine was not changed for them.

- **A cold call waited behind the gate.** At `39d3b9d3` the first update came while the stream of the producer was held, and waited until the test's gate gave up after ten seconds ([logs](https://github.com/tensor4all/tenferro-rs/pull/3468#issuecomment-8202382278)). At `9f55f45b` the other test timed each kind of step behind a gate of its own, and only the first update waited ([logs](https://github.com/tensor4all/tenferro-rs/pull/3468#issuecomment-8202802733)). No test times a first update behind a gate any more; those runs are the record of that wait.
- **The test kept a slice.** At `9f55f45b` a slice of the import was still alive in the test, so the import was not released. The slice is now dropped together with the import.

## Why the unsafe code is sound

- **One base pointer.** A host block takes its pointer once, before it is shared. Every slice is derived from it and covers only the span of the layout, so two descriptors of one foreign allocation never form references to each other's elements.
- **Uniqueness.** All storage that may be written is held through `storage::Counted`, an `Arc` that cannot have a `Weak`: the field is private, and the type offers neither a downgrade nor the `Arc` itself. A handle that reads a count of one while it is borrowed exclusively is the only one and stays it. An acquire fence after that read pairs with the release decrement of every dropped handle, so their uses happen before the write. The full argument is in the documentation of the type. A write to host memory, the return of a block to its pool and the pool's path without a lock all ask with `&mut`. The check through a shared borrow only admits a call; its callers, the entry and the engine, own the tensor or borrow it exclusively.
- **Device allocations.** The count of a handle covers only the clones of one descriptor. The descriptors of one allocation therefore share its `AllocationId`, which lists the byte ranges of all that are alive. A destination, a donated operand and a new output need a count of one and no other live range that overlaps theirs. The range is all the memory of the descriptor, not only what its layout reaches, because a kernel gets the whole. This is a check at admission and not a lock: it excludes the overlapping descriptors that are registered when the call is validated, but does not prevent a later registration, not even while the call runs. A descriptor registered later can only be used by later work of the same stream, which the stream orders after the call. The backend must return the same identity for every descriptor of an allocation; the core cannot check that.
- **S2 without `Arc::get_mut`.** S2 names a proof by `Arc::get_mut`. The implementation uses the check of `storage::Counted` instead: a count of one, followed by an acquire fence. The maintainer accepted it in this place, with its Miri tests ([decision on #3453](https://github.com/tensor4all/tenferro-rs/issues/3453#issuecomment-8199521446), 2026-12-30). Both checks decide the same. But `get_mut` also locks the weak count, an atomic exchange in each of the three checks of a warm call, to exclude a `Weak` that the type already rules out. With it a call takes 7 to 9 ns longer on the fast core of the development host and 13 to 14 ns longer on the small one, where the gate then fails with 63 ns. `Counted` relies on the release decrement of the standard `Arc`, as `get_mut` does, but that is not a documented promise. Tests that race a drop against the check therefore run under Miri; they report a data race if the fence is removed.
- **Submission tokens.** Several engines may share a domain, so a count kept by each engine would give two of them equal tokens. A submission takes its number from the process-wide counter that also issues domains and allocations. The number never repeats, so it alone binds a token to its engine, domain, target and acquisition (K2). A call on the host does not touch this counter.
- **Initialisation.** A fresh target is exposed as `MaybeUninit`; its tensor becomes readable only after the kernel declared every element written. A fresh output is compact, so its span has no holes. A donated target is exposed as initialised elements and never as `MaybeUninit`.
- **Transfers.** An upload hands the backend the bytes of a borrowed slice; the element types have no padding. The backend makes the device tensor itself through the unsafe `Tensor::from_device`, and the core checks it like a fresh output. A download fills `HostBytes`, which exposes the host memory as uninitialised. The tensor becomes readable only after the unsafe `finish`, by which the backend declares that all bytes have arrived.
- **Pool slots.** Each of the four slots of `HostPool` holds one counted block as a raw pointer. A block is returned to one without a lock, but taken out or looked at only under the lock of the pool, or by an engine that borrows the only `HostPool` handle exclusively. So there is one taker at a time, and a returning thread only replaces null: a load and a store take the block out and adopt its count once, and the size of a block can be read before it is taken, and by `stats`, because it stays where it is. After a block is stored, nothing reached through it is touched, because another thread may free it. Closing the pool leaves a marker in every slot, which refuses later blocks.
- **Erased values.** The engine keeps its backend, plans, plan keys and scratch buffers behind `dyn` pointers together with their `TypeId`. One private module, `erased`, sets both from the typed value and never replaces them, and casts only after comparing the type.
- **The token of a lane.** An engine holds only `'static` values, but the token of a lane borrows the team of the split engine. A lane is a `&mut Engine`, so safe code can take the engine out with `mem::replace` and keep it, for example in a thread-local. The lifetime of the token is therefore extended only inside a slot that is private to one module (`one_route/token.rs` in `tenferro-cpu`). The slot is emptied before the borrow ends, on return and on unwinding, by a guard that is a local variable of the scope. The token leaves the slot only as a reborrow for a callback, so no kernel can keep it. An engine that was kept finds the slot empty and gets `Error::Lanes`. Only the threads are revoked: its scratch and pool handle are its own, stay valid and stay usable. The slot is an `Rc`, so the engine cannot leave the thread of its lane.
- **Scratch between threads.** The scratch of a lane may be used by another thread in the next split. Its elements are therefore `Send`, which `scratch` demands since then, and the compiler checks the rest: the core has no `unsafe impl` for lanes.
- **Byte scratch.** The bytes are lent as `MaybeUninit<u8>` for the time of an exclusive borrow. The buffer consists of aligned units of 64 bytes, and the slice covers no more than were allocated.
- **Leases.** A plan is reached only through the one lease that holds its busy flag, set with acquire and cleared with release.

## Caches

| Cache | Owner | Default bound | Controls |
| --- | --- | --- | --- |
| `HostPool` | Engine, or the caller through `with_host_pool` | 64 MiB of idle payload, 32 blocks in its list and 4 of up to 64 KiB in slots without a lock; a pool below 512 KiB has only the list | `new(bytes)`, `clear`, `stats` (blocks, bytes, allocations) |
| `PlanCache` | Engine, or shared through `with_plan_cache` | 64 plans, least recently used first | `set_limit`, `clear`, `stats` |
| Leases | Engine | 16 plans | `with_lease_limit`, `lease_stats` |
| Scratch | Engine | Largest request per element type and of bytes, for the engine and for each lane of its widest split | `cache_usage`, `clear_caches` |

`Engine::cache_usage` reports what all of them keep, and `Engine::clear_caches` frees it. A shared plan cache is cleared only through its own handle.

An engine keeps the plan of its last two equal lookups at hand and uses it without the lock. A generation counter ends that as soon as any plan is removed from the cache. Plans are opaque, so the plan cache and the leases count entries and not bytes.

These numbers cover host memory only. For a device, `Cuda::stats` reports live, pending, cached, reserved and quarantined bytes (E3a), the pinned staging bytes, and how often the engine waited for its stream. `clear_caches` does not free the pinned memory for transfers, which is at most 8 MiB for downloads and 64 MiB for uploads. The engine also keeps a table of the identities of imported allocations. It sweeps out dead entries as it grows, so it holds at most twice as many as are alive, or 64.

`Engine::usage` reports input elements that kernels rearranged, result elements that were staged, and the largest scratch request.

## CPU overhead gate

The limit is 60 ns above a bare `rustfft` call with its output allocation, at n = 4, measured on evo2. The harness is `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs`; an invalid A/A control is reported as `INVALID`. Results and the current state of the gate are in the [work log](../worklogs/2026-12-29-one-route-stage1-cpu.md).

For three outputs the limit is 200 ns, above a bare `tlinalg::svd::svd_into` with its output allocations, at n = 2. The harness is `crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs`. On evo2 at `0edec2ca` (jobs 10712/10713, boost off, ten launches each, all valid), the FFT at n = 4 (52 ns; 52 ns at `1b426e72`) is within the 60 ns limit; the Cholesky at n = 2 (62 ns, range 45 to 75; 69 ns at `1b426e72`) is above the 60 ns limit at this run but is accepted by the owner as within the spread of the measurement (45 to 75, limit 60); the SVD at n = 2 (222 ns; 244 ns at `1b426e72`) is the maintainer-approved exception under section 14.4 of #3453 (200 ns stays the rule for other operations with three outputs). The paired run read 244 ns at `1b426e72`; the earlier reference was 232 ns. The closing evo2 run at `0edec2ca` is the reference for later stages (not slower beyond noise). The [closing work log of stage 2](../worklogs/2027-01-01-one-route-stage2-closing.md) has the rows. The [work log](../worklogs/2026-12-31-one-route-stage2-linalg.md) has the parts. The paired-harness rows frozen at the end of stage 2, including the `Eigh`, `MatMul` `(400x12)(12x4)` and conjugated `DotGeneral` `A^H B` families added on #3453, are in the [T14 row list](../worklogs/2027-01-01-one-route-stage2-t14-frozen-rows.md).

## Open: CUDA

- The copies that the runtime stages between two physical GPUs are not verified (see "Two engines" above).
- A drain for the idle pinned memory of the runtime in `t4a-cuda-runtime`, which only those copies still use, is tracked in [t4a-gpu-backend#44](https://github.com/tensor4all/t4a-gpu-backend/issues/44). E5a permits that memory until then.

Done: the device tests of imports, uploads, recovery and the FFT passed at `14d9db92`. The upstream test in which the source of a copy recovers while the destination still reads (#3454, fault 6) is merged ([t4a-gpu-backend#47](https://github.com/tensor4all/t4a-gpu-backend/pull/47)); it passed on the A100 at its head `f773a20d808728d2480ba3e61af674ca2c916bc7` with both allocators (Slurm job 18900).

These run on the project's A100 host.

## Stage 2 T4: elementwise, analytic and conversions

`tenferro-ops` (unpublished) holds the elementwise, analytic and scalar
operations of the frozen core inventory. All elementwise and analytic work is
one `Map` operation with a single primitive node in stage 2: the owner decision
of 2026-12-30 keeps fusion out of stage 2 and moves the shared expression graph
and region fusion to stage 4. `Convert` (promotion-lattice checked) and `Cast`
(explicit projection) are separate operations; both use the checked cast table
of `strided-kernel` from strided-rs#655. That table is not in a crates.io
release yet, so the root manifest patches the strided crates to the merged
commit; the patch is removed once the release is published.

Host kernels run through `strided-kernel` with the CPU `Exec` token. The ops
support a host compact overwrite natively; non-compact and combine destinations
are staged by the entry and committed by the core combine kernel. The support
inventory generated from `Op::support` is checked against the frozen
`docs/design/one-route-stage2/capabilities.json`. The 60 ns paired overhead
harness is `crates/tenferro-ops/examples/ops_cpu_overhead_gate.rs`.

## Stage 2 T5: structural, indexing and dynamic-extent operations

The structural, indexing and dynamic-extent core operations of the frozen
inventory live in `tenferro-ops`: 28 names covering reshape/transpose/moveaxis/
expand_dims/squeeze/broadcast_in_dim/slice/slice_axis/reverse/concatenate/stack/
pad/extract_diag/embed_diag/tril/triu, gather/scatter/dynamic_slice/
dynamic_update_slice/index_select/take_axis/take_rows/take_cols/take_block/
take_along_axis, and dynamic_truncate/pad_to_match. The support inventory is
generated from `Op::support` for every registered name (86 total with T4, T6 and T7) and
checked against the frozen `docs/design/one-route-stage2/capabilities.json`.
Host kernels run through `strided-kernel` plans and traversal with the CPU
`Exec` token; `dynamic_truncate` declares a `Deferred` output and allocates once
when the scalar size is known. The ops are native only for a host compact
overwrite; non-compact and combine destinations are staged by the entry. The
60 ns paired overhead harnesses are
`crates/tenferro-ops/examples/structural_cpu_overhead_gate.rs` and
`crates/tenferro-ops/examples/indexing_cpu_overhead_gate.rs`.

## Stage 2 T7: reductions, softmax and norm rows

`tenferro-ops` also holds the 17 reduction, softmax and row-normalization names
of the frozen core inventory. `Reduce` covers `reduce_sum`, `reduce_max`,
`reduce_min`, `reduce_prod`, `reduce_sum_squares`, `reduce_mean` and the five
`reduce_*_keepdims` names with an explicit axis list and a `keepdims` flag.
Axis reductions use `strided-basic`'s `ErasedReducePlan` with the same dtype and
empty-domain rules as the old CPU path: integer sum/product wrap, `max`/`min`
propagate NaN and refuse a zero-length reduced axis, `sum_squares` accepts real
floats only, and `mean` of an empty reduced axis is NaN. An empty axis list is
the identity (or the elementwise square for `sum_squares`).

`Softmax` covers `softmax`, `log_softmax`, `masked_softmax` and
`masked_log_softmax`; `Norm` covers `layer_norm` and `rms_norm` with optional
weight and bias operands. Both call the pinned `strided-nn::row` kernels with
the CPU `Exec` token. Non-compact operands are gathered into the engine's
reusable byte scratch; the row-kernel scratch is carved from the same buffer,
but warm compact calls can still allocate shape metadata. A host compact overwrite is native;
non-compact and combine destinations are staged by the entry and committed by
the core combine kernel. The support inventory generated from `Op::support` is
checked against the frozen `docs/design/one-route-stage2/capabilities.json`
(86 names with T4, T5 and T6). The old CPU behaviour and tolerances are ported unchanged;
the owner's separate softmax-row work (#3474/#3476) is not part of this step. The
60 ns paired overhead harnesses are
`crates/tenferro-ops/examples/reduce_cpu_overhead_gate.rs`,
`crates/tenferro-ops/examples/softmax_cpu_overhead_gate.rs` and
`crates/tenferro-ops/examples/norm_cpu_overhead_gate.rs`.

## Stage 2 T6: contractions

`tenferro-ops` also holds the contraction operations of the frozen core
inventory: `DotGeneral` for arbitrary contracting and batch axes and `MatMul`
for the rank-2 product. Both run on the host through `cpueinsum`/`tcontract`
plans kept in the engine's plan cache, keyed by dtype, operand and destination
layouts, conjugation, axis configuration and thread budget. A budget-one plan
uses `FaerLimit::NONE`, matching the CPU contraction rule. The ops support
overwrite, accumulate and scaled combine destinations natively for compact and
strided host layouts; device targets are unsupported. The support inventory
checks the two names against the frozen capability inventory and its
destination policy. The paired 60 ns overhead harness is
`crates/tenferro-ops/examples/contraction_cpu_overhead_gate.rs`. The plans
currently execute without a caller-owned contraction workspace; reusing engine
scratch for packed routes remains open.

## Stage 2 T8: random operations

`tenferro-ops` registers the five old core random primitives (`rng_split`,
`rng_fold_in`, `rng_uniform`, `rng_normal`, `rng_integer`) from the frozen
capability inventory. Each operation is a pure function of the algorithm
(`cbrng::RngAlgorithm`), the `I32[2]` key and the logical column-major element
index, using the scalar `cbrng` sample transforms for `F32`, `F64`, `C32`,
`C64`, `I32` and `I64` outputs. Keys are read through their strides and never
written; invalid keys, bounds and empty integer ranges are refused before the
target is written. The support inventory is generated from `Op::support` and
its random rows are checked against the frozen
`docs/design/one-route-stage2/capabilities.json`. Host compact overwrite is
native; non-compact and combine destinations are staged by the entry.

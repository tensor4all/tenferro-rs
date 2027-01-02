# Stage 6 draft — Families and bindings

> Draft for owner review — not an issue; no label is applied.

Draft files for owner review (2027-01-02). No GitHub issue or label has been
created from this file. Two proposed child issues are shown: the families in
`tenferro-sci-rs` and the bindings in `tenferro-rs`. The owner must decide
whether the sci-rs children are opened in that repository or tracked by one
tenferro-rs stage issue.

## Proposed issue A (tenferro-sci-rs)

**Title (tenferro-sci-rs#N once opened):** `[Stage 6] Families on the one-route core: fft, einsum, nn, special, krylov, tropical, tsci`

**Suggested labels:** `ai-ready` (only after owner approval), `design`

### Status (2027-01-02, draft)

Draft for owner review; `ai-ready` is not added. Stage 6 of #3453 (contract)
on the `tenferro-sci-rs` side. Depends on stages 3–5; CPU families could start
after stage 4 if the owner allows overlap with stage 5.

### Blocking points

1. #3519 (stage 3) supplies core/linalg AD rules; its O9 FFT rule lives in the
   test-support crate until stage 6 moves it to `tenferro-fft`.
2. Stage 4 (programs, sub-programs/callee AD #3345/#3456, fusion) and stage 5
   (GPU breadth) supply the execution layer and device support for family
   tests and benchmarks.
3. No matching branch exists in `tenferro-sci-rs` yet. Stage 6 needs one
   matching branch there and a paired-branch check using a CI-only dependency
   override; released manifests must not contain unpublished cross-repository
   dependencies.
4. #3198 (DLPack): real imported FFT use is proven in stage 6. #3138/#3181:
   row kernels stay core ops and activations stay in `tenferro-nn`; only the
   call form changes.
5. Freeze the sci-rs reference tests, capabilities and benchmarks at stage
   start (`87032c7`: 2,485 tests in 353 files).

### What and why

Stage 6 moves the six tenferro families and the four tsci crates onto the one
tensor type, one entry and one kernel route, moves the FFT rule out of the
test-support crate, and closes the family rows deferred since stage 2. The
sci-rs side must stay releasable without unpublished cross-repository
dependencies.

### Scope (one sci-rs issue; parts = PRs)

- **S6-1 — fft.** Move `C2c` from `tenferro-one-route-fft` to `tenferro-fft`
  on the new types; cover R2C/C2R, dtypes, normalisations, axes, strides,
  combine, CPU and CUDA, and real imported FFT use; move the stage-3 O9 FFT
  rule here; family tests and benchmark rows.
- **S6-2 — einsum.** Move subscripts/syntax/ellipsis, planning/optimizer,
  sliced/sampled and eager/traced surfaces onto the new ops; remove the
  expanded-graph interpreter and extension route (section 10); family AD;
  CPU/GPU; tests and benchmark rows.
- **S6-3 — nn, special, tropical.** Activations/layers in `tenferro-nn`
  (activations stay there, row kernels stay core ops), special functions, and
  the tropical semiring extension op through the public `Op` trait; family AD
  where applicable; CPU/GPU.
- **S6-4 — krylov.** Iterative solvers as ops carrying sub-programs (#3345),
  forward and implicit AD through callees, no per-iteration allocation, cache
  reuse; CPU/GPU as supported.
- **S6-5 — tsci.** `tsci-integrate`, `tsci-interpolate`, `tsci-optimize` and
  `tsci-specials` onto the new types/API with their tests, capabilities and
  benchmarks.
- **S6-6 — Inventory and paired-branch gate.** Every family test at
  `87032c7` has a counterpart or a checked-in table; support table covers the
  family capability inventories; family rows measured; paired-branch CI and
  release-manifest check; worklog.

### Already there in the new core

Stage 1 has `tenferro-one-route-fft` (`C2c`, CPU `rustfft` and CUDA cuFFT for
C32/C64). Stage 2 has the core ops (`Map`, `DotGeneral`/`MatMul`, reductions,
softmax, norm, structural, indexing, dynamic, random, conversions) and all 23
linalg ops. Stage 3 adds AD rules and the FFT `C2c` rule. Stage 4 adds
programs/sub-programs/fusion and stage 5 adds GPU breadth. Old family crates
stay as reference until stage 7.

### Size in the old crates

Worklog base `tenferro-sci-rs` `50d51c0`: ~90,000 lines in the six tenferro
families and ~230,000 in the four tsci crates. Measured at current sci-rs
HEAD `5c170b63`: six tenferro crates **98,057 Rust lines, 252 files, 910
tests** — `fft` 41,380/93/355, `einsum` 38,004/113/410, `nn` 3,580/7/34,
`special` 2,012/4/18, `krylov` 7,453/19/44, `tropical` 5,628/16/49; four tsci
crates **249,574 lines, 564 files, 1,744 tests** — `integrate` 11,346/26/56,
`interpolate` 24,856/59/201, `optimize` 63,209/165/560, `specials`
150,163/314/927. `tenferro-gpu-smoke` 78/2/1 is not in scope.

### Dependencies

#3453 sections 12–15 and acceptance 1, 3, 4; #3519 O9 (FFT rule); #3345/#3456
(sub-programs/callee AD); #3198 (DLPack); #3138/#3181 (call-form boundary);
stage 4 and stage 5 issues; `tenferro-sci-rs#3` (krylov sub-programs).

### Acceptance

- Every numerical family test at sci-rs `87032c7` has a counterpart on the
  new API or a checked-in table with the reason; tolerances are not loosened;
  non-numerical ownership/error/layout tests are tracked separately.
- Support table generated from `Op::support` covers everything `api_ops!` and
  the capability tables report at `99666418e` for the families; differences
  are listed and approved; public signatures checked against the inventory;
  actual writes, allocation and copy counts verified per mode and backend.
- Family benchmark rows (`cpu/fft`, `cpu/einsum` and the other family rows)
  close the stage-6 deferred ledger; no row slower than `99666418e` beyond
  A/A noise or with a listed exception; the full section 14 matrix is closed
  in stage 7.
- Family AD: FFT JVP/VJP/HVP for all dtypes, normalisations, axes, strides and
  combine modes on CPU and device; krylov implicit AD through sub-programs
  against finite differences for real and complex, with warm iteration
  allocations and cache reuse measured; other family rules tested; real
  imported FFT use (DLPack) verified.
- Row kernels remain core ops and activations remain in `tenferro-nn`; old
  registration/expanded-graph/retry paths are removed; paired branch commits
  tested together with a CI-only override; released manifests free of
  unpublished cross-repo dependencies and paired checks documented; worklog
  and inventories updated.

## Proposed issue B (tenferro-rs)

**Title (tenferro-rs#N once opened):** `[Stage 6] Bindings on the one-route core: hdf5, mpi, C API, xla, ext/sparse`

**Suggested labels:** `ai-ready` (only after owner approval), `design`

### Status (2027-01-02, draft)

Draft for owner review; `ai-ready` is not added. Stage 6 of #3453 on the
`tenferro-rs` bindings side. Runs after or alongside the families issue as the
owner decides; `xla` needs stage 4's `Program`.

### Blocking points

1. Stage 4 `Program` (for xla lowering) and the families issue (if a binding
   depends on migrated family crates).
2. `ext/sparse` is tested outside the workspace and needs its own new-type
   test gate; do not change its workspace membership unless the owner decides.
3. The existing C API crate is `tenferro-mpi-capi`; `docs/design/capi.md`
   describes a planned `tenferro-capi` that does not exist in the workspace.
   The draft covers `tenferro-mpi-capi` only unless the owner decides to add a
   C API.
4. Preserve the feature/test lanes (`hdf5`, mpi `runtime`, mpi-capi
   `test-hooks` two-rank harness, xla `pjrt`).

### What and why

The bindings stay as crates and move onto the new types per #3453 section 12.
Stage 6 completes them after the families so the one-route branch has a
complete surface before stage 7 deletes the old crates.

### Scope (one tenferro-rs issue; parts = PRs)

- **S6b-1 — hdf5.** Payload adapter onto the new `Tensor`/`View`, hyperslab IO
  and feature lane.
- **S6b-2 — mpi.** Transport collectives/ops onto the new `Tensor`/`Engine`
  with no old session/runtime; keep MPI runtime tests and examples.
- **S6b-3 — C API (`tenferro-mpi-capi`).** C entry points onto the new types;
  keep panic catching, status codes, communicator ownership and the two-rank
  harness; add `tenferro-capi` only if the owner asks.
- **S6b-4 — xla.** Lower the new `Program` to StableHLO/PJRT, replacing old
  runtime/tensor lowering; keep the `pjrt` feature; reject unsupported
  sub-programs/effects before execution.
- **S6b-5 — ext/sparse.** Standalone crate onto the new types with its own
  test gate outside the workspace.
- **S6b-6 — Inventory and gates.** Every binding test has a counterpart or a
  checked-in table; capability/support differences approved; feature lanes and
  paired-branch checks run; worklog updated.

### Already there in the new core

`tenferro-core` has `Tensor`, `Storage`, `View`, `Engine`, `Op` and targets;
stage 3 adds AD; stage 4 adds `Program`; stage 5 adds GPU breadth; the
families issue migrates `tenferro-sci-rs`. Old binding crates are reference
only.

### Size in the old crates

At `redesign/one-route` `e28b504c`: `tenferro-hdf5` **3,735 Rust lines, 11
files, 50 tests**; `tenferro-mpi` **3,690/12/17**; `tenferro-mpi-capi`
**1,651/2/6**; `tenferro-xla` **8,074/34/99**; `ext/sparse` **2,301/6/13**;
total **19,451 lines, 65 files, 185 tests**. `cbrng` (2,440/12/28) is already
a scalar dependency of the stage-2 random op and needs no tensor-type port.

### Dependencies

#3453 sections 12–14 and acceptance 1, 3; stage 4 (`Program` for xla); stage
6 families issue (paired branch, if a binding depends on families); #3198
(DLPack where a binding imports/exports it).

### Acceptance

- Every binding test at `99666418e`/`e28b504c` has a counterpart on the new
  API or a checked-in table with the reason; tolerances and error behaviour
  unchanged; feature lanes run (`hdf5`, mpi runtime, mpi-capi test-hooks,
  xla pjrt).
- Bindings use only the new types and do not reference retired interfaces of
  section 10; xla lowers the new `Program` and rejects unsupported
  sub-programs/effects before execution; hdf5/mpi round-trip parity; MPI
  two-rank harness and ext/sparse outside-workspace gate pass on the new
  types.
- Paired branch commits tested together with a CI-only dependency override
  where needed; released manifests free of unpublished cross-repository
  dependencies and paired checks documented; worklog and inventories updated.

## Open questions for the owner

- Are the tenferro-sci-rs children opened in `tenferro-sci-rs` (as proposed
  here), or is one stage-6 issue kept in `tenferro-rs` with a matching sci-rs
  branch?
- One sci-rs issue with parts S6-1..S6-5, or separate issues per family group
  / tsci?
- Should stage 6 start only after stage 5, or may CPU families and bindings
  start after stage 4 in parallel with stage 5 GPU work?
- Does "C API" mean the existing `tenferro-mpi-capi` only, or should stage 6
  add the planned `tenferro-capi` described in `docs/design/capi.md`? The
  workspace has no `tenferro-capi` crate today.
- Does `cbrng` need any stage-6 change beyond its existing use by the new
  random op?

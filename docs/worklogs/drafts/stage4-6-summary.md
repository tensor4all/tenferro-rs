# Stage 4–6 child-issue drafts — one-page summary

Draft for owner review (2027-01-02). These are drafts, not issues; no issue or
label was created. Full drafts in this directory: `stage4-programs.md`,
`stage5-gpu.md`, `stage6-families-bindings.md`.

## Stage 4 — Programs (`stage4-programs.md`)

- **What changes for a user:** Trace programs without running kernels, prepare
  once and run with checked bindings and donations, fuse elementwise regions
  through `Map`, run and differentiate callee sub-programs, execute prepared
  programs over several engines, and keep checkpoint semantics.
- **Size:** 4 PRs in one proposed tenferro-rs issue: S4-1 trace/prepare/run and
  several engines; S4-2 `Map` fusion; S4-3 sub-programs and callee AD; S4-4
  destinations coverage and stage gates.
- **Decided:** stages 4 and 5 may run in parallel after stage 3; the owner is
  asked when stage 3 is near its end.
- **Open questions:** One issue with parts S4-1..S4-4 or separate issues for
  programs, fusion, and sub-programs/callee AD? For #3384 (`strided-fused`
  constants), track the upstream prerequisite and leave the item open, or
  implement provider support here?

## Stage 5 — GPU breadth (`stage5-gpu.md`)

- **What changes for a user:** All 86 core and 23 linalg ops run on CUDA at
  `99666418e` capability parity, with GPU AD and device tests, then ROCm and
  Metal reach their present level, preserving the stage-1 device invariants.
- **Size:** 4 PRs in one proposed tenferro-rs issue: S5-1 CUDA core/linalg;
  S5-2 GPU AD and device tests; S5-3 ROCm and Metal; S5-4 gates, rows and
  worklog.
- **Decided:** stages 4 and 5 may run in parallel after stage 3; the owner is
  asked when stage 3 is near its end.
- **Open questions:** May GPU AD/device tests start before stage 4's
  prepared/fused programs? Which #3198 DLPack checklist items remain for
  stage 5 vs stage 6 or later? Which gates are required on the A100, and is
  local evidence on evo/evo2 for ROCm and the Mac worker for Metal accepted?
  One issue with parts S5-1..S5-4 or separate issues per backend?

## Stage 6 — Families and bindings (`stage6-families-bindings.md`)

- **What changes for a user:** Move fft, einsum, nn, special, krylov, tropical
  and the four tsci crates onto the one tensor type, entry and kernel route; move
  hdf5, mpi, C API, xla and ext/sparse bindings onto the new types so the
  one-route branch has a complete surface before stage 7.
- **Size:** 12 PRs across two proposed issues: issue A in `tenferro-sci-rs`,
  6 PRs (S6-1..S6-6); issue B in `tenferro-rs`, 6 PRs (S6b-1..S6b-6).
- **Decided:** the tenferro-sci-rs children are opened in `tenferro-sci-rs`
  (owner answered yes); the draft proposes issue A in `tenferro-sci-rs` and
  issue B in `tenferro-rs`.
- **Open questions:**
  - One sci-rs issue with parts S6-1..S6-6 or separate issues per family group /
    tsci?
  - Start stage 6 only after stage 5, or allow CPU families and bindings after
    stage 4 in parallel with stage 5 GPU work?
  - **C API — smallest useful part:** Does "C API" mean the existing
    `tenferro-mpi-capi` crate (S6b-3) only, or should stage 6 add the planned
    `tenferro-capi` described in `docs/design/capi.md`, which does not exist in
    the workspace today? The proposed smallest useful part is S6b-3 on
    `tenferro-mpi-capi` only; add `tenferro-capi` only if the owner asks.
  - Does `cbrng` need any stage-6 change beyond its existing use by the
    stage-2 random op?

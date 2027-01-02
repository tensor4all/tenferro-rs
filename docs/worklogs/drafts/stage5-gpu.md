# Stage 5 draft — GPU breadth

> Draft for owner review — not an issue; no label is applied.

Draft files for owner review (2027-01-02). No GitHub issue or label has been
created from this file.

## Proposed issue

**Title (tenferro-rs#N once opened):** `[Stage 5] GPU breadth: core and linalg on CUDA, then ROCm and Metal`

**Suggested labels:** `ai-ready` (only after owner approval), `design`

### Status (2027-01-02, draft)

Draft for owner review; `ai-ready` is not added. Stage 5 of #3453 (contract),
following #3519 (stage 3). May run in parallel with stage 4 after stage 3
(decided; the owner is asked when stage 3 is near its end); CUDA core/linalg
can start after stage 3, while GPU tests
of prepared/fused programs wait for stage 4.

### Blocking points

1. #3519 (stage 3) supplies core/linalg AD rules; GPU AD and device tests are
   in S5-2; the stage 4 issue supplies prepared/fused programs and CUDA `Map`
   fusion.
2. #2489 (ROCm) and #2402 (Apple GPU) are open `needs-audit` design issues and
   are rebased at stage 5. Provider crates keep their published versions; any
   missing provider API becomes an upstream issue first.
3. DLPack: stage 1 proved the storage/import contract (S1); the #3198
   checklist and tracked-leaf retention in the AD/GPU port are completed here
   (S5-2). Real imported FFT use belongs to stage 6.
4. Evidence: CUDA must be run locally on the project's A100 host; ROCm on evo
   (gfx1150, ROCm 7.2.1) / evo2 (gfx1151, ROCm 7.2.0) and Metal on the Mac
   worker where available. No paid GPU CI.
5. Owner decisions: parallel stage 4/5 start is decided — allowed after stage 3,
   with the owner asked when stage 3 is near its end; whether stage 5 is one
   issue with parts S5-1..S5-4 or split by backend.

### What and why

Stage 5 makes every core and linalg operation run on CUDA at the level of
`99666418e`, then brings ROCm and Metal to their present level. It must keep
the stage-1 invariants on real devices (no unconditional per-op host
synchronisation, bounded retirement, quarantine and recovery, checked
destinations), and it closes the stage-3 deferred ledger entries for GPU, GPU
AD and device tests.

### Scope (one stage issue; parts = PRs)

- **S5-1 — Core and linalg on CUDA.** All 86 core ops and 23 linalg ops on
  the new entry with `Op::support` parity to the `99666418e` capability table;
  port kernels and providers from old `tenferro-gpu` and
  `tenferro-linalg/src/gpu`; cuTENSOR plan tracking (#3457, #3472), VMM and
  pool allocator paths, transfers and GPU-to-GPU copy test before several GPUs
  are official, combine/destination modes, DLPack import and read-only
  ownership (#3198), failure injection and recovery. Prepared and fused
  programs from stage 4 on CUDA.
- **S5-2 — GPU AD and device tests.** Core/linalg/FFT AD rules on device;
  tracked-leaf retention through backward and imports; read-only imported
  storage; external consumer op with a CUDA kernel and `linearize` rule
  differentiated twice on a real device (acceptance 8); oracle/finite-
  difference parity on device; repeat the stage-1 lifetime/pressure/failure
  tests for the new kernels.
- **S5-3 — ROCm and Metal to present level.** Rebase #2489 and #2402; engines
  on the corresponding `t4a` runtimes; capability/support parity to
  `99666418e`; recorded device runs on the available ROCm and Metal hardware.
- **S5-4 — Gates, rows and worklog.** Support table generated from
  `Op::support` covers the capability inventory; GPU rows and deferred-ledger
  entries closed; evidence records GPU model, driver, toolkit versions, exact
  command and result; stage worklog and inventories updated.

### Already there in the new core

Stage 1 built the CUDA engine (`tenferro-gpu/src/cuda/one_route`) with
`Device`/`DeviceMemory`, stream-ordered retirement, transfers, imports,
combine, quarantine/recovery and test hooks, and the CUDA `C2c` FFT with
retired cuFFT plans. Stages 2–3 built the CPU ops, linalg and AD. Stage 4
adds prepared/fused programs. Only the FFT has run on a device so far.

### Size in the old crates

At `redesign/one-route` `e28b504c`: old `tenferro-gpu` **65,904 Rust lines,
164 files, 591 tests** (worklog 66,000). Key parts: `cuda/` 42,825/78,
`cuda/structural/` 8,972/11, `metal/` 2,959/12, `rocm/` 1,443/8,
`cuda/cutensor/` 2,311/3, `cuda/dispatch/` 825/3, `cuda/vmm/` 501/1,
`cuda/foreign_module/` 809/1, `cuda/dlpack/` 322/1. Old linalg GPU
`tenferro-linalg/src/gpu` **8,155 lines, 9 files, 17 tests**
(`gpu/linalg` 2,633/7). Old sci-rs `tenferro-fft/src/cuda` is 4,796/14;
the full FFT family migration is stage 6 (the stage-1 `C2c` is already here).
Old dispatch/session/runtime-adapter layers disappear (section 10).

### Dependencies

#3453 sections 4–8, 13–15; #3519 (AD rules); stage 4 issue (prepared/fused
programs, `Map` fusion); #2489 and #2402 (ROCm/Metal designs); #3198 (DLPack);
#3457/#3472 (cuTENSOR plans); #3453 acceptance 5 and 8.

### Acceptance

- Support table from `Op::support` covers the 86 core and 23 linalg ops on
  CUDA at `99666418e`; differences listed and approved; public signatures
  checked against the inventory; actual writes, allocation and copy counts
  verified per mode and backend; all three destination modes checked for
  `MatMul` and `DotGeneral` on GPU.
- No unconditional per-op host synchronisation on a CUDA stream in a warm
  eager or prepared run, except an E3 recorded decision; count direct driver
  and runtime waits; report unavoidable shape readbacks, admission stalls,
  explicit transfers and the final measurement barrier separately; do not
  classify an ordinary kernel wait as admission.
- AD/device: eager and traced JVP/VJP/HVP on device for real and complex
  parameters and captures; tracked-leaf retention and read-only imports;
  external consumer op differentiated twice on a real device; GPU AD oracle
  and finite-difference tests; stage-1 lifetime, pressure and failure tests
  repeated for the new kernels.
- ROCm and Metal reach their present capability level at `99666418e`;
  recorded runs state GPU model, driver, toolkit, exact command and result;
  #2489/#2402 rebased and referenced.
- Local A100 evidence for CUDA, no paid GPU CI; GPU rows and deferred-ledger
  entries closed; stage worklog and inventories updated.

### Open questions for the owner

- Stages 4 and 5 may run in parallel after stage 3 (decided; the owner is asked
  when stage 3 is near its end). May GPU AD/device tests start before stage 4's
  prepared/fused programs land?
- Which parts of the #3198 DLPack checklist remain for stage 5 (import and
  read-only ownership, tracked-leaf retention), and which are deferred to
  stage 6 or later?
- Which gates are required on the A100, and is local evidence on evo/evo2 for
  ROCm and the Mac worker for Metal accepted for the ROCm/Metal parts?
- One stage issue with parts S5-1..S5-4, or separate child issues per backend?

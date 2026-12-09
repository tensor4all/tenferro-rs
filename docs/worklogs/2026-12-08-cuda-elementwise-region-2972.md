# CUDA serves the prepared elementwise region: one launch per region

Date: 2026-12-08. Issue: [tenferro-rs#2972](https://github.com/tensor4all/tenferro-rs/issues/2972).
Design: [`docs/design/gpu-prepared-elementwise-fusion.md`](../design/gpu-prepared-elementwise-fusion.md).

## Decisions

- `CudaEngine` now overrides `TensorFusion::execute_elementwise_fusion`. Before this,
  the prepared executor planned a region and the engine answered with the trait's
  `Ok(None)`, so every region ran as one launch per instruction.
- The region is **translated, not implemented twice**: `structural/elementwise_region.rs`
  maps the runtime's `ElementwiseFusionPlan` onto the kernel crate's `FusionPlan`
  (`t4a-cuda-kernels`'s fusion vocabulary) and executes it through the existing
  `PreparedFusion`, which emits `t4a_fused_elementwise` and launches it over the flat
  domain. There is no second elementwise dispatch table on this backend, and the
  in-flight elementwise work (#2973/#2984 layouts, #2971 activations) is untouched: a
  region reaches this path only when its inputs are one flat identity-view span.
- Bit identity comes from the kernel crate, not from an argument here: the emitted
  entry is rendered from the same `abi.cuh` helpers (`t4a_cuda_add`, `t4a_cuda_exp`, …)
  whose header states they are shared "by the per-operation entries and by the
  fused-expression emitter so a fused chain and the equivalent per-op launches use one
  definition of each operation". `Subtract` is emitted as the vocabulary's `Neg` then
  `Add`, which is the same single IEEE rounding as the per-operation `-`.
- The fused source is compiled with `--fmad=false` (also in its artifact key). The
  first device run's bit-identity tests could not have caught a contracted `a*b + a`:
  their clamp saturated every element, so no upstream op reached the compared bits.
  The tests now use mixed-sign pseudo-random inputs plus special values and assert,
  from the per-operation intermediates, that each select passes the chain through on a
  share of the elements and each op's output varies; one residual risk is recorded
  under the verification conclusions.
- Every region this path cannot serve is `Ok(None)` — the per-instruction fallback — and
  never an error, which is what the executor's decline contract requires: a region with
  a non-`F32`/`F64` dtype (every complex region), a `BroadcastInDim` input view, an op
  with no fusion instruction (`Remainder`, `Conj`), a non-topological operand, an input
  that is not one flat span of this engine's allocation, or a plan above the emitter's
  instruction or parameter budget.
- Prepared regions live on the engine (`FusedRegionKernels`, bounded at eight, evicting
  the least recently used region) beside `FusedActivationKernels`, following the same
  ownership and capacity contract: one emitted module per region shape, not per call.
  A `FusionPlan` carries no tensor geometry, so one prepared region serves every element
  count and pointer set.
- The region's outputs are allocated uninitialised (`alloc_uninit_tensor_bytes`) and
  declared initialised only after the launch is admitted, which removes the zero fill
  from the call: the emitted entry writes every element it visits.

## Verification conclusions and constraints

- Translation is covered without a device: the covered vocabulary maps one instruction
  per op and the emitter accepts every translation, `Subtract` becomes `Neg`+`Add`, and
  the declines (vocabulary, dtype, broadcast view, non-topological operand, over-long
  region, non-uniform input shape) all return `None`.
- The GPU tests are `#[ignore]`d like the rest of this crate's device tests and were
  **not run for this change**: the worker had no CUDA device and no route to the A100
  host (`primerose`'s SSH key is not in this slot, and no Slurm client is installed).
  What they assert, once run on a device: a six-instruction region costs the runtime's
  own launch counter (`Stats.retirement.launches`) exactly one launch while the same ops
  through the per-operation entries cost six, the fused output is bit-identical to the
  per-operation chain for `F32` and `F64` (unary chain of twelve ops; binary chain of
  eight including `Pow`, `Maximum`, `Minimum` and `Clamp`), an out-of-vocabulary region
  declines without launching or failing, and a prepared program's three-instruction
  region runs as one launch.
- `--fmad` is a module-wide NVVM option, so it also governs the libdevice code
  inlined into a module. libdevice's `__nv_log`, `__nv_log1p` (f64) and `__nv_powf`
  contain plain `fmul`→`fadd` pairs (read from `libdevice.10.bc`), which the per-operation
  entries — compiled with the default `--fmad=true` — may contract while the fused region
  does not. If the device test reports a `Log`, `Log1p` or `Pow` mismatch, the per-op
  elementwise module needs the same option; that is the open question this run answers.
- Consequently the issue's `gpu/elementwise` before/after numbers on the A100 are still
  open. The baseline in the issue (trace `elementwise_chain_f64_1m` 0.3416 ms against
  JAX 0.08105) is the per-instruction path this change replaces; no claim is made here
  about the fused number until it is measured.

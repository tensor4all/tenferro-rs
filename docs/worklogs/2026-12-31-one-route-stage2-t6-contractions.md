# One-route stage 2 T6: dot_general and matmul

The contract is [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453)
(sections 13 and 14). This step ports the contraction operations of the frozen
core inventory to the validated route.

## Decisions

- **Operations.** `tenferro-ops` exposes `DotGeneral` with contracting and
  batch axis lists and `MatMul` as the rank-2 contraction over them. The output
  layout is `[lhs_free..., rhs_free..., batch...]`, matching the old CPU path.
- **Host route.** Plans are built through `cpueinsum::BinaryPlan` and
  `tcontract::api::Problem::from_dot_general`, and cached in the engine's
  `PlanCache` under a key of dtype, operand/destination layouts, conjugation,
  axis configuration and thread budget. A budget-one plan uses
  `FaerLimit::NONE`, as the CPU contraction rule requires.
- **Destinations.** Overwrite, accumulate and scaled combine modes run natively
  on host compact and strided layouts, including padded destinations; `beta == 0`
  never reads the old destination. Device targets are unsupported. The support
  inventory compares the two names with the frozen capability inventory and its
  `overwrite, accumulate, scaled` destination policy.
- **Conjugation.** Operand `conj` flags enter the plan as `Op::Conjugate` on the
  corresponding operand, so both inputs are honored without materializing a
  conjugated copy.
- **Workspace.** Contraction plans execute without a caller-owned
  `tcontract_exec::ArenaProvider`; packed routes currently use call-local
  workspace. Reusing engine scratch for that workspace remains open.

## Verification conclusions and constraints

The ported tests cover the reference f64 matmul, inner products, batched and
multi-axis contractions, zero extents, conjugation, scaled combine modes,
padded and strided destinations, transposed/reversed inputs, all four supported
dtypes, validation errors before writes, symbolic inference and plan-cache use.
The paired 60 ns overhead harness is
`crates/tenferro-ops/examples/contraction_cpu_overhead_gate.rs`; the quiet-host
gate is measured by the benchmark lead, and the shared-host local measurement is
reported in the PR body.

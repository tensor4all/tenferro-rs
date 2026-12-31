# One-route stage 2 T5: structural, indexing and dynamic-extent operations

The contract is [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453)
(sections 13 and 14). This step ports the structural, indexing and
dynamic-extent core operations of the frozen inventory to `tenferro-ops`.

## Scope

The 28 old core names registered by this crate (all in
`docs/design/one-route-stage2/capabilities.json`):

- Structural/shape: `reshape`, `transpose`, `broadcast_in_dim`, `expand_dims`,
  `squeeze`, `moveaxis`, `slice`, `slice_axis`, `reverse`, `concatenate`,
  `stack`, `pad`, `extract_diag`, `embed_diag`, `tril`, `triu`.
- Indexing: `gather`, `scatter`, `dynamic_slice`, `dynamic_update_slice`,
  `index_select`, `take_axis`, `take_rows`, `take_cols`, `take_block`,
  `take_along_axis`.
- Dynamic extent: `dynamic_truncate`, `pad_to_match`.

With T4's 39 names the support inventory now has 67 rows, all generated from
`Op::support` and checked against the frozen capability inventory.

## Decisions

- **Kernels.** Host kernels call `strided-kernel` erased plans
  (`ErasedSlicePlan`, `ErasedReversePlan`, `ErasedPadPlan`,
  `ErasedConcatenatePlan`, `ErasedGatherPlan`, `ErasedScatterPlan`,
  `ErasedDynamicSlicePlan`, `ErasedDynamicUpdateSlicePlan`) and the shared
  `strided-basic` dense-update kernels for triangular masks and diagonal
  embedding, with the CPU `Exec` token from `CpuExt::with_exec`. Copy-like
  structural ops use `copy_into_uninit`/`map_into` and replay through the same
  token. Index tensors accept `I32`, `I64`, `F32` and `F64`; non-integer
  float indices must be finite and exactly representable as `i64`.
- **Semantics.** The old CPU path's rules are preserved: signed axes for
  transpose/moveaxis/expand_dims/squeeze/reverse/slice_axis/diagonal ops,
  clamped dynamic starts and gather indices, additive scatter, signed pad
  cropping with checked extent arithmetic, `extract_diag` axis ordering,
  `dynamic_truncate` rounding/clamping and scalar size dtypes (`F32`, `F64`,
  `I64`), `pad_to_match` to the reference axis extent, and `take_along_axis`
  lowering to a gather over index tuples. Operand conjugation is honored
  through the elementwise `Map` conjugate on the host path.
- **Dynamic output.** `DynamicTruncate::infer` publishes a `Deferred` output
  whose truncated axis is symbolic; the kernel allocates once when the scalar
  size is read, then slices into the fresh target. All other T5 outputs are
  `Exact`.
- **Destination modes.** All T5 ops use the default support policy: native for
  a host compact overwrite, staged for non-compact or combine destinations, and
  unsupported on devices. No aliases are declared.

## Tests

`crates/tenferro-ops/tests/structural.rs`, `tests/indexing.rs` and
`tests/dynamic.rs` port the old CPU path cases: reshape across strided layouts
and rank 0, signed transpose/moveaxis, broadcast scalar/unit axes, expand/squeeze
validation, slice strides and invalid configs, reverse, concatenate/stack,
signed pad cropping and interior padding, diagonals and triangular masks
(including batched, zero-sized, extreme offsets and bool), gather/scatter
index dtypes and clamping, additive scatter overlap, dynamic slice/update
clamping, axis selection helpers, take_along_axis NumPy cases, dynamic
truncation clamps/rounding/dtypes and pad_to_match, plus all built-in dtypes,
non-compact/combine destinations, conjugated operands and symbolic inference.

The 60 ns one-output and 200 ns three-output overhead gates are the bench
lead's evo2 run; no local T5 overhead-gate measurement was taken on this shared
host.

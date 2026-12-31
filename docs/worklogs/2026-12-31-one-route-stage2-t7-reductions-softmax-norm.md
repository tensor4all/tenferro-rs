# One-route stage 2 T7: reductions, softmax and norm rows

The contract is [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453)
(sections 13 and 14). This step ports the reduction, softmax and row
normalization names of the frozen core inventory to the validated route in
`tenferro-ops`.

## Decisions

- **Scope.** The frozen core inventory lists 17 names for this step: the 11
  reduction names (`reduce_sum`, `reduce_max`, `reduce_min`, `reduce_prod`,
  `reduce_sum_squares`, `reduce_mean`, and the five `reduce_*_keepdims`
  names), the four softmax names (`softmax`, `log_softmax`, `masked_softmax`,
  `masked_log_softmax`) and the two norm rows (`layer_norm`, `rms_norm`).
  `argmax`/`argmin` are not in `capabilities.json` or the old core CPU path and
  are not added here.
- **Operations.** `Reduce` carries a `ReduceKind`, an explicit axis list and a
  `keepdims` flag; `Softmax` carries `axis`, `log` and `masked`; `Norm` carries
  `center`, `axis`, `eps` and whether weight and bias operands are present.
  Each family exposes `named` for the old core-op names, and all names are
  registered in `support::registered_names`.
- **Reductions.** Axis reductions run `strided-basic`'s `ErasedReducePlan` with
  the old CPU semantics: integer sum/product wrap, `max`/`min` propagate NaN
  and reject a zero-length reduced axis, `sum_squares` is real-float only,
  `mean` divides the sum by the reduced element count (NaN for an empty
  domain), and an empty axis list is the identity (elementwise square for
  `sum_squares`). Input conjugation is honored.
- **Softmax and norms.** The kernels are the pinned `strided-nn::row` entries
  (`softmax_row_forward`, `norm_row_forward`), including their log, masked and
  broadcast-mask policies. Non-compact inputs, masks and affine parameters are
  gathered into the engine's reusable byte scratch, carved with an internal
  aligned arena; the same buffer holds the row-kernel scratch. A warm compact
  call can still allocate shape metadata.
- **Support table.** The support inventory is generated from `Op::support` for
  every registered name; the crate test checks the names against the frozen
  `docs/design/one-route-stage2/capabilities.json` (39 T4 names plus 17 T7
  names) and checks host compact = `Native`, host staged/combine =
  `WithTemporary`, device = `Unsupported`.
- **Dependency pin.** The root manifest keeps the branch-only strided patch to
  commit `05e1942ea5cf83d552a81499f5bfec75841e7a39` (remove when the strided
  release with #655 is published; never into main). `tenferro-ops` adds
  `strided-nn` from that same source.

## Tests and gate

`crates/tenferro-ops/tests/reduce.rs`, `softmax.rs` and `norm.rs` port the old
CPU path coverage with small fixed inputs: all reduction kinds and dtypes,
axes, keepdims, empty folds, NaN propagation, integer wrapping, conjugation,
strided inputs, staged/combine destinations and symbolic inference; the exact
softmax small cases, every axis with all variants and broadcast masks against
the old scalar oracle (same tolerances), non-contiguous inputs and masks, NaN
and validation errors; and layer/rms normalization over every axis and affine
combination against the old reference (same tolerances), f32, non-contiguous
inputs and parameters, long axes and empty axes.

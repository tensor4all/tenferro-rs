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

## Where the old tests went

New tests are in `crates/tenferro-ops/tests/reduce.rs`, `softmax.rs` and
`norm.rs` (and `inference.rs` where named). Old tests are in
`crates/tenferro-cpu/` unless another file or crate is named.

| Old test in `tenferro-cpu` | Counterpart |
| --- | --- |
| `basic_ops.rs::test_reduce_sum`, `test_reduce_sum_squares_f32_and_f64`, `test_reduce_prod`, `test_reduce_prod_matches_a_sequential_product_within_range`, `test_reduce_prod_matches_sequential_across_routes`, `test_reduce_max_and_min`, `test_integer_reduce_sum_prod_wrap_on_overflow`, `test_integer_reduce_read_views_wrap_on_overflow`, `test_backend_reduce_prod_max_and_min_delegate_to_cpu_reduction_impls` | `reductions_cover_axes_dtypes_and_keepdims`, `reductions_propagate_nan_honor_conjugation_and_read_strided_views` |
| `elementwise_reduction_helpers.rs::reduce_sum_accepts_transposed_host_view_input`, `reduce_read_views_cover_dtype_and_validation_branches`, `reduce_read_empty_axes_materializes_views_for_all_dtypes`, `reduce_read_tensors_cover_host_dtype_dispatch`, `test_reduction_helpers_cover_complex_and_error_paths`, `empty_reduction_axes_are_noop_before_dtype_dispatch`, `basic_ops.rs::unsupported_reduction_dtype_messages_prescribe_known_recovery` | `reductions_cover_axes_dtypes_and_keepdims`, `reductions_propagate_nan_honor_conjugation_and_read_strided_views`, `reduction_zero_axes_identities_and_empty_folds`, `empty_complex_mean_and_scalar_reduction`, `reduction_destinations_stage_combine_and_refuse_bad_shapes` |
| `elementwise_reduction_helpers.rs::reduce_max_and_min_propagate_nan_instead_of_leaking_sentinel`, `reduce_sum_and_prod_over_zero_length_axis_return_the_empty_fold_identity`, `reduce_zero_length_axis_fills_every_kept_position_with_the_identity`, `reduce_zero_length_axis_identity_covers_integer_and_complex_dtypes`, `reduce_sum_squares_over_zero_length_axis_is_zero`, `reduce_zero_length_axis_through_a_view_matches_the_owned_route`, `reduce_max_and_min_still_reject_zero_length_axis` | `reductions_propagate_nan_honor_conjugation_and_read_strided_views`, `reduction_zero_axes_identities_and_empty_folds`, `empty_complex_mean_and_scalar_reduction`, `extrema_inference_requires_a_nonempty_reduced_axis` |
| `reduction/tests/mod.rs::reduce_max_and_min_cover_every_preset_scalar`, `reduce_sum_and_prod_cover_every_preset_scalar`, `reduce_sum_read_covers_every_preset_view`, `reduction_read_tables_cover_views_and_sum_squares_refusals` | `reductions_cover_axes_dtypes_and_keepdims`, `reductions_propagate_nan_honor_conjugation_and_read_strided_views`, `reduction_destinations_stage_combine_and_refuse_bad_shapes` |
| `reduction/tests/mod.rs::reduce_sum_replays_cached_plan_per_layout` | `reductions_cover_axes_dtypes_and_keepdims` covers the values; the old per-layout plan-cache assertion is an old CPU implementation check |
| `elementwise_reduction_helpers.rs::reduce_abs_sum_read_fuses_abs_for_owned_views_complex_and_empty_axes`, `reduction/tests/mod.rs::abs_sum_normalizes_singleton_strides_and_short_circuits_empty_reduced_axes`, `tenferro-tensor` `src/tests/backend_default_read_tests.rs::reduce_abs_sum_default_requires_an_explicit_backend_override` | Not ported: `reduce_abs_sum` is not one of the frozen 86 core names; the old internal helper stays with the old crate |
| `backend_misc.rs::softmax_row_read_matches_a_scalar_oracle`, `softmax_row_read_preserves_masked_and_nan_semantics`, `softmax_row_read_declines_other_dtypes` | `softmax_exact_small_inputs_and_variants`, `softmax_any_axis_all_variants_and_broadcast_masks_match_oracle`, `softmax_empty_axis_and_validation` |
| `softmax/tests.rs::softmax_covers_the_f32_and_f64_paths`, `softmax_row_exact_small_inputs_forward_and_backward`, `softmax_row_any_axis_all_variants_and_broadcast_masks_match_oracle`, `softmax_row_handles_non_contiguous_inputs_and_masks`, `softmax_row_long_row_policy_is_accurate_and_thread_count_invariant`, `softmax_row_short_f64_forward_is_accurate_and_thread_count_invariant`, `softmax_row_masked_f64_nan_rows_keep_masked_entries_and_other_rows`, `softmax_row_masked_f64_nan_row_restores_j0_and_other_masked_entries`, `softmax_row_masked_outputs_stay_exact_when_a_retained_value_is_nonfinite`, `softmax_row_long_tiled_f32_preserves_small_terms`, `softmax_row_empty_axes_and_validation_errors` | `softmax_exact_small_inputs_and_variants`, `softmax_any_axis_all_variants_and_broadcast_masks_match_oracle`, `softmax_reads_non_contiguous_inputs_and_masks`, `softmax_empty_axis_and_validation`, `symbolic_mask_broadcast_records_equality` in `tests/softmax.rs`, `symbolic_inference_matches_concrete_inference_for_row_and_reduction_ops` in `tests/inference.rs`; the old forward-only parts map here, the backward/VJP parts are stage 3 |
| `softmax/tests.rs::a_pooled_engine_matches_the_serial_result_on_a_ragged_tensor`, `a_nan_column_stays_nan_and_leaves_the_others_alone`, `softmax_row_short_row_forward_propagates_error_and_uses_uninit_pool_scratch` | `softmax_any_axis_all_variants_and_broadcast_masks_match_oracle`, `softmax_empty_axis_and_validation`, `softmax_stages_and_combines_without_writing_on_error`; the old pool-scratch assertion is not repeated |
| `softmax/tests.rs::softmax_row_tiled_f32_vjp_widens_cancelling_sums`, `softmax_row_log_vjp_f32_narrows_only_after_subtraction`, `softmax_row_vjp_preserves_provider_error_and_recycles_buffers`, `softmax_row_contiguous_short_f32_vjp_widens_cancelling_sums`, `softmax_row_contiguous_long_f32_vjp_widens_cancelling_sums` | Not ported in stage 2: VJP derivatives are stage 3 |
| `tests/softmax_pool_ownership.rs::fast_paths_never_enter_the_global_rayon_pool`, `fast_paths_stay_within_the_engine_budget`, `serial_and_pooled_engines_agree` | `softmax_stages_and_combines_without_writing_on_error` covers the serial staged/combine behavior; the old global-Rayon-pool ownership assertions belong to the old CPU session and are not repeated |
| `tests/integration/capability_conformance.rs::softmax_and_softmax_vjp_cases_produce_true_values` | Forward part: `softmax_exact_small_inputs_and_variants`, `softmax_any_axis_all_variants_and_broadcast_masks_match_oracle`; the VJP part is stage 3 |
| `norm_row/tests.rs::norm_row_forward_matches_the_reference_on_every_axis_and_affine_combination`, `norm_row_forward_f32_matches_the_f64_reference`, `norm_row_reads_non_contiguous_views`, `norm_row_long_axes_match_the_reference_forward_and_backward`, `norm_row_is_bitwise_invariant_across_thread_counts`, `norm_row_output_does_not_depend_on_emitting_statistics`, `norm_row_declines_what_the_composite_must_reject_and_handles_empty_axes` | `norm_forward_matches_reference_on_every_axis_and_affine_combination`, `norm_f32_matches_f64_reference`, `norm_reads_non_contiguous_views_and_affine_parameters`, `norm_long_axes_and_empty_axes`, `norm_stages_and_combines_without_writing_on_error`; the backward parts are stage 3 |
| `norm_row/tests.rs::norm_row_vjp_rejects_same_count_wrong_statistic_shape`, `norm_row_vjps_match_central_differences` | Not ported in stage 2: VJP derivatives are stage 3 |
| `tests/integration/capability_conformance.rs::norm_row_cases_produce_true_values` | `norm_forward_matches_reference_on_every_axis_and_affine_combination`, `norm_f32_matches_f64_reference` |
| `tests/integration/runtime_error_tests.rs::cpu_reductions_use_common_empty_axes_validation_helpers`, `integer_reductions_record_the_delegated_wrapping_contract` | Not ported: source-text contracts of the old CPU implementation; the behavior is covered by `reduction_zero_axes_identities_and_empty_folds` and `reductions_propagate_nan_honor_conjugation_and_read_strided_views` |
| `tenferro-tensor` `src/tests/backend_default_read_tests.rs::reduce_sum_squares_default_requires_an_explicit_backend_override` | Not ported: the old `Backend` trait default does not exist on the one route |

Not ported in stage 2:

- Softmax and norm derivatives (the VJP tests listed above): stage 3.
- The old traced/symbolic reduction surfaces and `symbolic` masks in the old
  runtime: the one-route symbolic inference tests
  `reduction_symbolic_inference_keeps_extents_and_keepdims` and
  `symbolic_mask_broadcast_records_equality` cover the stage-2 shape rules;
  traces themselves are stage 4. (The old `traced_norm_*` tests are
  `tenferro-linalg` vector/matrix norm tests, mapped in the
  [T11 table](2027-01-01-one-route-stage2-derived-linalg.md#where-the-old-tests-went).)
- The old softmax/norm pool-ownership and thread-count tests listed above:
  the old CPU session and global Rayon pool are not part of the one-route ops
  crate; the engine thread budget belongs to the core.
- CUDA: stage 5.

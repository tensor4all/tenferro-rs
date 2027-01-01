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

## Where the old tests went

New tests are in `crates/tenferro-ops/tests/structural.rs`, `indexing.rs` and
`dynamic.rs` (and `inference.rs` where named). Old tests are in
`crates/tenferro-cpu/` unless another file or crate is named.

| Old test in `tenferro-cpu` | Counterpart |
| --- | --- |
| `basic_ops.rs::test_reshape`, `reshape_read_owned_input_above_parallel_threshold_preserves_order`, `reshape_read_owned_input_below_threshold_keeps_serial_copy`, `reshape_tensor_pool.rs::reshape_tensor_is_exact_for_every_preset_dtype_above_the_threshold`, `reshape_tensor_recycles_a_pool_buffer_only_on_the_parallel_branch`, `reshape_read_reads_a_non_contiguous_view_in_logical_order`, `a_small_compact_reshape_on_a_multi_thread_engine_does_not_activate_the_team`, `backend_misc.rs::cpu_structural_read_reshape_explicit_stride_exact_output` | `reshape_handles_layouts_scalars_and_errors`, `structural_ops_cover_all_dtypes_views_and_destinations`. The old parallel-threshold and pool-branch assertions are not repeated; threading and pooling belong to the core |
| `basic_ops.rs::test_slice`, `test_reverse_axis_zero`, `test_reverse_accepts_i64_data_tensor`, `test_reverse_axis_out_of_bounds_returns_error`, `test_invalid_slice_config_returns_error`, `indexing.rs::test_slice_concatenate_and_reverse_edge_cases`, `cpu_indexing_coverage_tests.rs::cpu_slice_limit_over_dimension_is_invalid_configuration`, `runtime_error_tests.rs::slice_returns_error_instead_of_panicking` | `slice_slice_axis_and_reverse_match_the_old_cpu_cases`, `structural_ops_cover_all_dtypes_views_and_destinations` |
| `indexing.rs::test_gather_1d_indices`, `test_gather_accepts_i64_indices`, `test_gather_with_implicit_index_vector_dim`, `basic_ops.rs::test_gather_rejects_fractional_float_indices`, `test_gather_rejects_complex_indices`, `test_large_float_index_outside_exact_integer_range_returns_error`, `test_gather_rejects_malformed_offset_dims`, `indexing.rs::test_bool_index_error_lists_supported_index_dtypes`, `test_backend_gather_scatter_dynamic_slice_dispatch` | `gather_supports_index_dtypes_implicit_vector_and_clamping`, `scatter_and_dynamic_update_cover_float_indices_and_windows`, `indexing_ops_reject_invalid_configurations_and_shapes`, `indexing_ops_cover_all_value_dtypes_and_conjugation` |
| `indexing.rs::test_scatter_accepts_i64_indices`, `test_scatter_bool_error_lists_supported_data_dtypes`, `test_scatter_to_diagonal`, `test_scatter_clamps_negative_and_out_of_bounds_windows`, `basic_ops.rs::test_scatter_rejects_update_window_dim_out_of_bounds`, `test_scatter_rejects_too_many_update_window_dims`, `runtime_error_tests.rs::scatter_negative_start_indices_clamp_like_dynamic_slice` | `scatter_is_additive_clamps_and_rejects_bool`, `scatter_and_dynamic_update_cover_float_indices_and_windows`, `indexing_ops_reject_invalid_configurations_and_shapes` |
| `indexing.rs::test_dynamic_slice_clamps_starts`, `test_dynamic_slice_accepts_i64_starts`, `basic_ops.rs::test_dynamic_slice_rejects_oversized_window`, `indexing.rs::test_dynamic_update_slice_clamps_starts`, `dot_structural_analytic.rs::dynamic_update_slice_read_matches_the_owned_dispatch`, `dynamic_update_slice_read_clamps_on_a_huge_empty_axis` | `dynamic_slice_and_update_clamp_starts_and_accept_index_dtypes`, `scatter_and_dynamic_update_cover_float_indices_and_windows`, `indexing_ops_reject_invalid_configurations_and_shapes`, `zero_size_inputs_complete_empty_indexing_outputs` |
| `indexing.rs::test_pad_adds_zero_edges`, `test_pad_with_interior_spacing`, `basic_ops.rs::test_invalid_pad_config_returns_error`, `runtime_error_tests.rs::pad_returns_error_instead_of_panicking`, `cpu_indexing_coverage_tests.rs::cpu_pad_supports_signed_edge_cropping`, `cpu_pad_skips_extreme_signed_positions_without_overflow`, `cpu_pad_does_not_reject_signed_edges_before_checked_shape_validation` | `pad_supports_interior_signed_cropping_and_overflow_checks`, `structural_ops_cover_all_dtypes_views_and_destinations` |
| `basic_ops.rs::test_concatenate_axis_zero`, `tensor_stack_trailing_axis_packs_scalars_vectors_and_matrices`, `runtime_error_tests.rs::concatenate_returns_error_on_empty_inputs`, `concatenate_returns_error_on_dtype_mismatch`, `concatenate_returns_error_on_rank_mismatch`, `concatenate_returns_error_on_axis_out_of_bounds`, `concatenate_returns_error_on_shape_mismatch`, `concatenate_accepts_valid_inputs`, `indexing/tests.rs::typed_concatenate_rejects_empty_operands_without_panicking`, `typed_concatenate_accepts_nonempty_operands` | `concatenate_and_stack_pack_and_validate_inputs`, `structural_ops_cover_all_dtypes_views_and_destinations` |
| `dot_structural_analytic.rs::test_transpose`, `test_broadcast_in_dim`, `backend_misc.rs::cpu_structural_read_transpose_explicit_stride_exact_output`, `cpu_structural_read_broadcast_in_dim_explicit_stride_exact_output`, `cpu_structural_read_direct_helpers_preserve_view_placement`, `cpu_structural_read_direct_helpers_cover_all_dtypes`, `cpu_structural_read_direct_helpers_cover_zero_stride_empty_and_rank_zero`, `cpu_structural_read_direct_helpers_match_owned_validation_errors`, `cpu_structural_read_empty_pathological_layout_returns_typed_errors_without_panicking`, `cpu_structural_read_backend_and_exec_session_outputs_match`, `runtime_error_tests.rs::transpose_returns_error_instead_of_panicking`, `reshape_returns_error_instead_of_panicking` | `transpose_and_moveaxis_cover_signed_axes_and_errors`, `broadcast_in_dim_repeats_scalars_and_unit_axes`, `structural_ops_cover_all_dtypes_views_and_destinations`, `apply_reports_shape_dtype_and_arity_errors_before_writing` in `tests/inference.rs` |
| `dot_structural_analytic.rs::test_tril_3x3`, `test_triu_3x3`, `test_triangular_masks_rectangular_batched_nonzero_diagonal`, `test_tril_triu_zero_sized_batch_return_empty_tensor`, `test_tril_triu_extreme_offsets_do_not_overflow`, `test_triangular_masks_use_checked_index_arithmetic_contract`, `test_extract_diagonal`, `test_embed_diagonal` | `diagonals_triangles_and_bool_dtypes`, `structural_ops_cover_all_dtypes_views_and_destinations` |
| `basic_ops.rs::tensor_index_select_trailing_axis_returns_expected_values`, `tensor_index_select_rejects_invalid_axis_and_position`, `tenferro-ad` `tests/integration/eager_fixed_pivot_cross.rs::take_axis_rows_cols_and_block_select_static_indices`, `tenferro-ad` `tests/integration/nn_composites.rs::take_along_axis_rows_columns_and_batches_match_numpy`, `take_along_axis_validates_shapes_and_dtypes`, `tenferro-runtime` `src/api/tests/indexing_into.rs::take_along_axis_into_matches_allocating_for_batches_repeats_and_ranges` | `axis_selection_helpers_match_the_old_api`, `take_along_axis_matches_numpy_and_validates`, `indexing_ops_reject_invalid_configurations_and_shapes`, `zero_size_inputs_complete_empty_indexing_outputs` |
| `tenferro-runtime` `src/composite/array_api/tests.rs::expand_dims_places_new_axes_in_the_result`, `squeeze_removes_only_unit_axes`, `moveaxis_keeps_the_order_of_the_other_axes`, `tenferro-ad` `tests/integration/array_api.rs::shape_helpers_keep_column_major_values`, `invalid_axes_are_rejected_on_every_layer`, `rank_zero_inputs`, `empty_extents` | `expand_dims_and_squeeze_follow_the_array_api`, `transpose_and_moveaxis_cover_signed_axes_and_errors`, `reshape_handles_layouts_scalars_and_errors`, `slice_slice_axis_and_reverse_match_the_old_cpu_cases` |
| `tenferro-ad` `src/eager_exec/tests.rs::dynamic_truncate_rounds_non_integer_size`, `dynamic_truncate_clamps_negative_to_zero`, `dynamic_truncate_clamps_oversize`, `dynamic_truncate_rejects_nan_size`, `dynamic_truncate_accepts_i64_scalar_size`, `dynamic_truncate_rejects_non_scalar_size`, `dynamic_truncate_invalid_axis_returns_tensor_runtime_error`, `pad_to_match_noop_when_already_larger`, `pad_to_match_pads_with_zeros`, `pad_to_match_rejects_reference_axis_out_of_bounds_without_panicking`, `tenferro-runtime` `src/scalar_semantics/tests.rs::dynamic_truncate_size_clamps_supported_scalar_dtypes`, `dynamic_truncate_i64_routing_clamps_without_lossy_float_conversion`, `dynamic_truncate_size_rejects_non_scalar_or_wrong_dtype`, `dynamic_truncate_size_rejects_non_finite_scalars` | `dynamic_truncate_covers_axes_sizes_dtypes_and_clamps`, `pad_to_match_pads_axis_to_reference_extent`, `pad_to_match_aligns_negative_axis_with_operand_rank`, `dynamic_ops_preserve_errors_for_external_and_bad_arity`, `dynamic_truncate_writes_noncanonical_compact_destination` |
| `tenferro-ad` `tests/integration/dynamic_truncate.rs::dynamic_truncate_basic`, `dynamic_truncate_2d_axis1`, `dynamic_truncate_clamps_oversize`, `dynamic_truncate_accepts_i64_size`, `dynamic_truncate_preserves_data_dtype_and_size_dtype`, `dynamic_truncate_rejects_backend_size_binding_on_cpu`, `pad_to_match_basic`, `pad_to_match_no_op_when_same_size`, `pad_to_match_preserves_data_dtype_and_infers_output_shape`, `tenferro-ad` `tests/integration/shape_inference.rs::dynamic_truncate_extent_is_upper_bound_on_truncated_axis` | `dynamic_truncate_covers_axes_sizes_dtypes_and_clamps`, `pad_to_match_pads_axis_to_reference_extent`, `dynamic_ops_preserve_errors_for_external_and_bad_arity`, `symbolic_inference_covers_structural_indexing_and_dynamic_ops` and `symbolic_inference_records_index_vector_and_dynamic_extent_guards` in `tests/inference.rs` |
| `cpu_indexing_coverage_tests.rs::cpu_indexing_dispatch_covers_supported_dtypes`, `static_erased_indexing_preserves_bool_values_and_empty_shapes`, `cpu_indexing_validation_covers_error_branches`, `indexing/tests.rs::float_index_validation_identifies_the_index_argument`, `dynamic_slice_validation_identifies_the_starts_argument` | `indexing_ops_cover_all_value_dtypes_and_conjugation`, `zero_size_inputs_complete_empty_indexing_outputs`, `indexing_ops_reject_invalid_configurations_and_shapes`, `scatter_and_dynamic_update_cover_float_indices_and_windows` |
| `dot_structural_analytic.rs::consolidated_read_ops_match_reference_across_view_layouts_without_staging`, `consolidated_read_ops_report_canonical_error_kind_and_base_op_label`, `read_entries_consume_views_without_staging`, `read_entries_follow_view_strides_and_offsets`, `backend_misc.rs::cpu_view_materialization_preserves_transposed_and_scattered_values`, `cpu_view_materialization_handles_negative_and_zero_strides`, `cpu_view_materialization_handles_empty_and_rank_zero_views`, `cpu_view_materialization_preserves_static_rank_and_placement`, `cpu_view_materialization_uses_pool_aware_strided_copy`, `cpu_view_materialization_rejects_backend_buffer_with_caller_operation_name` | The per-op view tests: `structural_ops_cover_all_dtypes_views_and_destinations`, `indexing_ops_cover_all_value_dtypes_and_conjugation`, `zero_size_inputs_complete_empty_indexing_outputs`, `collect_indices_handles_extreme_strides_without_overflow`; the old view-materialization helper and read-entry dispatch surface itself are not ported |
| `elementwise_reduction_helpers.rs::test_structural_helpers_cover_f32_success_and_error_paths`, `structural/tests/mod.rs::per_operation_views_read_a_root_preserving_slice` | `structural_ops_cover_all_dtypes_views_and_destinations`, `plan_ops_write_noncanonical_compact_destinations`; the old root-view helper is not ported |

Not ported in stage 2:

- Old CPU buffer-pool acquisition and pool-backed dispatch tests
  (`backend_misc.rs::test_structural_transpose_acquires_output_from_pool`,
  `test_slice_acquires_output_from_pool`,
  `test_pad_acquires_and_zeroes_output_from_pool`,
  `test_dynamic_update_slice_acquires_clone_from_pool`,
  `test_pool_backed_structural_public_paths_cover_dispatch_and_helpers`,
  `basic_ops.rs::tensor_index_select_reuses_reclaimed_cpu_buffer`,
  `tensor_stack_reuses_reclaimed_cpu_buffer`,
  `tenferro-ad` `eager_fixed_pivot_cross.rs::take_block_backward_accumulates_to_source`):
  the old CPU pool and AD eager surfaces are not part of T5; the pool belongs to
  the core and AD is stage 3.
- Old implementation-detail tests:
  `indexing/tests.rs::typed_concatenate_fills_inline_descriptors_and_spills_past_them`,
  `inline_strides_cover_zero_extent_and_spill_without_overflow`,
  `inline_strides_report_isize_overflow_as_typed_error`,
  `indexing.rs::indexed_plan_cache_reuses_public_gather_plan_and_obeys_controls`,
  `indexed_plan_cache_reuses_gather_plan_through_exec_session`,
  `indexed_plan_cache_limit_snapshots_remain_coherent_across_shared_handles`,
  `backend_capability_contracts.rs::indexing_hot_loops_do_not_recompute_multi_indices_from_flat_offsets`,
  `concatenate_hot_loop_does_not_linearly_scan_input_segments`,
  `indirect_indexed_writes_delegate_to_strided_plans`,
  `gather_delegates_bulk_traversal_to_strided_kernel_plan`,
  `structural_read_paths_dispatch_directly_to_typed_view_helpers`,
  `runtime_error_tests.rs::cpu_reshape_concatenate_scatter_use_checked_boundary_arithmetic_contract`,
  `cpu_diagonal_pooled_outputs_use_checked_shape_product`: the old inline
  descriptors, indexed plan cache and source-text contracts stay with the old
  implementation; the one route delegates traversal and plans to strided and the
  core.
- AD and symbolic/traced old tests:
  `tenferro-ad` `tests/integration/dynamic_truncate.rs::dynamic_truncate_vjp_correct`,
  `dynamic_truncate_jvp_correct`, `dynamic_truncate_hvp_correct`,
  `dynamic_truncate_hvp_finite_diff`, `pad_to_match_vjp_correct`,
  `pad_to_match_jvp_correct`, `pad_to_match_hvp_correct`,
  `array_api.rs::gradients_follow_the_composed_operations`,
  `squeeze_gradient_restores_the_removed_axis`,
  `traced_ops_accept_symbolic_shapes`,
  `traced_symbolic_shape_errors_are_reported_while_tracing`,
  `take_along_axis_gradient_scatters_back_to_the_operand`: stage 3 for
  derivatives and stage 4 for traced shapes. The old traced `shape_helpers...`
  and symbolic-shape tests are replaced by the symbolic inference tests in
  `tests/inference.rs`.
- CUDA: stage 5.

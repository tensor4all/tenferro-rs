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

## Where the old tests went

New tests are in `crates/tenferro-ops/tests/contraction.rs` and
`inference.rs` (where named). Old tests are in `crates/tenferro-cpu/` unless
another file or crate is named.

| Old test in `tenferro-cpu` | Counterpart |
| --- | --- |
| `dot_structural_analytic.rs::test_dot_general_matmul`, `test_dot_general_inner_product_returns_rank0_scalar`, `test_dot_general_zero_sized_matmul_returns_empty_matrix`, `test_dot_general_zero_contracting_dim_returns_zero_filled_output`, `test_dot_general_falls_back_for_unfusable_lhs_batch_layout`, `test_dot_general_falls_back_for_mixed_batch_orders` | `matmul_f64_matches_the_reference_product`, `dot_general_covers_inner_product_batch_and_zero_extents`, `contraction_reads_transposed_and_reversed_inputs` |
| `dot_structural_analytic.rs::test_dot_general_with_conj_matches_materialized_complex_matmul`, `test_dot_general_read_into_accum_updates_existing_output`, `test_dot_general_read_into_accum_applies_complex_conj_and_scalars`, `test_dot_general_read_into_accum_covers_supported_scalar_dtypes` | `contraction_honors_conjugation_and_scaled_combine_modes`, `contraction_destinations_cover_overwrite_accumulate_scaled_and_padding` |
| `dot_structural_analytic.rs::test_dot_general_read_into_writes_compact_and_strided_outputs`, `test_dot_general_read_accepts_tensor_and_view_inputs`, `test_dot_general_read_accepts_transposed_host_view_input`, `dot_read_hooks_do_not_stage_view_operands`, `canonical_fallback_honors_operand_offsets_and_output_strides` | `contraction_destinations_cover_overwrite_accumulate_scaled_and_padding`, `contraction_reads_transposed_and_reversed_inputs` |
| `dot_structural_analytic.rs::test_dot_general_read_into_rejects_output_shape_and_dtype_mismatch`, `test_dot_general_read_into_accum_cached_rejects_output_shape_mismatch`, `test_dot_general_read_into_accum_cached_rejects_accumulation_dtype_mismatch`, `test_dot_general_read_into_accum_rejects_scalar_dtype_mismatch` | `contraction_errors_are_refused_before_writing` |
| `dot_structural_analytic.rs::auto_batched_gemm_on_lanes_matches_reference_with_padded_batches`, `auto_allocated_batched_gemm_on_lanes_matches_reference` | `dot_general_covers_inner_product_batch_and_zero_extents` for the batched values and `contraction_destinations_cover_overwrite_accumulate_scaled_and_padding` for padded destinations; the old lane API is not ported |
| `tests/integration/dot_conj_destinations.rs::the_flag_pairs_give_four_different_products`, `cpu_combines_conjugation_with_every_destination_mode`, `rejected_requests_leave_the_destination_unchanged`, `a_cached_plan_keeps_neither_flags_nor_coefficients_nor_buffers`, `integer_operands_are_refused_before_the_destination_is_written` | `contraction_honors_conjugation_and_scaled_combine_modes`, `contraction_destinations_cover_overwrite_accumulate_scaled_and_padding`, `contraction_errors_are_refused_before_writing`, `contraction_plans_are_cached_per_engine` |
| `tests/integration/dot_conj_destinations.rs::a_legacy_provider_combines_them_through_the_trait_defaults` | Not ported: the old `Backend` trait default path does not exist on the one route |
| `dot_runtime/tests.rs::axis_groups_preserve_order_and_find_free_axes`, `axis_groups_match_existing_rank_validation_through_rank_seventy`, `axis_group_role_conflict_preserves_ordered_error_parity`, `axis_group_competing_errors_match_existing_precedence_through_rank_seventy`, `dot_general_validation_checks_extents_output_and_accumulation`, `layout_validation_checks_strides_and_reachable_ranges`, `dot_general_validation_accepts_checked_negative_stride_output` | `contraction_errors_are_refused_before_writing`, `contraction_reads_transposed_and_reversed_inputs` |
| `indexing.rs::test_backend_dot_general_f32_c32_and_dtype_mismatch`, `backend/tests.rs::cached_dot_dispatch_reports_dtype_mismatches`, `exec_session/tests.rs::integer_dot_is_rejected_without_mutating_output`, `backend_misc.rs::contraction_unsupported_dtype_message_lists_recovery`, `tests/integration/runtime_error_tests.rs::dot_general_rejects_out_of_bounds_contracting_dim` | `contraction_covers_supported_dtypes`, `contraction_errors_are_refused_before_writing` |
| `dot_structural_analytic.rs::consolidated_read_ops_match_reference_across_view_layouts_without_staging`, `consolidated_read_ops_report_canonical_error_kind_and_base_op_label`, `read_entries_consume_views_without_staging`, `read_entries_follow_view_strides_and_offsets` | `contraction_reads_transposed_and_reversed_inputs`, `contraction_destinations_cover_overwrite_accumulate_scaled_and_padding`, `contraction_errors_are_refused_before_writing`; the old read-entry dispatch surface is not ported |
| `tenferro-tensor` `src/tests/backend_default_read_tests.rs::contraction_scalar_helpers_cover_supported_and_rejected_dtypes`, `dot_general_read_into_dtype_error_reports_output_as_actual`, `dot_general_accum_default_fallback_updates_tensor_and_view_outputs`, `dot_general_accum_beta_zero_does_not_read_compact_output`, `dot_general_accum_keeps_strided_output_fallback`, `dot_general_accum_default_fallback_covers_supported_scalar_dtypes`, `dot_general_accum_default_fallback_rejects_scalar_dtype_mismatch` | `contraction_covers_supported_dtypes`, `contraction_destinations_cover_overwrite_accumulate_scaled_and_padding`, `contraction_errors_are_refused_before_writing`; the old trait-default surface is not ported |

Not ported in stage 2:

- Old prepared-dot and scratch-accounting tests:
  `tests/prepared_dot.rs::two_products_in_one_session_match_the_ordinary_path_bitwise`,
  `replay_on_other_buffers_of_the_same_layout_gives_the_same_results_with_no_plan_lookups`,
  `a_buffer_that_does_not_cover_its_layout_is_rejected_before_any_write`,
  `a_different_thread_budget_is_refused`,
  `tests/dot_into_allocations.rs::dot_into_requests_no_result_sized_temporary`: the
  old prepared-buffer API is not in the one route. The engine plan cache is
  covered by `contraction_plans_are_cached_per_engine`; reuse of engine scratch
  for packed contraction workspace is still open (closing work log row 15).
- Old CPU route-selection and kernel-specialisation tests:
  `src/contraction/tests.rs::a_shared_plan_survives_a_different_key_miss`,
  `a_different_scalar_type_replaces_the_slot_plan`,
  `a_failed_preparation_leaves_the_previous_entry_usable`,
  `serial_native_lifts_the_c64_bound_on_every_host_class`,
  `serial_c64_route_takes_faer_above_the_bound`,
  `shared_plan_cache_separates_budget_classes`, `serial_f64_keeps_the_faer_route`,
  `c64_2x2_and_3x3_take_the_fixed_size_kernel`,
  `c64_4x4_and_5x5_stay_on_the_general_route`,
  `f64_2x2_to_5x5_take_the_fixed_size_kernel`, `dot_route_is_cleared_on_read`,
  `c64_a_bt_a_conj_b_a_bh_take_the_fixed_size_kernel`,
  `non_square_batches_do_not_report_a_fixed_kernel`, and the route tests in
  `src/contraction/l1/tests.rs` (`envelope_work_happens_once_per_engine_and_shape_not_per_call`,
  `rank2_results_are_bitwise_those_of_the_general_path`,
  `clearing_or_rebounding_the_plan_cache_invalidates_every_engine_slot`,
  `plans_over_the_byte_limit_are_not_remembered_and_match_the_general_path`,
  `requests_the_table_does_not_specialise_run_the_general_path`,
  `direct_gemm_replay_is_bitwise_the_plan_replay`,
  `single_precision_direct_faer_matches_plan_bits`,
  `single_precision_hits_are_bitwise_the_general_path`,
  `small_kernel_hits_use_direct_replay_and_match_general_bitwise`,
  `pooled_engine_small_rank2_direct_replay_matches_general_and_respects_policy`,
  `pooled_engine_direct_l1_hit_mints_no_token`,
  `l1_direct_replay_is_bit_identical_for_n_2_to_13_f32_and_f64`): the old
  CPU plan-cache and fixed-size kernel routes stay with the old crate; the one
  route uses `cpueinsum`/`tcontract` plans under the engine `PlanCache`, whose
  caching is covered by `contraction_plans_are_cached_per_engine`.
- CUDA: stage 5.

# One-route stage 2 T4: elementwise, analytic and conversion operations

The contract is [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453)
(sections 13 and 14). This step ports the elementwise, analytic and scalar
operations of the frozen core inventory to the validated route.

## Decisions

- **Crate.** The new unpublished crate is `tenferro-ops` (lib
  `tenferro_route_ops`; the legacy `tenferro-internal-ops` still owns the
  `tenferro_ops` lib name until stage 7 deletes it), matching the crate table in
  section 12 and `scripts/one-route-ci-packages.py`. It depends on
  `tenferro-core`, `tenferro-cpu`, `strided-kernel`,
  `strided-basic`, `strided-view`, `num-complex`, `num-traits`, `libm` and
  `elem-simd-math`.
- **`Map` without fusion.** All elementwise and analytic operations are one
  `Map` operation with a single primitive node. Stage 2 evaluates one node;
  stage 4 replaces the payload with the shared expression graph and adds
  fusion. Every old core name is registered through `Map::named` (37 names,
  with `select` an alias of `where_select`), and `Convert`/`Cast` are separate
  operations: 39 names in total, all present in the frozen
  `docs/design/one-route-stage2/capabilities.json`.
- **Kernels.** Host kernels call `strided-kernel` traversal with the CPU
  `Exec` token from `CpuExt::with_exec`; analytic and activation unary
  operations try the `elem-simd-math` slice kernels on `f32`/`f64` and fall
  back to the scalar definitions. Integer arithmetic wraps, `maximum`/`minimum`
  propagate NaN, complex division uses the robust strided-basic helper, and
  integer division/remainder check a zero divisor before writing.
- **Conversions.** `Convert` follows the promotion lattice; `Cast` covers every
  built-in dtype pair. Both call `strided_kernel::erased_cast_into_uninit`, so
  the checked semantics are the shared table: float/complex to integer refuses
  non-finite and out-of-range values before writing, `i64 -> i32` wraps,
  complex -> real drops the imaginary part, and `f64 -> f32` may overflow to
  infinity.
- **Dependency pin.** The checked cast table merged in
  tensor4all/strided-rs#655 is not in a crates.io release yet (0.19.6 predates
  it). The root manifest patches the registry strided crates to the merged
  commit `05e1942ea5cf83d552a81499f5bfec75841e7a39` so the whole workspace
  resolves one source; the block is removed when the release containing #655
  is published. No strided-rs repository file was changed here.
- **Support table.** `tenferro_route_ops::support::support_table()` is generated from
  `Op::support` for every registered name. The crate test compares its names
  with the frozen core inventory and checks host compact = `Native`, host
  staged/combine = `WithTemporary`, device = `Unsupported`.
- **Destination modes.** The ops are native only for a host compact overwrite;
  non-compact or combine destinations are staged by the entry and committed by
  the core combine kernel. The ops declare no aliases.

## Tests and gate

`crates/tenferro-ops/tests/` ports the old CPU path coverage for elementwise
arithmetic, integer wrapping, NaN policy, complex abs/conj/sign, broadcasting
and rank-0 real-to-complex promotion, scale/fill, compare/clamp/select,
strided inputs and combine destinations; analytic and activation definitions in
both float and complex dtypes, pow/xlogy, conjugation; the 7x7 cast matrix,
checked cast refusals and view layouts, the promotion lattice, and conversion
destinations; plus the support inventory and symbolic inference.

The paired 60 ns overhead harness is
`crates/tenferro-ops/examples/ops_cpu_overhead_gate.rs` (unary `neg` on f64, fresh
outputs, 30 paired blocks, A/A validity rule, gate at n = 4). It was run on
the development host (evo, Ryzen AI 9 HX 470, pinned to CPU 0, release build,
baseline target features) while other worker builds were running on the same
host; the A/A control was valid and the route allocated nothing warm, but the
host load made the paired difference much larger than the recorded quiet-host
values. The measurement and its condition are reported in the PR body.

## Where the old tests went

New tests are in `crates/tenferro-ops/tests/` (the file is named where it is not
`elementwise.rs`, `analytic.rs` or `conversion.rs`). Old tests are in
`crates/tenferro-cpu/` unless another file or crate is named.

| Old test in `tenferro-cpu` | Counterpart |
| --- | --- |
| `test_add_mul`, `test_add_mul_i64`, `test_cpu_backend_dispatches_tensor_backend_ops`, `test_backend_mul_neg_conj_dispatch` | `basic_binary_arithmetic_covers_layouts_and_dtypes`, `binary_and_compare_cover_remaining_dtypes_and_directions` |
| `test_integer_add_mul_wrap_on_overflow`, `test_integer_add_mul_read_views_wrap_on_overflow`, `test_integer_unary_ops_use_wrapping_semantics`, `test_integer_unary_read_views_use_wrapping_semantics` | `integer_arithmetic_wraps_and_unary_wraps`, `strided_inputs_match_compact_inputs` |
| `test_integer_maximum_minimum_and_reductions`, `test_integer_maximum_minimum_and_reduction_read_views` | `binary_and_compare_cover_remaining_dtypes_and_directions` (integer `Maximum`/`Minimum`); the reduction part is in `reductions_cover_axes_dtypes_and_keepdims` ([T7](2026-12-31-one-route-stage2-t7-reductions-softmax-norm.md)) |
| `test_integer_div_rem_pow_contract`, `test_integer_div_rem_pow_read_views_contract`, `test_integer_div_rem_pow_domain_errors_are_structured`, `test_pow_accepts_rank_zero_operands`, `test_pow_rank_zero_read_views_and_domain_contracts` | `integer_division_and_remainder_by_zero_are_refused`, `pow_and_xlogy_match_definitions_and_refuse_negative_integer_exponents`, `binary_and_compare_cover_remaining_dtypes_and_directions`, `analytic_ops_read_strided_inputs_and_honor_operand_conjugation` |
| `float_div_rem_preserve_ieee_special_values`, `test_float_rem_matches_rust_remainder_sign` | `binary_and_compare_cover_remaining_dtypes_and_directions` covers the division and remainder values; the explicit IEEE special-value table is not repeated |
| `test_add_mul_rank0_broadcast`, `test_mul_rank0_real_scalar_broadcasts_over_complex_tensor`, `test_mul_rank0_complex_scalar_broadcasts_over_complex_tensor`, `test_rank0_typed_tensor_behaves_like_scalar` | `broadcasting_covers_general_and_scalar_shapes`, `rank_zero_real_scalar_promotes_against_complex_tensor`, `broadcasting_above_eight_dimensions_uses_the_vector_path` |
| `elementwise_add_accepts_transposed_host_view_input`, `elementwise_add_read_promotes_rank0_f64_view_with_c64_tensor`, `elementwise_add_read_promotes_c32_tensor_with_rank0_f32_view`, `test_direct_elementwise_helpers_cover_f32_c32_and_error_paths`, `test_direct_elementwise_helpers_cover_f64_c64_dispatch_and_mismatch_paths` | `strided_inputs_match_compact_inputs`, `rank_zero_real_scalar_promotes_against_complex_tensor`, `binary_and_compare_cover_remaining_dtypes_and_directions`, `unsupported_dtypes_and_arities_are_refused` |
| `equal_bool_add_and_mul_report_unsupported_dtype_not_mismatch`, `unsupported_elementwise_dtype_messages_list_operation_sets`, `read_entries_name_the_unsupported_dtype` | `unsupported_dtypes_and_arities_are_refused` |
| `maximum_and_minimum_propagate_nan_independent_of_argument_order` | `maximum_and_minimum_propagate_nan_independently_of_order` |
| `test_neg_and_conj`, `test_tier2_elementwise_ops_real`, `test_tier2_elementwise_ops_complex` | `unary_ops_cover_every_supported_dtype`, `complex_abs_conj_and_sign_are_exact`, `compare_clamp_and_select_match_their_scalar_definitions`, `binary_and_compare_cover_remaining_dtypes_and_directions`, `unsupported_dtypes_and_arities_are_refused` |
| `test_cpu_backend_analytic_ops_real`, `test_cpu_backend_analytic_ops_complex`, `test_cpu_backend_analytic_complex_expm1_log1p_small_arguments` | `real_unary_analytic_ops_match_scalar_definitions`, `complex_analytic_ops_match_scalar_definitions` |
| `test_cpu_backend_analytic_ops_real` (activation part), `activation/tests.rs::every_op_matches_the_scalar_definition_in_both_dtypes`, `strided_input_is_materialized_once_and_integers_are_refused` | `activations_match_scalar_definitions_in_both_dtypes`, `analytic_ops_read_strided_inputs_and_honor_operand_conjugation`, `analytic_unary_refuses_integer_and_unlisted_dtypes` |
| `erf.rs::erf_f64_matches_high_precision_reference_within_one_ulp`, `erf_f32_matches_high_precision_reference_within_one_ulp`, `erfc_xlogy.rs::erfc_f64_fixed_values_and_symmetry`, `erfc_f32_fixed_values_and_symmetry`, `xlogy_f64_and_f32_fixed_values_and_specials` | `real_unary_analytic_ops_match_scalar_definitions`, `real_analytic_scalar_fallback_matches_definitions_on_strided_inputs`, `pow_and_xlogy_match_definitions_and_refuse_negative_integer_exponents` |
| `erf_session_path_reads_strided_views_and_rejects_non_real_dtypes`, `erfc_session_path_reads_strided_views_and_rejects_non_real_dtypes`, `xlogy_strided_fallback_scalar_broadcast_and_dtype_errors` | `analytic_ops_read_strided_inputs_and_honor_operand_conjugation`, `analytic_unary_refuses_integer_and_unlisted_dtypes`, `pow_and_xlogy_match_definitions_and_refuse_negative_integer_exponents` |
| `erf_special_values_follow_ieee_limits`, `erfc_special_values_follow_ieee_limits` | Not repeated: the old special-value tables for `erf`/`erfc` have no direct T4 counterpart; the kernels use the scalar/libm definitions |
| `simd_math_bounds.rs::cpu_operator_log1p_expm1_match_the_mpfr_table`, `cpu_operator_strided_scalar_path_matches_the_mpfr_table`, `simd_math/tests.rs::f64_kernels_match_the_scalar_definition_over_a_compact_buffer`, `f32_kernels_match_the_scalar_definition_over_a_compact_buffer`, `xlogy_simd_matches_scalar_and_declines_invalid_inputs`, `f64_log1p_matches_the_mpfr_boundary_table_on_the_simd_path`, `f32_log1p_matches_the_mpfr_boundary_table_on_the_simd_path`, `f64_expm1_matches_the_mpfr_boundary_table_on_the_simd_path`, `f32_expm1_matches_the_mpfr_boundary_table_on_the_simd_path` | `real_unary_analytic_ops_match_scalar_definitions`, `complex_analytic_ops_match_scalar_definitions`, `real_analytic_scalar_fallback_matches_definitions_on_strided_inputs`, `pow_and_xlogy_match_definitions_and_refuse_negative_integer_exponents` |
| `cast_matrix_coverage_tests.rs::cast_matrix_covers_every_preset_pair`, `cast_read_matches_cast_on_every_view_layout_without_staging`, `cast_read_refuses_the_values_cast_refuses`, `a_nan_outside_the_view_does_not_refuse_the_cast`, `cast_read_of_a_view_is_fresh_compact_storage` | `cast_matrix_covers_every_preset_pair`, `cast_reads_strided_views_and_ignores_values_outside_the_view`, `checked_cast_semantics_match_the_shared_table`, `same_dtype_cast_is_fresh_compact_storage` |
| `cast_matrix_coverage_tests.rs::convert_read_refuses_a_lossy_pair_before_any_backend_work`, `convert_read_removes_the_staging_copy_of_a_view_operand`, `indexing.rs::test_convert_entry_widens_owned_and_offset_operands`, `test_convert_entry_rejects_lossy_dtype_projection`, `test_backend_cast_supports_real_complex_and_precision_changes`, `test_backend_cast_rejects_nonfinite_or_out_of_range_float_to_int_values` | `convert_follows_the_promotion_lattice`, `cast_reads_strided_views_and_ignores_values_outside_the_view`, `checked_cast_semantics_match_the_shared_table` |
| `backend_misc.rs::test_elementwise_add_acquires_output_from_pool`, `test_cast_acquires_output_from_dtype_pool`, `test_pool_backed_elementwise_public_paths_cover_dtypes_and_scalars`, `test_pool_backed_analytic_public_paths_cover_supported_dtypes`, `session_read_delegates_cover_non_add_ops`, `activation_read_refuses_dtypes_other_than_real_floats` | Values: `basic_binary_arithmetic_covers_layouts_and_dtypes`, `unary_ops_cover_every_supported_dtype`, `compare_clamp_and_select_match_their_scalar_definitions`, the analytic tests and `analytic_unary_refuses_integer_and_unlisted_dtypes`. The old pool-acquisition assertions are not repeated (the one-route pool belongs to the core) |
| `backend/tests.rs::elementwise_into_fallback_returns_its_staged_result_to_the_pool`, `elementwise_into_fallback_covers_every_supported_op` | `destinations_overwrite_stage_and_combine_without_reading_beta_zero`, `conversion_destinations_overwrite_and_stage`; the old fallback pool assertion is not repeated |
| `static_replay.rs::static_analytic_replay_preserves_owned_and_reversed_values`, `static_pow_replay_preserves_wrapping_and_domain_checks` | `analytic_ops_read_strided_inputs_and_honor_operand_conjugation`, `real_analytic_scalar_fallback_matches_definitions_on_strided_inputs`, `pow_and_xlogy_match_definitions_and_refuse_negative_integer_exponents` |
| `runtime_error_tests.rs::add_rejects_shape_mismatch`, `pow_returns_error_on_shape_mismatch_instead_of_panicking` | `apply_reports_shape_dtype_and_arity_errors_before_writing` in `tests/inference.rs`, `pow_and_xlogy_match_definitions_and_refuse_negative_integer_exponents` |
| `dot_structural_analytic.rs::consolidated_read_ops_match_reference_across_view_layouts_without_staging`, `consolidated_read_ops_report_canonical_error_kind_and_base_op_label`, `read_entries_consume_views_without_staging`, `read_entries_follow_view_strides_and_offsets` | The per-op strided tests: `strided_inputs_match_compact_inputs`, `analytic_ops_read_strided_inputs_and_honor_operand_conjugation`, `structural_ops_cover_all_dtypes_views_and_destinations` (T5), `reductions_propagate_nan_honor_conjugation_and_read_strided_views` (T7), `contraction_reads_transposed_and_reversed_inputs` (T6); the old read-entry dispatch surface itself is not ported |
| `tenferro-ad` `tests/integration/array_api.rs`: `zeros_like_and_ones_like_cover_all_builtin_dtypes`, `zeros_like_and_ones_like_handle_rank_zero_and_empty_extents`, `zeros_like_and_ones_like_reject_external_scalars_and_foreign_runtime`, `zeros_like_and_ones_like_are_non_differentiable_constants` | `scale_and_fill_cover_dtypes_and_errors`, `scale_and_fill_cover_all_dtypes_and_validation_edges`; the non-differentiable constant part is stage 3 (AD) |

Not ported in stage 2:

- Fusion: `test_cpu_elementwise_fusion_executes_add_mul_plan`,
  `test_cpu_elementwise_fusion_executes_broadcast_chain_plan`,
  `test_cpu_elementwise_fusion_broadcasts_mapped_unit_axes`,
  `test_broadcast_multiply_fusion_computes_outer_product_without_materialized_inputs`,
  `ordinary_cpu_retains_supported_fusion_hook`: stage 4 replaces the single-node
  `Map` with the shared expression graph and adds fusion.
- Traced conversion: `cast_matrix_coverage_tests.rs::a_traced_convert_of_a_program_input_view_stages_nothing`:
  stage 4.
- The old SIMD adapter and internal reproducer tests
  (`simd_math_bounds.rs::simd_adapter_accepts_supported_inputs_when_enabled_and_declines_when_disabled`,
  `comparator_rejects_zero_for_a_tiny_nonzero_reference`,
  `f64_log1p_min_subnormal_cpu_operator_provider_reproducer`,
  `f32_log1p_min_subnormal_cpu_operator_provider_reproducer`,
  `simd_math/tests.rs::apply_declines_unsupported_kernels_and_length_mismatches`,
  `f64_log1p_min_subnormal_simd_provider_reproducer`,
  `f32_log1p_min_subnormal_simd_provider_reproducer`): the old CPU SIMD adapter
  and its provider contract do not exist on the one route; the values are covered
  by the analytic tests above.
- The old `tenferro-tensor` backend-default tests
  (`backend_default_read_tests.rs::elementwise_into_defaults_overwrite_outputs_and_validate_output`,
  `elementwise_into_accepts_independent_backend_destinations`,
  `elementwise_into_updates_caller_view_storage_after_handoff`,
  `consolidated_read_hooks_receive_views_without_staging`): the old `Backend`
  trait defaults are not part of the one route; destination behavior is in
  `destinations_overwrite_stage_and_combine_without_reading_beta_zero` and
  `conversion_destinations_overwrite_and_stage`.
- `reduced_dtype_features.rs::compiled_out_dtypes_are_unsupported_and_the_kept_dtype_still_runs`:
  the old `dtype-*` compiled-out kernel feature gates do not exist in
  `tenferro-ops`; the test stays with the old crate.

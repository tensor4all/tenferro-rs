# One route, stage 2: det, inv, pinv, lstsq, norm, outer (T11)

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453), sections 13 and 14. The design is in [one-route.md](../design/one-route.md#factorisations-and-solves-on-the-host); the ops before these are in the [T9](2026-12-31-one-route-stage2-linalg.md) and [T10](2027-01-01-one-route-stage2-householder.md) work logs.

## Decisions

- `tlinalg` at `3c516ca` has none of the six ops. They use its packed LU, solve, SVD, singular values, compact Householder QR, reflectors and triangular solve. The closing product of `Pinv` is a `cpueinsum` plan in the plan cache of the engine, `Outer` is `batched_outer_product_into_uninit` of strided, and `Norm` its `reduce` and `reduce_axis_into`.
- One call makes all steps of an op in one kernel, with the scratch of the engine. Nested calls of the entry were rejected: each would allocate an output and check its operands again.
- `Lstsq` applies the reflectors to `b` instead of forming `q`, so `q^H b` needs no product.
- An attempt can now make several calls of the provider. Each may ask for more workspace than the one before, so the retry repeats until none does; it used to repeat once.
- `Outer` alone takes the combine modes, because `capabilities.json` plans them for it. The entry stages the product and combines it.
- `Norm` takes signed axes, as the published options do.
- `Det` multiplies the pivots exactly, in integers of the scratch, and rounds each component once. Three numbers of a fixed width were tried and rejected in review. The precision of the elements rounds twice when the result is subnormal: `diag(f32::from_bits(1), 1 + eps, 0.49999997)` gave zero. One exponent for both components lost the smaller one of `diag(2^600 + 2^-600 i, 2^400)`. A 128-bit significand for each component can still cross a midpoint (`a_product_next_to_a_midpoint_is_rounded_to_its_side`), and it left a residual where the components cancel, so the rule for a zero component did not hold (`parts_that_cancel_after_several_pivots_are_exactly_zero`). No fixed width avoids this, because the product of `n` pivots has up to `53 n` bits. The published `sign * exp(sum log abs(u_ii))` was tried first and rejected in review: the round trip through the logarithm turns `f32::MAX` into infinity, and the modulus of a finite complex pivot can overflow.

## Differences from the published route

- `Lstsq` refuses a matrix without full column rank, by the rule of the old eager surface (`abs(r_ii) <= eps max(m, n) max abs(r_jj)`). The old concrete and traced surfaces return a solution of the size `1 / eps` instead. One route has one behaviour, and this one does not return numbers without meaning.
- A failure of `Inv` names `inv`, not `solve`.
- The spectral norms use singular values only. The published route repeats a failed computation with the full SVD, and uses the full SVD for the order -2.
- `Det` returns representable values at the limits of the range, where the published route gives infinity (`[f64::MAX]`), or zero (`diag(f32::from_bits(1), 1)`). Infinite real pivots give the same values on both routes. A matrix of order one gives its element also if that is complex and infinite, where the published route gives NaN.
- A component of a complex determinant that fits the dtype keeps its value beside one that overflows: `diag(2^600 + 2^-600 i, 2^600)` gives `inf + 1 i`. The published route multiplies the phase by infinity and gives `inf + NaN i`.
- `Norm` refuses an order `p` if `p` or `1 / p` is zero or not finite in the real dtype: `1e-50` for `f32`, `1e-309` for `f64`. The published route computes with it: the `f32` norm of order `1e-50` of `[2]` is 1 there. Every other order is computed as in the published route. A small one can lose all digits, because the root multiplies the rounding error of the sum by `1 / abs(p)`: the `f64` norm of order `1e-50` of `[2]` is 1 on both routes. A limit at the machine epsilon was rejected in review, because it also refused norms that are exact, such as those of `[1]`.
- After a failure a destination of the caller has unspecified values (K5); the published route keeps the old ones.

## Kept as they are, for the owner to judge

Both were compared with the published route, which gives the same values. The owner decided (2027-01-01) that both stay as the published route has them in stage 2; a change of the algorithm would be an issue of its own later (none opened now).

- A complex determinant whose magnitude overflows has a NaN in each component that is exactly zero: `diag(1e200, 1e200)` gives `inf + NaN i`.
- The Frobenius norm and the p-norms sum powers without scaling, so `[1e200, 1e200]` has the norm infinity. The rule "scale before you multiply" of `tenferro-linalg` asks for more, but scaling is a new algorithm, which section 14 excludes from this stage.

## Verification conclusions and constraints

- Warm calls allocate nothing except the list of outputs.
- The speed of these ops against the published route is not measured.
- Of the 23 linalg ops, `eig`, `eigvals` and `slogdet` have no counterpart in this step; [T13](2027-01-01-one-route-stage2-eig-slogdet.md) adds them.
- The pin of `tlinalg` through `[patch.crates-io]` is unchanged and never goes into `main`.

## Where the old tests went

New tests are in `crates/tenferro-one-route-linalg/tests/derived.rs` (D), `determinant.rs`, `norm.rs` (N), `entry.rs` (E) and `allocations.rs` (A).

| Old test in `tenferro-linalg` | Counterpart |
| --- | --- |
| `determinant_extremes_preserve_value_and_sign`, `complex_slogdet_preserves_tiny_phase_and_singular_zero` (the determinant), `batched_slogdet_tracks_pivot_parity_and_each_batch` (the determinant) | D: `extreme_determinants_keep_their_value_and_sign`, `real_pivots_at_the_limits_keep_their_product_and_sign`, `a_complex_pivot_whose_modulus_overflows_keeps_its_phase`, `a_complex_determinant_keeps_its_smaller_component`, `a_product_of_pivots_is_rounded_once`, `a_complex_determinant_that_underflows_or_is_singular_is_zero`, `every_matrix_of_a_batch_has_the_parity_of_its_own_pivots` |
| `determinant_rejects_rectangular_matrices_on_every_surface`, `empty_square_eager_determinant_rejects_unsupported_dtypes_like_the_concrete_surface`, `empty_square_determinant_remains_one_and_zero` | D: `shapes_that_do_not_fit_are_refused`, `other_dtypes_and_mixed_ones_are_refused`, `matrices_without_elements_have_results_of_their_own` |
| `det_and_slogdet_into_handle_regular_singular_complex_batched_and_empty_cases` (the determinant) | D: the determinant tests; E: `a_destination_of_the_caller_gets_the_bits_of_a_fresh_output` |
| `determinant_inverse_and_eigenvalue_helpers_eval`, `dynamic_composites_cover_inverse_pseudoinverse_eigenvalues_and_norm`, `pseudoinverse_and_norm_eval` | D: `a_product_with_the_inverse_is_the_identity_in_every_layout`, `the_cutoff_of_a_pseudoinverse_is_relative_to_the_largest_singular_value`; N: `a_default_norm_reduces_all_axes` |
| `solutions_satisfy_their_defining_equations` | D: `a_pseudoinverse_satisfies_the_conditions_that_define_it`, `least_squares_solutions_satisfy_the_normal_equations`, and the inverse above |
| `a_singular_system_is_a_numerical_failure_and_keeps_the_destination`, `a_late_singular_batch_item_keeps_the_entire_destination` | D: `one_singular_matrix_fails_the_inverse_of_the_batch`. That the destination keeps its values is not promised here (K5) |
| `complex_pinv_matches_the_moore_penrose_inverse`, `eager_pinv_rtol_drops_singular_values_below_the_threshold`, `traced_pinv_rtol_and_p_norm_use_their_scalars` | D: `a_complex_pseudoinverse_conjugates_the_phase`, `the_cutoff_of_a_pseudoinverse_is_relative_to_the_largest_singular_value`; N: `every_order_over_every_choice_of_axes_follows_its_definition` |
| `rectangular_svd_rejects_invalid_widths_and_pinv_cutoffs` (the cutoffs) | D: `a_cutoff_that_is_not_finite_is_refused` |
| `lstsq_solves_tall_consistent_real_system`, `lstsq_solves_square_real_system`, `lstsq_solves_tall_consistent_complex_system` | D: `a_consistent_system_gives_back_its_solution`, `least_squares_solutions_satisfy_the_normal_equations` |
| `lstsq_rejects_wide_system`, `lstsq_validation_is_paired_across_eager_and_traced_surfaces` | D: `shapes_that_do_not_fit_are_refused`, `other_dtypes_and_mixed_ones_are_refused` |
| `eager_lstsq_rejects_rank_deficient_matrix`, `eager_lstsq_rank_check_keeps_ill_conditioned_full_rank_solves` | D: `a_matrix_without_full_column_rank_is_refused`, `an_ill_conditioned_matrix_is_solved_and_a_nan_reaches_the_solution` |
| `outer_matches_exact_product_for_real_and_complex_without_conjugation`, `outer_handles_empty_extents_on_all_layers`, `outer_rejects_non_rank_one_operands_and_mismatched_dtypes` | D: `an_outer_product_conjugates_nothing_of_its_own`, `an_outer_product_with_an_empty_vector_is_empty`, `shapes_that_do_not_fit_are_refused`, `other_dtypes_and_mixed_ones_are_refused`. Mixed dtypes are refused, as on the old concrete surface; promotion belongs to stages 3 and 4 |
| `concrete_norm_with_empty_axes_returns_the_elementwise_modulus` and its eager and traced forms, `eager_vector_norm_and_keepdim_follow_traced_contract`, `concrete_norm_covers_orders_axis_permutation_and_validation`, `eager_norm_covers_remaining_orders_permutations_and_errors`, `eager_p_norm_raises_to_p_then_to_one_over_p`, `norm_into_handles_real_and_complex_inputs_with_axis_order_and_keep_dims` | N: `every_order_over_every_choice_of_axes_follows_its_definition`, `axes_and_orders_that_do_not_exist_are_refused` |
| `concrete_norm_distinguishes_empty_axes_and_rejects_invalid_axes` | N: `axes_and_orders_that_do_not_exist_are_refused` |
| `norm_supports_vector_zero_and_matrix_induced_orders` and its eager form, `matrix_one_and_inf_norms_handle_non_leading_axes_and_batches`, `matrix_norm_with_identity_axes_reads_the_input_in_place` | N: `matrix_norms_know_rows_from_columns`, `every_order_over_every_choice_of_axes_follows_its_definition` |
| `concrete_spectral_norm_preserves_signed_and_complex_input_across_surfaces` and its eager and traced forms, `concrete_spectral_norm_handles_repeated_and_rank_deficient_spectra`, `concrete_spectral_norm_keeps_complex_batch_axis_order_and_real_dtype` | N: `spectral_norms_of_known_spectra`, `every_order_over_every_choice_of_axes_follows_its_definition` |
| `matrix_two_norm_with_leading_axes_reads_a_strided_view_in_place`, `matrix_two_norm_with_leading_axes_does_not_copy_its_input`, `matrix_two_norm_with_leading_axes_does_not_copy_a_strided_view` | E: `in_place_operand_matches_copied_operand_across_ops_and_run_into` (counts copied elements) |
| `concrete_spectral_norm_matches_full_svd_for_an_empty_matrix`, `traced_norm_over_an_empty_axis_is_a_real_zero`, `traced_norm_extrema_over_an_empty_axis_refuse_like_the_concrete_surface` | N: `a_sum_over_nothing_is_a_real_zero_and_an_extreme_is_refused` |
| `concrete_spectral_norm_returns_the_full_svd_error_on_numerical_failure` | N: `a_nan_reaches_every_norm_but_the_count` |
| `zero_order_norm_counts_nan_entries_as_nonzero` on all surfaces | N: `the_count_of_nonzeros_has_nan_and_no_signed_zero` |
| `overwrite_matches_the_allocating_entry_and_never_reads_the_destination`, `strided_destinations_keep_their_guard_elements`, `a_negative_stride_operand_matches_the_allocating_entry`, `batched_vector_and_empty_operands_match_the_allocating_entries`, `an_invalid_destination_is_refused_before_any_write` | E: `a_destination_of_the_caller_gets_the_bits_of_a_fresh_output`, `a_combine_mode_is_refused_before_any_destination_changes`; D: the layouts of each op. Gaps, wrong shapes and overlap are checked by the entry, in the tests of `tenferro-core` |
| `remaining_linalg_families_keep_their_steady_state_allocation_counts`, `into_entries_allocate_nothing_per_call_in_steady_state`, `solution_destinations_do_not_allocate_a_result_sized_buffer` (the rows of these ops) | A: `a_warm_call_allocates_only_the_list_of_its_outputs` |

Not ported in stage 2:

- Sign and logarithm of the determinant: with `slogdet`, in [T13](2027-01-01-one-route-stage2-eig-slogdet.md).
- Derivatives (`rectangular_rank_deficient_pinv_f64_and_c64_vjp_and_jvp_match_finite_diff`, `frobenius_norm_*`, `spectral_norm_jvp_*`, `outer_gradients_match_analytical_and_finite_difference`, the oracle replay): stage 3.
- Symbolic shapes and traces (`symbolic_determinant_records_square_constraint_for_every_output`, `traced_lstsq_symbolic_shape_keeps_dtype_and_rank_precedence`, `traced_norm_with_no_axes_records_the_elementwise_modulus`): stage 4.
- `linalg_internal_path_contract.rs` reads the source text of the old implementation, and `concrete_spectral_norm_avoids_retaining_singular_vector_buffers` counts what its pool keeps. Both stay with it.
- `backend_errors.rs` and `reduced_dtype_features.rs`: buffers of another backend and dtypes that are compiled out do not exist here.
- CUDA: stage 5.

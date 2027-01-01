# One route, stage 2: eig, eigvals, slogdet (T13)

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453), sections 13 and 14. The design is in [one-route.md](../design/one-route.md#factorisations-and-solves-on-the-host); the step before is [T11](2027-01-01-one-route-stage2-derived-linalg.md). With these three, all 23 linalg names of the frozen inventory have an op on the new route.

## Decisions

- `Eig` and `Eigvals` call `eig_into` and `eig_values_into` of `tlinalg`, as the published route does. The eigenvectors are then normalised by `tlinalg::gauge::normalize_eig_vectors`, the counterpart of `eig_normalize.rs` that the counterpart table of stage 2 names.
- That step stays although the eigensolver (`colmat` 0.37.2) returns unit columns already: a search over 240,000 small matrices with elements at the limits of the range found no other column. The provider does not promise it, and without the step the last bits differ from the published route.
- `Eig` has no gauge option, because the frozen contract has none. The phase of the vectors and the order of the values are not promised.
- `Slogdet` uses the packed LU of `Det`, and sums the logarithms of the pivots as the published route does. The exact product of `Det` was not used: it costs `O(n^2)` steps more and is not needed, because a sum of logarithms does not leave the range.
- Phases and logarithms are computed in `f64` for every dtype, and the magnitude of a complex pivot relative to its larger part ("scale before you multiply" of `tenferro-linalg`).

## Differences from the published route

- A finite complex pivot whose modulus overflows has its phase and its logarithm: `diag((1 + i) f64::MAX, 1)` gives the sign `(1 + i) / sqrt(2)` and 710.13. The published route gives the sign zero and infinity.
- The same holds for a subnormal complex pivot: `diag((1 + i) 2^-1074, 1)` has a sign of modulus one. The published route gives the sign `1 + i`.
- After a failure a destination of the caller has unspecified values (K5); the published route stages `eig` and batches of `eigvals` and keeps the old ones.

## Verification conclusions and constraints

- On random matrices of the orders 1 to 40, alone and in batches, `Eig` and `Eigvals` have the same bits as the published route for all four dtypes. `Slogdet` differs by rounding only: at most `7e-15` in the logarithm for `f64` and `Complex64`, `4e-6` for `f32` and `Complex32`.
- Real pivots that are zero, infinite or NaN, and complex ones that are infinite or NaN, give the same results on both routes.
- Warm calls allocate nothing except the list of outputs.
- There is no gate measurement of these ops. The frozen benchmark rows of `eig`, `eigvals` and `slogdet` are part of the open core and linalg rows of stage 2.
- The list of open rows at the end of stage 2 is in [#3518](https://github.com/tensor4all/tenferro-rs/pull/3518). Its row 8 is about these three ops and closes with this step.

## Where the old tests went

New tests are in `crates/tenferro-one-route-linalg/tests/eig.rs` (G), `slogdet.rs` (S), `entry.rs` (E) and `allocations.rs` (A). No bound is wider than that of the `tenferro-linalg` test of the same case. The double eigenvalue of the nilpotent matrix, a case of `tlinalg`, has the bound 1e-7, because an error `e` of the elements moves it by `sqrt(e)`.

| Old test in `tenferro-linalg` | Counterpart |
| --- | --- |
| `eig_and_eigvals_into_handle_real_matrix_with_complex_conjugate_eigenvalues`, `test_eig_returns_complex_outputs_for_real_input`, the tests of `real_rotation_eig_residual_test!`, `public_overwrite_destinations_for_eig_eigvals_det_slogdet_and_norm` (`eig`, `eigvals`) | G: `a_rotation_has_the_eigenvalues_plus_and_minus_i` (the old bounds), `a_real_matrix_has_conjugate_pairs_side_by_side`; E: `a_destination_of_the_caller_gets_the_bits_of_a_fresh_output` |
| `eig_and_eigvals_into_handle_complex_batched_strided_and_empty_inputs`, `borrowed_eig_and_eigvals_match_the_owned_call_for_every_dtype`, `borrowed_eig_consumes_strided_and_reversed_views_without_touching_the_source`, `borrowed_eig_falls_back_for_batched_views_and_keeps_batch_shapes` | G: `eigenpairs_satisfy_their_equation_in_every_layout`, `matrices_without_elements_have_empty_complex_outputs`; E: as above |
| `eig_read_returns_correct_outputs_for_diagonal_matrix`, `eig_read_accepts_all_supported_linalg_view_dtypes`, `test_real_eig_returns_complex_outputs`, `cpu_linalg_accepts_f32_happy_paths` and its `c32` form, `eig_returns_expected_complex_values_for_diagonal_matrix`, `eig_traced_tensor_returns_complex_outputs`, `determinant_inverse_and_eigenvalue_helpers_eval`, `dynamic_composites_cover_inverse_pseudoinverse_eigenvalues_and_norm`, `read_surface_covers_factorizations_and_composites`, `eager_composites_match_diagonal_matrix_values`, `typed_surface_exposes_associated_real_and_complex_outputs`, `typed_surface_covers_all_receiver_adapters`, `complex_spectra_are_real_typed_and_agree_with_the_values_only_route` (`eig`, `eigvals`) | G: `the_eigenvalues_of_a_diagonal_matrix_are_its_elements`, `eigenpairs_satisfy_their_equation_in_every_layout` (dtypes, and `Eigvals` against `Eig`) |
| `eig_enforces_unit_norm_eigenvector_columns_and_refuses_non_finite_ones` | G: `a_defective_matrix_has_unit_columns_or_a_typed_failure`, and the norms in every check of eigenpairs |
| `normalize_eig_vectors_*` and the tests of `eig_normalize` | The routine belongs to `tlinalg`, whose `tests/gauge.rs` has these cases. G: `eigenvectors_have_the_gauge_of_the_provider`, `eigenvectors_with_huge_and_tiny_components_are_normalised` |
| `borrowed_eig_keeps_empty_shapes`, `test_faer_eig_zero_extent_returns_empty_complex_outputs_per_input_width` | G: `matrices_without_elements_have_empty_complex_outputs` |
| `test_faer_eig_decomposition_failure_returns_error`, `eig_and_eigvals_into_keep_destinations_on_a_late_failing_batch_item` | G: `a_matrix_that_is_not_finite_fails_and_leaves_the_engine_usable`. That the destination keeps its values is not promised here (K5) |
| `borrowed_eigvals_rejects_unsupported_dtypes_before_provider_entry`, `test_linalg_returns_errors_for_unsupported_dtypes`, `square_only_ops_reject_rectangular_inputs_on_every_surface`, `traced_linalg_metadata_helpers_reject_rank_less_than_two_without_panicking` (the rows of these ops) | G: `wrong_operands_are_refused_before_anything_runs`; S: `wrong_operands_are_refused` |
| `faer_eig_view_path_does_not_pool_an_input_copy` | E: `in_place_operand_matches_copied_operand_across_ops_and_run_into` (counts copied elements) |
| `eig_eigvals_det_slogdet_norm_into_preserve_sentinels_on_invalid_final_field_and_modes`, `declared_into_ops_are_overwrite_only` | G: `a_real_destination_is_refused_before_any_write`; E: `a_combine_mode_is_refused_before_any_destination_changes` |
| `eig_eigvals_det_slogdet_norm_into_refuse_overlapping_storage` | Overlap is checked by the entry, in the tests of `tenferro-core` |
| `traced_metadata_covers_eig_output_dtype_rules`, `traced_metadata_matches_linalg_extension_shapes_and_dtypes` (the rules) | G: `eigenpairs_satisfy_their_equation_in_every_layout` |
| `determinant_extremes_preserve_value_and_sign` | S: `determinants_beyond_the_range_have_a_sign_and_a_logarithm` |
| `batched_slogdet_tracks_pivot_parity_and_each_batch` | S: `every_matrix_of_a_batch_has_the_parity_of_its_own_pivots` |
| `complex_slogdet_preserves_tiny_phase_and_singular_zero` | S: `a_tiny_phase_is_not_lost`, `a_singular_matrix_has_the_sign_zero` |
| `det_and_slogdet_into_handle_regular_singular_complex_batched_and_empty_cases`, `public_overwrite_destinations_for_eig_eigvals_det_slogdet_and_norm` (`slogdet`) | S: `a_singular_matrix_has_the_sign_zero`, `every_matrix_of_a_batch_has_the_parity_of_its_own_pivots`; E: as above |
| `determinant_rejects_rectangular_matrices_on_every_surface`, `empty_square_eager_determinant_rejects_unsupported_dtypes_like_the_concrete_surface` (`slogdet`) | S: `wrong_operands_are_refused` |
| `empty_square_determinant_remains_one_and_zero`, `eager_empty_square_slogdet_keeps_the_batch_shape_and_a_real_logabsdet`, `empty_slogdet_on_a_cpu_session_narrows_its_input_to_host` (the values) | S: `a_matrix_without_elements_has_the_sign_one_and_the_logarithm_zero` |
| `dynamic_and_read_surfaces_return_fixed_tuples`, `typed_complex_composites_return_real_outputs_where_required` (`slogdet`) | S: `sign_and_logarithm_give_the_determinant_in_every_layout` |
| `remaining_linalg_families_keep_their_steady_state_allocation_counts`, `borrowed_entries_keep_their_steady_state_allocation_counts`, `lane_entries_make_no_allocation_in_steady_state` (the rows of these ops) | A: `a_warm_call_allocates_only_the_list_of_its_outputs` |

Of the tests of `tlinalg` 0.17.2, `eig_real_input_yields_conjugate_pairs`, `eig_f32_tiny_rotation_pair`, `eig_f32_tiny_scaled_complex_pair`, `eig_f64_tiny_scaled_complex_pair` and `eig_f64_nilpotent_has_small_residuals` have counterparts in G: `a_real_matrix_has_conjugate_pairs_side_by_side` and `tiny_imaginary_parts_and_nilpotent_matrices_keep_their_eigenvalues`.

Not ported in stage 2:

- Derivatives (`eigvals_jvp_matches_finite_diff`, `remaining_linalg_ops_jvp_match_finite_diff_except_full_piv_lu`, `eager_and_traced_backward_parity_for_solve_eig_slogdet_and_values`, `eig_linearize_prunes_unsupported_inactive_eigenvalue_output`, the gradients of `borrowed_lu_determinants_*` and `borrowed_eigendecompositions_*`, the oracle replay): stage 3.
- Symbolic shapes and traces (`symbolic_determinant_records_square_constraint_for_every_output`): stage 4.
- CUDA (`cuda_slogdet_into_*`, `cuda_eig_into_*`, `test_cuda_eig_*`, `test_gpu_eig_returns_unsupported_error`, `empty_square_slogdet_keeps_input_residency_check_on_cpu_and_cuda`): stage 5.
- `linalg_internal_path_contract.rs` and `gpu_linalg_source_contract.rs` read the source text of the old implementation and stay with it. `backend_errors.rs`, the residency part of `empty_slogdet_on_a_cpu_session_narrows_its_input_to_host`, `eager_empty_slogdet_results_are_uniquely_owned_under_no_grad`, `borrowed_eigenvalues_preserve_value_and_reject_foreign_runtime` and the lane entries of `lane_entries.rs` test the old engine and its surfaces.

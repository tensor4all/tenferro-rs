# One route, stage 2: Householder QR state (T10)

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453), sections 13 and 14. The [T9 work log](2026-12-31-one-route-stage2-linalg.md) has the design of the state.

## Decisions

- T9 already has the whole state: `factor`, `from_factors`, `append`, `r`, `q_columns` and `apply_q`. T10 adds no function, only the tests that section 14, item 1 still asked for.
- The new tests cover `apply_q` on a block that is not `r`, operands of `from_factors` and `apply_q` in any layout or conjugated, an append to a state from factors, repeated appends, the copies made of a borrowed matrix, and the truncated SVD through `apply_q` at the aspect ratios of the old test.

## Open: the positive gauge of a state loses a finite entry that overflows

The rule of the state (`state_phases` in `tlinalg` at `3c516ca`) divides a complex `R_jj` by its magnitude. If both parts are finite but the magnitude overflows, the phase is zero. Measured with a `Complex64` matrix `[x, 2]` of one row, `x = 1.5e308 (1 + i)`:

| | `q` | `r` |
| --- | --- | --- |
| `HouseholderQr`, `PositiveDiagonal` | `[0]`; `apply_q` of `[1]` is `[0]` too | `[0, 0]` |
| `Qr`, `PositiveDiagonal` | `[(1 + i) / sqrt(2)]` | `[+inf, sqrt(2) (1 - i)]` |

The published route has the same rule. The owner's decision on #3453, that finite input never becomes zero silently, was made for `qr_positive_diagonal`; whether it holds for the state too is not decided. A change belongs in `tlinalg`. No test fixes the present values.

## Where the old tests went

New tests are in `crates/tenferro-one-route-linalg/tests/householder.rs` unless a file is named.

| Old test in `tenferro-linalg` | Counterpart |
| --- | --- |
| `compact_qr_reconstructs_all_supported_dtypes`, `compact_qr_append_reconstructs_all_supported_dtypes`, `concrete_compact_qr_appends_and_reconstructs`, `compact_factor_and_append_reconstructs_f64`, `full_q_columns_are_orthonormal_and_complete_the_thin_factor` | `a_state_reconstructs_its_matrix_before_and_after_an_append` |
| `borrowed_views_reconstruct_and_leave_the_source_untouched`, `owned_typed_and_compact_view_inputs_reconstruct`, `compact_borrowed_view_retains_no_more_than_the_owned_route` | `a_borrowed_matrix_is_gathered_only_if_it_has_gaps_or_another_order` (new; counts the gathered elements instead of the bytes in the pool) |
| `compact_factor_outputs_return_their_storage_to_the_pool`, the row `householder_qr/tall` of `remaining_linalg_families_keep_their_steady_state_allocation_counts` | `a_warm_state_allocates_only_the_list_of_its_two_tensors` in `tests/allocations.rs` |
| `tiny_householder_qr_from_factors_uses_the_direct_faer_lane_inline` | values: `a_batch_gives_the_same_bits_with_one_two_and_four_threads` in `tests/entry.rs`. That a tiny problem stays off the pool is now a choice of `tlinalg` and is not checked here |
| `rank_deficient_zero_append_and_tall_to_wide_transition_reconstruct` | `dependent_columns_and_an_append_of_nothing_are_no_special_case` |
| `compact_from_factors_reconstructs_f64` | `a_state_from_factors_is_that_of_their_product` |
| `concrete_from_factors_requires_upper_trapezoidal_r` | `a_factor_that_is_not_trapezoidal_is_refused` |
| `full_q_positive_diagonal_gauge_fixes_only_the_thin_columns` | `the_gauge_changes_only_the_columns_of_the_thin_factor` |
| `square_and_empty_full_q_ranges_stay_consistent` | `a_state_reconstructs_its_matrix_before_and_after_an_append`, `a_state_without_elements_has_factors` |
| `q_column_ranges_past_the_full_q_width_are_rejected`, `compact_qr_metadata_enforces_state_and_factor_invariants` (without tangents) | `wrong_operands_are_refused_before_anything_runs` |
| `apply_q_left_matches_explicit_thin_q_for_all_dtypes_gauges_and_shapes` | `factors_and_blocks_of_any_layout_give_the_explicit_product` (new) |
| `apply_q_left_accepts_zero_columns_and_rejects_malformed_blocks` | `a_state_without_elements_has_factors`, `wrong_operands_are_refused_before_anything_runs` |
| `truncated_svd_through_apply_q_left_matches_thin_svd_slice` | `a_truncated_svd_comes_from_the_small_factor` (extended) |
| `eager_compact_qr_executes_on_cpu`; `eager_borrowed_compact_qr_append_import_and_ad` without derivatives | `a_state_reconstructs_its_matrix_before_and_after_an_append`; `a_state_from_factors_grows_more_than_once` (new) |

Not ported in stage 2:

- Derivatives (`householder_qr_r_grad_matches_finite_difference`, `householder_qr_two_appends_produce_all_input_gradients`, `differentiating_through_complement_q_columns_is_refused`, `incremental_householder_qr_backward_runs_eagerly`, `wide_householder_qr_q_columns_slices_the_tangent_and_matches_fd`, `incremental_householder_qr_is_oracle_backed_via_linearize`, the rows of the state in the tests under `src/ad`, the tangents of the metadata test, the AD part of the eager test, the oracle replay): stage 3.
- Traced shapes (`traced_compact_qr_preserves_known_shapes`, `traced_full_q_columns_carry_the_full_width_shape`): stage 4.
- `incremental_qr_performance_gate_contract` and `small_append_benchmark_pins_issue_1750_workflow` check the text of the old benchmarks and their scripts, and stay with them.
- The state in `default_svd_read_returns_explicit_backend_boundary_error`: it tests the default methods of `LinalgBackend`, a trait that the one route does not have.
- CUDA: stage 5. Until then the state exists on the host only.

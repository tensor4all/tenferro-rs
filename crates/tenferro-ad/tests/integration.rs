#[path = "integration/support/mod.rs"]
mod support;

#[path = "integration/activation_semantic_ops.rs"]
mod activation_semantic_ops;
#[path = "integration/ad_api_naming_contract.rs"]
mod ad_api_naming_contract;
#[path = "integration/ad_optimizer.rs"]
mod ad_optimizer;
#[path = "integration/ad_structural_primitives.rs"]
mod ad_structural_primitives;
#[path = "integration/array_api.rs"]
mod array_api;
#[path = "integration/binding_validation.rs"]
mod binding_validation;
#[path = "integration/bounded_vjp.rs"]
mod bounded_vjp;
#[path = "integration/broadcast_error_parity.rs"]
mod broadcast_error_parity;
#[path = "integration/cache_management.rs"]
mod cache_management;
#[path = "integration/checkpoint.rs"]
mod checkpoint;
#[path = "integration/checkpoint_truncate_integration.rs"]
mod checkpoint_truncate_integration;
#[path = "integration/convenience_api.rs"]
mod convenience_api;
#[path = "integration/cpu_backend.rs"]
mod cpu_backend;
#[path = "integration/deep_reverse_mode_prepare.rs"]
mod deep_reverse_mode_prepare;
#[path = "integration/direct_run_entry.rs"]
mod direct_run_entry;
#[path = "integration/dot_general_validation.rs"]
mod dot_general_validation;
#[path = "integration/dtype_propagation.rs"]
mod dtype_propagation;
#[path = "integration/duplicate_axis_payload_parity.rs"]
mod duplicate_axis_payload_parity;
#[path = "integration/dynamic_truncate.rs"]
mod dynamic_truncate;
#[path = "integration/eager_backend_capability_contract.rs"]
mod eager_backend_capability_contract;
#[path = "integration/eager_composite_constants.rs"]
mod eager_composite_constants;
#[path = "integration/eager_copy_counts.rs"]
mod eager_copy_counts;
#[path = "integration/eager_device_placement_contract.rs"]
mod eager_device_placement_contract;
#[path = "integration/eager_elementwise_into.rs"]
mod eager_elementwise_into;
#[path = "integration/eager_fixed_pivot_cross.rs"]
mod eager_fixed_pivot_cross;
#[path = "integration/eager_runtime_api.rs"]
mod eager_runtime_api;
#[path = "integration/eager_session_ad_contract.rs"]
mod eager_session_ad_contract;
#[path = "integration/eager_tensor.rs"]
mod eager_tensor;
#[path = "integration/empty_fold_ad.rs"]
mod empty_fold_ad;
#[path = "integration/engine_eval.rs"]
mod engine_eval;
#[path = "integration/erfc_xlogy.rs"]
mod erfc_xlogy;
#[path = "integration/extension_fusible_body_ad.rs"]
mod extension_fusible_body_ad;
#[path = "integration/extension_output_meta_validation.rs"]
mod extension_output_meta_validation;
#[path = "integration/fallible_api.rs"]
mod fallible_api;
#[path = "integration/gpu_ad_tests.rs"]
mod gpu_ad_tests;
#[path = "integration/gpu_composite_setup_hoisted.rs"]
mod gpu_composite_setup_hoisted;
#[path = "integration/gpu_eager_borrowed_read_and_add_into.rs"]
mod gpu_eager_borrowed_read_and_add_into;
#[path = "integration/gpu_eager_chain_no_stream_drain.rs"]
mod gpu_eager_chain_no_stream_drain;
#[path = "integration/gpu_eager_dlpack_leaf.rs"]
mod gpu_eager_dlpack_leaf;
#[path = "integration/gpu_eager_leaf_residual_retention.rs"]
mod gpu_eager_leaf_residual_retention;
#[path = "integration/gpu_f32_fusion.rs"]
mod gpu_f32_fusion;
#[path = "integration/gpu_nn_composites.rs"]
mod gpu_nn_composites;
#[path = "integration/gpu_strided_reads_in_place.rs"]
mod gpu_strided_reads_in_place;
#[path = "integration/gpu_variant_fragments.rs"]
mod gpu_variant_fragments;
#[path = "integration/graph_compile.rs"]
mod graph_compile;
#[path = "integration/hvp.rs"]
mod hvp;
#[path = "integration/iterative_ad.rs"]
mod iterative_ad;
#[path = "integration/kdv_pinn_end_to_end.rs"]
mod kdv_pinn_end_to_end;
#[path = "integration/memory_order_api.rs"]
mod memory_order_api;
#[path = "integration/multi_input_traced.rs"]
mod multi_input_traced;
#[path = "integration/nn_composites.rs"]
mod nn_composites;
#[path = "integration/norm_semantic_ops.rs"]
mod norm_semantic_ops;
#[path = "integration/numpy_api.rs"]
mod numpy_api;
#[path = "integration/prepare_lowering_counts.rs"]
mod prepare_lowering_counts;
#[path = "integration/primitive_ops.rs"]
mod primitive_ops;
#[path = "integration/read_entry_parity.rs"]
mod read_entry_parity;
#[path = "integration/record_eager_extension.rs"]
mod record_eager_extension;
#[path = "integration/runtime_execution.rs"]
mod runtime_execution;
#[path = "integration/semantic_extension.rs"]
mod semantic_extension;
#[path = "integration/semantic_rule_set_subprogram.rs"]
mod semantic_rule_set_subprogram;
#[path = "integration/semantic_transform.rs"]
mod semantic_transform;
#[path = "integration/shape_inference.rs"]
mod shape_inference;
#[path = "integration/shape_of.rs"]
mod shape_of;
#[path = "integration/signed_axes.rs"]
mod signed_axes;
#[path = "integration/softmax_semantic_ops.rs"]
mod softmax_semantic_ops;
#[path = "integration/staging_surface_contract.rs"]
mod staging_surface_contract;
#[path = "integration/subprogram_ad.rs"]
mod subprogram_ad;
#[path = "integration/sym_dim.rs"]
mod sym_dim;
#[path = "integration/symbolic_broadcast_fusion.rs"]
mod symbolic_broadcast_fusion;
#[path = "integration/symbolic_grad.rs"]
mod symbolic_grad;
#[path = "integration/symbolic_input.rs"]
mod symbolic_input;
#[path = "integration/symbolic_structural_vjp.rs"]
mod symbolic_structural_vjp;
#[path = "integration/unification_retirement_contract.rs"]
mod unification_retirement_contract;

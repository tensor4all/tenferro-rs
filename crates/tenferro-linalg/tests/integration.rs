#[path = "integration/ad_support_manifest.rs"]
mod ad_support_manifest;
#[path = "integration/backend_errors.rs"]
mod backend_errors;
#[path = "integration/borrowed_linalg_parity.rs"]
mod borrowed_linalg_parity;
#[path = "integration/concrete_surface.rs"]
mod concrete_surface;
#[path = "integration/cpu_linalg_source_contract.rs"]
mod cpu_linalg_source_contract;
#[path = "integration/deferred_completion.rs"]
mod deferred_completion;
#[path = "integration/det_validation.rs"]
mod det_validation;
#[path = "integration/determinant_extremes.rs"]
mod determinant_extremes;
#[path = "integration/eager_surface_parity.rs"]
mod eager_surface_parity;
#[path = "integration/eager_tensor.rs"]
mod eager_tensor;
#[path = "integration/error_causes.rs"]
mod error_causes;
#[path = "integration/error_contract.rs"]
mod error_contract;
#[path = "integration/full_piv_lu.rs"]
mod full_piv_lu;
#[path = "integration/full_piv_lu_truncated.rs"]
mod full_piv_lu_truncated;
#[path = "integration/full_svd_host_checks.rs"]
mod full_svd_host_checks;
#[path = "integration/full_svd_lstsq.rs"]
mod full_svd_lstsq;
#[path = "integration/full_svd_read.rs"]
mod full_svd_read;
#[path = "integration/gpu_linalg.rs"]
mod gpu_linalg;
#[path = "integration/gpu_linalg_source_contract.rs"]
mod gpu_linalg_source_contract;
#[path = "integration/householder_qr.rs"]
mod householder_qr;
#[path = "integration/householder_qr_borrowed.rs"]
mod householder_qr_borrowed;
#[path = "integration/incremental_qr_performance_contract.rs"]
mod incremental_qr_performance_contract;
#[path = "integration/lane_entries.rs"]
mod lane_entries;
#[path = "integration/linalg_internal_path_contract.rs"]
mod linalg_internal_path_contract;
#[cfg(feature = "autodiff")]
#[path = "integration/oracle_replay.rs"]
mod oracle_replay;
#[path = "integration/outer.rs"]
mod outer;
#[cfg(feature = "autodiff")]
#[path = "integration/per_op_residual_mask.rs"]
mod per_op_residual_mask;
#[cfg(feature = "autodiff")]
#[path = "integration/qr_lu_slice_pad.rs"]
mod qr_lu_slice_pad;
#[path = "integration/small_append_performance_contract.rs"]
mod small_append_performance_contract;
#[path = "integration/small_cpu_operations.rs"]
mod small_cpu_operations;
#[path = "integration/solve_residuals.rs"]
mod solve_residuals;
#[path = "integration/spectral_second_order.rs"]
mod spectral_second_order;
#[path = "integration/support.rs"]
mod support;
#[path = "integration/trace_context_linalg.rs"]
mod trace_context_linalg;
#[path = "integration/traced_ad_explicit.rs"]
mod traced_ad_explicit;
#[path = "integration/traced_command_census.rs"]
mod traced_command_census;
#[path = "integration/traced_correctness.rs"]
mod traced_correctness;
#[path = "integration/traced_extension.rs"]
mod traced_extension;

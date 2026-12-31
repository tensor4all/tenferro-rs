use std::{fs, path::Path};

fn linalg_source() -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/linalg");
    let mut source = fs::read_to_string(root.with_extension("rs"))
        .unwrap_or_else(|err| panic!("GPU linalg source should be readable: {err}"));
    source.push_str(
        &fs::read_to_string(root.join("householder_qr.rs"))
            .unwrap_or_else(|err| panic!("GPU Householder QR source should be readable: {err}")),
    );
    source
}

fn extension_source() -> String {
    fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/extension.rs"))
        .unwrap_or_else(|err| panic!("linalg extension source should be readable: {err}"))
}

fn tensor_ext_source() -> String {
    fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tensor_ext.rs"))
        .unwrap_or_else(|err| panic!("tensor extension source should be readable: {err}"))
}

fn gpu_mod_source() -> String {
    fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("gpu")
            .join("mod.rs"),
    )
    .unwrap_or_else(|err| panic!("GPU linalg module source should be readable: {err}"))
}

fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tenferro-linalg should live inside the workspace")
}

fn read_workspace_source(path: &str) -> String {
    fs::read_to_string(workspace_root().join(path))
        .unwrap_or_else(|err| panic!("workspace source {path} should be readable: {err}"))
}

/// `rustfmt` wraps a method chain once a `.map_err(..)` follows it, so a needle written on one
/// line is compared with the source with all whitespace removed from both sides.
fn contains_ignoring_whitespace(haystack: &str, needle: &str) -> bool {
    let strip = |text: &str| text.split_whitespace().collect::<String>();
    strip(haystack).contains(&strip(needle))
}

fn source_section<'a>(source: &'a str, start: &str, end: &str) -> &'a str {
    let start_idx = source
        .find(start)
        .unwrap_or_else(|| panic!("source should contain section start {start:?}"));
    let remaining = &source[start_idx..];
    let end_idx = remaining
        .find(end)
        .map(|offset| start_idx + offset)
        .unwrap_or_else(|| panic!("source should contain section end {end:?}"));
    &source[start_idx..end_idx]
}

fn assert_before(section: &str, earlier: &str, later: &str) {
    let earlier_idx = section
        .find(earlier)
        .unwrap_or_else(|| panic!("source section should contain {earlier:?}"));
    let later_idx = section
        .find(later)
        .unwrap_or_else(|| panic!("source section should contain {later:?}"));
    assert!(
        earlier_idx < later_idx,
        "{earlier:?} should appear before {later:?}"
    );
}

fn assert_unsafe_blocks_have_safety_comments(path: &str, source: &str) {
    let lines: Vec<_> = source.lines().collect();
    let mut missing = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if !line.contains("unsafe {") {
            continue;
        }
        let window_start = idx.saturating_sub(3);
        let has_safety = lines[window_start..idx]
            .iter()
            .any(|candidate| candidate.trim_start().starts_with("// SAFETY:"));
        if !has_safety {
            missing.push(format!("{}:{}", path, idx + 1));
        }
    }
    assert!(
        missing.is_empty(),
        "GPU linalg unsafe blocks need local SAFETY comments:\n{}",
        missing.join("\n")
    );
}

#[test]
fn gpu_linalg_unsafe_blocks_document_safety_invariants() {
    assert_unsafe_blocks_have_safety_comments("src/gpu/linalg.rs", &linalg_source());
}

#[test]
fn compact_householder_cuda_uses_incremental_device_native_paths() {
    let source = linalg_source();
    let append = source_section(
        &source,
        "fn compact_qr_append_typed",
        "fn compact_qr_state_dims",
    );
    assert!(append.contains("apply_householder_reflectors_typed"));
    assert!(append.contains("geqrf_trailing_typed"));
    assert!(!append.contains("\n    qr_typed("));
    assert!(!append.contains("download_tensor"));

    let apply = source_section(
        &source,
        "fn apply_householder_reflectors_typed",
        "fn geqrf_trailing_typed",
    );
    assert!(apply.contains("build_explicit_v"));
    assert!(apply.contains("larft_buffer_size"));
    assert!(apply.contains(".larft("));
    assert_eq!(apply.matches(".gemm(").count(), 3);
    assert!(!apply.contains("for reflector"));
    assert!(!apply.contains("copy_bytes"));
    // The gemm scalars are host pointers: no per-call scalar allocation or
    // host-to-device upload inside the reflector application (#2701).
    assert!(!apply.contains("upload_bytes"));
    assert!(!apply.contains("CublasPointerMode::Device"));
    // Host-mode scalars sit in 16-byte-aligned storage: `cuDoubleComplex` is
    // `__align__(16)` and cuBLAS >= 12.9 faults on an 8-aligned Complex64 (#1870).
    assert!(apply.contains("AlignedHostScalar("));
    assert!(source.contains("#[repr(C, align(16))]\nstruct AlignedHostScalar<T>(T);"));
    assert!(!source.contains("std::ptr::from_ref(&alpha)"));
    assert!(!source.contains("std::ptr::from_ref(&one)"));
    assert!(source.contains("linalg_householder_explicit_v"));

    let from_factors = source_section(
        &source,
        "fn compact_qr_from_factors_typed",
        "fn compact_qr_append_typed",
    );
    assert!(from_factors.contains("gemm_nn_typed"));
    assert!(from_factors.contains("assemble_from_factors_typed"));
    assert!(!from_factors.contains("\n    qr_typed("));
    assert!(!from_factors.contains("download_tensor"));
}

#[test]
fn compact_householder_forward_q_truncates_reflectors_while_append_keeps_all() {
    let source = linalg_source();

    let q_cols = source_section(
        &source,
        "fn compact_qr_q_columns_typed",
        "fn compact_qr_r_typed",
    );
    for needle in [
        "let (m, _, k) = compact_qr_state_dims(backend, packed, coeff, op)?;",
        "let reflector_count = forward_q_reflector_count(k, end);",
        "apply_householder_reflectors_typed(backend, packed, coeff, reflector_count, &mut q, false, op)?;",
        "if options.gauge == QrGauge::PositiveDiagonal && start < k && start < end",
        "compact_qr_r_typed(backend, packed, coeff, QrOptions::default(), op)?",
        "T::apply_positive_qr_gauge(backend, &mut q, &mut r, start, op)?;",
    ] {
        assert!(
            contains_ignoring_whitespace(q_cols, needle),
            "compact_qr_q_columns_typed must truncate forward reflectors and preserve gauge: missing {needle}"
        );
    }
    assert_before(
        q_cols,
        "compact_qr_state_dims(backend, packed, coeff, op)?;",
        "initialize_q_columns_typed",
    );

    let state_dims = source_section(
        &source,
        "fn ensure_cuda_domain_metadata",
        "fn compact_qr_q_columns_typed",
    );
    for needle in [
        "buffer.allocation_domain() != Some(expected_domain)",
        "ensure_cuda_domain_typed(backend, op, packed)?;",
        "ensure_cuda_domain_typed(backend, op, coeff)?;",
    ] {
        assert!(
            contains_ignoring_whitespace(state_dims, needle),
            "compact_qr_state_dims must validate CUDA allocation domain metadata: missing {needle}"
        );
    }

    let append = source_section(
        &source,
        "fn compact_qr_append_typed",
        "fn compact_qr_state_dims",
    );
    assert!(
        contains_ignoring_whitespace(
            append,
            "apply_householder_reflectors_typed(backend, packed, coeff, k, &mut transformed, true, op)?;"
        ),
        "compact_qr_append_typed must keep all k reflectors for the adjoint path"
    );

    let apply = source_section(
        &source,
        "fn apply_householder_reflectors_typed",
        "fn geqrf_trailing_typed",
    );
    for needle in [
        "if reflector_count > k",
        "if reflector_count == 0 || columns == 0",
        "let v = build_explicit_v(backend, packed, reflector_count, op)?;",
        "let t = raw.alloc_output::<T>(&[reflector_count, reflector_count])?;",
        "let w = raw.alloc_output::<T>(&[reflector_count, columns])?;",
        "let w2 = raw.alloc_output::<T>(&[reflector_count, columns])?;",
        ".larft_buffer_size(T::DATA_TYPE, m_i64, r_i64, v_ptr, m_i64, coeff_ptr, t_ptr, r_i64, op,)",
        ".larft(T::DATA_TYPE, m_i64, r_i64, v_ptr, m_i64, coeff_ptr, t_ptr, r_i64,",
    ] {
        assert!(
            contains_ignoring_whitespace(apply, needle),
            "apply_householder_reflectors_typed must size V/T/W/LARFT to reflector_count: missing {needle}"
        );
    }
}

#[test]
fn compact_householder_r_extracts_directly_from_packed_without_slicing() {
    let source = linalg_source();
    let r_fn = source_section(&source, "fn compact_qr_r_typed", "fn compact_qr_typed");
    assert!(
        contains_ignoring_whitespace(r_fn, "backend.linalg_extract_r(packed, &r, op)?;"),
        "compact_qr_r_typed must extract R directly via linalg_extract_r"
    );
    assert!(
        !r_fn.contains("linalg_slice"),
        "compact_qr_r_typed must not materialize a sliced intermediate copy"
    );
    assert!(
        !r_fn.contains("linalg_triangular"),
        "compact_qr_r_typed must not run a second triangular pass after slicing"
    );
}

#[test]
fn qr_options_routes_owned_read_and_typed_surfaces_through_backend_hooks() {
    let backend = read_workspace_source("tenferro-linalg/src/provider.rs");
    assert!(backend.contains("fn qr_with_options_read("));
    let tensor_ext = tensor_ext_source();
    assert!(tensor_ext.contains("backend.qr_with_options_read("));
    assert!(!tensor_ext.contains("apply_qr_gauge"));
    let gpu = gpu_mod_source();
    assert!(gpu.contains("fn qr_with_options("));
    assert!(gpu.contains("fn qr_with_options_read("));
    let extension = extension_source();
    let cuda_admission = source_section(
        &extension,
        "if type_id == std::any::TypeId::of::<tenferro_gpu::cuda::CudaEngine>()",
        "false\n}",
    );
    assert!(!cuda_admission.contains("HouseholderQrFactor"));
}

#[test]
fn tenferro_gpu_no_longer_owns_linalg_specific_ffi_or_kernels() {
    let cuda_mod = read_workspace_source("tenferro-gpu/src/cuda/structural.rs");
    for needle in ["CudaLinalgHandles", "linalg_handles", "cusolver", "cublas"] {
        assert!(
            !cuda_mod.contains(needle),
            "CudaEngine should not expose linalg-specific state: found {needle}"
        );
    }
}

#[test]
fn linalg_ad_rules_use_internal_ops_conjugation_helpers() {
    let source = read_workspace_source("tenferro-linalg/src/ad/rules/mod.rs");
    for needle in [
        "fn is_real_dtype",
        "fn conjugate_primal_if_dtype_complex",
        "fn conjugate_linear_if_dtype_complex",
    ] {
        assert!(
            !source.contains(needle),
            "linalg AD should import canonical helper instead of redefining {needle}"
        );
    }
}

#[test]
fn gpu_lu_outputs_are_not_rebuilt_by_host_roundtrip() {
    let source = linalg_source();
    let lu_source = source_section(&source, "fn lu_typed", "fn svd_typed");
    let banned = [
        "download_device_tensor(backend.runtime(), &work, OP)",
        "build_lu_outputs_host(&host_lu",
        "upload_host_tensor(backend.runtime(), p)",
        "upload_host_tensor(backend.runtime(), l)",
        "upload_host_tensor(backend.runtime(), u)",
        "upload_host_tensor(backend.runtime(), parity)",
    ];

    let mut violations = Vec::new();
    for needle in banned {
        if lu_source.contains(needle) {
            violations.push(format!("gpu/linalg.rs lu_typed contains {needle}"));
        }
    }

    assert!(
        violations.is_empty(),
        "GPU LU must not rebuild P/L/U/parity through a full device-to-host-to-device roundtrip:\n{}",
        violations.join("\n")
    );
}

#[test]
fn gpu_triangular_solve_batched_offsets_use_checked_arithmetic() {
    let source = linalg_source();
    let triangular = source_section(&source, "fn triangular_solve_typed_with_op", "fn lu_typed");

    for needle in [
        "checked_mul_usize(op, \"triangular matrix stride\", n, n)",
        "checked_mul_usize(op, \"triangular rhs stride\", rows, cols)",
        "checked_batch_offset(op, \"triangular matrix batch offset\", batch, a_stride)",
        "checked_batch_offset(op, \"triangular rhs batch offset\", batch, out_stride)",
    ] {
        assert!(
            triangular.contains(needle),
            "triangular_solve_typed_with_op should use checked arithmetic: missing {needle}"
        );
    }
}

#[test]
fn gpu_linalg_batched_pointer_offsets_use_checked_arithmetic_contract() {
    let source = linalg_source();

    assert!(
        !source.contains("batch *"),
        "GPU batched linalg pointer offsets must go through checked_batch_offset"
    );
    for banned in [
        "let matrix_stride = n * n",
        "let matrix_stride = m * n",
        "let a_stride = m * n",
        "let u_stride = m * k",
        "let vt_stride = k * n",
        "let v_stride = n * k",
        "let q_stride = m * k",
    ] {
        assert!(
            !source.contains(banned),
            "GPU linalg stride products must use checked_mul_usize: found {banned}"
        );
    }
}

#[test]
fn gpu_zero_sized_lu_returns_identity_before_extraction() {
    let source = linalg_source();
    let lu = source_section(&source, "fn lu_typed", "fn lu_factor_typed");
    let empty = source_section(lu, "if has_zero_dim(input.shape())", "lu_factor_typed(");
    assert_before(empty, "raw.tensor(input)?;", "raw.alloc_output");
    assert_before(
        empty,
        "let p = upload_identity_stack::<T>(backend, &p_shape, OP)?;",
        "return Ok((p, l, u, parity));",
    );
    assert_before(
        lu,
        "return Ok((p, l, u, parity));",
        "build_lu_outputs_device(",
    );
}

#[test]
fn gpu_zero_sized_lu_factor_parity_is_filled_on_device() {
    let source = linalg_source();
    let zero_lu = source_section(
        &source,
        "fn zero_sized_lu_factor_pair",
        "fn matrix_slice_config",
    );
    let factor = source_section(
        &source,
        "fn lu_factor_typed",
        "fn lu_factor_for_solve_typed",
    );
    for needle in [
        "upload_host_tensor",
        "vec![T::one()",
        "TypedTensor::from_vec_col_major",
    ] {
        assert!(
            !zero_lu.contains(needle),
            "zero-sized GPU LU factor outputs should not build host tensors: found {needle}"
        );
    }

    assert!(
        factor.contains("fill_one_device_tensor(backend, &input.shape()[2..], \"lu_factor\")?"),
        "zero-sized GPU LU factor parity should be initialized by a device fill helper"
    );
    assert!(
        source.contains("linalg_fill_one"),
        "the one-fill auxiliary should serve the scalar and empty-shape fast paths"
    );
}

#[test]
fn gpu_solve_uses_packed_lu_without_public_lu_materialization() {
    let source = linalg_source();
    let solve_source = source_section(&source, "pub(super) fn solve", "fn cholesky_typed");
    let banned = [
        "let outputs = lu(backend, a)?;",
        "let p = &outputs[0];",
        "let l = &outputs[1];",
        "let u = &outputs[2];",
        "matmul_preserve_trailing_batch(backend, p, &rhs)?",
    ];

    let mut violations = Vec::new();
    for needle in banned {
        if solve_source.contains(needle) {
            violations.push(format!("gpu/linalg.rs solve contains {needle}"));
        }
    }

    assert!(
        violations.is_empty(),
        "GPU solve must consume packed LU factors directly instead of materializing public P/L/U outputs:\n{}",
        violations.join("\n")
    );
    assert!(
        solve_source.contains("lu_factor_for_solve("),
        "GPU solve should factor into packed LU with pivots"
    );
    assert!(
        solve_source.contains("lu_solve_prepared("),
        "GPU solve should use the prepared LU solve path"
    );
}

#[test]
fn cuda_rrqr_has_no_payload_download_or_cpu_fallback() {
    let source = read_workspace_source("tenferro-linalg/src/gpu/linalg/rank_revealing_qr.rs");
    assert_eq!(
        source.matches("download_tensor(").count(),
        1,
        "RRQR may download only its bounded provider-status vector"
    );
    assert_eq!(
        source.matches("host_data()").count(),
        1,
        "only the downloaded provider-status tensor may use host_data"
    );
    for banned in ["CpuEngine", "CubeCount::new_single"] {
        assert!(
            !source.contains(banned),
            "CUDA RRQR must not use payload host access, CPU fallback, or a single-worker launch: {banned}"
        );
    }
    assert!(source.contains("download_tensor(backend.runtime(), &status_tensor)"));
    assert!(source.contains("rank remain device-resident"));
}

#[test]
fn cuda_linalg_overrides_svd_read_with_backend_canonicalization() {
    let source = gpu_mod_source();
    let helper_source = source_section(
        &source,
        "fn svd_read_with_driver",
        "fn svd_values_read_with_driver",
    );
    for needle in [
        "session.to_contiguous_view(&view)?",
        "let input = Tensor::from_typed::<f64>(compact);",
        "linalg::svd(session, &input, driver)",
    ] {
        assert!(
            helper_source.contains(needle),
            "CUDA svd_read should canonicalize borrowed GPU views on the backend: missing {needle}"
        );
    }

    let svd_read_source = source_section(&source, "fn svd_read(", "fn svd_with_options_read");
    assert!(
        svd_read_source.contains("svd_read_with_driver(self, input, SvdDriver::Auto)"),
        "CUDA svd_read should keep the default driver policy"
    );
    let with_options_source = source_section(&source, "fn svd_with_options_read", "fn qr");
    for needle in [
        "svd_read_with_driver(self, input, options.driver)",
        "outputs.gauge(|outputs| apply_svd_gauge(options.gauge, outputs))",
    ] {
        assert!(
            with_options_source.contains(needle),
            "CUDA svd_with_options_read should forward the driver and apply the gauge: missing {needle}"
        );
    }

    let values_read_source = source_section(&source, "fn svd_values_read(", "fn qr(");
    for needle in [
        "svd_values_read_with_driver(self, input, SvdDriver::Auto)",
        "svd_values_read_with_driver(self, input, driver)",
    ] {
        assert!(
            values_read_source.contains(needle),
            "CUDA values-only read hooks should share the driver-carrying helper: missing {needle}"
        );
    }
}

#[test]
fn cuda_linalg_overrides_qr_read_with_backend_canonicalization() {
    let source = gpu_mod_source();
    let qr_read_source = source_section(&source, "fn qr_read", "fn eigh");

    for needle in [
        "self.to_contiguous_view(&view)?",
        "let input = Tensor::from_typed::<f64>(compact);",
        "self.qr(&input)",
    ] {
        assert!(
            qr_read_source.contains(needle),
            "CUDA qr_read should canonicalize borrowed GPU views on the backend: missing {needle}"
        );
    }
}

#[test]
fn cuda_linalg_overrides_eigh_read_with_backend_canonicalization() {
    let source = gpu_mod_source();
    let helper_source = source_section(
        &source,
        "fn eigh_read_with_driver",
        "fn eigh_values_read_with_driver",
    );
    for needle in [
        "session.to_contiguous_view(&view)?",
        "let input = Tensor::from_typed::<f64>(compact);",
        "linalg::eigh(session, &input, driver, batch_policy)",
    ] {
        assert!(
            helper_source.contains(needle),
            "CUDA eigh_read should canonicalize borrowed GPU views on the backend: missing {needle}"
        );
    }

    let eigh_read_source = source_section(&source, "fn eigh_read(", "fn eig_read");
    for needle in [
        "EighDriver::Auto",
        // The entries without options keep the permissive batch policy (#2616).
        "EighBatchPolicy::AllowPerMatrixFallback",
    ] {
        assert!(
            eigh_read_source.contains(needle),
            "CUDA eigh_read should keep the default driver and batch policy: missing {needle}"
        );
    }
    let with_options_source = source_section(&source, "fn eigh_with_options_read", "fn eigh_read(");
    for needle in [
        "eigh_read_with_driver(self, input, options.driver, options.batch_policy)",
        "outputs.gauge(|outputs| apply_eigh_gauge(options.gauge, outputs))",
    ] {
        assert!(
            with_options_source.contains(needle),
            "CUDA eigh_with_options_read should forward the driver and apply the gauge: missing {needle}"
        );
    }

    let values_read_source = source_section(&source, "fn eigh_values_read(", "fn eig(");
    for needle in [
        "eigh_values_read_with_driver(self, input, EighDriver::Auto)",
        "eigh_values_read_with_driver(self, input, driver)",
    ] {
        assert!(
            values_read_source.contains(needle),
            "CUDA values-only eigh read hooks should share the driver-carrying helper: missing {needle}"
        );
    }
}

#[test]
fn gpu_eigh_sends_every_batch_to_a_batched_routine() {
    let source = linalg_source();
    let eigh = source_section(&source, "fn eigh_typed", "fn eigh_values_typed");
    let eigh_values = source_section(
        &source,
        "fn eigh_values_typed",
        "fn build_lu_outputs_device",
    );

    assert!(
        !source.contains("CUSOLVER_SYEVJ_BATCHED_MAX_DIM"),
        "the batched Jacobi order guard was a performance knee, not a cuSOLVER \
         limit, and #1852 removed it; do not reintroduce it as a validity check"
    );
    for needle in [
        "enum CusolverEighRoutine",
        "fn select_eigh_driver(",
        "batch_policy: EighBatchPolicy,",
        "symbols_resolved: bool,",
        "let batched = batch_total > 1;",
        // A library without the batched entry point sends the batch to the loop (#2413)...
        "if batched && xsyev_batched_available(version, symbols_resolved) {",
        // ...unless the caller required the single launch, which is refused
        // with a typed error instead (#2616).
        "else if batched && batch_policy == EighBatchPolicy::RequireBatched {",
        "Err(required_batched_unavailable(version, symbols_resolved))",
        "CusolverEighRoutine::XsyevBatched",
        "CusolverEighRoutine::SyevjBatched",
    ] {
        assert!(
            source.contains(needle),
            "GPU eigh should encode the driver policy: missing {needle}"
        );
    }

    for section in [eigh, eigh_values] {
        for needle in [
            "let routine = select_eigh_driver(",
            "handles.cusolver().batched_eigh_symbols_resolved(),",
            "handles.cusolver().syevd_buffer_size(",
            "handles.cusolver().syevj_buffer_size(",
            "handles.cusolver().syevj_batched_buffer_size(",
            "handles.cusolver().xsyev_batched_buffer_size(",
            "handles.cusolver().syevd(",
            "handles.cusolver().syevj(",
            "handles.cusolver().syevj_batched(",
            "handles.cusolver().xsyev_batched(",
            // Either batched launch replaces the per-matrix loop entirely.
            "CusolverEighRoutine::SyevjBatched | CusolverEighRoutine::XsyevBatched => 0,",
            // The diagnostics label names the route that ran.
            "let call = routine.call_name();",
        ] {
            assert!(
                contains_ignoring_whitespace(section, needle),
                "GPU eigh driver path should contain {needle}"
            );
        }
    }

    for needle in [
        "Self::Syevd => \"cusolverDn*syevd\"",
        "Self::Syevj => \"cusolverDn*syevj\"",
        "Self::SyevjBatched => \"cusolverDn*syevjBatched\"",
        "Self::XsyevBatched => \"cusolverDnXsyevBatched\"",
    ] {
        assert!(
            source.contains(needle),
            "GPU eigh route label should contain {needle}"
        );
    }
}

#[test]
fn gpu_solver_info_checks_are_batched_outside_kernel_loops() {
    let source = linalg_source();

    for (start, end, info_name, call_name) in [
        (
            "fn cholesky_typed",
            "fn triangular_solve_typed",
            "let info = raw.alloc_output::<i32>(&[batch_total])?;",
            "raw.download_tensor::<i32>(&info, OP)?",
        ),
        (
            "fn svd_typed",
            "fn empty_svd_outputs",
            "let info = raw.alloc_output::<i32>(&[batch_total])?;",
            // `svd_typed` serves both the thin and the full variant, so its op
            // tag is a runtime binding rather than the module-level constant.
            "raw.download_tensor::<i32>(&info, op)?",
        ),
        (
            "fn svd_values_typed",
            "fn qr_typed",
            "let info = raw.alloc_output::<i32>(&[batch_total])?;",
            "raw.download_tensor::<i32>(&info, OP)?",
        ),
        (
            "fn eigh_typed",
            "fn build_lu_outputs_device",
            "let info = raw.alloc_output::<i32>(&[batch_total])?;",
            "raw.download_tensor::<i32>(&info, OP)?",
        ),
    ] {
        let section = source_section(&source, start, end);
        assert!(
            section.contains(info_name),
            "{start} should allocate one solver-info tensor for the whole batch"
        );
        assert!(
            section.contains(call_name),
            "{start} should check solver info once after the batch loop"
        );
        assert!(
            !section.contains("copy_device_to_host"),
            "{start} should not synchronize inside the per-batch loop"
        );
    }

    let qr = source_section(&source, "fn qr_typed", "fn eigh_typed");
    // cuSOLVER requires a valid `devInfo` pointer, so the batched tensors stay,
    // but forward QR never reads them: no host barrier on the default path.
    for needle in [
        "geqrf_info = raw.alloc_output::<i32>",
        "orgqr_info = raw.alloc_output::<i32>",
    ] {
        assert!(
            qr.contains(needle),
            "QR should keep one batched info tensor for cuSOLVER: missing {needle}"
        );
    }
    for banned in [
        "download_tensor::<i32>",
        "copy_device_to_host",
        "host_data()",
    ] {
        assert!(
            !qr.contains(banned),
            "forward QR must not read the vendor status flags: found {banned}"
        );
    }
}

#[test]
fn gpu_solve_paths_validate_residency_before_dtype_and_zero_fast_paths() {
    let source = linalg_source();
    let solve = source_section(
        &source,
        "pub(super) fn solve",
        "pub(super) fn lu_solve_prepared",
    );
    let lu_solve_prepared = source_section(
        &source,
        "pub(super) fn lu_solve_prepared",
        "fn cholesky_typed",
    );

    for needle in [
        "ensure_device_resident_tensor(OP, a)?",
        "ensure_device_resident_tensor(OP, b)?",
    ] {
        assert_before(solve, needle, "ensure_supported_linalg_pair(OP, a, b)?");
        assert_before(
            solve,
            needle,
            "if has_zero_dim(a.shape()) || has_zero_dim(b.shape())",
        );
    }

    for needle in [
        "ensure_device_resident_tensor(OP, a)?",
        "ensure_device_resident_tensor(OP, packed_lu)?",
        "ensure_device_resident_tensor(OP, pivots)?",
        "ensure_device_resident_tensor(OP, b)?",
    ] {
        assert_before(
            lu_solve_prepared,
            needle,
            "ensure_supported_linalg_pair(OP, a, b)?",
        );
        assert_before(
            lu_solve_prepared,
            needle,
            "ensure_supported_linalg_pair(OP, a, packed_lu)?",
        );
        assert_before(
            lu_solve_prepared,
            needle,
            "if !matches!(pivots.dtype(), DType::I32)",
        );
        assert_before(
            lu_solve_prepared,
            needle,
            "if has_zero_dim(a.shape()) || has_zero_dim(b.shape())",
        );
    }
}

#[test]
fn gpu_svd_batches_jacobi_in_one_solver_call() {
    let source = linalg_source();
    assert!(source.contains("const GESVDJ_BATCHED_MAX_DIM: usize = 32;"));
    assert!(source.contains("cusolverDn*gesvdjBatched"));
    for (start, end, call) in [
        (
            "fn svd_typed",
            "fn empty_svd_outputs",
            "run_gesvdj_batched(backend, input, true, op)",
        ),
        (
            "fn svd_values_typed",
            "fn qr_typed",
            "run_gesvdj_batched(backend, input, false, OP)",
        ),
    ] {
        let arm = source_section(
            source_section(&source, start, end),
            "CusolverSvdRoutine::GesvdjBatched =>",
            "CusolverSvdRoutine::Gesvdj =>",
        );
        assert!(
            contains_ignoring_whitespace(arm, call),
            "{start} must dispatch to {call}"
        );
        assert_eq!(
            arm.contains("T::copy_matrix_adjoint"),
            start == "fn svd_typed"
        );
    }
    let helper = source_section(&source, "fn run_gesvdj_batched", "fn svd_typed");
    let compact = helper.split_whitespace().collect::<String>();
    for needle in [
        "CusolverEigMode::NoVector",
        "if compute_vectors { input.shape() } else { &[1] }",
        "raw.alloc_output::<T>(vector_shape)",
        "handles.cusolver().gesvdj_batched_buffer_size(",
        "handles.cusolver().gesvdj_batched(",
        "raw.alloc_output::<i32>(&[batch_total])",
        "raw.download_tensor::<i32>(&info, op)",
        "check_solver_info(",
    ] {
        let count = if needle.contains("vector_shape") {
            2
        } else {
            1
        };
        assert_eq!(
            compact.matches(&needle.replace(' ', "")).count(),
            count,
            "batched Jacobi contract for {needle}"
        );
    }
    for banned in [
        "for batch in",
        "handles.cusolver().gesvdj(",
        "copy_matrix_adjoint",
    ] {
        assert!(
            !contains_ignoring_whitespace(helper, banned),
            "batched solver contains {banned}"
        );
    }
}

#[test]
fn gpu_svd_uses_per_dtype_default_driver_selection() {
    let source = linalg_source();
    let svd = source_section(&source, "fn svd_typed", "fn empty_svd_outputs");
    let svd_values = source_section(&source, "fn svd_values_typed", "fn qr_typed");
    let polar = read_workspace_source("tenferro-linalg/src/gpu/linalg/svd_polar.rs");
    assert!(svd.contains("svd_polar::svd_polar_typed(backend, input, full, true, op)"));
    assert!(svd_values.contains("svd_polar::svd_polar_typed(backend, input, false, false, OP)"));
    for needle in [
        "let jobz = if vectors {\n        CusolverEigMode::Vector\n    } else {\n        CusolverEigMode::NoVector\n    }",
        "let econ = i32::from(!full)",
        "handles.cusolver().gesvdp_buffer_size(",
        "handles.cusolver().gesvdp(",
        "host_ptr.byte_add(host_offset)",
        "raw.synchronize()",
    ] {
        assert!(
            contains_ignoring_whitespace(&polar, needle),
            "Xgesvdp contract missing {needle}"
        );
    }

    for needle in [
        "const AUTO_GESVDJ_MAX_DIM_F64: usize = 512",
        "const AUTO_GESVDJ_MAX_DIM_F32: usize = 64",
        "const AUTO_GESVDJ_MAX_DIM_C64: usize = 0",
        "const AUTO_GESVDJ_MAX_DIM_C32: usize = 0",
        "const FAST_GESVDJ_MAX_DIM_F64: usize = 1536",
        "const FAST_GESVDJ_MAX_DIM_F32: usize = 2048",
        "const FAST_GESVDJ_MAX_DIM_C64: usize = 0",
        "const FAST_GESVDJ_MAX_DIM_C32: usize = 0",
        "const XGESVDP_MAX_RELATIVE_ERROR: f64 = 1.0e-6",
        "enum CusolverSvdRoutine",
        "fn select_svd_driver(driver: SvdDriver, dtype: CudaDataType, m: usize, n: usize, batch_total: usize,) -> CusolverSvdRoutine",
        "SvdDriver::Jacobi => CusolverSvdRoutine::Gesvdj",
        "SvdDriver::QrBased => CusolverSvdRoutine::Gesvd",
        "SvdDriver::Polar => CusolverSvdRoutine::Xgesvdp",
        "SvdDriver::Auto => {",
        "SvdDriver::Fast => {",
        "svd_auto_gesvdj_max_dim(dtype)",
        "svd_fast_gesvdj_max_dim(dtype)",
        "if max_dim > 0 && m <= max_dim && n <= max_dim",
    ] {
        assert!(
            contains_ignoring_whitespace(&source, needle),
            "GPU SVD should encode per-dtype default driver selection: missing {needle}"
        );
    }

    // The polar driver's h_err_sigma rejection is covered behaviourally by the
    // svd_auto guard tests (single-precision rank-deficient and mixed-scale
    // batched), so the source contract only pins the selection policy here.
    for (section, op_tag) in [(svd, "op"), (svd_values, "OP")] {
        for needle in [
            "match select_svd_driver(driver, T::DATA_TYPE, m, n, batch_total)".to_string(),
            "CusolverSvdRoutine::Gesvdj".to_string(),
            "CusolverSvdRoutine::Gesvd".to_string(),
            "handles.cusolver().gesvdj(".to_string(),
            "handles.cusolver().gesvd(".to_string(),
            format!("check_solver_info({op_tag}, \"cusolverDn*gesvdj\""),
            format!("check_solver_info({op_tag}, \"cusolverDn*gesvd\""),
        ] {
            assert!(
                contains_ignoring_whitespace(section, &needle),
                "GPU SVD driver path should contain {needle}"
            );
        }
    }

    for needle in [
        "let u = raw.alloc_output::<T>(&u_shape)?;",
        "let v = raw.alloc_output::<T>(&v_shape)?;",
        "CusolverEigMode::NoVector",
        "batch_u",
        "batch_v",
    ] {
        assert!(
            svd_values.contains(needle),
            "values-only gesvdj should pass scratch U/V buffers like JAX: missing {needle}"
        );
    }

    for needle in [
        "T::copy_matrix_adjoint(backend, &v, &vt_shape, op)",
        "copy_matrix_adjoint_real",
        "copy_matrix_adjoint_complex",
    ] {
        assert!(
            source.contains(needle),
            "GPU SVD should materialize gesvdj V^H on CUDA without a host roundtrip: missing {needle}"
        );
    }
    assert!(
        !source.contains("runtime_typed_tensor::transpose"),
        "GPU SVD should not route gesvdj V-to-VT conversion through borrowed-view typed helpers"
    );

    assert!(
        source.contains("linalg_matrix_adjoint"),
        "the V-to-VT copy should be the catalogue's matrix adjoint"
    );

    for needle in [
        "let transpose_for_gesvd = m < n;",
        "T::copy_matrix_adjoint(backend, input, &work_shape, op)?",
        "handles.cusolver().gesvd_buffer_size(",
        "gesvd_m_i32",
        "gesvd_n_i32",
        "T::copy_matrix_adjoint(backend, &gesvd_vt, &u_shape, op)?",
        "T::copy_matrix_adjoint(backend, &gesvd_u, &vt_shape, op)?",
    ] {
        assert!(
            contains_ignoring_whitespace(svd, needle),
            "wide factor gesvd should solve the device adjoint and map factors back: missing {needle}"
        );
    }
    for needle in [
        "let (gesvd_m, gesvd_n) = if m < n { (n, m) } else { (m, n) }",
        "T::copy_matrix_adjoint(backend, input, &work_shape, OP)?",
        "handles.cusolver().gesvd_buffer_size(",
        "gesvd_m_i32",
        "gesvd_n_i32",
    ] {
        assert!(
            contains_ignoring_whitespace(svd_values, needle),
            "wide values-only gesvd should solve the device adjoint: missing {needle}"
        );
    }
    // The wide gesvd orientation must never download factor data (u/s/v) to
    // the host. The only host read is the solver `i32` info diagnostic via
    // the raw-session `download_tensor::<i32>`; factor-dtype downloads are
    // banned.
    for banned in [
        "download_tensor::<T>",
        "download_tensor::<<T as LinalgScalar>::Real>",
        "download_typed_tensor",
    ] {
        assert!(
            !svd.contains(banned) && !svd_values.contains(banned),
            "wide gesvd orientation must not download factor data: found {banned}"
        );
    }
}

#[test]
fn gpu_eigh_values_uses_cusolver_no_vector_mode() {
    let source = linalg_source();
    let gpu_mod = gpu_mod_source();

    assert!(
        source.contains("pub(super) fn eigh_values"),
        "GPU linalg should expose an internal eigh_values hook"
    );
    assert!(
        source.contains("CusolverEigMode::NoVector"),
        "GPU eigvalsh should use cuSOLVER values-only mode"
    );
    assert!(
        gpu_mod.contains("fn eigh_values"),
        "CUDA linalg backend should override eigh_values"
    );
}

#[test]
fn gpu_triangular_solve_uses_batched_cublas_when_batching_is_present() {
    let source = linalg_source();
    let triangular = source_section(&source, "fn triangular_solve_typed_with_op", "fn lu_typed");

    assert!(
        triangular.contains("trsm_batched"),
        "GPU triangular_solve should use the batched entry point for batched inputs"
    );
}

#[test]
fn gpu_linalg_zero_dim_fast_paths_validate_residency_before_allocating_outputs() {
    let source = linalg_source();

    // Every op validates input residency before the zero-dim allocation fast
    // path. The guard is either the standalone typed residency check before
    // `if has_zero_dim` (LU path) or a `raw.tensor(input)?` residency probe
    // inside the `with_raw` fast-path closure before `raw.alloc_output`.
    for (start, end, check, later) in [
        (
            "fn cholesky_typed",
            "fn triangular_solve_typed",
            "raw.tensor(input)?;",
            "raw.alloc_output",
        ),
        (
            "fn lu_factor_core",
            "fn lu_solve_prepared_typed",
            "ensure_device_resident_typed(op, input)?;",
            "if has_zero_dim",
        ),
        // SVD's zero-dim contract is split across two functions: `svd_typed`
        // must reach the fast path before any allocation, and the fast path
        // itself probes residency before allocating.
        (
            "fn svd_typed",
            "fn empty_svd_outputs",
            "ensure_device_resident_typed(op, input)?;",
            "if has_zero_dim",
        ),
        (
            "fn empty_svd_outputs",
            "fn upload_identity_stack",
            "raw.tensor(input)?;",
            "raw.alloc_output",
        ),
        (
            "fn qr_typed",
            "fn eigh_typed",
            "ensure_device_resident_typed(OP, input)?;",
            "if has_zero_dim",
        ),
        (
            "fn eigh_typed",
            "fn eigh_values_typed",
            "ensure_device_resident_typed(OP, input)?;",
            "if has_zero_dim",
        ),
    ] {
        let section = source_section(&source, start, end);
        assert_before(section, check, later);
    }

    let triangular = source_section(&source, "fn triangular_solve_typed_with_op", "fn lu_typed");
    // The standalone residency guards run before the fast path flag is
    // computed, and the raw-session fast path re-probes residency via
    // `raw.tensor` before allocating the empty output.
    assert_before(
        triangular,
        "ensure_device_resident_typed(op, a)?;",
        "let zero_dim = has_zero_dim(a.shape()) || has_zero_dim(b.shape());",
    );
    assert_before(
        triangular,
        "ensure_device_resident_typed(op, b)?;",
        "let zero_dim = has_zero_dim(a.shape()) || has_zero_dim(b.shape());",
    );
    assert_before(triangular, "raw.tensor(a)?;", "raw.alloc_output");

    let solve = source_section(&source, "pub(super) fn solve", "fn cholesky_typed");
    assert_before(
        solve,
        "ensure_supported_linalg_pair(OP, a, b)?;",
        "if has_zero_dim",
    );
    assert_before(
        solve,
        "ensure_device_resident_tensor(OP, a)?;",
        "if has_zero_dim",
    );
    assert_before(
        solve,
        "ensure_device_resident_tensor(OP, b)?;",
        "if has_zero_dim",
    );
    assert!(
        solve.contains("zero_like_linalg_device_tensor(backend, b, OP)"),
        "GPU solve zero-dim fast path should allocate the result on the GPU"
    );
    assert!(
        !source.contains("fn zeros_like_tensor"),
        "GPU linalg should not build host zero tensors for device fast paths"
    );
}

#[test]
fn gpu_solve_skips_the_singularity_scan_and_solver_status_readback() {
    let source = linalg_source();

    for removed in [
        "fn validate_nonsingular_gpu",
        "fn diagonal_magnitude",
        "fn host_min_max_magnitudes",
        "fn host_pair",
        "fn singularity_tolerance",
    ] {
        assert!(
            !source.contains(removed),
            "the CUDA solve path must not keep a per-call singularity scan: found {removed}"
        );
    }

    let solve = source_section(&source, "pub(super) fn solve", "fn cholesky_typed");
    assert!(
        solve.contains("lu_factor_for_solve(backend, a)?"),
        "GPU solve should use the no-check factor path"
    );
    assert!(
        !solve.contains("build_lu_parity_device"),
        "GPU solve should not materialize the LU permutation parity"
    );

    let factor = source_section(&source, "fn lu_factor_for_solve_typed", "fn lu_factor_core");
    assert!(
        factor.contains("lu_factor_core(backend, input, op, false)"),
        "GPU solve should call the factorization with the status check disabled"
    );

    let core = source_section(&source, "fn lu_factor_core", "fn lu_solve_prepared_typed");
    assert!(
        core.contains("if check_status {"),
        "only the public LU factorization should gate the solver-status download"
    );
    let status = source_section(core, "if check_status {", "Ok((work, pivots))");
    assert!(
        status.contains("raw.download_tensor::<i32>(&info, op)?"),
        "the gated public LU path should still read the solver status"
    );
}

#[test]
fn gpu_lu_shape_extent_k_is_runtime_not_compile_time_specialized() {
    // The LU extraction is the catalogue's `lu_extract_outputs`, whose extent `k` is a launch
    // parameter rather than a specialization of the kernel.
    let source = linalg_source();
    assert!(
        source.contains("linalg_lu_extract_outputs"),
        "the LU outputs should come from the catalogue auxiliary"
    );
}

#[test]
fn cuda_linalg_overrides_cholesky_read_with_backend_canonicalization() {
    let source = gpu_mod_source();
    let cholesky_read_source = source_section(&source, "fn cholesky_read", "fn lu_read");

    for needle in [
        "self.to_contiguous_view(&view)?",
        "let input = Tensor::from_typed::<f64>(compact);",
        "self.cholesky(&input)",
    ] {
        assert!(
            cholesky_read_source.contains(needle),
            "CUDA cholesky_read should canonicalize borrowed GPU views on the backend: missing {needle}"
        );
    }
}

#[test]
fn cuda_linalg_overrides_lu_read_with_backend_canonicalization() {
    let source = gpu_mod_source();
    let lu_read_source = source_section(&source, "fn lu_read", "fn full_piv_lu_read");

    for needle in [
        "self.to_contiguous_view(&view)?",
        "let input = Tensor::from_typed::<f64>(compact);",
        "self.lu(&input)",
    ] {
        assert!(
            lu_read_source.contains(needle),
            "CUDA lu_read should canonicalize borrowed GPU views on the backend: missing {needle}"
        );
    }
}

#[test]
fn cuda_linalg_overrides_full_piv_lu_read_with_backend_canonicalization() {
    let source = gpu_mod_source();
    let full_piv_lu_read_source = source_section(&source, "fn full_piv_lu_read", "fn eig_read");

    for needle in [
        "self.to_contiguous_view(&view)?",
        "let input = Tensor::from_typed::<f64>(compact);",
        "self.full_piv_lu(&input)",
    ] {
        assert!(
            full_piv_lu_read_source.contains(needle),
            "CUDA full_piv_lu_read should canonicalize borrowed GPU views on the backend: missing {needle}"
        );
    }
}

#[test]
fn cuda_linalg_overrides_eig_read_with_backend_canonicalization() {
    let source = gpu_mod_source();
    let eig_read_source = source_section(&source, "fn eig_read", "fn eigh_values");

    for needle in [
        "self.to_contiguous_view(&view)?",
        "let input = Tensor::from_typed::<f64>(compact);",
        "self.eig(&input)",
    ] {
        assert!(
            eig_read_source.contains(needle),
            "CUDA eig_read should canonicalize borrowed GPU views on the backend: missing {needle}"
        );
    }
}

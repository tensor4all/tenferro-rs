#![cfg(feature = "autodiff")]

use std::{fs, path::Path};

use tenferro_linalg::{
    all_linalg_ad_support, linalg_ad_support, LinalgAdOpKind, LinalgAdRoute, LinalgAdRuleSupport,
};

fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("tenferro-linalg should live inside workspace/crates")
}

#[test]
fn linalg_ad_support_manifest_covers_all_dispatch_arms_in_order() {
    let expected = [
        LinalgAdOpKind::Cholesky,
        LinalgAdOpKind::Lu,
        LinalgAdOpKind::LuFactor,
        LinalgAdOpKind::SignDetFromLuFactor,
        LinalgAdOpKind::LogAbsDetFromLuFactor,
        LinalgAdOpKind::LuSolvePrepared,
        LinalgAdOpKind::FullPivLu,
        LinalgAdOpKind::FullPivLuSolve,
        LinalgAdOpKind::Svd,
        LinalgAdOpKind::SvdVals,
        LinalgAdOpKind::Qr,
        LinalgAdOpKind::Eigh,
        LinalgAdOpKind::EighVals,
        LinalgAdOpKind::Eig,
        LinalgAdOpKind::EigVals,
        LinalgAdOpKind::TriangularSolve,
        LinalgAdOpKind::SvdFull,
        LinalgAdOpKind::HouseholderQrFactor,
        LinalgAdOpKind::HouseholderQrFromFactors,
        LinalgAdOpKind::HouseholderQrAppend,
        LinalgAdOpKind::HouseholderQrR,
        LinalgAdOpKind::HouseholderQrQColumns,
        LinalgAdOpKind::HouseholderQrThinQ,
        LinalgAdOpKind::HouseholderQrAppendTangent,
        LinalgAdOpKind::HouseholderQrSplitTangent,
        LinalgAdOpKind::RankRevealingQr,
    ];

    let manifest = all_linalg_ad_support();
    assert_eq!(manifest.len(), LinalgAdOpKind::COUNT);
    assert_eq!(manifest.len(), expected.len());

    for (index, &kind) in expected.iter().enumerate() {
        let entry = linalg_ad_support(kind);
        assert_eq!(entry.kind, kind);
        assert_eq!(manifest[index], *entry);
        for (output_index, output) in entry.outputs.iter().enumerate() {
            assert_eq!(output.index, output_index);
        }
    }
}

#[test]
fn rank_revealing_qr_is_explicitly_unsupported_for_ad() {
    let entry = linalg_ad_support(LinalgAdOpKind::RankRevealingQr);
    assert_eq!(entry.jvp.status, LinalgAdRuleSupport::Unsupported);
    assert_eq!(entry.vjp.status, LinalgAdRuleSupport::Unsupported);
    for output in entry.outputs {
        assert_eq!(output.status, LinalgAdRuleSupport::Unsupported);
    }
}

#[test]
fn incremental_householder_qr_is_oracle_backed_via_linearize() {
    for kind in [
        LinalgAdOpKind::HouseholderQrFactor,
        LinalgAdOpKind::HouseholderQrFromFactors,
        LinalgAdOpKind::HouseholderQrAppend,
        LinalgAdOpKind::HouseholderQrR,
        LinalgAdOpKind::HouseholderQrQColumns,
    ] {
        let entry = linalg_ad_support(kind);
        assert_eq!(entry.jvp.status, LinalgAdRuleSupport::SupportedViaLinearize);
        assert_eq!(entry.vjp.status, LinalgAdRuleSupport::SupportedViaLinearize);
        assert_eq!(entry.vjp.route, LinalgAdRoute::LinearizeThenTranspose);
    }
    for kind in [
        LinalgAdOpKind::HouseholderQrFactor,
        LinalgAdOpKind::HouseholderQrFromFactors,
        LinalgAdOpKind::HouseholderQrAppend,
    ] {
        let entry = linalg_ad_support(kind);
        assert_output_status(entry, "packed", LinalgAdRuleSupport::SupportedViaLinearize);
        assert_output_status(entry, "coeff", LinalgAdRuleSupport::NonDifferentiable);
    }
    let residual = linalg_ad_support(LinalgAdOpKind::HouseholderQrThinQ);
    assert_eq!(residual.jvp.status, LinalgAdRuleSupport::Unsupported);
    assert_eq!(residual.vjp.status, LinalgAdRuleSupport::Unsupported);
}

#[test]
fn linalg_ad_support_manifest_marks_partial_decomposition_outputs() {
    let lu = linalg_ad_support(LinalgAdOpKind::Lu);
    assert_eq!(lu.linearize, LinalgAdRuleSupport::PartiallySupported);
    assert_eq!(lu.transpose, LinalgAdRuleSupport::Unsupported);
    assert_output_status(lu, "p", LinalgAdRuleSupport::NonDifferentiable);
    assert_output_status(lu, "l", LinalgAdRuleSupport::SupportedViaLinearize);
    assert_output_status(lu, "u", LinalgAdRuleSupport::SupportedViaLinearize);
    assert_output_status(lu, "parity", LinalgAdRuleSupport::NonDifferentiable);

    let lu_factor = linalg_ad_support(LinalgAdOpKind::LuFactor);
    assert_eq!(lu_factor.linearize, LinalgAdRuleSupport::Unsupported);
    assert_output_status(lu_factor, "packed_lu", LinalgAdRuleSupport::Unsupported);
    assert_output_status(lu_factor, "pivots", LinalgAdRuleSupport::NonDifferentiable);
    assert_output_status(lu_factor, "parity", LinalgAdRuleSupport::NonDifferentiable);

    let signdet = linalg_ad_support(LinalgAdOpKind::SignDetFromLuFactor);
    assert_eq!(
        signdet.linearize,
        LinalgAdRuleSupport::SupportedViaLinearize
    );
    assert_output_status(signdet, "sign", LinalgAdRuleSupport::SupportedViaLinearize);

    let logabsdet = linalg_ad_support(LinalgAdOpKind::LogAbsDetFromLuFactor);
    assert_eq!(
        logabsdet.linearize,
        LinalgAdRuleSupport::SupportedViaLinearize
    );
    assert_output_status(
        logabsdet,
        "logabsdet",
        LinalgAdRuleSupport::SupportedViaLinearize,
    );

    let eig = linalg_ad_support(LinalgAdOpKind::Eig);
    assert_eq!(eig.linearize, LinalgAdRuleSupport::PartiallySupported);
    assert_output_status(
        eig,
        "eigenvalues",
        LinalgAdRuleSupport::SupportedViaLinearize,
    );
    assert_output_status(eig, "eigenvectors", LinalgAdRuleSupport::Unsupported);
}

#[test]
fn linalg_ad_support_manifest_marks_full_svd_unsupported() {
    let svd_full = linalg_ad_support(LinalgAdOpKind::SvdFull);
    assert_eq!(svd_full.linearize, LinalgAdRuleSupport::Unsupported);
    assert_eq!(svd_full.transpose, LinalgAdRuleSupport::Unsupported);
    assert_eq!(svd_full.jvp.status, LinalgAdRuleSupport::Unsupported);
    assert_eq!(svd_full.vjp.status, LinalgAdRuleSupport::Unsupported);
    assert_output_status(svd_full, "u", LinalgAdRuleSupport::Unsupported);
    assert_output_status(
        svd_full,
        "singular_values",
        LinalgAdRuleSupport::Unsupported,
    );
    assert_output_status(svd_full, "vt", LinalgAdRuleSupport::Unsupported);
}

#[test]
fn linalg_ad_support_manifest_marks_vector_outputs_explicitly() {
    let qr = linalg_ad_support(LinalgAdOpKind::Qr);
    assert_eq!(qr.linearize, LinalgAdRuleSupport::SupportedViaLinearize);
    assert_eq!(qr.transpose, LinalgAdRuleSupport::Unsupported);
    assert_output_status(qr, "q", LinalgAdRuleSupport::SupportedViaLinearize);
    assert_output_status(qr, "r", LinalgAdRuleSupport::SupportedViaLinearize);

    let svd = linalg_ad_support(LinalgAdOpKind::Svd);
    assert_eq!(svd.linearize, LinalgAdRuleSupport::SupportedViaLinearize);
    assert_output_status(svd, "u", LinalgAdRuleSupport::SupportedViaLinearize);
    assert_output_status(
        svd,
        "singular_values",
        LinalgAdRuleSupport::SupportedViaLinearize,
    );
    assert_output_status(svd, "vt", LinalgAdRuleSupport::SupportedViaLinearize);

    let eigh = linalg_ad_support(LinalgAdOpKind::Eigh);
    assert_eq!(eigh.linearize, LinalgAdRuleSupport::SupportedViaLinearize);
    assert_eq!(eigh.transpose, LinalgAdRuleSupport::Unsupported);
    assert_output_status(
        eigh,
        "eigenvalues",
        LinalgAdRuleSupport::SupportedViaLinearize,
    );
    assert_output_status(
        eigh,
        "eigenvectors",
        LinalgAdRuleSupport::SupportedViaLinearize,
    );
}

#[test]
fn linalg_ad_support_manifest_marks_values_only_rules_finite_diff_backed() {
    let svd_vals = linalg_ad_support(LinalgAdOpKind::SvdVals);
    assert_eq!(
        svd_vals.linearize,
        LinalgAdRuleSupport::SupportedViaLinearize
    );
    assert_output_status(
        svd_vals,
        "singular_values",
        LinalgAdRuleSupport::SupportedViaLinearize,
    );

    let eigh_vals = linalg_ad_support(LinalgAdOpKind::EighVals);
    assert_eq!(
        eigh_vals.linearize,
        LinalgAdRuleSupport::SupportedViaLinearize
    );
    assert_eq!(eigh_vals.transpose, LinalgAdRuleSupport::Unsupported);
    assert_output_status(
        eigh_vals,
        "eigenvalues",
        LinalgAdRuleSupport::SupportedViaLinearize,
    );

    let eig_vals = linalg_ad_support(LinalgAdOpKind::EigVals);
    assert_eq!(
        eig_vals.linearize,
        LinalgAdRuleSupport::SupportedViaLinearize
    );
    assert_output_status(
        eig_vals,
        "eigenvalues",
        LinalgAdRuleSupport::SupportedViaLinearize,
    );
}

#[test]
fn linalg_ad_support_manifest_separates_user_modes_from_rule_routes() {
    let svd = linalg_ad_support(LinalgAdOpKind::Svd);
    assert_eq!(svd.jvp.status, LinalgAdRuleSupport::SupportedViaLinearize);
    assert_eq!(svd.jvp.route, LinalgAdRoute::Linearize);
    assert_eq!(svd.vjp.status, LinalgAdRuleSupport::SupportedViaLinearize);
    assert_eq!(svd.vjp.route, LinalgAdRoute::LinearizeThenTranspose);
    assert_eq!(svd.custom_vjp_rule, LinalgAdRuleSupport::Unsupported);
    assert_eq!(
        svd.custom_linear_transpose_rule,
        LinalgAdRuleSupport::Unsupported
    );

    let svd_vals = linalg_ad_support(LinalgAdOpKind::SvdVals);
    assert_eq!(svd_vals.vjp.route, LinalgAdRoute::LinearizeThenTranspose);

    let logabsdet = linalg_ad_support(LinalgAdOpKind::LogAbsDetFromLuFactor);
    assert_eq!(logabsdet.vjp.route, LinalgAdRoute::LinearizeThenTranspose);
    assert_eq!(
        logabsdet.custom_linear_transpose_rule,
        LinalgAdRuleSupport::Unsupported
    );

    let signdet = linalg_ad_support(LinalgAdOpKind::SignDetFromLuFactor);
    assert_eq!(signdet.vjp.route, LinalgAdRoute::LinearizeThenTranspose);
    assert_eq!(
        signdet.custom_linear_transpose_rule,
        LinalgAdRuleSupport::Unsupported
    );

    let triangular_solve = linalg_ad_support(LinalgAdOpKind::TriangularSolve);
    assert_eq!(
        triangular_solve.vjp.route,
        LinalgAdRoute::LinearizeThenCustomLinearTranspose
    );
    assert_eq!(
        triangular_solve.custom_linear_transpose_rule,
        LinalgAdRuleSupport::Supported
    );

    let lu_solve = linalg_ad_support(LinalgAdOpKind::LuSolvePrepared);
    assert_eq!(
        lu_solve.vjp.route,
        LinalgAdRoute::LinearizeThenCustomLinearTranspose
    );
    assert_eq!(
        lu_solve.custom_linear_transpose_rule,
        LinalgAdRuleSupport::PartiallySupported
    );

    let lu_factor = linalg_ad_support(LinalgAdOpKind::LuFactor);
    assert_eq!(lu_factor.vjp.route, LinalgAdRoute::Unsupported);
}

#[test]
fn linalg_local_finite_diff_support_is_documented_next_to_oracle_snapshot() {
    let docs = fs::read_to_string(
        workspace_root()
            .join("docs")
            .join("oracle")
            .join("tensor-ad-oracles-support.md"),
    )
    .expect("oracle support docs should be readable");

    for needle in [
        "| Lu | finite-difference | `grad(sum(l) + sum(u))` |",
        "| Qr | finite-difference | `grad(sum(q) + sum(r))` |",
        "| SvdVals | finite-difference | `norm(..., ord=2)` |",
        "| Eigh | finite-difference | `grad(sum(values) + sum(vectors))` |",
        "| EighVals | finite-difference | `eigvalsh` |",
        "| EigVals | finite-difference | `eigvals` |",
    ] {
        assert!(
            docs.contains(needle),
            "oracle support docs should include local linalg AD coverage row {needle}"
        );
    }
}

#[test]
fn linalg_ad_support_manifest_marks_full_pivot_lu_oracle_backed() {
    let full_piv_lu = linalg_ad_support(LinalgAdOpKind::FullPivLu);
    assert_eq!(
        full_piv_lu.linearize,
        LinalgAdRuleSupport::SupportedViaLinearize
    );
    assert_output_status(full_piv_lu, "p", LinalgAdRuleSupport::NonDifferentiable);
    assert_output_status(full_piv_lu, "l", LinalgAdRuleSupport::SupportedViaLinearize);
    assert_output_status(full_piv_lu, "u", LinalgAdRuleSupport::SupportedViaLinearize);
    assert_output_status(full_piv_lu, "q", LinalgAdRuleSupport::NonDifferentiable);
    assert_output_status(
        full_piv_lu,
        "parity",
        LinalgAdRuleSupport::NonDifferentiable,
    );

    let full_piv_lu_solve = linalg_ad_support(LinalgAdOpKind::FullPivLuSolve);
    assert_eq!(
        full_piv_lu_solve.linearize,
        LinalgAdRuleSupport::SupportedViaLinearize
    );
    assert_eq!(full_piv_lu_solve.transpose, LinalgAdRuleSupport::Supported);
    assert_output_status(
        full_piv_lu_solve,
        "solution",
        LinalgAdRuleSupport::SupportedViaLinearize,
    );
}

fn assert_output_status(
    entry: &tenferro_linalg::LinalgAdSupport,
    name: &str,
    expected: LinalgAdRuleSupport,
) {
    let output = entry
        .outputs
        .iter()
        .find(|output| output.name == name)
        .unwrap_or_else(|| panic!("missing output {name} for {:?}", entry.kind));
    assert_eq!(output.status, expected);
}

#[test]
fn q_columns_manifest_records_the_value_only_complement_range() {
    // Slice E widened `q_columns` to the full-Q width; the manifest has to say
    // that the extra columns are value-only rather than leave callers to infer
    // it from the AD refusal at trace time.
    let entry = linalg_ad_support(LinalgAdOpKind::HouseholderQrQColumns);
    assert!(
        entry
            .caveats
            .iter()
            .any(|caveat| caveat.contains("thin-Q width") && caveat.contains("value-only")),
        "q_columns caveats must name the value-only complement range: {:?}",
        entry.caveats
    );
    // The thin range keeps its differentiable status.
    assert_eq!(entry.jvp.status, LinalgAdRuleSupport::SupportedViaLinearize);
    assert_eq!(entry.vjp.status, LinalgAdRuleSupport::SupportedViaLinearize);
}

#[test]
fn eigh_manifest_records_the_silent_higher_derivative_gap() {
    // The shared decomposition caveat reads as a statement about eigenvector
    // smoothness. It does not say that the HVP of a *smooth* spectral function
    // comes back wrong at an exactly degenerate pair, with no error, so the
    // `eigh` entries have to carry that themselves.
    for kind in [LinalgAdOpKind::Eigh, LinalgAdOpKind::EighVals] {
        let entry = linalg_ad_support(kind);
        assert!(
            entry.caveats.iter().any(|caveat| {
                caveat.contains("degenerate")
                    && caveat.contains("higher derivatives")
                    && caveat.contains("no error")
            }),
            "{kind:?} caveats must name the silently dropped degenerate-pair term: {:?}",
            entry.caveats
        );
        // The first derivative stays correct, so the entry keeps its status.
        assert_eq!(entry.jvp.status, LinalgAdRuleSupport::SupportedViaLinearize);
    }
}

#[test]
fn eigh_and_svd_manifest_records_the_single_precision_second_order_limit() {
    for kind in [
        LinalgAdOpKind::Eigh,
        LinalgAdOpKind::EighVals,
        LinalgAdOpKind::Svd,
        LinalgAdOpKind::SvdVals,
    ] {
        let caveats = linalg_ad_support(kind).caveats;
        assert!(
            caveats
                .iter()
                .any(|caveat| caveat.contains("F32") && caveat.contains("1e-4")),
            "{kind:?} caveats must name the F32 second-derivative limit: {caveats:?}"
        );
    }
}

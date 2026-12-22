use super::{
    select_eigh_driver, select_svd_driver, CusolverEighRoutine, CusolverSvdRoutine,
    AUTO_GESVDJ_MAX_DIM_C32, AUTO_GESVDJ_MAX_DIM_C64, AUTO_GESVDJ_MAX_DIM_F32,
    AUTO_GESVDJ_MAX_DIM_F64, FAST_GESVDJ_MAX_DIM_C32, FAST_GESVDJ_MAX_DIM_C64,
    FAST_GESVDJ_MAX_DIM_F32, FAST_GESVDJ_MAX_DIM_F64,
};
use crate::options::{EighBatchPolicy, EighDriver, SvdDriver};
use tenferro_tensor::ErrorKind;
use tlinalg_gpu::vendor::cuda::cusolver::CudaDataType;

/// The capability the batched divide-and-conquer eigh needs on a real batch.
const BATCHED_EIGH: (i32, bool) = (12_000, true);
/// A cuSOLVER older than 11.7.1: both symbols load but the version gate fails.
const OLD_CUSOLVER: (i32, bool) = (11_700, true);
/// A newer cuSOLVER that does not export the two batched symbols.
const MISSING_SYMBOLS: (i32, bool) = (12_000, false);

mod gesvdj_batched;
mod householder_qr;
mod xgesvdp;

#[test]
fn svd_batch_routing_covers_shape_dtype_and_driver_boundaries() {
    use CudaDataType::{Complex32, Complex64, F32, F64};
    use CusolverSvdRoutine::{Gesvd, Gesvdj, GesvdjBatched, Xgesvdp};

    for (m, n, eligible) in [
        (0, 0, false),
        (1, 1, true),
        (8, 8, true),
        (16, 16, true),
        (32, 32, true),
        (33, 33, false),
        (64, 64, false),
        (16, 8, false),
        (8, 16, false),
    ] {
        for b in [0, 1, 2, 16, 256] {
            for dtype in [F64, F32, Complex64, Complex32] {
                // All real shapes here fit both per-matrix Jacobi thresholds.
                let single = if matches!(dtype, F64 | F32) {
                    Gesvdj
                } else {
                    Gesvd
                };
                let batched = eligible && b >= 2;
                for (driver, expected) in [
                    (
                        SvdDriver::Auto,
                        if batched && !matches!(dtype, Complex32) {
                            GesvdjBatched
                        } else {
                            single
                        },
                    ),
                    (
                        SvdDriver::Fast,
                        if batched { GesvdjBatched } else { single },
                    ),
                    (
                        SvdDriver::Jacobi,
                        if batched { GesvdjBatched } else { Gesvdj },
                    ),
                    (SvdDriver::QrBased, Gesvd),
                    (SvdDriver::Polar, Xgesvdp),
                ] {
                    assert_eq!(
                        select_svd_driver(driver, dtype, m, n, b),
                        expected,
                        "{driver:?} {dtype:?} {m}x{n} batch={b}"
                    );
                }
            }
        }
    }
}

#[test]
fn svd_route_names_match_cusolver_diagnostics() {
    for (routine, label) in [
        (CusolverSvdRoutine::Gesvdj, "cusolverDn*gesvdj"),
        (
            CusolverSvdRoutine::GesvdjBatched,
            "cusolverDn*gesvdjBatched",
        ),
        (CusolverSvdRoutine::Gesvd, "cusolverDn*gesvd"),
        (CusolverSvdRoutine::Xgesvdp, "cusolverDnXgesvdp"),
    ] {
        assert_eq!(routine.call_name(), label);
    }
}

#[test]
fn auto_driver_follows_per_dtype_accuracy_preserving_policy() {
    assert_eq!(AUTO_GESVDJ_MAX_DIM_F64, 512);
    assert_eq!(AUTO_GESVDJ_MAX_DIM_F32, 64);
    assert_eq!(AUTO_GESVDJ_MAX_DIM_C64, 0);
    assert_eq!(AUTO_GESVDJ_MAX_DIM_C32, 0);

    for (dtype, max) in [
        (CudaDataType::F64, AUTO_GESVDJ_MAX_DIM_F64),
        (CudaDataType::F32, AUTO_GESVDJ_MAX_DIM_F32),
    ] {
        for (m, n, expected) in [
            (1, 1, CusolverSvdRoutine::Gesvdj),
            (16, 16, CusolverSvdRoutine::Gesvdj),
            (max, max, CusolverSvdRoutine::Gesvdj),
            (max + 1, 4, CusolverSvdRoutine::Gesvd),
            (4, max + 1, CusolverSvdRoutine::Gesvd),
            (max + 1, max + 1, CusolverSvdRoutine::Gesvd),
            (1024, 1024, CusolverSvdRoutine::Gesvd),
            (2048, 2048, CusolverSvdRoutine::Gesvd),
        ] {
            assert_eq!(
                select_svd_driver(SvdDriver::Auto, dtype, m, n, 1),
                expected,
                "Auto policy for {dtype:?} {m}x{n}"
            );
        }
    }

    // f32 routes sizes above 64 (including 256, 512, 1024) to `gesvd` (#3058).
    for n in [256, 512, 1024, 2048] {
        assert_eq!(
            select_svd_driver(SvdDriver::Auto, CudaDataType::F32, n, n, 1),
            CusolverSvdRoutine::Gesvd,
            "Auto policy for F32 {n}x{n}"
        );
    }

    // Unbatched complex dtypes always take `gesvd` under Auto (and Fast).
    for dtype in [CudaDataType::Complex64, CudaDataType::Complex32] {
        for (m, n) in [
            (1, 1),
            (16, 16),
            (64, 64),
            (256, 256),
            (1024, 1024),
            (2048, 2048),
        ] {
            assert_eq!(
                select_svd_driver(SvdDriver::Auto, dtype, m, n, 1),
                CusolverSvdRoutine::Gesvd,
                "Auto policy for {dtype:?} {m}x{n}"
            );
            assert_eq!(
                select_svd_driver(SvdDriver::Fast, dtype, m, n, 1),
                CusolverSvdRoutine::Gesvd,
                "Fast policy for {dtype:?} {m}x{n}"
            );
        }
    }
}

#[test]
fn fast_driver_extends_gesvdj_thresholds_for_real_dtypes_without_polar() {
    assert_eq!(FAST_GESVDJ_MAX_DIM_F64, 1536);
    assert_eq!(FAST_GESVDJ_MAX_DIM_F32, 2048);
    assert_eq!(FAST_GESVDJ_MAX_DIM_C64, 0);
    assert_eq!(FAST_GESVDJ_MAX_DIM_C32, 0);

    for (dtype, max) in [
        (CudaDataType::F64, FAST_GESVDJ_MAX_DIM_F64),
        (CudaDataType::F32, FAST_GESVDJ_MAX_DIM_F32),
    ] {
        for (m, n, expected) in [
            (16, 16, CusolverSvdRoutine::Gesvdj),
            (1024, 1024, CusolverSvdRoutine::Gesvdj),
            (max, max, CusolverSvdRoutine::Gesvdj),
            (max + 1, 4, CusolverSvdRoutine::Gesvd),
            (4, max + 1, CusolverSvdRoutine::Gesvd),
            (max + 1, max + 1, CusolverSvdRoutine::Gesvd),
        ] {
            let selected = select_svd_driver(SvdDriver::Fast, dtype, m, n, 1);
            assert_eq!(selected, expected, "Fast policy for {dtype:?} {m}x{n}");
            assert_ne!(selected, CusolverSvdRoutine::Xgesvdp);
        }
    }
}

#[test]
fn explicit_driver_overrides_dimension_policy() {
    let max = FAST_GESVDJ_MAX_DIM_F32;
    for dtype in [
        CudaDataType::F32,
        CudaDataType::F64,
        CudaDataType::Complex32,
        CudaDataType::Complex64,
    ] {
        for (m, n) in [
            (64, 64),
            (1024, 1024),
            (max, max),
            (max + 1, 4),
            (4, max + 1),
        ] {
            assert_eq!(
                select_svd_driver(SvdDriver::Polar, dtype, m, n, 1),
                CusolverSvdRoutine::Xgesvdp
            );
            assert_ne!(
                select_svd_driver(SvdDriver::Auto, dtype, m, n, 1),
                CusolverSvdRoutine::Xgesvdp
            );
            assert_ne!(
                select_svd_driver(SvdDriver::Fast, dtype, m, n, 1),
                CusolverSvdRoutine::Xgesvdp
            );
        }
        // For real dtypes 64x64 is below Auto's gesvdj ceiling; for complex
        // dtypes Auto's ceiling is 0 (already Gesvd). Explicit QrBased must
        // always select Gesvd.
        assert_eq!(
            select_svd_driver(SvdDriver::QrBased, dtype, 64, 64, 1),
            CusolverSvdRoutine::Gesvd
        );
        // Above any threshold Auto would pick gesvd; Gesvdj must still win.
        assert_eq!(
            select_svd_driver(SvdDriver::Jacobi, dtype, max + 1, 4, 1),
            CusolverSvdRoutine::Gesvdj
        );
        assert_eq!(
            select_svd_driver(SvdDriver::Jacobi, dtype, 4, max + 1, 1),
            CusolverSvdRoutine::Gesvdj
        );
    }
}

#[test]
fn eigh_batches_take_a_batched_routine_at_every_order() {
    // There is no size threshold: a real batch always takes a batched
    // cuSOLVER routine, and the driver alone decides which one. #1852
    // measured both batched routines beating their per-matrix loops at every
    // order from 8 to 512, so no order falls back.
    for n in [1, 8, 32, 33, 64, 128, 512, 4096] {
        let _ = n; // the policy is order-independent; the range documents that.
        for batch in [2, 1024] {
            for policy in [
                EighBatchPolicy::AllowPerMatrixFallback,
                EighBatchPolicy::RequireBatched,
            ] {
                assert_eq!(
                    select(EighDriver::Auto, batch, policy, BATCHED_EIGH),
                    Ok(CusolverEighRoutine::XsyevBatched),
                    "Auto batch={batch} {policy:?}"
                );
                assert_eq!(
                    select(EighDriver::DivideAndConquer, batch, policy, BATCHED_EIGH),
                    Ok(CusolverEighRoutine::XsyevBatched),
                    "Syevd batch={batch} {policy:?}"
                );
                assert_eq!(
                    select(EighDriver::Jacobi, batch, policy, BATCHED_EIGH),
                    Ok(CusolverEighRoutine::SyevjBatched),
                    "Syevj batch={batch} {policy:?}"
                );
            }
        }
    }
}

#[test]
fn eigh_batches_fall_back_to_the_syevd_loop_without_the_batched_entry_point() {
    // A cuSOLVER older than 11.7.1 exports no `XsyevBatched`, so the batch
    // takes the per-matrix `syevd` loop instead of failing (#2413).
    for batch in [2, 1024] {
        for capability in [OLD_CUSOLVER, MISSING_SYMBOLS] {
            assert_eq!(
                select(
                    EighDriver::Auto,
                    batch,
                    EighBatchPolicy::AllowPerMatrixFallback,
                    capability,
                ),
                Ok(CusolverEighRoutine::Syevd),
                "Auto batch={batch} {capability:?}"
            );
            assert_eq!(
                select(
                    EighDriver::DivideAndConquer,
                    batch,
                    EighBatchPolicy::AllowPerMatrixFallback,
                    capability,
                ),
                Ok(CusolverEighRoutine::Syevd),
                "Syevd batch={batch} {capability:?}"
            );
        }
        // The Jacobi batched entry point predates the version boundary, so its
        // capability does not depend on `XsyevBatched`.
        assert_eq!(
            select(
                EighDriver::Jacobi,
                batch,
                EighBatchPolicy::AllowPerMatrixFallback,
                MISSING_SYMBOLS,
            ),
            Ok(CusolverEighRoutine::SyevjBatched),
            "Syevj batch={batch}"
        );
    }
    assert_eq!(
        select(
            EighDriver::Auto,
            1,
            EighBatchPolicy::AllowPerMatrixFallback,
            MISSING_SYMBOLS,
        ),
        Ok(CusolverEighRoutine::Syevd)
    );
}

#[test]
fn eigh_route_is_recorded_in_the_solver_diagnostics() {
    assert_eq!(
        CusolverEighRoutine::XsyevBatched.call_name(),
        "cusolverDnXsyevBatched"
    );
    assert_eq!(CusolverEighRoutine::Syevd.call_name(), "cusolverDn*syevd");
}

#[test]
fn eigh_single_matrices_keep_the_per_matrix_entry_points() {
    // One matrix has no launch overhead to amortize, so the batched entry
    // points have nothing to win and the per-matrix routines stay.
    for policy in [
        EighBatchPolicy::AllowPerMatrixFallback,
        EighBatchPolicy::RequireBatched,
    ] {
        assert_eq!(
            select(EighDriver::Auto, 1, policy, BATCHED_EIGH),
            Ok(CusolverEighRoutine::Syevd),
            "{policy:?}"
        );
        assert_eq!(
            select(EighDriver::DivideAndConquer, 1, policy, BATCHED_EIGH),
            Ok(CusolverEighRoutine::Syevd),
            "{policy:?}"
        );
        assert_eq!(
            select(EighDriver::Jacobi, 1, policy, BATCHED_EIGH),
            Ok(CusolverEighRoutine::Syevj),
            "{policy:?}"
        );
    }
    // A batch of at most one matrix is one call, so `RequireBatched` has nothing
    // to refuse even on a library without the batched entry point.
    assert_eq!(
        select(
            EighDriver::Auto,
            0,
            EighBatchPolicy::RequireBatched,
            MISSING_SYMBOLS,
        ),
        Ok(CusolverEighRoutine::Syevd)
    );
    assert_eq!(
        select(
            EighDriver::Auto,
            1,
            EighBatchPolicy::RequireBatched,
            MISSING_SYMBOLS,
        ),
        Ok(CusolverEighRoutine::Syevd)
    );
}

/// Call the selector and normalise the two failure arms to their kinds, so the
/// table-style assertions above stay readable.
fn select(
    driver: EighDriver,
    batch_total: usize,
    policy: EighBatchPolicy,
    (version, symbols_resolved): (i32, bool),
) -> Result<CusolverEighRoutine, ErrorKind> {
    select_eigh_driver(driver, batch_total, policy, version, symbols_resolved)
        .map_err(|error| error.kind())
}

#[test]
fn require_batched_refuses_the_per_matrix_loop_and_names_the_capability() {
    // The reported case: a batch of 17 with a cuSOLVER below the 11.7.1 floor.
    for driver in [EighDriver::Auto, EighDriver::DivideAndConquer] {
        let error = select_eigh_driver(driver, 17, EighBatchPolicy::RequireBatched, 11_700, true)
            .expect_err("a batch of 17 without XsyevBatched must not be launched per matrix");
        assert_eq!(error.kind(), ErrorKind::Unsupported, "{driver:?}");
        let message = error.to_string();
        for needle in [
            "EighBatchPolicy::RequireBatched",
            "one launch",
            "cusolverDnXsyevBatched",
            "below 11.7.1",
            "cusolverDn<t>syevd launch per matrix",
            "EighBatchPolicy::AllowPerMatrixFallback",
        ] {
            assert!(
                message.contains(needle),
                "the refusal should name {needle}: {message}"
            );
        }
    }

    // The same version with the two symbols missing: the message names those,
    // not the version.
    let error = select_eigh_driver(
        EighDriver::DivideAndConquer,
        17,
        EighBatchPolicy::RequireBatched,
        12_000,
        false,
    )
    .expect_err("unresolved batched eigh symbols must not be launched per matrix");
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    let message = error.to_string();
    assert!(
        message.contains("unresolved"),
        "the refusal should name the unresolved symbols: {message}"
    );
    assert!(
        !message.contains("below 11.7.1"),
        "a new enough library must not be reported as too old: {message}"
    );

    // An old library that also lacks the symbols names both facts.
    let error = select_eigh_driver(
        EighDriver::Auto,
        17,
        EighBatchPolicy::RequireBatched,
        0,
        false,
    )
    .expect_err("the refusal covers both missing facts");
    let message = error.to_string();
    assert!(message.contains("unresolved"), "{message}");
    assert!(message.contains("below 11.7.1"), "{message}");
}

#[test]
fn allow_per_matrix_fallback_keeps_todays_routing_under_the_same_capabilities() {
    // The default policy is exactly the pre-#2616 behaviour: the refusal never
    // fires for it, whatever the capability.
    for (version, symbols_resolved) in [BATCHED_EIGH, OLD_CUSOLVER, MISSING_SYMBOLS, (0, false)] {
        for batch in [0, 1, 2, 17, 1024] {
            for driver in [
                EighDriver::Auto,
                EighDriver::DivideAndConquer,
                EighDriver::Jacobi,
            ] {
                assert!(
                    select_eigh_driver(
                        driver,
                        batch,
                        EighBatchPolicy::AllowPerMatrixFallback,
                        version,
                        symbols_resolved,
                    )
                    .is_ok(),
                    "the default policy never refuses {driver:?} batch={batch} \
                     version={version} symbols={symbols_resolved}"
                );
            }
        }
    }
}

#[test]
fn require_batched_is_satisfied_by_the_jacobi_batch_route() {
    // `syevjBatched` is a required symbol and predates the `XsyevBatched`
    // version boundary, so a Jacobi batch always has its single launch.
    for capability in [BATCHED_EIGH, OLD_CUSOLVER, MISSING_SYMBOLS] {
        assert_eq!(
            select(
                EighDriver::Jacobi,
                17,
                EighBatchPolicy::RequireBatched,
                capability,
            ),
            Ok(CusolverEighRoutine::SyevjBatched),
            "{capability:?}"
        );
    }
}

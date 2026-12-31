use super::*;
use tlinalg::Op;

fn translated(error: tlinalg::Error) -> Box<LinalgError> {
    match failed(error) {
        Error::Kernel(source) => source.downcast().unwrap(),
        other => panic!("not a kernel error: {other}"),
    }
}

#[test]
fn every_provider_failure_keeps_its_kind_and_operation() {
    assert!(matches!(
        *translated(tlinalg::Error::NonConvergence { op: Op::Svd }),
        LinalgError::NonConvergence { op: "svd" }
    ));
    assert!(matches!(
        *translated(tlinalg::Error::Singular { op: Op::Solve }),
        LinalgError::Singular { op: "solve" }
    ));
    let role = tlinalg::NonFiniteRole::RDiagonal;
    let op = Op::RankRevealingQr;
    assert!(matches!(
        *translated(tlinalg::Error::NonFinite { op, role }),
        LinalgError::NonFinite { op: "rank_revealing_qr", role } if role == tlinalg::NonFiniteRole::RDiagonal.as_str()
    ));
    let detail = "a detail".to_owned();
    let refused = tlinalg::Error::InvalidArgument {
        op: Op::FullPivLu,
        role: "a role",
        detail,
    };
    assert_eq!(
        translated(refused).to_string(),
        "full_piv_lu: invalid a role (a detail)"
    );
    let short = tlinalg::Error::InsufficientWorkspace {
        op: Op::Lu,
        needed: 2,
        have: 1,
    };
    assert!(matches!(*translated(short), LinalgError::Provider(_)));
}

#[test]
fn a_tolerance_is_finite_and_not_negative() {
    assert!(tolerance("op", "tol", 0.0).is_ok());
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(tolerance("op", "tol", bad).is_err());
    }
}

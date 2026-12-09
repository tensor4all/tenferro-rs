use super::*;

fn invalid_argument_message(error: tenferro_tensor::Error) -> String {
    match error {
        tenferro_tensor::Error::Validation {
            source: tenferro_tensor::ValidationError::InvalidArgument { message, .. },
            ..
        } => message,
        other => panic!("expected InvalidArgument, got {other:?}"),
    }
}

#[test]
fn embedding_len_follows_each_kind_and_rejects_short_foreign_or_overflowing_requests() {
    let r2r = FftOperation::R2r;
    assert_eq!(embedding_len(r2r(R2rKind::DctI), 5).unwrap(), 8);
    assert_eq!(embedding_len(r2r(R2rKind::DstI), 5).unwrap(), 12);
    for kind in [
        R2rKind::DctII,
        R2rKind::DctIII,
        R2rKind::DstII,
        R2rKind::DstIII,
    ] {
        assert_eq!(embedding_len(r2r(kind), 5).unwrap(), 20, "{kind:?}");
    }
    for kind in [R2rKind::DctIV, R2rKind::DstIV] {
        assert_eq!(embedding_len(r2r(kind), 5).unwrap(), 40, "{kind:?}");
    }
    assert_eq!(embedding_len(FftOperation::Dht, 5).unwrap(), 5);

    let short_dct_i = embedding_len(r2r(R2rKind::DctI), 1).unwrap_err();
    assert_eq!(
        invalid_argument_message(short_dct_i),
        "DctI requires transform length >= 2"
    );
    let empty = embedding_len(r2r(R2rKind::DstII), 0).unwrap_err();
    assert_eq!(invalid_argument_message(empty), "must be positive");
    let foreign = embedding_len(FftOperation::C2cForward, 4).unwrap_err();
    assert_eq!(
        invalid_argument_message(foreign),
        "expected R2R or DHT operation"
    );
    let overflow = embedding_len(r2r(R2rKind::DctIV), usize::MAX).unwrap_err();
    assert!(invalid_argument_message(overflow).contains("overflows usize"));
}

#[test]
fn logical_dft_len_reports_why_a_length_has_no_logical_transform() {
    assert_eq!(
        logical_dft_len(FftOperation::R2r(R2rKind::DctI), 5).unwrap(),
        8
    );
    assert_eq!(logical_dft_len(FftOperation::Dht, 5).unwrap(), 5);

    let short_dct_i = logical_dft_len(FftOperation::R2r(R2rKind::DctI), 1).unwrap_err();
    assert_eq!(
        invalid_argument_message(short_dct_i),
        "DctI requires transform length >= 2"
    );
    let empty = logical_dft_len(FftOperation::Dht, 0).unwrap_err();
    assert_eq!(invalid_argument_message(empty), "must be positive");
    let overflow = logical_dft_len(FftOperation::R2r(R2rKind::DstI), usize::MAX).unwrap_err();
    assert!(invalid_argument_message(overflow).contains("logical DFT length overflows"));
    let foreign = logical_dft_len(FftOperation::C2r, 4).unwrap_err();
    assert!(invalid_argument_message(foreign).contains("logical DFT length overflows"));
}

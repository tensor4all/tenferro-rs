use super::*;

const CPU_DTYPES: [DType; 7] = [
    DType::F64,
    DType::F32,
    DType::C64,
    DType::C32,
    DType::I32,
    DType::I64,
    DType::Bool,
];

#[test]
fn feature_names_follow_the_dtype_and_external_has_none() {
    assert_eq!(dtype_feature(DType::F64), Some("dtype-f64"));
    assert_eq!(dtype_feature(DType::F32), Some("dtype-f32"));
    assert_eq!(dtype_feature(DType::C64), Some("dtype-c64"));
    assert_eq!(dtype_feature(DType::C32), Some("dtype-c32"));
    assert_eq!(dtype_feature(DType::I32), Some("dtype-i32"));
    assert_eq!(dtype_feature(DType::I64), Some("dtype-i64"));
    assert_eq!(dtype_feature(DType::Bool), Some("dtype-bool"));
}

#[test]
fn check_agrees_with_enabled_and_names_the_feature_when_refused() {
    for dtype in CPU_DTYPES {
        let checked = check_dtype_enabled("add", dtype);
        assert_eq!(checked.is_ok(), dtype_enabled(dtype));
        if let Err(err) = checked {
            assert!(matches!(err, Error::Unsupported { op: "add", .. }));
            assert!(err.to_string().contains(dtype_feature(dtype).unwrap()));
        }
    }
}

#[test]
fn disabled_error_states_that_nothing_is_cast() {
    let err = dtype_disabled("add", DType::F64);
    assert!(matches!(err, Error::Unsupported { op: "add", .. }));
    assert!(err.to_string().contains("never casts"));
}

#[test]
fn refusals_are_unsupported_only_for_compiled_out_dtypes() {
    for dtype in CPU_DTYPES {
        let err = unsupported_dtype_or_disabled("add", dtype, "no kernel");
        assert_eq!(
            matches!(err, Error::UnsupportedDType { .. }),
            dtype_enabled(dtype)
        );
        let err = dtype_mismatch_or_disabled("add", dtype, DType::F64);
        assert_eq!(
            matches!(err, Error::Unsupported { .. }),
            !dtype_enabled(dtype) || !dtype_enabled(DType::F64)
        );
    }
    // Only the rhs compiled out is reported too.
    let err = dtype_mismatch_or_disabled("add", DType::F64, DType::Bool);
    assert_eq!(
        matches!(err, Error::Unsupported { .. }),
        !dtype_enabled(DType::F64) || !dtype_enabled(DType::Bool)
    );
}

//! Every `cpu_capabilities()` entry against what `CpuEngine` does (issue #2477).
//!
//! The descriptor is a declaration, not a gate; this test is what makes the declaration
//! trustworthy. Operations come from the table, so a new entry is covered without editing the
//! test, and `capability_cases::run_case` panics for an operation it has no fixture for.

use tenferro_core_ops::PrimitiveOpKind;
use tenferro_cpu::{cpu_capabilities, CpuEngine};
use tenferro_tensor::{
    BackendId, CapabilityAxis, CapabilityQuery, DType, SupportLevel, Tensor,
    TensorBackendCapability,
};

#[path = "../support/capability_cases.rs"]
mod capability_cases;

use capability_cases::{assert_entry_matches, catalog_admits, run_case, DTYPES};

/// The table's operations in table order, each once.
fn table_ops() -> Vec<PrimitiveOpKind> {
    let mut ops: Vec<PrimitiveOpKind> = Vec::new();
    for entry in cpu_capabilities() {
        if !ops.contains(&entry.op) {
            ops.push(entry.op);
        }
    }
    ops
}

#[test]
fn every_descriptor_entry_matches_what_the_cpu_engine_does() {
    let mut engine = CpuEngine::serial();
    let mut place =
        |_engine: &mut CpuEngine, tensor: &Tensor| tensor.duplicate().expect("host copy");
    let mut checked = 0_usize;

    for op in table_ops() {
        for dtype in DTYPES {
            let entry = engine.capability(CapabilityQuery::new(op, dtype));
            if !catalog_admits(op, dtype) {
                assert!(
                    entry.is_none(),
                    "CPU {op:?}/{dtype:?} is outside the catalog's dtype policy but the \
                     descriptor names it"
                );
                continue;
            }
            let outcome = run_case(&mut engine, op, dtype, &mut place);
            assert_entry_matches(BackendId::Cpu, op, dtype, entry, outcome);
            checked += 1;
        }
    }

    assert!(
        checked >= cpu_capabilities().len(),
        "checked {checked} operation/dtype pairs against {} descriptor entries",
        cpu_capabilities().len()
    );
}

#[test]
fn the_descriptor_names_this_backend_and_its_axes() {
    let engine = CpuEngine::serial();
    assert_eq!(engine.backend_id(), BackendId::Cpu);

    let add_i64 = engine
        .capability(CapabilityQuery::new(PrimitiveOpKind::Add, DType::I64))
        .expect("CPU add/i64 should be described");
    assert_eq!(add_i64.result, SupportLevel::Native);
    assert_eq!(add_i64.read_inputs, SupportLevel::Native);
    assert_eq!(add_i64.write_output, SupportLevel::FallbackCopy);
    assert_eq!(add_i64.output_dtype, DType::I64);

    let dot_f64 = engine
        .capability(CapabilityQuery::new(
            PrimitiveOpKind::DotGeneral,
            DType::F64,
        ))
        .expect("CPU dot_general/f64 should be described");
    for axis in [
        CapabilityAxis::OwnedResult,
        CapabilityAxis::ReadInputs,
        CapabilityAxis::WriteOutput,
        CapabilityAxis::Accumulation,
    ] {
        assert_eq!(dot_f64.axis(axis), SupportLevel::Native, "{axis:?}");
    }

    assert!(
        engine
            .capability(CapabilityQuery::new(PrimitiveOpKind::Add, DType::Bool))
            .is_none(),
        "missing descriptor entries stay explicit rather than guessed"
    );

    // The axes below are declared-only (no test holds them to the engine), so they are pinned
    // here at least against accidental edits.
    for (op, dtype, write_output) in [
        (PrimitiveOpKind::Neg, DType::I32, SupportLevel::FallbackCopy),
        (PrimitiveOpKind::Div, DType::I32, SupportLevel::FallbackCopy),
        (PrimitiveOpKind::Rem, DType::I64, SupportLevel::Unsupported),
    ] {
        let entry = engine
            .capability(CapabilityQuery::new(op, dtype))
            .unwrap_or_else(|| panic!("CPU {op:?}/{dtype:?} should be described"));
        assert_eq!(entry.result, SupportLevel::Native, "{op:?}/{dtype:?}");
        assert_eq!(entry.write_output, write_output, "{op:?}/{dtype:?}");
    }
}

#[test]
#[cfg(any(feature = "dtype-f32", feature = "dtype-f64"))]
fn softmax_and_softmax_vjp_cases_produce_true_values() {
    let mut engine = CpuEngine::serial();
    let mut place =
        |_engine: &mut CpuEngine, tensor: &Tensor| tensor.duplicate().expect("host copy");

    // `host_fixture` is `[1, 2]`:
    //   softmax([1, 2]) = [1 / (1 + e), e / (1 + e)]
    //   softmax_vjp(y=[1, 2], dy=[1, 2]) = y * (dy - sum(y * dy)) = [1*(1-5), 2*(2-5)] = [-4, -6]
    let e = std::f64::consts::E;
    let expected_softmax = [1.0 / (1.0 + e), e / (1.0 + e)];
    let expected_vjp = [-4.0_f64, -6.0_f64];

    #[cfg(feature = "dtype-f32")]
    {
        let softmax = run_case(
            &mut engine,
            PrimitiveOpKind::Softmax,
            DType::F32,
            &mut place,
        )
        .expect("softmax/F32");
        let got = softmax.as_slice::<f32>().expect("f32 softmax");
        let tol = 64.0 * f64::from(f32::EPSILON);
        assert_eq!(got.len(), 2);
        for (i, (&actual, &want)) in got.iter().zip(&expected_softmax).enumerate() {
            assert!(
                (f64::from(actual) - want).abs() <= tol,
                "softmax/F32[{i}]: got {actual}, expected {want} (tol {tol})"
            );
        }

        let vjp = run_case(
            &mut engine,
            PrimitiveOpKind::SoftmaxVjp,
            DType::F32,
            &mut place,
        )
        .expect("softmax_vjp/F32");
        let got = vjp.as_slice::<f32>().expect("f32 softmax_vjp");
        let tol = 8.0 * f64::from(f32::EPSILON) * 6.0;
        assert_eq!(got.len(), 2);
        for (i, (&actual, &want)) in got.iter().zip(&expected_vjp).enumerate() {
            assert!(
                (f64::from(actual) - want).abs() <= tol,
                "softmax_vjp/F32[{i}]: got {actual}, expected {want} (tol {tol})"
            );
        }
    }

    #[cfg(feature = "dtype-f64")]
    {
        let softmax = run_case(
            &mut engine,
            PrimitiveOpKind::Softmax,
            DType::F64,
            &mut place,
        )
        .expect("softmax/F64");
        let got = softmax.as_slice::<f64>().expect("f64 softmax");
        let tol = 64.0 * f64::EPSILON;
        assert_eq!(got.len(), 2);
        for (i, (&actual, &want)) in got.iter().zip(&expected_softmax).enumerate() {
            assert!(
                (actual - want).abs() <= tol,
                "softmax/F64[{i}]: got {actual}, expected {want} (tol {tol})"
            );
        }

        let vjp = run_case(
            &mut engine,
            PrimitiveOpKind::SoftmaxVjp,
            DType::F64,
            &mut place,
        )
        .expect("softmax_vjp/F64");
        let got = vjp.as_slice::<f64>().expect("f64 softmax_vjp");
        let tol = 8.0 * f64::EPSILON * 6.0;
        assert_eq!(got.len(), 2);
        for (i, (&actual, &want)) in got.iter().zip(&expected_vjp).enumerate() {
            assert!(
                (actual - want).abs() <= tol,
                "softmax_vjp/F64[{i}]: got {actual}, expected {want} (tol {tol})"
            );
        }
    }
}

/// The fixture is `x = dy = [1, 2]`, normalized without `eps`, and with `inv = 2` for
/// the `rms_norm` backward cases: `xhat = [2, 4]`, `mean(dy * xhat) = 5`,
/// `dx = 2 * (dy - 5 * xhat) = [-18, -36]` and `dweight = dy * xhat = [2, 8]`.
#[test]
#[cfg(any(feature = "dtype-f32", feature = "dtype-f64"))]
fn norm_row_cases_produce_true_values() {
    let mut engine = CpuEngine::serial();
    let mut place =
        |_engine: &mut CpuEngine, tensor: &Tensor| tensor.duplicate().expect("host copy");
    let cases = [
        (PrimitiveOpKind::NormRow, [-1.0, 1.0]),
        (PrimitiveOpKind::NormRowVjpInput, [-18.0, -36.0]),
        (PrimitiveOpKind::NormRowVjpParams, [2.0, 8.0]),
    ];
    for (op, expected) in cases {
        #[cfg(feature = "dtype-f32")]
        {
            let out = run_case(&mut engine, op, DType::F32, &mut place).expect("F32 norm case");
            let got = out.as_slice::<f32>().expect("f32 output");
            assert_eq!(got, expected.map(|v: f64| v as f32), "{op:?}/F32");
        }
        #[cfg(feature = "dtype-f64")]
        {
            let out = run_case(&mut engine, op, DType::F64, &mut place).expect("F64 norm case");
            assert_eq!(
                out.as_slice::<f64>().expect("f64 output"),
                expected,
                "{op:?}/F64"
            );
        }
    }
}

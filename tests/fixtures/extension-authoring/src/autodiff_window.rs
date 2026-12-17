//! The `autodiff` capability, taken from the public `tenferro-ad` (#2694 step 1).
//!
//! The fixture's `autodiff` feature forwards `tenferro-ad/autodiff`; it never names
//! `tenferro-internal-ops`. This module builds against the AD vocabulary an extension crate
//! registers its rules with, so the forwarding is checked at compile time and the rule set is
//! constructed at run time.

use tenferro_ad::extension::{
    prepare_eager_in_place_input, EagerExtensionBackendKind, PrimitiveRuleBuilder,
    PrimitiveTransposeInput,
};
use tenferro_ad::semantic_extension::SemanticExtensionRuleSet;
use tenferro_ad::{EagerRuntime, Error, ErrorPhase};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::StdTensorOp;
use tenferro_tensor::Tensor;

// Check that downstream rules can name both types together without internal crates.
const _: fn(&mut dyn PrimitiveRuleBuilder, &[PrimitiveTransposeInput<StdTensorOp>]) = |_, _| {};

pub(crate) fn check() -> Result<(), Box<dyn std::error::Error>> {
    let rules = SemanticExtensionRuleSet::new();
    let rendered = format!("{rules:?}");
    assert!(rendered.contains("linearize: []"), "{rendered}");
    check_in_place_admission()
}

/// The validated in-place admission an out-of-tree consuming entry calls before it takes
/// the input's storage: foreign and tracked inputs are refused before the module factory,
/// and an eligible input hands the factory the session's target.
fn check_in_place_admission() -> Result<(), Box<dyn std::error::Error>> {
    const FAMILY: &str = "extension-authoring-fixture.in-place.v1";
    let runtime = EagerRuntime::new()?;
    let foreign =
        EagerRuntime::new()?.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    let tracked = runtime.variable_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    let plain = runtime.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    let mut engine = CpuEngine::serial();
    let mut seen = None;
    runtime.with_eager_session(&mut engine, |s| {
        let foreign_error = prepare_eager_in_place_input(s, &foreign, FAMILY, |_| {
            unreachable!("a foreign input is refused before the factory")
        })
        .expect_err("foreign input");
        assert!(matches!(foreign_error, Error::ContextMismatch { .. }));
        assert!(prepare_eager_in_place_input(s, &tracked, FAMILY, |_| {
            unreachable!("a tracked input is refused before the factory")
        })
        .is_err());
        let refused = prepare_eager_in_place_input(s, &plain, FAMILY, |target| {
            seen = Some((target.engine_id().clone(), target.backend_kind()));
            Err(Error::unsupported(
                "fixture",
                ErrorPhase::Execution,
                "no module",
            ))
        });
        assert!(refused.is_err());
        Ok::<_, Error>(())
    })?;
    let (engine_id, kind) = seen.ok_or("the factory saw no target")?;
    assert_eq!(engine_id, tenferro_cpu::runtime_engine_id()?);
    assert_eq!(kind, EagerExtensionBackendKind::Cpu);
    Ok(())
}

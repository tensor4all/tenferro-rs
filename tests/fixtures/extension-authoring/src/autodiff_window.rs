//! The `autodiff` capability, taken from the public `tenferro-ad` (#2694 step 1).
//!
//! The fixture's `autodiff` feature forwards `tenferro-ad/autodiff`; it never names
//! `tenferro-internal-ops`. This module builds against the AD vocabulary an extension crate
//! registers its rules with, so the forwarding is checked at compile time and the rule set is
//! constructed at run time.

use tenferro_ad::extension::{PrimitiveRuleBuilder, PrimitiveTransposeInput};
use tenferro_ad::semantic_extension::SemanticExtensionRuleSet;
use tenferro_runtime::StdTensorOp;

// Check that downstream rules can name both types together without internal crates.
const _: fn(&mut dyn PrimitiveRuleBuilder, &[PrimitiveTransposeInput<StdTensorOp>]) = |_, _| {};

pub(crate) fn check() -> Result<(), Box<dyn std::error::Error>> {
    let rules = SemanticExtensionRuleSet::new();
    let rendered = format!("{rules:?}");
    assert!(rendered.contains("linearize: []"), "{rendered}");
    Ok(())
}

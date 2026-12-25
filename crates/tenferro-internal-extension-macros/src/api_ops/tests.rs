use quote::quote;
use syn::parse::Parser;

use super::{markdown, parse_registry, Registry};

fn registry(op_modes: proc_macro2::TokenStream) -> Registry {
    parse_registry
        .parse2(quote! {
            family: fixture;
            destination_policy;
            layer concrete { describe_only; }
            op example {
                summary: "Example.";
                operands: (x);
                options: none;
                output: Output;
                dtypes: "all";
                layers: [concrete];
                #op_modes
                layout: "any";
                errors: [];
                omissions: [];
            }
        })
        .unwrap()
}

#[test]
fn destination_policy_requires_a_decision() {
    let reg = registry(quote! { into: []; });
    assert_eq!(
        reg.validate().unwrap_err().to_string(),
        "op `example`: missing `target_into` decision"
    );
}

#[test]
fn destination_policy_rejects_outside_mode() {
    let reg = registry(quote! { into: [scaled]; target_into: [overwrite]; });
    assert_eq!(
        reg.validate().unwrap_err().to_string(),
        "op `example`: declared mode `scaled` is outside `target_into`"
    );
}

#[test]
fn destination_policy_distinguishes_planned_modes_and_omissions() {
    for (modes, row) in [
        (
            quote! { into: [overwrite]; target_into: [overwrite, accumulate, scaled]; },
            "| `example` | overwrite | overwrite, accumulate, scaled | accumulate, scaled | — |",
        ),
        (
            quote! { into: []; target_into: []; into_rationale: "Layout transformation."; },
            "| `example` | — | — | — | Layout transformation. |",
        ),
    ] {
        let reg = registry(modes);
        reg.validate().unwrap();
        assert_eq!(
            markdown::render(&reg)
                .lines()
                .find(|line| line.starts_with("| `example` |") && line.matches('|').count() == 6),
            Some(row)
        );
    }
    let reg = registry(quote! { into: []; target_into: []; });
    assert_eq!(
        reg.validate().unwrap_err().to_string(),
        "op `example`: an empty `target_into` requires `into_rationale`"
    );
}

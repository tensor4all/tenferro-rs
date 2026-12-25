use quote::quote;
use syn::parse::Parser;

use super::{error_text, expand, markdown, parse_registry, tidy, ErrorEntry, Registry};

fn parse(tokens: proc_macro2::TokenStream) -> Registry {
    parse_registry.parse2(tokens).unwrap()
}

fn registry(op_modes: proc_macro2::TokenStream) -> Registry {
    parse(quote! {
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
}

#[test]
fn tidy_normalizes_token_stream_punctuation_and_whitespace() {
    assert_eq!(
        tidy(&quote!(std::result::Result<&mut Output, crate::Error>)),
        "std::result::Result<&mut Output, crate::Error>"
    );
    assert_eq!(tidy(&quote!(::core::fmt::Debug)), "::core::fmt::Debug");
    assert_eq!(
        tidy(&quote!(Pair(Vec<f64>, Option<&str>))),
        "Pair(Vec<f64>, Option<&str>)"
    );
    assert_eq!(tidy(&quote!(a: &T)), "a: &T");
}

#[test]
fn error_text_formats_plain_and_detailed_entries() {
    let plain: ErrorEntry = syn::parse_quote!(crate::Error::Validation);
    assert_eq!(error_text(&plain), "crate::Error::Validation");

    let detailed: ErrorEntry = syn::parse_quote!(NumericalFailure(NonConvergence, Singular));
    assert_eq!(
        error_text(&detailed),
        "NumericalFailure(NonConvergence, Singular)"
    );
}

#[test]
fn registry_layer_lookup_finds_declared_and_rejects_missing_names() {
    let reg = registry(quote! { into: []; target_into: [overwrite]; });
    assert_eq!(
        reg.layer("concrete").map(|l| l.name.to_string()),
        Some("concrete".to_owned())
    );
    assert!(reg.layer("traced").is_none());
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
            quote! {
                into: [overwrite];
                target_into: [overwrite, accumulate, scaled];
                destination_class: materializing;
                destructive_aliasing: forbidden;
            },
            "| `example` | materializing | — | forbidden | overwrite | overwrite, accumulate, scaled | accumulate, scaled | — |",
        ),
        (
            quote! {
                into: [];
                target_into: [];
                destination_class: view_transform;
                view_route: metadata_view;
                destructive_aliasing: forbidden;
                into_rationale: "Layout transformation.";
            },
            "| `example` | view_transform | metadata_view | forbidden | — | — | — | Layout transformation. |",
        ),
    ] {
        let reg = registry(modes);
        reg.validate().unwrap();
        assert_eq!(
            markdown::render(&reg)
                .lines()
                .find(|line| line.starts_with("| `example` |") && line.matches('|').count() == 9),
            Some(row)
        );
    }
}

#[test]
fn destination_policy_requires_rationale_for_empty_target() {
    let reg = registry(quote! { into: []; target_into: []; });
    assert_eq!(
        reg.validate().unwrap_err().to_string(),
        "op `example`: an empty `target_into` requires `into_rationale`"
    );
}

#[test]
fn destination_policy_rejects_blank_rationale_and_orphan_rationale() {
    let blank = registry(quote! {
        into: [];
        target_into: [];
        into_rationale: "   \t\n ";
    });
    assert_eq!(
        blank.validate().unwrap_err().to_string(),
        "`into_rationale` must not be blank"
    );

    let without_policy_ok = parse(quote! {
        family: legacy;
        layer concrete { describe_only; }
        op example {
            summary: "Example.";
            operands: (x);
            options: none;
            output: Output;
            dtypes: "all";
            layers: [concrete];
            into: [overwrite];
            layout: "any";
            errors: [];
            omissions: [];
        }
    });
    without_policy_ok.validate().unwrap();

    let orphan_rationale = parse(quote! {
        family: legacy;
        layer concrete { describe_only; }
        op example {
            summary: "Example.";
            operands: (x);
            options: none;
            output: Output;
            dtypes: "all";
            layers: [concrete];
            into: [];
            into_rationale: "No target set.";
            layout: "any";
            errors: [];
            omissions: [];
        }
    });
    assert_eq!(
        orphan_rationale.validate().unwrap_err().to_string(),
        "op `example`: missing `target_into` decision"
    );
}

#[test]
fn validate_rejects_duplicate_layers_and_ops() {
    let dup_layer = parse(quote! {
        family: fixture;
        layer concrete { describe_only; }
        layer concrete { describe_only; }
    });
    assert_eq!(
        dup_layer.validate().unwrap_err().to_string(),
        "duplicate layer `concrete`"
    );

    let dup_op = parse(quote! {
        family: fixture;
        layer concrete { describe_only; }
        op norm {
            summary: "First.";
            operands: (x);
            options: none;
            output: Output;
            dtypes: "real";
            layers: [concrete];
            into: [];
            layout: "any";
            errors: [];
            omissions: [];
        }
        op norm {
            summary: "Second.";
            operands: (x);
            options: none;
            output: Output;
            dtypes: "real";
            layers: [concrete];
            into: [];
            layout: "any";
            errors: [];
            omissions: [];
        }
    });
    assert_eq!(
        dup_op.validate().unwrap_err().to_string(),
        "duplicate op `norm`"
    );
}

#[test]
fn validate_rejects_unknown_layers_in_op_layers_examples_and_signatures() {
    let undeclared_layer = parse(quote! {
        family: fixture;
        layer concrete { describe_only; }
        op norm {
            summary: "Norm.";
            operands: (x);
            options: none;
            output: Output;
            dtypes: "real";
            layers: [concrete, traced];
            into: [];
            layout: "any";
            errors: [];
            omissions: [];
        }
    });
    assert_eq!(
        undeclared_layer.validate().unwrap_err().to_string(),
        "op `norm` lists layer `traced`, which is not declared by a `layer traced { .. }` block"
    );

    let undeclared_example_layer = parse(quote! {
        family: fixture;
        layer concrete { describe_only; }
        op norm {
            summary: "Norm.";
            operands: (x);
            options: none;
            output: Output;
            dtypes: "real";
            layers: [concrete];
            into: [];
            layout: "any";
            errors: [];
            omissions: [];
            example eager: "let _ = 1;";
        }
    });
    assert_eq!(
        undeclared_example_layer.validate().unwrap_err().to_string(),
        "op `norm` has an example for undeclared layer `eager`"
    );

    let unlisted_signature_layer = parse(quote! {
        family: fixture;
        layer concrete { describe_only; }
        layer eager { describe_only; }
        op norm {
            summary: "Norm.";
            operands: (x);
            options: none;
            output: Output;
            dtypes: "real";
            layers: [concrete];
            into: [];
            layout: "any";
            errors: [];
            omissions: [];
            signature eager: "pub fn eager_norm()";
        }
    });
    assert_eq!(
        unlisted_signature_layer.validate().unwrap_err().to_string(),
        "op `norm` has a signature for layer `eager`, which the op does not list in `layers`"
    );
}

#[test]
fn validate_rejects_unknown_into_modes_and_empty_operands() {
    let bad_into = registry(quote! {
        into: [replace];
        target_into: [overwrite];
    });
    assert_eq!(
        bad_into.validate().unwrap_err().to_string(),
        "op `example`: unknown `into` mode `replace`; expected overwrite, accumulate or scaled"
    );

    let bad_target = registry(quote! {
        into: [];
        target_into: [append];
    });
    assert_eq!(
        bad_target.validate().unwrap_err().to_string(),
        "op `example`: unknown `into` mode `append`; expected overwrite, accumulate or scaled"
    );

    let no_operands = parse(quote! {
        family: fixture;
        layer concrete { describe_only; }
        op empty {
            summary: "Zero operands.";
            operands: ();
            options: none;
            output: Output;
            dtypes: "real";
            layers: [concrete];
            into: [];
            layout: "any";
            errors: [];
            omissions: [];
        }
    });
    assert_eq!(
        no_operands.validate().unwrap_err().to_string(),
        "op `empty` needs at least one operand"
    );
}

#[test]
fn validate_rejects_duplicate_invalid_status_and_empty_symbol_exceptions() {
    let dup_exception = parse(quote! {
        family: fixture;
        layer concrete { describe_only; }
        exceptions {
            E01 {
                symbols: ["a::foo"];
                scope: "scope";
                category: "cat";
                owner_module: "mod_a";
                reason: "reason";
                verification: "test";
                exit_condition: "v1";
                status: retained;
            }
            E01 {
                symbols: ["a::bar"];
                scope: "scope";
                category: "cat";
                owner_module: "mod_a";
                reason: "reason";
                verification: "test";
                exit_condition: "v1";
                status: retired;
            }
        }
    });
    assert_eq!(
        dup_exception.validate().unwrap_err().to_string(),
        "duplicate exception id `E01`"
    );

    let bad_status = parse(quote! {
        family: fixture;
        layer concrete { describe_only; }
        exceptions {
            E02 {
                symbols: ["a::foo"];
                scope: "scope";
                category: "cat";
                owner_module: "mod_a";
                reason: "reason";
                verification: "test";
                exit_condition: "v1";
                status: deprecated;
            }
        }
    });
    assert_eq!(
        bad_status.validate().unwrap_err().to_string(),
        "exception `E02`: `status` must be `retained` or `retired`"
    );

    let empty_symbols = parse(quote! {
        family: fixture;
        layer concrete { describe_only; }
        exceptions {
            E03 {
                symbols: [];
                scope: "scope";
                category: "cat";
                owner_module: "mod_a";
                reason: "reason";
                verification: "test";
                exit_condition: "v1";
                status: retained;
            }
        }
    });
    assert_eq!(
        empty_symbols.validate().unwrap_err().to_string(),
        "exception `E03`: `symbols` must not be empty"
    );
}

#[test]
fn destination_policy_rejects_unknown_target_mode() {
    let reg = registry(quote! { into: [overwrite]; target_into: [overwrite, replace]; });
    assert_eq!(
        reg.validate().unwrap_err().to_string(),
        "op `example`: unknown `into` mode `replace`; expected overwrite, accumulate or scaled"
    );
}

fn policy_registry(op_body: proc_macro2::TokenStream) -> Registry {
    parse(quote! {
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
            #op_body
            layout: "any";
            errors: [];
            omissions: [];
        }
    })
}

#[test]
fn destination_policy_requires_a_classification_and_aliasing_decision() {
    let missing_class = policy_registry(quote! {
        into: []; target_into: [overwrite]; destructive_aliasing: forbidden;
    });
    assert_eq!(
        missing_class.validate().unwrap_err().to_string(),
        "op `example`: missing `destination_class` decision"
    );

    let missing_aliasing = policy_registry(quote! {
        into: []; target_into: [overwrite]; destination_class: materializing;
    });
    assert_eq!(
        missing_aliasing.validate().unwrap_err().to_string(),
        "op `example`: missing `destructive_aliasing` decision"
    );

    let unknown_class = policy_registry(quote! {
        into: []; target_into: [overwrite];
        destination_class: alias_view;
        destructive_aliasing: forbidden;
    });
    assert_eq!(
        unknown_class.validate().unwrap_err().to_string(),
        "op `example`: unknown `destination_class` `alias_view`; expected materializing, view_transform, non_concrete or opaque_state"
    );
}

#[test]
fn view_transform_requires_route_and_rejects_destination_modes() {
    let missing_route = policy_registry(quote! {
        into: []; target_into: [];
        destination_class: view_transform;
        destructive_aliasing: forbidden;
        into_rationale: "View transform.";
    });
    assert_eq!(
        missing_route.validate().unwrap_err().to_string(),
        "op `example`: a `view_transform` requires `view_route`"
    );

    let unknown_route = policy_registry(quote! {
        into: []; target_into: [];
        destination_class: view_transform;
        view_route: zero_copy;
        destructive_aliasing: forbidden;
        into_rationale: "View transform.";
    });
    assert_eq!(
        unknown_route.validate().unwrap_err().to_string(),
        "op `example`: unknown `view_route` `zero_copy`; expected metadata_view, conditional_view or materializing"
    );

    let with_target = policy_registry(quote! {
        into: []; target_into: [overwrite];
        destination_class: view_transform;
        view_route: metadata_view;
        destructive_aliasing: forbidden;
    });
    assert_eq!(
        with_target.validate().unwrap_err().to_string(),
        "op `example`: `view_transform` ops must declare empty `into` and `target_into`"
    );

    let route_on_materializing = policy_registry(quote! {
        into: []; target_into: [overwrite];
        destination_class: materializing;
        view_route: metadata_view;
        destructive_aliasing: forbidden;
    });
    assert_eq!(
        route_on_materializing.validate().unwrap_err().to_string(),
        "op `example`: `view_route` is only valid with `destination_class: view_transform`"
    );
}

#[test]
fn non_concrete_rejects_the_concrete_layer() {
    let reg = parse(quote! {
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
            into: [];
            target_into: [];
            destination_class: non_concrete;
            destructive_aliasing: forbidden;
            into_rationale: "No concrete receiver.";
            layout: "any";
            errors: [];
            omissions: [];
        }
    });
    assert_eq!(
        reg.validate().unwrap_err().to_string(),
        "op `example`: a `non_concrete` op must not list the `concrete` layer"
    );
}

#[test]
fn destructive_aliasing_allowed_requires_a_rationale() {
    let missing = policy_registry(quote! {
        into: []; target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: allowed;
    });
    assert_eq!(
        missing.validate().unwrap_err().to_string(),
        "op `example`: `destructive_aliasing: allowed` requires `destructive_aliasing_rationale`"
    );

    let blank = policy_registry(quote! {
        into: []; target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: allowed;
        destructive_aliasing_rationale: "  ";
    });
    assert_eq!(
        blank.validate().unwrap_err().to_string(),
        "`destructive_aliasing_rationale` must not be blank"
    );

    let forbidden_with_reason = policy_registry(quote! {
        into: []; target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: forbidden;
        destructive_aliasing_rationale: "Not allowed.";
    });
    assert_eq!(
        forbidden_with_reason.validate().unwrap_err().to_string(),
        "op `example`: `destructive_aliasing_rationale` requires `destructive_aliasing: allowed`"
    );

    let allowed = policy_registry(quote! {
        into: []; target_into: [overwrite];
        destination_class: materializing;
        destructive_aliasing: allowed;
        destructive_aliasing_rationale: "Documented in-place exception.";
    });
    allowed.validate().unwrap();
    let md = markdown::render(&allowed);
    assert!(md.contains("| allowed: Documented in-place exception. |"));
}

#[test]
fn ops_without_into_generate_no_synthetic_into_method() {
    let reg = parse(quote! {
        family: sample;
        destination_policy;
        layer concrete {
            trait_doc: "Sample ops.";
            trait_def: pub trait SampleOps;
            impl_def: impl SampleOps for Tensor;
            method_where: [];
            receiver: self;
            tensor_arg: &Tensor;
            exec: &mut Engine;
            dest: &mut Output;
            result: Result;
            types { V = Tensor }
            forward: self::impls;
        }
        op view_only {
            summary: "View transform without a destination.";
            operands: (a);
            options: none;
            output: V;
            dtypes: "all";
            layers: [concrete];
            into: [];
            target_into: [];
            destination_class: view_transform;
            view_route: metadata_view;
            destructive_aliasing: forbidden;
            into_rationale: "View transform.";
            layout: "Metadata view.";
            errors: [];
            omissions: [];
            example concrete: "let _ = 1;";
        }
    });
    reg.validate().unwrap();
    let expanded = tidy(&expand(&reg).unwrap());
    assert!(expanded.contains("fn view_only("));
    assert!(!expanded.contains("view_only_into"));
}

fn generated_registry() -> Registry {
    parse(quote! {
        family: sample;
        destination_policy;
        layer concrete {
            trait_doc: "Sample ops.";
            trait_def: pub trait SampleOps;
            impl_def: impl SampleOps for Tensor;
            method_where: [];
            receiver: self;
            tensor_arg: &Tensor;
            exec: &mut Engine;
            dest: &mut Output;
            result: Result;
            types { V = Tensor }
            forward: self::impls;
        }
        layer described { describe_only; }
        op scale {
            summary: "Scale tensor.";
            operands: (a, factor: f64);
            options: ScaleOptions;
            output: V;
            dtypes: "real";
            layers: [concrete, described];
            into: [overwrite, accumulate];
            target_into: [overwrite, accumulate, scaled];
            destination_class: materializing;
            destructive_aliasing: forbidden;
            layout: "Any strided layout.";
            errors: [Validation, NumericalFailure(Overflow)];
            omissions: ["scaled mode planned"];
            example concrete: "let _ = x.scale(2.0, exec);";
            signature described: "pub fn scale(&Tensor, f64) -> Result<Tensor>";
        }
        exceptions {
            E10 {
                symbols: ["sample::legacy_scale"];
                scope: "compat";
                category: "legacy";
                owner_module: "sample::compat";
                reason: "kept during migration";
                verification: "unit test";
                exit_condition: "v1.0";
                status: retired;
                alias_of: "scale";
            }
            E11 {
                symbols: ["sample::scale_norm"];
                scope: "helper";
                category: "utility";
                owner_module: "sample::util";
                reason: "computes norm alongside scaling";
                verification: "unit test";
                exit_condition: "permanent";
                status: retained;
                distinct_from: "scale";
            }
        }
    })
}

#[test]
fn expand_rejects_missing_generating_layer_example() {
    let mut reg = generated_registry();
    reg.ops[0].examples.clear();
    reg.validate().unwrap();
    assert_eq!(
        expand(&reg).unwrap_err().to_string(),
        r##"op `scale` is missing `example concrete: r#"..."#;` required by generating layer `concrete`"##
    );
}

#[test]
fn expand_rejects_unmapped_output_placeholder() {
    let mut reg = generated_registry();
    reg.ops[0].output = syn::parse_quote!((V, R));
    reg.validate().unwrap();
    assert_eq!(
        expand(&reg).unwrap_err().to_string(),
        "op `scale` uses `R`, but layer `concrete` has no `types` mapping for it"
    );
}

#[test]
fn valid_registry_with_generated_layer_errors_and_exceptions_expands_and_renders() {
    let reg = generated_registry();
    reg.validate().unwrap();
    let md = markdown::render(&reg);
    assert!(md.contains("`Validation`, `NumericalFailure(Overflow)`"));
    assert!(md.contains("Signature (described): `pub fn scale(&Tensor, f64) -> Result<Tensor>`"));
    assert!(md.contains("Alias of `scale`: kept during migration"));
    assert!(md.contains("Distinct from `scale`: computes norm alongside scaling"));

    let expanded = tidy(&expand(&reg).unwrap());
    assert!(expanded.contains("pub trait SampleOps"));
    assert!(expanded.contains("fn scale_with("));
    assert!(expanded.contains("fn scale_into("));
    assert!(expanded.contains("pub(crate) const API_OPS:"));
    assert!(expanded.contains("pub(crate) const API_EXCEPTIONS:"));
    assert!(expanded.contains("\"NumericalFailure(Overflow)\""));
}

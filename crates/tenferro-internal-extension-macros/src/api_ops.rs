//! Implementation of the `api_ops!` operation-registry macro.
//!
//! The registry is parsed by [`parse`], validated here, and expanded by
//! [`expand`] (traits, impls, metadata) and [`markdown`] (generated spec).

mod expand;
mod markdown;
mod parse;

use proc_macro2::TokenStream;
use syn::{Ident, LitStr, Path, Type, WherePredicate};

pub(crate) use expand::expand;
pub(crate) use parse::parse_registry;

/// How the first operand reaches a generated method.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Receiver {
    /// `&self` receiver; the first operand is the receiver.
    SelfRef,
    /// `&mut self` receiver; the first operand is an ordinary argument.
    Session,
    /// `&self` receiver; the first operand is an ordinary argument (a context
    /// object such as a trace that records the operation).
    Context,
}

/// A layer that generates a trait and an impl.
pub(crate) struct GenLayer {
    pub trait_doc: LitStr,
    pub trait_def: TokenStream,
    pub trait_name: Ident,
    pub impl_def: TokenStream,
    pub method_where: Vec<WherePredicate>,
    pub receiver: Receiver,
    pub first_arg: Option<Type>,
    pub tensor_arg: Type,
    pub exec: Option<Type>,
    pub dest: Option<Type>,
    pub result: Path,
    pub types: Vec<(Ident, Type)>,
    pub forward: Path,
    /// Optional `cfg` predicate gating the generated trait and impl.
    pub cfg: Option<TokenStream>,
    /// Hand-written trait items appended to the generated trait (an
    /// exception-table entry, e.g. a consuming in-place method).
    pub extra_decls: TokenStream,
    /// Hand-written impl items matching `extra_decls`.
    pub extra_impls: TokenStream,
}

pub(crate) enum LayerKind {
    DescribeOnly,
    Generate(Box<GenLayer>),
}

pub(crate) struct Layer {
    pub name: Ident,
    pub kind: LayerKind,
}

pub(crate) struct Operand {
    pub name: Ident,
    pub ty: Option<Type>,
}

pub(crate) struct ErrorEntry {
    pub path: Path,
    pub detail: Option<TokenStream>,
}

pub(crate) struct Op {
    pub name: Ident,
    pub summary: LitStr,
    pub operands: Vec<Operand>,
    /// `None` for `options: none;`: the op has no options type and no `_with` form.
    pub options: Option<Path>,
    /// Method generics (`generics: <Y: Bound>;`), added to every generated method.
    pub generics: Option<syn::Generics>,
    /// `associated;`: no receiver; every operand is an argument and the method
    /// requires `Self: Sized` (for example `concatenate(&[&Self], axis, exec)`).
    pub associated: bool,
    pub output: Type,
    pub dtypes: LitStr,
    pub layers: Vec<Ident>,
    pub into: Vec<Ident>,
    /// `target_into: [...]`: policy modes, independent of the generated methods.
    pub target_into: Option<Vec<Ident>>,
    /// `into_rationale: "..."`: policy explanation, required for an empty target.
    pub into_rationale: Option<LitStr>,
    /// `destination_class: ...`: closed destination classification required by
    /// `destination_policy;` (`materializing`, `view_transform`, `non_concrete`,
    /// `opaque_state`).
    pub destination_class: Option<Ident>,
    /// `view_route: ...`: how a `view_transform` reaches its result
    /// (`metadata_view`, `conditional_view`, `materializing`).
    pub view_route: Option<Ident>,
    /// `destructive_aliasing: allowed|forbidden`: explicit destructive input/destination
    /// aliasing decision, required by `destination_policy;`.
    pub destructive_aliasing: Option<Ident>,
    /// `destructive_aliasing_rationale: "..."`: required with `destructive_aliasing: allowed`.
    pub destructive_aliasing_rationale: Option<LitStr>,
    /// `dest: <type>;`: the destination type of `_into` for an op whose destination is not the
    /// layer's single-tensor `dest` (a multi-output op takes one destination per output). The
    /// layer `types` names and `Output` are substituted as in the layer `dest`.
    pub dest: Option<Type>,
    pub layout: LitStr,
    pub errors: Vec<ErrorEntry>,
    pub omissions: Vec<LitStr>,
    pub examples: Vec<(Ident, LitStr)>,
    /// `signature <layer>: "..."`: the canonical compiled signature of the
    /// op on a described layer, exactly as `cargo public-api` renders it.
    /// `scripts/check-api-registry-conformance.py` requires the compiled
    /// surface to contain it (#2602).
    pub signatures: Vec<(Ident, LitStr)>,
}

pub(crate) struct Exception {
    pub id: Ident,
    pub symbols: Vec<LitStr>,
    pub scope: LitStr,
    pub category: LitStr,
    pub owner_module: LitStr,
    pub reason: LitStr,
    pub verification: LitStr,
    pub exit_condition: LitStr,
    pub status: Ident,
    /// `distinct_from: "op"`: the symbols are not a second spelling of `op`,
    /// for the row's `reason` (#3017; scripts/check-api-added-names.py).
    pub distinct_from: Option<LitStr>,
    /// `alias_of: "op"`: the symbols are a declared alias of `op` (#3017).
    pub alias_of: Option<LitStr>,
}

pub(crate) struct Registry {
    pub family: Ident,
    pub destination_policy: bool,
    pub layers: Vec<Layer>,
    pub ops: Vec<Op>,
    pub exceptions: Vec<Exception>,
}

/// Token-stream text with whitespace collapsed and punctuation tidied.
pub(crate) fn tidy(ts: &TokenStream) -> String {
    let mut s = ts
        .to_string()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    for (from, to) in [
        (" :: ", "::"),
        (":: ", "::"),
        (" ,", ","),
        (" :", ":"),
        (" <", "<"),
        ("< ", "<"),
        (" >", ">"),
        ("& ", "&"),
        (" (", "("),
        ("( ", "("),
        (" )", ")"),
    ] {
        s = s.replace(from, to);
    }
    s
}

/// Rendered text of an error entry such as `NumericalFailure(NonConvergence)`.
pub(crate) fn error_text(entry: &ErrorEntry) -> String {
    let path = {
        let p = &entry.path;
        tidy(&quote::quote!(#p))
    };
    match &entry.detail {
        Some(d) => format!("{path}({})", tidy(d)),
        None => path,
    }
}

#[cfg(test)]
mod tests;

impl Registry {
    pub(crate) fn layer(&self, name: &str) -> Option<&Layer> {
        self.layers.iter().find(|l| l.name == name)
    }

    /// Checks cross-references and uniqueness rules.
    pub(crate) fn validate(&self) -> syn::Result<()> {
        for (i, layer) in self.layers.iter().enumerate() {
            if self.layers[..i].iter().any(|l| l.name == layer.name) {
                return Err(syn::Error::new_spanned(
                    &layer.name,
                    format!("duplicate layer `{}`", layer.name),
                ));
            }
        }
        for (i, op) in self.ops.iter().enumerate() {
            if self.ops[..i].iter().any(|o| o.name == op.name) {
                return Err(syn::Error::new_spanned(
                    &op.name,
                    format!("duplicate op `{}`", op.name),
                ));
            }
            for l in &op.layers {
                if self.layer(&l.to_string()).is_none() {
                    return Err(syn::Error::new_spanned(
                        l,
                        format!(
                            "op `{}` lists layer `{l}`, which is not declared by a `layer {l} {{ .. }}` block",
                            op.name
                        ),
                    ));
                }
            }
            for (l, _) in &op.examples {
                if self.layer(&l.to_string()).is_none() {
                    return Err(syn::Error::new_spanned(
                        l,
                        format!("op `{}` has an example for undeclared layer `{l}`", op.name),
                    ));
                }
            }
            for (l, _) in &op.signatures {
                if !op.layers.contains(l) {
                    return Err(syn::Error::new_spanned(
                        l,
                        format!(
                            "op `{}` has a signature for layer `{l}`, which the op does not list in `layers`",
                            op.name
                        ),
                    ));
                }
            }
            for mode in op.into.iter().chain(op.target_into.iter().flatten()) {
                if !matches!(
                    mode.to_string().as_str(),
                    "overwrite" | "accumulate" | "scaled"
                ) {
                    return Err(syn::Error::new_spanned(
                        mode,
                        format!(
                            "op `{}`: unknown `into` mode `{mode}`; expected overwrite, accumulate or scaled",
                            op.name
                        ),
                    ));
                }
            }
            match &op.target_into {
                Some(target) => {
                    for mode in &op.into {
                        if !target.contains(mode) {
                            return Err(syn::Error::new_spanned(
                                mode,
                                format!(
                                    "op `{}`: declared mode `{mode}` is outside `target_into`",
                                    op.name
                                ),
                            ));
                        }
                    }
                    if target.is_empty() && op.into_rationale.is_none() {
                        return Err(syn::Error::new_spanned(
                            &op.name,
                            format!(
                                "op `{}`: an empty `target_into` requires `into_rationale`",
                                op.name
                            ),
                        ));
                    }
                }
                None if self.destination_policy || op.into_rationale.is_some() => {
                    return Err(syn::Error::new_spanned(
                        &op.name,
                        format!("op `{}`: missing `target_into` decision", op.name),
                    ));
                }
                None => {}
            }
            if let Some(reason) = &op.into_rationale {
                if reason.value().trim().is_empty() {
                    return Err(syn::Error::new_spanned(
                        reason,
                        "`into_rationale` must not be blank",
                    ));
                }
            }
            let class = op.destination_class.as_ref().map(|c| c.to_string());
            if self.destination_policy && class.is_none() {
                return Err(syn::Error::new_spanned(
                    &op.name,
                    format!("op `{}`: missing `destination_class` decision", op.name),
                ));
            }
            if let Some(class) = &class {
                if !matches!(
                    class.as_str(),
                    "materializing" | "view_transform" | "non_concrete" | "opaque_state"
                ) {
                    return Err(syn::Error::new_spanned(
                        op.destination_class.as_ref().unwrap_or(&op.name),
                        format!(
                            "op `{}`: unknown `destination_class` `{class}`; expected materializing, view_transform, non_concrete or opaque_state",
                            op.name
                        ),
                    ));
                }
                let target_empty = op.target_into.as_ref().is_some_and(|t| t.is_empty());
                match class.as_str() {
                    "materializing" => {
                        if !op.target_into.as_ref().is_some_and(|t| !t.is_empty()) {
                            return Err(syn::Error::new_spanned(
                                &op.name,
                                format!(
                                    "op `{}`: materializing ops require a non-empty `target_into`",
                                    op.name
                                ),
                            ));
                        }
                    }
                    "view_transform" | "non_concrete" | "opaque_state" => {
                        if !target_empty || !op.into.is_empty() {
                            return Err(syn::Error::new_spanned(
                                &op.name,
                                format!(
                                    "op `{}`: `{class}` ops must declare empty `into` and `target_into`",
                                    op.name
                                ),
                            ));
                        }
                        if op.into_rationale.is_none() {
                            return Err(syn::Error::new_spanned(
                                &op.name,
                                format!("op `{}`: `{class}` ops require `into_rationale`", op.name),
                            ));
                        }
                    }
                    _ => {}
                }
                if class == "view_transform" {
                    let route = op.view_route.as_ref().map(|r| r.to_string());
                    match route.as_deref() {
                        Some("metadata_view" | "conditional_view" | "materializing") => {}
                        Some(other) => {
                            return Err(syn::Error::new_spanned(
                                op.view_route.as_ref().unwrap_or(&op.name),
                                format!(
                                    "op `{}`: unknown `view_route` `{other}`; expected metadata_view, conditional_view or materializing",
                                    op.name
                                ),
                            ));
                        }
                        None => {
                            return Err(syn::Error::new_spanned(
                                &op.name,
                                format!(
                                    "op `{}`: a `view_transform` requires `view_route`",
                                    op.name
                                ),
                            ));
                        }
                    }
                } else if op.view_route.is_some() {
                    return Err(syn::Error::new_spanned(
                        op.view_route.as_ref().unwrap_or(&op.name),
                        format!(
                            "op `{}`: `view_route` is only valid with `destination_class: view_transform`",
                            op.name
                        ),
                    ));
                }
                if class == "non_concrete" && op.layers.iter().any(|l| l == "concrete") {
                    return Err(syn::Error::new_spanned(
                        &op.name,
                        format!(
                            "op `{}`: a `non_concrete` op must not list the `concrete` layer",
                            op.name
                        ),
                    ));
                }
            }
            let aliasing = op.destructive_aliasing.as_ref().map(|a| a.to_string());
            if self.destination_policy && aliasing.is_none() {
                return Err(syn::Error::new_spanned(
                    &op.name,
                    format!("op `{}`: missing `destructive_aliasing` decision", op.name),
                ));
            }
            if let Some(aliasing) = &aliasing {
                match aliasing.as_str() {
                    "forbidden" => {
                        if op.destructive_aliasing_rationale.is_some() {
                            return Err(syn::Error::new_spanned(
                                op.destructive_aliasing_rationale.as_ref().unwrap(),
                                format!(
                                    "op `{}`: `destructive_aliasing_rationale` requires `destructive_aliasing: allowed`",
                                    op.name
                                ),
                            ));
                        }
                    }
                    "allowed" => {
                        let Some(reason) = &op.destructive_aliasing_rationale else {
                            return Err(syn::Error::new_spanned(
                                &op.name,
                                format!(
                                    "op `{}`: `destructive_aliasing: allowed` requires `destructive_aliasing_rationale`",
                                    op.name
                                ),
                            ));
                        };
                        if reason.value().trim().is_empty() {
                            return Err(syn::Error::new_spanned(
                                reason,
                                "`destructive_aliasing_rationale` must not be blank",
                            ));
                        }
                    }
                    other => {
                        return Err(syn::Error::new_spanned(
                            op.destructive_aliasing.as_ref().unwrap_or(&op.name),
                            format!(
                                "op `{}`: unknown `destructive_aliasing` `{other}`; expected allowed or forbidden",
                                op.name
                            ),
                        ));
                    }
                }
            } else if op.destructive_aliasing_rationale.is_some() {
                return Err(syn::Error::new_spanned(
                    op.destructive_aliasing_rationale.as_ref().unwrap(),
                    "`destructive_aliasing_rationale` requires `destructive_aliasing: allowed`",
                ));
            }
            if op.operands.is_empty() {
                return Err(syn::Error::new_spanned(
                    &op.name,
                    format!("op `{}` needs at least one operand", op.name),
                ));
            }
        }
        for (i, ex) in self.exceptions.iter().enumerate() {
            if self.exceptions[..i].iter().any(|e| e.id == ex.id) {
                return Err(syn::Error::new_spanned(
                    &ex.id,
                    format!("duplicate exception id `{}`", ex.id),
                ));
            }
            if !matches!(ex.status.to_string().as_str(), "retained" | "retired") {
                return Err(syn::Error::new_spanned(
                    &ex.status,
                    format!(
                        "exception `{}`: `status` must be `retained` or `retired`",
                        ex.id
                    ),
                ));
            }
            if ex.symbols.is_empty() {
                return Err(syn::Error::new_spanned(
                    &ex.id,
                    format!("exception `{}`: `symbols` must not be empty", ex.id),
                ));
            }
        }
        Ok(())
    }
}

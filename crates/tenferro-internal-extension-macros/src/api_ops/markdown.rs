//! Markdown rendering of one registry family section.

use super::{error_text, tidy, LayerKind, Op, Registry};
use quote::quote;

fn esc(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

fn mode_list<'a>(modes: impl Iterator<Item = &'a syn::Ident>) -> String {
    let text = modes
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if text.is_empty() {
        "—".to_owned()
    } else {
        text
    }
}

/// Generated method names of an op, e.g. `svd`, `svd_with`, `svd_into (overwrite)`.
fn suffixes(op: &Op) -> String {
    let n = op.name.to_string();
    let mut parts = vec![format!("`{n}`")];
    if op.options.is_some() {
        parts.push(format!("`{n}_with`"));
    }
    if !op.into.is_empty() {
        let modes = mode_list(op.into.iter());
        parts.push(format!("`{n}_into` ({modes})"));
    }
    parts.join(", ")
}

/// Renders the deterministic Markdown section for the registry.
pub(crate) fn render(reg: &Registry) -> String {
    let mut out = format!("## {}\n\n", reg.family);
    out.push_str("| Op |");
    for l in &reg.layers {
        out.push_str(&format!(" {} |", l.name));
    }
    out.push_str(" Suffixes |\n|---|");
    for _ in &reg.layers {
        out.push_str("---|");
    }
    out.push_str("---|\n");
    for op in &reg.ops {
        out.push_str(&format!("| `{}` |", op.name));
        for l in &reg.layers {
            let cell = if op.layers.contains(&l.name) {
                match &l.kind {
                    LayerKind::DescribeOnly => "described".to_owned(),
                    LayerKind::Generate(g) => g.trait_name.to_string(),
                }
            } else {
                "—".to_owned()
            };
            out.push_str(&format!(" {cell} |"));
        }
        out.push_str(&format!(" {} |\n", esc(&suffixes(op))));
    }
    out.push('\n');
    if reg.ops.iter().any(|op| op.target_into.is_some()) {
        out.push_str("### Destination policy\n\n");
        out.push_str(
            "Current modes come from `into:`. Planned modes are targets not yet declared. ",
        );
        out.push_str("Modes outside the target are intentionally out of scope. ");
        out.push_str("This matrix does not certify backend, device, layout, dtype, allocation, or destructive-aliasing behavior; aliasing is recorded per op in the `Aliasing` column and no registered `_into` entry allows destructive input/destination aliasing.\n\n");
        if reg.ops.iter().any(|op| op.destination_class.is_some()) {
            let classes = [
                "materializing",
                "view_transform",
                "non_concrete",
                "opaque_state",
            ];
            let counts = classes
                .iter()
                .map(|class| {
                    let count = reg
                        .ops
                        .iter()
                        .filter(|op| op.destination_class.as_ref().is_some_and(|c| c == class))
                        .count();
                    format!("`{class}` {count}")
                })
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!("Classification counts: {counts}.\n\n"));
        }
        out.push_str("| Op | Class | View route | Aliasing | Current | Target | Planned | Rationale |\n|---|---|---|---|---|---|---|---|\n");
        for op in &reg.ops {
            let current = mode_list(op.into.iter());
            let (target, planned) = op.target_into.as_ref().map_or_else(
                || ("Undecided".to_owned(), "—".to_owned()),
                |target| {
                    (
                        mode_list(target.iter()),
                        mode_list(target.iter().filter(|mode| !op.into.contains(mode))),
                    )
                },
            );
            let rationale = op
                .into_rationale
                .as_ref()
                .map_or_else(|| "—".to_owned(), |s| esc(&s.value()));
            let class = op
                .destination_class
                .as_ref()
                .map_or_else(|| "unclassified".to_owned(), ToString::to_string);
            let view_route = op
                .view_route
                .as_ref()
                .map_or_else(|| "—".to_owned(), ToString::to_string);
            let aliasing = match op
                .destructive_aliasing
                .as_ref()
                .map(ToString::to_string)
                .as_deref()
            {
                Some("allowed") => {
                    let reason = op
                        .destructive_aliasing_rationale
                        .as_ref()
                        .map_or_else(String::new, |s| format!(": {}", esc(&s.value())));
                    format!("allowed{reason}")
                }
                Some("forbidden") => "forbidden".to_owned(),
                _ => "unclassified".to_owned(),
            };
            out.push_str(&format!(
                "| `{}` | {class} | {view_route} | {aliasing} | {current} | {target} | {planned} | {rationale} |\n",
                op.name
            ));
        }
        out.push('\n');
    }
    for op in &reg.ops {
        let output = &op.output;
        out.push_str(&format!("### {}\n\n", op.name));
        out.push_str(&format!("{}\n\n", op.summary.value()));
        match &op.options {
            Some(opts) => out.push_str(&format!("- Options: `{}`\n", tidy(&quote!(#opts)))),
            None => out.push_str("- Options: none\n"),
        }
        out.push_str(&format!("- Output: `{}`\n", tidy(&quote!(#output))));
        for (layer, sig) in &op.signatures {
            out.push_str(&format!("- Signature ({layer}): `{}`\n", sig.value()));
        }
        out.push_str(&format!("- Dtypes: {}\n", op.dtypes.value()));
        out.push_str(&format!("- Layout: {}\n", op.layout.value()));
        let errs = op
            .errors
            .iter()
            .map(|e| format!("`{}`", error_text(e)))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(&format!("- Errors: {errs}\n"));
        if op.omissions.is_empty() {
            out.push_str("- Omissions: none\n");
        } else {
            out.push_str("- Omissions:\n");
            for o in &op.omissions {
                out.push_str(&format!("  - {}\n", o.value()));
            }
        }
        out.push('\n');
    }
    if !reg.exceptions.is_empty() {
        out.push_str("### Exceptions\n\n");
        out.push_str(
            "| ID | Status | Symbols | Scope | Category | Owner | Reason | Verification | Exit condition |\n",
        );
        out.push_str("|---|---|---|---|---|---|---|---|---|\n");
        for e in &reg.exceptions {
            let declaration = match (&e.distinct_from, &e.alias_of) {
                (Some(op), _) => format!("Distinct from `{}`: ", op.value()),
                (None, Some(op)) => format!("Alias of `{}`: ", op.value()),
                (None, None) => String::new(),
            };
            let symbols = e
                .symbols
                .iter()
                .map(|s| format!("`{}`", s.value()))
                .collect::<Vec<_>>()
                .join("<br>");
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | `{}` | {} | {} | {} |\n",
                e.id,
                e.status,
                esc(&symbols),
                esc(&e.scope.value()),
                esc(&e.category.value()),
                esc(&e.owner_module.value()),
                esc(&format!("{declaration}{}", e.reason.value())),
                esc(&e.verification.value()),
                esc(&e.exit_condition.value()),
            ));
        }
        out.push('\n');
    }
    out
}

//! The guards of the generated core grammar (#2552 §4.4), signed axes
//! (§3.2), the E05 no-copy contract and the generated documentation (§4.5).

use std::collections::BTreeMap;

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    AsView, Conj, DType, Dest, DotGeneralConfig, DotGeneralOptions, ErrorKind, StridedSliceSpec,
    Tensor, TensorRead, TensorView, TypedTensor,
};

use crate::api::registry::{api_docs_sync, API_EXCEPTIONS, API_OPS};
use crate::CoreOps;

type TR<T> = Result<T, Box<dyn std::error::Error>>;

fn bits(t: &Tensor) -> TR<Vec<u64>> {
    let mut out: Vec<u64> = t.shape().iter().map(|&d| d as u64).collect();
    out.push(u64::MAX);
    match t.dtype() {
        DType::F64 => out.extend(t.as_slice::<f64>()?.iter().map(|x| x.to_bits())),
        DType::C64 => out.extend(
            t.as_slice::<Complex64>()?
                .iter()
                .flat_map(|x| [x.re.to_bits(), x.im.to_bits()]),
        ),
        other => return Err(format!("unexpected dtype {other:?}").into()),
    }
    Ok(out)
}

fn base() -> TR<TypedTensor<f64>> {
    Ok(TypedTensor::from_vec_col_major(
        vec![2, 3],
        vec![0.5, -1.25, 2.0, 0.75, 3.5, -0.25],
    )?)
}

// ------------------------------------------------------------ 1. forwarding

#[test]
fn core_ops_sealed_method_is_implemented_in_crate() -> TR<()> {
    let value = base()?;
    // In-crate code can construct the private token; outside crates cannot.
    crate::CoreOps::__sealed(&value, crate::private::Token);
    Ok(())
}

#[test]
fn ops_with_options_forward_to_op_with_default_options() -> TR<()> {
    let with_options: Vec<&str> = API_OPS
        .iter()
        .filter(|op| op.options != "none" && op.layers.contains(&"concrete"))
        .map(|op| op.name)
        .collect();
    assert_eq!(
        with_options,
        ["dot_general"],
        "every op with options needs a case"
    );

    let mut e = CpuEngine::serial();
    let a = Tensor::from_typed(base()?);
    let s = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    let cfg = DotGeneralConfig {
        lhs_contracting_dims: [1usize].into_iter().collect(),
        rhs_contracting_dims: [0usize].into_iter().collect(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    assert_eq!(
        bits(&s.dot_general(&a, cfg.clone(), &mut e)?)?,
        bits(&s.dot_general_with(&a, cfg, &DotGeneralOptions::default(), &mut e)?)?
    );
    Ok(())
}

// ---------------------------------------------------------- 2. input shapes

/// The logical elements of `view` in a fresh compact tensor.
fn compact(view: &tenferro_tensor::TypedTensorView<'_, f64>) -> TR<Tensor> {
    let (m, n) = (view.shape()[0], view.shape()[1]);
    let mut data = Vec::with_capacity(m * n);
    for col in 0..n {
        for row in 0..m {
            data.push(*view.get(&[row, col]).ok_or("index")?);
        }
    }
    Ok(Tensor::from_typed(TypedTensor::from_vec_col_major(
        vec![m, n],
        data,
    )?))
}

#[test]
fn every_input_kind_returns_the_owned_result() -> TR<()> {
    let mut e = CpuEngine::serial();
    let typed = base()?;
    let owned = Tensor::from_typed(typed.duplicate()?);
    let check = |label: &str,
                 logical: &Tensor,
                 unary: Tensor,
                 binary: Tensor,
                 e: &mut CpuEngine|
     -> TR<()> {
        assert_eq!(
            bits(&unary)?,
            bits(&logical.exp(e)?)?,
            "exp of the {label} input"
        );
        assert_eq!(
            bits(&binary)?,
            bits(&logical.add(logical, e)?)?,
            "add of the {label} input"
        );
        Ok(())
    };
    check(
        "owned",
        &owned,
        owned.exp(&mut e)?,
        owned.add(&owned, &mut e)?,
        &mut e,
    )?;
    let r = owned.as_read();
    check(
        "compact view",
        &owned,
        r.exp(&mut e)?,
        r.add(&r, &mut e)?,
        &mut e,
    )?;
    for (label, view) in [
        ("transposed", typed.as_view().transpose_view([1, 0])?),
        (
            "negative-stride",
            typed
                .as_view()
                .slice_view(&[StridedSliceSpec::reverse(), StridedSliceSpec::reverse()])?,
        ),
    ] {
        let logical = compact(&view)?;
        let r = view.as_read();
        check(label, &logical, r.exp(&mut e)?, r.add(&r, &mut e)?, &mut e)?;
        let typed_unary = Tensor::from_typed(view.exp(&mut e)?);
        let typed_binary = Tensor::from_typed(view.add(&view, &mut e)?);
        check(
            &format!("typed {label}"),
            &logical,
            typed_unary,
            typed_binary,
            &mut e,
        )?;
    }
    let tu = Tensor::from_typed(typed.exp(&mut e)?);
    let tb = Tensor::from_typed(typed.add(&typed, &mut e)?);
    check("typed", &owned, tu, tb, &mut e)?;
    Ok(())
}

// ------------------------------------------------------------------ 3. _into

#[test]
fn declared_into_modes_match_core_registry() {
    let mut into: Vec<(&str, &[&str])> = API_OPS
        .iter()
        .filter(|op| !op.into.is_empty())
        .map(|op| (op.name, op.into))
        .collect();
    into.sort_unstable_by_key(|(name, _)| *name);
    let names: Vec<&str> = into.iter().map(|(name, _)| *name).collect();
    assert_eq!(
        names,
        [
            "abs",
            "add",
            "cast",
            "clamp",
            "compare",
            "concatenate",
            "conj",
            "convert",
            "cos",
            "div",
            "dot_general",
            "dynamic_slice",
            "dynamic_update_slice",
            "embed_diag",
            "erf",
            "erfc",
            "exp",
            "expm1",
            "extract_diag",
            "gather",
            "gelu",
            "gelu_tanh",
            "layer_norm",
            "log",
            "log1p",
            "log_softmax",
            "masked_log_softmax",
            "masked_softmax",
            "matmul",
            "maximum",
            "minimum",
            "mul",
            "neg",
            "pad",
            "pow",
            "reduce_max",
            "reduce_max_keepdims",
            "reduce_mean",
            "reduce_mean_keepdims",
            "reduce_min",
            "reduce_min_keepdims",
            "reduce_prod",
            "reduce_prod_keepdims",
            "reduce_sum",
            "reduce_sum_keepdims",
            "reduce_sum_squares",
            "rem",
            "rms_norm",
            "rsqrt",
            "scale_complex",
            "scale_real",
            "scatter",
            "sigmoid",
            "sign",
            "silu",
            "sin",
            "softmax",
            "softplus",
            "sqrt",
            "sub",
            "take_along_axis",
            "tanh",
            "tril",
            "triu",
            "where_select",
            "xlogy",
        ]
    );
    for (name, modes) in into {
        match name {
            "matmul" | "dot_general" => {
                assert_eq!(modes, ["overwrite", "accumulate", "scaled"], "{name}");
            }
            _ => {
                assert_eq!(modes, ["overwrite"], "{name}");
            }
        }
    }
}

type IntoCase = (
    &'static str,
    fn(&TypedTensor<f64>, &mut CpuEngine) -> TR<Tensor>,
    fn(
        &TypedTensor<f64>,
        &mut CpuEngine,
        Dest<tenferro_tensor::TypedTensorWrite<'_, f64>>,
    ) -> tenferro_tensor::Result<()>,
);

/// Every declared `_into` with the allocating form it must match bit for bit.
fn into_cases() -> [IntoCase; 6] {
    [
        (
            "add",
            |a, e| Ok(Tensor::from_typed(a.add(a, e)?)),
            |a, e, d| a.add_into(a, e, d),
        ),
        (
            "sub",
            |a, e| Ok(Tensor::from_typed(a.sub(a, e)?)),
            |a, e, d| a.sub_into(a, e, d),
        ),
        (
            "mul",
            |a, e| Ok(Tensor::from_typed(a.mul(a, e)?)),
            |a, e, d| a.mul_into(a, e, d),
        ),
        (
            "div",
            |a, e| Ok(Tensor::from_typed(a.div(a, e)?)),
            |a, e, d| a.div_into(a, e, d),
        ),
        (
            "neg",
            |a, e| Ok(Tensor::from_typed(a.neg(e)?)),
            |a, e, d| a.neg_into(e, d),
        ),
        (
            "conj",
            |a, e| Ok(Tensor::from_typed(a.conj(e)?)),
            |a, e, d| a.conj_into(e, d),
        ),
    ]
}

#[test]
fn into_overwrite_never_reads_the_destination() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = base()?;
    for (name, owned, into) in into_cases() {
        let want = owned(&a, &mut e)?;
        for poison in [f64::NAN, -0.0, f64::INFINITY] {
            let mut out = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![poison; 6])?;
            into(&a, &mut e, Dest::overwrite(&mut out))?;
            assert_eq!(
                bits(&Tensor::from_typed(out))?,
                bits(&want)?,
                "{name}: poison {poison}"
            );
        }
    }
    Ok(())
}

// ----------------------------------------- 4. undeclared modes are rejected

#[test]
fn undeclared_into_modes_are_unsupported_before_any_write() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = base()?;
    let sentinel = vec![7.5_f64, -3.25, 1.0, 2.0, 3.0, 4.0];
    type Mk = fn(&mut TypedTensor<f64>) -> Dest<tenferro_tensor::TypedTensorWrite<'_, f64>>;
    let modes: [(&str, Mk); 2] = [
        ("accumulate", |out| Dest::accumulate(out)),
        ("scaled", |out| Dest::scaled(out, 2.0, 0.0)),
    ];
    for (name, _, into) in into_cases() {
        for (label, mk) in modes {
            let mut out = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], sentinel.clone())?;
            let err = into(&a, &mut e, mk(&mut out)).expect_err(label);
            assert_eq!(err.kind(), ErrorKind::Unsupported, "{name} {label}: {err}");
            assert_eq!(
                out.host_data()?,
                &sentinel[..],
                "{name} {label} touched the destination"
            );
        }
    }
    Ok(())
}

#[test]
fn dot_general_with_conjugates_the_requested_operand() -> TR<()> {
    let mut e = CpuEngine::serial();
    let l = Tensor::from_vec_col_major(
        vec![1, 2],
        vec![Complex64::new(1.0, 2.0), Complex64::new(0.0, -1.0)],
    )?;
    let r = Tensor::from_vec_col_major(
        vec![2, 1],
        vec![Complex64::new(3.0, 0.5), Complex64::new(1.0, 1.0)],
    )?;
    let cfg = DotGeneralConfig {
        lhs_contracting_dims: [1usize].into_iter().collect(),
        rhs_contracting_dims: [0usize].into_iter().collect(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    let conj_l = l.conj(&mut e)?;
    let want = conj_l.dot_general(&r, cfg.clone(), &mut e)?;
    let got = l.dot_general_with(
        &r,
        cfg,
        &DotGeneralOptions::default().lhs(Conj::Yes),
        &mut e,
    )?;
    assert_eq!(bits(&got)?, bits(&want)?);
    Ok(())
}

// ---------------------------------------------------------- signed axes
// The traced layer is covered by `tests/integration/signed_axes.rs` (it needs
// the CPU engine registration, a dev-dependency that links its own runtime).

#[test]
fn negative_axes_equal_rank_minus_one_on_the_concrete_layer() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = Tensor::from_typed(base()?);
    assert_eq!(
        bits(&a.reduce_sum(Some(&[-1]), &mut e)?)?,
        bits(&a.reduce_sum(Some(&[1]), &mut e)?)?
    );
    assert_eq!(
        bits(&a.softmax(-1, &mut e)?)?,
        bits(&a.softmax(1, &mut e)?)?
    );
    assert_eq!(
        bits(&Tensor::concatenate(&[&a, &a], -1, &mut e)?)?,
        bits(&Tensor::concatenate(&[&a, &a], 1, &mut e)?)?
    );
    assert_eq!(
        bits(&a.transpose(&[-1, 0], &mut e)?)?,
        bits(&a.transpose(&[1, 0], &mut e)?)?
    );
    let err = a
        .reduce_sum(Some(&[-3]), &mut e)
        .expect_err("axis -3 of rank 2");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    Ok(())
}

// ------------------------------------------------- E05: metadata, no copy

#[test]
fn metadata_queries_and_views_do_not_copy() -> TR<()> {
    let typed = base()?;
    let data = typed.host_data()?;
    let view = typed.as_view();
    // Shape and dtype are descriptor reads.
    assert_eq!(view.shape(), typed.shape());
    assert_eq!(typed.as_read().dtype(), DType::F64);
    // A transposed view addresses the same elements.
    let t = view.transpose_view([1, 0])?;
    assert!(std::ptr::eq(t.get(&[2, 1]).ok_or("index")?, &data[5]));
    // A reversed view addresses the same elements from the other end.
    let r = view.slice_view(&[StridedSliceSpec::reverse(), StridedSliceSpec::reverse()])?;
    assert!(std::ptr::eq(r.get(&[0, 0]).ok_or("index")?, &data[5]));
    // `as_read` of an owned tensor borrows it.
    let owned = Tensor::from_typed(typed.duplicate()?);
    let read: TensorRead<'_> = owned.as_read();
    assert!(read.as_tensor().is_some_and(|t| std::ptr::eq(t, &owned)));
    Ok(())
}

// --------------------------------------------------------- exception table

#[test]
fn exception_table_lists_concrete_symbols() {
    let ids: Vec<&str> = API_EXCEPTIONS.iter().map(|e| e.id).collect();
    assert_eq!(
        ids,
        [
            "E04", "E05", "E06", "E09", "E10", "E16", "E17", "E18", "E19", "E24", "E25", "E26",
            "E27", "E28", "E29", "E30", "E31", "E32", "E33", "E34", "E35", "E36", "E37", "E38",
            "E39", "E40", "E41", "E42", "E43", "E44", "E45", "E46", "E47"
        ]
    );
    let allowlist = include_str!("../../../../../api/allowlist.txt");
    let e06 = API_EXCEPTIONS
        .iter()
        .find(|e| e.id == "E06")
        .map(|e| e.symbols);
    for symbol in e06.unwrap_or_default() {
        assert!(
            allowlist.lines().any(|line| line.trim() == *symbol),
            "E06 symbol {symbol} is missing from api/allowlist.txt"
        );
    }
}

// --------------------------------------------------------- generated docs

#[test]
fn api_docs_are_current() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/spec/generated/api-ops.md"
    );
    let current = std::fs::read_to_string(path).expect("read docs/spec/generated/api-ops.md");
    let expected = api_docs_sync(&current);
    if std::env::var_os("UPDATE_API_DOCS").is_some() {
        std::fs::write(path, &expected).expect("write docs/spec/generated/api-ops.md");
        return;
    }
    assert!(
        current == expected,
        "docs/spec/generated/api-ops.md is stale; run \
         `UPDATE_API_DOCS=1 cargo test -p tenferro-runtime api_docs_are_current`"
    );
}

// ------------------------------------------------ options only where they mean something

/// #2552 Q14: an operation has an options type and an `_with` form only when
/// it has semantic options. The set of options-bearing operations is fixed, every
/// options type has at least one field, and the generated method names of each
/// operation are exactly `op`, `op_with` (iff options) and `op_into` (iff `into`).
#[test]
fn options_exist_exactly_for_the_operations_that_declare_them() {
    use crate::api::registry::api_ops_markdown;

    let mut with_options: Vec<&str> = API_OPS
        .iter()
        .filter(|op| op.options != "none")
        .map(|op| op.name)
        .collect();
    with_options.sort_unstable();
    assert_eq!(with_options, ["dot_general"]);

    // Every declared options type is non-empty: a derived `Debug` prints
    // `Name { field: .. }` for a struct with fields and only `Name` for an
    // empty one.
    let defaults: &[(&str, String)] = &[(
        "DotGeneralOptions",
        format!("{:?}", tenferro_tensor::DotGeneralOptions::default()),
    )];
    for op in API_OPS.iter().filter(|op| op.options != "none") {
        let name = op.options.rsplit("::").next().unwrap_or(op.options);
        let (_, shown) = defaults
            .iter()
            .find(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("no default for options type {name} of {}", op.name));
        assert!(
            shown.contains(" { "),
            "{name} of {} has no field: {shown}",
            op.name
        );
    }

    let md = api_ops_markdown();
    for op in API_OPS {
        let mut want = vec![format!("`{}`", op.name)];
        if op.options != "none" {
            want.push(format!("`{}_with`", op.name));
        }
        if !op.into.is_empty() {
            want.push(format!("`{}_into` ({})", op.name, op.into.join(", ")));
        }
        let row = md
            .lines()
            .find(|line| line.starts_with(&format!("| `{}` |", op.name)))
            .unwrap_or_else(|| panic!("no table row for {}", op.name));
        let cell = row.trim_end_matches(" |").rsplit("| ").next().unwrap_or("");
        assert_eq!(cell, want.join(", "), "{}", op.name);
    }
}

#[test]
fn conj_into_refuses_dtypes_outside_conjugation_before_writing() -> TR<()> {
    let mut e = CpuEngine::serial();
    let ints = Tensor::from_vec_col_major(vec![2], vec![1_i32, -2])?;
    assert!(
        ints.conj(&mut e).is_err(),
        "the allocating conj refuses i32"
    );
    let mut out = Tensor::from_vec_col_major(vec![2], vec![99_i32, 98])?;
    let err = ints
        .conj_into(&mut e, Dest::overwrite(&mut out))
        .expect_err("conj_into refuses i32 like conj");
    assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    assert_eq!(out.as_slice::<i32>()?, &[99, 98]);

    let flags = Tensor::from_vec_col_major(vec![2], vec![true, false])?;
    let mut out = Tensor::from_vec_col_major(vec![2], vec![false, true])?;
    let err = flags
        .conj_into(&mut e, Dest::overwrite(&mut out))
        .expect_err("conj_into refuses bool");
    assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    assert_eq!(out.as_slice::<bool>()?, &[false, true]);
    Ok(())
}

#[test]
fn integer_div_into_by_zero_is_a_numerical_failure() -> TR<()> {
    let mut e = CpuEngine::serial();
    let lhs = Tensor::from_vec_col_major(vec![2], vec![7_i32, 9])?;
    let rhs = Tensor::from_vec_col_major(vec![2], vec![1_i32, 0])?;
    assert_eq!(
        lhs.div(&rhs, &mut e).expect_err("allocating").kind(),
        ErrorKind::NumericalFailure
    );
    let mut out = Tensor::from_vec_col_major(vec![2], vec![0_i32, 0])?;
    let err = lhs
        .div_into(&rhs, &mut e, Dest::overwrite(&mut out))
        .expect_err("div_into by zero");
    assert_eq!(err.kind(), ErrorKind::NumericalFailure, "{err}");
    Ok(())
}

// ------------------------------------- destination classification (#3359)

const VIEW_TRANSFORMS: [(&str, &str); 8] = [
    ("reshape", "conditional_view"),
    ("broadcast_in_dim", "metadata_view"),
    ("transpose", "metadata_view"),
    ("reverse", "materializing"),
    ("slice", "metadata_view"),
    ("expand_dims", "conditional_view"),
    ("squeeze", "conditional_view"),
    ("moveaxis", "metadata_view"),
];

const NON_CONCRETE: [(&str, &[&str]); 10] = [
    ("select", &["traced", "eager"]),
    ("stack", &["traced", "eager"]),
    ("index_select", &["traced", "eager"]),
    ("slice_axis", &["traced", "eager"]),
    ("take_axis", &["traced", "eager"]),
    ("take_rows", &["eager"]),
    ("take_cols", &["eager"]),
    ("take_block", &["eager"]),
    ("dynamic_truncate", &["traced"]),
    ("pad_to_match", &["traced"]),
];

#[test]
fn destination_classification_covers_every_core_entry() {
    let mut counts = BTreeMap::new();
    for op in API_OPS {
        assert_ne!(
            op.destination_class, "unclassified",
            "{} has no destination_class",
            op.name
        );
        assert_ne!(
            op.destructive_aliasing, "unclassified",
            "{} has no destructive_aliasing decision",
            op.name
        );
        *counts.entry(op.destination_class).or_insert(0usize) += 1;
        match op.destination_class {
            "materializing" => {
                assert!(!op.target_into.is_empty(), "{}", op.name);
                assert!(op.view_route.is_empty(), "{}", op.name);
            }
            "view_transform" => {
                assert!(op.into.is_empty(), "{}", op.name);
                assert!(op.target_into.is_empty(), "{}", op.name);
                assert!(!op.into_rationale.is_empty(), "{}", op.name);
                assert!(matches!(
                    op.view_route,
                    "metadata_view" | "conditional_view" | "materializing"
                ));
            }
            "non_concrete" => {
                assert!(op.into.is_empty(), "{}", op.name);
                assert!(op.target_into.is_empty(), "{}", op.name);
                assert!(!op.into_rationale.is_empty(), "{}", op.name);
                assert!(op.view_route.is_empty(), "{}", op.name);
                assert!(!op.layers.contains(&"concrete"), "{}", op.name);
            }
            other => panic!("{} has unexpected class {other}", op.name),
        }
    }
    assert_eq!(counts.get("materializing"), Some(&68));
    assert_eq!(counts.get("view_transform"), Some(&8));
    assert_eq!(counts.get("non_concrete"), Some(&10));
    assert_eq!(counts.get("opaque_state"), None);
    assert_eq!(API_OPS.len(), 86);
}

#[test]
fn view_transforms_and_non_concrete_entries_keep_their_surface_and_routes() {
    for (name, route) in VIEW_TRANSFORMS {
        let op = API_OPS
            .iter()
            .find(|op| op.name == name)
            .unwrap_or_else(|| panic!("missing view transform {name}"));
        assert_eq!(op.destination_class, "view_transform", "{name}");
        assert_eq!(op.view_route, route, "{name}");
        assert!(op.into.is_empty(), "{name} must not declare an _into mode");
        assert!(op.target_into.is_empty(), "{name} must not target _into");
        assert_eq!(op.layers, ["concrete", "traced", "eager"], "{name} layers");
        assert!(
            op.into_rationale.contains("no destination spelling"),
            "{name}"
        );
        assert_eq!(op.destructive_aliasing, "forbidden", "{name}");
    }
    for (name, layers) in NON_CONCRETE {
        let op = API_OPS
            .iter()
            .find(|op| op.name == name)
            .unwrap_or_else(|| panic!("missing non-concrete entry {name}"));
        assert_eq!(op.destination_class, "non_concrete", "{name}");
        assert!(op.into.is_empty(), "{name} must not declare an _into mode");
        assert!(op.target_into.is_empty(), "{name} must not target _into");
        assert_eq!(op.layers, layers, "{name} layers");
        assert!(op.view_route.is_empty(), "{name}");
        assert!(!op.into_rationale.is_empty(), "{name}");
        assert_eq!(op.destructive_aliasing, "forbidden", "{name}");
    }
    assert!(
        API_OPS
            .iter()
            .all(|op| op.destructive_aliasing == "forbidden"),
        "a registered core entry allowing destructive aliasing needs an explicit exception"
    );
}

#[test]
fn view_transform_semantics_stay_unchanged() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = base()?;

    // A compact reshape returns the column-major element order in distinct storage.
    let reshaped = Tensor::from_typed(a.reshape(&[6], &mut e)?);
    assert_eq!(reshaped.shape(), &[6]);
    assert_eq!(
        reshaped.as_slice::<f64>()?,
        &[0.5, -1.25, 2.0, 0.75, 3.5, -0.25]
    );
    assert_ne!(
        reshaped.as_slice::<f64>()?.as_ptr(),
        a.host_data()?.as_ptr(),
        "compact reshape must return an owned result, not alias the input"
    );

    // A noncompact transform materializes the logical order of the strided view.
    let transposed = a.as_view().transpose_view([1, 0])?;
    let logical = compact(&transposed)?;
    assert_eq!(
        bits(&Tensor::from_typed(transposed.reshape(&[6], &mut e)?))?,
        bits(&logical.reshape(&[6], &mut e)?)?
    );
    assert_eq!(
        bits(&Tensor::from_typed(transposed.reverse(&[0], &mut e)?))?,
        bits(&logical.reverse(&[0], &mut e)?)?
    );
    // The supported explicit copy of a strided view into distinct storage.
    let copied = transposed.to_col_major()?;
    assert_eq!(bits(&Tensor::from_typed(copied))?, bits(&logical)?);

    // A zero-stride broadcast view reads the same values as the concrete call.
    let vector = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    let read = vector.as_read();
    let broadcast_view = read.clone().broadcast_in_dim_view(&[2, 3], &[0])?;
    let TensorView::F64(typed_broadcast) = broadcast_view.tensor_view().ok_or("host view")? else {
        return Err("expected f64 broadcast view".into());
    };
    assert_eq!(typed_broadcast.shape(), &[2, 3]);
    assert_eq!(typed_broadcast.strides(), &[1, 0]);
    assert_eq!(
        bits(&read.broadcast_in_dim(&[2, 3], &[0], &mut e)?)?,
        bits(&Tensor::from_vec_col_major(
            vec![2, 3],
            vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
        )?)?
    );

    // Signed-axis moveaxis keeps the transpose semantics.
    assert_eq!(
        bits(&Tensor::from_typed(a.moveaxis(&[-1], &[0], &mut e)?))?,
        bits(&Tensor::from_typed(a.transpose(&[1, 0], &mut e)?))?
    );
    Ok(())
}

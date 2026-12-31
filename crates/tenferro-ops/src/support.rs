//! Support inventory generated from [`Op::support`].

use tenferro_core::{
    engine::{EngineTarget, Placement},
    layout::Layout,
    op::{Dims, Meta, Op, Support},
    storage::Domain,
    target::{Coeff, TargetMeta, TargetMode},
    tensor::DType,
};

use crate::cast::{Cast, Convert};
use crate::map::{BinaryOp, Map, MapOp, TernaryOp};
use crate::random::{RngAlgorithm, RngFoldIn, RngInteger, RngNormal, RngSplit, RngUniform};

/// The random core-op names ported by T8.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::support::STAGE2_T8_NAMES;
/// assert_eq!(STAGE2_T8_NAMES.len(), 5);
/// ```
pub const STAGE2_T8_NAMES: &[&str] = &[
    "rng_fold_in",
    "rng_integer",
    "rng_normal",
    "rng_split",
    "rng_uniform",
];

/// One row of the generated support inventory.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::support::support_table;
/// assert!(!support_table().is_empty());
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupportRow {
    /// Old core-op name from the frozen capability inventory.
    pub name: &'static str,
    /// Operation family.
    pub family: &'static str,
    /// Support for a host compact overwrite destination.
    pub host_compact: Support,
    /// Support for a host non-compact overwrite destination.
    pub host_staged: Support,
    /// Support for a host combine destination.
    pub host_combine: Support,
    /// Support on a device target.
    pub device: Support,
}

fn family(name: &str) -> &'static str {
    match name {
        "exp" | "log" | "expm1" | "log1p" | "erf" | "erfc" | "sin" | "cos" | "tanh" | "sqrt"
        | "rsqrt" | "pow" | "xlogy" | "sigmoid" | "silu" | "softplus" | "gelu" | "gelu_tanh" => {
            "analytic"
        }
        "convert" | "cast" => "conversion",
        "rng_split" | "rng_fold_in" | "rng_uniform" | "rng_normal" | "rng_integer" => "random",
        _ => "elementwise",
    }
}

fn map_inputs(op: &Map) -> Vec<Meta> {
    let f64_meta = || Meta::new(DType::F64, Dims::new(&[2]));
    match op.op() {
        MapOp::Unary(_) | MapOp::ScaleReal(_) | MapOp::ScaleComplex(_) | MapOp::Fill(_) => {
            vec![f64_meta()]
        }
        MapOp::Binary(_) => vec![f64_meta(), f64_meta()],
        MapOp::Ternary(TernaryOp::Clamp) => vec![f64_meta(), f64_meta(), f64_meta()],
        MapOp::Ternary(TernaryOp::WhereSelect) => {
            vec![
                Meta::new(DType::Bool, Dims::new(&[2])),
                f64_meta(),
                f64_meta(),
            ]
        }
    }
}

fn output_meta(name: &str, op: &Map) -> Meta {
    let dtype = match name {
        "compare" => DType::Bool,
        "convert" | "cast" => DType::F64,
        _ => match op.op() {
            MapOp::Binary(BinaryOp::Compare(_)) => DType::Bool,
            _ => DType::F64,
        },
    };
    Meta::new(dtype, Dims::new(&[2]))
}

fn target_meta<'a>(
    output: &'a Meta,
    layout: &'a Layout,
    mode: TargetMode,
    placement: Placement,
) -> TargetMeta<'a> {
    TargetMeta {
        meta: output,
        layout: Some(layout),
        mode,
        placement,
    }
}

fn row(name: &'static str, op: &dyn Op, inputs: &[Meta], output: &Meta) -> SupportRow {
    let dims: Vec<usize> = output
        .dims
        .iter()
        .map(|dim| dim.concrete().unwrap_or(1))
        .collect();
    let compact = Layout::compact(&dims).expect("compact layout");
    let compact_strides = strided_kernel::col_major_strides(&dims);
    let staged_strides: Vec<isize> = compact_strides.iter().map(|&stride| stride * 2).collect();
    let staged = Layout::new(&dims, &staged_strides, 0).expect("staged layout");
    let host = EngineTarget::host();
    let device = EngineTarget::device(Domain::new());
    let overwrite = TargetMode::Overwrite;
    let combine = TargetMode::Combine {
        alpha: Coeff::real(1.0),
        beta: Coeff::real(1.0),
    };
    let compact_target = [target_meta(output, &compact, overwrite, Placement::Host)];
    let staged_target = [target_meta(output, &staged, overwrite, Placement::Host)];
    let combine_target = [target_meta(output, &compact, combine, Placement::Host)];
    let device_target = [target_meta(output, &compact, overwrite, Placement::Device)];
    SupportRow {
        name,
        family: family(name),
        host_compact: op.support(&host, inputs, &compact_target),
        host_staged: op.support(&host, inputs, &staged_target),
        host_combine: op.support(&host, inputs, &combine_target),
        device: op.support(&device, inputs, &device_target),
    }
}

/// Builds the support inventory for every op registered by this crate.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::Support;
/// use tenferro_route_ops::support::support_table;
/// let row = support_table()
///     .into_iter()
///     .find(|row| row.name == "exp")
///     .unwrap();
/// assert_eq!(row.host_compact, Support::Native);
/// ```
pub fn support_table() -> Vec<SupportRow> {
    let mut rows = Vec::with_capacity(Map::NAMES.len() + 2 + STAGE2_T8_NAMES.len());
    for &name in Map::NAMES {
        let Some(op) = Map::named(name) else {
            continue;
        };
        let inputs = map_inputs(&op);
        let output = output_meta(name, &op);
        rows.push(row(name, &op, &inputs, &output));
    }
    let input = [Meta::new(DType::F64, Dims::new(&[2]))];
    let output = Meta::new(DType::F64, Dims::new(&[2]));
    rows.push(row("convert", &Convert { to: DType::F64 }, &input, &output));
    rows.push(row("cast", &Cast { to: DType::F64 }, &input, &output));
    let key = Meta::new(DType::I32, Dims::new(&[2]));
    let bound = Meta::new(DType::I32, Dims::new(&[]));
    for &name in STAGE2_T8_NAMES {
        let Some(op) = t8_op(name) else {
            continue;
        };
        let (inputs, output) = match name {
            "rng_split" => (
                vec![key.clone()],
                Meta::new(DType::I32, Dims::new(&[1, 2])),
            ),
            "rng_fold_in" => (
                vec![key.clone(), bound.clone()],
                Meta::new(DType::I32, Dims::new(&[2])),
            ),
            "rng_uniform" | "rng_normal" => (
                vec![key.clone()],
                Meta::new(DType::F64, Dims::new(&[2])),
            ),
            "rng_integer" => (
                vec![key.clone(), bound.clone(), bound.clone()],
                Meta::new(DType::I32, Dims::new(&[2])),
            ),
            _ => unreachable!(),
        };
        rows.push(row(name, &*op, &inputs, &output));
    }
    rows
}

fn t8_op(name: &str) -> Option<Box<dyn Op>> {
    let algorithm = RngAlgorithm::Philox4x32_10;
    let op: Box<dyn Op> = match name {
        "rng_split" => Box::new(RngSplit::new(algorithm, [1, 2])),
        "rng_fold_in" => Box::new(RngFoldIn::new(algorithm)),
        "rng_uniform" => Box::new(RngUniform::new(algorithm, DType::F64, [2])),
        "rng_normal" => Box::new(RngNormal::new(algorithm, DType::F64, [2])),
        "rng_integer" => Box::new(RngInteger::new(algorithm, DType::I32, [2])),
        _ => return None,
    };
    Some(op)
}

/// The set of old core-op names registered by this crate.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::support::registered_names;
/// assert_eq!(registered_names().len(), 44);
/// ```
pub fn registered_names() -> Vec<&'static str> {
    let mut names: Vec<_> = Map::NAMES.to_vec();
    names.extend(["convert", "cast"]);
    names.extend(STAGE2_T8_NAMES);
    names
}

/// Checks the registered names against the frozen capability inventory.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::support::registered_names;
/// assert!(registered_names().contains(&"exp"));
/// ```
pub fn registered_set() -> std::collections::BTreeSet<&'static str> {
    registered_names().into_iter().collect()
}

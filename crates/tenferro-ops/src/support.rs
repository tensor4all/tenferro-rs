//! Support inventory generated from [`Op::support`].

use tenferro_core::{
    engine::{EngineTarget, Placement},
    layout::Layout,
    op::{Dims, Meta, Metas, Op, Shapes, Support},
    storage::Domain,
    target::{Coeff, TargetMeta, TargetMode},
    tensor::DType,
};

use crate::cast::{Cast, Convert};
use crate::contraction::{DotGeneral, MatMul};
use crate::dynamic::{DynamicTruncate, PadToMatch};
use crate::indexing::{
    DynamicSlice, DynamicUpdateSlice, Gather, IndexSelect, Scatter, TakeAlongAxis, TakeAxis,
    TakeBlock, TakeCols, TakeRows,
};
use crate::map::{BinaryOp, Map, MapOp, TernaryOp};
use crate::norm::Norm;
use crate::random::{Random, RngAlgorithm};
use crate::reduce::Reduce;
use crate::softmax::Softmax;
use crate::structural::{
    BroadcastInDim, Concatenate, EmbedDiag, ExpandDims, ExtractDiag, MoveAxis, Pad, Reshape,
    Reverse, Slice, SliceAxis, Squeeze, Stack, Transpose, Tril, Triu,
};

/// The structural, indexing and dynamic-extent core-op names.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::support::STAGE2_T5_NAMES;
/// assert_eq!(STAGE2_T5_NAMES.len(), 28);
/// ```
pub const STAGE2_T5_NAMES: &[&str] = &[
    "broadcast_in_dim",
    "concatenate",
    "dynamic_slice",
    "dynamic_truncate",
    "dynamic_update_slice",
    "embed_diag",
    "expand_dims",
    "extract_diag",
    "gather",
    "index_select",
    "moveaxis",
    "pad",
    "pad_to_match",
    "reshape",
    "reverse",
    "scatter",
    "slice",
    "slice_axis",
    "squeeze",
    "stack",
    "take_along_axis",
    "take_axis",
    "take_block",
    "take_cols",
    "take_rows",
    "transpose",
    "tril",
    "triu",
];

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
        "reduce_sum"
        | "reduce_max"
        | "reduce_min"
        | "reduce_prod"
        | "reduce_sum_squares"
        | "reduce_mean"
        | "reduce_sum_keepdims"
        | "reduce_mean_keepdims"
        | "reduce_max_keepdims"
        | "reduce_min_keepdims"
        | "reduce_prod_keepdims" => "reduction",
        "softmax" | "log_softmax" | "masked_softmax" | "masked_log_softmax" => "softmax",
        "layer_norm" | "rms_norm" => "normalization",
        "dot_general" | "matmul" => "contraction",
        "reshape" | "transpose" | "broadcast_in_dim" | "expand_dims" | "squeeze" | "moveaxis"
        | "slice" | "slice_axis" | "reverse" | "concatenate" | "pad" | "extract_diag"
        | "embed_diag" | "tril" | "triu" | "stack" => "structural",
        "gather"
        | "scatter"
        | "dynamic_slice"
        | "dynamic_update_slice"
        | "index_select"
        | "take_axis"
        | "take_rows"
        | "take_cols"
        | "take_block"
        | "take_along_axis" => "indexing",
        "dynamic_truncate" | "pad_to_match" => "dynamic",
        "rng_split" | "rng_fold_in" | "rng_uniform" | "rng_normal" | "rng_integer" => "random",
        _ => "elementwise",
    }
}

fn t5_op(name: &str) -> Option<Box<dyn Op>> {
    let op: Box<dyn Op> = match name {
        "reshape" => Box::new(Reshape { shape: vec![2] }),
        "transpose" => Box::new(Transpose { perm: vec![0] }),
        "broadcast_in_dim" => Box::new(BroadcastInDim {
            shape: vec![2],
            dims: vec![0],
        }),
        "expand_dims" => Box::new(ExpandDims { axes: vec![] }),
        "squeeze" => Box::new(Squeeze { axes: vec![] }),
        "moveaxis" => Box::new(MoveAxis {
            source: vec![],
            destination: vec![],
        }),
        "slice" => Box::new(Slice {
            starts: vec![0],
            limits: vec![2],
            strides: vec![1],
        }),
        "slice_axis" => Box::new(SliceAxis {
            axis: 0,
            start: 0,
            end: 2,
        }),
        "reverse" => Box::new(Reverse { axes: vec![0] }),
        "concatenate" => Box::new(Concatenate { axis: 0 }),
        "pad" => Box::new(Pad {
            edge_padding_low: vec![0],
            edge_padding_high: vec![0],
            interior_padding: vec![0],
        }),
        "extract_diag" => Box::new(ExtractDiag {
            axis_a: 0,
            axis_b: 1,
        }),
        "embed_diag" => Box::new(EmbedDiag {
            axis_a: 0,
            axis_b: 1,
        }),
        "tril" => Box::new(Tril { k: 0 }),
        "triu" => Box::new(Triu { k: 0 }),
        "stack" => Box::new(Stack { axis: 0 }),
        "pad_to_match" => Box::new(PadToMatch { axis: 0 }),
        "dynamic_truncate" => Box::new(DynamicTruncate { axis: 0 }),
        "gather" => Box::new(Gather {
            offset_dims: vec![],
            collapsed_slice_dims: vec![0],
            start_index_map: vec![0],
            index_vector_dim: 1,
            slice_sizes: vec![1],
        }),
        "scatter" => Box::new(Scatter {
            update_window_dims: vec![],
            inserted_window_dims: vec![0],
            scatter_dims_to_operand_dims: vec![0],
            index_vector_dim: 1,
        }),
        "dynamic_slice" => Box::new(DynamicSlice {
            slice_sizes: vec![2],
        }),
        "dynamic_update_slice" => Box::new(DynamicUpdateSlice),
        "index_select" => Box::new(IndexSelect {
            axis: 0,
            positions: vec![0],
        }),
        "take_axis" => Box::new(TakeAxis {
            axis: 0,
            indices: vec![0],
        }),
        "take_rows" => Box::new(TakeRows { rows: vec![0] }),
        "take_cols" => Box::new(TakeCols { cols: vec![0] }),
        "take_block" => Box::new(TakeBlock {
            rows: vec![0],
            cols: vec![0],
        }),
        "take_along_axis" => Box::new(TakeAlongAxis { axis: 0 }),
        _ => return None,
    };
    Some(op)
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
        .map(|dim| dim.concrete().expect("concrete support shape"))
        .collect();
    let compact = Layout::compact(&dims).expect("compact layout");
    let staged_strides: Vec<isize> = compact.strides().iter().map(|&stride| stride * 2).collect();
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

fn inferred_output<O: Op>(op: &O, inputs: &[Meta]) -> Meta {
    let mut shapes = Shapes::new();
    let mut outputs = Metas::new();
    op.infer(&mut shapes, inputs, &mut outputs)
        .expect("support op infers");
    outputs[0].clone()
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
    let mut rows = Vec::with_capacity(
        Map::NAMES.len()
            + 4
            + Reduce::NAMES.len()
            + Softmax::NAMES.len()
            + Norm::NAMES.len()
            + STAGE2_T5_NAMES.len()
            + STAGE2_T8_NAMES.len(),
    );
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
    let matrix = Dims::new(&[2, 2]);
    let matrix_inputs = [
        Meta::new(DType::F64, matrix.clone()),
        Meta::new(DType::F64, matrix.clone()),
    ];
    let matrix_output = Meta::new(DType::F64, matrix);
    let dot_general = DotGeneral::new(&[1], &[0], &[], &[]);
    rows.push(row(
        "dot_general",
        &dot_general,
        &matrix_inputs,
        &matrix_output,
    ));
    rows.push(row("matmul", &MatMul, &matrix_inputs, &matrix_output));
    let reduce_input = [Meta::new(DType::F64, Dims::new(&[2, 3]))];
    for &name in Reduce::NAMES {
        let Some(op) = Reduce::named(name) else {
            continue;
        };
        let output = inferred_output(&op, &reduce_input);
        rows.push(row(name, &op, &reduce_input, &output));
    }
    for &name in Softmax::NAMES {
        let Some(op) = Softmax::named(name) else {
            continue;
        };
        let inputs = if op.is_masked() {
            vec![
                Meta::new(DType::F64, Dims::new(&[2, 3])),
                Meta::new(DType::Bool, Dims::new(&[3])),
            ]
        } else {
            vec![Meta::new(DType::F64, Dims::new(&[2, 3]))]
        };
        let output = inferred_output(&op, &inputs);
        rows.push(row(name, &op, &inputs, &output));
    }
    let norm_input = [Meta::new(DType::F64, Dims::new(&[2, 3]))];
    for &name in Norm::NAMES {
        let Some(op) = Norm::named(name) else {
            continue;
        };
        let output = inferred_output(&op, &norm_input);
        rows.push(row(name, &op, &norm_input, &output));
    }
    let t5_input = [Meta::new(DType::F64, Dims::new(&[2]))];
    let t5_output = Meta::new(DType::F64, Dims::new(&[2]));
    for &name in STAGE2_T5_NAMES {
        if let Some(op) = t5_op(name) {
            rows.push(row(name, &*op, &t5_input, &t5_output));
        }
    }
    let key = Meta::new(DType::I32, Dims::new(&[2]));
    let bound = Meta::new(DType::I32, Dims::new(&[]));
    for &name in STAGE2_T8_NAMES {
        let Some(op) = t8_op(name) else {
            continue;
        };
        let (inputs, output) = match name {
            "rng_split" => (vec![key.clone()], Meta::new(DType::I32, Dims::new(&[1, 2]))),
            "rng_fold_in" => (
                vec![key.clone(), bound.clone()],
                Meta::new(DType::I32, Dims::new(&[2])),
            ),
            "rng_uniform" | "rng_normal" => {
                (vec![key.clone()], Meta::new(DType::F64, Dims::new(&[2])))
            }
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
        "rng_split" => Box::new(Random::split(algorithm, [1, 2])),
        "rng_fold_in" => Box::new(Random::fold_in(algorithm)),
        "rng_uniform" => Box::new(Random::uniform(algorithm, DType::F64, [2])),
        "rng_normal" => Box::new(Random::normal(algorithm, DType::F64, [2])),
        "rng_integer" => Box::new(Random::integer(algorithm, DType::I32, [2])),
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
/// assert_eq!(registered_names().len(), 91);
/// ```
pub fn registered_names() -> Vec<&'static str> {
    let mut names: Vec<_> = Map::NAMES.to_vec();
    names.extend(["convert", "cast", "dot_general", "matmul"]);
    names.extend_from_slice(Reduce::NAMES);
    names.extend_from_slice(Softmax::NAMES);
    names.extend_from_slice(Norm::NAMES);
    names.extend_from_slice(STAGE2_T5_NAMES);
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

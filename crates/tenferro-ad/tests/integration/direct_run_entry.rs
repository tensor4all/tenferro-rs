//! tenferro-rs#2874 stages 2–3: `Runtime::run_direct` skips the event-domain
//! envelope on a host engine and runs eligible CPU elementwise and structural
//! instructions through the pre-validated light engine entry.
//!
//! Counted at the source:
//! - `run_direct_count` / `run_direct_fallback_count` (direct entry vs `run_cached`)
//! - `light_kernel_count` / `light_fallback_count` (light kernel vs standard dispatch)
//! - `cpu_capability_lookup_count` / `cpu_injectivity_validation_count` (0 on warm light runs)

use std::any::Any;
use std::hash::Hasher;
use std::sync::Arc;

use num_complex::{Complex32, Complex64};
use tenferro_cpu::{
    cpu_capability_lookup_count as cap_lookups, cpu_injectivity_validation_count as inj_checks,
    CpuEngine, Pool,
};
use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::extension::{
    define_extension_runtime, ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionOp,
    ExtensionShapeContext,
};
use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder};
use tenferro_runtime::{
    light_fallback_count as light_fallbacks, light_kernel_count as light_hits,
    run_direct_count as direct, run_direct_fallback_count as fallback, CompiledGraph, DType,
    ExecutionEngine, GraphCompiler, Runtime, Tensor, TensorRead,
};
use tenferro_tensor::{DotGeneralConfig, Engine, SliceConfig, StridedSliceSpec, TensorView};

fn runtime() -> Runtime {
    let mut rb = Runtime::builder();
    rb.register_engine(tenferro_cpu::runtime_engine_registration(&CpuEngine::serial()).unwrap())
        .unwrap();
    rb.build().unwrap()
}

fn assert_tensors_bitwise_equal(a: &Tensor, b: &Tensor, label: &str) {
    assert_eq!(a.dtype(), b.dtype(), "{label}: dtype mismatch");
    assert_eq!(a.shape(), b.shape(), "{label}: shape mismatch");
    match a.dtype() {
        DType::F32 => {
            let sa = a.as_slice::<f32>().unwrap();
            let sb = b.as_slice::<f32>().unwrap();
            assert_eq!(sa.len(), sb.len(), "{label}: len mismatch");
            for (i, (&u, &v)) in sa.iter().zip(sb.iter()).enumerate() {
                assert_eq!(
                    u.to_bits(),
                    v.to_bits(),
                    "{label}: f32 bit mismatch at {i}: {u:?} ({:#x}) != {v:?} ({:#x})",
                    u.to_bits(),
                    v.to_bits()
                );
            }
        }
        DType::F64 => {
            let sa = a.as_slice::<f64>().unwrap();
            let sb = b.as_slice::<f64>().unwrap();
            assert_eq!(sa.len(), sb.len(), "{label}: len mismatch");
            for (i, (&u, &v)) in sa.iter().zip(sb.iter()).enumerate() {
                assert_eq!(
                    u.to_bits(),
                    v.to_bits(),
                    "{label}: f64 bit mismatch at {i}: {u:?} ({:#x}) != {v:?} ({:#x})",
                    u.to_bits(),
                    v.to_bits()
                );
            }
        }
        DType::I32 => {
            assert_eq!(
                a.as_slice::<i32>().unwrap(),
                b.as_slice::<i32>().unwrap(),
                "{label}: i32 mismatch"
            );
        }
        DType::I64 => {
            assert_eq!(
                a.as_slice::<i64>().unwrap(),
                b.as_slice::<i64>().unwrap(),
                "{label}: i64 mismatch"
            );
        }
        DType::Bool => {
            assert_eq!(
                a.as_slice::<bool>().unwrap(),
                b.as_slice::<bool>().unwrap(),
                "{label}: bool mismatch"
            );
        }
        DType::C32 => {
            let sa = a.as_slice::<Complex32>().unwrap();
            let sb = b.as_slice::<Complex32>().unwrap();
            assert_eq!(sa.len(), sb.len(), "{label}: len mismatch");
            for (i, (&u, &v)) in sa.iter().zip(sb.iter()).enumerate() {
                assert_eq!(
                    (u.re.to_bits(), u.im.to_bits()),
                    (v.re.to_bits(), v.im.to_bits()),
                    "{label}: c32 bit mismatch at {i}: {u:?} != {v:?}"
                );
            }
        }
        DType::C64 => {
            let sa = a.as_slice::<Complex64>().unwrap();
            let sb = b.as_slice::<Complex64>().unwrap();
            assert_eq!(sa.len(), sb.len(), "{label}: len mismatch");
            for (i, (&u, &v)) in sa.iter().zip(sb.iter()).enumerate() {
                assert_eq!(
                    (u.re.to_bits(), u.im.to_bits()),
                    (v.re.to_bits(), v.im.to_bits()),
                    "{label}: c64 bit mismatch at {i}: {u:?} != {v:?}"
                );
            }
        }
        other => panic!("{label}: unexpected dtype {other:?}"),
    }
}

/// Run a compiled graph three ways (`Runtime::run`, `run_direct_without_light`,
/// `run_direct` with light record) and require bitwise-equal outputs plus
/// zero warm capability lookups, injectivity validations, and light fallbacks.
fn assert_three_way_bitwise_equal(
    rt: &Runtime,
    engine: &mut CpuEngine,
    graph: &CompiledGraph,
    reads: &[TensorRead<'_>],
    expected_light_hits: u64,
    label: &str,
) {
    let target = engine.target();
    let prepared = rt
        .prepare(graph, reads, std::slice::from_ref(&target))
        .unwrap_or_else(|e| panic!("{label}: prepare failed: {e}"));

    let via_run: Vec<Tensor> = rt
        .run(&mut [&mut *engine], &prepared, reads)
        .unwrap_or_else(|e| panic!("{label}: run failed: {e}"))
        .into_iter()
        .map(|o| o.into_tensor(&mut *engine).unwrap())
        .collect();

    let via_direct_no_light: Vec<Tensor> = rt
        .run_direct_without_light(&mut *engine, &prepared, reads)
        .unwrap_or_else(|e| panic!("{label}: run_direct_without_light failed: {e}"))
        .into_iter()
        .map(|o| o.into_tensor(&mut *engine).unwrap())
        .collect();
    assert!(
        !prepared.has_light_program(),
        "{label}: run_direct_without_light must not build a light record"
    );

    // Cold light run builds the light record on `prepared`.
    let cold_light: Vec<Tensor> = rt
        .run_direct(&mut *engine, &prepared, reads)
        .unwrap_or_else(|e| panic!("{label}: cold run_direct failed: {e}"))
        .into_iter()
        .map(|o| o.into_tensor(&mut *engine).unwrap())
        .collect();
    assert!(
        prepared.has_light_program(),
        "{label}: expected a light record to be built"
    );

    // Warm light run: must pay zero capability lookups, zero injectivity checks,
    // zero fallbacks, and hit the expected light kernels.
    let (h0, lf0, cap0, inj0) = (light_hits(), light_fallbacks(), cap_lookups(), inj_checks());
    let warm_light: Vec<Tensor> = rt
        .run_direct(&mut *engine, &prepared, reads)
        .unwrap_or_else(|e| panic!("{label}: warm run_direct failed: {e}"))
        .into_iter()
        .map(|o| o.into_tensor(&mut *engine).unwrap())
        .collect();
    assert_eq!(
        light_hits() - h0,
        expected_light_hits,
        "{label}: unexpected light_kernel_count delta"
    );
    assert_eq!(
        light_fallbacks() - lf0,
        0,
        "{label}: unexpected light_fallback_count delta"
    );
    assert_eq!(
        cap_lookups() - cap0,
        0,
        "{label}: warm light run must do 0 capability lookups"
    );
    assert_eq!(
        inj_checks() - inj0,
        0,
        "{label}: warm light run must do 0 injectivity validation passes"
    );

    assert_eq!(via_run.len(), via_direct_no_light.len());
    assert_eq!(via_run.len(), cold_light.len());
    assert_eq!(via_run.len(), warm_light.len());
    for i in 0..via_run.len() {
        assert_tensors_bitwise_equal(
            &via_run[i],
            &via_direct_no_light[i],
            &format!("{label}[{i}] run vs direct-no-light"),
        );
        assert_tensors_bitwise_equal(
            &via_run[i],
            &cold_light[i],
            &format!("{label}[{i}] run vs cold-light"),
        );
        assert_tensors_bitwise_equal(
            &via_run[i],
            &warm_light[i],
            &format!("{label}[{i}] run vs warm-light"),
        );
    }
}

fn compile_unary(op: CoreSemanticOp, dtype: DType, shape: &[usize]) -> CompiledGraph {
    let mut b = SemanticProgramBuilder::new();
    let dims: Vec<DimExpr> = shape.iter().copied().map(DimExpr::Const).collect();
    let x = b.input(ProgramInputSpec::new(dtype, dims)).unwrap();
    let y = b.add_op(op, &[x]).unwrap()[0];
    let frozen = b.finish(&[y]).unwrap();
    GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap()
}

fn compile_binary(
    op: CoreSemanticOp,
    dtype: DType,
    lhs_shape: &[usize],
    rhs_shape: &[usize],
) -> CompiledGraph {
    let mut b = SemanticProgramBuilder::new();
    let ldims: Vec<DimExpr> = lhs_shape.iter().copied().map(DimExpr::Const).collect();
    let rdims: Vec<DimExpr> = rhs_shape.iter().copied().map(DimExpr::Const).collect();
    let x = b.input(ProgramInputSpec::new(dtype, ldims)).unwrap();
    let y = b.input(ProgramInputSpec::new(dtype, rdims)).unwrap();
    let z = b.add_op(op, &[x, y]).unwrap()[0];
    let frozen = b.finish(&[z]).unwrap();
    GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap()
}

/// `tanh(x*x + x)` over 8 elements: an elementwise region plus a command.
fn graph() -> CompiledGraph {
    let mut b = SemanticProgramBuilder::new();
    let x = b
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(8)]))
        .unwrap();
    let sq = b.add_op(CoreSemanticOp::Mul, &[x, x]).unwrap()[0];
    let sum = b.add_op(CoreSemanticOp::Add, &[sq, x]).unwrap()[0];
    let t = b.add_op(CoreSemanticOp::Tanh, &[sum]).unwrap()[0];
    let frozen = b.finish(&[t]).unwrap();
    GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap()
}

#[test]
fn run_direct_is_bitwise_equal_to_run_cached_and_skips_the_envelope() {
    let rt = runtime();
    let g = graph();
    let x = Tensor::from_vec_col_major(vec![8], vec![0.1f64, -0.2, 0.3, 0.4, 1.5, -2.5, 0.0, 7.0])
        .unwrap();
    let reads = [TensorRead::from_tensor(&x)];
    let mut engine = CpuEngine::serial();
    let target = engine.target();
    let prepared = rt
        .prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();

    let (d0, f0) = (direct(), fallback());
    let via_cached = rt.run_cached(&mut engine, &prepared, &reads).unwrap();
    assert_eq!(
        (direct(), fallback()),
        (d0, f0),
        "run_cached is not counted"
    );
    let via_direct_no_light = rt
        .run_direct_without_light(&mut engine, &prepared, &reads)
        .unwrap();
    let via_direct = rt.run_direct(&mut engine, &prepared, &reads).unwrap();
    assert_eq!(direct() - d0, 2, "the host engine takes the direct entry");
    assert_eq!(fallback() - f0, 0, "no envelope for these calls");
    assert!(prepared.has_light_program());

    let a = via_cached[0].read().as_tensor().unwrap();
    let b = via_direct_no_light[0].read().as_tensor().unwrap();
    let c = via_direct[0].read().as_tensor().unwrap();
    assert_tensors_bitwise_equal(a, b, "cached vs direct-no-light");
    assert_tensors_bitwise_equal(a, c, "cached vs direct-light");
}

#[test]
fn stage3_light_entry_matches_bitwise_across_all_unary_and_binary_variants() {
    let rt = runtime();
    let mut engine = CpuEngine::serial();

    // Positive inputs for log/sqrt/rsqrt/log1p plus general values for others.
    let f32_pos =
        Tensor::from_vec_col_major(vec![2, 3], vec![0.125f32, 0.5, 1.0, 1.75, 2.5, 4.25]).unwrap();
    let f32_gen =
        Tensor::from_vec_col_major(vec![2, 3], vec![-2.5f32, -0.0, 0.0, 0.5, 1.25, 3.0]).unwrap();
    let f64_pos =
        Tensor::from_vec_col_major(vec![2, 3], vec![0.125f64, 0.5, 1.0, 1.75, 2.5, 4.25]).unwrap();
    let f64_gen =
        Tensor::from_vec_col_major(vec![2, 3], vec![-2.5f64, -0.0, 0.0, 0.5, 1.25, 3.0]).unwrap();
    let i32_a = Tensor::from_vec_col_major(vec![2, 3], vec![-7i32, -1, 0, 2, 5, 11]).unwrap();
    let i32_b = Tensor::from_vec_col_major(vec![2, 3], vec![2i32, 3, 1, 2, 0, 3]).unwrap();
    let i32_nz = Tensor::from_vec_col_major(vec![2, 3], vec![2i32, -3, 1, 2, 4, -5]).unwrap();
    let i64_a = Tensor::from_vec_col_major(vec![2, 3], vec![-7i64, -1, 0, 2, 5, 11]).unwrap();
    let i64_b = Tensor::from_vec_col_major(vec![2, 3], vec![2i64, 3, 1, 2, 0, 3]).unwrap();
    let i64_nz = Tensor::from_vec_col_major(vec![2, 3], vec![2i64, -3, 1, 2, 4, -5]).unwrap();
    let c32_a = Tensor::from_vec_col_major(
        vec![2, 2],
        vec![
            Complex32::new(0.5, 0.25),
            Complex32::new(0.0, 0.0),
            Complex32::new(-1.5, 2.0),
            Complex32::new(1.0, -0.75),
        ],
    )
    .unwrap();
    let c32_pos = Tensor::from_vec_col_major(
        vec![2, 2],
        vec![
            Complex32::new(0.5, 0.25),
            Complex32::new(1.25, -0.5),
            Complex32::new(2.0, 1.0),
            Complex32::new(0.75, 0.75),
        ],
    )
    .unwrap();
    let c64_a = Tensor::from_vec_col_major(
        vec![2, 2],
        vec![
            Complex64::new(0.5, 0.25),
            Complex64::new(0.0, 0.0),
            Complex64::new(-1.5, 2.0),
            Complex64::new(1.0, -0.75),
        ],
    )
    .unwrap();
    let c64_pos = Tensor::from_vec_col_major(
        vec![2, 2],
        vec![
            Complex64::new(0.5, 0.25),
            Complex64::new(1.25, -0.5),
            Complex64::new(2.0, 1.0),
            Complex64::new(0.75, 0.75),
        ],
    )
    .unwrap();

    // 1. All unary analytic ops (float + complex).
    let analytic_ops = [
        ("exp", CoreSemanticOp::Exp),
        ("log", CoreSemanticOp::Log),
        ("sin", CoreSemanticOp::Sin),
        ("cos", CoreSemanticOp::Cos),
        ("tanh", CoreSemanticOp::Tanh),
        ("sqrt", CoreSemanticOp::Sqrt),
        ("rsqrt", CoreSemanticOp::Rsqrt),
        ("expm1", CoreSemanticOp::Expm1),
        ("log1p", CoreSemanticOp::Log1p),
    ];
    for (name, op) in analytic_ops {
        for (dtype, tensor, tag) in [
            (DType::F32, &f32_pos, "f32"),
            (DType::F64, &f64_pos, "f64"),
            (DType::C32, &c32_pos, "c32"),
            (DType::C64, &c64_pos, "c64"),
        ] {
            let g = compile_unary(op.clone(), dtype, tensor.shape());
            let reads = [TensorRead::from_tensor(tensor)];
            assert_three_way_bitwise_equal(
                &rt,
                &mut engine,
                &g,
                &reads,
                1,
                &format!("{name}/{tag}"),
            );
        }
    }
    for (dtype, tensor, tag) in [(DType::F32, &f32_gen, "f32"), (DType::F64, &f64_gen, "f64")] {
        let g = compile_unary(CoreSemanticOp::Erf, dtype, tensor.shape());
        let reads = [TensorRead::from_tensor(tensor)];
        assert_three_way_bitwise_equal(&rt, &mut engine, &g, &reads, 1, &format!("erf/{tag}"));
    }

    // 2. All unary basic ops (Neg, Conj, Abs, Sign).
    for (name, op, skip_int) in [
        ("neg", CoreSemanticOp::Neg, false),
        ("conj", CoreSemanticOp::Conj, true),
        ("abs", CoreSemanticOp::Abs, false),
        ("sign", CoreSemanticOp::Sign, false),
    ] {
        for (dtype, tensor, tag) in [
            (DType::F32, &f32_gen, "f32"),
            (DType::F64, &f64_gen, "f64"),
            (DType::C32, &c32_a, "c32"),
            (DType::C64, &c64_a, "c64"),
        ] {
            let g = compile_unary(op.clone(), dtype, tensor.shape());
            let reads = [TensorRead::from_tensor(tensor)];
            assert_three_way_bitwise_equal(
                &rt,
                &mut engine,
                &g,
                &reads,
                1,
                &format!("{name}/{tag}"),
            );
        }
        if !skip_int {
            for (dtype, tensor, tag) in [(DType::I32, &i32_a, "i32"), (DType::I64, &i64_a, "i64")] {
                let g = compile_unary(op.clone(), dtype, tensor.shape());
                let reads = [TensorRead::from_tensor(tensor)];
                assert_three_way_bitwise_equal(
                    &rt,
                    &mut engine,
                    &g,
                    &reads,
                    1,
                    &format!("{name}/{tag}"),
                );
            }
        }
    }

    // 3. All binary ops (same-shape).
    let binary_all = [
        ("add", CoreSemanticOp::Add),
        ("sub", CoreSemanticOp::Sub),
        ("mul", CoreSemanticOp::Mul),
        ("div", CoreSemanticOp::Div),
        ("pow", CoreSemanticOp::Pow),
    ];
    for (name, op) in binary_all {
        for (dtype, lhs, rhs, tag) in [
            (DType::F32, &f32_pos, &f32_pos, "f32"),
            (DType::F64, &f64_pos, &f64_pos, "f64"),
            (DType::C32, &c32_pos, &c32_pos, "c32"),
            (DType::C64, &c64_pos, &c64_pos, "c64"),
        ] {
            let g = compile_binary(op.clone(), dtype, lhs.shape(), rhs.shape());
            let reads = [TensorRead::from_tensor(lhs), TensorRead::from_tensor(rhs)];
            assert_three_way_bitwise_equal(
                &rt,
                &mut engine,
                &g,
                &reads,
                1,
                &format!("{name}/{tag}"),
            );
        }
        let (rhs32, rhs64) = if matches!(op, CoreSemanticOp::Div) {
            (&i32_nz, &i64_nz)
        } else {
            (&i32_b, &i64_b)
        };
        for (dtype, lhs, rhs, tag) in [
            (DType::I32, &i32_a, rhs32, "i32"),
            (DType::I64, &i64_a, rhs64, "i64"),
        ] {
            let g = compile_binary(op.clone(), dtype, lhs.shape(), rhs.shape());
            let reads = [TensorRead::from_tensor(lhs), TensorRead::from_tensor(rhs)];
            assert_three_way_bitwise_equal(
                &rt,
                &mut engine,
                &g,
                &reads,
                1,
                &format!("{name}/{tag}"),
            );
        }
    }
    for (name, op) in [
        ("rem", CoreSemanticOp::Rem),
        ("maximum", CoreSemanticOp::Maximum),
        ("minimum", CoreSemanticOp::Minimum),
    ] {
        let (rhs32, rhs64) = if matches!(op, CoreSemanticOp::Rem) {
            (&i32_nz, &i64_nz)
        } else {
            (&i32_b, &i64_b)
        };
        for (dtype, lhs, rhs, tag) in [
            (DType::F32, &f32_gen, &f32_pos, "f32"),
            (DType::F64, &f64_gen, &f64_pos, "f64"),
            (DType::I32, &i32_a, rhs32, "i32"),
            (DType::I64, &i64_a, rhs64, "i64"),
        ] {
            let g = compile_binary(op.clone(), dtype, lhs.shape(), rhs.shape());
            let reads = [TensorRead::from_tensor(lhs), TensorRead::from_tensor(rhs)];
            assert_three_way_bitwise_equal(
                &rt,
                &mut engine,
                &g,
                &reads,
                1,
                &format!("{name}/{tag}"),
            );
        }
    }

    // 4. Integer error parity (division by zero and negative exponent, including empty + rank-0 scalar).
    for (op, rhs_scalar, label) in [
        (CoreSemanticOp::Div, 0i32, "i32_div_zero_empty"),
        (CoreSemanticOp::Rem, 0i32, "i32_rem_zero_empty"),
        (CoreSemanticOp::Pow, -2i32, "i32_pow_neg_empty"),
    ] {
        let g = compile_binary(op, DType::I32, &[0], &[]);
        let empty = Tensor::from_vec_col_major(vec![0], Vec::<i32>::new()).unwrap();
        let scalar = Tensor::from_vec_col_major(vec![], vec![rhs_scalar]).unwrap();
        let reads = [
            TensorRead::from_tensor(&empty),
            TensorRead::from_tensor(&scalar),
        ];
        let target = engine.target();
        let prepared = rt
            .prepare(&g, &reads, std::slice::from_ref(&target))
            .unwrap();
        assert!(
            rt.run(&mut [&mut engine], &prepared, &reads).is_err(),
            "{label}: run must error"
        );
        assert!(
            rt.run_direct_without_light(&mut engine, &prepared, &reads)
                .is_err(),
            "{label}: direct-no-light must error"
        );
        assert!(
            rt.run_direct(&mut engine, &prepared, &reads).is_err(),
            "{label}: direct-light must error"
        );
        assert!(prepared.has_light_program(), "{label}: light record built");
    }
}

#[test]
fn stage3_light_entry_matches_bitwise_for_structural_strided_sliced_and_parallel() {
    let rt = runtime();
    let mut engine = CpuEngine::serial();

    // 1. Owned intermediate + materializing Transpose (2D and 3D).
    {
        let mut b = SemanticProgramBuilder::new();
        let x = b
            .input(ProgramInputSpec::new(
                DType::F64,
                [DimExpr::Const(2), DimExpr::Const(3), DimExpr::Const(4)],
            ))
            .unwrap();
        let e = b.add_op(CoreSemanticOp::Exp, &[x]).unwrap()[0];
        let t = b
            .add_op(
                CoreSemanticOp::Transpose {
                    perm: vec![2, 0, 1],
                },
                &[e],
            )
            .unwrap()[0];
        let frozen = b.finish(&[t]).unwrap();
        let g = GraphCompiler::new()
            .compile_frozen_program(&frozen)
            .unwrap();
        let data: Vec<f64> = (0..24).map(|i| (i as f64) * 0.1 - 1.0).collect();
        let x_t = Tensor::from_vec_col_major(vec![2, 3, 4], data).unwrap();
        assert_three_way_bitwise_equal(
            &rt,
            &mut engine,
            &g,
            &[TensorRead::from_tensor(&x_t)],
            2,
            "exp+transpose_3d",
        );
    }

    // 2. Owned intermediate + non-last-use materializing Reshape (two consumers).
    {
        let mut b = SemanticProgramBuilder::new();
        let x = b
            .input(ProgramInputSpec::new(
                DType::F32,
                [DimExpr::Const(2), DimExpr::Const(3)],
            ))
            .unwrap();
        let e = b.add_op(CoreSemanticOp::Exp, &[x]).unwrap()[0];
        let r = b
            .add_op(
                CoreSemanticOp::Reshape {
                    to_shape: vec![DimExpr::Const(3), DimExpr::Const(2)],
                },
                &[e],
            )
            .unwrap()[0];
        let s = b.add_op(CoreSemanticOp::Sin, &[e]).unwrap()[0];
        let frozen = b.finish(&[r, s]).unwrap();
        let g = GraphCompiler::new()
            .compile_frozen_program(&frozen)
            .unwrap();
        let x_t =
            Tensor::from_vec_col_major(vec![2, 3], vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap();
        assert_three_way_bitwise_equal(
            &rt,
            &mut engine,
            &g,
            &[TensorRead::from_tensor(&x_t)],
            3,
            "exp+non_last_use_reshape+sin",
        );
    }

    // 3. Owned intermediate + last-use in-place Reshape (keeps try_reshape_in_place, 0 fallbacks).
    {
        let mut b = SemanticProgramBuilder::new();
        let x = b
            .input(ProgramInputSpec::new(
                DType::F64,
                [DimExpr::Const(2), DimExpr::Const(3)],
            ))
            .unwrap();
        let e = b.add_op(CoreSemanticOp::Exp, &[x]).unwrap()[0];
        let r = b
            .add_op(
                CoreSemanticOp::Reshape {
                    to_shape: vec![DimExpr::Const(6)],
                },
                &[e],
            )
            .unwrap()[0];
        let frozen = b.finish(&[r]).unwrap();
        let g = GraphCompiler::new()
            .compile_frozen_program(&frozen)
            .unwrap();
        let x_t =
            Tensor::from_vec_col_major(vec![2, 3], vec![0.1f64, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap();
        // `Exp` runs as light (1 hit); last-use `Reshape` is `InPlaceReshape` (0 fallbacks).
        assert_three_way_bitwise_equal(
            &rt,
            &mut engine,
            &g,
            &[TensorRead::from_tensor(&x_t)],
            1,
            "exp+in_place_reshape",
        );
    }

    // 4. Owned intermediate + materializing BroadcastInDim (and rank-0 -> 2D).
    {
        let mut b = SemanticProgramBuilder::new();
        let x = b
            .input(ProgramInputSpec::new(
                DType::F64,
                [DimExpr::Const(2), DimExpr::Const(1)],
            ))
            .unwrap();
        let e = b.add_op(CoreSemanticOp::Exp, &[x]).unwrap()[0];
        let br = b
            .add_op(
                CoreSemanticOp::BroadcastInDim {
                    shape: vec![DimExpr::Const(2), DimExpr::Const(4)],
                    dims: vec![0, 1],
                },
                &[e],
            )
            .unwrap()[0];
        let frozen = b.finish(&[br]).unwrap();
        let g = GraphCompiler::new()
            .compile_frozen_program(&frozen)
            .unwrap();
        let x_t = Tensor::from_vec_col_major(vec![2, 1], vec![0.25f64, -0.75]).unwrap();
        assert_three_way_bitwise_equal(
            &rt,
            &mut engine,
            &g,
            &[TensorRead::from_tensor(&x_t)],
            2,
            "exp+broadcast_in_dim",
        );
    }

    // 5. Standalone borrowed Slice (non-zero offset) -> Exp AND folded Slice -> Exp.
    //    Verifies `MetadataView` does not double-count slice offsets!
    {
        let mut b = SemanticProgramBuilder::new();
        let x = b
            .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(6)]))
            .unwrap();
        let sl = b
            .add_op(
                CoreSemanticOp::Slice(SliceConfig {
                    starts: vec![2],
                    limits: vec![6],
                    strides: vec![2],
                }),
                &[x],
            )
            .unwrap()[0];
        let e1 = b.add_op(CoreSemanticOp::Exp, &[sl]).unwrap()[0];
        let e2 = b.add_op(CoreSemanticOp::Sin, &[sl]).unwrap()[0];
        let sum = b.add_op(CoreSemanticOp::Add, &[e1, e2]).unwrap()[0];
        let frozen = b.finish(&[sum]).unwrap();
        let g = GraphCompiler::new()
            .compile_frozen_program(&frozen)
            .unwrap();
        let x_t =
            Tensor::from_vec_col_major(vec![6], vec![0.1f64, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap();
        assert_three_way_bitwise_equal(
            &rt,
            &mut engine,
            &g,
            &[TensorRead::from_tensor(&x_t)],
            3,
            "standalone_slice_two_consumers",
        );
    }
    {
        let mut b = SemanticProgramBuilder::new();
        let x = b
            .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(6)]))
            .unwrap();
        let sl = b
            .add_op(
                CoreSemanticOp::Slice(SliceConfig {
                    starts: vec![1],
                    limits: vec![6],
                    strides: vec![2],
                }),
                &[x],
            )
            .unwrap()[0];
        let e = b.add_op(CoreSemanticOp::Exp, &[sl]).unwrap()[0];
        let frozen = b.finish(&[e]).unwrap();
        let g = GraphCompiler::new()
            .compile_frozen_program(&frozen)
            .unwrap();
        let x_t =
            Tensor::from_vec_col_major(vec![6], vec![0.1f64, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap();
        assert_three_way_bitwise_equal(
            &rt,
            &mut engine,
            &g,
            &[TensorRead::from_tensor(&x_t)],
            1,
            "folded_slice_exp",
        );
    }

    // 6. Strided borrowed view input (transposed + sliced non-zero offset) into Exp, Mul, Reshape.
    {
        let base = Tensor::from_vec_col_major(
            vec![4, 5],
            (0..20).map(|i| (i as f64) * 0.05 + 0.1).collect(),
        )
        .unwrap();
        let view = TensorView::F64(
            base.as_typed::<f64>()
                .unwrap()
                .as_view()
                .slice_view(&[
                    StridedSliceSpec::new(1, Some(4), 1),
                    StridedSliceSpec::new(1, Some(5), 2),
                ])
                .unwrap()
                .transpose_view([1, 0])
                .unwrap(),
        );
        assert_eq!(view.shape(), &[2, 3]);
        let g_exp = compile_unary(CoreSemanticOp::Exp, DType::F64, &[2, 3]);
        assert_three_way_bitwise_equal(
            &rt,
            &mut engine,
            &g_exp,
            &[TensorRead::from_view(view.clone())],
            1,
            "strided_view_exp",
        );
        let g_mul = compile_binary(CoreSemanticOp::Mul, DType::F64, &[2, 3], &[2, 3]);
        assert_three_way_bitwise_equal(
            &rt,
            &mut engine,
            &g_mul,
            &[
                TensorRead::from_view(view.clone()),
                TensorRead::from_view(view.clone()),
            ],
            1,
            "strided_view_mul",
        );
        // Non-contiguous borrowed view reshaped must materialize through light copy.
        let mut b = SemanticProgramBuilder::new();
        let x = b
            .input(ProgramInputSpec::new(
                DType::F64,
                [DimExpr::Const(2), DimExpr::Const(3)],
            ))
            .unwrap();
        let r = b
            .add_op(
                CoreSemanticOp::Reshape {
                    to_shape: vec![DimExpr::Const(6)],
                },
                &[x],
            )
            .unwrap()[0];
        let frozen = b.finish(&[r]).unwrap();
        let g_reshape = GraphCompiler::new()
            .compile_frozen_program(&frozen)
            .unwrap();
        assert_three_way_bitwise_equal(
            &rt,
            &mut engine,
            &g_reshape,
            &[TensorRead::from_view(view)],
            1,
            "strided_view_reshape",
        );
    }

    // 7. Large parallel tensor on a 4-thread CpuEngine.
    {
        let mut par_engine = CpuEngine::new(Pool::builder().threads(4).build().unwrap());
        let mut rb = Runtime::builder();
        rb.register_engine(tenferro_cpu::runtime_engine_registration(&par_engine).unwrap())
            .unwrap();
        let par_rt = rb.build().unwrap();

        let mut b = SemanticProgramBuilder::new();
        let x = b
            .input(ProgramInputSpec::new(
                DType::F32,
                [DimExpr::Const(128), DimExpr::Const(128)],
            ))
            .unwrap();
        let e = b.add_op(CoreSemanticOp::Exp, &[x]).unwrap()[0];
        let t = b
            .add_op(CoreSemanticOp::Transpose { perm: vec![1, 0] }, &[e])
            .unwrap()[0];
        let sum = b.add_op(CoreSemanticOp::Add, &[t, e]).unwrap()[0];
        let frozen = b.finish(&[t, sum]).unwrap();
        let g = GraphCompiler::new()
            .compile_frozen_program(&frozen)
            .unwrap();
        let data: Vec<f32> = (0..128 * 128)
            .map(|i| ((i % 97) as f32) * 0.01 - 0.4)
            .collect();
        let x_t = Tensor::from_vec_col_major(vec![128, 128], data).unwrap();
        assert_three_way_bitwise_equal(
            &par_rt,
            &mut par_engine,
            &g,
            &[TensorRead::from_tensor(&x_t)],
            3,
            "parallel_4t_exp_transpose_add",
        );
    }
}

#[test]
fn stage3_light_kernel_declines_on_thread_budget_mismatch() {
    let rt = runtime();
    let g = compile_unary(CoreSemanticOp::Exp, DType::F64, &[16]);
    let x = Tensor::from_vec_col_major(vec![16], (0..16).map(|i| (i as f64) * 0.1 - 0.5).collect())
        .unwrap();
    let reads = [TensorRead::from_tensor(&x)];

    let mut serial = CpuEngine::serial();
    let mut parallel = CpuEngine::new(Pool::builder().threads(4).build().unwrap());
    assert_eq!(serial.target(), parallel.target());
    let target = serial.target();
    let prepared = rt
        .prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();

    // First run on serial (1T) builds the light record with budget = 1.
    let via_serial = rt
        .run_direct(&mut serial, &prepared, &reads)
        .unwrap()
        .pop()
        .unwrap()
        .into_tensor(&mut serial)
        .unwrap();
    assert!(prepared.has_light_program());

    // Running the same `Prepared` on a 4T engine declines the light kernel,
    // bumps `light_fallback_count`, and produces the exact same bits.
    let (h0, lf0) = (light_hits(), light_fallbacks());
    let via_parallel = rt
        .run_direct(&mut parallel, &prepared, &reads)
        .unwrap()
        .pop()
        .unwrap()
        .into_tensor(&mut parallel)
        .unwrap();
    assert_eq!(light_hits() - h0, 0, "mismatched budget must decline light");
    assert_eq!(
        light_fallbacks() - lf0,
        1,
        "mismatched budget must record one fallback"
    );
    assert_tensors_bitwise_equal(&via_serial, &via_parallel, "budget mismatch parity");
}

const PASSTHROUGH_FAMILY: &str = "tenferro-ad.test.stage3-passthrough.v1";

#[derive(Clone, Debug)]
struct PassthroughExt;

impl ExtensionOp for PassthroughExt {
    fn family_id(&self) -> &'static str {
        PASSTHROUGH_FAMILY
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(1);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1
    }

    fn output_count(&self) -> usize {
        1
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        context: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<tenferro_runtime::SymDim>)>> {
        Ok(vec![(
            context.input_dtype(0)?,
            context.input_shape(0)?.to_vec(),
        )])
    }
}

fn exec_passthrough(
    _op: &PassthroughExt,
    session: &mut dyn Engine,
    _caches: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    Ok(vec![session.exp_read(inputs[0].clone())?])
}

fn passthrough_borrowed_engine_supported<B: Engine + 'static>(_op: &PassthroughExt) -> bool {
    let _ = std::any::TypeId::of::<B>();
    true
}

mod passthrough_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = PassthroughRuntime,
        family_id = PASSTHROUGH_FAMILY,
        op_type = PassthroughExt,
        execute_on_borrowed_engine = exec_passthrough,
        borrowed_engine_supported = passthrough_borrowed_engine_supported,
    }
}

#[test]
fn stage3_extension_program_builds_no_light_record() {
    let mut engine = CpuEngine::serial();
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    let mut rb = Runtime::builder();
    rb.register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
        .unwrap();
    rb.install_extension_module(
        passthrough_runtime::extension_module::<CpuEngine>(engine_id).unwrap(),
    )
    .unwrap();
    let rt = rb.build().unwrap();

    let mut b = SemanticProgramBuilder::new();
    let x = b
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(4)]))
        .unwrap();
    let y = b.add_extension(Arc::new(PassthroughExt), &[x]).unwrap()[0];
    let frozen = b.finish(&[y]).unwrap();
    let g = GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap();

    let x_t = Tensor::from_vec_col_major(vec![4], vec![0.1f64, 0.2, 0.3, 0.4]).unwrap();
    let reads = [TensorRead::from_tensor(&x_t)];
    let target = engine.target();
    let prepared = rt
        .prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();

    let h0 = light_hits();
    let out = rt.run_direct(&mut engine, &prepared, &reads).unwrap();
    assert_eq!(
        light_hits() - h0,
        0,
        "extension program uses no light kernel"
    );
    assert!(
        !prepared.has_light_program(),
        "extension program must not build a light record"
    );
    assert_eq!(out.len(), 1);
}

#[test]
fn stage3_commit2_whole_journal_vjp_and_jvp_route_through_run_direct_light_entry() {
    use tenferro_ad::EagerRuntime;
    use tenferro_runtime::runtime_run_count;
    use tenferro_tensor::TensorAnalytic;

    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();

    // Whole-journal VJP (`s.vjp`) on an N-op `exp` chain (`[2, 2]` f32):
    // Forward computes y_1 = exp(x), ..., y_N = exp(y_{N-1}) and saves residuals.
    // Whole-journal VJP compiles `g_{k-1} = g_k * y_k` (N binary `Mul` ops),
    // caches `Arc<Prepared>` in `PreparedDerivativeCache`, and executes through
    // `run_prepared_on` -> `Runtime::run_direct` -> `LightProgram`.
    const N: usize = 8;
    let x_data = vec![0.02f32, 0.04, 0.06, 0.08];
    let g_data = vec![0.5f32, -0.25, 1.25, 0.75];

    let run_vjp_once = |engine: &mut CpuEngine, no_grad: bool| -> Tensor {
        let x = ctx
            .variable_from(Tensor::from_vec_col_major(vec![2, 2], x_data.clone()).unwrap())
            .unwrap();
        let cotangent = ctx
            .constant_from(Tensor::from_vec_col_major(vec![2, 2], g_data.clone()).unwrap())
            .unwrap();
        let cur = ctx
            .with_eager_session(engine, |s| {
                let mut cur = x.clone();
                for _ in 0..N {
                    cur = s.exp(&cur)?;
                }
                Ok::<_, tenferro_ad::Error>(cur)
            })
            .unwrap();
        let _guard = no_grad.then(|| ctx.no_grad());
        let grad = ctx
            .with_eager_session(engine, |s| s.vjp(&cur, &x, &cotangent))
            .unwrap();
        let vals = grad.value().unwrap().as_slice::<f32>().unwrap().to_vec();
        Tensor::from_vec_col_major(grad.shape().to_vec(), vals).unwrap()
    };

    // Cold run warms the `Exp` VJP variant fragment and its `LightProgram`.
    let cold_vjp = run_vjp_once(&mut engine, true);

    // Warm value-only VJP (`no_grad`): each of the N `Exp` fragments executes
    // one `Mul` through `run_prepared_proved_on` -> `run_direct` light entry.
    let (r0, d0, df0, h0, lf0) = (
        runtime_run_count(),
        direct(),
        fallback(),
        light_hits(),
        light_fallbacks(),
    );
    let mut vjp_cap = 0u64;
    let mut vjp_inj = 0u64;
    let warm_vjp = {
        let x = ctx
            .variable_from(Tensor::from_vec_col_major(vec![2, 2], x_data.clone()).unwrap())
            .unwrap();
        let cotangent = ctx
            .constant_from(Tensor::from_vec_col_major(vec![2, 2], g_data.clone()).unwrap())
            .unwrap();
        let cur = ctx
            .with_eager_session(&mut engine, |s| {
                let mut cur = x.clone();
                for _ in 0..N {
                    cur = s.exp(&cur)?;
                }
                Ok::<_, tenferro_ad::Error>(cur)
            })
            .unwrap();
        let _guard = ctx.no_grad();
        let grad = ctx
            .with_eager_session(&mut engine, |s| {
                let (c0, i0) = (cap_lookups(), inj_checks());
                let g = s.vjp(&cur, &x, &cotangent)?;
                vjp_cap = cap_lookups() - c0;
                vjp_inj = inj_checks() - i0;
                Ok::<_, tenferro_ad::Error>(g)
            })
            .unwrap();
        let vals = grad.value().unwrap().as_slice::<f32>().unwrap().to_vec();
        Tensor::from_vec_col_major(grad.shape().to_vec(), vals).unwrap()
    };
    assert_eq!(
        runtime_run_count() - r0,
        0,
        "warm per-variant VJP must make 0 Runtime::run calls"
    );
    assert_eq!(
        direct() - d0,
        N as u64,
        "warm value-only per-variant VJP must make N run_direct calls"
    );
    assert_eq!(
        fallback() - df0,
        0,
        "warm value-only per-variant VJP must have 0 run_direct fallbacks"
    );
    assert_eq!(
        light_hits() - h0,
        N as u64,
        "warm value-only per-variant VJP must hit light kernel once per fragment"
    );
    assert_eq!(
        light_fallbacks() - lf0,
        0,
        "warm value-only per-variant VJP must have 0 light fallbacks"
    );
    assert_eq!(
        vjp_cap, 0,
        "warm value-only per-variant VJP must make 0 capability lookups in light entry"
    );
    assert_eq!(
        vjp_inj, 0,
        "warm value-only per-variant VJP must make 0 injectivity checks in light entry"
    );
    assert_tensors_bitwise_equal(&cold_vjp, &warm_vjp, "value-only VJP cold vs warm");
    // Recorded per-variant VJP also matches bit-for-bit with 0 Runtime::run calls.
    let r_rec = runtime_run_count();
    let recorded_vjp = run_vjp_once(&mut engine, false);
    assert_eq!(
        runtime_run_count() - r_rec,
        0,
        "recorded per-variant VJP must make 0 Runtime::run calls"
    );
    assert_tensors_bitwise_equal(&warm_vjp, &recorded_vjp, "recorded VJP vs value-only VJP");

    // Three-way bitwise differential reference for the same VJP chain:
    // compute the saved residuals and compile the exact same N-step backward
    // `g_{k-1} = g_k * y_k` program, then compare `Runtime::run`,
    // `run_direct_without_light`, `run_direct` (light), and `warm_vjp`.
    let rt = runtime();
    let x0 = Tensor::from_vec_col_major(vec![2, 2], x_data.clone()).unwrap();
    let mut residuals: Vec<Tensor> = Vec::with_capacity(N);
    for _ in 0..N {
        let src = residuals.last().unwrap_or(&x0);
        let next = engine.exp_read(TensorRead::from_tensor(src)).unwrap();
        residuals.push(next);
    }
    let cot_t = Tensor::from_vec_col_major(vec![2, 2], g_data.clone()).unwrap();
    let mut b = SemanticProgramBuilder::new();
    let mut res_vals = Vec::with_capacity(N);
    for _ in 0..N {
        res_vals.push(
            b.input(ProgramInputSpec::new(
                DType::F32,
                [DimExpr::Const(2), DimExpr::Const(2)],
            ))
            .unwrap(),
        );
    }
    let seed_val = b
        .input(ProgramInputSpec::new(
            DType::F32,
            [DimExpr::Const(2), DimExpr::Const(2)],
        ))
        .unwrap();
    let mut g_cur = seed_val;
    for res in res_vals.iter().rev() {
        g_cur = b.add_op(CoreSemanticOp::Mul, &[g_cur, *res]).unwrap()[0];
    }
    let frozen = b.finish(&[g_cur]).unwrap();
    let vjp_ref_graph = GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap();
    let mut vjp_reads: Vec<TensorRead<'_>> =
        residuals.iter().map(TensorRead::from_tensor).collect();
    vjp_reads.push(TensorRead::from_tensor(&cot_t));
    assert_three_way_bitwise_equal(
        &rt,
        &mut engine,
        &vjp_ref_graph,
        &vjp_reads,
        N as u64,
        "whole_journal_vjp_exp_chain",
    );
    let target = engine.target();
    let ref_prepared = rt
        .prepare(&vjp_ref_graph, &vjp_reads, std::slice::from_ref(&target))
        .unwrap();
    let ref_out = rt
        .run(
            &mut [&mut engine as &mut dyn ExecutionEngine],
            &ref_prepared,
            &vjp_reads,
        )
        .unwrap()
        .pop()
        .unwrap()
        .into_tensor(&mut engine)
        .unwrap();
    assert_tensors_bitwise_equal(
        &ref_out,
        &warm_vjp,
        "per-variant s.vjp matches Runtime::run bit-for-bit",
    );

    // Per-variant JVP (`s.jvp`): value-only under `no_grad` routes through
    // `run_prepared_proved_on` -> `run_direct` light entry using saved `exp`
    // outputs (N `mul` instructions, 0 recomputed `exp` ops).
    let run_jvp_once = |engine: &mut CpuEngine, no_grad: bool| -> Tensor {
        let x = ctx
            .variable_from(Tensor::from_vec_col_major(vec![2, 2], x_data.clone()).unwrap())
            .unwrap();
        let tangent = ctx
            .constant_from(Tensor::from_vec_col_major(vec![2, 2], g_data.clone()).unwrap())
            .unwrap();
        let cur = ctx
            .with_eager_session(engine, |s| {
                let mut cur = x.clone();
                for _ in 0..N {
                    cur = s.exp(&cur)?;
                }
                Ok::<_, tenferro_ad::Error>(cur)
            })
            .unwrap();
        let _guard = no_grad.then(|| ctx.no_grad());
        let dy = ctx
            .with_eager_session(engine, |s| s.jvp(&cur, &x, &tangent))
            .unwrap();
        let vals = dy.value().unwrap().as_slice::<f32>().unwrap().to_vec();
        Tensor::from_vec_col_major(dy.shape().to_vec(), vals).unwrap()
    };

    // Warm the `Exp` JVP variant fragment.
    let cold_jvp = run_jvp_once(&mut engine, true);

    let (r0, d0, df0, h0, lf0) = (
        runtime_run_count(),
        direct(),
        fallback(),
        light_hits(),
        light_fallbacks(),
    );
    let jvp_out = run_jvp_once(&mut engine, true);
    assert_eq!(
        runtime_run_count() - r0,
        0,
        "value-only per-variant JVP must make 0 Runtime::run calls"
    );
    assert_eq!(
        direct() - d0,
        N as u64,
        "value-only per-variant JVP must make N run_direct calls"
    );
    assert_eq!(
        fallback() - df0,
        0,
        "value-only per-variant JVP must have 0 run_direct fallbacks"
    );
    // JVP of N `exp` ops reuses saved outputs: N `mul` instructions (0 recomputed `exp`).
    assert_eq!(
        light_hits() - h0,
        N as u64,
        "value-only per-variant JVP must hit light kernel once per saved-output mul"
    );
    assert_eq!(
        light_fallbacks() - lf0,
        0,
        "value-only per-variant JVP must have 0 light fallbacks"
    );
    assert_tensors_bitwise_equal(&cold_jvp, &jvp_out, "value-only JVP cold vs warm");
    let r_rec_jvp = runtime_run_count();
    let recorded_jvp = run_jvp_once(&mut engine, false);
    assert_eq!(
        runtime_run_count() - r_rec_jvp,
        0,
        "recorded per-variant JVP must make 0 Runtime::run calls"
    );
    assert_tensors_bitwise_equal(&jvp_out, &recorded_jvp, "recorded JVP vs value-only JVP");
    // Bitwise check against the reference graph (`t_{k} = exp(y_{k-1}) * t_{k-1}`).
    let mut b_jvp = SemanticProgramBuilder::new();
    let x_in = b_jvp
        .input(ProgramInputSpec::new(
            DType::F32,
            [DimExpr::Const(2), DimExpr::Const(2)],
        ))
        .unwrap();
    let t_in = b_jvp
        .input(ProgramInputSpec::new(
            DType::F32,
            [DimExpr::Const(2), DimExpr::Const(2)],
        ))
        .unwrap();
    let mut y_cur = x_in;
    let mut dy_cur = t_in;
    for _ in 0..N {
        y_cur = b_jvp.add_op(CoreSemanticOp::Exp, &[y_cur]).unwrap()[0];
        dy_cur = b_jvp.add_op(CoreSemanticOp::Mul, &[y_cur, dy_cur]).unwrap()[0];
    }
    let frozen_jvp = b_jvp.finish(&[dy_cur]).unwrap();
    let jvp_ref_graph = GraphCompiler::new()
        .compile_frozen_program(&frozen_jvp)
        .unwrap();
    let x_t = Tensor::from_vec_col_major(vec![2, 2], x_data).unwrap();
    let t_t = Tensor::from_vec_col_major(vec![2, 2], g_data).unwrap();
    let jvp_reads = [TensorRead::from_tensor(&x_t), TensorRead::from_tensor(&t_t)];
    assert_three_way_bitwise_equal(
        &rt,
        &mut engine,
        &jvp_ref_graph,
        &jvp_reads,
        (2 * N) as u64,
        "whole_journal_jvp_exp_chain",
    );
    let jvp_prepared = rt
        .prepare(&jvp_ref_graph, &jvp_reads, std::slice::from_ref(&target))
        .unwrap();
    let jvp_ref_out = rt
        .run(
            &mut [&mut engine as &mut dyn ExecutionEngine],
            &jvp_prepared,
            &jvp_reads,
        )
        .unwrap()
        .pop()
        .unwrap()
        .into_tensor(&mut engine)
        .unwrap();
    assert_tensors_bitwise_equal(
        &jvp_ref_out,
        &jvp_out,
        "whole-journal s.jvp matches Runtime::run bit-for-bit",
    );
}

/// Regression test for fallback shape propagation in `LightProgram::build`:
/// a `Reshape` whose `to_shape` references local `DimExpr::InputDim { input_idx: 0, .. }`
/// on program input 1 (`[2, 2]`, 4 elements) while program input 0 has shape `[3, 2]`
/// (6 elements), followed by a fallback op (`Tril`) and a downstream light op (`Neg`).
/// Evaluating `inst.output_shapes` against program inputs would miscompute `[3, 2]`
/// and fail the downstream light kernel's input-span check.
#[test]
fn stage3_fallback_after_local_dim_expr_reshape_propagates_exact_shape() {
    let rt = runtime();
    let mut engine = CpuEngine::serial();

    let mut b = SemanticProgramBuilder::new();
    let in0 = b
        .input(ProgramInputSpec::new(
            DType::F64,
            [DimExpr::Const(3), DimExpr::Const(2)],
        ))
        .unwrap();
    let in1 = b
        .input(ProgramInputSpec::new(
            DType::F64,
            [DimExpr::Const(2), DimExpr::Const(2)],
        ))
        .unwrap();
    let reshaped = b
        .add_op(
            CoreSemanticOp::Reshape {
                to_shape: vec![
                    DimExpr::InputDim {
                        input_idx: 0,
                        axis: 0,
                    },
                    DimExpr::InputDim {
                        input_idx: 0,
                        axis: 1,
                    },
                ],
            },
            &[in1],
        )
        .unwrap()[0];
    let tri = b
        .add_op(CoreSemanticOp::Tril { k: 0 }, &[reshaped])
        .unwrap()[0];
    let out1 = b.add_op(CoreSemanticOp::Neg, &[tri]).unwrap()[0];
    let out0 = b.add_op(CoreSemanticOp::Neg, &[in0]).unwrap()[0];
    let frozen = b.finish(&[out0, out1]).unwrap();
    let graph = GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap();

    let t0 =
        Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let t1 = Tensor::from_vec_col_major(vec![2, 2], vec![10.0_f64, 20.0, 30.0, 40.0]).unwrap();
    let reads = [TensorRead::from_tensor(&t0), TensorRead::from_tensor(&t1)];

    let target = engine.target();
    let prepared = rt
        .prepare(&graph, &reads, std::slice::from_ref(&target))
        .unwrap();

    let via_run: Vec<Tensor> = rt
        .run(
            &mut [&mut engine as &mut dyn ExecutionEngine],
            &prepared,
            &reads,
        )
        .unwrap()
        .into_iter()
        .map(|o| o.into_tensor(&mut engine).unwrap())
        .collect();
    let via_direct_no_light: Vec<Tensor> = rt
        .run_direct_without_light(&mut engine, &prepared, &reads)
        .unwrap()
        .into_iter()
        .map(|o| o.into_tensor(&mut engine).unwrap())
        .collect();
    let cold_light: Vec<Tensor> = rt
        .run_direct(&mut engine, &prepared, &reads)
        .unwrap()
        .into_iter()
        .map(|o| o.into_tensor(&mut engine).unwrap())
        .collect();
    assert!(prepared.has_light_program());

    let (h0, lf0) = (light_hits(), light_fallbacks());
    let warm_light: Vec<Tensor> = rt
        .run_direct(&mut engine, &prepared, &reads)
        .unwrap()
        .into_iter()
        .map(|o| o.into_tensor(&mut engine).unwrap())
        .collect();
    assert!(
        light_hits() - h0 >= 2,
        "both Neg ops must execute via light kernels"
    );
    assert_eq!(
        light_fallbacks() - lf0,
        1,
        "only Tril must fall back to standard dispatch"
    );

    for (i, ((a, b), (c, d))) in via_run
        .iter()
        .zip(via_direct_no_light.iter())
        .zip(cold_light.iter().zip(warm_light.iter()))
        .enumerate()
    {
        assert_tensors_bitwise_equal(a, b, &format!("fallback shape prop out[{i}] run vs direct"));
        assert_tensors_bitwise_equal(a, c, &format!("fallback shape prop out[{i}] run vs cold"));
        assert_tensors_bitwise_equal(a, d, &format!("fallback shape prop out[{i}] run vs warm"));
    }
}

/// `s = exp(x) * x + x` (a 3-instruction elementwise region whose input is the
/// borrowed view `x`), `k = s sᵀ s`, and `u = transpose(x * k)`, which reads
/// the same view slot again after the region (the region is not the view's
/// last use).
fn view_region_graph(m: usize, n: usize) -> CompiledGraph {
    let mut b = SemanticProgramBuilder::new();
    let x = b
        .input(ProgramInputSpec::new(
            DType::F64,
            [DimExpr::Const(m), DimExpr::Const(n)],
        ))
        .unwrap();
    let e = b.add_op(CoreSemanticOp::Exp, &[x]).unwrap()[0];
    let p = b.add_op(CoreSemanticOp::Mul, &[e, x]).unwrap()[0];
    let s = b.add_op(CoreSemanticOp::Add, &[p, x]).unwrap()[0];
    // Two GEMM contractions close the region's segment: `gram = sᵀ s` and
    // `k = s gram`.
    let dot = |lhs: usize, rhs: usize| CoreSemanticOp::DotGeneral {
        config: DotGeneralConfig {
            lhs_contracting_dims: [lhs].as_slice().into(),
            rhs_contracting_dims: [rhs].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        },
    };
    let gram = b.add_op(dot(0, 0), &[s, s]).unwrap()[0];
    let k = b.add_op(dot(1, 0), &[s, gram]).unwrap()[0];
    // `u = transpose(x * k)` depends on `k`, so it is scheduled after the
    // contractions and reads the view slot `x` outside the region.
    let xk = b.add_op(CoreSemanticOp::Mul, &[x, k]).unwrap()[0];
    let u = b
        .add_op(CoreSemanticOp::Transpose { perm: vec![1, 0] }, &[xk])
        .unwrap()[0];
    let frozen = b.finish(&[s, k, u]).unwrap();
    GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap()
}

fn assert_close_col_major(actual: &Tensor, shape: &[usize], expected: &[f64], label: &str) {
    assert_eq!(actual.shape(), shape, "{label}: shape mismatch");
    let got = actual.as_slice::<f64>().unwrap();
    assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
    // Scaled by the largest expected magnitude: the contractions sum in an
    // order the oracle does not reproduce.
    let scale = expected.iter().fold(1.0f64, |acc, &w| acc.max(w.abs()));
    for (i, (&g, &w)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - w).abs() <= 1e-10 * scale,
            "{label}: value mismatch at {i}: got {g}, want {w}"
        );
    }
}

/// tenferro-rs#2874 stage 3 review: the light entry must not replace a view
/// input of an elementwise region with a compact copy in its slot. The light
/// kernels of the region (when the engine declines fusion) and of later readers
/// of the same slot were validated at prepare time against the view's strided
/// layout, so they would read the compact buffer with the wrong strides
/// (double transpose, stride-0 broadcast, step-2 slice span mismatch) and
/// re-run the injectivity validation.
#[test]
fn stage3_light_entry_region_over_transposed_broadcast_and_sliced_views() {
    let rt = runtime();
    let mut engine = CpuEngine::serial();

    // (m, n): 24 elements, below CpuEngine's fusion threshold, and 16384, where
    // `Runtime::run` fuses the region (with the `fused` feature) after copying
    // the view; the light entry runs it per instruction in both cases.
    for (m, n) in [(4usize, 6usize), (128, 128)] {
        let graph = view_region_graph(m, n);
        let transposed_base: Vec<f64> = (0..m * n).map(|i| (i as f64) * 1e-3 - 0.2).collect();
        let broadcast_base: Vec<f64> = (0..m).map(|i| (i as f64) * 1e-2 + 0.1).collect();
        let sliced_base: Vec<f64> = (0..2 * m * n).map(|i| (i as f64) * 5e-4 - 0.3).collect();
        let transposed_t = Tensor::from_vec_col_major(vec![n, m], transposed_base).unwrap();
        let sliced_t = Tensor::from_vec_col_major(vec![2 * m, n], sliced_base).unwrap();

        let views: Vec<(&str, TensorView<'_>)> = vec![
            (
                "transposed",
                TensorView::F64(
                    transposed_t
                        .as_typed::<f64>()
                        .unwrap()
                        .as_view()
                        .transpose_view([1, 0])
                        .unwrap(),
                ),
            ),
            (
                "stride0_broadcast",
                TensorView::F64(
                    tenferro_tensor::TypedTensorView::from_slice(
                        vec![m, n],
                        vec![1, 0],
                        0,
                        &broadcast_base,
                    )
                    .unwrap(),
                ),
            ),
            (
                "step2_slice",
                TensorView::F64(
                    sliced_t
                        .as_typed::<f64>()
                        .unwrap()
                        .as_view()
                        .slice_view(&[
                            StridedSliceSpec::new(1, Some((2 * m) as isize), 2),
                            StridedSliceSpec::new(0, Some(n as isize), 1),
                        ])
                        .unwrap(),
                ),
            ),
        ];

        for (kind, view) in views {
            let label = format!("{kind}_{m}x{n}");
            assert_eq!(view.shape(), &[m, n], "{label}: view shape");
            let TensorView::F64(typed) = &view else {
                unreachable!()
            };
            // Independent oracle from the logical values of the view.
            let mut x = vec![0.0f64; m * n];
            for j in 0..n {
                for i in 0..m {
                    x[i + m * j] = *typed.get(&[i, j]).unwrap();
                }
            }
            let want_s: Vec<f64> = x.iter().map(|&v| v.exp() * v + v).collect();
            // gram = sᵀ s ([n, n]); k = s gram ([m, n]); all column-major.
            let mut gram = vec![0.0f64; n * n];
            for a in 0..n {
                for c in 0..n {
                    gram[a + n * c] = (0..m).map(|i| want_s[i + m * a] * want_s[i + m * c]).sum();
                }
            }
            let mut want_k = vec![0.0f64; m * n];
            for i in 0..m {
                for c in 0..n {
                    want_k[i + m * c] = (0..n).map(|a| want_s[i + m * a] * gram[a + n * c]).sum();
                }
            }
            let mut want_u = vec![0.0f64; m * n];
            for j in 0..n {
                for i in 0..m {
                    // u[j, i] in an [n, m] column-major result.
                    want_u[j + n * i] = x[i + m * j] * want_k[i + m * j];
                }
            }

            let reads = [TensorRead::from_view(view.clone())];
            let target = engine.target();
            let prepared = rt
                .prepare(&graph, &reads, std::slice::from_ref(&target))
                .unwrap_or_else(|e| panic!("{label}: prepare failed: {e}"));
            assert!(
                prepared.elementwise_region_summary().1 >= 3,
                "{label}: expected a region of at least 3 instructions, got {:?}",
                prepared.elementwise_region_summary()
            );

            let via_run: Vec<Tensor> = rt
                .run(
                    &mut [&mut engine as &mut dyn ExecutionEngine],
                    &prepared,
                    &reads,
                )
                .unwrap_or_else(|e| panic!("{label}: run failed: {e}"))
                .into_iter()
                .map(|o| o.into_tensor(&mut engine).unwrap())
                .collect();
            let cold_light: Vec<Tensor> = rt
                .run_direct(&mut engine, &prepared, &reads)
                .unwrap_or_else(|e| panic!("{label}: cold run_direct failed: {e}"))
                .into_iter()
                .map(|o| o.into_tensor(&mut engine).unwrap())
                .collect();
            assert!(prepared.has_light_program(), "{label}: no light record");

            let (h0, lf0, inj0) = (light_hits(), light_fallbacks(), inj_checks());
            let (fused0, fell0) = prepared.elementwise_region_execution_counts();
            let warm_light: Vec<Tensor> = rt
                .run_direct(&mut engine, &prepared, &reads)
                .unwrap_or_else(|e| panic!("{label}: warm run_direct failed: {e}"))
                .into_iter()
                .map(|o| o.into_tensor(&mut engine).unwrap())
                .collect();
            let (fused1, fell1) = prepared.elementwise_region_execution_counts();
            // The light entry never offers a region reading a strided view to
            // the fused entry (which would need a compact copy in the slot); the
            // region runs through its per-instruction light kernels instead.
            assert_eq!(
                (fused1 - fused0, fell1 - fell0),
                (0, 1),
                "{label}: the region must run once, per instruction"
            );
            assert!(light_hits() > h0, "{label}: expected light kernel hits");
            assert_eq!(
                light_fallbacks() - lf0,
                2,
                "{label}: only the two DotGeneral contractions must fall back to standard dispatch"
            );
            assert_eq!(
                inj_checks() - inj0,
                0,
                "{label}: warm light run must do 0 injectivity validation passes"
            );

            for (outputs, path) in [
                (&via_run, "run"),
                (&cold_light, "cold-light"),
                (&warm_light, "warm-light"),
            ] {
                assert_eq!(outputs.len(), 3, "{label} {path}: output count");
                assert_close_col_major(&outputs[0], &[m, n], &want_s, &format!("{label} {path} s"));
                assert_close_col_major(&outputs[1], &[m, n], &want_k, &format!("{label} {path} k"));
                assert_close_col_major(&outputs[2], &[n, m], &want_u, &format!("{label} {path} u"));
            }
            // `Runtime::run` copies the view to a compact tensor before the
            // region while the light entry reads the strided view directly, so
            // the two may differ in the last bit; each matches the oracle above
            // and the light entry is reproducible run to run.
            for i in 0..3 {
                assert_tensors_bitwise_equal(
                    &cold_light[i],
                    &warm_light[i],
                    &format!("{label}[{i}] cold-light vs warm-light"),
                );
            }
        }
    }
}

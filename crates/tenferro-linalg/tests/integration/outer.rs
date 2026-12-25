//! Array API rank-1 `outer` (#3295) on concrete (`LinalgOps`), traced
//! (`TracedLinalgOps`), and eager (`EagerLinalgOps`) surfaces.

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, TracedLinalgOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext, TracedTensor};
use tenferro_tensor::{DType, StridedSliceSpec, Tensor, TypedTensor, ValidationError};

type TR<T> = Result<T, Box<dyn std::error::Error>>;

fn run_core_traced(
    outputs: &[&TracedTensor],
    inputs: &[(&TracedTensor, &Tensor)],
) -> TR<Vec<Tensor>> {
    let input_traced: Vec<&TracedTensor> = inputs.iter().map(|(t, _)| *t).collect();
    let input_tensors: Vec<&Tensor> = inputs.iter().map(|(_, v)| *v).collect();
    let program = GraphCompiler::new().compile(outputs, &input_traced)?;
    let mut engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
    let runtime = builder.build()?;
    let reads: Vec<_> = input_tensors
        .iter()
        .map(|t| tenferro_tensor::TensorRead::from_tensor(t))
        .collect();
    let prepared = runtime.prepare(&program, &reads, &[engine.target()])?;
    let results = {
        let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
        runtime.run(&mut engines, &prepared, &reads)?
    };
    results
        .into_iter()
        .map(|r| Ok(r.into_tensor(&mut engine)?))
        .collect()
}

fn run_outer_traced(a: &Tensor, b: &Tensor, symbolic: bool) -> TR<Tensor> {
    let trace = TraceContext::new();
    let (ta, tb) = if symbolic {
        (
            trace.input_symbolic_shape(a.dtype(), a.shape().len())?,
            trace.input_symbolic_shape(b.dtype(), b.shape().len())?,
        )
    } else {
        (
            trace.input_concrete_shape(a.dtype(), a.shape())?,
            trace.input_concrete_shape(b.dtype(), b.shape())?,
        )
    };
    let y = ta.outer(&tb)?;
    if symbolic {
        assert_eq!(y.rank(), 2);
        assert_eq!(y.axis_sym_dim(0)?.constant_value(), None);
        assert_eq!(y.axis_sym_dim(1)?.constant_value(), None);
    } else {
        assert_eq!(
            y.try_concrete_shape(),
            Some(vec![a.shape()[0], b.shape()[0]])
        );
    }
    let out = run_core_traced(&[&y], &[(&ta, a), (&tb, b)])?
        .into_iter()
        .next()
        .ok_or("missing outer traced output")?;
    Ok(out)
}

#[cfg(feature = "autodiff")]
fn run_outer_eager(a: Tensor, b: Tensor) -> TR<Tensor> {
    use tenferro_ad::EagerRuntime;
    use tenferro_linalg::EagerLinalgOps;

    let ctx = EagerRuntime::new()?;
    Ok(ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        let ea = s.constant_from_host(a)?;
        let eb = s.constant_from_host(b)?;
        let y = s.outer(&ea, &eb)?;
        s.duplicate_value(&y)
    })?)
}

fn assert_rank_mismatch(err: &tenferro_tensor::Error, expected: usize, actual: usize) {
    match err {
        tenferro_tensor::Error::Validation {
            source:
                ValidationError::RankMismatch {
                    expected: got_exp,
                    actual: got_act,
                },
            ..
        } => {
            assert_eq!(*got_exp, expected);
            assert_eq!(*got_act, actual);
        }
        other => panic!("expected RankMismatch({expected}, {actual}), got {other:?}"),
    }
}

#[test]
fn outer_matches_exact_product_for_real_and_complex_without_conjugation() -> TR<()> {
    let mut e = CpuEngine::serial();

    // f64: column-major [m=2, n=3] => [a0*b0, a1*b0, a0*b1, a1*b1, a0*b2, a1*b2]
    let a = Tensor::from_vec_col_major(vec![2], vec![1.5_f64, -2.0])?;
    let b = Tensor::from_vec_col_major(vec![3], vec![4.0_f64, 0.5, -3.0])?;
    let want_f64 = [6.0_f64, -8.0, 0.75, -1.0, -4.5, 6.0];
    let c = a.outer(&b, &mut e)?;
    let tc = run_outer_traced(&a, &b, false)?;
    let ts = run_outer_traced(&a, &b, true)?;
    for (label, got) in [("concrete", c), ("traced-concrete", tc), ("traced-sym", ts)] {
        assert_eq!(got.shape(), &[2, 3], "{label}");
        assert_eq!(got.as_slice::<f64>()?, &want_f64, "{label}");
    }
    #[cfg(feature = "autodiff")]
    {
        let eg = run_outer_eager(a.duplicate()?, b.duplicate()?)?;
        assert_eq!(eg.shape(), &[2, 3]);
        assert_eq!(eg.as_slice::<f64>()?, &want_f64);
    }

    // TypedTensor + reversed (negative-stride) view
    let ta = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![-2.0, 1.5])?;
    let tb = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![-3.0, 0.5, 4.0])?;
    let ra = ta.as_view().slice_view(&[StridedSliceSpec::reverse()])?;
    let rb = tb.as_view().slice_view(&[StridedSliceSpec::reverse()])?;
    let rv = ra.outer(&rb, &mut e)?;
    assert_eq!(rv.shape(), &[2, 3]);
    assert_eq!(rv.host_data()?, &want_f64);

    // f32
    let af32 = Tensor::from_vec_col_major(vec![2], vec![2.0_f32, -3.0])?;
    let bf32 = Tensor::from_vec_col_major(vec![2], vec![0.5_f32, 4.0])?;
    let want_f32 = [1.0_f32, -1.5, 8.0, -12.0];
    assert_eq!(af32.outer(&bf32, &mut e)?.as_slice::<f32>()?, &want_f32);
    assert_eq!(
        run_outer_traced(&af32, &bf32, true)?.as_slice::<f32>()?,
        &want_f32
    );
    #[cfg(feature = "autodiff")]
    assert_eq!(run_outer_eager(af32, bf32)?.as_slice::<f32>()?, &want_f32);

    // Complex64: verify neither operand is conjugated.
    // a = [1 + i, 2 - i], b = [3 + 2i, -i]
    // a0*b0 = (1+i)(3+2i) = 1 + 5i
    // a1*b0 = (2-i)(3+2i) = 8 + i
    // a0*b1 = (1+i)(-i)   = 1 - i
    // a1*b1 = (2-i)(-i)   = -1 - 2i
    let ac = Tensor::from_vec_col_major(
        vec![2],
        vec![Complex64::new(1.0, 1.0), Complex64::new(2.0, -1.0)],
    )?;
    let bc = Tensor::from_vec_col_major(
        vec![2],
        vec![Complex64::new(3.0, 2.0), Complex64::new(0.0, -1.0)],
    )?;
    let want_c64 = [
        Complex64::new(1.0, 5.0),
        Complex64::new(8.0, 1.0),
        Complex64::new(1.0, -1.0),
        Complex64::new(-1.0, -2.0),
    ];
    for (label, got) in [
        ("concrete", ac.outer(&bc, &mut e)?),
        ("traced-concrete", run_outer_traced(&ac, &bc, false)?),
        ("traced-sym", run_outer_traced(&ac, &bc, true)?),
    ] {
        assert_eq!(got.shape(), &[2, 2], "{label}");
        assert_eq!(got.as_slice::<Complex64>()?, &want_c64, "{label}");
    }
    #[cfg(feature = "autodiff")]
    {
        let eg = run_outer_eager(ac, bc)?;
        assert_eq!(eg.shape(), &[2, 2]);
        assert_eq!(eg.as_slice::<Complex64>()?, &want_c64);
    }

    // Complex32
    let ac32 = Tensor::from_vec_col_major(
        vec![2],
        vec![Complex32::new(1.0, 2.0), Complex32::new(0.0, -1.0)],
    )?;
    let bc32 = Tensor::from_vec_col_major(vec![1], vec![Complex32::new(2.0, 1.0)])?;
    let want_c32 = [Complex32::new(0.0, 5.0), Complex32::new(1.0, -2.0)];
    assert_eq!(
        ac32.outer(&bc32, &mut e)?.as_slice::<Complex32>()?,
        &want_c32
    );
    assert_eq!(
        run_outer_traced(&ac32, &bc32, true)?.as_slice::<Complex32>()?,
        &want_c32
    );
    #[cfg(feature = "autodiff")]
    assert_eq!(
        run_outer_eager(ac32, bc32)?.as_slice::<Complex32>()?,
        &want_c32
    );

    Ok(())
}

#[test]
fn outer_handles_empty_extents_on_all_layers() -> TR<()> {
    let mut e = CpuEngine::serial();
    let v0 = Tensor::from_vec_col_major(vec![0], Vec::<f64>::new())?;
    let v2 = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    let v3 = Tensor::from_vec_col_major(vec![3], vec![3.0_f64, 4.0, 5.0])?;

    for (lhs, rhs, expected_shape) in [(&v0, &v3, [0, 3]), (&v2, &v0, [2, 0]), (&v0, &v0, [0, 0])] {
        let c = lhs.outer(rhs, &mut e)?;
        let tc = run_outer_traced(lhs, rhs, false)?;
        let ts = run_outer_traced(lhs, rhs, true)?;
        for (label, got) in [("concrete", c), ("traced-concrete", tc), ("traced-sym", ts)] {
            assert_eq!(got.shape(), &expected_shape, "{label}");
            assert!(got.as_slice::<f64>()?.is_empty(), "{label}");
        }
        #[cfg(feature = "autodiff")]
        {
            let eg = run_outer_eager(lhs.duplicate()?, rhs.duplicate()?)?;
            assert_eq!(eg.shape(), &expected_shape);
            assert!(eg.as_slice::<f64>()?.is_empty());
        }
    }
    Ok(())
}

#[test]
fn outer_rejects_non_rank_one_operands_and_mismatched_dtypes() -> TR<()> {
    let mut e = CpuEngine::serial();
    let v1 = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    let r0 = Tensor::from_vec_col_major(vec![], vec![1.0_f64])?;
    let r2 = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    let r3 = Tensor::from_vec_col_major(vec![1, 2, 1], vec![1.0_f64, 2.0])?;

    for (bad, bad_rank) in [(&r0, 0_usize), (&r2, 2), (&r3, 3)] {
        // Concrete: lhs bad, rhs bad
        assert_rank_mismatch(&bad.outer(&v1, &mut e).unwrap_err(), 1, bad_rank);
        assert_rank_mismatch(&v1.outer(bad, &mut e).unwrap_err(), 1, bad_rank);

        // Traced (both concrete and symbolic): lhs bad, rhs bad
        for symbolic in [false, true] {
            let trace = TraceContext::new();
            let tv1 = if symbolic {
                trace.input_symbolic_shape(DType::F64, 1)?
            } else {
                trace.input_concrete_shape(DType::F64, &[2])?
            };
            let tbad = if symbolic {
                trace.input_symbolic_shape(DType::F64, bad_rank)?
            } else {
                trace.input_concrete_shape(DType::F64, bad.shape())?
            };
            for err in [tbad.outer(&tv1).unwrap_err(), tv1.outer(&tbad).unwrap_err()] {
                match err {
                    tenferro_runtime::Error::TensorRuntime(te) => {
                        assert_rank_mismatch(&te, 1, bad_rank);
                    }
                    other => panic!("expected TensorRuntime RankMismatch, got {other:?}"),
                }
            }
        }

        // Eager: lhs bad, rhs bad
        #[cfg(feature = "autodiff")]
        {
            use tenferro_ad::EagerRuntime;
            use tenferro_linalg::EagerLinalgOps;

            let ctx = EagerRuntime::new()?;
            ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
                let ev1 = s.constant_from_host(v1.duplicate()?)?;
                let ebad = s.constant_from_host(bad.duplicate()?)?;
                for err in [
                    s.outer(&ebad, &ev1).unwrap_err(),
                    s.outer(&ev1, &ebad).unwrap_err(),
                ] {
                    match err {
                        tenferro_ad::Error::TensorRuntime(te) => {
                            assert_rank_mismatch(&te, 1, bad_rank);
                        }
                        other => panic!("expected TensorRuntime RankMismatch, got {other:?}"),
                    }
                }
                Ok::<_, tenferro_ad::Error>(())
            })?;
        }
    }

    // Dtype rules follow `dot_general` on each surface: concrete requires
    // matching dtypes, while traced and eager promote f64+f32 to f64; Bool is
    // unsupported.
    let vf32 = Tensor::from_vec_col_major(vec![2], vec![1.0_f32, 2.0])?;
    assert!(v1.outer(&vf32, &mut e).is_err());
    let vbool = Tensor::from_vec_col_major(vec![2], vec![true, false])?;
    assert!(vbool.outer(&vbool, &mut e).is_err());
    let trace = TraceContext::new();
    let tf64 = trace.input_symbolic_shape(DType::F64, 1)?;
    let tf32 = trace.input_symbolic_shape(DType::F32, 1)?;
    assert_eq!(tf64.outer(&tf32)?.dtype(), DType::F64);
    let other_trace = TraceContext::new();
    let foreign_t = other_trace.input_symbolic_shape(DType::F64, 1)?;
    assert!(tf64.outer(&foreign_t).is_err());
    #[cfg(feature = "autodiff")]
    {
        use tenferro_ad::EagerRuntime;
        use tenferro_linalg::EagerLinalgOps;

        let ctx = EagerRuntime::new()?;
        ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
            let ef64 = s.constant_from_host(v1.duplicate()?)?;
            let ef32 = s.constant_from_host(vf32.duplicate()?)?;
            assert_eq!(s.outer(&ef64, &ef32)?.dtype(), DType::F64);
            let ebool = s.constant_from_host(vbool.duplicate()?)?;
            assert!(s.outer(&ebool, &ebool).is_err());
            Ok::<_, tenferro_ad::Error>(())
        })?;

        // Foreign runtime check
        let other = EagerRuntime::new()?;
        let foreign = other.constant_from(v1.duplicate()?)?;
        let local = ctx.constant_from(v1)?;
        ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
            let err = s.outer(&local, &foreign).unwrap_err();
            assert!(
                matches!(err, tenferro_ad::Error::ContextMismatch { .. }),
                "expected ContextMismatch, got {err:?}"
            );
            Ok::<_, tenferro_ad::Error>(())
        })?;
    }

    Ok(())
}

#[cfg(feature = "autodiff")]
#[test]
fn outer_gradients_match_analytical_and_finite_difference() -> TR<()> {
    use tenferro_ad::{EagerRuntime, TracedTensorAdExt};
    use tenferro_linalg::EagerLinalgOps;

    // f(a, b) = sum_{i,j} w_{i,j} a_i b_j
    // df/da_i = sum_j w_{i,j} b_j
    // df/db_j = sum_i w_{i,j} a_i
    let a_vals = [1.5_f64, -2.0];
    let b_vals = [0.5_f64, 3.0, -1.0];
    // Column-major [2, 3]: col0=[1, 2], col1=[-1, 0.5], col2=[2, -3]
    let w_vals = [1.0_f64, 2.0, -1.0, 0.5, 2.0, -3.0];

    let want_da = [
        w_vals[0] * b_vals[0] + w_vals[2] * b_vals[1] + w_vals[4] * b_vals[2],
        w_vals[1] * b_vals[0] + w_vals[3] * b_vals[1] + w_vals[5] * b_vals[2],
    ];
    let want_db = [
        w_vals[0] * a_vals[0] + w_vals[1] * a_vals[1],
        w_vals[2] * a_vals[0] + w_vals[3] * a_vals[1],
        w_vals[4] * a_vals[0] + w_vals[5] * a_vals[1],
    ];

    let a_t = Tensor::from_vec_col_major(vec![2], a_vals.to_vec())?;
    let b_t = Tensor::from_vec_col_major(vec![3], b_vals.to_vec())?;
    let w_t = Tensor::from_vec_col_major(vec![2, 3], w_vals.to_vec())?;

    // Eager backward + JVP
    let ctx = EagerRuntime::new()?;
    let ea = ctx.variable_from(a_t.duplicate()?)?;
    let eb = ctx.variable_from(b_t.duplicate()?)?;
    let da_tan = Tensor::from_vec_col_major(vec![2], vec![0.3_f64, -0.7])?;
    let eager_jvp = ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        let ew = s.constant_from_host(w_t.duplicate()?)?;
        let out = s.outer(&ea, &eb)?;
        let weighted = s.mul(&out, &ew)?;
        let loss = s.reduce_sum(&weighted, None)?;
        s.backward(&loss)?;
        let tan = s.constant_from_host(da_tan.duplicate()?)?;
        let jvp = s.jvp(&loss, &ea, &tan)?;
        s.duplicate_value(&jvp)
    })?;
    let eager_da = ea.grad()?.ok_or("missing eager da")?;
    let eager_db = eb.grad()?.ok_or("missing eager db")?;
    for (got, want) in eager_da.as_slice::<f64>()?.iter().zip(want_da) {
        assert!((got - want).abs() < 1e-12, "eager da: {got} vs {want}");
    }
    for (got, want) in eager_db.as_slice::<f64>()?.iter().zip(want_db) {
        assert!((got - want).abs() < 1e-12, "eager db: {got} vs {want}");
    }
    let want_jvp = want_da[0] * 0.3 + want_da[1] * (-0.7);
    assert!((eager_jvp.as_slice::<f64>()?[0] - want_jvp).abs() < 1e-12);

    // Traced symbolic-shape grad + JVP
    let trace = TraceContext::new();
    let ta = trace.input_symbolic_shape(DType::F64, 1)?;
    let tb = trace.input_symbolic_shape(DType::F64, 1)?;
    let tw = trace.input_symbolic_shape(DType::F64, 2)?;
    let loss = ta.outer(&tb)?.mul(&tw)?.reduce_sum(None)?;
    let grad_a = loss.grad(&ta)?;
    let grad_b = loss.grad(&tb)?;
    let t_tan = trace.input_symbolic_shape(DType::F64, 1)?;
    let traced_jvp = loss.jvp(&ta, &t_tan)?;
    let outs = run_core_traced(
        &[&grad_a, &grad_b, &traced_jvp],
        &[(&ta, &a_t), (&tb, &b_t), (&tw, &w_t), (&t_tan, &da_tan)],
    )?;
    for (got, want) in outs[0].as_slice::<f64>()?.iter().zip(want_da) {
        assert!((got - want).abs() < 1e-12, "traced da: {got} vs {want}");
    }
    for (got, want) in outs[1].as_slice::<f64>()?.iter().zip(want_db) {
        assert!((got - want).abs() < 1e-12, "traced db: {got} vs {want}");
    }
    assert!((outs[2].as_slice::<f64>()?[0] - want_jvp).abs() < 1e-12);

    // Central finite difference check on concrete outer
    let mut e = CpuEngine::serial();
    let eval_loss = |av: &[f64], bv: &[f64], eng: &mut CpuEngine| -> TR<f64> {
        let out = Tensor::from_vec_col_major(vec![2], av.to_vec())?
            .outer(&Tensor::from_vec_col_major(vec![3], bv.to_vec())?, eng)?;
        Ok(out
            .as_slice::<f64>()?
            .iter()
            .zip(w_vals)
            .map(|(x, w)| x * w)
            .sum())
    };
    let eps = 1e-6;
    for i in 0..2 {
        let mut plus = a_vals;
        let mut minus = a_vals;
        plus[i] += eps;
        minus[i] -= eps;
        let fd = (eval_loss(&plus, &b_vals, &mut e)? - eval_loss(&minus, &b_vals, &mut e)?)
            / (2.0 * eps);
        assert!(
            (fd - want_da[i]).abs() < 1e-8,
            "fd da[{i}]: {fd} vs {}",
            want_da[i]
        );
    }
    for j in 0..3 {
        let mut plus = b_vals;
        let mut minus = b_vals;
        plus[j] += eps;
        minus[j] -= eps;
        let fd = (eval_loss(&a_vals, &plus, &mut e)? - eval_loss(&a_vals, &minus, &mut e)?)
            / (2.0 * eps);
        assert!(
            (fd - want_db[j]).abs() < 1e-8,
            "fd db[{j}]: {fd} vs {}",
            want_db[j]
        );
    }

    // Complex64 traced symbolic-shape VJP check (holomorphic f(a, b) = a outer b,
    // cotangent c => vjp_a = sum_j c_{i,j} * conj(b_j), vjp_b = sum_i c_{i,j} * conj(a_i)
    // under inner product Re<c, df> = Re(sum conj(c) df), verified against finite diff of Re<c, f>).
    let ac_vals = [Complex64::new(1.0, 1.0), Complex64::new(2.0, -1.0)];
    let bc_vals = [Complex64::new(3.0, 2.0), Complex64::new(0.0, -1.0)];
    let cot_vals = [
        Complex64::new(1.0, -0.5),
        Complex64::new(-2.0, 1.0),
        Complex64::new(0.5, 2.0),
        Complex64::new(1.5, -1.0),
    ];
    let ac_t = Tensor::from_vec_col_major(vec![2], ac_vals.to_vec())?;
    let bc_t = Tensor::from_vec_col_major(vec![2], bc_vals.to_vec())?;
    let cot_t = Tensor::from_vec_col_major(vec![2, 2], cot_vals.to_vec())?;

    let trace_c = TraceContext::new();
    let tac = trace_c.input_symbolic_shape(DType::C64, 1)?;
    let tbc = trace_c.input_symbolic_shape(DType::C64, 1)?;
    let tcot = trace_c.input_symbolic_shape(DType::C64, 2)?;
    let out_c = tac.outer(&tbc)?;
    let vjp_a = out_c.vjp(&tac, &tcot)?;
    let vjp_b = out_c.vjp(&tbc, &tcot)?;
    let c_outs = run_core_traced(
        &[&vjp_a, &vjp_b],
        &[(&tac, &ac_t), (&tbc, &bc_t), (&tcot, &cot_t)],
    )?;
    // Verify directional derivative identity: Re<cot, df> == Re<vjp_a, da> + Re<vjp_b, db>
    let da_c = [Complex64::new(0.25, -0.5), Complex64::new(-0.1, 0.3)];
    let db_c = [Complex64::new(-0.2, 0.4), Complex64::new(0.6, -0.15)];
    let eval_real_obj = |av: &[Complex64], bv: &[Complex64], eng: &mut CpuEngine| -> TR<f64> {
        let out = Tensor::from_vec_col_major(vec![2], av.to_vec())?
            .outer(&Tensor::from_vec_col_major(vec![2], bv.to_vec())?, eng)?;
        Ok(out
            .as_slice::<Complex64>()?
            .iter()
            .zip(cot_vals)
            .map(|(&z, c)| (c.conj() * z).re)
            .sum())
    };
    let a_plus: Vec<Complex64> = ac_vals.iter().zip(da_c).map(|(x, d)| x + d * eps).collect();
    let a_minus: Vec<Complex64> = ac_vals.iter().zip(da_c).map(|(x, d)| x - d * eps).collect();
    let b_plus: Vec<Complex64> = bc_vals.iter().zip(db_c).map(|(x, d)| x + d * eps).collect();
    let b_minus: Vec<Complex64> = bc_vals.iter().zip(db_c).map(|(x, d)| x - d * eps).collect();
    let fd_c = (eval_real_obj(&a_plus, &b_plus, &mut e)?
        - eval_real_obj(&a_minus, &b_minus, &mut e)?)
        / (2.0 * eps);
    let inner_a: f64 = c_outs[0]
        .as_slice::<Complex64>()?
        .iter()
        .zip(da_c)
        .map(|(&g, d)| (g.conj() * d).re)
        .sum();
    let inner_b: f64 = c_outs[1]
        .as_slice::<Complex64>()?
        .iter()
        .zip(db_c)
        .map(|(&g, d)| (g.conj() * d).re)
        .sum();
    assert!(
        (fd_c - (inner_a + inner_b)).abs() < 1e-8,
        "complex vjp mismatch: fd={fd_c} vs inner={}",
        inner_a + inner_b
    );

    Ok(())
}

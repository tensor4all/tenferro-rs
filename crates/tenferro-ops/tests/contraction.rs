mod common;

use common::{layouts, logical};
use num_complex::{Complex32, Complex64};
use std::slice::from_mut;
use tenferro_core::{
    layout::Layout,
    op::{apply, run_into, run_into_with_modes, Error, Input},
    target::{Coeff, TargetMode},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{DotGeneral, MatMul};

fn engine() -> tenferro_core::engine::Engine {
    serial()
}

fn matmul_config() -> DotGeneral {
    DotGeneral::new(&[1], &[0], &[], &[])
}

#[test]
fn matmul_f64_matches_the_reference_product() {
    let mut e = engine();
    let a = Tensor::new([2, 3], &[1.0_f64, 4.0, 2.0, 5.0, 3.0, 6.0])
        .unwrap()
        .into_dyn();
    let b = Tensor::new(
        [3, 4],
        &[
            1.0_f64, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0, 4.0, 8.0, 12.0,
        ],
    )
    .unwrap()
    .into_dyn();
    let c = apply(&MatMul, &mut e, [&a, &b]).unwrap();
    assert_eq!(c.layout().dims(), &[2, 4]);
    assert_eq!(
        logical::<f64>(&c),
        [38.0, 83.0, 44.0, 98.0, 50.0, 113.0, 56.0, 128.0]
    );
    let d = apply(&matmul_config(), &mut e, [&a, &b]).unwrap();
    assert_eq!(logical::<f64>(&d), logical::<f64>(&c));
}

#[test]
fn dot_general_covers_inner_product_batch_and_zero_extents() {
    let mut e = engine();
    let a = Tensor::new([3], &[1.0_f64, 2.0, 3.0]).unwrap().into_dyn();
    let b = Tensor::new([3], &[4.0_f64, 5.0, 6.0]).unwrap().into_dyn();
    let inner = apply(&DotGeneral::new(&[0], &[0], &[], &[]), &mut e, [&a, &b]).unwrap();
    assert!(inner.layout().dims().is_empty());
    assert_eq!(logical::<f64>(&inner), [32.0]);

    let lhs_values: Vec<f64> = (1..=8).map(|v| v as f64).collect();
    let rhs_values: Vec<f64> = (1..=8).map(|v| 9.0 - v as f64).collect();
    let lhs = Tensor::new([2, 2, 2], &lhs_values).unwrap().into_dyn();
    let rhs = Tensor::new([2, 2, 2], &rhs_values).unwrap().into_dyn();
    let batched = apply(
        &DotGeneral::new(&[1], &[0], &[2], &[2]),
        &mut e,
        [&lhs, &rhs],
    )
    .unwrap();
    assert_eq!(batched.layout().dims(), &[2, 2, 2]);
    let got = logical::<f64>(&batched);
    for batch in 0..2 {
        for i in 0..2 {
            for j in 0..2 {
                let mut expected = 0.0;
                for k in 0..2 {
                    let left = lhs_values[i + 2 * (k + 2 * batch)];
                    let right = rhs_values[k + 2 * (j + 2 * batch)];
                    expected += left * right;
                }
                assert_eq!(got[i + 2 * (j + 2 * batch)], expected);
            }
        }
    }

    let zero_k_lhs = Tensor::new([2, 0], &[] as &[f64]).unwrap().into_dyn();
    let zero_k_rhs = Tensor::new([0, 3], &[] as &[f64]).unwrap().into_dyn();
    let zeros = apply(&matmul_config(), &mut e, [&zero_k_lhs, &zero_k_rhs]).unwrap();
    assert_eq!(zeros.layout().dims(), &[2, 3]);
    assert_eq!(logical::<f64>(&zeros), [0.0; 6]);

    let empty_lhs = Tensor::new([0, 0], &[] as &[f64]).unwrap().into_dyn();
    let empty_rhs = Tensor::new([0, 0], &[] as &[f64]).unwrap().into_dyn();
    let empty = apply(&matmul_config(), &mut e, [&empty_lhs, &empty_rhs]).unwrap();
    assert_eq!(empty.layout().dims(), &[0, 0]);
    assert!(logical::<f64>(&empty).is_empty());
}

#[test]
fn contraction_honors_conjugation_and_scaled_combine_modes() {
    let mut e = engine();
    let lhs_data = [
        Complex64::new(1.0, 2.0),
        Complex64::new(-3.0, 0.5),
        Complex64::new(2.0, -1.0),
        Complex64::new(0.25, 4.0),
    ];
    let rhs_data = [
        Complex64::new(-2.0, 1.0),
        Complex64::new(1.5, -0.25),
        Complex64::new(0.5, 3.0),
        Complex64::new(-1.0, -2.0),
    ];
    let initial = [
        Complex64::new(1.0, -1.0),
        Complex64::new(2.0, 0.5),
        Complex64::new(-3.0, 2.0),
        Complex64::new(0.25, -4.0),
    ];
    let lhs = Tensor::new([2, 2], &lhs_data).unwrap().into_dyn();
    let rhs = Tensor::new([2, 2], &rhs_data).unwrap().into_dyn();
    let mut out = Tensor::new([2, 2], &initial).unwrap().into_dyn();
    let alpha = Complex64::new(0.5, -1.0);
    let beta = Complex64::new(-0.25, 0.75);
    let mode = [TargetMode::Combine {
        alpha: Coeff::complex(alpha.re, alpha.im),
        beta: Coeff::complex(beta.re, beta.im),
    }];
    run_into_with_modes(
        &matmul_config(),
        &mut e,
        [Input::from(&lhs).conj(), Input::from(&rhs).conj()],
        from_mut(&mut out),
        &mode,
    )
    .unwrap();
    let got = logical::<Complex64>(&out);
    for column in 0..2 {
        for row in 0..2 {
            let mut dot = Complex64::new(0.0, 0.0);
            for k in 0..2 {
                let left = lhs_data[row + 2 * k].conj();
                let right = rhs_data[k + 2 * column].conj();
                dot += left * right;
            }
            let index = row + 2 * column;
            let expected = alpha * dot + beta * initial[index];
            assert!((got[index] - expected).norm() < 1e-12);
        }
    }
}

#[test]
fn contraction_destinations_cover_overwrite_accumulate_scaled_and_padding() {
    let mut e = engine();
    let lhs = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let rhs = Tensor::new([3, 2], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let dot = [22.0_f64, 28.0, 49.0, 64.0];
    let initial = [10.0_f64, 20.0, 30.0, 40.0];

    let mut out = Tensor::new([2, 2], &[7.0_f64; 4]).unwrap().into_dyn();
    run_into(&MatMul, &mut e, [&lhs, &rhs], from_mut(&mut out)).unwrap();
    assert_eq!(logical::<f64>(&out), dot);

    let mut out = Tensor::new([2, 2], &initial).unwrap().into_dyn();
    let accumulate = [TargetMode::Combine {
        alpha: Coeff::real(1.0),
        beta: Coeff::real(1.0),
    }];
    run_into_with_modes(
        &MatMul,
        &mut e,
        [&lhs, &rhs],
        from_mut(&mut out),
        &accumulate,
    )
    .unwrap();
    for (got, (&value, &old)) in logical::<f64>(&out).iter().zip(dot.iter().zip(&initial)) {
        assert!((got - (value + old)).abs() < 1e-12);
    }

    let mut out = Tensor::new([2, 2], &initial).unwrap().into_dyn();
    let scaled = [TargetMode::Combine {
        alpha: Coeff::real(2.0),
        beta: Coeff::real(-0.5),
    }];
    run_into_with_modes(
        &DotGeneral::new(&[1], &[0], &[], &[]),
        &mut e,
        [&lhs, &rhs],
        from_mut(&mut out),
        &scaled,
    )
    .unwrap();
    for (got, (&value, &old)) in logical::<f64>(&out).iter().zip(dot.iter().zip(&initial)) {
        assert!((got - (2.0 * value - 0.5 * old)).abs() < 1e-12);
    }

    // beta == 0 never reads a NaN destination.
    let mut out = Tensor::new([2, 2], &[f64::NAN; 4]).unwrap().into_dyn();
    let overwrite = [TargetMode::Combine {
        alpha: Coeff::real(1.0),
        beta: Coeff::real(0.0),
    }];
    run_into_with_modes(
        &MatMul,
        &mut e,
        [&lhs, &rhs],
        from_mut(&mut out),
        &overwrite,
    )
    .unwrap();
    assert_eq!(logical::<f64>(&out), dot);

    // A padded destination is written directly, leaving its gaps untouched.
    let gap = 99.0;
    let layout = Layout::new(&[2, 2], &[1, 3], 0).unwrap();
    let mut padded = Tensor::from_host_buffer(
        layout,
        vec![
            0.0_f64, 0.0, gap, 0.0, 0.0, gap, // six elements cover span 0..5 with padding
        ]
        .into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    run_into(&MatMul, &mut e, [&lhs, &rhs], from_mut(&mut padded)).unwrap();
    assert_eq!(logical::<f64>(&padded), dot);
    let guard = padded.map().unwrap();
    let raw = guard.host::<f64>().unwrap();
    assert_eq!(raw.data()[2], gap);

    let mut padded = Tensor::from_host_buffer(
        Layout::new(&[2, 2], &[1, 3], 0).unwrap(),
        vec![10.0_f64, 20.0, gap, 30.0, 40.0, gap].into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    run_into_with_modes(
        &MatMul,
        &mut e,
        [&lhs, &rhs],
        from_mut(&mut padded),
        &accumulate,
    )
    .unwrap();
    assert_eq!(logical::<f64>(&padded), [32.0, 48.0, 79.0, 104.0]);
    let guard = padded.map().unwrap();
    let raw = guard.host::<f64>().unwrap();
    assert_eq!(raw.data()[2], gap);
}

#[test]
fn contraction_reads_transposed_and_reversed_inputs() {
    let mut e = engine();
    let source = Tensor::new([3, 2], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let lhs = source.t();
    let rhs = Tensor::new([3, 2], &[7.0_f64, 8.0, 9.0, 10.0, 11.0, 12.0])
        .unwrap()
        .into_dyn();
    let out = apply(&MatMul, &mut e, [&lhs, &rhs]).unwrap();
    assert_eq!(logical::<f64>(&out), [50.0, 122.0, 68.0, 167.0]);

    let values = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let rhs = Tensor::new([3, 2], &[1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0])
        .unwrap()
        .into_dyn();
    for operand in layouts(&values) {
        let out = apply(&MatMul, &mut e, [&operand, &rhs]).unwrap();
        assert_eq!(logical::<f64>(&out), [1.0, 2.0, 3.0, 4.0]);
    }
}

#[test]
fn contraction_covers_supported_dtypes() {
    let mut e = engine();
    let f32_lhs = Tensor::new([2, 2], &[1.0_f32, 2.0, 3.0, 4.0])
        .unwrap()
        .into_dyn();
    let f32_rhs = Tensor::new([2, 1], &[5.0_f32, 6.0]).unwrap().into_dyn();
    let mut f32_out = Tensor::new([2, 1], &[7.0_f32, 8.0]).unwrap().into_dyn();
    let f32_mode = [TargetMode::Combine {
        alpha: Coeff::real(2.0),
        beta: Coeff::real(-0.5),
    }];
    run_into_with_modes(
        &MatMul,
        &mut e,
        [&f32_lhs, &f32_rhs],
        from_mut(&mut f32_out),
        &f32_mode,
    )
    .unwrap();
    let got = logical::<f32>(&f32_out);
    assert!((got[0] - 42.5).abs() < 1e-5);
    assert!((got[1] - 64.0).abs() < 1e-5);

    let c32_lhs = Tensor::new(
        [1, 2],
        &[Complex32::new(1.0, 1.0), Complex32::new(2.0, -1.0)],
    )
    .unwrap()
    .into_dyn();
    let c32_rhs = Tensor::new(
        [2, 1],
        &[Complex32::new(0.5, -1.0), Complex32::new(3.0, 0.25)],
    )
    .unwrap()
    .into_dyn();
    let mut c32_out = Tensor::new([1, 1], &[Complex32::new(-2.0, 0.5)])
        .unwrap()
        .into_dyn();
    let alpha = Complex32::new(1.5, -0.25);
    let beta = Complex32::new(0.25, 0.5);
    let c32_mode = [TargetMode::Combine {
        alpha: Coeff::complex(alpha.re as f64, alpha.im as f64),
        beta: Coeff::complex(beta.re as f64, beta.im as f64),
    }];
    run_into_with_modes(
        &MatMul,
        &mut e,
        [Input::from(&c32_lhs).conj(), Input::from(&c32_rhs)],
        from_mut(&mut c32_out),
        &c32_mode,
    )
    .unwrap();
    let lhs = logical::<Complex32>(&c32_lhs);
    let rhs = logical::<Complex32>(&c32_rhs);
    let dot = lhs[0].conj() * rhs[0] + lhs[1].conj() * rhs[1];
    let expected = alpha * dot + beta * Complex32::new(-2.0, 0.5);
    let actual = logical::<Complex32>(&c32_out)[0];
    assert!((actual - expected).norm() < 1e-5);
}

#[test]
fn contraction_errors_are_refused_before_writing() {
    let mut e = engine();
    let lhs = Tensor::new([2, 2], &[1.0_f64, 2.0, 3.0, 4.0])
        .unwrap()
        .into_dyn();
    let rhs = Tensor::new([2, 2], &[5.0_f64, 6.0, 7.0, 8.0])
        .unwrap()
        .into_dyn();

    let mut out = Tensor::new([4], &[7.0_f64; 4]).unwrap().into_dyn();
    assert!(matches!(
        run_into(&MatMul, &mut e, [&lhs, &rhs], from_mut(&mut out)),
        Err(Error::Shape)
    ));
    assert_eq!(logical::<f64>(&out), [7.0; 4]);

    let vector = Tensor::new([2], &[1.0_f64, 2.0]).unwrap().into_dyn();
    assert!(matches!(
        apply(&MatMul, &mut e, [&vector, &rhs]),
        Err(Error::Shape)
    ));
    let mismatched = Tensor::new([3, 2], &[1.0_f64; 6]).unwrap().into_dyn();
    assert!(matches!(
        apply(&MatMul, &mut e, [&lhs, &mismatched]),
        Err(Error::Shape)
    ));

    for config in [
        DotGeneral::new(&[1, 1], &[0, 1], &[], &[]),
        DotGeneral::new(&[2], &[0], &[], &[]),
        DotGeneral::new(&[1], &[0], &[1], &[1]),
        DotGeneral::new(&[1], &[0], &[0], &[0]),
        DotGeneral::new(&[1], &[0, 1], &[], &[]),
    ] {
        assert!(apply(&config, &mut e, [&lhs, &rhs]).is_err(), "{config:?}");
    }

    let ints = Tensor::new([2, 2], &[1_i64, 2, 3, 4]).unwrap().into_dyn();
    assert!(matches!(
        apply(&MatMul, &mut e, [&ints, &ints]),
        Err(Error::Unsupported)
    ));
    let f32_rhs = Tensor::new([2, 2], &[1.0_f32; 4]).unwrap().into_dyn();
    assert!(matches!(
        apply(&MatMul, &mut e, [&lhs, &f32_rhs]),
        Err(Error::Unsupported)
    ));
    let bools = Tensor::new([2, 2], &[true; 4]).unwrap().into_dyn();
    assert!(matches!(
        apply(&MatMul, &mut e, [&bools, &bools]),
        Err(Error::Unsupported)
    ));
}

#[test]
fn contraction_plans_are_cached_per_engine() {
    let mut e = engine();
    let lhs = Tensor::new([2, 2], &[1.0_f64, 2.0, 3.0, 4.0])
        .unwrap()
        .into_dyn();
    let rhs = Tensor::new([2, 2], &[5.0_f64, 6.0, 7.0, 8.0])
        .unwrap()
        .into_dyn();
    let _ = apply(&MatMul, &mut e, [&lhs, &rhs]).unwrap();
    let _ = apply(&MatMul, &mut e, [&lhs, &rhs]).unwrap();
    assert_eq!(e.plan_cache().stats().cached, 1);
    let _ = apply(&MatMul, &mut e, [&lhs.t(), &rhs]).unwrap();
    assert_eq!(e.plan_cache().stats().cached, 2);
    assert_eq!(e.plan_cache().stats().misses, 2);
}

#[test]
fn contraction_dtypes_report_fresh_output_dtype() {
    let mut e = engine();
    let f32_lhs = Tensor::new([2, 2], &[1.0_f32; 4]).unwrap().into_dyn();
    let f32_rhs = Tensor::new([2, 2], &[1.0_f32; 4]).unwrap().into_dyn();
    assert_eq!(
        apply(&MatMul, &mut e, [&f32_lhs, &f32_rhs])
            .unwrap()
            .dtype(),
        DType::F32
    );
    let c64_lhs = Tensor::new([1, 1], &[Complex64::new(1.0, 1.0)])
        .unwrap()
        .into_dyn();
    let c64_rhs = Tensor::new([1, 1], &[Complex64::new(2.0, -1.0)])
        .unwrap()
        .into_dyn();
    let out = apply(&MatMul, &mut e, [&c64_lhs, &c64_rhs]).unwrap();
    assert_eq!(out.dtype(), DType::C64);
    assert!((logical::<Complex64>(&out)[0] - Complex64::new(3.0, 1.0)).norm() < 1e-12);
}

#[test]
fn matmul_compact_fast_key_matches_general_path_across_sizes_alternation_and_threads() {
    let mut e = engine();
    let general_t_lhs = DotGeneral::new(&[0], &[0], &[], &[]);
    let general_batched = DotGeneral::new(&[1], &[0], &[2], &[2]);
    for (m, k, n) in [
        (2, 2, 2),
        (3, 3, 3),
        (4, 4, 4),
        (8, 8, 8),
        (16, 16, 16),
        (3, 2, 2),
        (1, 4, 1),
    ] {
        let a_vals: Vec<f64> = (0..m * k)
            .map(|i| ((i * 7 + 3) % 13) as f64 * 0.25 + 0.5)
            .collect();
        let b_vals: Vec<f64> = (0..k * n)
            .map(|i| ((i * 5 + 1) % 11) as f64 * 0.25 - 0.25)
            .collect();
        let a = Tensor::new([m, k], &a_vals).unwrap().into_dyn();
        let b = Tensor::new([k, n], &b_vals).unwrap().into_dyn();

        let stats_before = e.plan_cache().stats();
        let got_mm = apply(&MatMul, &mut e, [&a, &b]).unwrap();
        let stats_after_mm = e.plan_cache().stats();
        assert_eq!(
            stats_after_mm.cached,
            stats_before.cached + 1,
            "({m},{k},{n}) compact MatMul should cache a MatMulKey"
        );
        assert_eq!(stats_after_mm.misses, stats_before.misses + 1);

        // `DotGeneral([0], [0], [], [])` on `[&a.t(), &b]` has non-matmul axes
        // so it always routes through `run_general_contraction` and caches a
        // distinct `ContractionKey`.
        let a_t = a.t();
        let got_general = apply(&general_t_lhs, &mut e, [&a_t, &b]).unwrap();
        let stats_after_general = e.plan_cache().stats();
        assert_eq!(
            stats_after_general.cached,
            stats_before.cached + 2,
            "({m},{k},{n}) general DotGeneral must cache a distinct ContractionKey"
        );
        assert_eq!(stats_after_general.misses, stats_before.misses + 2);

        // Explicit size-1 batch axis also routes through `run_general_contraction`
        // with its own `ContractionKey`.
        let a_batched = Tensor::new([m, k, 1], &a_vals).unwrap().into_dyn();
        let b_batched = Tensor::new([k, n, 1], &b_vals).unwrap().into_dyn();
        let got_batched = apply(&general_batched, &mut e, [&a_batched, &b_batched]).unwrap();
        let stats_after_batched = e.plan_cache().stats();
        assert_eq!(
            stats_after_batched.cached,
            stats_before.cached + 3,
            "({m},{k},{n}) batched DotGeneral must cache a distinct ContractionKey"
        );
        assert_eq!(stats_after_batched.misses, stats_before.misses + 3);

        let mm = logical::<f64>(&got_mm);
        let gen = logical::<f64>(&got_general);
        let bat = logical::<f64>(&got_batched);
        assert_eq!(mm.len(), m * n);
        for (i, ((&x, &y), &z)) in mm.iter().zip(&gen).zip(&bat).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "general_t ({m},{k},{n}) idx={i}");
            assert_eq!(x.to_bits(), z.to_bits(), "batched ({m},{k},{n}) idx={i}");
        }
        // Verify numerical values against column-major reference product.
        for col in 0..n {
            for row in 0..m {
                let mut acc = 0.0;
                for p in 0..k {
                    acc += a_vals[row + m * p] * b_vals[p + k * col];
                }
                assert!((mm[row + m * col] - acc).abs() < 1e-11);
            }
        }
    }

    // Padded non-contiguous operand under `MatMul` also routes to
    // `run_general_contraction` with a distinct `ContractionKey`.
    let a4_vals: Vec<f64> = (0..16).map(|i| (i as f64) * 0.5 - 1.0).collect();
    let b4_vals: Vec<f64> = (0..16).map(|i| (i as f64) * 0.25 + 0.5).collect();
    let a4 = Tensor::new([4, 4], &a4_vals).unwrap().into_dyn();
    let b4 = Tensor::new([4, 4], &b4_vals).unwrap().into_dyn();
    let mut padded_buf = Vec::with_capacity(20);
    for col in 0..4 {
        padded_buf.extend_from_slice(&a4_vals[col * 4..(col + 1) * 4]);
        padded_buf.push(999.0);
    }
    let a4_padded =
        Tensor::from_host_buffer(Layout::new(&[4, 4], &[1, 5], 0).unwrap(), padded_buf.into())
            .ok()
            .unwrap()
            .into_dyn();
    let mut pad_e = engine();
    let compact_out = apply(&MatMul, &mut pad_e, [&a4, &b4]).unwrap();
    assert_eq!(pad_e.plan_cache().stats().cached, 1);
    let padded_out = apply(&MatMul, &mut pad_e, [&a4_padded, &b4]).unwrap();
    assert_eq!(pad_e.plan_cache().stats().cached, 2);
    assert_eq!(pad_e.plan_cache().stats().misses, 2);
    for (i, (&x, y)) in logical::<f64>(&compact_out)
        .iter()
        .zip(logical::<f64>(&padded_out))
        .enumerate()
    {
        assert_eq!(x.to_bits(), y.to_bits(), "padded 4x4 idx={i}");
    }

    // Alternating 2x2 and 3x2 shapes cache two compact keys and hit on repeat.
    let mut alt_e = engine();
    let a1 = Tensor::new([2, 2], &[1.0_f64, 2.0, 3.0, 4.0])
        .unwrap()
        .into_dyn();
    let b1 = Tensor::new([2, 2], &[5.0_f64, 6.0, 7.0, 8.0])
        .unwrap()
        .into_dyn();
    let a2 = Tensor::new([3, 2], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let b2 = Tensor::new([2, 2], &[2.0_f64, 1.0, 0.0, 3.0])
        .unwrap()
        .into_dyn();
    for _ in 0..4 {
        let c1 = apply(&MatMul, &mut alt_e, [&a1, &b1]).unwrap();
        let c2 = apply(&MatMul, &mut alt_e, [&a2, &b2]).unwrap();
        assert_eq!(logical::<f64>(&c1), [23.0, 34.0, 31.0, 46.0]);
        assert_eq!(logical::<f64>(&c2), [6.0, 9.0, 12.0, 12.0, 15.0, 18.0]);
    }
    assert_eq!(alt_e.plan_cache().stats().cached, 2);
    assert_eq!(alt_e.plan_cache().stats().misses, 2);

    // Contiguous nonzero-offset sliced operands.
    let big = Tensor::new([2, 4], &[9.0_f64, 9.0, 1.0, 2.0, 3.0, 4.0, 9.0, 9.0])
        .unwrap()
        .into_dyn();
    let slice_a = big.slice(1, 1..3, 1).unwrap();
    let c = apply(&MatMul, &mut alt_e, [&slice_a, &b1]).unwrap();
    assert_eq!(logical::<f64>(&c), [23.0, 34.0, 31.0, 46.0]);

    // Multi-threaded engine shares the same correctness with budget > 1.
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut par = tenferro_cpu::one_route::engine(pool);
    let a16 = Tensor::new([16, 16], &[1.5_f64; 256]).unwrap().into_dyn();
    let b16 = Tensor::new([16, 16], &[2.0_f64; 256]).unwrap().into_dyn();
    let c16 = apply(&MatMul, &mut par, [&a16, &b16]).unwrap();
    assert_eq!(logical::<f64>(&c16), vec![48.0; 256]);
}

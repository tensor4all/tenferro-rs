//! Numerical, edge-case, surface, and plan-cache tests for real-to-real
//! (DCT/DST I–IV) and discrete Hartley (DHT) transforms (#2651).

#[allow(dead_code)]
mod support;

use std::f64::consts::{PI, TAU};

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{
    DhtOptions, DhtnOptions, FftExecutor, FftOps, R2rKind, R2rNorm, R2rOptions, R2rnOptions,
    TracedFftOps,
};
use tenferro_runtime::{ErrorPhase, ExecutionEngine, GraphCompiler, TraceContext};
use tenferro_tensor::{DType, Dest, Error, ErrorKind, Tensor, TensorRead, TensorView, TypedTensor};

const ALL_R2R_KINDS: [R2rKind; 8] = [
    R2rKind::DctI,
    R2rKind::DctII,
    R2rKind::DctIII,
    R2rKind::DctIV,
    R2rKind::DstI,
    R2rKind::DstII,
    R2rKind::DstIII,
    R2rKind::DstIV,
];

/// Independent O(n^2) direct FFTW definition for a 1D real-to-real transform.
fn direct_r2r_1d(x: &[f64], kind: R2rKind, norm: R2rNorm) -> Vec<f64> {
    let n = x.len();
    let nf = n as f64;
    let mut y = vec![0.0_f64; n];
    match kind {
        R2rKind::DctI => {
            assert!(n >= 2);
            let denom = (n - 1) as f64;
            for (k, out) in y.iter_mut().enumerate() {
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                let mut sum = x[0] + sign * x[n - 1];
                for (j, &xj) in x.iter().enumerate().take(n - 1).skip(1) {
                    sum += 2.0 * xj * (PI * (j * k) as f64 / denom).cos();
                }
                *out = sum;
            }
        }
        R2rKind::DctII => {
            for (k, out) in y.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (j, &xj) in x.iter().enumerate() {
                    sum += 2.0 * xj * (PI * (j as f64 + 0.5) * k as f64 / nf).cos();
                }
                *out = sum;
            }
        }
        R2rKind::DctIII => {
            for (k, out) in y.iter_mut().enumerate() {
                let mut sum = x[0];
                for (j, &xj) in x.iter().enumerate().skip(1) {
                    sum += 2.0 * xj * (PI * j as f64 * (k as f64 + 0.5) / nf).cos();
                }
                *out = sum;
            }
        }
        R2rKind::DctIV => {
            for (k, out) in y.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (j, &xj) in x.iter().enumerate() {
                    sum += 2.0 * xj * (PI * (j as f64 + 0.5) * (k as f64 + 0.5) / nf).cos();
                }
                *out = sum;
            }
        }
        R2rKind::DstI => {
            let denom = (n + 1) as f64;
            for (k, out) in y.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (j, &xj) in x.iter().enumerate() {
                    sum += 2.0 * xj * (PI * ((j + 1) * (k + 1)) as f64 / denom).sin();
                }
                *out = sum;
            }
        }
        R2rKind::DstII => {
            for (k, out) in y.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (j, &xj) in x.iter().enumerate() {
                    sum += 2.0 * xj * (PI * (j as f64 + 0.5) * (k + 1) as f64 / nf).sin();
                }
                *out = sum;
            }
        }
        R2rKind::DstIII => {
            for (k, out) in y.iter_mut().enumerate() {
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                let mut sum = sign * x[n - 1];
                for (j, &xj) in x.iter().enumerate().take(n - 1) {
                    sum += 2.0 * xj * (PI * (j + 1) as f64 * (k as f64 + 0.5) / nf).sin();
                }
                *out = sum;
            }
        }
        R2rKind::DstIV => {
            for (k, out) in y.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (j, &xj) in x.iter().enumerate() {
                    sum += 2.0 * xj * (PI * (j as f64 + 0.5) * (k as f64 + 0.5) / nf).sin();
                }
                *out = sum;
            }
        }
    }
    if norm == R2rNorm::Inverse {
        let logical = kind.checked_logical_dft_len(n).unwrap() as f64;
        for out in &mut y {
            *out /= logical;
        }
    }
    y
}

/// Independent O(n^2) direct FFTW definition for a 1D discrete Hartley transform.
fn direct_dht_1d(x: &[f64], norm: R2rNorm) -> Vec<f64> {
    let n = x.len();
    let nf = n as f64;
    let mut y = vec![0.0_f64; n];
    for (k, out) in y.iter_mut().enumerate() {
        let mut sum = 0.0;
        for (j, &xj) in x.iter().enumerate() {
            let angle = TAU * (j * k) as f64 / nf;
            sum += xj * (angle.cos() + angle.sin());
        }
        *out = if norm == R2rNorm::Inverse {
            sum / nf
        } else {
            sum
        };
    }
    y
}

fn direct_along_axis_real(
    input: &[f64],
    shape: &[usize],
    axis: usize,
    f: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let n = shape[axis];
    let stride: usize = shape[..axis].iter().product();
    let block = stride * n;
    let mut output = vec![0.0_f64; input.len()];
    let mut lane = vec![0.0_f64; n];
    for outer in 0..input.len() / block {
        for inner in 0..stride {
            let base = outer * block + inner;
            for (j, slot) in lane.iter_mut().enumerate() {
                *slot = input[base + j * stride];
            }
            let transformed = f(&lane);
            for (k, &val) in transformed.iter().enumerate() {
                output[base + k * stride] = val;
            }
        }
    }
    output
}

fn direct_along_axis_complex(
    input: &[Complex64],
    shape: &[usize],
    axis: usize,
    f: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<Complex64> {
    let re: Vec<f64> = input.iter().map(|z| z.re).collect();
    let im: Vec<f64> = input.iter().map(|z| z.im).collect();
    let re_out = direct_along_axis_real(&re, shape, axis, &f);
    let im_out = direct_along_axis_real(&im, shape, axis, &f);
    re_out
        .into_iter()
        .zip(im_out)
        .map(|(r, i)| Complex64::new(r, i))
        .collect()
}

fn assert_close_real(actual: &[f64], expected: &[f64], tol: f64, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    assert!(
        actual.iter().all(|v| v.is_finite()),
        "{ctx}: non-finite output"
    );
    let max_err = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs() / (1.0 + e.abs()))
        .fold(0.0_f64, f64::max);
    assert!(
        max_err <= tol,
        "{ctx}: max normalized error {max_err:e} > {tol:e}"
    );
}

fn assert_close_complex(actual: &[Complex64], expected: &[Complex64], tol: f64, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    assert!(
        actual.iter().all(|v| v.re.is_finite() && v.im.is_finite()),
        "{ctx}: non-finite output"
    );
    let max_err = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (*a - *e).norm() / (1.0 + e.norm()))
        .fold(0.0_f64, f64::max);
    assert!(
        max_err <= tol,
        "{ctx}: max normalized error {max_err:e} > {tol:e}"
    );
}

fn real_samples(count: usize) -> Vec<f64> {
    (0..count)
        .map(|i| 0.31 + (i as f64 * 0.47).sin() - (i % 5) as f64 * 0.19)
        .collect()
}

fn complex_samples(count: usize) -> Vec<Complex64> {
    (0..count)
        .map(|i| {
            let t = 0.29 * i as f64 + 0.17;
            Complex64::new(t.sin() + 0.4, (1.3 * t).cos() - 0.2)
        })
        .collect()
}

#[test]
fn r2r_all_kinds_match_direct_fftw_definitions_real_and_complex_f32_f64() {
    let mut engines = [
        (1usize, CpuEngine::serial()),
        (
            4usize,
            CpuEngine::new(tenferro_cpu::Pool::builder().threads(4).build().unwrap()),
        ),
    ];
    for (threads, engine) in &mut engines {
        for kind in ALL_R2R_KINDS {
            let lengths: &[usize] = if kind == R2rKind::DctI {
                &[2, 3, 5, 8]
            } else {
                &[1, 2, 3, 5, 8]
            };
            for &n in lengths {
                for (shape, axis) in [(vec![n], 0), (vec![2, n, 3], 1), (vec![2, 3, n], 2)] {
                    let count: usize = shape.iter().product();
                    let real_f64 = real_samples(count);
                    let real_f32: Vec<f32> = real_f64.iter().map(|&v| v as f32).collect();
                    let real_f32_as_f64: Vec<f64> = real_f32.iter().map(|&v| v as f64).collect();
                    let cx_c64 = complex_samples(count);
                    let cx_c32: Vec<Complex32> = cx_c64
                        .iter()
                        .map(|z| Complex32::new(z.re as f32, z.im as f32))
                        .collect();
                    let cx_c32_as_c64: Vec<Complex64> = cx_c32
                        .iter()
                        .map(|z| Complex64::new(z.re as f64, z.im as f64))
                        .collect();

                    let t_f64 =
                        Tensor::from_vec_col_major(shape.clone(), real_f64.clone()).unwrap();
                    let t_f32 = Tensor::from_vec_col_major(shape.clone(), real_f32).unwrap();
                    let t_c64 = Tensor::from_vec_col_major(shape.clone(), cx_c64.clone()).unwrap();
                    let t_c32 = Tensor::from_vec_col_major(shape.clone(), cx_c32).unwrap();

                    for norm in [R2rNorm::None, R2rNorm::Inverse] {
                        let opts = R2rOptions::default()
                            .kind(kind)
                            .axis(axis as isize)
                            .norm(norm);
                        let ctx = format!(
                            "threads={threads} kind={kind:?} n={n} shape={shape:?} axis={axis} norm={norm:?}"
                        );

                        let ref_f64 = direct_along_axis_real(&real_f64, &shape, axis, |lane| {
                            direct_r2r_1d(lane, kind, norm)
                        });
                        let y_f64 = t_f64.r2r_with(&opts, engine).unwrap();
                        assert_eq!(y_f64.dtype(), DType::F64);
                        assert_eq!(y_f64.shape(), shape.as_slice());
                        assert_close_real(y_f64.as_slice::<f64>().unwrap(), &ref_f64, 1e-10, &ctx);

                        let ref_f32 =
                            direct_along_axis_real(&real_f32_as_f64, &shape, axis, |lane| {
                                direct_r2r_1d(lane, kind, norm)
                            });
                        let y_f32 = t_f32.r2r_with(&opts, engine).unwrap();
                        assert_eq!(y_f32.dtype(), DType::F32);
                        let actual_f32: Vec<f64> = y_f32
                            .as_slice::<f32>()
                            .unwrap()
                            .iter()
                            .map(|&v| v as f64)
                            .collect();
                        assert_close_real(&actual_f32, &ref_f32, 1e-5, &ctx);

                        let ref_c64 = direct_along_axis_complex(&cx_c64, &shape, axis, |lane| {
                            direct_r2r_1d(lane, kind, norm)
                        });
                        let y_c64 = t_c64.r2r_with(&opts, engine).unwrap();
                        assert_eq!(y_c64.dtype(), DType::C64);
                        assert_close_complex(
                            y_c64.as_slice::<Complex64>().unwrap(),
                            &ref_c64,
                            1e-10,
                            &ctx,
                        );

                        let ref_c32 =
                            direct_along_axis_complex(&cx_c32_as_c64, &shape, axis, |lane| {
                                direct_r2r_1d(lane, kind, norm)
                            });
                        let y_c32 = t_c32.r2r_with(&opts, engine).unwrap();
                        assert_eq!(y_c32.dtype(), DType::C32);
                        let actual_c32: Vec<Complex64> = y_c32
                            .as_slice::<Complex32>()
                            .unwrap()
                            .iter()
                            .map(|z| Complex64::new(z.re as f64, z.im as f64))
                            .collect();
                        assert_close_complex(&actual_c32, &ref_c32, 1e-5, &ctx);
                    }
                }
            }
        }
    }
}

#[test]
fn dht_matches_direct_fftw_definition_real_and_complex_f32_f64() {
    let mut engines = [
        (1usize, CpuEngine::serial()),
        (
            4usize,
            CpuEngine::new(tenferro_cpu::Pool::builder().threads(4).build().unwrap()),
        ),
    ];
    for (threads, engine) in &mut engines {
        for n in [1, 2, 3, 4, 7, 8] {
            for (shape, axis) in [(vec![n], 0), (vec![2, n, 3], 1), (vec![2, 3, n], 2)] {
                let count: usize = shape.iter().product();
                let real_f64 = real_samples(count);
                let real_f32: Vec<f32> = real_f64.iter().map(|&v| v as f32).collect();
                let real_f32_as_f64: Vec<f64> = real_f32.iter().map(|&v| v as f64).collect();
                let cx_c64 = complex_samples(count);
                let cx_c32: Vec<Complex32> = cx_c64
                    .iter()
                    .map(|z| Complex32::new(z.re as f32, z.im as f32))
                    .collect();
                let cx_c32_as_c64: Vec<Complex64> = cx_c32
                    .iter()
                    .map(|z| Complex64::new(z.re as f64, z.im as f64))
                    .collect();

                let t_f64 = Tensor::from_vec_col_major(shape.clone(), real_f64.clone()).unwrap();
                let t_f32 = Tensor::from_vec_col_major(shape.clone(), real_f32).unwrap();
                let t_c64 = Tensor::from_vec_col_major(shape.clone(), cx_c64.clone()).unwrap();
                let t_c32 = Tensor::from_vec_col_major(shape.clone(), cx_c32).unwrap();

                for norm in [R2rNorm::None, R2rNorm::Inverse] {
                    let opts = DhtOptions::default().axis(axis as isize).norm(norm);
                    let ctx = format!(
                        "threads={threads} dht n={n} shape={shape:?} axis={axis} norm={norm:?}"
                    );

                    let ref_f64 = direct_along_axis_real(&real_f64, &shape, axis, |lane| {
                        direct_dht_1d(lane, norm)
                    });
                    let y_f64 = t_f64.dht_with(&opts, engine).unwrap();
                    assert_close_real(y_f64.as_slice::<f64>().unwrap(), &ref_f64, 1e-10, &ctx);

                    let ref_f32 = direct_along_axis_real(&real_f32_as_f64, &shape, axis, |lane| {
                        direct_dht_1d(lane, norm)
                    });
                    let y_f32 = t_f32.dht_with(&opts, engine).unwrap();
                    let actual_f32: Vec<f64> = y_f32
                        .as_slice::<f32>()
                        .unwrap()
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    assert_close_real(&actual_f32, &ref_f32, 1e-5, &ctx);

                    let ref_c64 = direct_along_axis_complex(&cx_c64, &shape, axis, |lane| {
                        direct_dht_1d(lane, norm)
                    });
                    let y_c64 = t_c64.dht_with(&opts, engine).unwrap();
                    assert_close_complex(
                        y_c64.as_slice::<Complex64>().unwrap(),
                        &ref_c64,
                        1e-10,
                        &ctx,
                    );

                    let ref_c32 = direct_along_axis_complex(&cx_c32_as_c64, &shape, axis, |lane| {
                        direct_dht_1d(lane, norm)
                    });
                    let y_c32 = t_c32.dht_with(&opts, engine).unwrap();
                    let actual_c32: Vec<Complex64> = y_c32
                        .as_slice::<Complex32>()
                        .unwrap()
                        .iter()
                        .map(|z| Complex64::new(z.re as f64, z.im as f64))
                        .collect();
                    assert_close_complex(&actual_c32, &ref_c32, 1e-5, &ctx);
                }
            }
        }
    }
}

#[test]
fn r2r_and_dht_exact_small_length_edge_cases() {
    let mut engine = CpuEngine::serial();

    // DHT at n = 1 preserves -0.0 and NaN bits verbatim for both norms.
    let nan_f64 = f64::from_bits(0x7ff8_0000_0000_0123);
    let special_f64 = Tensor::from_vec_col_major([2, 1], vec![-0.0_f64, nan_f64]).unwrap();
    for norm in [R2rNorm::None, R2rNorm::Inverse] {
        let out = special_f64
            .dht_with(&DhtOptions::default().axis(1).norm(norm), &mut engine)
            .unwrap();
        let slice = out.as_slice::<f64>().unwrap();
        assert_eq!(slice[0].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(slice[1].to_bits(), nan_f64.to_bits());
    }

    let nan_f32 = f32::from_bits(0x7fc0_0042);
    let special_c32 =
        Tensor::from_vec_col_major([1], vec![Complex32::new(-0.0_f32, nan_f32)]).unwrap();
    let out_c32 = special_c32.dht(&mut engine).unwrap();
    let c32_val = out_c32.as_slice::<Complex32>().unwrap()[0];
    assert_eq!(c32_val.re.to_bits(), (-0.0_f32).to_bits());
    assert_eq!(c32_val.im.to_bits(), nan_f32.to_bits());

    // Exact n = 1 R2R identities.
    let x1 = Tensor::from_vec_col_major([1], vec![3.25_f64]).unwrap();
    for kind in [R2rKind::DctII, R2rKind::DstI, R2rKind::DstII] {
        let y = x1
            .r2r_with(&R2rOptions::default().kind(kind), &mut engine)
            .unwrap();
        assert_close_real(y.as_slice::<f64>().unwrap(), &[6.5], 1e-13, "n=1 2x");
    }
    for kind in [R2rKind::DctIII, R2rKind::DstIII] {
        let y = x1
            .r2r_with(&R2rOptions::default().kind(kind), &mut engine)
            .unwrap();
        assert_close_real(y.as_slice::<f64>().unwrap(), &[3.25], 1e-13, "n=1 x");
    }
    // Inverse scaling at n = 1: DstI has L = 2*(1+1) = 4, DctII/DstII have L = 2.
    let y_dst1_inv = x1
        .r2r_with(
            &R2rOptions::default()
                .kind(R2rKind::DstI)
                .norm(R2rNorm::Inverse),
            &mut engine,
        )
        .unwrap();
    assert_close_real(
        y_dst1_inv.as_slice::<f64>().unwrap(),
        &[6.5 / 4.0],
        1e-13,
        "DstI n=1 Inverse uses L=2(n+1)=4",
    );

    // Exact DctI at n = 2: [x0 + x1, x0 - x1], L = 2*(2-1) = 2.
    let x2 = Tensor::from_vec_col_major([2], vec![1.5_f64, 4.0_f64]).unwrap();
    let y_dct1 = x2
        .r2r_with(&R2rOptions::default().kind(R2rKind::DctI), &mut engine)
        .unwrap();
    assert_close_real(
        y_dct1.as_slice::<f64>().unwrap(),
        &[5.5, -2.5],
        1e-13,
        "DctI n=2 None",
    );
    let y_dct1_inv = x2
        .r2r_with(
            &R2rOptions::default()
                .kind(R2rKind::DctI)
                .norm(R2rNorm::Inverse),
            &mut engine,
        )
        .unwrap();
    assert_close_real(
        y_dct1_inv.as_slice::<f64>().unwrap(),
        &[2.75, -1.25],
        1e-13,
        "DctI n=2 Inverse uses L=2(n-1)=2",
    );

    // DctI requires n >= 2: rejected on concrete, executor, graph build, and prepare.
    let err = x1
        .r2r_with(&R2rOptions::default().kind(R2rKind::DctI), &mut engine)
        .unwrap_err();
    assert!(matches!(err, Error::Validation { .. }), "{err:?}");

    let mut executor = FftExecutor::default();
    let err = executor
        .r2r_with(&x1, &R2rOptions::default().kind(R2rKind::DctI), &mut engine)
        .unwrap_err();
    assert!(matches!(err, Error::Validation { .. }), "{err:?}");

    let trace = TraceContext::new();
    let x1_traced = trace.from_vec_col_major([1], vec![1.0_f64]).unwrap();
    let err = x1_traced
        .r2r_with(&R2rOptions::default().kind(R2rKind::DctI))
        .unwrap_err();
    assert_eq!(err.phase(), Some(ErrorPhase::GraphBuild));

    // Symbolic input accepted at graph build, rejected at Runtime::prepare when bound to n = 1.
    let trace = TraceContext::new();
    let sym = trace.input_symbolic_shape(DType::F64, 1).unwrap();
    let out = sym
        .r2r_with(&R2rOptions::default().kind(R2rKind::DctI))
        .unwrap();
    let program = GraphCompiler::new().compile(&[&out], &[&sym]).unwrap();
    let runtime = support::cpu_runtime_with_fft(&engine).unwrap();
    let reads = [TensorRead::from_tensor(&x1)];
    let err = runtime
        .prepare(&program, &reads, &[engine.target()])
        .unwrap_err();
    assert_eq!(err.phase(), Some(ErrorPhase::Compile));
}

#[test]
fn r2r_and_dht_paired_round_trips_1d_and_nd() {
    let mut engine = CpuEngine::serial();

    // 1D round trips for every R2rKind on real and complex inputs.
    let x_real = Tensor::from_vec_col_major([3, 6], real_samples(18)).unwrap();
    let x_cx = Tensor::from_vec_col_major([3, 6], complex_samples(18)).unwrap();
    for kind in ALL_R2R_KINDS {
        let fwd_opts = R2rOptions::default().kind(kind).axis(1).norm(R2rNorm::None);
        let inv_opts = R2rOptions::default()
            .kind(kind.inverse_kind())
            .axis(1)
            .norm(R2rNorm::Inverse);

        let y = x_real.r2r_with(&fwd_opts, &mut engine).unwrap();
        let rec = y.r2r_with(&inv_opts, &mut engine).unwrap();
        assert_close_real(
            rec.as_slice::<f64>().unwrap(),
            x_real.as_slice::<f64>().unwrap(),
            1e-12,
            &format!("1D real round-trip {kind:?}"),
        );

        let yc = x_cx.r2r_with(&fwd_opts, &mut engine).unwrap();
        let recc = yc.r2r_with(&inv_opts, &mut engine).unwrap();
        assert_close_complex(
            recc.as_slice::<Complex64>().unwrap(),
            x_cx.as_slice::<Complex64>().unwrap(),
            1e-12,
            &format!("1D complex round-trip {kind:?}"),
        );
    }

    // N-D mixed-kind r2rn round trip.
    let grid = Tensor::from_vec_col_major([4, 5, 3], real_samples(60)).unwrap();
    let kinds = vec![R2rKind::DctI, R2rKind::DctII, R2rKind::DstIV];
    let inv_kinds: Vec<R2rKind> = kinds.iter().map(|k| k.inverse_kind()).collect();
    let y_nd = grid
        .r2rn_with(
            &R2rnOptions::default()
                .kinds(kinds)
                .axes(vec![0, 1, 2])
                .norm(R2rNorm::None),
            &mut engine,
        )
        .unwrap();
    let rec_nd = y_nd
        .r2rn_with(
            &R2rnOptions::default()
                .kinds(inv_kinds)
                .axes(vec![0, 1, 2])
                .norm(R2rNorm::Inverse),
            &mut engine,
        )
        .unwrap();
    assert_close_real(
        rec_nd.as_slice::<f64>().unwrap(),
        grid.as_slice::<f64>().unwrap(),
        1e-11,
        "3D mixed-kind r2rn round-trip",
    );

    // 1D and N-D DHT round trips.
    let y_dht = x_real
        .dht_with(&DhtOptions::default().axis(1), &mut engine)
        .unwrap();
    let rec_dht = y_dht
        .dht_with(
            &DhtOptions::default().axis(1).norm(R2rNorm::Inverse),
            &mut engine,
        )
        .unwrap();
    assert_close_real(
        rec_dht.as_slice::<f64>().unwrap(),
        x_real.as_slice::<f64>().unwrap(),
        1e-12,
        "1D DHT round-trip",
    );

    let y_dhtn = grid.dhtn(&mut engine).unwrap();
    let rec_dhtn = y_dhtn
        .dhtn_with(&DhtnOptions::default().norm(R2rNorm::Inverse), &mut engine)
        .unwrap();
    assert_close_real(
        rec_dhtn.as_slice::<f64>().unwrap(),
        grid.as_slice::<f64>().unwrap(),
        1e-11,
        "3D DHTN round-trip",
    );
}

#[test]
fn r2r_and_dht_crop_zero_pad_and_empty_batch_validation() {
    let mut engine = CpuEngine::serial();

    // Crop (5 -> 3) and zero-pad (3 -> 5) along 1D axis match explicit resized input.
    let data = real_samples(5);
    let x = Tensor::from_vec_col_major([5], data.clone()).unwrap();
    let cropped = Tensor::from_vec_col_major([3], data[..3].to_vec()).unwrap();
    let mut padded_vec = data.clone();
    padded_vec.extend_from_slice(&[0.0, 0.0]);
    let padded = Tensor::from_vec_col_major([7], padded_vec).unwrap();

    for kind in [
        R2rKind::DctI,
        R2rKind::DctII,
        R2rKind::DstIII,
        R2rKind::DstIV,
    ] {
        let y_crop = x
            .r2r_with(&R2rOptions::default().kind(kind).n(Some(3)), &mut engine)
            .unwrap();
        let ref_crop = cropped
            .r2r_with(&R2rOptions::default().kind(kind), &mut engine)
            .unwrap();
        assert_close_real(
            y_crop.as_slice::<f64>().unwrap(),
            ref_crop.as_slice::<f64>().unwrap(),
            1e-13,
            "r2r crop",
        );

        let y_pad = x
            .r2r_with(&R2rOptions::default().kind(kind).n(Some(7)), &mut engine)
            .unwrap();
        let ref_pad = padded
            .r2r_with(&R2rOptions::default().kind(kind), &mut engine)
            .unwrap();
        assert_close_real(
            y_pad.as_slice::<f64>().unwrap(),
            ref_pad.as_slice::<f64>().unwrap(),
            1e-13,
            "r2r zero-pad",
        );
    }

    // Padding from input_extent == 0 to valid n_eff is allowed and yields zeros.
    let zero_axis = Tensor::from_vec_col_major([2, 0], Vec::<f64>::new()).unwrap();
    let out = zero_axis
        .r2r_with(
            &R2rOptions::default().kind(R2rKind::DctI).axis(1).n(Some(4)),
            &mut engine,
        )
        .unwrap();
    assert_eq!(out.shape(), &[2, 4]);
    assert_eq!(out.as_slice::<f64>().unwrap(), &[0.0_f64; 8]);

    let out_dht = zero_axis
        .dht_with(&DhtOptions::default().axis(1).n(Some(3)), &mut engine)
        .unwrap();
    assert_eq!(out_dht.shape(), &[2, 3]);
    assert_eq!(out_dht.as_slice::<f64>().unwrap(), &[0.0_f64; 6]);

    // Empty unselected batch axis still validates transform length (DctI rejects n = 1).
    let empty_batch_bad = Tensor::from_vec_col_major([0, 1], Vec::<f64>::new()).unwrap();
    let err = empty_batch_bad
        .r2r_with(
            &R2rOptions::default().kind(R2rKind::DctI).axis(1),
            &mut engine,
        )
        .unwrap_err();
    assert!(matches!(err, Error::Validation { .. }), "{err:?}");
}

#[test]
fn r2r_and_dht_all_surfaces_and_into_overwrite_contract() {
    let mut engine = CpuEngine::serial();
    let mut executor = FftExecutor::default();

    let data = real_samples(12);
    let x = Tensor::from_vec_col_major([3, 4], data.clone()).unwrap();
    let x_typed = TypedTensor::from_vec_col_major([3, 4], data).unwrap();
    let x_view = TensorRead::View(TensorView::f64(&[3, 4], x.as_slice::<f64>().unwrap()).unwrap());

    let r2r_opts = R2rOptions::default()
        .kind(R2rKind::DctIII)
        .axis(1)
        .norm(R2rNorm::Inverse);
    let r2rn_opts = R2rnOptions::default()
        .kinds(vec![R2rKind::DctI, R2rKind::DstII])
        .axes(vec![0, 1])
        .norm(R2rNorm::Inverse);
    let dht_opts = DhtOptions::default().axis(0).norm(R2rNorm::Inverse);
    let dhtn_opts = DhtnOptions::default()
        .axes(vec![0, 1])
        .norm(R2rNorm::Inverse);

    // Concrete FftOps on Tensor, TypedTensor, TensorView, and FftExecutor *_with / *_into.
    let y_r2r = x.r2r_with(&r2r_opts, &mut engine).unwrap();
    let y_r2r_typed = x_typed.r2r_with(&r2r_opts, &mut engine).unwrap();
    let y_r2r_view = x_view.r2r_with(&r2r_opts, &mut engine).unwrap();
    let y_r2r_exec = executor.r2r_with(&x, &r2r_opts, &mut engine).unwrap();
    assert_eq!(
        y_r2r.as_slice::<f64>().unwrap(),
        y_r2r_typed.host_data().unwrap()
    );
    assert_eq!(
        y_r2r.as_slice::<f64>().unwrap(),
        y_r2r_view.as_slice::<f64>().unwrap()
    );
    assert_eq!(
        y_r2r.as_slice::<f64>().unwrap(),
        y_r2r_exec.as_slice::<f64>().unwrap()
    );

    let mut dst = Tensor::from_vec_col_major([3, 4], vec![-99.0_f64; 12]).unwrap();
    executor
        .r2r_into(&x, &r2r_opts, &mut engine, Dest::overwrite(&mut dst))
        .unwrap();
    assert_eq!(
        dst.as_slice::<f64>().unwrap(),
        y_r2r.as_slice::<f64>().unwrap()
    );

    // Accumulate and Scaled (even with beta == 0) must fail with Unsupported without mutating dest.
    let sentinel = vec![42.0_f64; 12];
    let mut untouched = Tensor::from_vec_col_major([3, 4], sentinel.clone()).unwrap();
    let err = x
        .r2r_into(&r2r_opts, &mut engine, Dest::accumulate(&mut untouched))
        .unwrap_err();
    assert!(matches!(err, Error::Unsupported { .. }), "{err:?}");
    assert_eq!(untouched.as_slice::<f64>().unwrap(), sentinel.as_slice());

    let err = executor
        .dhtn_into(
            &x,
            &dhtn_opts,
            &mut engine,
            Dest::scaled(&mut untouched, 1.0_f64, 0.0_f64),
        )
        .unwrap_err();
    assert!(matches!(err, Error::Unsupported { .. }), "{err:?}");
    assert_eq!(untouched.as_slice::<f64>().unwrap(), sentinel.as_slice());

    // TracedFftOps matches concrete bit for bit across all four ops.
    let trace = TraceContext::new();
    let tx = trace
        .from_vec_col_major([3, 4], x.as_slice::<f64>().unwrap().to_vec())
        .unwrap();
    let tr_r2r = tx.r2r_with(&r2r_opts).unwrap();
    let tr_r2rn = tx.r2rn_with(&r2rn_opts).unwrap();
    let tr_dht = tx.dht_with(&dht_opts).unwrap();
    let tr_dhtn = tx.dhtn_with(&dhtn_opts).unwrap();
    let program = GraphCompiler::new()
        .compile(&[&tr_r2r, &tr_r2rn, &tr_dht, &tr_dhtn], &[])
        .unwrap();
    let runtime = support::cpu_runtime_with_fft(&engine).unwrap();
    let traced_outs = support::run_on_engine(&runtime, &mut engine, &program, &[]).unwrap();

    let y_r2rn = x.r2rn_with(&r2rn_opts, &mut engine).unwrap();
    let y_dht = x.dht_with(&dht_opts, &mut engine).unwrap();
    let y_dhtn = x.dhtn_with(&dhtn_opts, &mut engine).unwrap();
    assert_eq!(
        traced_outs[0].as_slice::<f64>().unwrap(),
        y_r2r.as_slice::<f64>().unwrap()
    );
    assert_eq!(
        traced_outs[1].as_slice::<f64>().unwrap(),
        y_r2rn.as_slice::<f64>().unwrap()
    );
    assert_eq!(
        traced_outs[2].as_slice::<f64>().unwrap(),
        y_dht.as_slice::<f64>().unwrap()
    );
    assert_eq!(
        traced_outs[3].as_slice::<f64>().unwrap(),
        y_dhtn.as_slice::<f64>().unwrap()
    );

    // Unsupported dtypes return ErrorKind::Unsupported.
    let bad = Tensor::from_vec_col_major([4], vec![1_i32, 2, 3, 4]).unwrap();
    let err = bad.r2r(&mut engine).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Unsupported);
    let err = bad.dht(&mut engine).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Unsupported);
}

#[test]
fn plan_cache_key_does_not_alias_none_and_inverse_or_distinct_kinds_and_lengths() {
    let mut engine = CpuEngine::serial();
    let mut executor = FftExecutor::default();

    let x = Tensor::from_vec_col_major([4, 6], real_samples(24)).unwrap();
    let mut out_none = Tensor::from_vec_col_major([4, 6], vec![0.0_f64; 24]).unwrap();
    let mut out_inv = Tensor::from_vec_col_major([4, 6], vec![0.0_f64; 24]).unwrap();
    let mut out_again = Tensor::from_vec_col_major([4, 6], vec![0.0_f64; 24]).unwrap();

    // 1. Same shape, same kind (DctI), None vs Inverse must NOT alias in schedule/plan cache.
    let opts_none = R2rOptions::default()
        .kind(R2rKind::DctI)
        .axis(1)
        .norm(R2rNorm::None);
    let opts_inv = R2rOptions::default()
        .kind(R2rKind::DctI)
        .axis(1)
        .norm(R2rNorm::Inverse);

    executor
        .r2r_into(&x, &opts_none, &mut engine, Dest::overwrite(&mut out_none))
        .unwrap();
    let after_none = executor.cache_stats().entries;

    executor
        .r2r_into(&x, &opts_inv, &mut engine, Dest::overwrite(&mut out_inv))
        .unwrap();
    let after_inv = executor.cache_stats().entries;
    assert!(
        after_inv > after_none,
        "Inverse schedule must occupy its own cache entry (before={after_none}, after={after_inv})"
    );

    // Re-running None must hit the existing None schedule (not the Inverse one).
    executor
        .r2r_into(&x, &opts_none, &mut engine, Dest::overwrite(&mut out_again))
        .unwrap();
    assert_eq!(executor.cache_stats().entries, after_inv);
    assert_eq!(
        out_again.as_slice::<f64>().unwrap(),
        out_none.as_slice::<f64>().unwrap()
    );

    let logical_dct1 = R2rKind::DctI.checked_logical_dft_len(6).unwrap() as f64;
    let expected_inv: Vec<f64> = out_none
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .map(|&v| v / logical_dct1)
        .collect();
    assert_close_real(
        out_inv.as_slice::<f64>().unwrap(),
        &expected_inv,
        1e-13,
        "DctI Inverse vs None/L",
    );

    // 2. Different R2rKind of the same shape (DctII vs DstII, None vs Inverse) must NOT alias.
    let mut out_dct2 = Tensor::from_vec_col_major([4, 6], vec![0.0_f64; 24]).unwrap();
    let mut out_dst2 = Tensor::from_vec_col_major([4, 6], vec![0.0_f64; 24]).unwrap();
    executor
        .r2r_into(
            &x,
            &R2rOptions::default()
                .kind(R2rKind::DctII)
                .axis(1)
                .norm(R2rNorm::None),
            &mut engine,
            Dest::overwrite(&mut out_dct2),
        )
        .unwrap();
    executor
        .r2r_into(
            &x,
            &R2rOptions::default()
                .kind(R2rKind::DstII)
                .axis(1)
                .norm(R2rNorm::None),
            &mut engine,
            Dest::overwrite(&mut out_dst2),
        )
        .unwrap();
    assert_ne!(
        out_dct2.as_slice::<f64>().unwrap(),
        out_dst2.as_slice::<f64>().unwrap()
    );

    // 3. N-D r2rn with same shape: None vs Inverse and swapped per-axis kinds must NOT alias.
    let mut nd_none = Tensor::from_vec_col_major([4, 6], vec![0.0_f64; 24]).unwrap();
    let mut nd_inv = Tensor::from_vec_col_major([4, 6], vec![0.0_f64; 24]).unwrap();
    let mut nd_swapped = Tensor::from_vec_col_major([4, 6], vec![0.0_f64; 24]).unwrap();
    let r2rn_none = R2rnOptions::default()
        .kinds(vec![R2rKind::DctII, R2rKind::DstI])
        .axes(vec![0, 1])
        .norm(R2rNorm::None);
    let r2rn_inv = r2rn_none.clone().norm(R2rNorm::Inverse);
    let r2rn_swapped = R2rnOptions::default()
        .kinds(vec![R2rKind::DstI, R2rKind::DctII])
        .axes(vec![0, 1])
        .norm(R2rNorm::None);

    executor
        .r2rn_into(&x, &r2rn_none, &mut engine, Dest::overwrite(&mut nd_none))
        .unwrap();
    executor
        .r2rn_into(&x, &r2rn_inv, &mut engine, Dest::overwrite(&mut nd_inv))
        .unwrap();
    executor
        .r2rn_into(
            &x,
            &r2rn_swapped,
            &mut engine,
            Dest::overwrite(&mut nd_swapped),
        )
        .unwrap();

    let l0 = R2rKind::DctII.checked_logical_dft_len(4).unwrap() as f64;
    let l1 = R2rKind::DstI.checked_logical_dft_len(6).unwrap() as f64;
    let expected_nd_inv: Vec<f64> = nd_none
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .map(|&v| v / (l0 * l1))
        .collect();
    assert_close_real(
        nd_inv.as_slice::<f64>().unwrap(),
        &expected_nd_inv,
        1e-13,
        "r2rn Inverse vs None/(L0*L1)",
    );
    assert_ne!(
        nd_none.as_slice::<f64>().unwrap(),
        nd_swapped.as_slice::<f64>().unwrap()
    );

    // 4. DHT and DHTN: None vs Inverse on the same shape must NOT alias.
    let mut dht_none = Tensor::from_vec_col_major([4, 6], vec![0.0_f64; 24]).unwrap();
    let mut dht_inv = Tensor::from_vec_col_major([4, 6], vec![0.0_f64; 24]).unwrap();
    executor
        .dhtn_into(
            &x,
            &DhtnOptions::default().norm(R2rNorm::None),
            &mut engine,
            Dest::overwrite(&mut dht_none),
        )
        .unwrap();
    executor
        .dhtn_into(
            &x,
            &DhtnOptions::default().norm(R2rNorm::Inverse),
            &mut engine,
            Dest::overwrite(&mut dht_inv),
        )
        .unwrap();
    let expected_dht_inv: Vec<f64> = dht_none
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .map(|&v| v / 24.0)
        .collect();
    assert_close_real(
        dht_inv.as_slice::<f64>().unwrap(),
        &expected_dht_inv,
        1e-13,
        "dhtn Inverse vs None/(n0*n1)",
    );

    // 5. Traced graph CSE (payload_hash/payload_eq) must NOT alias None and Inverse.
    let trace = TraceContext::new();
    let tx = trace
        .from_vec_col_major([4, 6], x.as_slice::<f64>().unwrap().to_vec())
        .unwrap();
    let t_none = tx.r2r_with(&opts_none).unwrap();
    let t_inv = tx.r2r_with(&opts_inv).unwrap();
    let t_dht_none = tx.dht_with(&DhtOptions::default().axis(1)).unwrap();
    let t_dht_inv = tx
        .dht_with(&DhtOptions::default().axis(1).norm(R2rNorm::Inverse))
        .unwrap();
    let program = GraphCompiler::new()
        .compile(&[&t_none, &t_inv, &t_dht_none, &t_dht_inv], &[])
        .unwrap();
    let runtime = support::cpu_runtime_with_fft(&engine).unwrap();
    let outs = support::run_on_engine(&runtime, &mut engine, &program, &[]).unwrap();
    assert_close_real(
        outs[0].as_slice::<f64>().unwrap(),
        out_none.as_slice::<f64>().unwrap(),
        1e-13,
        "traced DctI None",
    );
    assert_close_real(
        outs[1].as_slice::<f64>().unwrap(),
        out_inv.as_slice::<f64>().unwrap(),
        1e-13,
        "traced DctI Inverse",
    );
    let expected_dht1_inv: Vec<f64> = outs[2]
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .map(|&v| v / 6.0)
        .collect();
    assert_close_real(
        outs[3].as_slice::<f64>().unwrap(),
        &expected_dht1_inv,
        1e-13,
        "traced DHT Inverse vs None/n",
    );
    let _ = TensorRead::from_tensor(&x);
}

/// Bitwise equality of two tensors of the same dtype and shape.
fn assert_same_tensor(actual: &Tensor, expected: &Tensor, ctx: &str) {
    assert_eq!(actual.dtype(), expected.dtype(), "{ctx}");
    assert_eq!(actual.shape(), expected.shape(), "{ctx}");
    match expected.dtype() {
        DType::F64 => assert_eq!(
            actual.as_slice::<f64>().unwrap(),
            expected.as_slice::<f64>().unwrap(),
            "{ctx}"
        ),
        DType::F32 => assert_eq!(
            actual.as_slice::<f32>().unwrap(),
            expected.as_slice::<f32>().unwrap(),
            "{ctx}"
        ),
        DType::C64 => assert_eq!(
            actual.as_slice::<Complex64>().unwrap(),
            expected.as_slice::<Complex64>().unwrap(),
            "{ctx}"
        ),
        DType::C32 => assert_eq!(
            actual.as_slice::<Complex32>().unwrap(),
            expected.as_slice::<Complex32>().unwrap(),
            "{ctx}"
        ),
        other => panic!("{ctx}: unexpected dtype {other:?}"),
    }
}

/// The borrowed-view route and both `_into` routes (owned and borrowed input)
/// of every R2R/DHT dtype return the owned allocating result bit for bit.
#[test]
fn r2r_and_dht_borrowed_and_into_routes_match_owned_for_every_dtype() {
    let mut engine = CpuEngine::serial();
    let mut executor = FftExecutor::default();
    let shape = [3usize, 4];
    let real_f64 = real_samples(12);
    let real_f32: Vec<f32> = real_f64.iter().map(|&v| v as f32).collect();
    let cx_c64 = complex_samples(12);
    let cx_c32: Vec<Complex32> = cx_c64
        .iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect();
    let inputs = [
        (
            Tensor::from_vec_col_major(shape, real_f64.clone()).unwrap(),
            TensorView::f64(&shape, &real_f64).unwrap(),
        ),
        (
            Tensor::from_vec_col_major(shape, real_f32.clone()).unwrap(),
            TensorView::f32(&shape, &real_f32).unwrap(),
        ),
        (
            Tensor::from_vec_col_major(shape, cx_c64.clone()).unwrap(),
            TensorView::c64(&shape, &cx_c64).unwrap(),
        ),
        (
            Tensor::from_vec_col_major(shape, cx_c32.clone()).unwrap(),
            TensorView::c32(&shape, &cx_c32).unwrap(),
        ),
    ];
    let r2r_opts = R2rOptions::default()
        .kind(R2rKind::DstIII)
        .axis(1)
        .norm(R2rNorm::Inverse);
    let dht_opts = DhtOptions::default().axis(0);
    for (owned, view) in inputs {
        let ctx = format!("{:?}", owned.dtype());
        let borrowed = TensorRead::View(view);

        let expected = owned.r2r_with(&r2r_opts, &mut engine).unwrap();
        let from_view = borrowed.r2r_with(&r2r_opts, &mut engine).unwrap();
        assert_same_tensor(&from_view, &expected, &format!("{ctx} r2r view"));
        for (input, route) in [
            (TensorRead::from_tensor(&owned), "owned"),
            (borrowed.clone(), "view"),
        ] {
            let mut dst = Tensor::full(owned.dtype(), shape, -99.0).unwrap();
            executor
                .r2r_into(&input, &r2r_opts, &mut engine, Dest::overwrite(&mut dst))
                .unwrap();
            assert_same_tensor(&dst, &expected, &format!("{ctx} r2r_into {route}"));
        }

        let expected = owned.dht_with(&dht_opts, &mut engine).unwrap();
        let from_view = borrowed.dht_with(&dht_opts, &mut engine).unwrap();
        assert_same_tensor(&from_view, &expected, &format!("{ctx} dht view"));
        let mut dst = Tensor::full(owned.dtype(), shape, -99.0).unwrap();
        executor
            .dht_into(&borrowed, &dht_opts, &mut engine, Dest::overwrite(&mut dst))
            .unwrap();
        assert_same_tensor(&dst, &expected, &format!("{ctx} dht_into view"));
    }
}

/// A transform with at least `32 * 1024` output elements splits its lanes over
/// a threaded engine's jobs; real and complex inputs match the serial result.
#[test]
fn r2r_and_dht_lane_jobs_on_a_threaded_engine_match_serial() {
    let mut serial = CpuEngine::serial();
    let mut threaded = CpuEngine::new(tenferro_cpu::Pool::builder().threads(4).build().unwrap());
    let shape = [8usize, 4096];
    let count = shape.iter().product();
    let real = Tensor::from_vec_col_major(shape, real_samples(count)).unwrap();
    let complex = Tensor::from_vec_col_major(shape, complex_samples(count)).unwrap();
    let r2r_opts = R2rOptions::default()
        .kind(R2rKind::DctII)
        .axis(0)
        .norm(R2rNorm::Inverse);
    let dht_opts = DhtOptions::default().axis(0);
    for input in [&real, &complex] {
        let ctx = format!("{:?}", input.dtype());
        assert_same_tensor(
            &input.r2r_with(&r2r_opts, &mut threaded).unwrap(),
            &input.r2r_with(&r2r_opts, &mut serial).unwrap(),
            &format!("{ctx} r2r"),
        );
        assert_same_tensor(
            &input.dht_with(&dht_opts, &mut threaded).unwrap(),
            &input.dht_with(&dht_opts, &mut serial).unwrap(),
            &format!("{ctx} dht"),
        );
    }
}

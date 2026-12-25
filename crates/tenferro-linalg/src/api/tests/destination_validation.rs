//! Destination validation of the eight linalg `_into` entries (#3363): `svd`, `svdvals`, `qr`,
//! `solve`, `triangular_solve`, `cholesky`, `eigh` and `eigvalsh`.
//!
//! Every entry must reject an unsupported mode, a wrong shape, dtype or placement, a read-only
//! destination and a detectable storage overlap before it writes any destination field.

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    AllocationDomainId, AllocationId, BackendStorage, DType, Dest, Engine, Error, ErrorKind,
    MemoryKind, Placement, StorageBuffer, Tensor, TensorWrite, TypedTensor,
};

use super::support::*;
use crate::{
    CholeskyOptions, Eigh, EighOptions, EigvalshOptions, LinalgOps, MatOp, Qr, QrOptions, Svd,
    SvdOptions, SvdvalsOptions, TriangularSolveOptions, Uplo,
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Svd,
    Svdvals,
    Qr,
    Solve,
    TriangularSolve,
    Cholesky,
    Eigh,
    Eigvalsh,
}

const OPS: [Op; 8] = [
    Op::Svd,
    Op::Svdvals,
    Op::Qr,
    Op::Solve,
    Op::TriangularSolve,
    Op::Cholesky,
    Op::Eigh,
    Op::Eigvalsh,
];

#[derive(Clone, Copy, Debug)]
enum Mode {
    Overwrite,
    Accumulate,
    Scaled,
}

fn dest(target: &mut Tensor, mode: Mode) -> Dest<TensorWrite<'_>> {
    match mode {
        Mode::Overwrite => Dest::overwrite(target),
        Mode::Accumulate => Dest::accumulate(target),
        Mode::Scaled => Dest::scaled(target, 2.0, 0.0),
    }
}

impl Op {
    fn operands(self) -> TestResult<(Tensor, Option<Tensor>)> {
        Ok(match self {
            Op::Svd | Op::Svdvals | Op::Qr => (tensor::<f64>(tall::<f64>())?, None),
            Op::Solve | Op::TriangularSolve => (
                tensor::<f64>(sq::<f64>())?,
                Some(tensor::<f64>(rhs::<f64>())?),
            ),
            Op::Cholesky | Op::Eigh | Op::Eigvalsh => (tensor::<f64>(sq::<f64>())?, None),
        })
    }

    fn output_shapes(self) -> Vec<Vec<usize>> {
        match self {
            Op::Svd => vec![vec![3, 2], vec![2], vec![2, 2]],
            Op::Svdvals => vec![vec![2]],
            Op::Qr => vec![vec![3, 2], vec![2, 2]],
            Op::Solve | Op::TriangularSolve => vec![vec![2, 1]],
            Op::Cholesky => vec![vec![2, 2]],
            Op::Eigh => vec![vec![2], vec![2, 2]],
            Op::Eigvalsh => vec![vec![2]],
        }
    }

    fn sentinel_outputs(self) -> TestResult<Vec<Tensor>> {
        self.output_shapes()
            .into_iter()
            .map(|shape| filled(&shape, 7.5))
            .collect()
    }

    fn into(
        self,
        a: &Tensor,
        b: Option<&Tensor>,
        e: &mut dyn Engine,
        outs: &mut [Tensor],
        mode: Mode,
    ) -> tenferro_tensor::Result<()> {
        match (self, outs) {
            (Op::Svd, [u, s, vh]) => a.svd_into(
                &SvdOptions::default(),
                e,
                Svd {
                    u: dest(u, mode),
                    s: dest(s, mode),
                    vh: dest(vh, mode),
                },
            ),
            (Op::Svdvals, [out]) => a.svdvals_into(&SvdvalsOptions::default(), e, dest(out, mode)),
            (Op::Qr, [q, r]) => a.qr_into(
                &QrOptions::default(),
                e,
                Qr {
                    q: dest(q, mode),
                    r: dest(r, mode),
                },
            ),
            (Op::Solve, [out]) => a.solve_into(b.expect("solve rhs"), e, dest(out, mode)),
            (Op::TriangularSolve, [out]) => a.triangular_solve_into(
                b.expect("triangular solve rhs"),
                &TriangularSolveOptions::default(),
                e,
                dest(out, mode),
            ),
            (Op::Cholesky, [out]) => {
                a.cholesky_into(&CholeskyOptions::default(), e, dest(out, mode))
            }
            (Op::Eigh, [values, vectors]) => a.eigh_into(
                &EighOptions::default(),
                e,
                Eigh {
                    values: dest(values, mode),
                    vectors: dest(vectors, mode),
                },
            ),
            (Op::Eigvalsh, [out]) => {
                a.eigvalsh_into(&EigvalshOptions::default(), e, dest(out, mode))
            }
            _ => panic!("destination arity does not match the operation"),
        }
    }
}

fn filled(shape: &[usize], value: f64) -> TestResult<Tensor> {
    let len: usize = shape.iter().product();
    Ok(Tensor::from_vec_col_major(
        shape.to_vec(),
        vec![value; len],
    )?)
}

fn wrong_shape(shape: &[usize]) -> Vec<usize> {
    match shape {
        [n] => vec![n + 1],
        [rows, cols] => vec![*rows, cols + 1],
        _ => unreachable!("test destinations are rank one or two"),
    }
}

fn snapshot(outs: &[Tensor], skip: Option<usize>) -> TestResult<Vec<(usize, Vec<u64>)>> {
    let mut out = Vec::new();
    for (index, tensor) in outs.iter().enumerate() {
        if Some(index) != skip {
            out.push((index, tensor_bits(tensor)?));
        }
    }
    Ok(out)
}

fn assert_unchanged(outs: &[Tensor], before: &[(usize, Vec<u64>)]) -> TestResult<()> {
    for (index, bits) in before {
        assert_eq!(
            tensor_bits(&outs[*index])?,
            *bits,
            "destination {index} changed"
        );
    }
    Ok(())
}

// ------------------------------------------------------------------ faults

#[test]
fn every_entry_refuses_shape_dtype_and_mode_faults_before_any_write() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    for op in OPS {
        let (a, b) = op.operands()?;
        let shapes = op.output_shapes();
        for field in 0..shapes.len() {
            for fault in ["shape", "dtype", "accumulate", "scaled"] {
                let mut outs = op.sentinel_outputs()?;
                let mode = match fault {
                    "shape" => {
                        outs[field] = filled(&wrong_shape(&shapes[field]), 7.5)?;
                        Mode::Overwrite
                    }
                    "dtype" => {
                        let len: usize = shapes[field].iter().product();
                        outs[field] =
                            Tensor::from_vec_col_major(shapes[field].clone(), vec![7.0_f32; len])?;
                        Mode::Overwrite
                    }
                    "accumulate" => Mode::Accumulate,
                    "scaled" => Mode::Scaled,
                    _ => unreachable!(),
                };
                let before = snapshot(&outs, None)?;
                let err = op
                    .into(&a, b.as_ref(), &mut e, &mut outs, mode)
                    .expect_err("invalid destination");
                let kind = err.kind();
                if matches!(mode, Mode::Overwrite) {
                    assert!(
                        matches!(kind, ErrorKind::Validation(_)),
                        "{op:?} field {field} fault {fault}: {err}"
                    );
                } else {
                    assert_eq!(
                        kind,
                        ErrorKind::Unsupported,
                        "{op:?} field {field} fault {fault}: {err}"
                    );
                }
                assert_unchanged(&outs, &before)?;
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------ storage fixtures

#[derive(Debug)]
struct TestStorage {
    domain: AllocationDomainId,
    allocation: AllocationId,
    len: usize,
    read_only: bool,
}

impl TestStorage {
    fn new(len: usize, read_only: bool) -> Self {
        Self {
            domain: AllocationDomainId::fresh(),
            allocation: AllocationId::from_backend_id(1),
            len,
            read_only,
        }
    }

    fn sharing(&self, len: usize) -> Self {
        Self {
            domain: self.domain.clone(),
            allocation: self.allocation.clone(),
            len,
            read_only: false,
        }
    }
}

impl BackendStorage<f64> for TestStorage {
    fn backend_family(&self) -> &'static str {
        "test-linalg-destination"
    }
    fn len(&self) -> usize {
        self.len
    }
    fn allocation_domain(&self) -> Option<AllocationDomainId> {
        Some(self.domain.clone())
    }
    fn allocation_id(&self) -> Option<AllocationId> {
        Some(self.allocation.clone())
    }
    fn is_read_only(&self) -> bool {
        self.read_only
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl BackendStorage<Complex64> for TestStorage {
    fn backend_family(&self) -> &'static str {
        "test-linalg-destination"
    }
    fn len(&self) -> usize {
        self.len
    }
    fn allocation_domain(&self) -> Option<AllocationDomainId> {
        Some(self.domain.clone())
    }
    fn allocation_id(&self) -> Option<AllocationId> {
        Some(self.allocation.clone())
    }
    fn is_read_only(&self) -> bool {
        self.read_only
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn device_placement() -> Placement {
    Placement {
        memory_kind: MemoryKind::Device,
        device: None,
        cpu_affinity: None,
    }
}

fn backend_f64(shape: &[usize], storage: TestStorage, placement: Placement) -> TestResult<Tensor> {
    let tensor = TypedTensor::<f64>::from_buffer_col_major(
        shape.to_vec(),
        StorageBuffer::Backend(Box::new(storage)),
        placement,
    )?;
    Ok(Tensor::from_typed(tensor))
}

fn backend_c64(shape: &[usize], storage: TestStorage, placement: Placement) -> TestResult<Tensor> {
    let tensor = TypedTensor::<Complex64>::from_buffer_col_major(
        shape.to_vec(),
        StorageBuffer::Backend(Box::new(storage)),
        placement,
    )?;
    Ok(Tensor::from_typed(tensor))
}

// --------------------------------------------------- read-only / foreign

#[test]
fn read_only_and_foreign_destinations_are_refused_before_any_write() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    for op in OPS {
        let (a, b) = op.operands()?;
        let shapes = op.output_shapes();
        for field in 0..shapes.len() {
            for read_only in [true, false] {
                let mut outs = op.sentinel_outputs()?;
                let len: usize = shapes[field].iter().product();
                let placement = if read_only {
                    // Host placement metadata isolates the writability check from placement.
                    Placement::default()
                } else {
                    device_placement()
                };
                outs[field] =
                    backend_f64(&shapes[field], TestStorage::new(len, read_only), placement)?;
                let before = snapshot(&outs, Some(field))?;
                let err = op
                    .into(&a, b.as_ref(), &mut e, &mut outs, Mode::Overwrite)
                    .expect_err("unwritable destination");
                if read_only {
                    assert!(
                        matches!(&err, Error::ReadOnlyStorage { .. }),
                        "{op:?} field {field}: {err}"
                    );
                } else {
                    assert!(
                        matches!(
                            err.kind(),
                            ErrorKind::Validation(_) | ErrorKind::RuntimeState
                        ),
                        "{op:?} field {field}: {err}"
                    );
                }
                assert_unchanged(&outs, &before)?;
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------- overlap

#[test]
fn overlapping_input_and_destination_are_refused_before_any_write() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    for op in OPS {
        let (a, b) = op.operands()?;
        let shapes = op.output_shapes();
        let placement = device_placement();
        let a_len: usize = a.shape().iter().product();
        let input_storage = TestStorage::new(a_len, false);
        let shared_a = backend_f64(a.shape(), input_storage.sharing(a_len), placement.clone())?;
        let shared_b = match &b {
            Some(rhs) => {
                let len: usize = rhs.shape().iter().product();
                Some(backend_f64(
                    rhs.shape(),
                    TestStorage::new(len, false),
                    placement.clone(),
                )?)
            }
            None => None,
        };
        for field in 0..shapes.len() {
            let mut outs = op.sentinel_outputs()?;
            let len: usize = shapes[field].iter().product();
            outs[field] = backend_f64(
                &shapes[field],
                input_storage.sharing(len),
                placement.clone(),
            )?;
            let before = snapshot(&outs, Some(field))?;
            let err = op
                .into(
                    &shared_a,
                    shared_b.as_ref(),
                    &mut e,
                    &mut outs,
                    Mode::Overwrite,
                )
                .expect_err("overlapping destination");
            assert!(
                matches!(err.kind(), ErrorKind::Validation(_)),
                "{op:?} field {field}: {err}"
            );
            assert!(
                err.to_string().contains("overlap"),
                "{op:?} field {field}: {err}"
            );
            assert_unchanged(&outs, &before)?;
        }
    }
    Ok(())
}

// ------------------------------------------- option-dependent copy paths

#[test]
fn option_dependent_copy_paths_validate_their_destination() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let placement = device_placement();
    let a = tensor::<f64>(sq::<f64>())?;
    let len = a.shape().iter().product();
    let storage = TestStorage::new(len, false);
    let shared_a = backend_f64(a.shape(), storage.sharing(len), placement.clone())?;

    // Upper Cholesky computes the lower factor first and then copies its conjugate transpose.
    let mut out = backend_f64(a.shape(), storage.sharing(len), placement.clone())?;
    let err = shared_a
        .cholesky_into(
            &CholeskyOptions::default().uplo(Uplo::Upper),
            &mut e,
            Dest::overwrite(&mut out),
        )
        .expect_err("overlapping upper Cholesky destination");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(err.to_string().contains("overlap"), "{err}");

    // A complex adjoint triangular solve conjugates the operand first and then copies.
    let ca = tensor::<Complex64>(sq::<Complex64>())?;
    let cb = tensor::<Complex64>(rhs::<Complex64>())?;
    let ca_len: usize = ca.shape().iter().product();
    let cstorage = TestStorage::new(ca_len, false);
    let shared_ca = backend_c64(ca.shape(), cstorage.sharing(ca_len), placement.clone())?;
    let mut cout = backend_c64(cb.shape(), cstorage.sharing(2), placement.clone())?;
    let err = shared_ca
        .triangular_solve_into(
            &cb,
            &TriangularSolveOptions::default().op(MatOp::Adjoint),
            &mut e,
            Dest::overwrite(&mut cout),
        )
        .expect_err("overlapping adjoint triangular solve destination");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(err.to_string().contains("overlap"), "{err}");

    // A host sentinel on the option-dependent path keeps its value on a shape fault.
    let mut sentinel = filled(&[2, 3], 7.5)?;
    let before = tensor_bits(&sentinel)?;
    let err = a
        .cholesky_into(
            &CholeskyOptions::default().uplo(Uplo::Upper),
            &mut e,
            Dest::overwrite(&mut sentinel),
        )
        .expect_err("wrong-shape upper Cholesky destination");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert_eq!(tensor_bits(&sentinel)?, before);

    let mut sentinel = Tensor::from_vec_col_major(vec![2, 2], vec![Complex64::new(7.5, 0.0); 4])?;
    let before = tensor_bits(&sentinel)?;
    let err = ca
        .triangular_solve_into(
            &cb,
            &TriangularSolveOptions::default().op(MatOp::Adjoint),
            &mut e,
            Dest::overwrite(&mut sentinel),
        )
        .expect_err("wrong-shape adjoint triangular solve destination");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert_eq!(tensor_bits(&sentinel)?, before);
    Ok(())
}

// ------------------------------------- complex real-valued output fields

#[test]
fn complex_decompositions_validate_real_destination_fields() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let a = tensor::<Complex64>(tall::<Complex64>())?;
    let nan_c = Complex64::new(f64::NAN, f64::NAN);
    let c_sentinel = |shape: &[usize]| -> TestResult<Tensor> {
        let len: usize = shape.iter().product();
        Ok(Tensor::from_vec_col_major(
            shape.to_vec(),
            vec![nan_c; len],
        )?)
    };

    // SVD: `s` is real even when `a` is complex. Each fault on `s` leaves `u` and `vh` alone.
    let faults: Vec<(&str, Tensor)> = vec![
        ("shape", filled(&[3], f64::NAN)?),
        (
            "dtype",
            Tensor::from_vec_col_major(vec![2], vec![nan_c; 2])?,
        ),
        (
            "placement",
            backend_f64(&[2], TestStorage::new(2, false), device_placement())?,
        ),
        (
            "read-only",
            backend_f64(&[2], TestStorage::new(2, true), Placement::default())?,
        ),
    ];
    for (label, s) in faults {
        let mut u = c_sentinel(&[3, 2])?;
        let mut s = s;
        let mut vh = c_sentinel(&[2, 2])?;
        let before_u = tensor_bits(&u)?;
        let before_vh = tensor_bits(&vh)?;
        let err = a
            .svd_into(
                &SvdOptions::default(),
                &mut e,
                Svd {
                    u: Dest::overwrite(&mut u),
                    s: Dest::overwrite(&mut s),
                    vh: Dest::overwrite(&mut vh),
                },
            )
            .expect_err(label);
        assert!(
            matches!(
                err.kind(),
                ErrorKind::Validation(_) | ErrorKind::RuntimeState
            ),
            "svd s {label}: {err}"
        );
        assert_eq!(tensor_bits(&u)?, before_u, "svd s {label}: u changed");
        assert_eq!(tensor_bits(&vh)?, before_vh, "svd s {label}: vh changed");
    }

    // eigh: `values` is real even when `a` is complex.
    let h = tensor::<Complex64>(sq::<Complex64>())?;
    let faults: Vec<(&str, Tensor)> = vec![
        ("shape", filled(&[3], f64::NAN)?),
        (
            "dtype",
            Tensor::from_vec_col_major(vec![2], vec![nan_c; 2])?,
        ),
        (
            "placement",
            backend_f64(&[2], TestStorage::new(2, false), device_placement())?,
        ),
        (
            "read-only",
            backend_f64(&[2], TestStorage::new(2, true), Placement::default())?,
        ),
    ];
    for (label, values) in faults {
        let mut values = values;
        let mut vectors = c_sentinel(&[2, 2])?;
        let before_vectors = tensor_bits(&vectors)?;
        let err = h
            .eigh_into(
                &EighOptions::default(),
                &mut e,
                Eigh {
                    values: Dest::overwrite(&mut values),
                    vectors: Dest::overwrite(&mut vectors),
                },
            )
            .expect_err(label);
        assert!(
            matches!(
                err.kind(),
                ErrorKind::Validation(_) | ErrorKind::RuntimeState
            ),
            "eigh values {label}: {err}"
        );
        assert_eq!(
            tensor_bits(&vectors)?,
            before_vectors,
            "eigh values {label}: vectors changed"
        );
    }
    Ok(())
}

// ------------------------------------------- numerical failure examples

#[test]
fn singular_and_indefinite_inputs_report_numerical_failures() -> TestResult<()> {
    let mut e = CpuEngine::serial();

    // Non-positive-definite matrix for cholesky_into.
    let indefinite = tensor::<f64>((vec![2, 2], vec![1.0, 2.0, 2.0, 1.0]))?;
    let mut out = filled(&[2, 2], f64::NAN)?;
    let err = indefinite
        .cholesky_into(
            &CholeskyOptions::default(),
            &mut e,
            Dest::overwrite(&mut out),
        )
        .expect_err("indefinite cholesky");
    assert_eq!(err.kind(), ErrorKind::NumericalFailure, "{err}");

    // Singular matrix for solve_into.
    let singular = tensor::<f64>((vec![2, 2], vec![1.0, 2.0, 2.0, 4.0]))?;
    let rhs = tensor::<f64>(rhs::<f64>())?;
    let mut out = filled(&[2, 1], 7.5)?;
    let err = singular
        .solve_into(&rhs, &mut e, Dest::overwrite(&mut out))
        .expect_err("singular solve");
    assert_eq!(err.kind(), ErrorKind::NumericalFailure, "{err}");

    // The real-valued destination field of a complex SVD keeps its dtype check.
    let complex = tensor::<Complex64>(tall::<Complex64>())?;
    let mut u =
        Tensor::from_vec_col_major(vec![3, 2], vec![Complex64::new(f64::NAN, f64::NAN); 6])?;
    let mut s = Tensor::from_vec_col_major(vec![2], vec![Complex64::new(0.0, 0.0); 2])?;
    let mut vh =
        Tensor::from_vec_col_major(vec![2, 2], vec![Complex64::new(f64::NAN, f64::NAN); 4])?;
    let err = complex
        .svd_into(
            &SvdOptions::default(),
            &mut e,
            Svd {
                u: Dest::overwrite(&mut u),
                s: Dest::overwrite(&mut s),
                vh: Dest::overwrite(&mut vh),
            },
        )
        .expect_err("complex s destination");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert_eq!(s.dtype(), DType::C64);
    Ok(())
}

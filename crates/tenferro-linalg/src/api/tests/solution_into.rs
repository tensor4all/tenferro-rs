//! The `_into` (overwrite) entries of `full_piv_lu_solve`, `lstsq`, `inv` and `pinv` (#3364).
//!
//! Every case runs through [`Op`], so each destination property is checked for all four
//! operations against the allocating entry of the same operation.

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    AsView, BackendStorage, BackendStorageHandle, DType, Dest, Engine, Error, ErrorKind,
    MemoryKind, Placement, StorageBuffer, StridedSliceSpec, Tensor, TensorRead, TensorWrite,
    TypedTensor, TypedTensorView, TypedTensorViewMut,
};

use super::support::*;
use crate::{LinalgOps, PinvOptions};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    FullPivLuSolve,
    Lstsq,
    Inv,
    Pinv(Option<f64>),
}

const OPS: [Op; 5] = [
    Op::FullPivLuSolve,
    Op::Lstsq,
    Op::Inv,
    Op::Pinv(None),
    // Drops the smaller singular value of `sq` and of `tall`.
    Op::Pinv(Some(0.9)),
];

fn options(rtol: Option<f64>) -> PinvOptions {
    PinvOptions::default().rtol(rtol)
}

impl Op {
    fn allocating(
        self,
        a: &TensorRead<'_>,
        b: &TensorRead<'_>,
        e: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        match self {
            Op::FullPivLuSolve => a.full_piv_lu_solve(b, e),
            Op::Lstsq => a.lstsq(b, e),
            Op::Inv => a.inv(e),
            Op::Pinv(rtol) => a.pinv_with(&options(rtol), e),
        }
    }

    fn into(
        self,
        a: &TensorRead<'_>,
        b: &TensorRead<'_>,
        e: &mut dyn Engine,
        dest: Dest<TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        match self {
            Op::FullPivLuSolve => a.full_piv_lu_solve_into(b, e, dest),
            Op::Lstsq => a.lstsq_into(b, e, dest),
            Op::Inv => a.inv_into(e, dest),
            Op::Pinv(rtol) => a.pinv_into(&options(rtol), e, dest),
        }
    }

    /// The operands of the sample problem: a tall matrix where the operation takes one.
    fn operands<T: Sample>(self) -> TestResult<(Tensor, Tensor)> {
        Ok(match self {
            Op::FullPivLuSolve | Op::Inv => (tensor(sq::<T>())?, tensor(rhs::<T>())?),
            Op::Lstsq | Op::Pinv(_) => (tensor(tall::<T>())?, tensor(rhs_tall::<T>())?),
        })
    }
}

fn filled<T: Sample>(shape: &[usize], value: f64) -> TestResult<Tensor> {
    let len = shape.iter().product();
    tensor((shape.to_vec(), vec![T::mk(value, value); len]))
}

fn overwrite_matches_the_allocating_entry<T: Sample>() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    for op in OPS {
        let (a, b) = op.operands::<T>()?;
        let (a_bits, b_bits) = (tensor_bits(&a)?, tensor_bits(&b)?);
        let want = op.allocating(&a.as_read(), &b.as_read(), &mut e)?;
        for poison in [f64::NAN, f64::INFINITY] {
            let mut out = filled::<T>(want.shape(), poison)?;
            op.into(
                &a.as_read(),
                &b.as_read(),
                &mut e,
                Dest::overwrite(&mut out),
            )?;
            assert_eq!(tensor_bits(&out)?, tensor_bits(&want)?, "{op:?}");
        }
        assert_eq!(tensor_bits(&a)?, a_bits, "{op:?} modified `a`");
        assert_eq!(tensor_bits(&b)?, b_bits, "{op:?} modified `b`");
    }
    Ok(())
}

#[test]
fn overwrite_matches_the_allocating_entry_and_never_reads_the_destination() -> TestResult<()> {
    overwrite_matches_the_allocating_entry::<f64>()?;
    overwrite_matches_the_allocating_entry::<Complex64>()
}

#[test]
fn typed_receivers_write_typed_destinations() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let a = typed::<Complex64>(sq())?;
    let b = typed::<Complex64>(rhs())?;
    let nan = Complex64::new(f64::NAN, f64::NAN);
    let poison = |shape: Vec<usize>| {
        let len = shape.iter().product();
        TypedTensor::from_vec_col_major(shape, vec![nan; len])
    };

    let mut x = poison(vec![2, 1])?;
    a.full_piv_lu_solve_into(&b, &mut e, Dest::overwrite(&mut x))?;
    let want = a.full_piv_lu_solve(&b, &mut e)?;
    assert_eq!(x.host_data()?, want.host_data()?);

    let mut x = poison(vec![2, 1])?;
    a.lstsq_into(&b, &mut e, Dest::overwrite(&mut x))?;
    assert_eq!(x.host_data()?, a.lstsq(&b, &mut e)?.host_data()?);

    let mut x = poison(vec![2, 2])?;
    a.inv_into(&mut e, Dest::overwrite(&mut x))?;
    assert_eq!(x.host_data()?, a.inv(&mut e)?.host_data()?);

    let mut x = poison(vec![2, 2])?;
    a.pinv_into(&PinvOptions::default(), &mut e, Dest::overwrite(&mut x))?;
    assert_eq!(x.host_data()?, a.pinv(&mut e)?.host_data()?);
    Ok(())
}

/// Every supported dtype reaches its direct arm: a diagonal system with exact results.
macro_rules! diagonal_system {
    ($name:ident, $t:ty, $mk:expr) => {
        #[test]
        fn $name() -> TestResult<()> {
            let mut e = CpuEngine::serial();
            let mk: fn(f32) -> $t = $mk;
            let make = |shape: Vec<usize>, data: &[f32]| {
                TypedTensor::<$t>::from_vec_col_major(shape, data.iter().map(|&x| mk(x)).collect())
            };
            let a = make(vec![2, 2], &[2.0, 0.0, 0.0, 4.0])?;
            let b = make(vec![2, 1], &[6.0, 2.0])?;
            let close = |got: &TypedTensor<$t>, want: &[f32]| -> TestResult<()> {
                for (g, w) in got.host_data()?.iter().zip(want) {
                    assert!((*g - mk(*w)).norm_sqr() < 1e-10, "{g} != {w}");
                }
                Ok(())
            };
            let mut x = make(vec![2, 1], &[f32::NAN; 2])?;
            a.full_piv_lu_solve_into(&b, &mut e, Dest::overwrite(&mut x))?;
            close(&x, &[3.0, 0.5])?;
            let mut x = make(vec![2, 1], &[f32::NAN; 2])?;
            a.lstsq_into(&b, &mut e, Dest::overwrite(&mut x))?;
            close(&x, &[3.0, 0.5])?;
            let mut x = make(vec![2, 2], &[f32::NAN; 4])?;
            a.inv_into(&mut e, Dest::overwrite(&mut x))?;
            close(&x, &[0.5, 0.0, 0.0, 0.25])?;
            let mut x = make(vec![2, 2], &[f32::NAN; 4])?;
            a.pinv_into(&PinvOptions::default(), &mut e, Dest::overwrite(&mut x))?;
            close(&x, &[0.5, 0.0, 0.0, 0.25])?;
            Ok(())
        }
    };
}

/// `|x|^2`, spelled alike for the real and the complex scalars of [`diagonal_system`].
trait NormSqr {
    fn norm_sqr(self) -> f64;
}
impl NormSqr for f32 {
    fn norm_sqr(self) -> f64 {
        f64::from(self * self)
    }
}

diagonal_system!(f32_diagonal_system, f32, |x| x);
diagonal_system!(c32_diagonal_system, Complex32, |x| Complex32::new(x, 0.0));

/// A strided destination and strided, reversed operands: the logical result is the compact one
/// and no byte outside the destination's elements changes.
fn strided_operands_and_destination<T: Sample>() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let guard = T::mk(7.5, -7.5);
    for op in OPS {
        let (a, b) = op.operands::<T>()?;
        let want = op.allocating(&a.as_read(), &b.as_read(), &mut e)?;
        let (rows, cols) = (want.shape()[0], want.shape()[1]);

        // Operands stored with a gap between consecutive elements.
        let spread = |t: &Tensor| -> TestResult<Vec<T>> {
            Ok(t.as_slice::<T>()?
                .iter()
                .flat_map(|&x| [x, guard])
                .collect())
        };
        let (a_data, b_data) = (spread(&a)?, spread(&b)?);
        let a_strides = [2, 2 * a.shape()[0] as isize];
        let b_strides = [2, 2 * b.shape()[0] as isize];
        let a_view = TypedTensorView::from_slice(a.shape(), a_strides, 0, &a_data)?;
        let b_view = TypedTensorView::from_slice(b.shape(), b_strides, 0, &b_data)?;
        let (a_view, b_view) = (
            TensorRead::from_view(T::tensor_view(a_view)),
            TensorRead::from_view(T::tensor_view(b_view)),
        );

        // (strides, offset): a leading dimension only, then a row stride as well.
        for (row, col, offset) in [(1, rows + 2, 3), (2, 2 * rows + 1, 1)] {
            let len = offset + row * rows + col * cols + 2;
            let mut data = vec![guard; len];
            let view = TypedTensorViewMut::from_slice(
                [rows, cols],
                [row as isize, col as isize],
                offset as isize,
                &mut data,
            )?;
            let out = TensorWrite::from_view(T::tensor_view_mut(view));
            op.into(&a_view, &b_view, &mut e, Dest::overwrite(out))?;

            let mut expected = vec![guard; len];
            for (k, &x) in want.as_slice::<T>()?.iter().enumerate() {
                expected[offset + row * (k % rows) + col * (k / rows)] = x;
            }
            assert_eq!(
                tensor_bits(&tensor((vec![len], data))?)?,
                tensor_bits(&tensor((vec![len], expected))?)?,
                "{op:?} strides ({row}, {col})"
            );
        }
    }
    Ok(())
}

#[test]
fn strided_destinations_keep_their_guard_elements() -> TestResult<()> {
    strided_operands_and_destination::<f64>()?;
    strided_operands_and_destination::<Complex64>()
}

#[test]
fn a_negative_stride_operand_matches_the_allocating_entry() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let a = typed::<f64>(sq())?;
    let b = typed::<f64>(rhs())?;
    let reversed = a
        .as_view()
        .slice_view(&[StridedSliceSpec::reverse(), StridedSliceSpec::reverse()])?;
    let read = TensorRead::from_view(<f64 as tenferro_tensor::TensorScalar>::tensor_view(
        reversed,
    ));
    let b = Tensor::from_typed(b);
    for op in OPS {
        let want = op.allocating(&read, &b.as_read(), &mut e)?;
        let mut out = filled::<f64>(want.shape(), f64::NAN)?;
        op.into(&read, &b.as_read(), &mut e, Dest::overwrite(&mut out))?;
        assert_eq!(tensor_bits(&out)?, tensor_bits(&want)?, "{op:?}");
    }
    Ok(())
}

#[test]
fn batched_vector_and_empty_operands_match_the_allocating_entries() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let make =
        |shape: &[usize], data: &[f64]| Tensor::from_vec_col_major(shape.to_vec(), data.to_vec());
    // Two 2 x 2 systems with different factors.
    let a = make(&[2, 2, 2], &[4.0, 2.0, 2.0, 3.0, 1.0, 5.0, -2.0, 0.5])?;
    let matrix_rhs = make(&[2, 1, 2], &[1.0, 2.0, 3.0, 4.0])?;
    let vector_rhs = make(&[2, 2], &[1.0, 2.0, 3.0, 4.0])?;
    let single = make(&[2, 2], &[4.0, 2.0, 2.0, 3.0])?;
    let single_rhs = make(&[2], &[1.0, 2.0])?;
    let empty = make(&[0, 0], &[])?;
    let empty_rhs = make(&[0, 1], &[])?;
    let mut cases: Vec<(Op, &Tensor, &Tensor)> =
        OPS.iter().map(|&op| (op, &a, &matrix_rhs)).collect();
    cases.push((Op::FullPivLuSolve, &a, &vector_rhs));
    cases.push((Op::FullPivLuSolve, &single, &single_rhs));
    cases.push((Op::FullPivLuSolve, &empty, &empty_rhs));
    cases.push((Op::Inv, &empty, &empty_rhs));
    for (op, a, b) in cases {
        let want = op.allocating(&a.as_read(), &b.as_read(), &mut e)?;
        let mut out = filled::<f64>(want.shape(), f64::NAN)?;
        op.into(
            &a.as_read(),
            &b.as_read(),
            &mut e,
            Dest::overwrite(&mut out),
        )?;
        assert_eq!(
            tensor_bits(&out)?,
            tensor_bits(&want)?,
            "{op:?} a {:?} b {:?}",
            a.shape(),
            b.shape()
        );
    }
    Ok(())
}

// ------------------------------------------------------------- numerical contracts

/// The column-major `m x k` product of `a` (`m x n`) and `b` (`n x k`), through the engine.
fn matmul(a: &Tensor, b: &Tensor, e: &mut CpuEngine) -> TestResult<Tensor> {
    use tenferro_tensor::{DotGeneralConfig, TensorDot};
    let config = DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };
    Ok(e.dot_general_read(a.as_read(), b.as_read(), &config)?)
}

fn adjoint(a: &Tensor, e: &mut CpuEngine) -> TestResult<Tensor> {
    Ok(crate::api::concrete::conjugate_transpose_tensor(a, e)?)
}

fn assert_close(got: &Tensor, want: &Tensor, what: &str) -> TestResult<()> {
    assert_eq!(got.shape(), want.shape(), "{what}");
    for (g, w) in got
        .as_slice::<Complex64>()?
        .iter()
        .zip(want.as_slice::<Complex64>()?)
    {
        assert!((g - w).norm() < 1e-12, "{what}: {g} != {w}");
    }
    Ok(())
}

#[test]
fn solutions_satisfy_their_defining_equations() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let square = tensor::<Complex64>(sq())?;
    let b = tensor::<Complex64>(rhs())?;
    let mut x = filled::<Complex64>(&[2, 1], f64::NAN)?;
    square.full_piv_lu_solve_into(&b, &mut e, Dest::overwrite(&mut x))?;
    assert_close(&matmul(&square, &x, &mut e)?, &b, "a x = b")?;

    let mut inverse = filled::<Complex64>(&[2, 2], f64::NAN)?;
    square.inv_into(&mut e, Dest::overwrite(&mut inverse))?;
    let eye = tensor::<Complex64>((
        vec![2, 2],
        [1.0, 0.0, 0.0, 1.0]
            .map(|x| Complex64::new(x, 0.0))
            .to_vec(),
    ))?;
    assert_close(&matmul(&square, &inverse, &mut e)?, &eye, "a inv(a) = 1")?;

    // Least squares: the normal equations `aᴴ a x = aᴴ b`.
    let tall_matrix = tensor::<Complex64>(tall())?;
    let b = tensor::<Complex64>(rhs_tall())?;
    let mut x = filled::<Complex64>(&[2, 1], f64::NAN)?;
    tall_matrix.lstsq_into(&b, &mut e, Dest::overwrite(&mut x))?;
    let ah = adjoint(&tall_matrix, &mut e)?;
    let fitted = matmul(&tall_matrix, &x, &mut e)?;
    assert_close(
        &matmul(&ah, &fitted, &mut e)?,
        &matmul(&ah, &b, &mut e)?,
        "aᴴ a x = aᴴ b",
    )?;

    // Moore-Penrose identities for a full-rank and a rank-one 3 x 2 matrix.
    let c = |re, im| Complex64::new(re, im);
    let rank_one = tensor::<Complex64>((
        vec![3, 2],
        vec![
            c(1.0, 1.0),
            c(2.0, 0.0),
            c(0.0, -1.0),
            c(2.0, 2.0),
            c(4.0, 0.0),
            c(0.0, -2.0),
        ],
    ))?;
    for (label, a) in [("full rank", &tall_matrix), ("rank one", &rank_one)] {
        let mut p = filled::<Complex64>(&[2, 3], f64::NAN)?;
        a.pinv_into(&PinvOptions::default(), &mut e, Dest::overwrite(&mut p))?;
        let ap = matmul(a, &p, &mut e)?;
        let pa = matmul(&p, a, &mut e)?;
        assert_close(&matmul(&ap, a, &mut e)?, a, &format!("{label}: a p a = a"))?;
        assert_close(
            &matmul(&pa, &p, &mut e)?,
            &p,
            &format!("{label}: p a p = p"),
        )?;
        assert_close(&adjoint(&ap, &mut e)?, &ap, &format!("{label}: (a p)ᴴ"))?;
        assert_close(&adjoint(&pa, &mut e)?, &pa, &format!("{label}: (p a)ᴴ"))?;
    }
    Ok(())
}

// ------------------------------------------------------------------------ refusals

/// Runs `op` into a sentinel-filled destination that must be refused, and checks the sentinel.
fn refused(
    op: Op,
    a: &Tensor,
    b: &Tensor,
    out: &mut Tensor,
    dest: fn(&mut Tensor) -> Dest<TensorWrite<'_>>,
) -> TestResult<ErrorKind> {
    let mut e = CpuEngine::serial();
    let before = tensor_bits(out)?;
    let err = op
        .into(&a.as_read(), &b.as_read(), &mut e, dest(out))
        .expect_err("refused call");
    assert_eq!(tensor_bits(out)?, before, "{op:?} wrote before {err}");
    Ok(err.kind())
}

#[test]
fn an_invalid_destination_is_refused_before_any_write() -> TestResult<()> {
    let overwrite: fn(&mut Tensor) -> Dest<TensorWrite<'_>> = |t| Dest::overwrite(t);
    let mut e = CpuEngine::serial();
    for op in OPS {
        let (a, b) = op.operands::<f64>()?;
        let shape = op
            .allocating(&a.as_read(), &b.as_read(), &mut e)?
            .shape()
            .to_vec();

        for mode in [
            (|t| Dest::accumulate(t)) as fn(&mut Tensor) -> Dest<TensorWrite<'_>>,
            |t| Dest::scaled(t, 2.0, 0.0),
        ] {
            let mut out = filled::<f64>(&shape, 7.5)?;
            let kind = refused(op, &a, &b, &mut out, mode)?;
            assert_eq!(kind, ErrorKind::Unsupported, "{op:?} mode");
        }

        // The element count is right and the shape is not.
        let mut out = filled::<f64>(&[shape.iter().product()], 7.5)?;
        let kind = refused(op, &a, &b, &mut out, overwrite)?;
        assert!(matches!(kind, ErrorKind::Validation(_)), "{op:?} shape");

        let mut out = filled::<Complex64>(&shape, 7.5)?;
        assert_eq!(out.dtype(), DType::C64);
        let kind = refused(op, &a, &b, &mut out, overwrite)?;
        assert!(matches!(kind, ErrorKind::Validation(_)), "{op:?} dtype");
    }
    Ok(())
}

#[test]
fn invalid_operands_are_refused_before_any_write() -> TestResult<()> {
    let overwrite: fn(&mut Tensor) -> Dest<TensorWrite<'_>> = |t| Dest::overwrite(t);
    let tall_matrix = tensor::<f64>(tall())?;
    let wide = filled::<f64>(&[2, 3], 1.0)?;
    let vector = filled::<f64>(&[3], 1.0)?;
    let b2 = tensor::<f64>(rhs())?;
    let b3 = tensor::<f64>(rhs3())?;
    let integers = Tensor::from_vec_col_major(vec![2, 2], vec![1_i64, 0, 0, 1])?;
    let cases = [
        (Op::FullPivLuSolve, &tall_matrix, &b3, vec![3, 1]),
        (Op::Lstsq, &wide, &b2, vec![3, 1]),
        (Op::Lstsq, &tall_matrix, &vector, vec![2]),
        // `b` has two rows and `a` three.
        (Op::Lstsq, &tall_matrix, &b2, vec![2, 1]),
        (Op::Inv, &tall_matrix, &b3, vec![3, 2]),
        (Op::Pinv(None), &vector, &b3, vec![3]),
    ];
    for (op, a, b, shape) in cases {
        let mut out = filled::<f64>(&shape, 7.5)?;
        let kind = refused(op, a, b, &mut out, overwrite)?;
        assert!(matches!(kind, ErrorKind::Validation(_)), "{op:?}: {kind:?}");
    }
    for op in OPS {
        let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![7_i64; 4])?;
        refused(op, &integers, &integers, &mut out, overwrite)?;
    }
    Ok(())
}

/// An exactly singular matrix is the numerical failure of the allocating entry, and both direct
/// solves find it before they write the solution.
#[test]
fn a_singular_system_is_a_numerical_failure_and_keeps_the_destination() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let singular = tensor::<f64>((vec![2, 2], vec![1.0, 2.0, 2.0, 4.0]))?;
    let b = tensor::<f64>(rhs())?;
    for (op, shape) in [(Op::FullPivLuSolve, [2, 1]), (Op::Inv, [2, 2])] {
        let want = op
            .allocating(&singular.as_read(), &b.as_read(), &mut e)
            .expect_err("singular");
        let mut out = filled::<f64>(&shape, 7.5)?;
        let kind = refused(op, &singular, &b, &mut out, |t| Dest::overwrite(t))?;
        assert_eq!(kind, want.kind(), "{op:?}");
        assert!(matches!(kind, ErrorKind::NumericalFailure), "{kind:?}");
    }
    Ok(())
}

#[test]
fn a_late_singular_batch_item_keeps_the_entire_destination() -> TestResult<()> {
    let a = tensor::<f64>((vec![2, 2, 2], vec![2., 0., 0., 1., 1., 2., 2., 4.]))?;
    for shape in [&[2, 1, 2][..], &[2, 2][..]] {
        let b = filled::<f64>(shape, 1.0)?;
        let mut out = filled::<f64>(shape, 7.5)?;
        let kind = refused(Op::FullPivLuSolve, &a, &b, &mut out, |t| Dest::overwrite(t))?;
        assert_eq!(kind, ErrorKind::NumericalFailure);
    }
    Ok(())
}

/// A destination the closing step could not write is refused at the entry, before any numerical
/// work: the error carries the entry's own name, not that of the step that writes, and a matrix
/// that would fail numerically still reports the destination.
#[test]
fn a_destination_on_another_placement_is_refused_before_any_numerical_work() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let singular = tensor::<f64>((vec![2, 2], vec![1.0, 2.0, 2.0, 4.0]))?;
    let b = tensor::<f64>(rhs())?;
    for (op, name, shape) in [
        (Op::Lstsq, "lstsq_into", [2, 1]),
        (Op::Inv, "inv_into", [2, 2]),
        (Op::Pinv(None), "pinv_into", [2, 2]),
    ] {
        let len = shape.iter().product();
        let mut device = Tensor::from_typed(TypedTensor::<f64>::from_buffer_col_major(
            shape.to_vec(),
            StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(11, len))),
            Placement {
                memory_kind: MemoryKind::Device,
                device: None,
                cpu_affinity: None,
            },
        )?);
        let err = op
            .into(
                &singular.as_read(),
                &b.as_read(),
                &mut e,
                Dest::overwrite(&mut device),
            )
            .expect_err("device destination on a CPU engine");
        assert!(
            matches!(&err, Error::RuntimeState { op, .. } if *op == name),
            "{op:?}: {err}"
        );
    }

    // Pinned host memory is readable, so the sentinel itself is checked for the solves.
    for (op, name, shape) in [
        (Op::Lstsq, "lstsq_into", [2, 1]),
        (Op::Inv, "inv_into", [2, 2]),
    ] {
        let len = shape.iter().product();
        let mut pinned = TypedTensor::<f64>::from_vec_col_major(shape.to_vec(), vec![7.5; len])?;
        pinned.set_placement(Placement {
            memory_kind: MemoryKind::PinnedHost,
            device: None,
            cpu_affinity: None,
        })?;
        let mut pinned = Tensor::from_typed(pinned);
        let err = op
            .into(
                &singular.as_read(),
                &b.as_read(),
                &mut e,
                Dest::overwrite(&mut pinned),
            )
            .expect_err("pinned destination");
        assert!(err.to_string().contains(name), "{op:?}: {err}");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(pinned.as_slice::<f64>()?, vec![7.5; len], "{op:?}");
    }
    Ok(())
}

/// A backend buffer whose storage refuses every write.
#[derive(Debug)]
struct ReadOnlyBackend(BackendStorageHandle<f64>);

impl BackendStorage<f64> for ReadOnlyBackend {
    fn backend_family(&self) -> &'static str {
        self.0.backend_family()
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn allocation_domain(&self) -> Option<tenferro_tensor::AllocationDomainId> {
        self.0.allocation_domain()
    }

    fn allocation_id(&self) -> Option<tenferro_tensor::AllocationId> {
        self.0.allocation_id()
    }

    fn is_read_only(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The complete-pivot destination path refuses an unwritable destination before factorizing `a`:
/// the shared validator rejects read-only storage, the CPU fallback rejects storage the CPU engine
/// cannot write, a singular matrix would be a numerical failure if factorization ran, and a
/// rejected host destination keeps its sentinel bytes.
#[test]
fn full_pivot_solve_rejects_an_unwritable_destination_before_factorizing() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let singular = tensor::<f64>((vec![2, 2], vec![1.0, 2.0, 2.0, 4.0]))?;
    let b = tensor::<f64>(rhs())?;
    let shape = vec![2, 1];
    let len = 2;

    let read_only = TypedTensor::<f64>::from_buffer_col_major(
        shape.clone(),
        StorageBuffer::Backend(Box::new(ReadOnlyBackend(
            BackendStorageHandle::new_with_len(31, len),
        ))),
        Placement::default(),
    )?;
    let mut out = Tensor::from_typed(read_only);
    let err = singular
        .full_piv_lu_solve_into(&b, &mut e, Dest::overwrite(&mut out))
        .expect_err("read-only destination");
    assert!(
        matches!(&err, Error::ReadOnlyStorage { op } if *op == "full_piv_lu_solve_read_into"),
        "{err}"
    );

    let opaque = TypedTensor::<f64>::from_buffer_col_major(
        shape.clone(),
        StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(32, len))),
        Placement::default(),
    )?;
    let mut out = Tensor::from_typed(opaque);
    let err = singular
        .full_piv_lu_solve_into(&b, &mut e, Dest::overwrite(&mut out))
        .expect_err("destination the CPU engine cannot write");
    assert!(
        matches!(&err, Error::RuntimeState { op, .. } if *op == "full_piv_lu_solve_read_into"),
        "{err}"
    );

    // A pinned host destination is refused before the solve and keeps its sentinel.
    let mut pinned = TypedTensor::<f64>::from_vec_col_major(shape, vec![7.5; len])?;
    pinned.set_placement(Placement {
        memory_kind: MemoryKind::PinnedHost,
        device: None,
        cpu_affinity: None,
    })?;
    let mut pinned = Tensor::from_typed(pinned);
    let err = singular
        .full_piv_lu_solve_into(&b, &mut e, Dest::overwrite(&mut pinned))
        .expect_err("pinned destination");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert_eq!(pinned.as_slice::<f64>()?, vec![7.5; len]);
    Ok(())
}

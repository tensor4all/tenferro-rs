//! Overwrite destination tests for reductions and keepdims variants (#3358).

use std::collections::HashSet;

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    AsView, DType, Dest, ErrorKind, Tensor, TensorRead, TensorViewMut, TensorWrite, TypedTensor,
    TypedTensorViewMut, TypedTensorWrite,
};

use crate::CoreOps;

type TR<T> = Result<T, Box<dyn std::error::Error>>;

const GUARD: f64 = 99.5;

fn assert_tensor_bits(got: &Tensor, want: &Tensor, context: &str) -> TR<()> {
    assert_eq!(got.shape(), want.shape(), "{context}: shape");
    assert_eq!(got.dtype(), want.dtype(), "{context}: dtype");
    match got.dtype() {
        DType::F32 => {
            for (i, (g, w)) in got
                .as_slice::<f32>()?
                .iter()
                .zip(want.as_slice::<f32>()?)
                .enumerate()
            {
                assert_eq!(g.to_bits(), w.to_bits(), "{context}: f32[{i}]");
            }
        }
        DType::F64 => {
            for (i, (g, w)) in got
                .as_slice::<f64>()?
                .iter()
                .zip(want.as_slice::<f64>()?)
                .enumerate()
            {
                assert_eq!(g.to_bits(), w.to_bits(), "{context}: f64[{i}]");
            }
        }
        DType::C64 => {
            for (i, (g, w)) in got
                .as_slice::<Complex64>()?
                .iter()
                .zip(want.as_slice::<Complex64>()?)
                .enumerate()
            {
                assert_eq!(
                    (g.re.to_bits(), g.im.to_bits()),
                    (w.re.to_bits(), w.im.to_bits()),
                    "{context}: c64[{i}]"
                );
            }
        }
        DType::I32 => assert_eq!(
            got.as_slice::<i32>()?,
            want.as_slice::<i32>()?,
            "{context}: i32"
        ),
        other => return Err(format!("unexpected dtype {other:?}").into()),
    }
    Ok(())
}

fn visit_col_major(shape: &[usize], f: &mut impl FnMut(&[usize])) {
    fn rec(shape: &[usize], index: &mut [usize], axis: usize, f: &mut impl FnMut(&[usize])) {
        if axis == usize::MAX {
            f(index);
            return;
        }
        for value in 0..shape[axis] {
            index[axis] = value;
            rec(shape, index, axis.wrapping_sub(1), f);
        }
    }
    if shape.contains(&0) {
        return;
    }
    let mut index = vec![0usize; shape.len()];
    if shape.is_empty() {
        f(&index);
    } else {
        rec(shape, &mut index, shape.len() - 1, f);
    }
}

fn guarded_layout(shape: &[usize]) -> (Vec<isize>, isize, usize) {
    let mut strides = Vec::with_capacity(shape.len());
    let mut next = 2isize;
    for &dim in shape {
        strides.push(next);
        next = next
            .saturating_add(dim.max(1) as isize * next)
            .saturating_add(1);
    }
    let offset = 1isize;
    let mut max_offset = offset;
    if !shape.contains(&0) {
        for (&dim, &stride) in shape.iter().zip(&strides) {
            if dim > 0 {
                max_offset = max_offset.saturating_add((dim - 1) as isize * stride);
            }
        }
    }
    (strides, offset, max_offset as usize + 2)
}

fn with_guarded_f64_dest(
    shape: &[usize],
    expected: &Tensor,
    run: impl FnOnce(TensorViewMut<'_>) -> tenferro_tensor::Result<()>,
) -> TR<()> {
    let (strides, offset, len) = guarded_layout(shape);
    let mut storage = vec![GUARD; len];
    let mut logical = Vec::new();
    visit_col_major(shape, &mut |index| {
        let mut physical = offset;
        for (&i, &stride) in index.iter().zip(&strides) {
            physical += i as isize * stride;
        }
        storage[physical as usize] = f64::NAN;
        logical.push(physical as usize);
    });
    {
        let view = TypedTensorViewMut::<f64>::from_slice(shape, strides, offset, &mut storage)?;
        run(TensorViewMut::F64(view))?;
    }
    let want = expected.as_slice::<f64>()?;
    for (k, &physical) in logical.iter().enumerate() {
        assert_eq!(
            storage[physical].to_bits(),
            want[k].to_bits(),
            "destination element {k} differs"
        );
    }
    let logical_set: HashSet<usize> = logical.into_iter().collect();
    for (physical, &value) in storage.iter().enumerate() {
        if !logical_set.contains(&physical) {
            assert_eq!(value, GUARD, "guard element {physical} was modified");
        }
    }
    Ok(())
}

fn with_guarded_f64_dest_unchanged(
    shape: &[usize],
    run: impl FnOnce(TensorViewMut<'_>) -> tenferro_tensor::Result<()>,
) -> TR<tenferro_tensor::Error> {
    const LOGICAL_SENTINEL: f64 = 123.25;
    let (strides, offset, len) = guarded_layout(shape);
    let mut storage = vec![GUARD; len];
    let mut logical = Vec::new();
    visit_col_major(shape, &mut |index| {
        let mut physical = offset;
        for (&i, &stride) in index.iter().zip(&strides) {
            physical += i as isize * stride;
        }
        storage[physical as usize] = LOGICAL_SENTINEL;
        logical.push(physical as usize);
    });
    let result = {
        let view = TypedTensorViewMut::<f64>::from_slice(shape, strides, offset, &mut storage)?;
        run(TensorViewMut::F64(view))
    };
    let err = result.expect_err("expected rejection");
    let logical_set: HashSet<usize> = logical.into_iter().collect();
    for (physical, &value) in storage.iter().enumerate() {
        if logical_set.contains(&physical) {
            assert_eq!(
                value, LOGICAL_SENTINEL,
                "destination element {physical} was modified"
            );
        } else {
            assert_eq!(value, GUARD, "guard element {physical} was modified");
        }
    }
    Ok(err)
}

#[derive(Clone, Copy, Debug)]
enum ReductionOp {
    Sum,
    Max,
    Min,
    Prod,
    SumSquares,
    Mean,
    SumKeepdims,
    MeanKeepdims,
    MaxKeepdims,
    MinKeepdims,
    ProdKeepdims,
}

const REDUCTION_OPS: [ReductionOp; 11] = [
    ReductionOp::Sum,
    ReductionOp::Max,
    ReductionOp::Min,
    ReductionOp::Prod,
    ReductionOp::SumSquares,
    ReductionOp::Mean,
    ReductionOp::SumKeepdims,
    ReductionOp::MeanKeepdims,
    ReductionOp::MaxKeepdims,
    ReductionOp::MinKeepdims,
    ReductionOp::ProdKeepdims,
];

impl ReductionOp {
    fn name(self) -> &'static str {
        match self {
            ReductionOp::Sum => "reduce_sum_into",
            ReductionOp::Max => "reduce_max_into",
            ReductionOp::Min => "reduce_min_into",
            ReductionOp::Prod => "reduce_prod_into",
            ReductionOp::SumSquares => "reduce_sum_squares_into",
            ReductionOp::Mean => "reduce_mean_into",
            ReductionOp::SumKeepdims => "reduce_sum_keepdims_into",
            ReductionOp::MeanKeepdims => "reduce_mean_keepdims_into",
            ReductionOp::MaxKeepdims => "reduce_max_keepdims_into",
            ReductionOp::MinKeepdims => "reduce_min_keepdims_into",
            ReductionOp::ProdKeepdims => "reduce_prod_keepdims_into",
        }
    }

    fn is_keepdims(self) -> bool {
        matches!(
            self,
            ReductionOp::SumKeepdims
                | ReductionOp::MeanKeepdims
                | ReductionOp::MaxKeepdims
                | ReductionOp::MinKeepdims
                | ReductionOp::ProdKeepdims
        )
    }

    fn run_alloc(
        self,
        a: &TensorRead<'_>,
        axes: Option<&[isize]>,
        e: &mut CpuEngine,
    ) -> tenferro_tensor::Result<Tensor> {
        match self {
            ReductionOp::Sum => a.reduce_sum(axes, e),
            ReductionOp::Max => a.reduce_max(axes, e),
            ReductionOp::Min => a.reduce_min(axes, e),
            ReductionOp::Prod => a.reduce_prod(axes, e),
            ReductionOp::SumSquares => a.reduce_sum_squares(axes, e),
            ReductionOp::Mean => a.reduce_mean(axes, e),
            ReductionOp::SumKeepdims => a.reduce_sum_keepdims(axes, e),
            ReductionOp::MeanKeepdims => a.reduce_mean_keepdims(axes, e),
            ReductionOp::MaxKeepdims => a.reduce_max_keepdims(axes, e),
            ReductionOp::MinKeepdims => a.reduce_min_keepdims(axes, e),
            ReductionOp::ProdKeepdims => a.reduce_prod_keepdims(axes, e),
        }
    }

    fn run_into_erased(
        self,
        a: &TensorRead<'_>,
        axes: Option<&[isize]>,
        e: &mut CpuEngine,
        dest: Dest<TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        match self {
            ReductionOp::Sum => a.reduce_sum_into(axes, e, dest),
            ReductionOp::Max => a.reduce_max_into(axes, e, dest),
            ReductionOp::Min => a.reduce_min_into(axes, e, dest),
            ReductionOp::Prod => a.reduce_prod_into(axes, e, dest),
            ReductionOp::SumSquares => a.reduce_sum_squares_into(axes, e, dest),
            ReductionOp::Mean => a.reduce_mean_into(axes, e, dest),
            ReductionOp::SumKeepdims => a.reduce_sum_keepdims_into(axes, e, dest),
            ReductionOp::MeanKeepdims => a.reduce_mean_keepdims_into(axes, e, dest),
            ReductionOp::MaxKeepdims => a.reduce_max_keepdims_into(axes, e, dest),
            ReductionOp::MinKeepdims => a.reduce_min_keepdims_into(axes, e, dest),
            ReductionOp::ProdKeepdims => a.reduce_prod_keepdims_into(axes, e, dest),
        }
    }

    fn run_alloc_typed_f64(
        self,
        a: &TypedTensor<f64>,
        axes: Option<&[isize]>,
        e: &mut CpuEngine,
    ) -> tenferro_tensor::Result<TypedTensor<f64>> {
        Ok(match self {
            ReductionOp::Sum => a.reduce_sum(axes, e)?,
            ReductionOp::Max => a.reduce_max(axes, e)?,
            ReductionOp::Min => a.reduce_min(axes, e)?,
            ReductionOp::Prod => a.reduce_prod(axes, e)?,
            ReductionOp::SumSquares => a.reduce_sum_squares(axes, e)?,
            ReductionOp::Mean => a.reduce_mean(axes, e)?,
            ReductionOp::SumKeepdims => a.reduce_sum_keepdims(axes, e)?,
            ReductionOp::MeanKeepdims => a.reduce_mean_keepdims(axes, e)?,
            ReductionOp::MaxKeepdims => a.reduce_max_keepdims(axes, e)?,
            ReductionOp::MinKeepdims => a.reduce_min_keepdims(axes, e)?,
            ReductionOp::ProdKeepdims => a.reduce_prod_keepdims(axes, e)?,
        })
    }

    fn run_into_typed_f64(
        self,
        a: &TypedTensor<f64>,
        axes: Option<&[isize]>,
        e: &mut CpuEngine,
        dest: Dest<TypedTensorWrite<'_, f64>>,
    ) -> tenferro_tensor::Result<()> {
        match self {
            ReductionOp::Sum => a.reduce_sum_into(axes, e, dest),
            ReductionOp::Max => a.reduce_max_into(axes, e, dest),
            ReductionOp::Min => a.reduce_min_into(axes, e, dest),
            ReductionOp::Prod => a.reduce_prod_into(axes, e, dest),
            ReductionOp::SumSquares => a.reduce_sum_squares_into(axes, e, dest),
            ReductionOp::Mean => a.reduce_mean_into(axes, e, dest),
            ReductionOp::SumKeepdims => a.reduce_sum_keepdims_into(axes, e, dest),
            ReductionOp::MeanKeepdims => a.reduce_mean_keepdims_into(axes, e, dest),
            ReductionOp::MaxKeepdims => a.reduce_max_keepdims_into(axes, e, dest),
            ReductionOp::MinKeepdims => a.reduce_min_keepdims_into(axes, e, dest),
            ReductionOp::ProdKeepdims => a.reduce_prod_keepdims_into(axes, e, dest),
        }
    }
}

fn normalized_axes(rank: usize, axes: Option<&[isize]>) -> Vec<usize> {
    match axes {
        None => (0..rank).collect(),
        Some(list) => list
            .iter()
            .map(|&axis| {
                if axis < 0 {
                    (rank as isize + axis) as usize
                } else {
                    axis as usize
                }
            })
            .collect(),
    }
}

fn expected_shape(op: ReductionOp, shape: &[usize], axes: Option<&[isize]>) -> Vec<usize> {
    let reduced = normalized_axes(shape.len(), axes);
    if op.is_keepdims() {
        let mut out = shape.to_vec();
        for axis in reduced {
            out[axis] = 1;
        }
        out
    } else {
        shape
            .iter()
            .enumerate()
            .filter(|(axis, _)| !reduced.contains(axis))
            .map(|(_, &extent)| extent)
            .collect()
    }
}

trait ReductionScalar: Copy + std::fmt::Debug {
    fn tensor(shape: &[usize]) -> TR<Tensor>;
    fn poison_tensor(shape: &[usize]) -> TR<Tensor>;
    fn sentinel_tensor(shape: &[usize]) -> TR<Tensor>;
    fn check_same(got: &Tensor, want: &Tensor, context: &str) -> TR<()>;
}

impl ReductionScalar for f64 {
    fn tensor(shape: &[usize]) -> TR<Tensor> {
        let len: usize = shape.iter().product();
        let data: Vec<f64> = (0..len).map(|i| (i as f64 - 2.0) * 0.5).collect();
        Ok(Tensor::from_vec_col_major(shape.to_vec(), data)?)
    }
    fn poison_tensor(shape: &[usize]) -> TR<Tensor> {
        let len: usize = shape.iter().product();
        Ok(Tensor::from_vec_col_major(
            shape.to_vec(),
            vec![f64::NAN; len],
        )?)
    }
    fn sentinel_tensor(shape: &[usize]) -> TR<Tensor> {
        let len: usize = shape.iter().product();
        Ok(Tensor::from_vec_col_major(
            shape.to_vec(),
            vec![7.5_f64; len],
        )?)
    }
    fn check_same(got: &Tensor, want: &Tensor, context: &str) -> TR<()> {
        assert_tensor_bits(got, want, context)
    }
}

impl ReductionScalar for Complex64 {
    fn tensor(shape: &[usize]) -> TR<Tensor> {
        let len: usize = shape.iter().product();
        let data: Vec<Complex64> = (0..len)
            .map(|i| Complex64::new(i as f64 * 0.25 - 1.0, i as f64 * 0.5 - 0.75))
            .collect();
        Ok(Tensor::from_vec_col_major(shape.to_vec(), data)?)
    }
    fn poison_tensor(shape: &[usize]) -> TR<Tensor> {
        let len: usize = shape.iter().product();
        Ok(Tensor::from_vec_col_major(
            shape.to_vec(),
            vec![Complex64::new(f64::NAN, f64::NAN); len],
        )?)
    }
    fn sentinel_tensor(shape: &[usize]) -> TR<Tensor> {
        let len: usize = shape.iter().product();
        Ok(Tensor::from_vec_col_major(
            shape.to_vec(),
            vec![Complex64::new(7.5, -3.25); len],
        )?)
    }
    fn check_same(got: &Tensor, want: &Tensor, context: &str) -> TR<()> {
        assert_tensor_bits(got, want, context)
    }
}

impl ReductionScalar for i32 {
    fn tensor(shape: &[usize]) -> TR<Tensor> {
        let len: usize = shape.iter().product();
        let data: Vec<i32> = (0..len).map(|i| i as i32 - 2).collect();
        Ok(Tensor::from_vec_col_major(shape.to_vec(), data)?)
    }
    fn poison_tensor(shape: &[usize]) -> TR<Tensor> {
        let len: usize = shape.iter().product();
        Ok(Tensor::from_vec_col_major(
            shape.to_vec(),
            vec![99_i32; len],
        )?)
    }
    fn sentinel_tensor(shape: &[usize]) -> TR<Tensor> {
        let len: usize = shape.iter().product();
        Ok(Tensor::from_vec_col_major(
            shape.to_vec(),
            vec![7_i32; len],
        )?)
    }
    fn check_same(got: &Tensor, want: &Tensor, context: &str) -> TR<()> {
        assert_tensor_bits(got, want, context)
    }
}

fn check_admission<T: ReductionScalar>(shape: &[usize], axes_cases: &[Option<&[isize]>]) -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = T::tensor(shape)?;
    let a_read = a.as_read();
    for op in REDUCTION_OPS {
        for axes in axes_cases {
            let context = format!("{} {:?} on {}", op.name(), axes, std::any::type_name::<T>());
            let result_shape = expected_shape(op, shape, *axes);
            match op.run_alloc(&a_read, *axes, &mut e) {
                Ok(want) => {
                    let mut out = T::poison_tensor(&result_shape)?;
                    op.run_into_erased(&a_read, *axes, &mut e, Dest::overwrite(&mut out))?;
                    T::check_same(&out, &want, &context)?;
                }
                Err(alloc_err) => {
                    let mut out = T::sentinel_tensor(&result_shape)?;
                    let before = out.duplicate()?;
                    let into_err = op
                        .run_into_erased(&a_read, *axes, &mut e, Dest::overwrite(&mut out))
                        .expect_err(&context);
                    assert_eq!(
                        into_err.kind(),
                        alloc_err.kind(),
                        "{context}: {into_err} vs {alloc_err}"
                    );
                    T::check_same(&out, &before, &format!("{context} rejected write"))?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn reductions_and_keepdims_into_cover_axes_and_admission() -> TR<()> {
    let axes_cases: [Option<&[isize]>; 6] = [
        None,
        Some(&[-1]),
        Some(&[0]),
        Some(&[1]),
        Some(&[0, 2]),
        Some(&[]),
    ];
    check_admission::<f64>(&[2, 3, 4], &axes_cases)?;
    check_admission::<Complex64>(&[2, 3, 4], &axes_cases)?;
    check_admission::<i32>(&[2, 3, 4], &axes_cases)
}

#[test]
fn reductions_into_handle_empty_domains_like_allocating() -> TR<()> {
    let mut e = CpuEngine::serial();
    for shape in [vec![2usize, 0, 3], vec![0usize, 3]] {
        let a = Tensor::from_vec_col_major(shape.clone(), Vec::<f64>::new())?;
        let a_read = a.as_read();
        for op in REDUCTION_OPS {
            let axes = Some(&[1isize][..]);
            let result_shape = expected_shape(op, &shape, Some(&[1]));
            let context = format!("{} empty {:?}", op.name(), shape);
            match op.run_alloc(&a_read, axes, &mut e) {
                Ok(want) => {
                    let mut out = Tensor::from_vec_col_major(
                        result_shape,
                        vec![f64::NAN; want.shape().iter().product()],
                    )?;
                    op.run_into_erased(&a_read, axes, &mut e, Dest::overwrite(&mut out))?;
                    assert_tensor_bits(&out, &want, &context)?;
                }
                Err(alloc_err) => {
                    let mut out = Tensor::from_vec_col_major(
                        result_shape.clone(),
                        vec![7.5_f64; result_shape.iter().product()],
                    )?;
                    let before = out.duplicate()?;
                    let into_err = op
                        .run_into_erased(&a_read, axes, &mut e, Dest::overwrite(&mut out))
                        .expect_err(&context);
                    assert_eq!(into_err.kind(), alloc_err.kind(), "{context}");
                    assert_tensor_bits(&out, &before, &format!("{context} rejected write"))?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn reductions_into_typed_and_guarded_destinations_match_allocating() -> TR<()> {
    let mut e = CpuEngine::serial();
    let shape = [2usize, 3, 4];
    let data: Vec<f64> = (0..24).map(|i| i as f64 * 0.25 - 2.0).collect();
    let typed = TypedTensor::<f64>::from_vec_col_major(shape.to_vec(), data.clone())?;
    let erased = Tensor::from_typed(typed.duplicate()?);
    let erased_read = erased.as_read();
    for op in REDUCTION_OPS {
        for axes in [None, Some(&[-1isize][..]), Some(&[0isize, 2][..])] {
            let context = format!("{} typed/guarded {:?}", op.name(), axes);
            let want_typed = op.run_alloc_typed_f64(&typed, axes, &mut e)?;
            let want = Tensor::from_typed(want_typed.duplicate()?);
            let result_shape = want.shape().to_vec();
            let len = result_shape.iter().product();

            let mut out_t =
                TypedTensor::<f64>::from_vec_col_major(result_shape.clone(), vec![f64::NAN; len])?;
            op.run_into_typed_f64(&typed, axes, &mut e, Dest::overwrite(&mut out_t))?;
            assert_tensor_bits(
                &Tensor::from_typed(out_t),
                &want,
                &format!("{context} typed"),
            )?;

            with_guarded_f64_dest(&result_shape, &want, |view| {
                op.run_into_erased(
                    &erased_read,
                    axes,
                    &mut e,
                    Dest::overwrite(TensorWrite::from_view(view)),
                )
            })?;
        }
    }
    Ok(())
}

#[test]
fn reductions_into_reject_invalid_axes_shapes_and_modes_without_writing() -> TR<()> {
    let mut e = CpuEngine::serial();
    let shape = [2usize, 3, 4];
    let a = Tensor::from_vec_col_major(shape.to_vec(), vec![1.5_f64; 24])?;
    let a_read = a.as_read();
    let sentinel = vec![7.5_f64; 24];

    for op in REDUCTION_OPS {
        // Duplicate axes are rejected before touching the destination.
        let mut out = Tensor::from_vec_col_major(shape.to_vec(), sentinel.clone())?;
        let before = out.duplicate()?;
        let err = op
            .run_into_erased(&a_read, Some(&[1, -2]), &mut e, Dest::overwrite(&mut out))
            .expect_err("duplicate axes");
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{} duplicate axes: {err}",
            op.name()
        );
        assert_tensor_bits(&out, &before, &format!("{} duplicate axes", op.name()))?;

        // Wrong destination shape is rejected before writing.
        let want_shape = expected_shape(op, &shape, Some(&[-1]));
        let wrong_shape = if want_shape.is_empty() {
            vec![1]
        } else {
            let mut wrong = want_shape.clone();
            wrong[0] += 1;
            wrong
        };
        let wrong_len: usize = wrong_shape.iter().product();
        let mut out = Tensor::from_vec_col_major(wrong_shape, vec![7.5_f64; wrong_len])?;
        let before = out.duplicate()?;
        let result = op.run_into_erased(&a_read, Some(&[-1]), &mut e, Dest::overwrite(&mut out));
        let err = result.expect_err("wrong shape");
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{} wrong shape: {err}",
            op.name()
        );
        assert_tensor_bits(&out, &before, &format!("{} wrong shape", op.name()))?;

        // Undeclared accumulate and scaled modes are rejected without writing.
        let result_shape = expected_shape(op, &shape, Some(&[0]));
        let len: usize = result_shape.iter().product();
        for mode in ["accumulate", "scaled"] {
            let mut out = Tensor::from_vec_col_major(result_shape.clone(), vec![7.5_f64; len])?;
            let before = out.duplicate()?;
            let dest = if mode == "accumulate" {
                Dest::accumulate(&mut out)
            } else {
                Dest::scaled(&mut out, 2.0_f64, 0.0_f64)
            };
            let err = op
                .run_into_erased(&a_read, Some(&[0]), &mut e, dest)
                .expect_err(mode);
            assert_eq!(
                err.kind(),
                ErrorKind::Unsupported,
                "{} {mode}: {err}",
                op.name()
            );
            assert_tensor_bits(&out, &before, &format!("{} {mode}", op.name()))?;
        }

        // Rejections preserve guards around a non-contiguous destination too.
        let result_shape = expected_shape(op, &shape, Some(&[0]));
        let err = with_guarded_f64_dest_unchanged(&result_shape, |view| {
            op.run_into_erased(
                &a_read,
                Some(&[1, -2]),
                &mut e,
                Dest::overwrite(TensorWrite::from_view(view)),
            )
        })?;
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{} guarded duplicate axes: {err}",
            op.name()
        );
        let err = with_guarded_f64_dest_unchanged(&result_shape, |view| {
            op.run_into_erased(
                &a_read,
                Some(&[0]),
                &mut e,
                Dest::accumulate(TensorWrite::from_view(view)),
            )
        })?;
        assert_eq!(
            err.kind(),
            ErrorKind::Unsupported,
            "{} guarded accumulate: {err}",
            op.name()
        );
    }
    Ok(())
}

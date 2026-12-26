//! Behavioral and validation tests for the concrete structural overwrite routes
//! (`tril_into`, `triu_into`, `extract_diag_into`, `embed_diag_into`,
//! `pad_into`, `concatenate_into`, #3360).

use std::collections::HashSet;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    AllocationDomainId, AllocationId, BackendStorage, Dest, ErrorKind, PadConfig, StridedSliceSpec,
    Tensor, TensorViewMut, TensorWrite, TypedTensor, TypedTensorViewMut,
};

use crate::CoreOps;

type TR<T> = Result<T, Box<dyn std::error::Error>>;

const GUARD: f64 = 99.5;

fn data(len: usize) -> Vec<f64> {
    (0..len).map(|i| i as f64 * 0.25 - 1.5).collect()
}

fn bits(t: &Tensor) -> TR<Vec<u64>> {
    let mut out: Vec<u64> = t.shape().iter().map(|&d| d as u64).collect();
    out.push(u64::MAX);
    out.extend(t.as_slice::<f64>()?.iter().map(|x| x.to_bits()));
    Ok(out)
}

fn compact_f64(view: &tenferro_tensor::TypedTensorView<'_, f64>) -> TR<Tensor> {
    let shape = view.shape().to_vec();
    let mut values = Vec::with_capacity(shape.iter().product());
    let mut error = None;
    visit_col_major(&shape, &mut |index| match view.get(index) {
        Some(&value) => values.push(value),
        None => error = Some(format!("missing index {index:?}")),
    });
    if let Some(error) = error {
        return Err(error.into());
    }
    Ok(Tensor::from_vec_col_major(shape, values)?)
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

/// A non-contiguous guarded layout around a logical destination shape.
fn guarded_layout(shape: &[usize]) -> (Vec<isize>, isize, usize) {
    let mut strides = Vec::with_capacity(shape.len());
    let mut next = 2isize;
    for (axis, &dim) in shape.iter().enumerate() {
        strides.push(next);
        if axis == 0 {
            next = next.saturating_mul(dim.max(1) as isize).saturating_add(1);
        } else {
            next = next
                .saturating_add(shape[axis - 1].max(1) as isize * strides[axis - 1])
                .saturating_add(1);
        }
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

fn with_guarded_dest(
    shape: &[usize],
    expected: &[f64],
    run: impl FnOnce(TypedTensorViewMut<'_, f64>) -> tenferro_tensor::Result<()>,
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
        let view = TypedTensorViewMut::<f64>::from_slice(shape, &strides, offset, &mut storage)?;
        run(view)?;
    }
    assert_eq!(logical.len(), expected.len());
    for (k, &physical) in logical.iter().enumerate() {
        assert_eq!(
            storage[physical].to_bits(),
            expected[k].to_bits(),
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

fn poisoned_dest(shape: &[usize]) -> TR<Tensor> {
    let len = shape.iter().product();
    Ok(Tensor::from_vec_col_major(
        shape.to_vec(),
        vec![f64::NAN; len],
    )?)
}

fn poisoned_typed_dest(shape: &[usize]) -> TR<TypedTensor<f64>> {
    let len = shape.iter().product();
    Ok(TypedTensor::<f64>::from_vec_col_major(
        shape.to_vec(),
        vec![f64::NAN; len],
    )?)
}

#[test]
fn triangles_into_match_allocating_for_rectangular_batched_and_offsets() -> TR<()> {
    let mut e = CpuEngine::serial();

    for shape in [vec![3, 4], vec![2, 3, 4]] {
        let len: usize = shape.iter().product();
        let typed = TypedTensor::<f64>::from_vec_col_major(shape.clone(), data(len))?;
        let source = Tensor::from_typed(typed.duplicate()?);
        let source_before = bits(&source)?;

        for k in [0_i64, 1, -1, i64::MAX, i64::MIN] {
            let want_tril = source.tril(k, &mut e)?;
            let mut out_t = poisoned_typed_dest(&shape)?;
            typed.tril_into(k, &mut e, Dest::overwrite(&mut out_t))?;
            assert_eq!(
                bits(&Tensor::from_typed(out_t))?,
                bits(&want_tril)?,
                "tril_into typed {shape:?} k={k}"
            );
            let mut out_e = poisoned_dest(&shape)?;
            source.tril_into(k, &mut e, Dest::overwrite(&mut out_e))?;
            assert_eq!(
                bits(&out_e)?,
                bits(&want_tril)?,
                "tril_into erased {shape:?} k={k}"
            );

            let want_triu = source.triu(k, &mut e)?;
            let mut out_t = poisoned_typed_dest(&shape)?;
            typed.triu_into(k, &mut e, Dest::overwrite(&mut out_t))?;
            assert_eq!(
                bits(&Tensor::from_typed(out_t))?,
                bits(&want_triu)?,
                "triu_into typed {shape:?} k={k}"
            );
            let mut out_e = poisoned_dest(&shape)?;
            source.triu_into(k, &mut e, Dest::overwrite(&mut out_e))?;
            assert_eq!(
                bits(&out_e)?,
                bits(&want_triu)?,
                "triu_into erased {shape:?} k={k}"
            );
        }
        assert_eq!(bits(&source)?, source_before, "source changed by triangles");
    }

    // Guarded strided destination with a transposed input view.
    let parent = TypedTensor::<f64>::from_vec_col_major(vec![3, 4], data(12))?;
    let transposed = parent.as_view().transpose_view([1, 0])?;
    let logical = compact_f64(&transposed)?;
    let want = logical.tril(-1, &mut e)?;
    with_guarded_dest(&[4, 3], want.as_slice::<f64>()?, |view| {
        transposed.tril_into(-1, &mut e, Dest::overwrite(view))
    })?;

    let want = logical.triu(1, &mut e)?;
    with_guarded_dest(&[4, 3], want.as_slice::<f64>()?, |view| {
        transposed.triu_into(1, &mut e, Dest::overwrite(view))
    })?;

    let mut reversed_parent =
        TypedTensor::<f64>::from_vec_col_major(vec![4, 3], vec![f64::NAN; 12])?;
    let want = logical.tril(-1, &mut e)?;
    let specs = [StridedSliceSpec::reverse(), StridedSliceSpec::all()];
    {
        let mut parent_view = reversed_parent.as_view_mut();
        let dest = parent_view.slice_view(&specs)?;
        transposed.tril_into(-1, &mut e, Dest::overwrite(dest))?;
    }
    let got = compact_f64(&reversed_parent.as_view().slice_view(&specs)?)?;
    assert_eq!(bits(&got)?, bits(&want)?, "negative-stride destination");
    Ok(())
}

#[test]
fn diagonals_into_match_allocating_and_preserve_boundaries() -> TR<()> {
    let mut e = CpuEngine::serial();

    let rectangular = Tensor::from_vec_col_major(vec![3, 5], data(15))?;
    let rectangular_before = bits(&rectangular)?;
    for (axis_a, axis_b) in [(0, 1), (1, 0), (-1, -2)] {
        let want = rectangular.extract_diag(axis_a, axis_b, &mut e)?;
        let mut out = poisoned_dest(want.shape())?;
        rectangular.extract_diag_into(axis_a, axis_b, &mut e, Dest::overwrite(&mut out))?;
        assert_eq!(
            bits(&out)?,
            bits(&want)?,
            "extract_diag_into {axis_a},{axis_b}"
        );
        let typed = TypedTensor::<f64>::from_vec_col_major(vec![3, 5], data(15))?;
        let mut out_t = TypedTensor::<f64>::from_vec_col_major(
            want.shape().to_vec(),
            vec![f64::NAN; want.shape().iter().product()],
        )?;
        typed.extract_diag_into(axis_a, axis_b, &mut e, Dest::overwrite(&mut out_t))?;
        assert_eq!(
            bits(&Tensor::from_typed(out_t))?,
            bits(&want)?,
            "typed extract_diag_into {axis_a},{axis_b}"
        );
    }
    assert_eq!(
        bits(&rectangular)?,
        rectangular_before,
        "source changed by extract_diag"
    );

    // Batched / reversed axis order and zero-size boundary.
    let cube = Tensor::from_vec_col_major(vec![2, 3, 4], data(24))?;
    let want = cube.extract_diag(2, 0, &mut e)?;
    let mut out = poisoned_dest(want.shape())?;
    cube.extract_diag_into(2, 0, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(bits(&out)?, bits(&want)?, "batched extract_diag_into");

    let empty = Tensor::from_vec_col_major(vec![0, 3], Vec::<f64>::new())?;
    let want = empty.extract_diag(0, 1, &mut e)?;
    let mut out = poisoned_dest(want.shape())?;
    empty.extract_diag_into(0, 1, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(bits(&out)?, bits(&want)?, "empty extract_diag_into");

    // Guarded strided destination with an offset/sliced source.
    let parent = TypedTensor::<f64>::from_vec_col_major(vec![4, 5], data(20))?;
    let slice_specs = [
        StridedSliceSpec::new(1, Some(4), 1),
        StridedSliceSpec::new(1, Some(5), 1),
    ];
    let source_view = parent.as_view().slice_view(&slice_specs)?;
    let logical = Tensor::from_vec_col_major(vec![3, 4], {
        let mut values = Vec::new();
        for col in 1..5 {
            for row in 1..4 {
                values.push(*parent.as_view().get(&[row, col]).ok_or("parent index")?);
            }
        }
        values
    })?;
    let want = logical.extract_diag(0, 1, &mut e)?;
    with_guarded_dest(want.shape(), want.as_slice::<f64>()?, |view| {
        source_view.extract_diag_into(0, 1, &mut e, Dest::overwrite(view))
    })?;

    // Embed diagonal boundary cases including negative insertion axis.
    let vector = Tensor::from_vec_col_major(vec![4], data(4))?;
    let vector_before = bits(&vector)?;
    for (axis_a, axis_b) in [(0, 0), (0, 1), (0, -1)] {
        let want = vector.embed_diag(axis_a, axis_b, &mut e)?;
        let mut out = poisoned_dest(want.shape())?;
        vector.embed_diag_into(axis_a, axis_b, &mut e, Dest::overwrite(&mut out))?;
        assert_eq!(
            bits(&out)?,
            bits(&want)?,
            "embed_diag_into {axis_a},{axis_b}"
        );
    }
    let matrix = Tensor::from_vec_col_major(vec![2, 3], data(6))?;
    let want = matrix.embed_diag(1, 0, &mut e)?;
    let mut out = poisoned_dest(want.shape())?;
    matrix.embed_diag_into(1, 0, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(bits(&out)?, bits(&want)?, "embed_diag_into matrix");
    assert_eq!(
        bits(&vector)?,
        vector_before,
        "source changed by embed_diag"
    );

    let typed = TypedTensor::<f64>::from_vec_col_major(vec![4], data(4))?;
    let want = Tensor::from_vec_col_major(vec![4], data(4))?.embed_diag(0, 1, &mut e)?;
    with_guarded_dest(want.shape(), want.as_slice::<f64>()?, |view| {
        typed.embed_diag_into(0, 1, &mut e, Dest::overwrite(view))
    })?;
    with_guarded_dest(want.shape(), want.as_slice::<f64>()?, |view| {
        vector.embed_diag_into(
            0,
            1,
            &mut e,
            Dest::overwrite(TensorWrite::from_view(TensorViewMut::F64(view))),
        )
    })?;
    Ok(())
}

#[test]
fn pad_into_matches_allocating_for_nonzero_edge_and_interior_padding() -> TR<()> {
    let mut e = CpuEngine::serial();
    let input = Tensor::from_vec_col_major(vec![2, 3], data(6))?;
    let input_before = bits(&input)?;
    let config = PadConfig {
        edge_padding_low: vec![1, 2],
        edge_padding_high: vec![2, 1],
        interior_padding: vec![1, 0],
    };
    let want = input.pad(config.clone(), &mut e)?;
    let mut out = poisoned_dest(want.shape())?;
    input.pad_into(config.clone(), &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(bits(&out)?, bits(&want)?, "pad_into erased");
    assert_eq!(bits(&input)?, input_before, "source changed by pad");

    let typed = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], data(6))?;
    with_guarded_dest(want.shape(), want.as_slice::<f64>()?, |view| {
        typed.pad_into(config.clone(), &mut e, Dest::overwrite(view))
    })?;
    with_guarded_dest(want.shape(), want.as_slice::<f64>()?, |view| {
        input.pad_into(
            config.clone(),
            &mut e,
            Dest::overwrite(TensorWrite::from_view(TensorViewMut::F64(view))),
        )
    })?;

    // Zero-size axis with padding: every output element is padding.
    let empty = Tensor::from_vec_col_major(vec![0, 2], Vec::<f64>::new())?;
    let empty_config = PadConfig {
        edge_padding_low: vec![2, 0],
        edge_padding_high: vec![1, 0],
        interior_padding: vec![1, 0],
    };
    let want = empty.pad(empty_config.clone(), &mut e)?;
    let mut out = poisoned_dest(want.shape())?;
    empty.pad_into(empty_config, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(bits(&out)?, bits(&want)?, "empty pad_into");
    Ok(())
}

#[test]
fn concatenate_into_matches_allocating_along_signed_axes() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = Tensor::from_vec_col_major(vec![2, 2], data(4))?;
    let b = Tensor::from_vec_col_major(vec![2, 3], data(6))?;
    let c = Tensor::from_vec_col_major(vec![2, 1], data(2))?;
    let before = [bits(&a)?, bits(&b)?, bits(&c)?];

    let want = Tensor::concatenate(&[&a, &b, &c], -1, &mut e)?;
    let mut out = poisoned_dest(want.shape())?;
    Tensor::concatenate_into(&[&a, &b, &c], -1, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(bits(&out)?, bits(&want)?, "concatenate_into erased -1");

    let typed_a = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], data(4))?;
    let typed_b = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], data(6))?;
    let typed_c = TypedTensor::<f64>::from_vec_col_major(vec![2, 1], data(2))?;
    with_guarded_dest(want.shape(), want.as_slice::<f64>()?, |view| {
        TypedTensor::<f64>::concatenate_into(
            &[&typed_a, &typed_b, &typed_c],
            -1,
            &mut e,
            Dest::overwrite(view),
        )
    })?;
    with_guarded_dest(want.shape(), want.as_slice::<f64>()?, |view| {
        Tensor::concatenate_into(
            &[&a, &b, &c],
            -1,
            &mut e,
            Dest::overwrite(TensorWrite::from_view(TensorViewMut::F64(view))),
        )
    })?;

    // Concatenate along a non-trailing signed axis.
    let d = Tensor::from_vec_col_major(vec![1, 2], data(2))?;
    let f = Tensor::from_vec_col_major(vec![3, 2], data(6))?;
    let g = Tensor::from_vec_col_major(vec![2, 2], data(4))?;
    let want = Tensor::concatenate(&[&d, &f, &g], -2, &mut e)?;
    let mut out = poisoned_dest(want.shape())?;
    Tensor::concatenate_into(&[&d, &f, &g], -2, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(bits(&out)?, bits(&want)?, "concatenate_into -2");

    assert_eq!(
        [bits(&a)?, bits(&b)?, bits(&c)?],
        before,
        "input changed by concatenate_into"
    );
    Ok(())
}

fn assert_rejected_without_write<T>(
    op: &str,
    out: &mut Tensor,
    sentinel: &[f64],
    result: tenferro_tensor::Result<T>,
) -> TR<()> {
    let err = result.map(|_| ()).expect_err(op);
    assert!(
        matches!(err.kind(), ErrorKind::Validation(_)),
        "{op}: {err}"
    );
    assert_eq!(
        out.as_slice::<f64>()?,
        sentinel,
        "{op} modified the destination"
    );
    Ok(())
}

#[test]
fn structural_into_rejects_undeclared_modes_and_invalid_shapes_before_writing() -> TR<()> {
    let mut e = CpuEngine::serial();
    let input = Tensor::from_vec_col_major(vec![2, 2], data(4))?;
    let sentinel = [7.5_f64, -3.25, 1.0, 4.0];
    let config = PadConfig {
        edge_padding_low: vec![1, 0],
        edge_padding_high: vec![0, 0],
        interior_padding: vec![0, 0],
    };
    let pad_shape = vec![3, 2];

    // Undeclared accumulate / scaled modes are Unsupported and non-writing.
    for label in ["accumulate", "scaled"] {
        for (name, shape, call) in [
            ("tril_into", vec![2, 2], 0usize),
            ("triu_into", vec![2, 2], 1),
            ("extract_diag_into", vec![2], 2),
            ("embed_diag_into", vec![2, 2, 2], 3),
            ("pad_into", pad_shape.clone(), 4),
            ("concatenate_into", vec![2, 4], 5),
        ] {
            let len: usize = shape.iter().product();
            let mut out = Tensor::from_vec_col_major(shape.clone(), vec![7.5_f64; len])?;
            let before = out.as_slice::<f64>()?.to_vec();
            let dest = if label == "accumulate" {
                Dest::accumulate(&mut out)
            } else {
                Dest::scaled(&mut out, 2.0_f64, 0.0_f64)
            };
            let result = match call {
                0 => input.tril_into(0, &mut e, dest),
                1 => input.triu_into(0, &mut e, dest),
                2 => input.extract_diag_into(0, 1, &mut e, dest),
                3 => input.embed_diag_into(0, 1, &mut e, dest),
                4 => input.pad_into(config.clone(), &mut e, dest),
                _ => Tensor::concatenate_into(&[&input, &input], -1, &mut e, dest),
            };
            let err = result.expect_err(name);
            assert_eq!(err.kind(), ErrorKind::Unsupported, "{name} {label}: {err}");
            assert_eq!(out.as_slice::<f64>()?, before.as_slice());
        }
    }

    // Wrong destination shape is rejected before the copy writes anything.
    for (name, shape, call) in [
        ("tril_into", vec![2, 3], 0usize),
        ("triu_into", vec![2, 3], 1),
        ("extract_diag_into", vec![3], 2),
        ("embed_diag_into", vec![2, 2], 3),
        ("pad_into", vec![2, 2], 4),
        ("concatenate_into", vec![2, 3], 5),
    ] {
        let len: usize = shape.iter().product();
        let mut out = Tensor::from_vec_col_major(shape.clone(), vec![9.25_f64; len])?;
        let before = out.as_slice::<f64>()?.to_vec();
        let result = match call {
            0 => input.tril_into(0, &mut e, Dest::overwrite(&mut out)),
            1 => input.triu_into(0, &mut e, Dest::overwrite(&mut out)),
            2 => input.extract_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            3 => input.embed_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            4 => input.pad_into(config.clone(), &mut e, Dest::overwrite(&mut out)),
            _ => Tensor::concatenate_into(&[&input, &input], -1, &mut e, Dest::overwrite(&mut out)),
        };
        assert_rejected_without_write(name, &mut out, &before, result)?;
    }

    // Wrong destination dtype is rejected before writing for every entry.
    for (name, shape, call) in [
        ("tril_into", vec![2, 2], 0usize),
        ("triu_into", vec![2, 2], 1),
        ("extract_diag_into", vec![2], 2),
        ("embed_diag_into", vec![2, 2, 2], 3),
        ("pad_into", pad_shape.clone(), 4),
        ("concatenate_into", vec![2, 4], 5),
    ] {
        let len: usize = shape.iter().product();
        let mut out = Tensor::from_vec_col_major(shape.clone(), vec![3.5_f32; len])?;
        let before = out.as_slice::<f32>()?.to_vec();
        let result = match call {
            0 => input.tril_into(0, &mut e, Dest::overwrite(&mut out)),
            1 => input.triu_into(0, &mut e, Dest::overwrite(&mut out)),
            2 => input.extract_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            3 => input.embed_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            4 => input.pad_into(config.clone(), &mut e, Dest::overwrite(&mut out)),
            _ => Tensor::concatenate_into(&[&input, &input], -1, &mut e, Dest::overwrite(&mut out)),
        };
        let err = result.expect_err(name);
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{name}: {err}"
        );
        assert_eq!(
            out.as_slice::<f32>()?,
            before.as_slice(),
            "{name} modified destination"
        );
    }

    // Invalid input dimensions/configuration are rejected before writing.
    {
        let rank1 = Tensor::from_vec_col_major(vec![3], data(3))?;
        let mut out = Tensor::from_vec_col_major(vec![3], vec![sentinel[0]; 3])?;
        let before = out.as_slice::<f64>()?.to_vec();
        let err = rank1
            .tril_into(0, &mut e, Dest::overwrite(&mut out))
            .expect_err("rank-1 tril_into");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out.as_slice::<f64>()?, before.as_slice());

        let mut out = Tensor::from_vec_col_major(vec![2], vec![sentinel[0]; 2])?;
        let before = out.as_slice::<f64>()?.to_vec();
        let err = input
            .extract_diag_into(0, 0, &mut e, Dest::overwrite(&mut out))
            .expect_err("duplicate diagonal axes");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out.as_slice::<f64>()?, before.as_slice());

        let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![sentinel[0]; 4])?;
        let before = out.as_slice::<f64>()?.to_vec();
        let bad_pad = PadConfig {
            edge_padding_low: vec![1],
            edge_padding_high: vec![0, 0],
            interior_padding: vec![0, 0],
        };
        let err = input
            .pad_into(bad_pad, &mut e, Dest::overwrite(&mut out))
            .expect_err("rank-mismatched pad config");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out.as_slice::<f64>()?, before.as_slice());

        let tall = Tensor::from_vec_col_major(vec![3, 2], data(6))?;
        let mut out = Tensor::from_vec_col_major(vec![2, 5], vec![sentinel[0]; 10])?;
        let before = out.as_slice::<f64>()?.to_vec();
        let err = Tensor::concatenate_into(&[&input, &tall], -1, &mut e, Dest::overwrite(&mut out))
            .expect_err("mismatched non-axis dimension");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out.as_slice::<f64>()?, before.as_slice());

        let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![sentinel[0]; 4])?;
        let before = out.as_slice::<f64>()?.to_vec();
        let err = Tensor::concatenate_into(&[], 0, &mut e, Dest::overwrite(&mut out))
            .expect_err("empty concatenate input list");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out.as_slice::<f64>()?, before.as_slice());
    }

    Ok(())
}

#[derive(Debug)]
struct SharedStorage {
    domain: AllocationDomainId,
    allocation: AllocationId,
    len: usize,
    read_only: bool,
}

impl BackendStorage<f64> for SharedStorage {
    fn backend_family(&self) -> &'static str {
        "test-device"
    }
    fn len(&self) -> usize {
        self.len
    }
    fn allocation_domain(&self) -> Option<AllocationDomainId> {
        Some(self.domain)
    }
    fn allocation_id(&self) -> Option<AllocationId> {
        Some(self.allocation)
    }
    fn is_read_only(&self) -> bool {
        self.read_only
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[test]
fn structural_into_rejects_destructive_aliasing_before_writing() -> TR<()> {
    use tenferro_tensor::{MemoryKind, Placement, StorageBuffer};

    let mut e = CpuEngine::serial();
    let domain = AllocationDomainId::fresh();
    let shared = AllocationId::from_backend_id(77);
    let other = AllocationId::from_backend_id(78);
    let placement = Placement {
        memory_kind: MemoryKind::Device,
        device: None,
        cpu_affinity: None,
    };
    let device_tensor =
        |shape: &[usize], allocation: AllocationId, read_only: bool| -> TR<Tensor> {
            let len = shape.iter().product::<usize>();
            Ok(Tensor::from_typed(
                TypedTensor::<f64>::from_buffer_col_major(
                    shape.to_vec(),
                    StorageBuffer::Backend(Box::new(SharedStorage {
                        domain,
                        allocation,
                        len,
                        read_only,
                    })),
                    placement.clone(),
                )?,
            ))
        };
    let input = device_tensor(&[2, 2], shared, false)?;
    let input2 = device_tensor(&[2, 2], other, false)?;
    let config = PadConfig {
        edge_padding_low: vec![1, 0],
        edge_padding_high: vec![0, 0],
        interior_padding: vec![0, 0],
    };

    for (name, dest_shape, call) in [
        ("tril_into", vec![2, 2], 0usize),
        ("triu_into", vec![2, 2], 1),
        ("extract_diag_into", vec![2], 2),
        ("embed_diag_into", vec![2, 2], 3),
        ("pad_into", vec![3, 2], 4),
        ("concatenate_into", vec![2, 4], 5),
    ] {
        let mut out = device_tensor(&dest_shape, shared, false)?;
        let result = match call {
            0 => input.tril_into(0, &mut e, Dest::overwrite(&mut out)),
            1 => input.triu_into(0, &mut e, Dest::overwrite(&mut out)),
            2 => input.extract_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            3 => input.embed_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            4 => input.pad_into(config.clone(), &mut e, Dest::overwrite(&mut out)),
            _ => {
                Tensor::concatenate_into(&[&input, &input2], -1, &mut e, Dest::overwrite(&mut out))
            }
        };
        let err = result.expect_err(name);
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{name}: {err}"
        );
        assert!(
            err.to_string().contains("overlaps"),
            "{name} should report overlapping storage: {err}"
        );
    }
    Ok(())
}

#[test]
fn structural_into_refuses_read_only_destination_before_writing() -> TR<()> {
    use tenferro_tensor::{MemoryKind, Placement, StorageBuffer};

    let mut e = CpuEngine::serial();
    let placement = Placement {
        memory_kind: MemoryKind::Device,
        device: None,
        cpu_affinity: None,
    };
    let input = Tensor::from_vec_col_major(vec![2, 2], data(4))?;
    let config = PadConfig {
        edge_padding_low: vec![1, 0],
        edge_padding_high: vec![0, 0],
        interior_padding: vec![0, 0],
    };
    for (name, shape, call) in [
        ("tril_into", vec![2, 2], 0usize),
        ("triu_into", vec![2, 2], 1),
        ("extract_diag_into", vec![2], 2),
        ("embed_diag_into", vec![2, 2, 2], 3),
        ("pad_into", vec![3, 2], 4),
        ("concatenate_into", vec![2, 4], 5),
    ] {
        let len: usize = shape.iter().product();
        let mut out = Tensor::from_typed(TypedTensor::<f64>::from_buffer_col_major(
            shape,
            StorageBuffer::Backend(Box::new(SharedStorage {
                domain: AllocationDomainId::fresh(),
                allocation: AllocationId::from_backend_id(91),
                len,
                read_only: true,
            })),
            placement.clone(),
        )?);
        let result = match call {
            0 => input.tril_into(0, &mut e, Dest::overwrite(&mut out)),
            1 => input.triu_into(0, &mut e, Dest::overwrite(&mut out)),
            2 => input.extract_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            3 => input.embed_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            4 => input.pad_into(config.clone(), &mut e, Dest::overwrite(&mut out)),
            _ => Tensor::concatenate_into(&[&input, &input], -1, &mut e, Dest::overwrite(&mut out)),
        };
        let err = result.expect_err(name);
        assert!(
            matches!(err, tenferro_tensor::Error::ReadOnlyStorage { op } if op == name),
            "{name}: {err}"
        );
    }
    Ok(())
}

#[test]
fn structural_into_rejects_placement_mismatch_before_writing() -> TR<()> {
    let mut e = CpuEngine::serial();
    let input = Tensor::from_vec_col_major(vec![2, 2], data(4))?;
    let config = PadConfig {
        edge_padding_low: vec![1, 0],
        edge_padding_high: vec![0, 0],
        interior_padding: vec![0, 0],
    };
    let pinned = tenferro_tensor::Placement {
        memory_kind: tenferro_tensor::MemoryKind::PinnedHost,
        device: None,
        cpu_affinity: None,
    };
    for (name, shape, call) in [
        ("tril_into", vec![2, 2], 0usize),
        ("triu_into", vec![2, 2], 1),
        ("extract_diag_into", vec![2], 2),
        ("embed_diag_into", vec![2, 2, 2], 3),
        ("pad_into", vec![3, 2], 4),
        ("concatenate_into", vec![2, 4], 5),
    ] {
        let len: usize = shape.iter().product();
        let mut typed = TypedTensor::<f64>::from_vec_col_major(shape, vec![9.25_f64; len])?;
        typed.set_placement(pinned.clone())?;
        let mut out = Tensor::from_typed(typed);
        let before = out.as_slice::<f64>()?.to_vec();
        let result = match call {
            0 => input.tril_into(0, &mut e, Dest::overwrite(&mut out)),
            1 => input.triu_into(0, &mut e, Dest::overwrite(&mut out)),
            2 => input.extract_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            3 => input.embed_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            4 => input.pad_into(config.clone(), &mut e, Dest::overwrite(&mut out)),
            _ => Tensor::concatenate_into(&[&input, &input], -1, &mut e, Dest::overwrite(&mut out)),
        };
        let err = result.expect_err(name);
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{name}: {err}"
        );
        assert!(err.to_string().contains("placement"), "{name}: {err}");
        assert_eq!(
            out.as_slice::<f64>()?,
            before.as_slice(),
            "{name} modified destination"
        );
    }
    Ok(())
}

#[test]
fn structural_into_typed_refuses_read_only_destination_before_writing() -> TR<()> {
    use tenferro_tensor::{MemoryKind, Placement, StorageBuffer};

    let mut e = CpuEngine::serial();
    let placement = Placement {
        memory_kind: MemoryKind::Device,
        device: None,
        cpu_affinity: None,
    };
    let make = |shape: &[usize], read_only: bool, id: u64| -> TR<TypedTensor<f64>> {
        let len: usize = shape.iter().product();
        Ok(TypedTensor::<f64>::from_buffer_col_major(
            shape.to_vec(),
            StorageBuffer::Backend(Box::new(SharedStorage {
                domain: AllocationDomainId::fresh(),
                allocation: AllocationId::from_backend_id(id),
                len,
                read_only,
            })),
            placement.clone(),
        )?)
    };
    let input = make(&[2, 2], false, 90)?;
    let config = PadConfig {
        edge_padding_low: vec![1, 0],
        edge_padding_high: vec![0, 0],
        interior_padding: vec![0, 0],
    };
    for (name, shape, call) in [
        ("tril_into", vec![2, 2], 0usize),
        ("triu_into", vec![2, 2], 1),
        ("extract_diag_into", vec![2], 2),
        ("embed_diag_into", vec![2, 2, 2], 3),
        ("pad_into", vec![3, 2], 4),
        ("concatenate_into", vec![2, 4], 5),
    ] {
        let mut out = make(&shape, true, 91)?;
        let result = match call {
            0 => input.tril_into(0, &mut e, Dest::overwrite(&mut out)),
            1 => input.triu_into(0, &mut e, Dest::overwrite(&mut out)),
            2 => input.extract_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            3 => input.embed_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            4 => input.pad_into(config.clone(), &mut e, Dest::overwrite(&mut out)),
            _ => TypedTensor::<f64>::concatenate_into(
                &[&input, &input],
                -1,
                &mut e,
                Dest::overwrite(&mut out),
            ),
        };
        let err = result.expect_err(name);
        assert!(
            matches!(err, tenferro_tensor::Error::ReadOnlyStorage { op } if op == name),
            "{name}: {err}"
        );
    }
    Ok(())
}

#[test]
fn structural_into_typed_rejects_placement_mismatch_before_writing() -> TR<()> {
    let mut e = CpuEngine::serial();
    let input = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], data(4))?;
    let config = PadConfig {
        edge_padding_low: vec![1, 0],
        edge_padding_high: vec![0, 0],
        interior_padding: vec![0, 0],
    };
    let pinned = tenferro_tensor::Placement {
        memory_kind: tenferro_tensor::MemoryKind::PinnedHost,
        device: None,
        cpu_affinity: None,
    };
    for (name, shape, call) in [
        ("tril_into", vec![2, 2], 0usize),
        ("triu_into", vec![2, 2], 1),
        ("extract_diag_into", vec![2], 2),
        ("embed_diag_into", vec![2, 2, 2], 3),
        ("pad_into", vec![3, 2], 4),
        ("concatenate_into", vec![2, 4], 5),
    ] {
        let len: usize = shape.iter().product();
        let mut out = TypedTensor::<f64>::from_vec_col_major(shape, vec![9.25_f64; len])?;
        out.set_placement(pinned.clone())?;
        let before = out.as_slice()?.to_vec();
        let result = match call {
            0 => input.tril_into(0, &mut e, Dest::overwrite(&mut out)),
            1 => input.triu_into(0, &mut e, Dest::overwrite(&mut out)),
            2 => input.extract_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            3 => input.embed_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            4 => input.pad_into(config.clone(), &mut e, Dest::overwrite(&mut out)),
            _ => TypedTensor::<f64>::concatenate_into(
                &[&input, &input],
                -1,
                &mut e,
                Dest::overwrite(&mut out),
            ),
        };
        let err = result.expect_err(name);
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{name}: {err}"
        );
        assert!(err.to_string().contains("placement"), "{name}: {err}");
        assert_eq!(
            out.as_slice()?,
            before.as_slice(),
            "{name} modified destination"
        );
    }
    Ok(())
}

#[test]
fn structural_into_typed_rejects_invalid_requests_before_writing() -> TR<()> {
    use tenferro_tensor::{MemoryKind, Placement, StorageBuffer};

    let mut e = CpuEngine::serial();
    let input = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], data(4))?;
    let config = PadConfig {
        edge_padding_low: vec![1, 0],
        edge_padding_high: vec![0, 0],
        interior_padding: vec![0, 0],
    };
    let pad_shape = vec![3, 2];

    // Undeclared accumulate / scaled modes are Unsupported and non-writing.
    for label in ["accumulate", "scaled"] {
        for (name, shape, call) in [
            ("tril_into", vec![2, 2], 0usize),
            ("triu_into", vec![2, 2], 1),
            ("extract_diag_into", vec![2], 2),
            ("embed_diag_into", vec![2, 2, 2], 3),
            ("pad_into", pad_shape.clone(), 4),
            ("concatenate_into", vec![2, 4], 5),
        ] {
            let len: usize = shape.iter().product();
            let mut out = TypedTensor::<f64>::from_vec_col_major(shape, vec![7.5_f64; len])?;
            let before = out.as_slice()?.to_vec();
            let dest = if label == "accumulate" {
                Dest::accumulate(&mut out)
            } else {
                Dest::scaled(&mut out, 2.0_f64, 0.0_f64)
            };
            let result = match call {
                0 => input.tril_into(0, &mut e, dest),
                1 => input.triu_into(0, &mut e, dest),
                2 => input.extract_diag_into(0, 1, &mut e, dest),
                3 => input.embed_diag_into(0, 1, &mut e, dest),
                4 => input.pad_into(config.clone(), &mut e, dest),
                _ => TypedTensor::<f64>::concatenate_into(&[&input, &input], -1, &mut e, dest),
            };
            let err = result.expect_err(name);
            assert_eq!(err.kind(), ErrorKind::Unsupported, "{name} {label}: {err}");
            assert_eq!(out.as_slice()?, before.as_slice());
        }
    }

    // Wrong destination shape is rejected before the copy writes anything.
    for (name, shape, call) in [
        ("tril_into", vec![2, 3], 0usize),
        ("triu_into", vec![2, 3], 1),
        ("extract_diag_into", vec![3], 2),
        ("embed_diag_into", vec![2, 2], 3),
        ("pad_into", vec![2, 2], 4),
        ("concatenate_into", vec![2, 3], 5),
    ] {
        let len: usize = shape.iter().product();
        let mut out = TypedTensor::<f64>::from_vec_col_major(shape, vec![9.25_f64; len])?;
        let before = out.as_slice()?.to_vec();
        let result = match call {
            0 => input.tril_into(0, &mut e, Dest::overwrite(&mut out)),
            1 => input.triu_into(0, &mut e, Dest::overwrite(&mut out)),
            2 => input.extract_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            3 => input.embed_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
            4 => input.pad_into(config.clone(), &mut e, Dest::overwrite(&mut out)),
            _ => TypedTensor::<f64>::concatenate_into(
                &[&input, &input],
                -1,
                &mut e,
                Dest::overwrite(&mut out),
            ),
        };
        let err = result.expect_err(name);
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{name}: {err}"
        );
        assert_eq!(
            out.as_slice()?,
            before.as_slice(),
            "{name} modified destination"
        );
    }

    // Invalid input dimensions/configuration are rejected before writing.
    {
        let rank1 = TypedTensor::<f64>::from_vec_col_major(vec![3], data(3))?;
        let mut out = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![99.5_f64; 3])?;
        let before = out.as_slice()?.to_vec();
        let err = rank1
            .tril_into(0, &mut e, Dest::overwrite(&mut out))
            .expect_err("rank-1 tril_into");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out.as_slice()?, before.as_slice());

        let mut out = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![99.5_f64; 2])?;
        let before = out.as_slice()?.to_vec();
        let err = input
            .extract_diag_into(0, 0, &mut e, Dest::overwrite(&mut out))
            .expect_err("duplicate diagonal axes");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out.as_slice()?, before.as_slice());

        let mut out = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![99.5_f64; 4])?;
        let before = out.as_slice()?.to_vec();
        let bad_pad = PadConfig {
            edge_padding_low: vec![1],
            edge_padding_high: vec![0, 0],
            interior_padding: vec![0, 0],
        };
        let err = input
            .pad_into(bad_pad, &mut e, Dest::overwrite(&mut out))
            .expect_err("rank-mismatched pad config");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out.as_slice()?, before.as_slice());

        let tall = TypedTensor::<f64>::from_vec_col_major(vec![3, 2], data(6))?;
        let mut out = TypedTensor::<f64>::from_vec_col_major(vec![2, 5], vec![99.5_f64; 10])?;
        let before = out.as_slice()?.to_vec();
        let err = TypedTensor::<f64>::concatenate_into(
            &[&input, &tall],
            -1,
            &mut e,
            Dest::overwrite(&mut out),
        )
        .expect_err("mismatched non-axis dimension");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out.as_slice()?, before.as_slice());

        let mut out = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![99.5_f64; 4])?;
        let before = out.as_slice()?.to_vec();
        let err = TypedTensor::<f64>::concatenate_into(&[], 0, &mut e, Dest::overwrite(&mut out))
            .expect_err("empty concatenate input list");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out.as_slice()?, before.as_slice());
    }

    // Destructive aliasing between typed device input and destination is rejected.
    {
        let domain = AllocationDomainId::fresh();
        let shared = AllocationId::from_backend_id(77);
        let other = AllocationId::from_backend_id(78);
        let placement = Placement {
            memory_kind: MemoryKind::Device,
            device: None,
            cpu_affinity: None,
        };
        let device_tensor = |shape: &[usize], allocation: AllocationId| -> TR<TypedTensor<f64>> {
            let len = shape.iter().product::<usize>();
            Ok(TypedTensor::<f64>::from_buffer_col_major(
                shape.to_vec(),
                StorageBuffer::Backend(Box::new(SharedStorage {
                    domain,
                    allocation,
                    len,
                    read_only: false,
                })),
                placement.clone(),
            )?)
        };
        let device_input = device_tensor(&[2, 2], shared)?;
        let device_input2 = device_tensor(&[2, 2], other)?;
        for (name, dest_shape, call) in [
            ("tril_into", vec![2, 2], 0usize),
            ("triu_into", vec![2, 2], 1),
            ("extract_diag_into", vec![2], 2),
            ("embed_diag_into", vec![2, 2], 3),
            ("pad_into", vec![3, 2], 4),
            ("concatenate_into", vec![2, 4], 5),
        ] {
            let mut out = device_tensor(&dest_shape, shared)?;
            let result = match call {
                0 => device_input.tril_into(0, &mut e, Dest::overwrite(&mut out)),
                1 => device_input.triu_into(0, &mut e, Dest::overwrite(&mut out)),
                2 => device_input.extract_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
                3 => device_input.embed_diag_into(0, 1, &mut e, Dest::overwrite(&mut out)),
                4 => device_input.pad_into(config.clone(), &mut e, Dest::overwrite(&mut out)),
                _ => TypedTensor::<f64>::concatenate_into(
                    &[&device_input, &device_input2],
                    -1,
                    &mut e,
                    Dest::overwrite(&mut out),
                ),
            };
            let err = result.expect_err(name);
            assert!(
                matches!(err.kind(), ErrorKind::Validation(_)),
                "{name}: {err}"
            );
            assert!(
                err.to_string().contains("overlaps"),
                "{name} should report overlapping storage: {err}"
            );
        }
    }
    Ok(())
}

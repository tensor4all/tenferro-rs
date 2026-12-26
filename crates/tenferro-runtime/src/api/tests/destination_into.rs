//! Shared destination validation and sentinel cases for the existing
//! concrete overwrite methods (#3351).
//!
//! The same reusable cases run across all six existing core overwrite methods
//! (`add_into`, `sub_into`, `mul_into`, `div_into`, `neg_into`, `conj_into`)
//! through typed and erased writers.

use std::collections::HashSet;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    AllocationDomainId, AllocationId, BackendStorage, Dest, ErrorKind, MemoryKind, Placement,
    StorageBuffer, Tensor, TensorViewMut, TensorWrite, TypedTensor, TypedTensorViewMut,
    TypedTensorWrite,
};

use crate::CoreOps;

type TR<T> = Result<T, Box<dyn std::error::Error>>;

const GUARD: f64 = 99.5;

fn base() -> TR<TypedTensor<f64>> {
    Ok(TypedTensor::from_vec_col_major(
        vec![2, 3],
        vec![0.5, -1.25, 2.0, 0.75, 3.5, -0.25],
    )?)
}

fn bits(t: &Tensor) -> TR<Vec<u64>> {
    let mut out: Vec<u64> = t.shape().iter().map(|&d| d as u64).collect();
    out.push(u64::MAX);
    out.extend(t.as_slice::<f64>()?.iter().map(|x| x.to_bits()));
    Ok(out)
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

#[derive(Clone, Copy, Debug)]
enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Conj,
}

const OPS: [Op; 6] = [Op::Add, Op::Sub, Op::Mul, Op::Div, Op::Neg, Op::Conj];

impl Op {
    fn name(self) -> &'static str {
        match self {
            Op::Add => "add_into",
            Op::Sub => "sub_into",
            Op::Mul => "mul_into",
            Op::Div => "div_into",
            Op::Neg => "neg_into",
            Op::Conj => "conj_into",
        }
    }

    fn want_erased(self, a: &Tensor, b: &Tensor, e: &mut CpuEngine) -> TR<Tensor> {
        Ok(match self {
            Op::Add => a.add(b, e)?,
            Op::Sub => a.sub(b, e)?,
            Op::Mul => a.mul(b, e)?,
            Op::Div => a.div(b, e)?,
            Op::Neg => a.neg(e)?,
            Op::Conj => a.conj(e)?,
        })
    }

    fn run_typed(
        self,
        a: &TypedTensor<f64>,
        b: &TypedTensor<f64>,
        e: &mut CpuEngine,
        dest: Dest<TypedTensorWrite<'_, f64>>,
    ) -> tenferro_tensor::Result<()> {
        match self {
            Op::Add => a.add_into(b, e, dest),
            Op::Sub => a.sub_into(b, e, dest),
            Op::Mul => a.mul_into(b, e, dest),
            Op::Div => a.div_into(b, e, dest),
            Op::Neg => a.neg_into(e, dest),
            Op::Conj => a.conj_into(e, dest),
        }
    }

    fn run_erased(
        self,
        a: &Tensor,
        b: &Tensor,
        e: &mut CpuEngine,
        dest: Dest<TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        match self {
            Op::Add => a.add_into(b, e, dest),
            Op::Sub => a.sub_into(b, e, dest),
            Op::Mul => a.mul_into(b, e, dest),
            Op::Div => a.div_into(b, e, dest),
            Op::Neg => a.neg_into(e, dest),
            Op::Conj => a.conj_into(e, dest),
        }
    }
}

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
    strides: &[isize],
    offset: isize,
    storage_len: usize,
    expected: &[f64],
    run: impl FnOnce(TypedTensorViewMut<'_, f64>) -> tenferro_tensor::Result<()>,
) -> TR<()> {
    let mut storage = vec![GUARD; storage_len];
    let mut logical = Vec::new();
    visit_col_major(shape, &mut |index| {
        let mut physical = offset;
        for (&i, &stride) in index.iter().zip(strides) {
            physical += i as isize * stride;
        }
        storage[physical as usize] = f64::NAN;
        logical.push(physical as usize);
    });
    {
        let view = TypedTensorViewMut::<f64>::from_slice(shape, strides, offset, &mut storage)?;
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

#[test]
fn compact_nan_poisoned_overwrite_matches_allocating_for_all_six() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = base()?;
    let b =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![-0.5, 4.0, -3.0, 2.0, -1.0, 5.0])?;
    let a_erased = Tensor::from_typed(a.duplicate()?);
    let b_erased = Tensor::from_typed(b.duplicate()?);
    for op in OPS {
        let want = op.want_erased(&a_erased, &b_erased, &mut e)?;
        for poison in [f64::NAN, -0.0, f64::INFINITY] {
            let mut out_t = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![poison; 6])?;
            op.run_typed(&a, &b, &mut e, Dest::overwrite(&mut out_t))?;
            assert_eq!(
                bits(&Tensor::from_typed(out_t))?,
                bits(&want)?,
                "{} typed poison {poison}",
                op.name()
            );
            let mut out_e = Tensor::from_vec_col_major(vec![2, 3], vec![poison; 6])?;
            op.run_erased(&a_erased, &b_erased, &mut e, Dest::overwrite(&mut out_e))?;
            assert_eq!(
                bits(&out_e)?,
                bits(&want)?,
                "{} erased poison {poison}",
                op.name()
            );
        }
    }
    Ok(())
}

#[test]
fn guarded_strided_offset_and_signed_destinations_for_all_six() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = base()?;
    let b =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![-0.5, 4.0, -3.0, 2.0, -1.0, 5.0])?;
    let a_erased = Tensor::from_typed(a.duplicate()?);
    let b_erased = Tensor::from_typed(b.duplicate()?);
    let shape = [2usize, 3];
    let (strided, offset, len) = guarded_layout(&shape);
    let signed = [1isize, -2];
    let signed_offset = 6isize;
    // Genuinely transposed layouts (`|s0| > |s1|`) for logical shape [2, 3],
    // both dense and signed, with guard elements around the mapped region.
    let transposed = [3isize, 1];
    let transposed_signed = [3isize, -1];
    let layouts: [(&str, &[isize], isize, usize); 4] = [
        ("strided", &strided, offset, len),
        ("signed", &signed, signed_offset, 12),
        ("transposed", &transposed, 1, 8),
        ("transposed signed", &transposed_signed, 3, 8),
    ];
    for op in OPS {
        let want = op.want_erased(&a_erased, &b_erased, &mut e)?;
        let expected = want.as_slice::<f64>()?.to_vec();
        for &(label, strides, layout_offset, storage_len) in &layouts {
            let a = &a;
            let b = &b;
            with_guarded_dest(
                &shape,
                strides,
                layout_offset,
                storage_len,
                &expected,
                |view| op.run_typed(a, b, &mut e, Dest::overwrite(view)),
            )
            .map_err(|err| format!("{} typed {label}: {err}", op.name()))?;
            let a_erased = &a_erased;
            let b_erased = &b_erased;
            with_guarded_dest(
                &shape,
                strides,
                layout_offset,
                storage_len,
                &expected,
                |view| {
                    op.run_erased(
                        a_erased,
                        b_erased,
                        &mut e,
                        Dest::overwrite(TensorWrite::from_view(TensorViewMut::F64(view))),
                    )
                },
            )
            .map_err(|err| format!("{} erased {label}: {err}", op.name()))?;
        }
    }
    Ok(())
}

#[test]
fn empty_destinations_succeed_for_all_six() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = TypedTensor::<f64>::from_vec_col_major(vec![0, 3], Vec::<f64>::new())?;
    let b = TypedTensor::<f64>::from_vec_col_major(vec![0, 3], Vec::<f64>::new())?;
    let a_erased = Tensor::from_typed(a.duplicate()?);
    let b_erased = Tensor::from_typed(b.duplicate()?);
    for op in OPS {
        let mut out_t = TypedTensor::<f64>::from_vec_col_major(vec![0, 3], Vec::<f64>::new())?;
        op.run_typed(&a, &b, &mut e, Dest::overwrite(&mut out_t))?;
        let mut out_e = Tensor::from_vec_col_major(vec![0, 3], Vec::<f64>::new())?;
        op.run_erased(&a_erased, &b_erased, &mut e, Dest::overwrite(&mut out_e))?;
    }
    Ok(())
}

fn assert_validation_unchanged(
    result: tenferro_tensor::Result<()>,
    out: &Tensor,
    before: &[f64],
    context: &str,
) -> TR<()> {
    let err = result.expect_err(context);
    assert!(
        matches!(err.kind(), ErrorKind::Validation(_)),
        "{context}: {err}"
    );
    assert_eq!(out.as_slice::<f64>()?, before, "{context} wrote");
    Ok(())
}

#[test]
fn invalid_metadata_and_modes_are_rejected_before_writing() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = base()?;
    let b =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![-0.5, 4.0, -3.0, 2.0, -1.0, 5.0])?;
    let a_erased = Tensor::from_typed(a.duplicate()?);
    let b_erased = Tensor::from_typed(b.duplicate()?);
    let sentinel = [7.5_f64, -3.25, 1.0, 2.0, 3.0, 4.0];
    let pinned = Placement {
        memory_kind: MemoryKind::PinnedHost,
        device: None,
        cpu_affinity: None,
    };

    for op in OPS {
        // Unsupported destination modes leave the destination untouched.
        for label in ["accumulate", "scaled"] {
            let mut out = Tensor::from_vec_col_major(vec![2, 3], sentinel.to_vec())?;
            let before = out.as_slice::<f64>()?.to_vec();
            let dest = if label == "accumulate" {
                Dest::accumulate(&mut out)
            } else {
                Dest::scaled(&mut out, 2.0_f64, 0.0_f64)
            };
            let err = op
                .run_erased(&a_erased, &b_erased, &mut e, dest)
                .expect_err(label);
            assert_eq!(
                err.kind(),
                ErrorKind::Unsupported,
                "{} {label}: {err}",
                op.name()
            );
            assert_eq!(out.as_slice::<f64>()?, before.as_slice());

            let mut out_t = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], sentinel.to_vec())?;
            let before_t = out_t.host_data()?.to_vec();
            let dest_t = if label == "accumulate" {
                Dest::accumulate(&mut out_t)
            } else {
                Dest::scaled(&mut out_t, 2.0_f64, 0.0_f64)
            };
            let err = op.run_typed(&a, &b, &mut e, dest_t).expect_err(label);
            assert_eq!(
                err.kind(),
                ErrorKind::Unsupported,
                "{} typed {label}: {err}",
                op.name()
            );
            assert_eq!(out_t.host_data()?, before_t.as_slice());
        }

        // Wrong destination shape.
        let mut out = Tensor::from_vec_col_major(vec![3, 2], sentinel.to_vec())?;
        let before = out.as_slice::<f64>()?.to_vec();
        let result = op.run_erased(&a_erased, &b_erased, &mut e, Dest::overwrite(&mut out));
        assert_validation_unchanged(result, &out, &before, &format!("{} wrong shape", op.name()))?;

        // Wrong destination dtype through the erased writer.
        let mut out_f32 = Tensor::from_vec_col_major(vec![2, 3], vec![3.5_f32; 6])?;
        let before_f32 = out_f32.as_slice::<f32>()?.to_vec();
        let err = op
            .run_erased(&a_erased, &b_erased, &mut e, Dest::overwrite(&mut out_f32))
            .expect_err("wrong dtype");
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{} wrong dtype: {err}",
            op.name()
        );
        assert_eq!(out_f32.as_slice::<f32>()?, before_f32.as_slice());

        // Placement mismatch through the typed writer.
        let mut out_pinned = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], sentinel.to_vec())?;
        out_pinned.set_placement(pinned.clone())?;
        let before_pinned = out_pinned.host_data()?.to_vec();
        let err = op
            .run_typed(&a, &b, &mut e, Dest::overwrite(&mut out_pinned))
            .expect_err("placement mismatch");
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{} placement: {err}",
            op.name()
        );
        assert_eq!(out_pinned.host_data()?, before_pinned.as_slice());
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

fn device_tensor(
    shape: &[usize],
    domain: AllocationDomainId,
    allocation: AllocationId,
    read_only: bool,
) -> TR<Tensor> {
    let len = shape.iter().product::<usize>();
    let placement = Placement {
        memory_kind: MemoryKind::Device,
        device: None,
        cpu_affinity: None,
    };
    Ok(Tensor::from_typed(
        TypedTensor::<f64>::from_buffer_col_major(
            shape.to_vec(),
            StorageBuffer::Backend(Box::new(SharedStorage {
                domain,
                allocation,
                len,
                read_only,
            })),
            placement,
        )?,
    ))
}

#[test]
fn overlap_and_read_only_destinations_are_rejected_before_writing() -> TR<()> {
    let mut e = CpuEngine::serial();
    let domain = AllocationDomainId::fresh();
    let shared = AllocationId::from_backend_id(301);
    let other = AllocationId::from_backend_id(302);
    let shape = [2usize, 3];

    for op in OPS {
        let lhs = device_tensor(&shape, domain, shared, false)?;
        let rhs = device_tensor(&shape, domain, other, false)?;
        let mut out = device_tensor(&shape, domain, shared, false)?;
        let err = op
            .run_erased(&lhs, &rhs, &mut e, Dest::overwrite(&mut out))
            .expect_err("overlapping destination");
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{} overlap: {err}",
            op.name()
        );
        assert!(
            err.to_string().contains("overlaps"),
            "{} should report overlapping storage: {err}",
            op.name()
        );

        let mut out = device_tensor(&shape, domain, other, true)?;
        let err = op
            .run_erased(&lhs, &rhs, &mut e, Dest::overwrite(&mut out))
            .expect_err("read-only destination");
        assert!(
            matches!(err, tenferro_tensor::Error::ReadOnlyStorage { op: name } if name == op.name()),
            "{} read-only: {err}",
            op.name()
        );
    }
    Ok(())
}

#[test]
fn safe_constructors_reject_unsupported_overlap_and_reachable_range() -> TR<()> {
    let mut data = [0.0_f64; 4];
    // Two logical elements sharing one physical element.
    let overlap = TypedTensorViewMut::<f64>::from_slice(vec![2, 2], vec![1, 1], 0, &mut data);
    assert!(overlap.is_err());
    // Reachable range beyond the backing buffer.
    let out_of_range = TypedTensorViewMut::<f64>::from_slice(vec![2], vec![1], 3, &mut data);
    assert!(out_of_range.is_err());
    // A valid signed-stride view is accepted.
    let signed = TypedTensorViewMut::<f64>::from_slice(vec![2], vec![-1], 1, &mut data);
    assert!(signed.is_ok());
    Ok(())
}

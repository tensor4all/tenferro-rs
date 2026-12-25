//! Behavioral and validation tests for `CoreOps::matmul_into` and
//! `CoreOps::dot_general_into` (#3353).

use num_complex::{Complex32, Complex64};
use tenferro_cpu::{BufferPool, CpuEngine, Pool};
use tenferro_tensor::{
    AllocationDomainId, AllocationId, AsView, BackendStorage, BackendStorageHandle, CompareDir,
    Conj, ContractionScalar, DType, Dest, DotGeneralAccumulation, DotGeneralConfig,
    DotGeneralOptions, ElementwiseReadOp, Engine, ErrorKind, GatherConfig, MemoryKind, PadConfig,
    Placement, ScatterConfig, SliceConfig, StorageBuffer, StridedSliceSpec, Tensor, TensorAnalytic,
    TensorBuffer, TensorDeviceTransfer, TensorDot, TensorElementwise, TensorFusion, TensorIndexing,
    TensorRandom, TensorRead, TensorReduction, TensorScalar, TensorStructural, TensorViewMut,
    TensorWrite, TypedTensor,
};

use crate::CoreOps;

type TR<T> = Result<T, Box<dyn std::error::Error>>;

fn matmul_cfg() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1usize].into_iter().collect(),
        rhs_contracting_dims: [0usize].into_iter().collect(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    }
}

trait ContractionTestScalar:
    TensorScalar
    + Copy
    + PartialEq
    + std::fmt::Debug
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + Into<ContractionScalar>
{
    fn zero_val() -> Self;
    fn one_val() -> Self;
    fn from_pair(re: f64, im: f64) -> Self;
    fn poisons() -> [Self; 3];
    fn sample_alpha() -> Self;
    fn sample_beta() -> Self;
    fn abs_diff(self, other: Self) -> f64;
    fn tol() -> f64;
    fn make_view_mut<'a>(view: tenferro_tensor::TypedTensorViewMut<'a, Self>) -> TensorViewMut<'a>;
}

impl ContractionTestScalar for f32 {
    fn zero_val() -> Self {
        0.0
    }
    fn one_val() -> Self {
        1.0
    }
    fn from_pair(re: f64, _im: f64) -> Self {
        re as f32
    }
    fn poisons() -> [Self; 3] {
        [f32::NAN, -0.0, f32::INFINITY]
    }
    fn sample_alpha() -> Self {
        1.75
    }
    fn sample_beta() -> Self {
        -0.5
    }
    fn abs_diff(self, other: Self) -> f64 {
        f64::from((self - other).abs())
    }
    fn tol() -> f64 {
        1e-4
    }
    fn make_view_mut<'a>(view: tenferro_tensor::TypedTensorViewMut<'a, Self>) -> TensorViewMut<'a> {
        TensorViewMut::F32(view)
    }
}

impl ContractionTestScalar for f64 {
    fn zero_val() -> Self {
        0.0
    }
    fn one_val() -> Self {
        1.0
    }
    fn from_pair(re: f64, _im: f64) -> Self {
        re
    }
    fn poisons() -> [Self; 3] {
        [f64::NAN, -0.0, f64::INFINITY]
    }
    fn sample_alpha() -> Self {
        1.75
    }
    fn sample_beta() -> Self {
        -0.5
    }
    fn abs_diff(self, other: Self) -> f64 {
        (self - other).abs()
    }
    fn tol() -> f64 {
        1e-11
    }
    fn make_view_mut<'a>(view: tenferro_tensor::TypedTensorViewMut<'a, Self>) -> TensorViewMut<'a> {
        TensorViewMut::F64(view)
    }
}

impl ContractionTestScalar for Complex32 {
    fn zero_val() -> Self {
        Complex32::new(0.0, 0.0)
    }
    fn one_val() -> Self {
        Complex32::new(1.0, 0.0)
    }
    fn from_pair(re: f64, im: f64) -> Self {
        Complex32::new(re as f32, im as f32)
    }
    fn poisons() -> [Self; 3] {
        [
            Complex32::new(f32::NAN, f32::NAN),
            Complex32::new(-0.0, -0.0),
            Complex32::new(f32::INFINITY, f32::NEG_INFINITY),
        ]
    }
    fn sample_alpha() -> Self {
        Complex32::new(1.25, -0.75)
    }
    fn sample_beta() -> Self {
        Complex32::new(-0.5, 0.25)
    }
    fn abs_diff(self, other: Self) -> f64 {
        f64::from((self - other).norm())
    }
    fn tol() -> f64 {
        1e-4
    }
    fn make_view_mut<'a>(view: tenferro_tensor::TypedTensorViewMut<'a, Self>) -> TensorViewMut<'a> {
        TensorViewMut::C32(view)
    }
}

impl ContractionTestScalar for Complex64 {
    fn zero_val() -> Self {
        Complex64::new(0.0, 0.0)
    }
    fn one_val() -> Self {
        Complex64::new(1.0, 0.0)
    }
    fn from_pair(re: f64, im: f64) -> Self {
        Complex64::new(re, im)
    }
    fn poisons() -> [Self; 3] {
        [
            Complex64::new(f64::NAN, f64::NAN),
            Complex64::new(-0.0, -0.0),
            Complex64::new(f64::INFINITY, f64::NEG_INFINITY),
        ]
    }
    fn sample_alpha() -> Self {
        Complex64::new(1.25, -0.75)
    }
    fn sample_beta() -> Self {
        Complex64::new(-0.5, 0.25)
    }
    fn abs_diff(self, other: Self) -> f64 {
        (self - other).norm()
    }
    fn tol() -> f64 {
        1e-11
    }
    fn make_view_mut<'a>(view: tenferro_tensor::TypedTensorViewMut<'a, Self>) -> TensorViewMut<'a> {
        TensorViewMut::C64(view)
    }
}

fn fill_data<T: ContractionTestScalar>(len: usize, seed: usize) -> Vec<T> {
    (0..len)
        .map(|i| {
            let x = ((i * 7 + seed * 13) % 19) as f64 * 0.25 - 2.0;
            let y = ((i * 11 + seed * 5) % 17) as f64 * 0.25 - 1.75;
            T::from_pair(x, y)
        })
        .collect()
}

fn assert_slice_close<T: ContractionTestScalar>(actual: &[T], expected: &[T], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = got.abs_diff(want);
        assert!(
            diff <= T::tol(),
            "{label}[{idx}]: got {got:?}, want {want:?}, diff {diff}"
        );
    }
}

fn combine_ref<T: ContractionTestScalar>(
    dot: &[T],
    init: &[T],
    alpha: T,
    beta: T,
    beta_is_zero: bool,
) -> Vec<T> {
    dot.iter()
        .zip(init.iter())
        .map(|(&d, &c)| {
            if beta_is_zero {
                alpha * d
            } else {
                alpha * d + beta * c
            }
        })
        .collect()
}

fn check_all_modes_for_dtype<T: ContractionTestScalar>() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a_typed = TypedTensor::<T>::from_vec_col_major(vec![3, 4], fill_data(12, 1))?;
    let b_typed = TypedTensor::<T>::from_vec_col_major(vec![4, 2], fill_data(8, 2))?;
    let a_erased = Tensor::from_typed(a_typed.duplicate()?);
    let b_erased = Tensor::from_typed(b_typed.duplicate()?);

    let init_data = fill_data::<T>(6, 3);
    let ref_mm = a_typed.matmul(&b_typed, &mut e)?;
    let ref_slice = ref_mm.host_data()?;

    let alpha = T::sample_alpha();
    let beta = T::sample_beta();
    let zero = T::zero_val();
    let one = T::one_val();

    // 1. Overwrite (poisoned destination must never be read)
    for poison in T::poisons() {
        let mut out_t = TypedTensor::<T>::from_vec_col_major(vec![3, 2], vec![poison; 6])?;
        a_typed.matmul_into(&b_typed, &mut e, Dest::overwrite(&mut out_t))?;
        assert_slice_close(out_t.host_data()?, ref_slice, "matmul_into typed overwrite");

        let mut out_e = Tensor::from_vec_col_major(vec![3, 2], vec![poison; 6])?;
        a_erased.matmul_into(&b_erased, &mut e, Dest::overwrite(&mut out_e))?;
        assert_slice_close(
            out_e.as_slice::<T>()?,
            ref_slice,
            "matmul_into erased overwrite",
        );

        let mut out_dt = TypedTensor::<T>::from_vec_col_major(vec![3, 2], vec![poison; 6])?;
        a_typed.dot_general_into(
            &b_typed,
            matmul_cfg(),
            &DotGeneralOptions::default(),
            &mut e,
            Dest::overwrite(&mut out_dt),
        )?;
        assert_slice_close(
            out_dt.host_data()?,
            ref_slice,
            "dot_general_into typed overwrite",
        );

        let mut out_de = Tensor::from_vec_col_major(vec![3, 2], vec![poison; 6])?;
        a_erased.dot_general_into(
            &b_erased,
            matmul_cfg(),
            &DotGeneralOptions::default(),
            &mut e,
            Dest::overwrite(&mut out_de),
        )?;
        assert_slice_close(
            out_de.as_slice::<T>()?,
            ref_slice,
            "dot_general_into erased overwrite",
        );
    }

    // 2. Accumulate (beta = 1, alpha = 1)
    let want_accum = combine_ref(ref_slice, &init_data, one, one, false);
    let mut out_t = TypedTensor::<T>::from_vec_col_major(vec![3, 2], init_data.clone())?;
    a_typed.matmul_into(&b_typed, &mut e, Dest::accumulate(&mut out_t))?;
    assert_slice_close(
        out_t.host_data()?,
        &want_accum,
        "matmul_into typed accumulate",
    );

    let mut out_e = Tensor::from_vec_col_major(vec![3, 2], init_data.clone())?;
    a_erased.matmul_into(&b_erased, &mut e, Dest::accumulate(&mut out_e))?;
    assert_slice_close(
        out_e.as_slice::<T>()?,
        &want_accum,
        "matmul_into erased accumulate",
    );

    let mut out_dt = TypedTensor::<T>::from_vec_col_major(vec![3, 2], init_data.clone())?;
    a_typed.dot_general_into(
        &b_typed,
        matmul_cfg(),
        &DotGeneralOptions::default(),
        &mut e,
        Dest::accumulate(&mut out_dt),
    )?;
    assert_slice_close(
        out_dt.host_data()?,
        &want_accum,
        "dot_general_into typed accumulate",
    );

    let mut out_de = Tensor::from_vec_col_major(vec![3, 2], init_data.clone())?;
    a_erased.dot_general_into(
        &b_erased,
        matmul_cfg(),
        &DotGeneralOptions::default(),
        &mut e,
        Dest::accumulate(&mut out_de),
    )?;
    assert_slice_close(
        out_de.as_slice::<T>()?,
        &want_accum,
        "dot_general_into erased accumulate",
    );

    // 3. Scaled with beta = 0 (poisoned destination must never be read)
    let want_beta0 = combine_ref(ref_slice, &init_data, alpha, zero, true);
    for poison in T::poisons() {
        let mut out_t = TypedTensor::<T>::from_vec_col_major(vec![3, 2], vec![poison; 6])?;
        a_typed.matmul_into(&b_typed, &mut e, Dest::scaled(&mut out_t, alpha, zero))?;
        assert_slice_close(
            out_t.host_data()?,
            &want_beta0,
            "matmul_into typed scaled beta=0",
        );

        let mut out_de = Tensor::from_vec_col_major(vec![3, 2], vec![poison; 6])?;
        a_erased.dot_general_into(
            &b_erased,
            matmul_cfg(),
            &DotGeneralOptions::default(),
            &mut e,
            Dest::scaled(&mut out_de, alpha, zero),
        )?;
        assert_slice_close(
            out_de.as_slice::<T>()?,
            &want_beta0,
            "dot_general_into erased scaled beta=0",
        );
    }

    // 4. Scaled with beta = 1
    let want_beta1 = combine_ref(ref_slice, &init_data, alpha, one, false);
    let mut out_t = TypedTensor::<T>::from_vec_col_major(vec![3, 2], init_data.clone())?;
    a_typed.matmul_into(&b_typed, &mut e, Dest::scaled(&mut out_t, alpha, one))?;
    assert_slice_close(
        out_t.host_data()?,
        &want_beta1,
        "matmul_into typed scaled beta=1",
    );

    let mut out_de = Tensor::from_vec_col_major(vec![3, 2], init_data.clone())?;
    a_erased.dot_general_into(
        &b_erased,
        matmul_cfg(),
        &DotGeneralOptions::default(),
        &mut e,
        Dest::scaled(&mut out_de, alpha, one),
    )?;
    assert_slice_close(
        out_de.as_slice::<T>()?,
        &want_beta1,
        "dot_general_into erased scaled beta=1",
    );

    // 5. Scaled with general alpha and beta
    let want_general = combine_ref(ref_slice, &init_data, alpha, beta, false);
    let mut out_t = TypedTensor::<T>::from_vec_col_major(vec![3, 2], init_data.clone())?;
    a_typed.matmul_into(&b_typed, &mut e, Dest::scaled(&mut out_t, alpha, beta))?;
    assert_slice_close(
        out_t.host_data()?,
        &want_general,
        "matmul_into typed scaled general",
    );

    let mut out_e = Tensor::from_vec_col_major(vec![3, 2], init_data.clone())?;
    a_erased.matmul_into(&b_erased, &mut e, Dest::scaled(&mut out_e, alpha, beta))?;
    assert_slice_close(
        out_e.as_slice::<T>()?,
        &want_general,
        "matmul_into erased scaled general",
    );

    // 6. Borrowed view inputs (transposed views) in both representations
    let a_src = TypedTensor::<T>::from_vec_col_major(vec![4, 3], fill_data(12, 7))?;
    let b_src = TypedTensor::<T>::from_vec_col_major(vec![2, 4], fill_data(8, 8))?;
    let a_view = a_src.as_view().transpose_view([1, 0])?;
    let b_view = b_src.as_view().transpose_view([1, 0])?;
    let ref_view = a_view.matmul(&b_view, &mut e)?;
    let want_view = combine_ref(ref_view.host_data()?, &init_data, alpha, beta, false);

    let mut out_tv = TypedTensor::<T>::from_vec_col_major(vec![3, 2], init_data.clone())?;
    a_view.matmul_into(&b_view, &mut e, Dest::scaled(&mut out_tv, alpha, beta))?;
    assert_slice_close(
        out_tv.host_data()?,
        &want_view,
        "matmul_into typed view inputs",
    );

    let mut out_ev = Tensor::from_vec_col_major(vec![3, 2], init_data.clone())?;
    let a_read = a_view.as_read();
    let b_read = b_view.as_read();
    a_read.dot_general_into(
        &b_read,
        matmul_cfg(),
        &DotGeneralOptions::default(),
        &mut e,
        Dest::scaled(&mut out_ev, alpha, beta),
    )?;
    assert_slice_close(
        out_ev.as_slice::<T>()?,
        &want_view,
        "dot_general_into erased view inputs",
    );

    // 7. Conjugation combinations (no / left / right / both) with all modes
    for (lhs_c, rhs_c) in [
        (Conj::No, Conj::No),
        (Conj::Yes, Conj::No),
        (Conj::No, Conj::Yes),
        (Conj::Yes, Conj::Yes),
    ] {
        let opts = DotGeneralOptions::default().lhs(lhs_c).rhs(rhs_c);
        let ref_conj = a_erased.dot_general_with(&b_erased, matmul_cfg(), &opts, &mut e)?;
        let want_conj = combine_ref(ref_conj.as_slice::<T>()?, &init_data, alpha, beta, false);

        let mut out_conj = Tensor::from_vec_col_major(vec![3, 2], init_data.clone())?;
        a_erased.dot_general_into(
            &b_erased,
            matmul_cfg(),
            &opts,
            &mut e,
            Dest::scaled(&mut out_conj, alpha, beta),
        )?;
        assert_slice_close(
            out_conj.as_slice::<T>()?,
            &want_conj,
            &format!("dot_general_into conj ({lhs_c:?}, {rhs_c:?}) scaled"),
        );

        let mut out_conj_ow =
            TypedTensor::<T>::from_vec_col_major(vec![3, 2], vec![T::poisons()[0]; 6])?;
        a_typed.dot_general_into(
            &b_typed,
            matmul_cfg(),
            &opts,
            &mut e,
            Dest::overwrite(&mut out_conj_ow),
        )?;
        assert_slice_close(
            out_conj_ow.host_data()?,
            ref_conj.as_slice::<T>()?,
            &format!("dot_general_into conj ({lhs_c:?}, {rhs_c:?}) overwrite"),
        );
    }

    Ok(())
}

#[test]
fn matmul_and_dot_general_into_match_allocating_for_all_float_and_complex_dtypes() -> TR<()> {
    check_all_modes_for_dtype::<f32>()?;
    check_all_modes_for_dtype::<f64>()?;
    check_all_modes_for_dtype::<Complex32>()?;
    check_all_modes_for_dtype::<Complex64>()?;
    Ok(())
}

fn check_strided_output_for_dtype<T: ContractionTestScalar>() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a_typed = TypedTensor::<T>::from_vec_col_major(vec![2, 3], fill_data(6, 11))?;
    let b_typed = TypedTensor::<T>::from_vec_col_major(vec![3, 2], fill_data(6, 12))?;
    let ref_dot = a_typed.matmul(&b_typed, &mut e)?;
    let ref_slice = ref_dot.host_data()?;
    let alpha = T::sample_alpha();
    let beta = T::sample_beta();
    let guard = T::from_pair(99.5, -42.25);

    // 4x5 host parent buffer; target 2x2 sub-view at rows 1..3 (step 1), cols 1..5 (step 2).
    let mut parent = TypedTensor::<T>::from_vec_col_major(vec![4, 5], vec![guard; 20])?;
    let slice_specs = [
        StridedSliceSpec::new(1, Some(3), 1),
        StridedSliceSpec::new(1, Some(5), 2),
    ];
    let init_vals = fill_data::<T>(4, 15);

    // Populate target slice with poison, test overwrite + guard preservation.
    {
        let mut parent_view = parent.as_view_mut();
        let mut sub = parent_view.slice_view(&slice_specs)?;
        for col in 0..2 {
            for row in 0..2 {
                *sub.get_mut(&[row, col]).ok_or("sub index")? = T::poisons()[0];
            }
        }
        a_typed.matmul_into(&b_typed, &mut e, Dest::overwrite(sub))?;
    }
    for col in 0..5 {
        for row in 0..4 {
            let val = *parent.as_view().get(&[row, col]).ok_or("parent index")?;
            if (row == 1 || row == 2) && (col == 1 || col == 3) {
                let r = row - 1;
                let c = (col - 1) / 2;
                let want = ref_slice[r + c * 2];
                assert!(
                    val.abs_diff(want) <= T::tol(),
                    "strided typed overwrite mismatch at ({row}, {col}): got {val:?}, want {want:?}"
                );
            } else {
                assert_eq!(val, guard, "guard element ({row}, {col}) modified");
            }
        }
    }

    // Populate target slice with init_vals, test erased strided Scaled update + guard preservation.
    {
        let mut parent_view = parent.as_view_mut();
        let mut sub = parent_view.slice_view(&slice_specs)?;
        for col in 0..2 {
            for row in 0..2 {
                *sub.get_mut(&[row, col]).ok_or("sub index")? = init_vals[row + col * 2];
            }
        }
        let a_e = Tensor::from_typed(a_typed.duplicate()?);
        let b_e = Tensor::from_typed(b_typed.duplicate()?);
        let erased_sub = T::make_view_mut(sub);
        a_e.dot_general_into(
            &b_e,
            matmul_cfg(),
            &DotGeneralOptions::default(),
            &mut e,
            Dest::scaled(erased_sub, alpha, beta),
        )?;
    }
    let want_scaled = combine_ref(ref_slice, &init_vals, alpha, beta, false);
    for col in 0..5 {
        for row in 0..4 {
            let val = *parent.as_view().get(&[row, col]).ok_or("parent index")?;
            if (row == 1 || row == 2) && (col == 1 || col == 3) {
                let r = row - 1;
                let c = (col - 1) / 2;
                let want = want_scaled[r + c * 2];
                assert!(
                    val.abs_diff(want) <= T::tol(),
                    "strided erased scaled mismatch at ({row}, {col}): got {val:?}, want {want:?}"
                );
            } else {
                assert_eq!(
                    val, guard,
                    "guard element ({row}, {col}) modified on scaled"
                );
            }
        }
    }

    // Transposed destination view (shape [2, 2] stored row-major via transpose_view([1, 0])).
    let mut trans_parent = TypedTensor::<T>::from_vec_col_major(vec![2, 2], init_vals.clone())?;
    let trans_init = {
        let v = trans_parent.as_view().transpose_view([1, 0])?;
        vec![
            *v.get(&[0, 0]).ok_or("t00")?,
            *v.get(&[1, 0]).ok_or("t10")?,
            *v.get(&[0, 1]).ok_or("t01")?,
            *v.get(&[1, 1]).ok_or("t11")?,
        ]
    };
    {
        let trans_view = trans_parent.as_view_mut();
        let sub_t = trans_view.transpose_view([1, 0])?;
        a_typed.matmul_into(&b_typed, &mut e, Dest::accumulate(sub_t))?;
    }
    let want_t = combine_ref(ref_slice, &trans_init, T::one_val(), T::one_val(), false);
    let view_t = trans_parent.as_view().transpose_view([1, 0])?;
    for col in 0..2 {
        for row in 0..2 {
            let got = *view_t.get(&[row, col]).ok_or("t check")?;
            let want = want_t[row + col * 2];
            assert!(
                got.abs_diff(want) <= T::tol(),
                "transposed dest mismatch at ({row}, {col}): got {got:?}, want {want:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn matmul_and_dot_general_into_write_strided_and_transposed_destinations() -> TR<()> {
    check_strided_output_for_dtype::<f32>()?;
    check_strided_output_for_dtype::<f64>()?;
    check_strided_output_for_dtype::<Complex32>()?;
    check_strided_output_for_dtype::<Complex64>()?;
    Ok(())
}

fn check_zero_k_for_dtype<T: ContractionTestScalar>() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = TypedTensor::<T>::from_vec_col_major(vec![2, 0], Vec::new())?;
    let b = TypedTensor::<T>::from_vec_col_major(vec![0, 3], Vec::new())?;
    let zeros = vec![T::zero_val(); 6];
    let init = fill_data::<T>(6, 21);
    let alpha = T::sample_alpha();
    let beta = T::sample_beta();

    // Overwrite on NaN-poisoned destination -> all zeros.
    let mut out_ow = TypedTensor::<T>::from_vec_col_major(vec![2, 3], vec![T::poisons()[0]; 6])?;
    a.matmul_into(&b, &mut e, Dest::overwrite(&mut out_ow))?;
    assert_slice_close(out_ow.host_data()?, &zeros, "zero K overwrite");

    // Accumulate on finite destination -> unchanged.
    let mut out_acc = TypedTensor::<T>::from_vec_col_major(vec![2, 3], init.clone())?;
    a.dot_general_into(
        &b,
        matmul_cfg(),
        &DotGeneralOptions::default(),
        &mut e,
        Dest::accumulate(&mut out_acc),
    )?;
    assert_slice_close(out_acc.host_data()?, &init, "zero K accumulate");

    // Scaled with beta = 0 on NaN-poisoned destination -> all zeros.
    let mut out_b0 = TypedTensor::<T>::from_vec_col_major(vec![2, 3], vec![T::poisons()[0]; 6])?;
    a.dot_general_into(
        &b,
        matmul_cfg(),
        &DotGeneralOptions::default(),
        &mut e,
        Dest::scaled(&mut out_b0, alpha, T::zero_val()),
    )?;
    assert_slice_close(out_b0.host_data()?, &zeros, "zero K scaled beta=0");

    // Scaled with general beta -> beta * init.
    let want_scaled: Vec<T> = init.iter().map(|&c| beta * c).collect();
    let mut out_sc = TypedTensor::<T>::from_vec_col_major(vec![2, 3], init)?;
    a.matmul_into(&b, &mut e, Dest::scaled(&mut out_sc, alpha, beta))?;
    assert_slice_close(out_sc.host_data()?, &want_scaled, "zero K scaled general");

    // Zero free dimension (empty output) succeeds cleanly.
    let a_empty = TypedTensor::<T>::from_vec_col_major(vec![0, 3], Vec::new())?;
    let b_nonempty = TypedTensor::<T>::from_vec_col_major(vec![3, 2], fill_data(6, 22))?;
    let mut out_empty = TypedTensor::<T>::from_vec_col_major(vec![0, 2], Vec::new())?;
    a_empty.matmul_into(&b_nonempty, &mut e, Dest::overwrite(&mut out_empty))?;
    assert!(out_empty.host_data()?.is_empty());

    Ok(())
}

#[test]
fn matmul_and_dot_general_into_handle_zero_k_and_empty_outputs() -> TR<()> {
    check_zero_k_for_dtype::<f32>()?;
    check_zero_k_for_dtype::<f64>()?;
    check_zero_k_for_dtype::<Complex32>()?;
    check_zero_k_for_dtype::<Complex64>()?;
    Ok(())
}

#[test]
fn real_blocked_matmul_and_complex_blocked_hermitian_update_with_short_final_tile() -> TR<()> {
    let mut e = CpuEngine::serial();

    // Real blocked matrix product: C <- alpha * A * B + beta * C with K = 10 tiled as [0..4, 4..8, 8..10].
    let (m, k, n) = (5usize, 10usize, 4usize);
    let a_real = TypedTensor::<f64>::from_vec_col_major(vec![m, k], fill_data(m * k, 31))?;
    let b_real = TypedTensor::<f64>::from_vec_col_major(vec![k, n], fill_data(k * n, 32))?;
    let c0_real = fill_data::<f64>(m * n, 33);
    let alpha_r = 1.5_f64;
    let beta_r = -0.25_f64;

    let ref_real = a_real.matmul(&b_real, &mut e)?;
    let want_real = combine_ref(ref_real.host_data()?, &c0_real, alpha_r, beta_r, false);

    let mut c_real = TypedTensor::<f64>::from_vec_col_major(vec![m, n], c0_real)?;
    for (tile_idx, (start, stop)) in [(0usize, 4usize), (4, 8), (8, 10)].into_iter().enumerate() {
        let a_tile = a_real.as_view().slice_view(&[
            StridedSliceSpec::all(),
            StridedSliceSpec::new(start as isize, Some(stop as isize), 1),
        ])?;
        let b_tile = b_real.as_view().slice_view(&[
            StridedSliceSpec::new(start as isize, Some(stop as isize), 1),
            StridedSliceSpec::all(),
        ])?;
        let tile_beta = if tile_idx == 0 { beta_r } else { 1.0_f64 };
        a_tile.matmul_into(
            &b_tile,
            &mut e,
            Dest::scaled(&mut c_real, alpha_r, tile_beta),
        )?;
    }
    assert_slice_close(
        c_real.host_data()?,
        &want_real,
        "real blocked matmul_into with final short tile",
    );

    // Complex blocked C <- alpha * A^H * B + beta * C with multiple updates and final short tile.
    // A has shape [K, M] = [10, 5], B has shape [K, N] = [10, 4], C has shape [M, N] = [5, 4].
    // Contracting axis 0 of A (conjugated) with axis 0 of B computes A^H * B.
    let ah_cfg = DotGeneralConfig {
        lhs_contracting_dims: [0usize].into_iter().collect(),
        rhs_contracting_dims: [0usize].into_iter().collect(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    let ah_opts = DotGeneralOptions::default().lhs(Conj::Yes);

    let a_c64 = TypedTensor::<Complex64>::from_vec_col_major(vec![k, m], fill_data(k * m, 41))?;
    let b_c64 = TypedTensor::<Complex64>::from_vec_col_major(vec![k, n], fill_data(k * n, 42))?;
    let c0_c64 = fill_data::<Complex64>(m * n, 43);
    let alpha_c = Complex64::new(0.75, -1.25);
    let beta_c = Complex64::new(-0.5, 0.5);

    let ref_c64 = a_c64.dot_general_with(&b_c64, ah_cfg.clone(), &ah_opts, &mut e)?;
    let want_c64 = combine_ref(ref_c64.host_data()?, &c0_c64, alpha_c, beta_c, false);

    let mut c_c64 = TypedTensor::<Complex64>::from_vec_col_major(vec![m, n], c0_c64)?;
    for (tile_idx, (start, stop)) in [(0usize, 4usize), (4, 8), (8, 10)].into_iter().enumerate() {
        let a_tile = a_c64.as_view().slice_view(&[
            StridedSliceSpec::new(start as isize, Some(stop as isize), 1),
            StridedSliceSpec::all(),
        ])?;
        let b_tile = b_c64.as_view().slice_view(&[
            StridedSliceSpec::new(start as isize, Some(stop as isize), 1),
            StridedSliceSpec::all(),
        ])?;
        let tile_beta = if tile_idx == 0 {
            beta_c
        } else {
            Complex64::new(1.0, 0.0)
        };
        a_tile.dot_general_into(
            &b_tile,
            ah_cfg.clone(),
            &ah_opts,
            &mut e,
            Dest::scaled(&mut c_c64, alpha_c, tile_beta),
        )?;
    }
    assert_slice_close(
        c_c64.host_data()?,
        &want_c64,
        "complex blocked C = alpha A^H B + beta C with final short tile",
    );

    // Same blocked Hermitian update on the erased face with Complex32.
    let a_c32 = TypedTensor::<Complex32>::from_vec_col_major(vec![k, m], fill_data(k * m, 51))?;
    let b_c32 = TypedTensor::<Complex32>::from_vec_col_major(vec![k, n], fill_data(k * n, 52))?;
    let c0_c32 = fill_data::<Complex32>(m * n, 53);
    let alpha_c32 = Complex32::new(1.25, 0.5);
    let beta_c32 = Complex32::new(0.25, -0.75);
    let ref_c32 = a_c32.dot_general_with(&b_c32, ah_cfg.clone(), &ah_opts, &mut e)?;
    let want_c32 = combine_ref(ref_c32.host_data()?, &c0_c32, alpha_c32, beta_c32, false);

    let mut c_c32 = Tensor::from_vec_col_major(vec![m, n], c0_c32)?;
    for (tile_idx, (start, stop)) in [(0usize, 3usize), (3, 6), (6, 9), (9, 10)]
        .into_iter()
        .enumerate()
    {
        let a_tile = a_c32.as_view().slice_view(&[
            StridedSliceSpec::new(start as isize, Some(stop as isize), 1),
            StridedSliceSpec::all(),
        ])?;
        let b_tile = b_c32.as_view().slice_view(&[
            StridedSliceSpec::new(start as isize, Some(stop as isize), 1),
            StridedSliceSpec::all(),
        ])?;
        let tile_beta = if tile_idx == 0 {
            beta_c32
        } else {
            Complex32::new(1.0, 0.0)
        };
        a_tile.as_read().dot_general_into(
            &b_tile.as_read(),
            ah_cfg.clone(),
            &ah_opts,
            &mut e,
            Dest::scaled(&mut c_c32, alpha_c32, tile_beta),
        )?;
    }
    assert_slice_close(
        c_c32.as_slice::<Complex32>()?,
        &want_c32,
        "erased Complex32 blocked A^H B with final short tile of length 1",
    );

    Ok(())
}

#[test]
fn dot_general_into_covers_batched_multi_free_and_multi_contracting_axes() -> TR<()> {
    let mut e = CpuEngine::serial();

    // Multiple free axes (lhs: [0, 2] -> [2, 3], rhs: [2, 4] -> [2, 3]),
    // multiple contracting axes (lhs: [1, 4] -> [4, 2], rhs: [3, 0] -> [4, 2]),
    // and multiple batch axes (lhs: [3, 5] -> [2, 3], rhs: [1, 5] -> [2, 3]).
    // Output shape: [lhs_free..., rhs_free..., batch...] = [2, 3, 2, 3, 2, 3].
    let lhs_shape = vec![2, 4, 3, 2, 2, 3];
    let rhs_shape = vec![2, 2, 2, 4, 3, 3];
    let out_shape = vec![2, 3, 2, 3, 2, 3];
    let lhs_len: usize = lhs_shape.iter().product();
    let rhs_len: usize = rhs_shape.iter().product();
    let out_len: usize = out_shape.iter().product();

    let cfg = DotGeneralConfig {
        lhs_contracting_dims: [1usize, 4].into_iter().collect(),
        rhs_contracting_dims: [3usize, 0].into_iter().collect(),
        lhs_batch_dims: [3usize, 5].into_iter().collect(),
        rhs_batch_dims: [1usize, 5].into_iter().collect(),
    };
    let opts = DotGeneralOptions::default().lhs(Conj::Yes).rhs(Conj::No);

    let lhs = Tensor::from_vec_col_major(lhs_shape, fill_data::<Complex64>(lhs_len, 61))?;
    let rhs = Tensor::from_vec_col_major(rhs_shape, fill_data::<Complex64>(rhs_len, 62))?;
    let init = fill_data::<Complex64>(out_len, 63);
    let alpha = Complex64::new(0.5, 1.0);
    let beta = Complex64::new(-1.0, 0.25);

    let ref_out = lhs.dot_general_with(&rhs, cfg.clone(), &opts, &mut e)?;
    assert_eq!(ref_out.shape(), out_shape.as_slice());

    let mut out_ow = Tensor::from_vec_col_major(
        out_shape.clone(),
        vec![Complex64::new(f64::NAN, f64::NAN); out_len],
    )?;
    lhs.dot_general_into(
        &rhs,
        cfg.clone(),
        &opts,
        &mut e,
        Dest::overwrite(&mut out_ow),
    )?;
    assert_slice_close(
        out_ow.as_slice::<Complex64>()?,
        ref_out.as_slice::<Complex64>()?,
        "multi-axis batched overwrite",
    );

    let want_sc = combine_ref(ref_out.as_slice::<Complex64>()?, &init, alpha, beta, false);
    let mut out_sc = Tensor::from_vec_col_major(out_shape, init)?;
    lhs.dot_general_into(
        &rhs,
        cfg,
        &opts,
        &mut e,
        Dest::scaled(&mut out_sc, alpha, beta),
    )?;
    assert_slice_close(
        out_sc.as_slice::<Complex64>()?,
        &want_sc,
        "multi-axis batched scaled",
    );

    // Scalar (rank-0) output (all axes contracted) and outer product (no contracting axes).
    let u = TypedTensor::<f64>::from_vec_col_major(vec![4], fill_data(4, 71))?;
    let v = TypedTensor::<f64>::from_vec_col_major(vec![4], fill_data(4, 72))?;
    let inner_cfg = DotGeneralConfig {
        lhs_contracting_dims: [0usize].into_iter().collect(),
        rhs_contracting_dims: [0usize].into_iter().collect(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    let ref_inner = u.dot_general(&v, inner_cfg.clone(), &mut e)?;
    let mut out_inner = TypedTensor::<f64>::from_vec_col_major(vec![], vec![5.0_f64])?;
    u.dot_general_into(
        &v,
        inner_cfg,
        &DotGeneralOptions::default(),
        &mut e,
        Dest::accumulate(&mut out_inner),
    )?;
    assert_slice_close(
        out_inner.host_data()?,
        &[ref_inner.host_data()?[0] + 5.0],
        "rank-0 scalar accumulate",
    );

    let outer_cfg = DotGeneralConfig {
        lhs_contracting_dims: Default::default(),
        rhs_contracting_dims: Default::default(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    let ref_outer = u.dot_general(&v, outer_cfg.clone(), &mut e)?;
    let mut out_outer = TypedTensor::<f64>::from_vec_col_major(vec![4, 4], vec![f64::NAN; 16])?;
    u.dot_general_into(
        &v,
        outer_cfg,
        &DotGeneralOptions::default(),
        &mut e,
        Dest::overwrite(&mut out_outer),
    )?;
    assert_slice_close(
        out_outer.host_data()?,
        ref_outer.host_data()?,
        "outer product overwrite",
    );

    Ok(())
}

#[test]
fn matmul_and_dot_general_into_reject_invalid_and_unsupported_cases_before_writing() -> TR<()> {
    let mut e = CpuEngine::serial();

    // 1. Non-contraction dtypes (i32, i64, bool) fail before touching the destination.
    {
        let a = Tensor::from_vec_col_major(vec![2, 2], vec![1_i32, 2, 3, 4])?;
        let sentinel = vec![41_i32, 42, 43, 44];
        let mut out = Tensor::from_vec_col_major(vec![2, 2], sentinel.clone())?;
        let err = a
            .matmul_into(&a, &mut e, Dest::overwrite(&mut out))
            .expect_err("i32 matmul_into overwrite");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out.as_slice::<i32>()?, sentinel.as_slice());

        let err = a
            .dot_general_into(
                &a,
                matmul_cfg(),
                &DotGeneralOptions::default(),
                &mut e,
                Dest::accumulate(&mut out),
            )
            .expect_err("i32 dot_general_into accumulate");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out.as_slice::<i32>()?, sentinel.as_slice());

        let b_bool = Tensor::from_vec_col_major(vec![2, 2], vec![true, false, true, false])?;
        let sentinel_bool = vec![false, true, false, true];
        let mut out_bool = Tensor::from_vec_col_major(vec![2, 2], sentinel_bool.clone())?;
        let err = b_bool
            .matmul_into(&b_bool, &mut e, Dest::overwrite(&mut out_bool))
            .expect_err("bool matmul_into");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out_bool.as_slice::<bool>()?, sentinel_bool.as_slice());
    }

    // 2. Operand / destination dtype mismatch and Dest::Scaled scalar dtype mismatch.
    {
        let a_f64 = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
        let b_f32 = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f32, 2.0, 3.0, 4.0])?;
        let sentinel = vec![7.0_f64, 8.0, 9.0, 10.0];
        let mut out_f64 = Tensor::from_vec_col_major(vec![2, 2], sentinel.clone())?;

        let err = a_f64
            .matmul_into(&b_f32, &mut e, Dest::overwrite(&mut out_f64))
            .expect_err("lhs/rhs dtype mismatch");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out_f64.as_slice::<f64>()?, sentinel.as_slice());

        let sentinel_f32 = vec![5.0_f32, 6.0, 7.0, 8.0];
        let mut out_f32 = Tensor::from_vec_col_major(vec![2, 2], sentinel_f32.clone())?;
        let err = a_f64
            .matmul_into(&a_f64, &mut e, Dest::overwrite(&mut out_f32))
            .expect_err("out dtype mismatch");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out_f32.as_slice::<f32>()?, sentinel_f32.as_slice());

        let err = a_f64
            .matmul_into(&a_f64, &mut e, Dest::scaled(&mut out_f64, 2.0_f32, 1.0_f64))
            .expect_err("alpha dtype mismatch");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out_f64.as_slice::<f64>()?, sentinel.as_slice());

        let err = a_f64
            .dot_general_into(
                &a_f64,
                matmul_cfg(),
                &DotGeneralOptions::default(),
                &mut e,
                Dest::scaled(&mut out_f64, 2.0_f64, 1.0_f32),
            )
            .expect_err("beta dtype mismatch");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out_f64.as_slice::<f64>()?, sentinel.as_slice());
    }

    // 3. Unchanged matmul rank rules (rank 1 and rank 3 rejected) and shape mismatch.
    {
        let v = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
        let sentinel = vec![11.0_f64];
        let mut out_scalar = Tensor::from_vec_col_major(vec![], sentinel.clone())?;
        let err = v
            .matmul_into(&v, &mut e, Dest::overwrite(&mut out_scalar))
            .expect_err("rank-1 matmul_into rejected");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out_scalar.as_slice::<f64>()?, sentinel.as_slice());

        let b3 = Tensor::from_vec_col_major(vec![2, 2, 2], vec![1.0_f64; 8])?;
        let sentinel3 = vec![3.5_f64; 8];
        let mut out3 = Tensor::from_vec_col_major(vec![2, 2, 2], sentinel3.clone())?;
        let err = b3
            .matmul_into(&b3, &mut e, Dest::overwrite(&mut out3))
            .expect_err("rank-3 matmul_into rejected");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out3.as_slice::<f64>()?, sentinel3.as_slice());

        let a = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6])?;
        let b = Tensor::from_vec_col_major(vec![4, 2], vec![1.0_f64; 8])?;
        let sentinel2 = vec![9.25_f64; 4];
        let mut out2 = Tensor::from_vec_col_major(vec![2, 2], sentinel2.clone())?;
        let err = a
            .matmul_into(&b, &mut e, Dest::overwrite(&mut out2))
            .expect_err("contracted dim mismatch");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out2.as_slice::<f64>()?, sentinel2.as_slice());
    }

    // 4. dot_general_into invalid config and output shape mismatch.
    {
        let a = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6])?;
        let b = Tensor::from_vec_col_major(vec![3, 4], vec![1.0_f64; 12])?;
        let sentinel = vec![-7.5_f64; 8];
        let mut out_ok_shape = Tensor::from_vec_col_major(vec![2, 4], sentinel.clone())?;

        let bad_axis = DotGeneralConfig {
            lhs_contracting_dims: [5usize].into_iter().collect(),
            rhs_contracting_dims: [0usize].into_iter().collect(),
            lhs_batch_dims: Default::default(),
            rhs_batch_dims: Default::default(),
        };
        let err = a
            .dot_general_into(
                &b,
                bad_axis,
                &DotGeneralOptions::default(),
                &mut e,
                Dest::overwrite(&mut out_ok_shape),
            )
            .expect_err("out-of-bounds contracting axis");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out_ok_shape.as_slice::<f64>()?, sentinel.as_slice());

        let role_conflict = DotGeneralConfig {
            lhs_contracting_dims: [1usize].into_iter().collect(),
            rhs_contracting_dims: [0usize].into_iter().collect(),
            lhs_batch_dims: [1usize].into_iter().collect(),
            rhs_batch_dims: [0usize].into_iter().collect(),
        };
        let err = a
            .dot_general_into(
                &b,
                role_conflict,
                &DotGeneralOptions::default(),
                &mut e,
                Dest::overwrite(&mut out_ok_shape),
            )
            .expect_err("contracting/batch axis role conflict");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(out_ok_shape.as_slice::<f64>()?, sentinel.as_slice());

        let sentinel_wrong = vec![-3.0_f64; 9];
        let mut out_wrong_shape = Tensor::from_vec_col_major(vec![3, 3], sentinel_wrong.clone())?;
        let err = a
            .dot_general_into(
                &b,
                matmul_cfg(),
                &DotGeneralOptions::default(),
                &mut e,
                Dest::accumulate(&mut out_wrong_shape),
            )
            .expect_err("output shape mismatch");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(
            out_wrong_shape.as_slice::<f64>()?,
            sentinel_wrong.as_slice()
        );
    }

    // 5. Detectable overlapping backend storage and non-host placement on CpuEngine.
    {
        #[derive(Debug)]
        struct SharedTestStorage {
            domain: AllocationDomainId,
            allocation: AllocationId,
            len: usize,
        }
        impl BackendStorage<f64> for SharedTestStorage {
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
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        let domain = AllocationDomainId::fresh();
        let shared_alloc = AllocationId::from_backend_id(99);
        let other_alloc = AllocationId::from_backend_id(100);
        let device_placement = Placement {
            memory_kind: MemoryKind::Device,
            device: None,
            cpu_affinity: None,
        };
        let a_dev = Tensor::from_typed(TypedTensor::<f64>::from_buffer_col_major(
            vec![2, 2],
            StorageBuffer::Backend(Box::new(SharedTestStorage {
                domain,
                allocation: shared_alloc,
                len: 4,
            })),
            device_placement.clone(),
        )?);
        let b_dev = Tensor::from_typed(TypedTensor::<f64>::from_buffer_col_major(
            vec![2, 2],
            StorageBuffer::Backend(Box::new(SharedTestStorage {
                domain,
                allocation: other_alloc,
                len: 4,
            })),
            device_placement.clone(),
        )?);
        let mut out_overlap = Tensor::from_typed(TypedTensor::<f64>::from_buffer_col_major(
            vec![2, 2],
            StorageBuffer::Backend(Box::new(SharedTestStorage {
                domain,
                allocation: shared_alloc,
                len: 4,
            })),
            device_placement.clone(),
        )?);
        let err = a_dev
            .matmul_into(&b_dev, &mut e, Dest::overwrite(&mut out_overlap))
            .expect_err("overlapping backend allocation must be rejected");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert!(
            err.to_string().contains("overlaps"),
            "overlap error should mention overlap: {err}"
        );

        let a_host = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64; 4])?;
        let mut out_dev = Tensor::from_typed(TypedTensor::<f64>::from_buffer_col_major(
            vec![2, 2],
            StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(101, 4))),
            device_placement,
        )?);
        let err = a_host
            .matmul_into(&a_host, &mut e, Dest::overwrite(&mut out_dev))
            .expect_err("non-host output on CpuEngine rejected before write");
        assert_eq!(err.kind(), ErrorKind::RuntimeState, "{err}");
    }

    // 6. Provider that refuses contractions (lane engine) leaves destination untouched.
    {
        let pool = Pool::builder().threads(2).build()?;
        let mut engine = CpuEngine::new(pool);
        let mut lane_pools = [BufferPool::new()];
        let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
        let sentinel = vec![13.5_f64, -2.0, 4.25, 8.75];
        let results = engine.with_lanes(&[1], &mut lane_pools, |_, lane| {
            let mut out = Tensor::from_vec_col_major(vec![2, 2], sentinel.clone())?;
            let res = a.matmul_into(&a, lane, Dest::overwrite(&mut out));
            Ok::<_, tenferro_tensor::Error>((res, out))
        })?;
        let (res, out) = results.into_iter().next().ok_or("lane result")??;
        let err = res.expect_err("lane engine refuses contractions");
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
        assert_eq!(out.as_slice::<f64>()?, sentinel.as_slice());
    }

    Ok(())
}

#[test]
fn matmul_and_dot_general_into_dispatch_via_provider_dot_general_read_into_accum() -> TR<()> {
    struct SpyEngine {
        inner: CpuEngine,
        accum_calls: Vec<DotGeneralAccumulation>,
    }

    impl SpyEngine {
        fn new() -> Self {
            Self {
                inner: CpuEngine::serial(),
                accum_calls: Vec::new(),
            }
        }
    }

    macro_rules! unused_spy_methods {
        ($(fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)+) => {
            $(
                fn $name(&mut self, $($arg: $ty),*) -> $ret {
                    $(let _ = &$arg;)*
                    unreachable!(concat!(stringify!($name), " is not used by SpyEngine"))
                }
            )+
        };
    }

    impl TensorStructural for SpyEngine {
        unused_spy_methods! {
            fn cast_read(input: TensorRead<'_>, to: DType) -> tenferro_tensor::Result<Tensor>;
            fn extract_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize) -> tenferro_tensor::Result<Tensor>;
            fn embed_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize) -> tenferro_tensor::Result<Tensor>;
            fn tril_read(input: TensorRead<'_>, k: i64) -> tenferro_tensor::Result<Tensor>;
            fn triu_read(input: TensorRead<'_>, k: i64) -> tenferro_tensor::Result<Tensor>;
            fn transpose_read(input: TensorRead<'_>, perm: &[usize]) -> tenferro_tensor::Result<Tensor>;
            fn reshape_read(input: TensorRead<'_>, shape: &[usize]) -> tenferro_tensor::Result<Tensor>;
            fn broadcast_in_dim_read(input: TensorRead<'_>, shape: &[usize], dims: &[usize]) -> tenferro_tensor::Result<Tensor>;
        }
    }
    impl TensorElementwise for SpyEngine {
        fn elementwise_read_into(
            &mut self,
            op: ElementwiseReadOp,
            inputs: &[TensorRead<'_>],
            out: TensorWrite<'_>,
        ) -> tenferro_tensor::Result<()> {
            self.inner.elementwise_read_into(op, inputs, out)
        }
        unused_spy_methods! {
            fn add_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn sub_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn mul_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn div_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn maximum_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn minimum_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn neg_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn conj_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn abs_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn sign_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn compare_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>, dir: &CompareDir) -> tenferro_tensor::Result<Tensor>;
            fn select_read(pred: TensorRead<'_>, on_true: TensorRead<'_>, on_false: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn clamp_read(input: TensorRead<'_>, lower: TensorRead<'_>, upper: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        }
    }
    impl TensorRandom for SpyEngine {}
    impl TensorAnalytic for SpyEngine {
        unused_spy_methods! {
            fn exp_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn log_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn sin_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn cos_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn tanh_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn sqrt_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn rsqrt_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn pow_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn expm1_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn log1p_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn erf_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn erfc_read(input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn xlogy_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        }
    }
    impl TensorReduction for SpyEngine {
        unused_spy_methods! {
            fn reduce_sum_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
            fn reduce_prod_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
            fn reduce_max_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
            fn reduce_min_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
        }
    }
    impl TensorIndexing for SpyEngine {
        unused_spy_methods! {
            fn gather_read(operand: TensorRead<'_>, start_indices: TensorRead<'_>, config: &GatherConfig) -> tenferro_tensor::Result<Tensor>;
            fn scatter_read(operand: TensorRead<'_>, scatter_indices: TensorRead<'_>, updates: TensorRead<'_>, config: &ScatterConfig) -> tenferro_tensor::Result<Tensor>;
            fn slice_read(input: TensorRead<'_>, config: &SliceConfig) -> tenferro_tensor::Result<Tensor>;
            fn dynamic_slice_read(input: TensorRead<'_>, starts: TensorRead<'_>, sizes: &[usize]) -> tenferro_tensor::Result<Tensor>;
            fn dynamic_update_slice_read(input: TensorRead<'_>, update: TensorRead<'_>, starts: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn pad_read(input: TensorRead<'_>, config: &PadConfig) -> tenferro_tensor::Result<Tensor>;
            fn concatenate_read(inputs: &[TensorRead<'_>], axis: usize) -> tenferro_tensor::Result<Tensor>;
            fn reverse_read(input: TensorRead<'_>, axes: &[usize]) -> tenferro_tensor::Result<Tensor>;
        }
    }
    impl TensorDot for SpyEngine {
        fn dot_general_read(
            &mut self,
            lhs: TensorRead<'_>,
            rhs: TensorRead<'_>,
            config: &DotGeneralConfig,
        ) -> tenferro_tensor::Result<Tensor> {
            self.inner.dot_general_read(lhs, rhs, config)
        }
        fn dot_general_read_into_accum(
            &mut self,
            lhs: TensorRead<'_>,
            rhs: TensorRead<'_>,
            config: &DotGeneralConfig,
            accumulation: DotGeneralAccumulation,
            out: TensorWrite<'_>,
        ) -> tenferro_tensor::Result<()> {
            self.accum_calls.push(accumulation);
            self.inner
                .dot_general_read_into_accum(lhs, rhs, config, accumulation, out)
        }
    }
    impl tenferro_tensor::SessionCachedDot for SpyEngine {}
    impl TensorFusion for SpyEngine {}
    impl TensorBuffer for SpyEngine {}
    impl TensorDeviceTransfer for SpyEngine {
        unused_spy_methods! {
            fn download_to_host(tensor: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
            fn upload_host_tensor(tensor: TensorRead<'_>) -> tenferro_tensor::Result<Tensor>;
        }
    }
    impl Engine for SpyEngine {}

    let mut spy = SpyEngine::new();
    let a = Tensor::from_vec_col_major(vec![2, 2], fill_data::<Complex64>(4, 81))?;
    let b = Tensor::from_vec_col_major(vec![2, 2], fill_data::<Complex64>(4, 82))?;
    let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![Complex64::new(0.0, 0.0); 4])?;

    a.matmul_into(&b, &mut spy, Dest::overwrite(&mut out))?;
    a.dot_general_into(
        &b,
        matmul_cfg(),
        &DotGeneralOptions::default().lhs(Conj::Yes).rhs(Conj::No),
        &mut spy,
        Dest::scaled(
            &mut out,
            Complex64::new(2.0, -1.0),
            Complex64::new(0.5, 0.25),
        ),
    )?;

    assert_eq!(spy.accum_calls.len(), 2);
    assert_eq!(
        spy.accum_calls[0],
        DotGeneralAccumulation {
            lhs_conj: false,
            rhs_conj: false,
            alpha: ContractionScalar::C64(Complex64::new(1.0, 0.0)),
            beta: ContractionScalar::C64(Complex64::new(0.0, 0.0)),
        }
    );
    assert_eq!(
        spy.accum_calls[1],
        DotGeneralAccumulation {
            lhs_conj: true,
            rhs_conj: false,
            alpha: ContractionScalar::C64(Complex64::new(2.0, -1.0)),
            beta: ContractionScalar::C64(Complex64::new(0.5, 0.25)),
        }
    );
    Ok(())
}

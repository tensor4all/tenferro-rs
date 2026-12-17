//! Module-local tests for the reduction dispatch seams.

use super::{
    host_operand, norm_squared_read, reduce_abs_sum_read, reduce_axis_abs_sum, reduce_max,
    reduce_min, reduce_prod, reduce_prod_read, reduce_sum, reduce_sum_read, reduce_sum_squares,
};
use num_complex::{Complex32, Complex64};
use tenferro_tensor::{Tensor, TensorRead, TensorView, TypedTensor};
use threadteam::Exec;

fn tensor<T: tenferro_tensor::TensorScalar + Copy>(values: Vec<T>) -> Tensor {
    Tensor::from_vec_col_major(vec![values.len()], values).unwrap()
}

/// Every preset scalar reaches its own arm of the max and min tables, so the tables'
/// per-scalar bodies are exercised rather than only the float ones.
#[test]
fn reduce_max_and_min_cover_every_preset_scalar() {
    let cases = [
        tensor(vec![1.0_f32, 2.0]),
        tensor(vec![1.0_f64, 2.0]),
        tensor(vec![1_i32, 2]),
        tensor(vec![1_i64, 2]),
        tensor(vec![false, true]),
        tensor(vec![
            num_complex::Complex32::new(1.0, 0.0),
            num_complex::Complex32::new(2.0, 0.0),
        ]),
        tensor(vec![
            num_complex::Complex64::new(1.0, 0.0),
            num_complex::Complex64::new(2.0, 0.0),
        ]),
    ];
    for input in &cases {
        // Either the table computes the reduction or its refusal arm answers; both are
        // dispatch bodies this module owns.
        let _ = reduce_max(input, &[0], Exec::serial());
        let _ = reduce_min(input, &[0], Exec::serial());
    }
}

/// The owned-tensor route narrows to host storage once, and a caller-owned payload has
/// no preset-scalar host view: the refusal is a typed error naming the reduction, never a
/// panic. (This replaces the per-scalar `typed_input` lookup the host arms no longer need.)
#[test]
fn host_operand_refuses_an_external_payload_by_operation() {
    use tenferro_tensor::{DynRank, ErasedHostTensor, Host};
    let payload = ErasedHostTensor::new(
        TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1.0, 2.0])
            .unwrap(),
    );
    let tensor = Tensor::external(payload);
    let err = host_operand("reduce_sum", &tensor).unwrap_err();
    assert!(err.to_string().contains("reduce_sum"), "{err}");
    assert!(reduce_sum(&tensor, &[0], Exec::serial()).is_err());
}

/// The sum and product tables carry complex and integer arms that the float-only paths
/// never reach; calling them for every preset scalar exercises each dispatch body.
#[test]
fn reduce_sum_and_prod_cover_every_preset_scalar() {
    let cases = [
        tensor(vec![1.0_f32, 2.0]),
        tensor(vec![1.0_f64, 2.0]),
        tensor(vec![1_i32, 2]),
        tensor(vec![1_i64, 2]),
        tensor(vec![false, true]),
        tensor(vec![Complex32::new(1.0, 1.0), Complex32::new(2.0, 2.0)]),
        tensor(vec![Complex64::new(1.0, 1.0), Complex64::new(2.0, 2.0)]),
    ];
    for input in &cases {
        let _ = reduce_sum(input, &[0], Exec::serial());
        let _ = reduce_prod(input, &[0], Exec::serial());
    }
}

/// The read table carries one view arm per preset scalar. Passing a view-backed operand reaches those
/// arms without materializing, and the boolean view is refused with a typed refusal rather than a panic.
#[test]
fn reduce_sum_read_covers_every_preset_view() {
    let mut buffers = crate::buffer_pool::BufferPool::new();

    macro_rules! check {
        ($variant:ident, $scalar:ty, $values:expr, $supported:expr) => {{
            let owned = tensor::<$scalar>($values);
            let typed = owned
                .as_typed::<$scalar>()
                .expect("the tensor was built from this scalar")
                .as_view();
            let read = TensorRead::from_view(TensorView::$variant(typed));
            let result = reduce_sum_read(None, &mut buffers, read, &[0], Exec::serial());
            if $supported {
                assert!(result.is_ok(), "{} view must reduce", stringify!($scalar));
            } else {
                let error = result.expect_err("an unsupported view must be refused");
                assert!(!error.to_string().is_empty());
            }
        }};
    }

    check!(F32, f32, vec![1.0_f32, 2.0], true);
    check!(F64, f64, vec![1.0_f64, 2.0], true);
    check!(I32, i32, vec![1_i32, 2], true);
    check!(I64, i64, vec![1_i64, 2], true);
    check!(Bool, bool, vec![false, true], false);
    check!(
        C32,
        Complex32,
        vec![Complex32::new(1.0, 1.0), Complex32::new(2.0, 2.0)],
        true
    );
    check!(
        C64,
        Complex64,
        vec![Complex64::new(1.0, 1.0), Complex64::new(2.0, 2.0)],
        true
    );
}

/// The product read table carries a view arm per preset scalar, and the squared-norm and sum-of-squares
/// entries admit floating dtypes only, so their integer and boolean inputs are refusals rather than table
/// arms. The owned-tensor tests take neither path.
#[test]
fn reduction_read_tables_cover_views_and_sum_squares_refusals() {
    let mut buffers = crate::buffer_pool::BufferPool::new();

    macro_rules! prod_view {
        ($variant:ident, $scalar:ty, $values:expr, $expected:expr) => {{
            let owned = tensor::<$scalar>($values);
            let typed = owned
                .as_typed::<$scalar>()
                .expect("the tensor was built from this scalar")
                .as_view();
            let read = TensorRead::from_view(TensorView::$variant(typed));
            let result = reduce_prod_read(&mut buffers, read, &[0], Exec::serial())
                .expect("the product view arm admits this scalar");
            assert_eq!(result.as_slice::<$scalar>().unwrap(), &[$expected],);
        }};
    }

    prod_view!(F32, f32, vec![2.0_f32, 3.0], 6.0_f32);
    prod_view!(F64, f64, vec![2.0_f64, 3.0], 6.0_f64);
    prod_view!(I32, i32, vec![2_i32, 3], 6_i32);
    prod_view!(I64, i64, vec![2_i64, 3], 6_i64);
    // The boolean view arm is an explicit refusal rather than a product, so it is asserted as one.
    let bools = tensor(vec![false, true]);
    let bool_view = bools.as_typed::<bool>().unwrap().as_view();
    let error = reduce_prod_read(
        &mut buffers,
        TensorRead::from_view(TensorView::Bool(bool_view)),
        &[0],
        Exec::serial(),
    )
    .expect_err("reduce_prod refuses boolean views");
    assert!(matches!(
        error,
        tenferro_tensor::Error::Unsupported {
            op: "reduce_prod",
            ..
        }
    ));
    prod_view!(
        C32,
        Complex32,
        vec![Complex32::new(1.0, 1.0), Complex32::new(2.0, 2.0)],
        Complex32::new(0.0, 4.0)
    );
    prod_view!(
        C64,
        Complex64,
        vec![Complex64::new(1.0, 1.0), Complex64::new(2.0, 2.0)],
        Complex64::new(0.0, 4.0)
    );

    for unsupported in [tensor(vec![1_i32, 2]), tensor(vec![false, true])] {
        let sums = reduce_sum_squares(&mut buffers, &unsupported, &[0], Exec::serial());
        assert!(sums.is_err(), "sum of squares admits floating dtypes only");
        let norms = norm_squared_read(
            &mut buffers,
            TensorRead::from_tensor(&unsupported),
            Exec::serial(),
        );
        assert!(norms.is_err(), "squared norm admits floating dtypes only");
    }
}

/// A repeated axis reduction replays one cached plan per layout and returns the
/// same values as an uncached call (#2769).
#[test]
fn reduce_sum_replays_cached_plan_per_layout() {
    use super::reduce_sum_planned;
    let plans = crate::CpuPlanCache::new();
    let a = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let expected = reduce_sum(&a, &[0], Exec::serial()).unwrap();
    for _ in 0..3 {
        let got = reduce_sum_planned(Some(&plans), &a, &[0], Exec::serial()).unwrap();
        assert_eq!(
            got.as_slice::<f64>().unwrap(),
            expected.as_slice::<f64>().unwrap()
        );
    }
    let stats = plans.indexed_stats();
    assert_eq!((stats.entries, stats.misses, stats.hits), (1, 1, 2));
    // A different axis set is a different plan; clearing empties the table.
    reduce_sum_planned(Some(&plans), &a, &[1], Exec::serial()).unwrap();
    assert_eq!(plans.indexed_stats().entries, 2);
    plans.clear_indexed();
    assert_eq!(plans.indexed_stats().entries, 0);
}

#[test]
fn abs_sum_normalizes_singleton_strides_and_short_circuits_empty_reduced_axes() {
    let data = [1.0_f64, -2.0, 3.0, -4.0, 5.0, -6.0];
    let view = strided_basic::StridedView::<f64>::new(&data, &[1, 2, 3], &[isize::MAX, 1, 2], 0)
        .expect("a singleton extent makes the extreme stride valid");
    let rows = reduce_axis_abs_sum(
        &view,
        &[1],
        |x: f64| x.abs(),
        0.0_f64,
        "reduce_abs_sum",
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(rows.shape(), &[1, 3]);
    assert_eq!(rows.host_data().unwrap(), &[3.0, 7.0, 11.0]);

    let empty = strided_basic::StridedView::<f64>::new(&[], &[0, 2], &[2, 1], 0)
        .expect("the empty view is valid");
    let zeros = reduce_axis_abs_sum(
        &empty,
        &[0],
        |x: f64| x.abs(),
        0.0_f64,
        "reduce_abs_sum",
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(zeros.shape(), &[2]);
    assert_eq!(zeros.host_data().unwrap(), &[0.0, 0.0]);

    let mut buffers = crate::buffer_pool::BufferPool::new();
    let refused = reduce_abs_sum_read(
        &mut buffers,
        TensorRead::from_tensor(&tensor(vec![1_i64])),
        &[0],
        Exec::serial(),
    )
    .unwrap_err();
    assert!(matches!(
        refused,
        crate::Error::Unsupported {
            op: "reduce_abs_sum",
            ..
        }
    ));
}

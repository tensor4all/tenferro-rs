//! Borrowed compact Householder QR on the CPU engine (#2684).
//!
//! A compact borrowed operand must reach the packed factorization state with one copy (the
//! packed state itself), exactly like the owned route. The pool assertion compares retained
//! buffer capacity while both results are live, so an extra full-matrix staging buffer shows up
//! as exactly one input matrix of difference. Counters, not wall time.

use tenferro_cpu::CpuEngine;
use tenferro_linalg::{HouseholderQr, LinalgOps, QrOptions};
use tenferro_tensor::{StridedSliceSpec, Tensor, TensorRead, TensorView, TypedTensor};

const ROWS: usize = 97;
const COLS: usize = 19;

fn sample(rows: usize, cols: usize) -> Vec<f64> {
    (0..rows * cols)
        .map(|i| {
            let (r, c) = ((i % rows) as f64, (i / rows) as f64);
            0.5 + r * 0.25 - c * 0.125 + ((i * 7) % 11) as f64 * 0.1
        })
        .collect()
}

fn max_reconstruction_error(
    state: &HouseholderQr<Tensor>,
    engine: &mut CpuEngine,
    expected: &[f64],
    rows: usize,
    cols: usize,
) -> f64 {
    let k = rows.min(cols);
    let q = state.q_columns(0..k, QrOptions::default(), engine).unwrap();
    let r = state.r(QrOptions::default(), engine).unwrap();
    let (q, r) = (q.as_slice::<f64>().unwrap(), r.as_slice::<f64>().unwrap());
    let mut error = 0.0_f64;
    for col in 0..cols {
        for row in 0..rows {
            let mut sum = 0.0;
            for i in 0..k {
                sum += q[row + i * rows] * r[i + col * k];
            }
            error = error.max((sum - expected[row + col * rows]).abs());
        }
    }
    error
}

fn logical(view: &tenferro_tensor::TypedTensorView<'_, f64, tenferro_tensor::DynRank>) -> Vec<f64> {
    let (rows, cols) = (view.shape()[0], view.shape()[1]);
    let mut out = vec![0.0; rows * cols];
    for col in 0..cols {
        for row in 0..rows {
            out[row + col * rows] = *view.get(&[row, col]).unwrap();
        }
    }
    out
}

#[test]
fn borrowed_views_reconstruct_and_leave_the_source_untouched() {
    let base =
        TypedTensor::<f64>::from_vec_col_major(vec![ROWS, COLS], sample(ROWS, COLS)).unwrap();
    let original = base.host_data().unwrap().to_vec();
    let tall = base.as_view();
    let transposed = base.as_view().transpose_view([1, 0]).unwrap();
    let views = [
        ("compact", tall.clone()),
        // Noncompact and offset layouts: gathered once by the engine before factoring.
        ("transposed", transposed),
        (
            "offset_rows",
            base.as_view()
                .slice_view(&[StridedSliceSpec::new(3, None, 1), StridedSliceSpec::all()])
                .unwrap(),
        ),
        (
            "reversed",
            base.as_view()
                .slice_view(&[StridedSliceSpec::reverse(), StridedSliceSpec::reverse()])
                .unwrap(),
        ),
    ];
    for (label, view) in views {
        let (rows, cols) = (view.shape()[0], view.shape()[1]);
        let expected = logical(&view);
        let mut engine = CpuEngine::serial();
        let state = TensorRead::from_view(TensorView::F64(view))
            .householder_qr(&mut engine)
            .unwrap();
        let error = max_reconstruction_error(&state, &mut engine, &expected, rows, cols);
        assert!(error < 1.0e-10, "{label}: reconstruction error {error}");
        assert_eq!(
            base.host_data().unwrap(),
            &original[..],
            "{label}: source modified"
        );
    }
}

#[test]
fn owned_typed_and_compact_view_inputs_reconstruct() {
    let data = sample(ROWS, COLS);
    let typed = TypedTensor::<f64>::from_vec_col_major(vec![ROWS, COLS], data.clone()).unwrap();
    let owned = Tensor::from_typed::<f64>(
        TypedTensor::<f64>::from_vec_col_major(vec![ROWS, COLS], sample(ROWS, COLS)).unwrap(),
    );
    let mut engine = CpuEngine::serial();

    let state = owned.householder_qr(&mut engine).unwrap();
    let error = max_reconstruction_error(&state, &mut engine, &data, ROWS, COLS);
    assert!(error < 1.0e-10, "owned: {error}");
    assert_eq!(
        owned.as_slice::<f64>().unwrap(),
        &data[..],
        "owned input changed"
    );

    let state = TensorRead::from_tensor(&owned)
        .householder_qr(&mut engine)
        .unwrap();
    let error = max_reconstruction_error(&state, &mut engine, &data, ROWS, COLS);
    assert!(error < 1.0e-10, "tensor read: {error}");

    let state = TensorRead::from_view(TensorView::F64(typed.as_view()))
        .householder_qr(&mut engine)
        .unwrap();
    let error = max_reconstruction_error(&state, &mut engine, &data, ROWS, COLS);
    assert!(error < 1.0e-10, "typed view: {error}");
    assert_eq!(typed.host_data().unwrap(), &data[..], "typed input changed");
}

/// Retained pool capacity while both results of the call are live.
fn retained_with_live_result(engine: &mut CpuEngine, input: TensorRead<'_>) -> usize {
    let state = input.householder_qr(engine).unwrap();
    let retained = engine.buffer_pool_stats().capacity_bytes;
    drop(state);
    retained
}

#[test]
fn compact_borrowed_view_retains_no_more_than_the_owned_route() {
    let typed =
        TypedTensor::<f64>::from_vec_col_major(vec![ROWS, COLS], sample(ROWS, COLS)).unwrap();
    let owned = Tensor::from_typed::<f64>(
        TypedTensor::<f64>::from_vec_col_major(vec![ROWS, COLS], sample(ROWS, COLS)).unwrap(),
    );
    let input_bytes = ROWS * COLS * std::mem::size_of::<f64>();

    let mut owned_engine = CpuEngine::serial();
    let owned_bytes = retained_with_live_result(&mut owned_engine, TensorRead::from_tensor(&owned));
    let mut view_engine = CpuEngine::serial();
    let view_bytes = retained_with_live_result(
        &mut view_engine,
        TensorRead::from_view(TensorView::F64(typed.as_view())),
    );
    println!("retained while live: owned {owned_bytes} B, compact view {view_bytes} B");
    assert_eq!(
        view_bytes, owned_bytes,
        "the compact borrowed route retains a different amount than the owned route"
    );
    // Copy budget of the compact route: the packed state only, i.e. strictly less than one input
    // matrix (1296 B measured against a 14744 B input). The pre-change route also staged the
    // input, so it retained owned_bytes + input_bytes (about 16040 B), which exceeds this bound.
    assert!(
        view_bytes < input_bytes,
        "compact view retained {view_bytes} B, budget < {input_bytes} B (one input matrix); \
         the old staging route is expected at about {} B",
        owned_bytes + input_bytes
    );

    // A noncompact operand still pays one gather; its retained capacity must reach at least one
    // input matrix, which shows the counter does see a staged copy of the input.
    let transposed = typed.as_view().transpose_view([1, 0]).unwrap();
    let mut gather_engine = CpuEngine::serial();
    let gather_bytes = retained_with_live_result(
        &mut gather_engine,
        TensorRead::from_view(TensorView::F64(transposed)),
    );
    println!("retained while live: transposed view {gather_bytes} B (input {input_bytes} B)");
    assert!(
        gather_bytes >= input_bytes,
        "noncompact gather retained {gather_bytes} B, expected at least {input_bytes} B (one \
         staged input matrix); the counter would not see a staging copy"
    );
}

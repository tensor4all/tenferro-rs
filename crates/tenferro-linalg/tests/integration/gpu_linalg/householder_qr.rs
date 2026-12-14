use super::*;
use faer::{Mat, MatRef};

fn sample_f64_data(m: usize, n: usize, seed: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(m * n);
    for col in 0..n {
        for row in 0..m {
            let r = (row + seed) as f64;
            let c = (col + 2 * seed) as f64;
            let sign = if (row + col + seed).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            let diag = if row == col { -0.4 } else { 0.0 };
            values.push(sign * (1.2 + 0.65 * r - 0.35 * c + 0.09 * r * c) + diag);
        }
    }
    values
}

fn sample_c64_data(m: usize, n: usize, seed: usize) -> Vec<Complex64> {
    let mut values = Vec::with_capacity(m * n);
    for col in 0..n {
        for row in 0..m {
            let r = (row + seed) as f64;
            let c = (col + 2 * seed) as f64;
            let re = (0.71 * r - 0.53 * c + 0.25).cos() + if row == col { -1.25 } else { 0.0 };
            let im = (0.43 * r + 0.89 * c - 0.15).sin() + if row == col { 0.55 } else { 0.0 };
            values.push(Complex64::new(re, im));
        }
    }
    values
}

fn host_to_c64(tensor: &Tensor) -> Vec<Complex64> {
    match tensor.dtype() {
        DType::F32 => tensor
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|&v| Complex64::new(f64::from(v), 0.0))
            .collect(),
        DType::F64 => tensor
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|&v| Complex64::new(v, 0.0))
            .collect(),
        DType::C32 => tensor
            .as_slice::<Complex32>()
            .unwrap()
            .iter()
            .map(|&v| Complex64::new(f64::from(v.re), f64::from(v.im)))
            .collect(),
        DType::C64 => tensor.as_slice::<Complex64>().unwrap().to_vec(),
        other => panic!("unexpected linalg dtype in compact QR GPU test: {other:?}"),
    }
}

fn col_major_to_mat_c64(values: &[Complex64], rows: usize, cols: usize) -> Mat<Complex64> {
    assert_eq!(values.len(), rows.checked_mul(cols).unwrap());
    Mat::from_fn(rows, cols, |row, col| {
        values[col_major_index(rows, row, col)]
    })
}

fn assert_unitary_c64(q: MatRef<'_, Complex64>, tol: f64, label: &str) {
    let cols = q.ncols();
    let gram = q.adjoint() * q;
    for col in 0..cols {
        for row in 0..cols {
            let expected = if row == col {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(0.0, 0.0)
            };
            let diff = (gram[(row, col)] - expected).norm();
            assert!(
                diff.is_finite() && diff < tol,
                "{label}: Gram entry ({row}, {col}) = {} differs from {expected} by {diff}",
                gram[(row, col)]
            );
        }
    }
}

fn assert_qr_reconstruction_c64(
    q_thin: MatRef<'_, Complex64>,
    r: MatRef<'_, Complex64>,
    expected: MatRef<'_, Complex64>,
    tol: f64,
    label: &str,
) {
    let recon = q_thin * r;
    assert_eq!(recon.nrows(), expected.nrows());
    assert_eq!(recon.ncols(), expected.ncols());
    for col in 0..expected.ncols() {
        for row in 0..expected.nrows() {
            let got = recon[(row, col)];
            let want = expected[(row, col)];
            let diff = (got - want).norm();
            assert!(
                diff.is_finite() && diff <= tol,
                "{label}: reconstruction diff at ({row}, {col}): got {got}, want {want} (diff {diff})"
            );
        }
    }
}

fn candidate_ranges(m: usize, k: usize) -> Vec<std::ops::Range<usize>> {
    let mut ranges = vec![0..0, 0..m, m..m];
    if m > 0 {
        ranges.push(0..1);
        ranges.push(1..1);
    }
    if k > 0 {
        ranges.push(0..k);
        ranges.push(k..k);
        ranges.push(k..m);
    }
    if k >= 2 {
        ranges.push(0..2);
        ranges.push(1..2);
    }
    if k >= 3 {
        ranges.push(1..3);
    }
    if k >= 4 {
        ranges.push(2..4);
    }
    if k > 0 && k < m {
        ranges.push((k - 1)..(k + 1));
        ranges.push(1..m);
    }
    if k + 1 < m {
        ranges.push((k + 1)..m);
    }
    ranges
}

fn verify_compact_qr_case(gpu: &mut CudaEngine, host_input: &Tensor, tol: f64, label: &str) {
    let m = host_input.shape()[0];
    let n = host_input.shape()[1];
    let k = m.min(n);
    let device_input = upload(gpu, host_input);
    let ranges = candidate_ranges(m, k);

    let mut default_full_q_c64: Option<Vec<Complex64>> = None;
    for gauge in [QrGauge::Raw, QrGauge::PositiveDiagonal] {
        let options = QrOptions::default().gauge(gauge);
        let (full_q_dev, r_dev, range_results) = with_cuda_linalg_session(gpu, |session| {
            let state = device_input.householder_qr(session).unwrap();
            let full_q = state.q_columns(0..m, options, session).unwrap();
            let r = state.r(options, session).unwrap();
            let mut slices = Vec::with_capacity(ranges.len());
            for range in &ranges {
                slices.push((
                    range.clone(),
                    state.q_columns(range.clone(), options, session).unwrap(),
                ));
            }
            (full_q, r, slices)
        });

        assert_eq!(
            full_q_dev.shape(),
            &[m, m],
            "{label} {gauge:?}: full Q shape"
        );
        assert_eq!(r_dev.shape(), &[k, n], "{label} {gauge:?}: R shape");

        let full_q = download(gpu, &full_q_dev);
        let r = download(gpu, &r_dev);
        let full_q_vals = host_to_c64(&full_q);
        let r_vals = host_to_c64(&r);
        let input_vals = host_to_c64(host_input);

        let full_q_mat = col_major_to_mat_c64(&full_q_vals, m, m);

        // Full Q is unitary (`Q^H Q = I_m`).
        if m > 0 {
            assert_unitary_c64(
                full_q_mat.as_ref(),
                tol,
                &format!("{label} {gauge:?} Q^H Q"),
            );
        }

        // Strict lower triangle of R is exact zero.
        for col in 0..n {
            for row in (col + 1)..k {
                let entry = r_vals[col_major_index(k, row, col)];
                assert_eq!(
                    entry,
                    Complex64::new(0.0, 0.0),
                    "{label} {gauge:?}: non-zero strictly lower R({row}, {col}) = {entry}"
                );
            }
        }

        // PositiveDiagonal gauge produces real non-negative R diagonals.
        if gauge == QrGauge::PositiveDiagonal {
            for i in 0..k {
                let diag = r_vals[col_major_index(k, i, i)];
                assert!(
                    diag.re >= -tol && diag.im.abs() <= tol,
                    "{label} {gauge:?}: R({i}, {i}) = {diag} is not real non-negative"
                );
            }
            // Complement columns `k..m` have no R diagonal and stay identical to Default gauge.
            if let Some(default_q) = default_full_q_c64.as_ref()
                && k < m
            {
                let default_comp = &default_q[k * m..];
                let gauged_comp = &full_q_vals[k * m..];
                for (idx, (lhs, rhs)) in gauged_comp.iter().zip(default_comp).enumerate() {
                    assert!(
                        (*lhs - *rhs).norm() <= tol,
                        "{label}: complement entry {idx} changed under PositiveDiagonal: {lhs} vs {rhs}"
                    );
                }
            }
        } else {
            default_full_q_c64 = Some(full_q_vals.clone());
        }

        // Reconstruction: `Q[:, 0..k] * R == A`.
        if m > 0 && n > 0 {
            let r_mat = col_major_to_mat_c64(&r_vals, k, n);
            let input_mat = col_major_to_mat_c64(&input_vals, m, n);
            assert_qr_reconstruction_c64(
                full_q_mat.as_ref().subcols(0, k),
                r_mat.as_ref(),
                input_mat.as_ref(),
                tol,
                &format!("{label} {gauge:?}"),
            );
        }

        // Every requested column range matches the corresponding columns of full Q.
        for (range, sub_q_dev) in range_results {
            let width = range.end - range.start;
            assert_eq!(
                sub_q_dev.shape(),
                &[m, width],
                "{label} {gauge:?} range {range:?}: shape"
            );
            let sub_q = download(gpu, &sub_q_dev);
            let sub_q_vals = host_to_c64(&sub_q);
            let expected = &full_q_vals[range.start * m..range.end * m];
            assert_eq!(sub_q_vals.len(), expected.len());
            for (idx, (got, want)) in sub_q_vals.iter().zip(expected).enumerate() {
                assert!(
                    (*got - *want).norm() <= tol,
                    "{label} {gauge:?} range {range:?}: entry {idx} differs: got {got}, want {want}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn cuda_compact_householder_qr_prefix_interior_complement_and_r_f64() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = gpu_backend();
    for (idx, &(m, n)) in [(6, 4), (20, 8), (4, 4), (3, 5), (3, 0), (0, 3)]
        .iter()
        .enumerate()
    {
        let input = tensor_f64(vec![m, n], sample_f64_data(m, n, idx + 1));
        verify_compact_qr_case(&mut gpu, &input, 1.0e-10, &format!("f64 {m}x{n}"));
    }

    // Verify zero-column (k == 0) produces the exact shifted identity columns.
    let zero_col = upload(&gpu, &tensor_f64(vec![3, 0], vec![]));
    for gauge in [QrGauge::Raw, QrGauge::PositiveDiagonal] {
        let options = QrOptions::default().gauge(gauge);
        let (full, sub, empty, r) = with_cuda_linalg_session(&mut gpu, |session| {
            let state = zero_col.householder_qr(session).unwrap();
            (
                state.q_columns(0..3, options, session).unwrap(),
                state.q_columns(1..3, options, session).unwrap(),
                state.q_columns(2..2, options, session).unwrap(),
                state.r(options, session).unwrap(),
            )
        });
        assert_eq!(r.shape(), &[0, 0]);
        assert_eq!(empty.shape(), &[3, 0]);
        assert_tensor_close(
            &download(&gpu, &full),
            &tensor_f64(
                vec![3, 3],
                vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            ),
            1.0e-12,
        );
        assert_tensor_close(
            &download(&gpu, &sub),
            &tensor_f64(vec![3, 2], vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            1.0e-12,
        );
    }
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn cuda_compact_householder_qr_prefix_interior_complement_and_r_generic_dtypes() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = gpu_backend();
    let shapes = [(5, 3), (4, 4), (3, 5), (3, 0), (0, 3)];
    for (idx, &(m, n)) in shapes.iter().enumerate() {
        let f32_input = tensor_f32(
            vec![m, n],
            sample_f64_data(m, n, idx + 3)
                .into_iter()
                .map(|v| v as f32)
                .collect(),
        );
        verify_compact_qr_case(&mut gpu, &f32_input, 2.0e-4, &format!("f32 {m}x{n}"));

        let c32_input = tensor_c32(
            vec![m, n],
            sample_c64_data(m, n, idx + 5)
                .into_iter()
                .map(|v| Complex32::new(v.re as f32, v.im as f32))
                .collect(),
        );
        verify_compact_qr_case(&mut gpu, &c32_input, 2.0e-4, &format!("c32 {m}x{n}"));

        let c64_input = tensor_c64(vec![m, n], sample_c64_data(m, n, idx + 7));
        verify_compact_qr_case(&mut gpu, &c64_input, 1.0e-10, &format!("c64 {m}x{n}"));
    }
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn cuda_compact_householder_qr_append_keeps_all_adjoint_reflectors_and_projects_ranges() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = gpu_backend();
    let m = 8_usize;
    let a_vals = sample_c64_data(m, 2, 11);
    let b_vals = sample_c64_data(m, 3, 17);
    let mut combined = a_vals.clone();
    combined.extend_from_slice(&b_vals);
    let a_dev = upload(&gpu, &tensor_c64(vec![m, 2], a_vals));
    let b_dev = upload(&gpu, &tensor_c64(vec![m, 3], b_vals));

    for gauge in [QrGauge::Raw, QrGauge::PositiveDiagonal] {
        let options = QrOptions::default().gauge(gauge);
        let (full_q_dev, prefix_dev, interior_dev, complement_dev, r_dev) =
            with_cuda_linalg_session(&mut gpu, |session| {
                let state = a_dev
                    .householder_qr(session)
                    .unwrap()
                    .append_columns(&b_dev, session)
                    .unwrap();
                (
                    state.q_columns(0..m, options, session).unwrap(),
                    state.q_columns(0..2, options, session).unwrap(),
                    state.q_columns(1..4, options, session).unwrap(),
                    state.q_columns(5..m, options, session).unwrap(),
                    state.r(options, session).unwrap(),
                )
            });

        let full_q = host_to_c64(&download(&gpu, &full_q_dev));
        let prefix = host_to_c64(&download(&gpu, &prefix_dev));
        let interior = host_to_c64(&download(&gpu, &interior_dev));
        let complement = host_to_c64(&download(&gpu, &complement_dev));
        let r = host_to_c64(&download(&gpu, &r_dev));

        let full_q_mat = col_major_to_mat_c64(&full_q, m, m);
        let r_mat = col_major_to_mat_c64(&r, 5, 5);
        let combined_mat = col_major_to_mat_c64(&combined, m, 5);
        assert_unitary_c64(
            full_q_mat.as_ref(),
            1.0e-10,
            &format!("append c64 {gauge:?} Q^H Q"),
        );
        assert_qr_reconstruction_c64(
            full_q_mat.as_ref().subcols(0, 5),
            r_mat.as_ref(),
            combined_mat.as_ref(),
            1.0e-10,
            &format!("append c64 {gauge:?}"),
        );
        for (name, got, start, end) in [
            ("prefix", &prefix, 0, 2),
            ("interior", &interior, 1, 4),
            ("complement", &complement, 5, m),
        ] {
            let expected = &full_q[start * m..end * m];
            for (idx, (lhs, rhs)) in got.iter().zip(expected).enumerate() {
                assert!(
                    (*lhs - *rhs).norm() <= 1.0e-10,
                    "append c64 {gauge:?} {name} [{start}..{end}] entry {idx}: {lhs} vs {rhs}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn cuda_compact_householder_qr_rejects_foreign_engine_for_empty_and_gauged_q_columns() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut engine_a = gpu_backend();
    let mut engine_b = gpu_backend();
    assert_ne!(
        engine_a.runtime().allocation_domain_id(),
        engine_b.runtime().allocation_domain_id(),
        "two opened CudaEngine instances must own distinct allocation domains"
    );

    let nonempty_a = upload(
        &engine_a,
        &tensor_f64(vec![6, 4], sample_f64_data(6, 4, 23)),
    );
    let state_a = nonempty_a.householder_qr(&mut engine_a).unwrap();

    for (range, gauge) in [
        (1..1, QrGauge::PositiveDiagonal),
        (0..0, QrGauge::PositiveDiagonal),
        (1..1, QrGauge::Raw),
        (4..6, QrGauge::PositiveDiagonal),
    ] {
        let options = QrOptions::default().gauge(gauge);
        let err = state_a
            .q_columns(range.clone(), options, &mut engine_b)
            .expect_err("foreign engine must be rejected before empty/gauged shortcuts");
        assert!(
            matches!(err, Error::RuntimeState { .. }),
            "expected RuntimeState for foreign q_columns({range:?}, {gauge:?}), got {err:?}"
        );
        // Same request on the owning engine still succeeds.
        let ok = state_a
            .q_columns(range.clone(), options, &mut engine_a)
            .unwrap();
        assert_eq!(ok.shape(), &[6, range.end - range.start]);
    }

    let err_r = state_a
        .r(
            QrOptions::default().gauge(QrGauge::PositiveDiagonal),
            &mut engine_b,
        )
        .expect_err("foreign engine must be rejected by r()");
    assert!(
        matches!(err_r, Error::RuntimeState { .. }),
        "expected RuntimeState for foreign r(), got {err_r:?}"
    );

    // Zero-rank (k == 0) compact state must also reject a foreign engine.
    let zero_col_a = upload(&engine_a, &tensor_f64(vec![3, 0], vec![]));
    let zero_state_a = zero_col_a.householder_qr(&mut engine_a).unwrap();
    for options in [
        QrOptions::default(),
        QrOptions::default().gauge(QrGauge::PositiveDiagonal),
    ] {
        let err_q = zero_state_a
            .q_columns(0..2, options, &mut engine_b)
            .expect_err("foreign engine must be rejected for k == 0 q_columns");
        assert!(matches!(err_q, Error::RuntimeState { .. }));
        let err_r = zero_state_a
            .r(options, &mut engine_b)
            .expect_err("foreign engine must be rejected for k == 0 r");
        assert!(matches!(err_r, Error::RuntimeState { .. }));
    }
}

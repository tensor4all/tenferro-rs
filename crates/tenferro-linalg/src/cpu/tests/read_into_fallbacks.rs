//! The portable `*_read_into_default` hooks and the CPU fallbacks that reach them (#2770): a
//! padded (non-compact) destination, a non-default option or a mismatched destination leaves the
//! direct provider route, and the answer must still equal the allocating entry's.

use super::*;

use crate::provider::{
    cholesky_read_into_default, eigh_read_into_default, eigh_values_read_into_default,
    full_piv_lu_read_into_default, full_piv_lu_truncated_read_into_default, lu_read_into_default,
    qr_read_into_default, rank_revealing_qr_read_into_default, solve_read_into_default,
    svd_read_into_default, svd_values_read_into_default, triangular_solve_read_into_default,
};
use crate::{
    Eigh, EighDriver, EighGauge, EighOptions, FullPivLu, FullPivLuTruncated, FullPivLuTruncation,
    Lu, Qr, QrGauge, QrOptions, RankRevealingQrOptions, RankRevealingQrResult, Svd, SvdDriver,
    SvdOptions, SvdShape,
};
use tenferro_tensor::{
    BackendStorageHandle, MemoryKind, Placement, StorageBuffer, TensorWrite, TypedTensorViewMut,
};

fn mat(shape: [usize; 2], data: Vec<f64>) -> Tensor {
    Tensor::from_vec_col_major(shape, data).unwrap()
}

fn spd() -> Tensor {
    mat([3, 3], vec![4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0])
}

fn tall() -> Tensor {
    mat([3, 2], vec![1.0, 2.0, 0.5, -1.0, 0.25, 3.0])
}

fn rhs() -> Tensor {
    mat([3, 2], vec![1.0, -2.0, 3.0, 0.5, 4.0, -1.0])
}

fn data(t: &Tensor) -> Vec<f64> {
    t.as_slice::<f64>().unwrap().to_vec()
}

/// A column-major buffer of `shape` stored with one element of padding per column.
struct Padded {
    shape: Vec<usize>,
    storage: Vec<f64>,
}

impl Padded {
    fn new(shape: &[usize]) -> Self {
        let (rows, cols) = match shape {
            [n] => (*n, 1),
            [m, n] => (*m, *n),
            _ => unreachable!(),
        };
        Self {
            shape: shape.to_vec(),
            storage: vec![f64::NAN; (rows + 1) * cols],
        }
    }

    fn write(&mut self) -> TensorWrite<'_> {
        let (strides, offset) = match self.shape.as_slice() {
            [_] => (vec![1], 0),
            [m, _] => (vec![1, *m as isize + 1], 0),
            _ => unreachable!(),
        };
        let view =
            TypedTensorViewMut::from_slice(self.shape.clone(), strides, offset, &mut self.storage)
                .unwrap();
        TensorWrite::from_view(tenferro_tensor::TensorViewMut::F64(view))
    }

    fn values(&self) -> Vec<f64> {
        match self.shape.as_slice() {
            [n] => self.storage[..*n].to_vec(),
            [m, n] => (0..*n)
                .flat_map(|j| (0..*m).map(move |i| (i, j)))
                .map(|(i, j)| self.storage[i + j * (m + 1)])
                .collect(),
            _ => unreachable!(),
        }
    }
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1.0e-12, "expected {e}, got {a}");
    }
}

fn svd_options_full() -> SvdOptions {
    SvdOptions {
        shape: SvdShape::Full,
        ..SvdOptions::default()
    }
}

#[test]
fn defaults_write_what_the_allocating_entries_return() {
    let mut host = CpuEngine::serial();
    let (spd, tall, rhs) = (spd(), tall(), rhs());
    let b: &mut CpuEngine = &mut host;

    let mut out = mat([3, 3], vec![f64::NAN; 9]);
    cholesky_read_into_default(b, TensorRead::from_tensor(&spd), (&mut out).into()).unwrap();
    close(
        &data(&out),
        &data(&b.cholesky_read(TensorRead::from_tensor(&spd)).unwrap()),
    );

    let want = b
        .eigh_with_options_read(TensorRead::from_tensor(&spd), EighOptions::default())
        .unwrap();
    let mut values = Tensor::from_vec_col_major([3], vec![f64::NAN; 3]).unwrap();
    let mut vectors = mat([3, 3], vec![f64::NAN; 9]);
    eigh_read_into_default(
        b,
        TensorRead::from_tensor(&spd),
        EighOptions::default(),
        Eigh {
            values: (&mut values).into(),
            vectors: (&mut vectors).into(),
        },
    )
    .unwrap();
    close(&data(&values), &data(&want.values));
    close(&data(&vectors), &data(&want.vectors));

    let want = b
        .eigh_values_with_driver_read(TensorRead::from_tensor(&spd), EighDriver::default())
        .unwrap();
    let mut out = Tensor::from_vec_col_major([3], vec![f64::NAN; 3]).unwrap();
    eigh_values_read_into_default(
        b,
        TensorRead::from_tensor(&spd),
        EighDriver::default(),
        (&mut out).into(),
    )
    .unwrap();
    close(&data(&out), &data(&want));

    // Default thin, thin with a non-default option, and full SVD take three different arms.
    let thin_with_driver = SvdOptions {
        driver: SvdDriver::default(),
        derivative_eps: 1.0e-3,
        ..SvdOptions::default()
    };
    for options in [SvdOptions::default(), thin_with_driver, svd_options_full()] {
        let want = match options.shape {
            SvdShape::Full => b.svd_full_read(TensorRead::from_tensor(&tall)).unwrap(),
            SvdShape::Thin => b
                .svd_with_options_read(TensorRead::from_tensor(&tall), options)
                .unwrap(),
        };
        let mut u = Tensor::from_vec_col_major(
            want.u.shape().to_vec(),
            vec![f64::NAN; want.u.shape().iter().product()],
        )
        .unwrap();
        let mut s = Tensor::from_vec_col_major([2], vec![f64::NAN; 2]).unwrap();
        let mut vh = Tensor::from_vec_col_major(
            want.vh.shape().to_vec(),
            vec![f64::NAN; want.vh.shape().iter().product()],
        )
        .unwrap();
        svd_read_into_default(
            b,
            TensorRead::from_tensor(&tall),
            options,
            Svd {
                u: (&mut u).into(),
                s: (&mut s).into(),
                vh: (&mut vh).into(),
            },
        )
        .unwrap();
        close(&data(&u), &data(&want.u));
        close(&data(&s), &data(&want.s));
        close(&data(&vh), &data(&want.vh));
    }

    let want = b
        .svd_values_with_driver_read(TensorRead::from_tensor(&tall), SvdDriver::default())
        .unwrap();
    let mut out = Tensor::from_vec_col_major([2], vec![f64::NAN; 2]).unwrap();
    svd_values_read_into_default(
        b,
        TensorRead::from_tensor(&tall),
        SvdDriver::default(),
        (&mut out).into(),
    )
    .unwrap();
    close(&data(&out), &data(&want));

    let want = b
        .qr_with_options_read(TensorRead::from_tensor(&tall), QrOptions::default())
        .unwrap();
    let mut q = Tensor::from_vec_col_major(
        want.q.shape().to_vec(),
        vec![f64::NAN; want.q.shape().iter().product()],
    )
    .unwrap();
    let mut r = Tensor::from_vec_col_major(
        want.r.shape().to_vec(),
        vec![f64::NAN; want.r.shape().iter().product()],
    )
    .unwrap();
    qr_read_into_default(
        b,
        TensorRead::from_tensor(&tall),
        QrOptions::default(),
        Qr {
            q: (&mut q).into(),
            r: (&mut r).into(),
        },
    )
    .unwrap();
    close(&data(&q), &data(&want.q));
    close(&data(&r), &data(&want.r));

    let want = b
        .triangular_solve_read(
            TensorRead::from_tensor(&spd),
            TensorRead::from_tensor(&rhs),
            true,
            true,
            false,
            false,
        )
        .unwrap();
    let mut x = mat([3, 2], vec![f64::NAN; 6]);
    triangular_solve_read_into_default(
        b,
        TensorRead::from_tensor(&spd),
        TensorRead::from_tensor(&rhs),
        true,
        true,
        false,
        false,
        (&mut x).into(),
    )
    .unwrap();
    close(&data(&x), &data(&want));

    let want = b
        .solve_read(TensorRead::from_tensor(&spd), TensorRead::from_tensor(&rhs))
        .unwrap();
    let mut x = mat([3, 2], vec![f64::NAN; 6]);
    solve_read_into_default(
        b,
        TensorRead::from_tensor(&spd),
        TensorRead::from_tensor(&rhs),
        (&mut x).into(),
    )
    .unwrap();
    close(&data(&x), &data(&want));

    // LU, full-pivot LU, truncated full-pivot LU, and rank-revealing QR defaults.
    let want = b.lu_read(TensorRead::from_tensor(&tall)).unwrap();
    let (mut p, mut l, mut u, mut parity) = (
        mat([3, 3], vec![f64::NAN; 9]),
        mat([3, 2], vec![f64::NAN; 6]),
        mat([2, 2], vec![f64::NAN; 4]),
        Tensor::from_vec_col_major([], vec![f64::NAN]).unwrap(),
    );
    lu_read_into_default(
        b,
        TensorRead::from_tensor(&tall),
        Lu {
            p: (&mut p).into(),
            l: (&mut l).into(),
            u: (&mut u).into(),
            parity: (&mut parity).into(),
        },
    )
    .unwrap();
    close(&data(&p), &data(&want.p));
    close(&data(&l), &data(&want.l));
    close(&data(&u), &data(&want.u));
    close(&data(&parity), &data(&want.parity));

    let want = b.full_piv_lu_read(TensorRead::from_tensor(&tall)).unwrap();
    let (mut p, mut l, mut u, mut q, mut parity) = (
        mat([3, 3], vec![f64::NAN; 9]),
        mat([3, 2], vec![f64::NAN; 6]),
        mat([2, 2], vec![f64::NAN; 4]),
        mat([2, 2], vec![f64::NAN; 4]),
        Tensor::from_vec_col_major([], vec![f64::NAN]).unwrap(),
    );
    full_piv_lu_read_into_default(
        b,
        TensorRead::from_tensor(&tall),
        FullPivLu {
            p: (&mut p).into(),
            l: (&mut l).into(),
            u: (&mut u).into(),
            q: (&mut q).into(),
            parity: (&mut parity).into(),
        },
    )
    .unwrap();
    close(&data(&p), &data(&want.p));
    close(&data(&l), &data(&want.l));
    close(&data(&u), &data(&want.u));
    close(&data(&q), &data(&want.q));
    close(&data(&parity), &data(&want.parity));

    let trunc = FullPivLuTruncation::default().max_rank(1);
    let want = b
        .full_piv_lu_truncated_read(TensorRead::from_tensor(&tall), trunc)
        .unwrap();
    let (mut p, mut l, mut u, mut q, mut parity, mut rank) = (
        mat([3, 3], vec![f64::NAN; 9]),
        mat([3, 1], vec![f64::NAN; 3]),
        mat([1, 2], vec![f64::NAN; 2]),
        mat([2, 2], vec![f64::NAN; 4]),
        Tensor::from_vec_col_major([], vec![f64::NAN]).unwrap(),
        Tensor::from_vec_col_major([], vec![-1_i64]).unwrap(),
    );
    full_piv_lu_truncated_read_into_default(
        b,
        TensorRead::from_tensor(&tall),
        trunc,
        FullPivLuTruncated {
            p: (&mut p).into(),
            l: (&mut l).into(),
            u: (&mut u).into(),
            q: (&mut q).into(),
            parity: (&mut parity).into(),
            rank: (&mut rank).into(),
        },
    )
    .unwrap();
    close(&data(&p), &data(&want.p));
    close(&data(&l), &data(&want.l));
    close(&data(&u), &data(&want.u));
    close(&data(&q), &data(&want.q));
    close(&data(&parity), &data(&want.parity));
    assert_eq!(
        rank.as_slice::<i64>().unwrap(),
        want.rank.as_slice::<i64>().unwrap()
    );

    let rrqr_opts = RankRevealingQrOptions::default().rtol(1.0e-10);
    let want = b
        .rank_revealing_qr_read(TensorRead::from_tensor(&tall), rrqr_opts)
        .unwrap();
    let (mut q, mut r, mut perm, mut rank) = (
        mat([3, 2], vec![f64::NAN; 6]),
        mat([2, 2], vec![f64::NAN; 4]),
        Tensor::from_vec_col_major([2], vec![-1_i64; 2]).unwrap(),
        Tensor::from_vec_col_major([], vec![-1_i64]).unwrap(),
    );
    rank_revealing_qr_read_into_default(
        b,
        TensorRead::from_tensor(&tall),
        rrqr_opts,
        RankRevealingQrResult {
            q: (&mut q).into(),
            r: (&mut r).into(),
            column_permutation: (&mut perm).into(),
            rank: (&mut rank).into(),
        },
    )
    .unwrap();
    close(&data(&q), &data(&want.q));
    close(&data(&r), &data(&want.r));
    assert_eq!(
        perm.as_slice::<i64>().unwrap(),
        want.column_permutation.as_slice::<i64>().unwrap()
    );
    assert_eq!(
        rank.as_slice::<i64>().unwrap(),
        want.rank.as_slice::<i64>().unwrap()
    );
}

#[test]
fn padded_destinations_and_non_default_options_take_the_fallback() {
    let mut host = CpuEngine::serial();
    let (spd, tall, rhs) = (spd(), tall(), rhs());
    let b: &mut CpuEngine = &mut host;

    let mut out = Padded::new(&[3, 3]);
    b.cholesky_read_into(TensorRead::from_tensor(&spd), out.write())
        .unwrap();
    let want = b.cholesky_read(TensorRead::from_tensor(&spd)).unwrap();
    close(&out.values(), &data(&want));

    let want = b
        .eigh_with_options_read(TensorRead::from_tensor(&spd), EighOptions::default())
        .unwrap();
    let (mut values, mut vectors) = (Padded::new(&[3]), Padded::new(&[3, 3]));
    b.eigh_read_into(
        TensorRead::from_tensor(&spd),
        EighOptions::default(),
        Eigh {
            values: values.write(),
            vectors: vectors.write(),
        },
    )
    .unwrap();
    close(&values.values(), &data(&want.values));
    close(&vectors.values(), &data(&want.vectors));

    // A non-default option leaves the direct route even with compact destinations.
    let options = EighOptions {
        derivative_eps: 1.0e-3,
        ..EighOptions::default()
    };
    assert_ne!(options, EighOptions::default());
    let want = b
        .eigh_with_options_read(TensorRead::from_tensor(&spd), options)
        .unwrap();
    let mut values = Tensor::from_vec_col_major([3], vec![f64::NAN; 3]).unwrap();
    let mut vectors = mat([3, 3], vec![f64::NAN; 9]);
    b.eigh_read_into(
        TensorRead::from_tensor(&spd),
        options,
        Eigh {
            values: (&mut values).into(),
            vectors: (&mut vectors).into(),
        },
    )
    .unwrap();
    close(&data(&values), &data(&want.values));
    close(&data(&vectors), &data(&want.vectors));

    let want = b
        .eigh_values_with_driver_read(TensorRead::from_tensor(&spd), EighDriver::default())
        .unwrap();
    let mut out = Padded::new(&[3]);
    b.eigh_values_read_into(
        TensorRead::from_tensor(&spd),
        EighDriver::default(),
        out.write(),
    )
    .unwrap();
    close(&out.values(), &data(&want));

    let want = b.svd_read(TensorRead::from_tensor(&tall)).unwrap();
    let (mut u, mut s, mut vh) = (
        Padded::new(&[3, 2]),
        Padded::new(&[2]),
        Padded::new(&[2, 2]),
    );
    b.svd_read_into(
        TensorRead::from_tensor(&tall),
        SvdOptions::default(),
        Svd {
            u: u.write(),
            s: s.write(),
            vh: vh.write(),
        },
    )
    .unwrap();
    close(&u.values(), &data(&want.u));
    close(&s.values(), &data(&want.s));
    close(&vh.values(), &data(&want.vh));

    let want = b.svd_full_read(TensorRead::from_tensor(&tall)).unwrap();
    let (mut u, mut s, mut vh) = (
        Padded::new(&[3, 3]),
        Padded::new(&[2]),
        Padded::new(&[2, 2]),
    );
    b.svd_read_into(
        TensorRead::from_tensor(&tall),
        svd_options_full(),
        Svd {
            u: u.write(),
            s: s.write(),
            vh: vh.write(),
        },
    )
    .unwrap();
    close(&u.values(), &data(&want.u));
    close(&s.values(), &data(&want.s));
    close(&vh.values(), &data(&want.vh));

    let want = b
        .svd_values_with_driver_read(TensorRead::from_tensor(&tall), SvdDriver::default())
        .unwrap();
    let mut out = Padded::new(&[2]);
    b.svd_values_read_into(
        TensorRead::from_tensor(&tall),
        SvdDriver::default(),
        out.write(),
    )
    .unwrap();
    close(&out.values(), &data(&want));

    let want = b
        .qr_with_options_read(TensorRead::from_tensor(&tall), QrOptions::default())
        .unwrap();
    let (mut q, mut r) = (Padded::new(&[3, 2]), Padded::new(&[2, 2]));
    b.qr_read_into(
        TensorRead::from_tensor(&tall),
        QrOptions::default(),
        Qr {
            q: q.write(),
            r: r.write(),
        },
    )
    .unwrap();
    close(&q.values(), &data(&want.q));
    close(&r.values(), &data(&want.r));

    // PositiveDiagonal gauge runs directly on compact destinations via `qr_positive_into`
    // and falls back on padded destinations via `qr_with_options_read`.
    let gauge = QrOptions {
        gauge: QrGauge::PositiveDiagonal,
    };
    let want = b
        .qr_with_options_read(TensorRead::from_tensor(&tall), gauge)
        .unwrap();
    let mut q = mat([3, 2], vec![f64::NAN; 6]);
    let mut r = mat([2, 2], vec![f64::NAN; 4]);
    b.qr_read_into(
        TensorRead::from_tensor(&tall),
        gauge,
        Qr {
            q: (&mut q).into(),
            r: (&mut r).into(),
        },
    )
    .unwrap();
    close(&data(&q), &data(&want.q));
    close(&data(&r), &data(&want.r));

    let (mut q_pad, mut r_pad) = (Padded::new(&[3, 2]), Padded::new(&[2, 2]));
    b.qr_read_into(
        TensorRead::from_tensor(&tall),
        gauge,
        Qr {
            q: q_pad.write(),
            r: r_pad.write(),
        },
    )
    .unwrap();
    close(&q_pad.values(), &data(&want.q));
    close(&r_pad.values(), &data(&want.r));

    let want = b
        .triangular_solve_read(
            TensorRead::from_tensor(&spd),
            TensorRead::from_tensor(&rhs),
            true,
            true,
            false,
            false,
        )
        .unwrap();
    let mut x = Padded::new(&[3, 2]);
    b.triangular_solve_read_into(
        TensorRead::from_tensor(&spd),
        TensorRead::from_tensor(&rhs),
        true,
        true,
        false,
        false,
        x.write(),
    )
    .unwrap();
    close(&x.values(), &data(&want));

    // Padded destinations on lu, full_piv_lu, full_piv_lu_truncated, and rank_revealing_qr.
    let want = b.lu_read(TensorRead::from_tensor(&tall)).unwrap();
    let (mut p, mut l, mut u) = (
        Padded::new(&[3, 3]),
        Padded::new(&[3, 2]),
        Padded::new(&[2, 2]),
    );
    let mut parity = Tensor::from_vec_col_major([], vec![f64::NAN]).unwrap();
    b.lu_read_into(
        TensorRead::from_tensor(&tall),
        Lu {
            p: p.write(),
            l: l.write(),
            u: u.write(),
            parity: (&mut parity).into(),
        },
    )
    .unwrap();
    close(&p.values(), &data(&want.p));
    close(&l.values(), &data(&want.l));
    close(&u.values(), &data(&want.u));
    close(&data(&parity), &data(&want.parity));

    let want = b.full_piv_lu_read(TensorRead::from_tensor(&tall)).unwrap();
    let (mut p, mut l, mut u, mut q) = (
        Padded::new(&[3, 3]),
        Padded::new(&[3, 2]),
        Padded::new(&[2, 2]),
        Padded::new(&[2, 2]),
    );
    let mut parity = Tensor::from_vec_col_major([], vec![f64::NAN]).unwrap();
    b.full_piv_lu_read_into(
        TensorRead::from_tensor(&tall),
        FullPivLu {
            p: p.write(),
            l: l.write(),
            u: u.write(),
            q: q.write(),
            parity: (&mut parity).into(),
        },
    )
    .unwrap();
    close(&p.values(), &data(&want.p));
    close(&q.values(), &data(&want.q));

    let want = b
        .full_piv_lu_truncated_read(
            TensorRead::from_tensor(&tall),
            FullPivLuTruncation::default(),
        )
        .unwrap();
    let (mut p, mut l, mut u, mut q) = (
        Padded::new(&[3, 3]),
        Padded::new(&[3, 2]),
        Padded::new(&[2, 2]),
        Padded::new(&[2, 2]),
    );
    let mut parity = Tensor::from_vec_col_major([], vec![f64::NAN]).unwrap();
    let mut rank = Tensor::from_vec_col_major([], vec![-1_i64]).unwrap();
    b.full_piv_lu_truncated_read_into(
        TensorRead::from_tensor(&tall),
        FullPivLuTruncation::default(),
        FullPivLuTruncated {
            p: p.write(),
            l: l.write(),
            u: u.write(),
            q: q.write(),
            parity: (&mut parity).into(),
            rank: (&mut rank).into(),
        },
    )
    .unwrap();
    close(&l.values(), &data(&want.l));
    assert_eq!(
        rank.as_slice::<i64>().unwrap(),
        want.rank.as_slice::<i64>().unwrap()
    );

    let want = b
        .rank_revealing_qr_read(
            TensorRead::from_tensor(&tall),
            RankRevealingQrOptions::default(),
        )
        .unwrap();
    let (mut q, mut r) = (Padded::new(&[3, 2]), Padded::new(&[2, 2]));
    let mut perm = Tensor::from_vec_col_major([2], vec![-1_i64; 2]).unwrap();
    let mut rank = Tensor::from_vec_col_major([], vec![-1_i64]).unwrap();
    b.rank_revealing_qr_read_into(
        TensorRead::from_tensor(&tall),
        RankRevealingQrOptions::default(),
        RankRevealingQrResult {
            q: q.write(),
            r: r.write(),
            column_permutation: (&mut perm).into(),
            rank: (&mut rank).into(),
        },
    )
    .unwrap();
    close(&q.values(), &data(&want.q));
    close(&r.values(), &data(&want.r));
    assert_eq!(
        rank.as_slice::<i64>().unwrap(),
        want.rank.as_slice::<i64>().unwrap()
    );
}

#[test]
fn defaults_reject_a_bad_destination_before_the_first_write() {
    let mut host = CpuEngine::serial();
    let (spd, tall) = (spd(), tall());
    let b: &mut CpuEngine = &mut host;

    // Wrong shape on the second output: the first stays untouched.
    let mut q = mat([3, 2], vec![-7.0; 6]);
    let mut r = mat([3, 3], vec![-7.0; 9]);
    let err = qr_read_into_default(
        b,
        TensorRead::from_tensor(&tall),
        QrOptions::default(),
        Qr {
            q: (&mut q).into(),
            r: (&mut r).into(),
        },
    );
    assert!(err.is_err());
    assert!(data(&q).iter().all(|x| *x == -7.0));

    // Wrong dtype.
    let mut out = Tensor::from_vec_col_major([3, 3], vec![0.0_f32; 9]).unwrap();
    assert!(
        cholesky_read_into_default(b, TensorRead::from_tensor(&spd), (&mut out).into()).is_err()
    );

    // The solve hook validates before it computes.
    let mut out = mat([3, 1], vec![-7.0; 3]);
    assert!(solve_read_into_default(
        b,
        TensorRead::from_tensor(&spd),
        TensorRead::from_tensor(&rhs()),
        (&mut out).into(),
    )
    .is_err());
    assert!(data(&out).iter().all(|x| *x == -7.0));
    let mut out = Tensor::from_vec_col_major([3, 2], vec![0.0_f32; 6]).unwrap();
    assert!(solve_read_into_default(
        b,
        TensorRead::from_tensor(&spd),
        TensorRead::from_tensor(&rhs()),
        (&mut out).into(),
    )
    .is_err());
}

#[test]
fn defaults_reject_a_destination_on_another_placement() {
    let mut host = CpuEngine::serial();
    let spd = spd();
    let b: &mut CpuEngine = &mut host;
    let mut device = Tensor::from_typed(
        TypedTensor::<f64>::from_buffer_col_major(
            vec![3, 3],
            StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(7, 9))),
            Placement {
                memory_kind: MemoryKind::Device,
                device: None,
                cpu_affinity: None,
            },
        )
        .unwrap(),
    );
    let error = cholesky_read_into_default(b, TensorRead::from_tensor(&spd), (&mut device).into())
        .unwrap_err();
    assert!(error.to_string().contains("placement"), "{error}");
    // The solve hook has its own copy of the check.
    let rhs = mat([3, 3], vec![1.0; 9]);
    let error = solve_read_into_default(
        b,
        TensorRead::from_tensor(&spd),
        TensorRead::from_tensor(&rhs),
        (&mut device).into(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("placement"), "{error}");
}

#[test]
fn an_empty_operand_leaves_the_direct_route_and_still_answers() {
    let mut host = CpuEngine::serial();
    let b: &mut CpuEngine = &mut host;
    let empty = mat([0, 0], vec![]);
    let mut out = mat([0, 0], vec![]);
    b.cholesky_read_into(TensorRead::from_tensor(&empty), (&mut out).into())
        .unwrap();
    let mut values = Tensor::from_vec_col_major([0], Vec::<f64>::new()).unwrap();
    b.eigh_values_read_into(
        TensorRead::from_tensor(&empty),
        EighDriver::default(),
        (&mut values).into(),
    )
    .unwrap();
    b.svd_values_read_into(
        TensorRead::from_tensor(&empty),
        SvdDriver::default(),
        (&mut values).into(),
    )
    .unwrap();
}

/// The direct route has one arm per dtype: run every entry on f32, c32 and c64 operands with
/// compact destinations and compare with the allocating entries.
macro_rules! direct_route_matches_allocating_entries {
    ($name:ident, $t:ty, $real:ty, $make:expr, $mag:expr) => {
        #[test]
        fn $name() {
            let make: fn(f64, f64) -> $t = $make;
            let mag: fn($t) -> f64 = $mag;
            let mut host = CpuEngine::serial();
            let b: &mut CpuEngine = &mut host;
            let n = 3;
            // Hermitian positive definite, and a general tall matrix.
            let herm: Vec<$t> = (0..n * n)
                .map(|k| {
                    let (i, j) = (k % n, k / n);
                    match i.cmp(&j) {
                        std::cmp::Ordering::Equal => make(4.0, 0.0),
                        std::cmp::Ordering::Less => make(0.5, 0.25),
                        std::cmp::Ordering::Greater => make(0.5, -0.25),
                    }
                })
                .collect();
            let herm = Tensor::from_vec_col_major([n, n], herm).unwrap();
            let tall: Vec<$t> = (0..6)
                .map(|k| make(1.0 + k as f64 * 0.5, (k % 3) as f64 - 1.0))
                .collect();
            let tall = Tensor::from_vec_col_major([3, 2], tall).unwrap();
            let rhs: Vec<$t> = (0..6).map(|k| make(k as f64 - 2.0, 0.5)).collect();
            let rhs = Tensor::from_vec_col_major([3, 2], rhs).unwrap();
            let zeros = |shape: &[usize]| -> Tensor {
                let len: usize = shape.iter().product();
                Tensor::from_vec_col_major(shape.to_vec(), vec![<$t>::default(); len]).unwrap()
            };
            let zeros_real = |shape: &[usize]| -> Tensor {
                let len: usize = shape.iter().product();
                Tensor::from_vec_col_major(shape.to_vec(), vec![<$real>::default(); len]).unwrap()
            };
            let same = |got: &Tensor, want: &Tensor| {
                assert_eq!(got.shape(), want.shape());
                assert_eq!(got.dtype(), want.dtype());
                let (g, w) = (got.as_slice::<$t>(), want.as_slice::<$t>());
                match (g, w) {
                    (Ok(g), Ok(w)) => {
                        for (g, w) in g.iter().zip(w) {
                            assert!(mag(*g - *w) < 1.0e-4, "{g:?} vs {w:?}");
                        }
                    }
                    _ => {
                        let (g, w) = (
                            got.as_slice::<$real>().unwrap(),
                            want.as_slice::<$real>().unwrap(),
                        );
                        for (g, w) in g.iter().zip(w) {
                            assert!((g - w).abs() < 1.0e-4, "{g} vs {w}");
                        }
                    }
                }
            };

            let want = b.cholesky_read(TensorRead::from_tensor(&herm)).unwrap();
            let mut out = zeros(&[n, n]);
            b.cholesky_read_into(TensorRead::from_tensor(&herm), (&mut out).into())
                .unwrap();
            same(&out, &want);

            let want = b
                .eigh_with_options_read(TensorRead::from_tensor(&herm), EighOptions::default())
                .unwrap();
            let (mut values, mut vectors) = (zeros_real(&[n]), zeros(&[n, n]));
            b.eigh_read_into(
                TensorRead::from_tensor(&herm),
                EighOptions::default(),
                Eigh {
                    values: (&mut values).into(),
                    vectors: (&mut vectors).into(),
                },
            )
            .unwrap();
            same(&values, &want.values);

            let want = b
                .eigh_values_with_driver_read(TensorRead::from_tensor(&herm), EighDriver::default())
                .unwrap();
            let mut out = zeros_real(&[n]);
            b.eigh_values_read_into(
                TensorRead::from_tensor(&herm),
                EighDriver::default(),
                (&mut out).into(),
            )
            .unwrap();
            same(&out, &want);

            let want = b.svd_read(TensorRead::from_tensor(&tall)).unwrap();
            let (mut u, mut s, mut vh) = (zeros(&[3, 2]), zeros_real(&[2]), zeros(&[2, 2]));
            b.svd_read_into(
                TensorRead::from_tensor(&tall),
                SvdOptions::default(),
                Svd {
                    u: (&mut u).into(),
                    s: (&mut s).into(),
                    vh: (&mut vh).into(),
                },
            )
            .unwrap();
            same(&s, &want.s);

            let want = b
                .svd_values_with_driver_read(TensorRead::from_tensor(&tall), SvdDriver::default())
                .unwrap();
            let mut out = zeros_real(&[2]);
            b.svd_values_read_into(
                TensorRead::from_tensor(&tall),
                SvdDriver::default(),
                (&mut out).into(),
            )
            .unwrap();
            same(&out, &want);

            let want = b
                .qr_with_options_read(TensorRead::from_tensor(&tall), QrOptions::default())
                .unwrap();
            let (mut q, mut r) = (zeros(&[3, 2]), zeros(&[2, 2]));
            b.qr_read_into(
                TensorRead::from_tensor(&tall),
                QrOptions::default(),
                Qr {
                    q: (&mut q).into(),
                    r: (&mut r).into(),
                },
            )
            .unwrap();
            same(&q, &want.q);
            same(&r, &want.r);

            let want = b
                .triangular_solve_read(
                    TensorRead::from_tensor(&herm),
                    TensorRead::from_tensor(&rhs),
                    true,
                    true,
                    false,
                    false,
                )
                .unwrap();
            let mut x = zeros(&[3, 2]);
            b.triangular_solve_read_into(
                TensorRead::from_tensor(&herm),
                TensorRead::from_tensor(&rhs),
                true,
                true,
                false,
                false,
                (&mut x).into(),
            )
            .unwrap();
            same(&x, &want);

            let zeros_i64 = |shape: &[usize]| -> Tensor {
                let len: usize = shape.iter().product();
                Tensor::from_vec_col_major(shape.to_vec(), vec![-1_i64; len]).unwrap()
            };

            let want = b.lu_read(TensorRead::from_tensor(&tall)).unwrap();
            let (mut p, mut l, mut u, mut parity) =
                (zeros(&[3, 3]), zeros(&[3, 2]), zeros(&[2, 2]), zeros(&[]));
            b.lu_read_into(
                TensorRead::from_tensor(&tall),
                Lu {
                    p: (&mut p).into(),
                    l: (&mut l).into(),
                    u: (&mut u).into(),
                    parity: (&mut parity).into(),
                },
            )
            .unwrap();
            same(&p, &want.p);
            same(&l, &want.l);
            same(&u, &want.u);
            same(&parity, &want.parity);

            let want = b.full_piv_lu_read(TensorRead::from_tensor(&tall)).unwrap();
            let (mut p, mut l, mut u, mut q, mut parity) = (
                zeros(&[3, 3]),
                zeros(&[3, 2]),
                zeros(&[2, 2]),
                zeros(&[2, 2]),
                zeros_real(&[]),
            );
            b.full_piv_lu_read_into(
                TensorRead::from_tensor(&tall),
                FullPivLu {
                    p: (&mut p).into(),
                    l: (&mut l).into(),
                    u: (&mut u).into(),
                    q: (&mut q).into(),
                    parity: (&mut parity).into(),
                },
            )
            .unwrap();
            same(&p, &want.p);
            same(&l, &want.l);
            same(&u, &want.u);
            same(&q, &want.q);
            same(&parity, &want.parity);

            let trunc = FullPivLuTruncation::default().rel_tol(1.0e-5);
            let want = b
                .full_piv_lu_truncated_read(TensorRead::from_tensor(&tall), trunc)
                .unwrap();
            let (mut p, mut l, mut u, mut q, mut parity, mut rank) = (
                zeros(&[3, 3]),
                zeros(&[3, 2]),
                zeros(&[2, 2]),
                zeros(&[2, 2]),
                zeros_real(&[]),
                zeros_i64(&[]),
            );
            b.full_piv_lu_truncated_read_into(
                TensorRead::from_tensor(&tall),
                trunc,
                FullPivLuTruncated {
                    p: (&mut p).into(),
                    l: (&mut l).into(),
                    u: (&mut u).into(),
                    q: (&mut q).into(),
                    parity: (&mut parity).into(),
                    rank: (&mut rank).into(),
                },
            )
            .unwrap();
            same(&p, &want.p);
            same(&l, &want.l);
            same(&u, &want.u);
            same(&q, &want.q);
            same(&parity, &want.parity);
            assert_eq!(
                rank.as_slice::<i64>().unwrap(),
                want.rank.as_slice::<i64>().unwrap()
            );

            let rrqr_opts = RankRevealingQrOptions::default().rtol(1.0e-5);
            let want = b
                .rank_revealing_qr_read(TensorRead::from_tensor(&tall), rrqr_opts)
                .unwrap();
            let (mut q, mut r, mut perm, mut rank) = (
                zeros(&[3, 2]),
                zeros(&[2, 2]),
                zeros_i64(&[2]),
                zeros_i64(&[]),
            );
            b.rank_revealing_qr_read_into(
                TensorRead::from_tensor(&tall),
                rrqr_opts,
                RankRevealingQrResult {
                    q: (&mut q).into(),
                    r: (&mut r).into(),
                    column_permutation: (&mut perm).into(),
                    rank: (&mut rank).into(),
                },
            )
            .unwrap();
            same(&q, &want.q);
            same(&r, &want.r);
            assert_eq!(
                perm.as_slice::<i64>().unwrap(),
                want.column_permutation.as_slice::<i64>().unwrap()
            );
            assert_eq!(
                rank.as_slice::<i64>().unwrap(),
                want.rank.as_slice::<i64>().unwrap()
            );
        }
    };
}

direct_route_matches_allocating_entries!(
    direct_route_f32_arm,
    f32,
    f32,
    |re, _im| re as f32,
    |x| f64::from(x.abs())
);
direct_route_matches_allocating_entries!(
    direct_route_c32_arm,
    Complex32,
    f32,
    |re, im| Complex32::new(re as f32, im as f32),
    |z| f64::from(z.norm())
);
direct_route_matches_allocating_entries!(
    direct_route_c64_arm,
    Complex64,
    f64,
    |re, im| Complex64::new(re, im),
    |z| z.norm()
);

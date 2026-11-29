//! tenferro-rs#2705: fixed-layout binary contraction replayed on borrowed buffers.

use num_complex::Complex64;
use tenferro_cpu::{CpuEngine, DotLayout, PreparedDot};
use tenferro_tensor::{DotGeneralConfig, Tensor, TensorDot, TensorRead, TensorWrite};

fn c(i: usize, salt: f64) -> Complex64 {
    Complex64::new(
        ((i * 7 + 3) % 11) as f64 * 0.25 + salt,
        ((i * 5 + 1) % 13) as f64 * 0.125 - salt,
    )
}

fn mat(n: usize, salt: f64) -> Vec<Complex64> {
    (0..n * n).map(|i| c(i, salt)).collect()
}

/// `[m,k] x [k,n]`, contracting lhs axis 1 with rhs axis 0.
fn matmul_config() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1usize].as_slice().into(),
        rhs_contracting_dims: [0usize].as_slice().into(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    }
}

/// The ordinary dot path on the same engine.
fn ordinary(engine: &mut CpuEngine, n: usize, a: &[Complex64], b: &[Complex64]) -> Vec<Complex64> {
    let a = Tensor::from_vec_col_major(vec![n, n], a.to_vec()).unwrap();
    let b = Tensor::from_vec_col_major(vec![n, n], b.to_vec()).unwrap();
    let mut out =
        Tensor::from_vec_col_major(vec![n, n], vec![Complex64::default(); n * n]).unwrap();
    engine
        .dot_general_read_into(
            TensorRead::from_tensor(&a),
            TensorRead::from_tensor(&b),
            &matmul_config(),
            TensorWrite::Tensor(&mut out),
        )
        .unwrap();
    out.as_slice::<Complex64>().unwrap().to_vec()
}

fn prepare(engine: &mut CpuEngine, n: usize) -> PreparedDot<Complex64> {
    let layout = DotLayout::col_major(&[n, n]);
    engine
        .with_exec(|exec| {
            PreparedDot::new(
                exec,
                layout.clone(),
                layout.clone(),
                layout,
                &matmul_config(),
            )
        })
        .unwrap()
        .unwrap()
}

fn replay_pair(
    engine: &mut CpuEngine,
    plan: &PreparedDot<Complex64>,
    g: &[Complex64],
    x: &[Complex64],
    gx: &mut [Complex64],
    gxg: &mut [Complex64],
) {
    let (one, zero) = (Complex64::new(1.0, 0.0), Complex64::default());
    // GX then (GX)G inside ONE engine session.
    engine
        .with_exec(|exec| {
            plan.execute_in(exec, one, g, x, zero, gx)?;
            plan.execute_in(exec, one, gx, g, zero, gxg)
        })
        .unwrap()
        .unwrap();
}

#[test]
fn two_products_in_one_session_match_the_ordinary_path_bitwise() {
    for n in [3usize, 5, 33] {
        let mut engine = CpuEngine::serial();
        let plan = prepare(&mut engine, n);
        let (g, x) = (mat(n, 0.1), mat(n, -0.3));
        let (mut gx, mut gxg) = (
            vec![Complex64::default(); n * n],
            vec![Complex64::default(); n * n],
        );
        replay_pair(&mut engine, &plan, &g, &x, &mut gx, &mut gxg);
        let want_gx = ordinary(&mut engine, n, &g, &x);
        let want_gxg = ordinary(&mut engine, n, &want_gx, &g);
        assert_eq!(gx, want_gx, "GX, side {n}");
        assert_eq!(gxg, want_gxg, "(GX)G, side {n}");
    }
}

#[test]
fn replay_on_other_buffers_of_the_same_layout_gives_the_same_results_with_no_plan_lookups() {
    let n = 5;
    let mut engine = CpuEngine::serial();
    let plan = prepare(&mut engine, n);
    let before = engine.plan_cache().contraction_stats();
    for round in 0..4 {
        let salt = round as f64;
        let (g, x) = (mat(n, 0.2 + salt), mat(n, -0.4 * salt));
        let (mut gx, mut gxg) = (
            vec![Complex64::default(); n * n],
            vec![Complex64::default(); n * n],
        );
        replay_pair(&mut engine, &plan, &g, &x, &mut gx, &mut gxg);
        let want = ordinary(&mut engine, n, &g, &x);
        assert_eq!(gx, want, "round {round}");
        let want2 = ordinary(&mut engine, n, &want, &g);
        assert_eq!(gxg, want2, "round {round}");
    }
    // The ordinary calls above go through the cache; the replays must not. Count
    // lookups by replaying alone against a fresh snapshot.
    let snapshot = engine.plan_cache().contraction_stats();
    let (g, x) = (mat(n, 0.9), mat(n, 0.1));
    let (mut gx, mut gxg) = (
        vec![Complex64::default(); n * n],
        vec![Complex64::default(); n * n],
    );
    for _ in 0..10 {
        replay_pair(&mut engine, &plan, &g, &x, &mut gx, &mut gxg);
    }
    let after = engine.plan_cache().contraction_stats();
    assert_eq!((after.hits, after.misses), (snapshot.hits, snapshot.misses));
    let _ = before;
}

#[test]
fn a_buffer_that_does_not_cover_its_layout_is_rejected_before_any_write() {
    let n = 4;
    let mut engine = CpuEngine::serial();
    let plan = prepare(&mut engine, n);
    let (g, x) = (mat(n, 0.1), mat(n, 0.2));
    let sentinel = Complex64::new(-7.0, 7.0);
    let mut out = vec![sentinel; n * n];
    let (one, zero) = (Complex64::new(1.0, 0.0), Complex64::default());
    assert!(plan
        .execute(&mut engine, one, &g[..n * n - 1], &x, zero, &mut out)
        .is_err());
    assert!(plan
        .execute(&mut engine, one, &g, &x[..3], zero, &mut out)
        .is_err());
    let mut short = vec![sentinel; n * n - 1];
    assert!(plan
        .execute(&mut engine, one, &g, &x, zero, &mut short)
        .is_err());
    assert!(out.iter().chain(short.iter()).all(|v| *v == sentinel));
}

#[test]
fn a_different_thread_budget_is_refused() {
    let n = 4;
    let mut serial = CpuEngine::serial();
    let plan = prepare(&mut serial, n);
    let mut wide = CpuEngine::new(tenferro_cpu::Pool::builder().threads(2).build().unwrap());
    let (g, x) = (mat(n, 0.1), mat(n, 0.2));
    let mut out = vec![Complex64::default(); n * n];
    let one = Complex64::new(1.0, 0.0);
    assert!(plan
        .execute(&mut wide, one, &g, &x, Complex64::default(), &mut out)
        .is_err());
}

//! One exported symbol that runs the #2764 SDP-like mix (cholesky, triangular solve, eigh, svd,
//! solve, GEMM) on `f64` through `&mut dyn Engine`.
//!
//! The trait object is kept alive with `black_box`, as a consumer's engine handle would be, so the
//! vtable pins every `Engine` method the build contains. The matrices are fixed, so the symbol is
//! deterministic.

use std::hint::black_box;

use tenferro_cpu::CpuEngine;
#[cfg(feature = "linalg")]
use tenferro_linalg::LinalgOps;
#[cfg(all(feature = "linalg", not(feature = "cholesky-only")))]
use tenferro_linalg::TriangularSolveOptions;
use tenferro_tensor::{DotGeneralConfig, Engine, Tensor, TensorRead};

fn spd(n: usize) -> Tensor {
    // A diagonally dominant symmetric matrix, column-major.
    let data: Vec<f64> = (0..n * n)
        .map(|k| {
            let (i, j) = (k % n, k / n);
            if i == j {
                n as f64 + 1.0
            } else {
                1.0 / (1.0 + i.abs_diff(j) as f64)
            }
        })
        .collect();
    Tensor::from_vec_col_major(vec![n, n], data).expect("fixed shape")
}

/// The engine ops the mix is built from, on `f64` and (when compiled in) `c64`; no `tenferro-linalg`.
#[cfg_attr(feature = "cholesky-only", allow(dead_code))]
fn run_engine_ops(n: usize, engine: &mut dyn Engine) -> tenferro_tensor::Result<f64> {
    let a = spd(n);
    let config = DotGeneralConfig {
        lhs_contracting_dims: [1usize].as_slice().into(),
        rhs_contracting_dims: [0usize].as_slice().into(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    let sum = engine.add_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&a))?;
    let e = engine.exp_read(TensorRead::from_tensor(&sum))?;
    let g = engine.dot_general_read(
        TensorRead::from_tensor(&e),
        TensorRead::from_tensor(&a),
        &config,
    )?;
    let r = engine.reduce_sum_read(TensorRead::from_tensor(&g), &[0])?;
    let mut total = r.as_slice::<f64>()?.iter().sum::<f64>();
    #[cfg(feature = "dtype-c64")]
    {
        let z: Vec<tenferro_tensor::Complex64> = a
            .as_slice::<f64>()?
            .iter()
            .map(|&x| tenferro_tensor::Complex64::new(x, -x))
            .collect();
        let z = Tensor::from_vec_col_major(vec![n, n], z)?;
        let zz = engine.dot_general_read(
            TensorRead::from_tensor(&z),
            TensorRead::from_tensor(&z),
            &config,
        )?;
        total += zz.as_slice::<tenferro_tensor::Complex64>()?.iter().map(|c| c.re).sum::<f64>();
    }
    Ok(total)
}

#[cfg(all(feature = "linalg", not(feature = "cholesky-only")))]
fn run_linalg(n: usize, engine: &mut dyn Engine) -> tenferro_tensor::Result<f64> {
    let a = spd(n);
    let b = spd(n);
    let l = a.cholesky(engine)?;
    let x = a.triangular_solve_with(&b, &TriangularSolveOptions::default(), engine)?;
    let tenferro_linalg::Eigh {
        values: w,
        vectors: v,
    } = a.eigh(engine)?;
    let tenferro_linalg::Svd { u, s, vh: vt } = a.svd(engine)?;
    let y = a.solve(&b, engine)?;
    let config = DotGeneralConfig {
        lhs_contracting_dims: [1usize].as_slice().into(),
        rhs_contracting_dims: [0usize].as_slice().into(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    let g = engine.dot_general_read(
        TensorRead::from_tensor(&u),
        TensorRead::from_tensor(&vt),
        &config,
    )?;
    let mut total = 0.0;
    for t in [&l, &x, &w, &v, &s, &y, &g] {
        total += t.as_slice::<f64>()?.iter().sum::<f64>();
    }
    Ok(total)
}

/// The #2764 cholesky probe: a single `cholesky` through `&mut dyn Engine` and nothing else.
///
/// # Examples
///
/// The crate is built as a `cdylib` only, so rustdoc does not compile this example; it is the
/// call a consumer of the shared library makes.
///
/// ```
/// let checksum = tenferro_size_probe::tenferro_size_probe_mix(8);
/// assert!(checksum.is_finite());
/// ```
#[cfg(feature = "cholesky-only")]
#[no_mangle]
pub extern "C" fn tenferro_size_probe_mix(n: usize) -> f64 {
    let mut engine = CpuEngine::serial();
    let handle: &mut dyn Engine = black_box(&mut engine);
    spd(n)
        .cholesky(handle)
        .and_then(|l| Ok(l.as_slice::<f64>()?.iter().sum::<f64>()))
        .unwrap_or(f64::NAN)
}

/// Runs the mix on an `n x n` problem and returns the checksum (NaN on error).
///
/// # Examples
///
/// The crate is built as a `cdylib` only, so rustdoc does not compile this example; it is the
/// call a consumer of the shared library makes.
///
/// ```
/// let checksum = tenferro_size_probe::tenferro_size_probe_mix(8);
/// assert!(checksum.is_finite());
/// ```
#[cfg(not(feature = "cholesky-only"))]
#[no_mangle]
pub extern "C" fn tenferro_size_probe_mix(n: usize) -> f64 {
    let mut engine = CpuEngine::serial();
    let handle: &mut dyn Engine = black_box(&mut engine);
    #[cfg_attr(not(feature = "linalg"), allow(unused_mut))]
    let mut total = run_engine_ops(n, &mut *handle);
    #[cfg(feature = "linalg")]
    {
        total = total.and_then(|t| run_linalg(n, &mut *handle).map(|l| t + l));
    }
    total.unwrap_or(f64::NAN)
}

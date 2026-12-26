//! Complex blocked `A^H B` into a caller-owned destination view.
//!
//! Run from the repository root:
//!
//! ```text
//! cargo run -p tenferro-linalg --example blocked_accumulation
//! ```
//!
//! `A` is `[K, M]`, `B` is `[K, N]`, and `C` is an `[M, N]` offset/strided
//! subview of a larger guard-filled parent buffer. The contraction axis `K` is
//! tiled with a non-divisible final tile: the first tile overwrites a
//! NaN-poisoned `C`, later tiles accumulate into it, and a separate scaled
//! update exercises `Dest::scaled`. A zero-tile (`K = 0`) input performs one
//! overwrite contraction on the empty axis so `C` becomes zero rather than
//! keeping its poison. The blocked and scaled results are checked against
//! allocating equivalents, and the guard elements outside `C` are unchanged.

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{CoreOps, DotGeneralConfig};
use tenferro_tensor::{Conj, Dest, DotGeneralOptions, StridedSliceSpec, TypedTensor};

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

fn values(len: usize, salt: usize) -> Vec<Complex64> {
    (0..len)
        .map(|i| {
            let re = ((i * 7 + salt * 13) % 19) as f64 * 0.25 - 2.0;
            let im = ((i * 11 + salt * 5) % 17) as f64 * 0.25 - 1.75;
            Complex64::new(re, im)
        })
        .collect()
}

fn ah_b_config() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [0usize].as_slice().into(),
        rhs_contracting_dims: [0usize].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    }
}

/// `C <- A^H B` tiled over `K`, writing into `C`'s view in `parent`.
///
/// The first tile overwrites `C`; every later tile accumulates. If `K == 0`
/// there are no tiles, so one overwrite contraction on the empty axis writes
/// zeros into `C` instead of leaving the poisoned destination untouched.
fn blocked_ah_b(
    a: &TypedTensor<Complex64>,
    b: &TypedTensor<Complex64>,
    tile: usize,
    parent: &mut TypedTensor<Complex64>,
    out_specs: &[StridedSliceSpec],
    engine: &mut CpuEngine,
) -> Outcome<()> {
    let k = a.shape()[0];
    let options = DotGeneralOptions::default().lhs(Conj::Yes);
    // The parent storage lives outside the loop; each call takes a fresh
    // metadata-only view into the caller-owned C region.
    let mut first = true;
    let mut start = 0usize;
    while start < k {
        let stop = (start + tile).min(k);
        let a_tile = a.as_view().slice_view(&[
            StridedSliceSpec::new(start as isize, Some(stop as isize), 1),
            StridedSliceSpec::all(),
        ])?;
        let b_tile = b.as_view().slice_view(&[
            StridedSliceSpec::new(start as isize, Some(stop as isize), 1),
            StridedSliceSpec::all(),
        ])?;
        let mut parent_view = parent.as_view_mut();
        let dest_view = parent_view.slice_view(out_specs)?;
        let dest = if first {
            Dest::overwrite(dest_view)
        } else {
            Dest::accumulate(dest_view)
        };
        a_tile.dot_general_into(&b_tile, ah_b_config(), &options, engine, dest)?;
        first = false;
        start = stop;
    }
    if first {
        let mut parent_view = parent.as_view_mut();
        let dest_view = parent_view.slice_view(out_specs)?;
        a.dot_general_into(
            b,
            ah_b_config(),
            &options,
            engine,
            Dest::overwrite(dest_view),
        )?;
    }
    Ok(())
}

fn c_values(
    parent: &TypedTensor<Complex64>,
    out_specs: &[StridedSliceSpec],
    m: usize,
    n: usize,
) -> Outcome<Vec<Complex64>> {
    let view = parent.as_view().slice_view(out_specs)?;
    let mut values = Vec::with_capacity(m * n);
    for col in 0..n {
        for row in 0..m {
            values.push(*view.get(&[row, col]).ok_or("C index out of bounds")?);
        }
    }
    Ok(values)
}

fn assert_close(got: &[Complex64], want: &[Complex64], k: usize, label: &str) -> Outcome<f64> {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, value) in got.iter().enumerate() {
        assert!(
            value.re.is_finite() && value.im.is_finite(),
            "{label}: got[{i}] is not finite: {value}"
        );
    }
    for (i, value) in want.iter().enumerate() {
        assert!(
            value.re.is_finite() && value.im.is_finite(),
            "{label}: want[{i}] is not finite: {value}"
        );
    }
    let scale = want
        .iter()
        .map(|value| value.norm())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).norm())
        .fold(0.0_f64, |worst, diff| {
            if !diff.is_finite() || diff > worst {
                diff
            } else {
                worst
            }
        });
    let relative = worst / scale;
    let tolerance = 64.0 * k.max(1) as f64 * f64::EPSILON;
    assert!(
        relative <= tolerance,
        "{label}: relative max error {relative:.3e} exceeds {tolerance:.3e}"
    );
    Ok(relative)
}

fn assert_guards(
    parent: &TypedTensor<Complex64>,
    m: usize,
    n: usize,
    guard: Complex64,
) -> Outcome<()> {
    let view = parent.as_view();
    for col in 0..parent.shape()[1] {
        for row in 0..parent.shape()[0] {
            let in_c = (1..=m).contains(&row) && (1..=n).contains(&col);
            if !in_c {
                let got = *view.get(&[row, col]).ok_or("guard index out of bounds")?;
                assert_eq!(got, guard, "guard element ({row}, {col}) changed");
            }
        }
    }
    Ok(())
}

fn main() -> Outcome<()> {
    let mut engine = CpuEngine::serial();
    let (m, n, k, tile) = (5usize, 4usize, 10usize, 4usize);
    let a = TypedTensor::<Complex64>::from_vec_col_major(vec![k, m], values(k * m, 41))?;
    let b = TypedTensor::<Complex64>::from_vec_col_major(vec![k, n], values(k * n, 42))?;

    let guard = Complex64::new(99.5, -42.25);
    let poison = Complex64::new(f64::NAN, f64::NAN);
    let out_specs = [
        StridedSliceSpec::new(1, Some(1 + m as isize), 1),
        StridedSliceSpec::new(1, Some(1 + n as isize), 1),
    ];
    let mut parent = TypedTensor::<Complex64>::from_vec_col_major(
        vec![m + 2, n + 2],
        vec![guard; (m + 2) * (n + 2)],
    )?;
    {
        let mut parent_view = parent.as_view_mut();
        let mut c = parent_view.slice_view(&out_specs)?;
        for col in 0..n {
            for row in 0..m {
                *c.get_mut(&[row, col]).ok_or("C index out of bounds")? = poison;
            }
        }
    }

    let options = DotGeneralOptions::default().lhs(Conj::Yes);
    let reference = a.dot_general_with(&b, ah_b_config(), &options, &mut engine)?;
    let reference_values = reference.host_data()?;

    blocked_ah_b(&a, &b, tile, &mut parent, &out_specs, &mut engine)?;
    let blocked = c_values(&parent, &out_specs, m, n)?;
    let blocked_error = assert_close(&blocked, reference_values, k, "blocked A^H B")?;
    assert_guards(&parent, m, n, guard)?;

    let initial = values(m * n, 43);
    {
        let mut parent_view = parent.as_view_mut();
        let mut c = parent_view.slice_view(&out_specs)?;
        for col in 0..n {
            for row in 0..m {
                *c.get_mut(&[row, col]).ok_or("C index out of bounds")? = initial[row + m * col];
            }
        }
    }
    let alpha = Complex64::new(0.75, -1.25);
    let beta = Complex64::new(-0.5, 0.5);
    {
        let mut parent_view = parent.as_view_mut();
        let dest_view = parent_view.slice_view(&out_specs)?;
        a.dot_general_into(
            &b,
            ah_b_config(),
            &options,
            &mut engine,
            Dest::scaled(dest_view, alpha, beta),
        )?;
    }
    let expected_scaled: Vec<Complex64> = reference_values
        .iter()
        .zip(&initial)
        .map(|(&product, &old)| alpha * product + beta * old)
        .collect();
    let scaled = c_values(&parent, &out_specs, m, n)?;
    let scaled_error = assert_close(&scaled, &expected_scaled, k, "scaled update")?;
    assert_guards(&parent, m, n, guard)?;

    let a_empty = TypedTensor::<Complex64>::from_vec_col_major(vec![0, m], Vec::new())?;
    let b_empty = TypedTensor::<Complex64>::from_vec_col_major(vec![0, n], Vec::new())?;
    let mut zero_parent = TypedTensor::<Complex64>::from_vec_col_major(
        vec![m + 2, n + 2],
        vec![guard; (m + 2) * (n + 2)],
    )?;
    {
        let mut parent_view = zero_parent.as_view_mut();
        let mut c = parent_view.slice_view(&out_specs)?;
        for col in 0..n {
            for row in 0..m {
                *c.get_mut(&[row, col]).ok_or("C index out of bounds")? = poison;
            }
        }
    }
    blocked_ah_b(
        &a_empty,
        &b_empty,
        tile,
        &mut zero_parent,
        &out_specs,
        &mut engine,
    )?;
    let zeroed = c_values(&zero_parent, &out_specs, m, n)?;
    let zeros = vec![Complex64::new(0.0, 0.0); m * n];
    assert_close(&zeroed, &zeros, 0, "zero tiles")?;
    assert_guards(&zero_parent, m, n, guard)?;

    println!(
        "{} tiles (final width {}): blocked residual {:.1e}; scaled update residual {:.1e}; \
         zero tiles wrote zeros; guards preserved",
        k.div_ceil(tile),
        k % tile,
        blocked_error,
        scaled_error
    );
    Ok(())
}

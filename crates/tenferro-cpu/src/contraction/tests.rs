//! Lower-provider error mapping for the contraction boundary.
//!
//! The new provider errors (`Workspace`, declined strategies) must reach the
//! tensor boundary as typed sources, not as Internal or string-only failures.

use std::error::Error as _;

use super::{default_faer_limit, LowerContractionError};
use tenferro_tensor::{Error as TensorError, ErrorKind};

fn has_source<T: std::error::Error + 'static>(error: &TensorError) -> bool {
    error
        .source()
        .and_then(|source| source.downcast_ref::<T>())
        .is_some()
}

#[test]
fn cpueinsum_workspace_is_a_typed_runtime_state_failure() {
    let error = cpueinsum::Error::Workspace {
        needed: 16,
        have: 8,
    }
    .into_crate_error("dot_general");
    assert_eq!(error.kind(), ErrorKind::RuntimeState);
    assert!(has_source::<cpueinsum::Error>(&error));
}

#[test]
fn cpueinsum_declined_route_keeps_its_typed_source() {
    let declined = cpueinsum::Error::Contract {
        step: 0,
        source: cpueinsum::tcontract::Error::Unsupported(
            cpueinsum::tcontract::api::Unsupported::Reason("test decline"),
        ),
    };
    let error = declined.into_crate_error("dot_general");
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert!(has_source::<cpueinsum::Error>(&error));
}

#[test]
fn bare_tcontract_decline_keeps_its_typed_source() {
    let error = cpueinsum::tcontract::Error::Unsupported(
        cpueinsum::tcontract::api::Unsupported::Reason("test decline"),
    )
    .into_crate_error("dot_general");
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert!(has_source::<cpueinsum::tcontract::Error>(&error));
}

/// Plan-slot reuse (#2314): the fallback paths of [`BinaryCache::plan`].
///
/// A miss rebuilds the slot's plan in place only when the stored plan is
/// exclusively owned and of the requested scalar type. These cover the two
/// fallbacks and the failed preparation that must leave the slot untouched.
mod plan_slot_reuse {
    use super::super::{
        BinaryCache, BinaryPlan, BufferPool, ExecutionResources, Key, Layout,
        LowerContractionError, Scalar, SliceAccumulationSource,
    };
    use cpueinsum::tcontract::api::DType;
    use std::sync::Arc;
    use tenferro_tensor::DotGeneralConfig;

    /// The rank-2 matmul config: `lhs[m, k] * rhs[k, n]`.
    fn matmul_config() -> DotGeneralConfig {
        DotGeneralConfig {
            lhs_contracting_dims: [1].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        }
    }

    /// The cache key of a dense, column-major `lhs[m, k] * rhs[k_in, n]`.
    fn key(dtype: DType, (m, k, k_in, n): (usize, usize, usize, usize)) -> Key {
        let lhs_strides = [1isize, m as isize];
        let rhs_strides = [1isize, k_in as isize];
        let out_strides = [1isize, m as isize];
        Key {
            dtype,
            lhs: Layout::new(&[m, k], &lhs_strides, 0),
            rhs: Layout::new(&[k_in, n], &rhs_strides, 0),
            out: Layout::new(&[m, n], &out_strides, 0),
            lhs_conj: false,
            rhs_conj: false,
            budget: 1,
        }
    }

    /// Run one prepared plan on dense column-major buffers.
    fn run<T: Scalar>(
        plan: &BinaryPlan<T>,
        alpha: T,
        beta: T,
        lhs: &[T],
        rhs: &[T],
        out: &mut [T],
    ) -> crate::Result<()> {
        let mut resources = ExecutionResources::new(None);
        let mut exec = resources.exec(Default::default());
        let mut buffers = BufferPool::new();
        let _ = &mut buffers;
        plan.execute_slices_accum(
            &mut exec,
            alpha,
            (lhs, 0),
            (rhs, 0),
            beta,
            SliceAccumulationSource::Output,
            (out, 0),
        )
        .map(|_| ())
        .map_err(|error| error.into_crate_error("dot_general"))
    }

    fn assert_matmul((m, k, n): (usize, usize, usize), (a, b, want): (&[f64], &[f64], &[f64])) {
        for l in 0..n {
            for i in 0..m {
                let mut sum = 0.0;
                for j in 0..k {
                    sum += a[i + m * j] * b[j + k * l];
                }
                assert!(
                    (want[i + m * l] - sum).abs() < 1e-12,
                    "output[{i}, {l}] = {} != {sum}",
                    want[i + m * l]
                );
            }
        }
    }

    /// A caller that still runs the old plan gets a fresh `Arc`; the plan it
    /// holds keeps its own geometry and the slot takes the new one.
    #[test]
    fn a_shared_plan_survives_a_different_key_miss() {
        let mut cache = BinaryCache::default();
        let config = matmul_config();
        let first_key = key(DType::F64, (2, 3, 3, 4));
        let second_key = key(DType::F64, (3, 2, 2, 2));
        let held = cache
            .plan::<f64>(Some(0), 1, first_key.clone(), &config)
            .expect("first plan");
        let stored = cache
            .plan::<f64>(Some(0), 1, second_key.clone(), &config)
            .expect("second plan");

        // The slot held the plan exclusively only while nobody ran it; the caller
        // still holds `held`, so the miss must allocate a new `Arc`.
        assert!(!Arc::ptr_eq(&held, &stored));
        assert_eq!(cache.stats().misses, 2);
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(
            cache.slots[0].as_ref().map(|entry| entry.key.clone()),
            Some(second_key)
        );

        // The held plan still executes its own 2x3 * 3x4 geometry correctly.
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [1.0, 0.0, -1.0, 2.0, 0.5, 1.0, 3.0, -2.0, 1.0, 1.0, 0.0, 2.0];
        let mut want = [0.0f64; 8];
        run(&held, 1.0, 0.0, &a, &b, &mut want).expect("the held plan still runs");
        assert_matmul((2, 3, 4), (&a, &b, &want));

        // And so does the new plan the slot now holds.
        let a = [1.0, 2.0, -1.0, 0.5, 3.0, 4.0];
        let b = [2.0, -1.0, 0.5, 1.0];
        let mut want = [0.0f64; 6];
        run(&stored, 1.0, 0.0, &a, &b, &mut want).expect("the new plan runs");
        assert_matmul((3, 2, 2), (&a, &b, &want));
    }

    /// The same slot holding an exclusively owned plan of another scalar type
    /// allocates a new `Arc` rather than reinterpreting the old one.
    #[test]
    fn a_different_scalar_type_replaces_the_slot_plan() {
        let mut cache = BinaryCache::default();
        let config = matmul_config();
        let stored = cache
            .plan::<f64>(Some(0), 1, key(DType::F64, (2, 2, 2, 2)), &config)
            .expect("f64 plan");
        // Release the f64 plan so the slot owns it exclusively; the type
        // mismatch, not the refcount, is then what forces a new `Arc`.
        drop(stored);

        let stored_f32 = cache
            .plan::<f32>(Some(0), 1, key(DType::F32, (2, 2, 2, 2)), &config)
            .expect("f32 plan");
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [1.0f32, -1.0, 0.5, 2.0];
        let mut out = [0.0f32; 4];
        run(&stored_f32, 1.0, 0.0, &a, &b, &mut out).expect("the f32 plan runs");
        // Column-major: [[1, 3], [2, 4]] * [[1, 0.5], [-1, 2]].
        assert_eq!(out, [-2.0, -2.0, 6.5, 9.0]);
        assert_eq!(
            cache.slots[0].as_ref().map(|entry| entry.key.dtype),
            Some(DType::F32)
        );
    }

    /// A preparation that fails must not reach the slot: the previous entry
    /// stays byte-for-byte usable and only the miss counter moves.
    #[test]
    fn a_failed_preparation_leaves_the_previous_entry_usable() {
        let mut cache = BinaryCache::default();
        let config = matmul_config();
        let good_key = key(DType::F64, (2, 3, 3, 4));
        let plan = cache
            .plan::<f64>(Some(0), 1, good_key.clone(), &config)
            .expect("stored plan");
        let before = cache.stats();

        // Contracting 3 against 4 is rejected while the plan is prepared.
        let bad_key = key(DType::F64, (2, 3, 4, 2));
        let failed = cache.plan::<f64>(Some(0), 1, bad_key, &config);
        assert!(failed.is_err(), "a mismatched contraction must fail");
        let after = cache.stats();
        assert_eq!(after.misses, before.misses + 1);
        assert_eq!(after.hits, before.hits);
        assert_eq!(after.evictions, before.evictions);
        assert_eq!(
            cache.slots[0].as_ref().map(|entry| entry.key.clone()),
            Some(good_key)
        );

        // The untouched entry still holds the same, still-correct plan.
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        let mut want = [0.0f64; 8];
        run(&plan, 1.0, 0.0, &a, &b, &mut want).expect("the previous plan still runs");
        assert_matmul((2, 3, 4), (&a, &b, &want));
    }
}

/// tcontract's own c64 bound: above this volume its default `FaerLimit` sends
/// c64 to the packed driver.
const DEFAULT_C64_BOUND: u64 = 1 << 17;

/// Every `HostClass` variant, reached through an exhaustive `match`: adding a
/// variant in `threadteam` makes this function fail to compile until the list is
/// updated, so the enumeration in the test below cannot silently miss one.
fn every_host_class() -> [threadteam::HostClass; 6] {
    use threadteam::HostClass;
    match HostClass::Generic {
        HostClass::X86_64Avx512
        | HostClass::X86_64Avx2
        | HostClass::X86_64Scalar
        | HostClass::Aarch64Apple
        | HostClass::Aarch64
        | HostClass::Generic => [
            HostClass::X86_64Avx512,
            HostClass::X86_64Avx2,
            HostClass::X86_64Scalar,
            HostClass::Aarch64Apple,
            HostClass::Aarch64,
            HostClass::Generic,
        ],
    }
}

/// Every `HostClass` variant lifts the c64 bound at a thread budget of one on a
/// `native` build, and no other budget or dtype moves.
///
/// The list comes from an exhaustive `match`, so the fence is the compiler
/// (#2524): the defect was not that a class was forgotten, it was that the rule
/// was a match arm over a growing enum. A narrowing added without a measurement
/// fails here.
#[test]
fn serial_native_lifts_the_c64_bound_on_every_host_class() {
    let hosts = every_host_class();
    for host in hosts {
        let serial = default_faer_limit(host, 1);
        assert_eq!(
            serial,
            cpueinsum::tcontract::FaerLimit::NONE,
            "{} at a budget of one must lift the c64 bound",
            host.name()
        );
        for budget in [2, 4] {
            let limit = default_faer_limit(host, budget);
            assert_eq!(
                limit.c64,
                Some(DEFAULT_C64_BOUND),
                "{} at a budget of {budget}: only the serial budget lifts the bound",
                host.name()
            );
            assert_eq!(limit.f32, None, "{}: f32 is unbounded", host.name());
            assert_eq!(limit.f64, None, "{}: f64 is unbounded", host.name());
            assert_eq!(limit.c32, None, "{}: c32 is unbounded", host.name());
        }
    }
}

/// How the c64 `FaerLimit` follows the thread budget.
///
/// tcontract's default sends c64 above `m*n*k = 1 << 17` to its packed driver;
/// a serial `native` budget lifts that bound on every host class. A plan is not
/// re-selected per call and one `CpuPlanCache` may be shared by engines of
/// different widths, so the budget is part of the key.
mod faer_limit {
    use crate::contraction::{take_last_plan_route, take_last_route_was_faer};
    use crate::test_support::{cpu_engine, with_cpu_session};
    use tenferro_tensor::{Complex64, DotGeneralConfig, Tensor, TensorDot, TensorRead};
    use threadteam::HostClass;

    fn config() -> DotGeneralConfig {
        DotGeneralConfig {
            lhs_contracting_dims: [1].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        }
    }

    fn data(len: usize, seed: usize) -> Vec<Complex64> {
        (0..len)
            .map(|i| {
                let x = (i * 2654435761 + seed * 40503) % 1009;
                Complex64::new(
                    x as f64 / 503.0 - 1.0,
                    ((x * 7 + i) % 211) as f64 / 105.0 - 1.0,
                )
            })
            .collect()
    }

    fn faer_f64_product(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        use crate::faer::{linalg::matmul::matmul, Accum, Mat, MatRef, Par};
        let mut out = Mat::<f64>::zeros(m, n);
        matmul(
            out.as_mut(),
            Accum::Replace,
            MatRef::from_column_major_slice(a, m, k),
            MatRef::from_column_major_slice(b, k, n),
            1.0,
            Par::Seq,
        );
        (0..n)
            .flat_map(|j| (0..m).map(move |i| (i, j)))
            .map(|(i, j)| *out.as_ref().get(i, j))
            .collect()
    }

    fn faer_product(
        a: &[Complex64],
        b: &[Complex64],
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<Complex64> {
        use crate::faer::{c64, linalg::matmul::matmul, Accum, Mat, MatRef, Par};
        let a: Vec<c64> = a.iter().map(|z| c64::new(z.re, z.im)).collect();
        let b: Vec<c64> = b.iter().map(|z| c64::new(z.re, z.im)).collect();
        let mut out = Mat::<c64>::zeros(m, n);
        matmul(
            out.as_mut(),
            Accum::Replace,
            MatRef::from_column_major_slice(&a, m, k),
            MatRef::from_column_major_slice(&b, k, n),
            c64::new(1.0, 0.0),
            Par::Seq,
        );
        (0..n)
            .flat_map(|j| (0..m).map(move |i| (i, j)))
            .map(|(i, j)| {
                let z = out.as_ref().get(i, j);
                Complex64::new(z.re, z.im)
            })
            .collect()
    }

    /// Distance in representable steps between two finite `f64`s.
    ///
    /// Steps, not a relative tolerance: a relative bound with an absolute floor
    /// (`64 * EPSILON * max(|w|, 1)`, the version this replaced) passes a value
    /// near `1e-3` that is thousands of steps away, so it silently accepts far
    /// more error at small magnitudes than at large ones. The step count means
    /// the same thing everywhere.
    fn ulp_distance(a: f64, b: f64) -> u64 {
        if a == b {
            return 0;
        }
        // Map the sign-magnitude bit pattern onto a monotonic integer line so
        // that adjacent floats are adjacent integers across zero.
        let key = |x: f64| {
            let bits = x.to_bits() as i64;
            if bits < 0 {
                i64::MIN - bits
            } else {
                bits
            }
        };
        key(a).abs_diff(key(b))
    }

    /// Agreement within a normwise bound, not bitwise: `max|g - w| <=
    /// 4 * k * eps * max|w|`. Components can differ by thousands of ULP where a
    /// length-k complex dot product cancels; the bound below is what is checked.
    ///
    /// The two calls reach the same kernel family but not the same entry point:
    /// tcontract multiplies through the colmat conj-aware entry, on a
    /// destination it may leave uninitialized, while the reference here calls
    /// `matmul` on an initialized one, so the accumulation order is not required
    /// to match.
    ///
    /// The bound is normwise and scaled by the contraction length, not
    /// component-wise. A component-wise bound cannot work here: a 141-term
    /// complex dot product with cancellation produces components far below the
    /// accumulation noise, and on x86_64 at `1x141x282` the largest component
    /// disagreement is 2102 steps while the tensor is still computed to its own
    /// scale. The `2 ULP` that #2326 recorded was the *first* offending
    /// component, not the maximum; that assertion stopped at the first one. A
    /// component-wise bound tight enough to catch a broken kernel fails on
    /// correct output, and one loose enough to pass accepts a kernel that lost
    /// most of its accuracy.
    ///
    /// `max|g - w| <= GAMMA_SAFETY * k * eps * max|w|` is the forward bound for a
    /// length-`k` dot product with a safety factor on top. It is scale free and
    /// still rejects what this test exists for: a missing conjugate, a route
    /// change or a degraded kernel move large components by O(|w|), thousands of
    /// times the bound. The measured error in `eps * max|w|` units and the worst
    /// component step count are printed for the record.
    const GAMMA_SAFETY: f64 = 4.0;

    fn run(engine: &mut crate::CpuEngine, a: &Tensor, b: &Tensor) -> Tensor {
        with_cpu_session(engine, |session| {
            session
                .dot_general_read(
                    TensorRead::from_tensor(a),
                    TensorRead::from_tensor(b),
                    &config(),
                )
                .unwrap()
        })
    }

    /// The #1040 shapes: budget one routes to faer above the c64 bound on every
    /// host class, and the result stays within the forward error bound of a
    /// direct faer product.
    #[test]
    fn serial_c64_route_takes_faer_above_the_bound() {
        let host = HostClass::detect();
        for (m, k, n) in [(1, 141, 282), (8, 141, 282), (141, 282, 141)] {
            let (av, bv) = (data(m * k, 1), data(k * n, 2));
            let a = Tensor::from_vec_col_major(vec![m, k], av.clone()).unwrap();
            let b = Tensor::from_vec_col_major(vec![k, n], bv.clone()).unwrap();
            let mut engine = cpu_engine(1).unwrap();
            let _ = take_last_route_was_faer();
            let got = run(&mut engine, &a, &b);
            assert_eq!(
                take_last_route_was_faer(),
                Some(true),
                "{m}x{k}x{n}: {} at a budget of one must route to faer",
                host.name()
            );
            assert_eq!(
                take_last_plan_route().map(|(algorithm, _)| algorithm.name()),
                Some("faer"),
                "{m}x{k}x{n}: the plan report must name the driver that ran"
            );
            let want = faer_product(&av, &bv, m, k, n);
            let got = got.as_slice::<Complex64>().unwrap();
            assert_eq!(got.len(), want.len());
            let mut worst_steps = 0u64;
            let mut max_err: f64 = 0.0;
            let mut scale: f64 = 0.0;
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    g.re.is_finite() && g.im.is_finite() && w.re.is_finite() && w.im.is_finite(),
                    "{m}x{k}x{n}: non-finite value"
                );
                worst_steps = worst_steps.max(ulp_distance(g.re, w.re));
                worst_steps = worst_steps.max(ulp_distance(g.im, w.im));
                max_err = max_err.max((g.re - w.re).abs()).max((g.im - w.im).abs());
                scale = scale.max(w.re.abs()).max(w.im.abs());
            }
            let eps = f64::EPSILON;
            let bound = GAMMA_SAFETY * k as f64 * eps * scale;
            let measured = max_err / (eps * scale);
            assert!(
                max_err <= bound,
                "{m}x{k}x{n}: max error {max_err:e} exceeds {GAMMA_SAFETY} * {k} * eps * {scale:e} = {bound:e}; measured {measured:.1} eps*scale, worst component {worst_steps} ULP"
            );
            println!(
                "{m}x{k}x{n}: {measured:.1} eps*scale measured, {:.1} allowed, worst component {worst_steps} ULP",
                GAMMA_SAFETY * k as f64
            );
        }
    }

    /// The budget is part of the plan key: a plan prepared by a serial engine is
    /// not handed to a wider engine sharing the cache, and back.
    #[test]
    fn shared_plan_cache_separates_budget_classes() {
        let (m, k, n) = (8, 141, 282);
        let a = Tensor::from_vec_col_major(vec![m, k], data(m * k, 1)).unwrap();
        let b = Tensor::from_vec_col_major(vec![k, n], data(k * n, 2)).unwrap();
        let plans = crate::CpuPlanCache::new();
        let mut serial = cpu_engine(1).unwrap().with_plan_cache(plans.clone());
        let mut wide = cpu_engine(4).unwrap().with_plan_cache(plans.clone());
        let _ = run(&mut serial, &a, &b);
        assert_eq!(take_last_route_was_faer(), Some(true));
        let misses = plans.stats().misses;
        let _ = run(&mut wide, &a, &b);
        assert_eq!(
            plans.stats().misses,
            misses + 1,
            "a wider budget must plan again, not reuse the serial plan"
        );
        assert_eq!(
            take_last_route_was_faer(),
            Some(false),
            "a wider budget keeps tcontract's default FaerLimit"
        );
        let _ = run(&mut serial, &a, &b);
        assert_eq!(take_last_route_was_faer(), Some(true));
    }

    /// f64 is unbounded on every host, so the c64 change cannot move it.
    ///
    /// The bits are pinned by the configuration, not by this comparison: `f64`
    /// is `None` for every class and budget, and `None` is also what the
    /// previous code produced, so the plan, kernel and accumulation order are
    /// unchanged. A direct faer matmul is a different entry point and is not
    /// required to agree bitwise, so this checks the route and the error bound.
    #[test]
    fn serial_f64_keeps_the_faer_route() {
        for (m, k, n) in [(8, 141, 282), (141, 282, 141)] {
            let real = |len: usize, seed: usize| -> Vec<f64> {
                (0..len)
                    .map(|i| ((i * 2654435761 + seed * 40503) % 1009) as f64 / 503.0 - 1.0)
                    .collect()
            };
            let (av, bv) = (real(m * k, 1), real(k * n, 2));
            let a = Tensor::from_vec_col_major(vec![m, k], av.clone()).unwrap();
            let b = Tensor::from_vec_col_major(vec![k, n], bv.clone()).unwrap();
            let mut engine = cpu_engine(1).unwrap();
            let _ = take_last_route_was_faer();
            let got = run(&mut engine, &a, &b);
            assert_eq!(
                take_last_route_was_faer(),
                Some(true),
                "{m}x{k}x{n}: f64 above the c64 bound must route to faer"
            );
            let want = faer_f64_product(&av, &bv, m, k, n);
            let got = got.as_slice::<f64>().unwrap();
            let mut max_err: f64 = 0.0;
            let mut scale: f64 = 0.0;
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    g.is_finite() && w.is_finite(),
                    "{m}x{k}x{n}: non-finite value"
                );
                max_err = max_err.max((g - w).abs());
                scale = scale.max(w.abs());
            }
            let bound = GAMMA_SAFETY * k as f64 * f64::EPSILON * scale;
            assert!(
                max_err <= bound,
                "{m}x{k}x{n}: max error {max_err:e} exceeds {bound:e}"
            );
        }
    }
}

/// Batched fixed-size products (#2745): numerics against a direct loop, and the
/// route diagnostic naming the fixed-size kernel, on a first call and on a
/// plan-cache hit.
mod fixed_size_batched {
    use crate::contraction::take_last_dot_route;
    use crate::test_support::{cpu_engine, with_cpu_session};
    use tenferro_tensor::{Complex64, DotGeneralConfig, Tensor, TensorDot};

    fn config() -> DotGeneralConfig {
        DotGeneralConfig {
            lhs_contracting_dims: [1].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [2].as_slice().into(),
            rhs_batch_dims: [2].as_slice().into(),
        }
    }

    /// Operands for one seed. Strides and offsets depend on the seed (not just
    /// an additive shift), so two seeds give decorrelated operands rather than
    /// `B ~ A + const`.
    fn data(len: usize, seed: usize) -> Vec<Complex64> {
        (0..len)
            .map(|i| {
                let x = (i * (13 + 4 * seed) + 11 * seed) % 37;
                let y = (i * (17 + 6 * seed) + 3 * seed) % 29;
                Complex64::new(x as f64 / 31.0, y as f64 / 23.0)
            })
            .collect()
    }

    /// Real operands, drawn from the real part of `data` for the seed.
    fn real(len: usize, seed: usize) -> Vec<f64> {
        data(len, seed).iter().map(|c| c.re).collect()
    }

    const GAMMA_SAFETY: f64 = 4.0;

    /// Normwise bound `GAMMA_SAFETY * n * eps * max|w|`, as `faer_limit` documents.
    fn bound(n: usize, want: impl Iterator<Item = f64>) -> f64 {
        let scale = want.fold(1.0_f64, f64::max);
        GAMMA_SAFETY * n as f64 * f64::EPSILON * scale
    }

    /// `C[i,j,b] = sum_k A[i,k,b] B[k,j,b]`, column-major `[n, n, batch]`.
    fn direct(a: &[Complex64], b: &[Complex64], n: usize, batch: usize) -> Vec<Complex64> {
        let at = |m: &[Complex64], i, j, t| m[i + n * (j + n * t)];
        let mut out = vec![Complex64::new(0.0, 0.0); n * n * batch];
        for t in 0..batch {
            for j in 0..n {
                for i in 0..n {
                    let mut s = Complex64::new(0.0, 0.0);
                    for k in 0..n {
                        s += at(a, i, k, t) * at(b, k, j, t);
                    }
                    out[i + n * (j + n * t)] = s;
                }
            }
        }
        out
    }

    /// Run twice on one engine so the second call is a plan-cache hit; the
    /// diagnostic must be recorded on both. Returns the second call's route.
    fn route_and_result(a: Tensor, b: Tensor) -> (crate::contraction::DotRoute, Tensor) {
        route_and_result_with(a, b, &config(), false)
    }

    fn route_and_result_with(
        a: Tensor,
        b: Tensor,
        config: &DotGeneralConfig,
        rhs_conj: bool,
    ) -> (crate::contraction::DotRoute, Tensor) {
        let mut engine = cpu_engine(1).unwrap();
        let mut last = None;
        let mut result = None;
        for call in 0..2 {
            let _ = take_last_dot_route();
            let _ = crate::contraction::take_last_plan_route();
            let out = with_cpu_session(&mut engine, |session| {
                session
                    .dot_general_with_conj_read(
                        tenferro_tensor::TensorRead::from_tensor(&a),
                        tenferro_tensor::TensorRead::from_tensor(&b),
                        config,
                        false,
                        rhs_conj,
                    )
                    .unwrap()
            });
            let route =
                take_last_dot_route().unwrap_or_else(|| panic!("call {call}: no route recorded"));
            assert!(route.execution.is_some(), "call {call}: {route:?}");
            if call == 1 {
                // The plan record is written only when a plan is built, so an
                // empty one proves call 2 was a plan-cache hit.
                assert!(
                    crate::contraction::take_last_plan_route().is_none(),
                    "call 2 rebuilt its plan: not a cache hit"
                );
            }
            if let Some(first) = last {
                assert_eq!(first, route, "a cache hit must report the same route");
            }
            last = Some(route);
            result = Some(out);
        }
        (last.unwrap(), result.unwrap())
    }

    fn check_c64(n: usize, batch: usize, fixed: Option<usize>) {
        let (av, bv) = (data(n * n * batch, 2), data(n * n * batch, 3));
        let a = Tensor::from_vec_col_major(vec![n, n, batch], av.clone()).unwrap();
        let b = Tensor::from_vec_col_major(vec![n, n, batch], bv.clone()).unwrap();
        let (route, got) = route_and_result(a, b);
        assert_eq!(
            route.fixed_kernel, fixed,
            "c64 {n}x{n} batch {batch}: {route:?}"
        );
        let want = direct(&av, &bv, n, batch);
        let got = got.as_slice::<Complex64>().unwrap();
        let tol = bound(n, want.iter().map(|w| w.norm()));
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g - w).norm() <= tol,
                "c64 {n}x{n} batch {batch}: {g} vs {w}"
            );
        }
    }

    /// Batch counts cover below one vector group, exact groups and tails.
    const BATCHES: [usize; 6] = [1, 2, 3, 7, 8, 37];

    #[test]
    fn c64_2x2_and_3x3_take_the_fixed_size_kernel() {
        for n in [2, 3] {
            for batch in BATCHES {
                check_c64(n, batch, Some(n));
            }
        }
    }

    /// The 2..=3 (c64) and 2..=5 (f64) fixed-size boundary is tcontract 0.17's
    /// small-GEMM table, not tenferro's; a widening upstream turns this red
    /// without a regression here.
    #[test]
    fn c64_4x4_and_5x5_stay_on_the_general_route() {
        for n in [4, 5] {
            check_c64(n, 9, None);
        }
    }

    #[test]
    fn f64_2x2_to_5x5_take_the_fixed_size_kernel() {
        for n in 2..=5usize {
            let batch = 11;
            let av = real(n * n * batch, 2);
            let bv = real(n * n * batch, 3);
            let a = Tensor::from_vec_col_major(vec![n, n, batch], av.clone()).unwrap();
            let b = Tensor::from_vec_col_major(vec![n, n, batch], bv.clone()).unwrap();
            let (route, got) = route_and_result(a, b);
            assert_eq!(route.fixed_kernel, Some(n), "f64 {n}x{n}: {route:?}");
            let got = got.as_slice::<f64>().unwrap();
            let maxw = av.iter().chain(&bv).fold(1.0_f64, |m, x| m.max(x.abs()));
            let tol = bound(n, std::iter::once(maxw * maxw * n as f64));
            for t in 0..batch {
                for j in 0..n {
                    for i in 0..n {
                        let at = |m: &[f64], r, c| m[r + n * (c + n * t)];
                        let want: f64 = (0..n).map(|k| at(&av, i, k) * at(&bv, k, j)).sum();
                        assert!((got[i + n * (j + n * t)] - want).abs() <= tol);
                    }
                }
            }
        }
    }

    /// A read clears the record: a second read with no execution between is `None`.
    #[test]
    fn dot_route_is_cleared_on_read() {
        let a = Tensor::from_vec_col_major(vec![2, 2, 1], data(4, 2)).unwrap();
        let b = Tensor::from_vec_col_major(vec![2, 2, 1], data(4, 3)).unwrap();
        let (_route, _) = route_and_result(a, b);
        assert!(take_last_dot_route().is_none());
    }

    /// `A . op(B)` for `op` = transpose, conjugate, conjugate transpose: the
    /// operand reaches the kernel as a stride permutation and/or a conjugation
    /// flag, so the fixed-size kernel must still be selected and agree with a
    /// direct loop. Run at batch counts covering tails, twice (cache hit).
    #[test]
    fn c64_a_bt_a_conj_b_a_bh_take_the_fixed_size_kernel() {
        // (name, contract rhs dim, conjugate rhs)
        let cells = [
            ("A.Bt", 1usize, false),
            ("A.conj(B)", 0, true),
            ("A.Bh", 1, true),
        ];
        for (name, rhs_contract, conj) in cells {
            let cfg = DotGeneralConfig {
                rhs_contracting_dims: [rhs_contract].as_slice().into(),
                ..config()
            };
            for n in [2usize, 3] {
                for batch in BATCHES {
                    let (av, bv) = (data(n * n * batch, 2), data(n * n * batch, 3));
                    let a = Tensor::from_vec_col_major(vec![n, n, batch], av.clone()).unwrap();
                    let b = Tensor::from_vec_col_major(vec![n, n, batch], bv.clone()).unwrap();
                    let (route, got) = route_and_result_with(a, b, &cfg, conj);
                    assert_eq!(
                        route.fixed_kernel,
                        Some(n),
                        "{name} {n}x{n} b{batch}: {route:?}"
                    );
                    assert_eq!(
                        route.execution,
                        Some(cpueinsum::ExecutionRoute::Faer),
                        "{name} {n}x{n} b{batch}"
                    );
                    let got = got.as_slice::<Complex64>().unwrap();
                    let maxw = av.iter().chain(&bv).fold(1.0_f64, |m, x| m.max(x.norm()));
                    let tol = bound(n, std::iter::once(maxw * maxw * n as f64));
                    let at = |m: &[Complex64], i: usize, j: usize, t: usize| m[i + n * (j + n * t)];
                    for t in 0..batch {
                        for j in 0..n {
                            for i in 0..n {
                                let mut want = Complex64::new(0.0, 0.0);
                                for k in 0..n {
                                    // B element B[k,j] (plain) or B[j,k] (transposed).
                                    let bkj = if rhs_contract == 1 {
                                        at(&bv, j, k, t)
                                    } else {
                                        at(&bv, k, j, t)
                                    };
                                    let bkj = if conj { bkj.conj() } else { bkj };
                                    want += at(&av, i, k, t) * bkj;
                                }
                                let g = got[i + n * (j + n * t)];
                                assert!(
                                    (g - want).norm() <= tol,
                                    "{name} {n}x{n} b{batch} [{i},{j},{t}]: {g} vs {want}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn non_square_batches_do_not_report_a_fixed_kernel() {
        let (m, k, n, batch) = (2, 3, 2, 5);
        let a = Tensor::from_vec_col_major(vec![m, k, batch], data(m * k * batch, 2)).unwrap();
        let b = Tensor::from_vec_col_major(vec![k, n, batch], data(k * n * batch, 3)).unwrap();
        let (route, _) = route_and_result(a, b);
        assert_eq!(route.fixed_kernel, None, "{route:?}");
    }
}

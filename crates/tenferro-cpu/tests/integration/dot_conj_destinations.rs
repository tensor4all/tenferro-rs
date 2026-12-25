//! Operand conjugation combined with every `Dest` mode (#3352).
//!
//! All values are small Gaussian integers or dyadic fractions, so every
//! comparison is exact whatever the reduction order.

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    CompareDir, Conj, DType, Dest, DotGeneralConfig, ElementwiseReadOp, Error, Result,
    SessionCachedDot, Tensor, TensorDot, TensorElementwise, TensorRead, TensorStructural,
    TensorViewMut, TensorWrite, TypedTensorViewMut,
};

const FLAGS: [(Conj, Conj); 4] = [
    (Conj::No, Conj::No),
    (Conj::Yes, Conj::No),
    (Conj::No, Conj::Yes),
    (Conj::Yes, Conj::Yes),
];
const M: usize = 2;
const K: usize = 3;
const N: usize = 2;
const BATCH: usize = 2;

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

/// Complex and nonsymmetric, with a different matrix for each `salt`.
fn values(len: usize, salt: usize) -> Vec<Complex64> {
    (0..len)
        .map(|i| {
            c(
                ((i * 7 + salt) % 11) as f64 - 5.0,
                ((i * 5 + 3 * salt) % 13) as f64 - 6.0,
            )
        })
        .collect()
}

fn tensor(shape: &[usize], data: &[Complex64]) -> Tensor {
    Tensor::from_vec_col_major(shape.to_vec(), data.to_vec()).unwrap()
}

/// `[m, k, batch] x [k, n, batch]`, or the same without the batch axis.
fn config(batched: bool) -> DotGeneralConfig {
    let batch: &[usize] = if batched { &[2] } else { &[] };
    DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: batch.into(),
        rhs_batch_dims: batch.into(),
    }
}

/// The definition of the (batched) product, independent of any provider.
fn product(
    a: &[Complex64],
    b: &[Complex64],
    (lhs, rhs): (Conj, Conj),
    batch: usize,
) -> Vec<Complex64> {
    let on = |flag: Conj, x: Complex64| if flag == Conj::Yes { x.conj() } else { x };
    (0..M * N * batch)
        .map(|at| {
            let (i, j, l) = (at % M, at / M % N, at / (M * N));
            (0..K)
                .map(|p| on(lhs, a[i + M * (p + K * l)]) * on(rhs, b[p + K * (j + N * l)]))
                .sum()
        })
        .collect()
}

/// The one route: `Dest` and the flags become a `DotGeneralAccumulation`, which
/// the cached and the uncached hook both take.
fn dot<E: SessionCachedDot>(
    engine: &mut E,
    slot: Option<usize>,
    a: &Tensor,
    b: &Tensor,
    config: &DotGeneralConfig,
    (lhs, rhs): (Conj, Conj),
    dest: Dest<TensorWrite<'_>>,
) -> Result<()> {
    let (out, accumulation) = dest.into_accumulation(a.dtype(), lhs, rhs)?;
    let (a, b) = (TensorRead::from_tensor(a), TensorRead::from_tensor(b));
    match slot {
        Some(_) => engine.dot_general_read_into_accum_cached(slot, a, b, config, accumulation, out),
        None => engine.dot_general_read_into_accum(a, b, config, accumulation, out),
    }
}

const ALPHA: Complex64 = Complex64::new(0.5, -1.0);
const BETA: Complex64 = Complex64::new(-0.25, 2.0);

fn dest_for<'a>(mode: &str, out: TensorWrite<'a>) -> Dest<TensorWrite<'a>> {
    match mode {
        "overwrite" => Dest::Overwrite(out),
        "accumulate" => Dest::Accumulate(out),
        "scaled" => Dest::scaled(out, ALPHA, BETA),
        "beta zero" => Dest::scaled(out, ALPHA, c(0.0, 0.0)),
        other => panic!("unknown mode {other}"),
    }
}

/// Every flag pair, mode, layout and cache route, twice so that the second round
/// replays warm plans on new output buffers.
fn check_all<E: SessionCachedDot>(engine: &mut E) {
    let nan = c(f64::NAN, f64::NAN);
    for batched in [false, true] {
        let batch = if batched { BATCH } else { 1 };
        let shape = |m: usize, n: usize| {
            let mut shape = vec![m, n];
            shape.extend(batched.then_some(BATCH));
            shape
        };
        let (a_data, b_data) = (values(M * K * batch, 1), values(K * N * batch, 4));
        let (a, b) = (tensor(&shape(M, K), &a_data), tensor(&shape(K, N), &b_data));
        let old = values(M * N * batch, 9);
        let poisoned = vec![nan; old.len()];
        let config = config(batched);

        for round in 0..2 {
            for flags in FLAGS {
                let dot_values = product(&a_data, &b_data, flags, batch);
                let cases: [(&str, &[Complex64], Vec<Complex64>); 4] = [
                    ("overwrite", &poisoned, dot_values.clone()),
                    (
                        "accumulate",
                        &old,
                        dot_values.iter().zip(&old).map(|(d, o)| d + o).collect(),
                    ),
                    (
                        "scaled",
                        &old,
                        dot_values
                            .iter()
                            .zip(&old)
                            .map(|(d, o)| ALPHA * d + BETA * o)
                            .collect(),
                    ),
                    (
                        "beta zero",
                        &poisoned,
                        dot_values.iter().map(|d| ALPHA * d).collect(),
                    ),
                ];
                for (mode, seed, expected) in cases {
                    for slot in [None, Some(3)] {
                        let label =
                            format!("{mode} {flags:?} slot {slot:?} batch {batch} round {round}");
                        let mut compact = tensor(&shape(M, N), seed);
                        let out = dest_for(mode, TensorWrite::from_tensor(&mut compact));
                        dot(engine, slot, &a, &b, &config, flags, out).unwrap();
                        assert_eq!(
                            compact.as_slice::<Complex64>().unwrap(),
                            expected,
                            "compact {label}"
                        );

                        // Offset 1, one guard element after every column.
                        let guard = c(77.0, -77.0);
                        let at = |i: usize| 1 + i + i / M;
                        let mut storage = vec![guard; 1 + (M + 1) * N * batch];
                        for (i, &value) in seed.iter().enumerate() {
                            storage[at(i)] = value;
                        }
                        let mut strides = vec![1, M as isize + 1];
                        strides.extend(batched.then_some(((M + 1) * N) as isize));
                        let view =
                            TypedTensorViewMut::from_slice(shape(M, N), strides, 1, &mut storage)
                                .unwrap();
                        let out = dest_for(mode, TensorWrite::from_view(TensorViewMut::C64(view)));
                        dot(engine, slot, &a, &b, &config, flags, out).unwrap();
                        let mut want = vec![guard; storage.len()];
                        for (i, &value) in expected.iter().enumerate() {
                            want[at(i)] = value;
                        }
                        assert_eq!(storage, want, "strided {label}");
                    }
                }
            }
        }
    }
}

/// Invalid scalars, dtypes and shapes leave a sentinel destination untouched.
fn check_errors<E: SessionCachedDot>(engine: &mut E) {
    let a = tensor(&[M, K], &values(M * K, 1));
    let b = tensor(&[K, N], &values(K * N, 4));
    let real_b = Tensor::from_vec_col_major(vec![K, N], vec![1.0_f64; K * N]).unwrap();
    let sentinel = values(M * N, 9);
    let flags = (Conj::Yes, Conj::Yes);
    for slot in [None, Some(3)] {
        let mut out = tensor(&[M, N], &sentinel);
        for (alpha, beta) in [
            (1.0_f64.into(), c(0.0, 0.0).into()),
            (c(1.0, 0.0).into(), 0.0_f64.into()),
        ] {
            let dest = Dest::Scaled {
                out: TensorWrite::from_tensor(&mut out),
                alpha,
                beta,
            };
            let error = dot(engine, slot, &a, &b, &config(false), flags, dest).unwrap_err();
            assert!(matches!(error, Error::Validation { .. }), "{error:?}");
        }
        let dest = Dest::Overwrite(TensorWrite::from_tensor(&mut out));
        let error = dot(engine, slot, &a, &real_b, &config(false), flags, dest).unwrap_err();
        assert!(matches!(error, Error::Validation { .. }), "{error:?}");
        assert_eq!(out.as_slice::<Complex64>().unwrap(), sentinel);

        let mut wrong_dtype = Tensor::from_vec_col_major(vec![M, N], vec![7.0_f64; M * N]).unwrap();
        let dest = Dest::Accumulate(TensorWrite::from_tensor(&mut wrong_dtype));
        let error = dot(engine, slot, &a, &b, &config(false), flags, dest).unwrap_err();
        assert!(matches!(error, Error::Validation { .. }), "{error:?}");
        assert_eq!(wrong_dtype.as_slice::<f64>().unwrap(), &[7.0; M * N]);

        let mut wrong_shape = tensor(&[M * N], &sentinel);
        let dest = Dest::Accumulate(TensorWrite::from_tensor(&mut wrong_shape));
        let error = dot(engine, slot, &a, &b, &config(false), flags, dest).unwrap_err();
        assert!(matches!(error, Error::Validation { .. }), "{error:?}");
        assert_eq!(wrong_shape.as_slice::<Complex64>().unwrap(), sentinel);
    }
}

#[test]
fn the_flag_pairs_give_four_different_products() {
    let (a, b) = (values(M * K, 1), values(K * N, 4));
    let products = FLAGS.map(|flags| product(&a, &b, flags, 1));
    for (i, left) in products.iter().enumerate() {
        for right in &products[i + 1..] {
            assert_ne!(left, right);
        }
    }
}

#[test]
fn cpu_combines_conjugation_with_every_destination_mode() {
    check_all(&mut CpuEngine::serial());
}

#[test]
fn a_legacy_provider_combines_them_through_the_trait_defaults() {
    let mut provider = LegacyProvider(CpuEngine::serial());
    check_all(&mut provider);
}

#[test]
fn rejected_requests_leave_the_destination_unchanged() {
    check_errors(&mut CpuEngine::serial());
    check_errors(&mut LegacyProvider(CpuEngine::serial()));
}

/// One slot, one geometry: changing either flag alone must miss, while new
/// coefficients and new operand and output buffers must hit and use the current
/// values.
#[test]
fn a_cached_plan_keeps_neither_flags_nor_coefficients_nor_buffers() {
    let mut engine = CpuEngine::serial();
    let slot = Some(5);
    // Returns the call's three tensors, so that the caller decides how long their
    // addresses stay in use, with the expected output and the (hits, misses).
    let mut run = |salt: usize, flags: (Conj, Conj), alpha: Complex64, beta: Complex64| {
        let (a_data, b_data) = (values(M * K, salt), values(K * N, salt + 3));
        let old = values(M * N, salt + 6);
        let (a, b) = (tensor(&[M, K], &a_data), tensor(&[K, N], &b_data));
        let mut out = tensor(&[M, N], &old);
        let before = engine.runtime_cache_stats();
        let dest = Dest::scaled(TensorWrite::from_tensor(&mut out), alpha, beta);
        dot(&mut engine, slot, &a, &b, &config(false), flags, dest).unwrap();
        let after = engine.runtime_cache_stats();
        let expected: Vec<_> = product(&a_data, &b_data, flags, 1)
            .iter()
            .zip(&old)
            .map(|(d, o)| alpha * d + beta * o)
            .collect();
        assert_eq!(
            out.as_slice::<Complex64>().unwrap(),
            expected,
            "{flags:?} salt {salt}"
        );
        let counts = (after.hits - before.hits, after.misses - before.misses);
        ([a, b, out], expected, counts)
    };
    // Each step, including the one back to the first pair, changes one flag:
    // left, right, left, right.
    for flags in [
        (Conj::No, Conj::No),
        (Conj::Yes, Conj::No),
        (Conj::Yes, Conj::Yes),
        (Conj::No, Conj::Yes),
        (Conj::No, Conj::No),
    ] {
        let (first, first_expected, counts) = run(1, flags, c(1.0, 0.0), c(0.0, 0.0));
        assert_eq!(counts, (0, 1), "{flags:?}");
        // `first` is still alive, so none of its addresses can be reused here.
        let (second, _, counts) = run(2, flags, c(0.5, 2.0), c(-1.0, 1.0));
        assert_eq!(counts, (1, 0), "{flags:?}");
        for (old, new) in first.iter().zip(&second) {
            let address = |t: &Tensor| t.as_slice::<Complex64>().unwrap().as_ptr();
            assert_ne!(address(old), address(new), "{flags:?}");
        }
        assert_eq!(
            first[2].as_slice::<Complex64>().unwrap(),
            first_expected,
            "the hit wrote to the first destination, {flags:?}"
        );
    }
}

#[test]
fn integer_operands_are_refused_before_the_destination_is_written() {
    let a = Tensor::from_vec_col_major(vec![1, 1], vec![2_i64]).unwrap();
    let mut out = Tensor::from_vec_col_major(vec![1, 1], vec![7_i64]).unwrap();
    assert_eq!(a.dtype(), DType::I64);
    let dest = Dest::Overwrite(TensorWrite::from_tensor(&mut out));
    let flags = (Conj::Yes, Conj::No);
    let mut engine = CpuEngine::serial();
    dot(&mut engine, None, &a, &a, &config(false), flags, dest).unwrap_err();
    assert_eq!(out.as_slice::<i64>().unwrap(), &[7]);
}

/// A provider written before the destination hooks: it implements only the
/// required contraction and `conj_read`, and inherits every default.
struct LegacyProvider(CpuEngine);

macro_rules! unused_methods {
    ($($name:ident($($arg:ident : $argty:ty),*);)+) => {
        $(
            fn $name(&mut self, $($arg: $argty),*) -> Result<Tensor> {
                $(let _ = &$arg;)*
                panic!(concat!(stringify!($name), " is not part of the dot defaults"))
            }
        )+
    };
}

impl TensorDot for LegacyProvider {
    fn dot_general_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        config: &DotGeneralConfig,
    ) -> Result<Tensor> {
        self.0.dot_general_read(lhs, rhs, config)
    }
}

impl SessionCachedDot for LegacyProvider {}

impl TensorElementwise for LegacyProvider {
    fn conj_read(&mut self, input: TensorRead<'_>) -> Result<Tensor> {
        self.0.conj_read(input)
    }

    fn elementwise_read_into(
        &mut self,
        op: ElementwiseReadOp,
        _inputs: &[TensorRead<'_>],
        _out: TensorWrite<'_>,
    ) -> Result<()> {
        panic!("{op:?} is not part of the dot defaults")
    }

    unused_methods! {
        add_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>);
        sub_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>);
        mul_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>);
        div_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>);
        maximum_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>);
        minimum_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>);
        neg_read(input: TensorRead<'_>);
        abs_read(input: TensorRead<'_>);
        sign_read(input: TensorRead<'_>);
        compare_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>, dir: &CompareDir);
        select_read(pred: TensorRead<'_>, on_true: TensorRead<'_>, on_false: TensorRead<'_>);
        clamp_read(input: TensorRead<'_>, lower: TensorRead<'_>, upper: TensorRead<'_>);
    }
}

impl TensorStructural for LegacyProvider {
    unused_methods! {
        cast_read(input: TensorRead<'_>, to: DType);
        extract_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize);
        embed_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize);
        tril_read(input: TensorRead<'_>, k: i64);
        triu_read(input: TensorRead<'_>, k: i64);
        transpose_read(input: TensorRead<'_>, perm: &[usize]);
        reshape_read(input: TensorRead<'_>, shape: &[usize]);
        broadcast_in_dim_read(input: TensorRead<'_>, shape: &[usize], dims: &[usize]);
    }
}

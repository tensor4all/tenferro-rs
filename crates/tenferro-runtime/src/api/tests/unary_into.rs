//! Table-driven checks of the same-dtype unary `_into` family (#3355).
//!
//! The reference is always the allocating spelling of the same operation, compared bit for bit:
//! `_into` must not widen the dtype admission, change a special value or pick another
//! approximation because of the destination layout.

use num_complex::{Complex32, Complex64};
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_tensor::{
    AsView, Dest, ErrorKind, StridedSliceSpec, Tensor, TensorRead, TensorScalar, TensorWrite,
    TypedTensor, TypedTensorView, TypedTensorViewMut,
};

use super::TR;
use crate::CoreOps;

type Alloc = fn(&TensorRead<'_>, &mut CpuEngine) -> tenferro_tensor::Result<Tensor>;
type Into =
    fn(&TensorRead<'_>, &mut CpuEngine, Dest<TensorWrite<'_>>) -> tenferro_tensor::Result<()>;

macro_rules! unary_table {
    ($($op:ident, $into:ident;)*) => {
        const UNARY: &[(&str, Alloc, Into)] = &[$((
            stringify!($op),
            |a, e| a.$op(e),
            |a, e, d| a.$into(e, d),
        ),)*];
    };
}

unary_table! {
    exp, exp_into;
    sign, sign_into;
    log, log_into;
    expm1, expm1_into;
    log1p, log1p_into;
    erf, erf_into;
    erfc, erfc_into;
    sin, sin_into;
    cos, cos_into;
    tanh, tanh_into;
    sqrt, sqrt_into;
    rsqrt, rsqrt_into;
    sigmoid, sigmoid_into;
    silu, silu_into;
    softplus, softplus_into;
    gelu, gelu_into;
    gelu_tanh, gelu_tanh_into;
    neg, neg_into;
    conj, conj_into;
}

/// A scalar whose exact bits can be compared, NaN payloads and zero signs included.
trait Bits: TensorScalar + Copy + std::fmt::Debug {
    fn bits(self) -> (u64, u64);
}

macro_rules! impl_bits {
    ($($ty:ty, $x:ident => $bits:expr;)*) => {$(
        impl Bits for $ty {
            fn bits(self) -> (u64, u64) {
                let $x = self;
                $bits
            }
        }
    )*};
}

impl_bits! {
    f32, x => (u64::from(x.to_bits()), 0);
    f64, x => (x.to_bits(), 0);
    i32, x => (x as u64, 0);
    i64, x => (x as u64, 0);
    bool, x => (u64::from(x), 0);
    Complex32, x => (u64::from(x.re.to_bits()), u64::from(x.im.to_bits()));
    Complex64, x => (x.re.to_bits(), x.im.to_bits());
}

fn assert_same<T: Bits>(got: &[T], want: &[T], context: &str) {
    assert_eq!(got.len(), want.len(), "{context}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.bits(), w.bits(), "{context}: element {i}: {g:?} vs {w:?}");
    }
}

/// `(label, strides, offset, backing length)` of a `rows x cols` destination.
fn layouts(rows: usize, cols: usize) -> Vec<(&'static str, [isize; 2], isize, usize)> {
    let (r, c) = (rows as isize, cols as isize);
    let len = rows * cols;
    vec![
        ("compact", [1, r], 0, len),
        ("offset", [1, r], 3, len + 5),
        ("transposed", [c, 1], 2, len + 4),
        ("gapped", [2, 2 * r + 1], 1, 2 * len + cols + 2),
        ("reversed", [-1, -r], len as isize + 1, len + 4),
    ]
}

/// Run every operation on `input` into every layout. The allocating form decides admission: where
/// it refuses, `_into` must refuse with the same kind and leave the destination alone. Returns the
/// names of the admitted operations.
fn check<T: Bits>(
    engine: &mut CpuEngine,
    label: &str,
    input: &TensorRead<'_>,
    poison: T,
) -> TR<Vec<&'static str>> {
    let shape = input.shape().to_vec();
    let (rows, cols) = (shape[0], shape[1]);
    let mut admitted = Vec::new();
    for &(op, alloc, into) in UNARY {
        let want = alloc(input, engine);
        for (layout, strides, offset, len) in layouts(rows, cols) {
            let context = format!("{op}_into {label} {layout}");
            let mut storage = vec![poison; len];
            let got = into(
                input,
                engine,
                Dest::overwrite(T::tensor_view_mut(TypedTensorViewMut::from_slice(
                    [rows, cols],
                    strides,
                    offset,
                    &mut storage,
                )?)),
            );
            let mut expected = vec![poison; len];
            match (&want, got) {
                (Ok(want), Ok(())) => {
                    let want = want.as_slice::<T>()?;
                    for (linear, value) in want.iter().enumerate() {
                        let (row, col) = ((linear % rows) as isize, (linear / rows) as isize);
                        let slot = offset + row * strides[0] + col * strides[1];
                        expected[usize::try_from(slot)?] = *value;
                    }
                }
                (Err(want), Err(got)) => {
                    assert_eq!(got.kind(), want.kind(), "{context}: {got} vs {want}");
                }
                (want, got) => {
                    panic!(
                        "{context}: admission differs: {:?} vs {got:?}",
                        want.is_ok()
                    )
                }
            }
            assert_same(&storage, &expected, &context);
        }
        if want.is_ok() {
            admitted.push(op);
        }
    }
    Ok(admitted)
}

fn all_ops() -> Vec<&'static str> {
    UNARY.iter().map(|(op, _, _)| *op).collect()
}

/// Signed zeros, subnormals, domain edges, overflow thresholds, infinities, NaN and a sweep long
/// enough to reach the vector bodies and their tails.
macro_rules! real_inputs {
    ($ty:ident) => {{
        let mut data = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            -1.0 - $ty::EPSILON,
            -1.0 + $ty::EPSILON,
            0.5,
            -0.5,
            $ty::MIN_POSITIVE,
            -$ty::MIN_POSITIVE,
            $ty::from_bits(1),
            $ty::EPSILON,
            $ty::MAX,
            $ty::MIN,
            $ty::INFINITY,
            $ty::NEG_INFINITY,
            $ty::NAN,
            30.0,
            -30.0,
            800.0,
            -800.0,
        ];
        data.extend((0..56).map(|i| (i as $ty) * 0.37 - 10.1));
        data
    }};
}

fn check_real<T: Bits>(data: Vec<T>, poison: T) -> TR<()> {
    let (rows, cols) = (7, 11);
    let owned = TypedTensor::from_vec_col_major(vec![rows, cols], data)?;
    let reversed = owned
        .as_view()
        .slice_view(&[StridedSliceSpec::reverse(), StridedSliceSpec::reverse()])?;
    let transposed = owned.as_view().transpose_view([1, 0])?;
    let mut engine = CpuEngine::serial();
    let dtype = T::dtype();
    for (label, view) in [
        ("compact input", owned.as_view()),
        ("reversed input", reversed),
        ("transposed input", transposed),
    ] {
        let read = TensorRead::from_view(T::tensor_view(view));
        let admitted = check(&mut engine, &format!("{dtype:?} {label}"), &read, poison)?;
        assert_eq!(admitted, all_ops(), "{dtype:?}");
    }
    Ok(())
}

#[test]
fn real_unary_into_matches_the_allocating_operation_bit_for_bit() -> TR<()> {
    check_real::<f32>(real_inputs!(f32), f32::NAN)?;
    check_real::<f64>(real_inputs!(f64), f64::NAN)
}

/// Independent anchors, so the reference is not only the implementation under test.
#[test]
fn unary_into_keeps_special_values() -> TR<()> {
    let mut engine = CpuEngine::serial();
    let mut value = |op: &str, x: f64| -> TR<f64> {
        let (_, _, into) = UNARY
            .iter()
            .find(|(name, _, _)| *name == op)
            .ok_or("listed operation")?;
        let input = Tensor::from_vec_col_major(vec![1], vec![x])?;
        let mut out = Tensor::from_vec_col_major(vec![1], vec![123.0_f64])?;
        into(&input.as_read(), &mut engine, Dest::overwrite(&mut out))?;
        Ok(out.as_slice::<f64>()?[0])
    };
    for (op, x, want) in [
        ("exp", 0.0, 1.0),
        ("exp", f64::NEG_INFINITY, 0.0),
        ("log", 0.0, f64::NEG_INFINITY),
        ("log1p", -1.0, f64::NEG_INFINITY),
        ("expm1", -0.0, -0.0),
        ("sin", -0.0, -0.0),
        ("cos", 0.0, 1.0),
        ("tanh", f64::INFINITY, 1.0),
        ("erf", f64::INFINITY, 1.0),
        ("erfc", 0.0, 1.0),
        ("sqrt", 4.0, 2.0),
        ("sqrt", -0.0, -0.0),
        ("rsqrt", 4.0, 0.5),
        ("rsqrt", 0.0, f64::INFINITY),
        ("sign", -3.0, -1.0),
        ("sigmoid", 0.0, 0.5),
        ("silu", 0.0, 0.0),
        ("gelu", 0.0, 0.0),
        ("gelu_tanh", 0.0, 0.0),
        ("softplus", f64::INFINITY, f64::INFINITY),
        ("neg", 0.0, -0.0),
        ("conj", -0.0, -0.0),
    ] {
        let got = value(op, x)?;
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{op}({x}) = {got}, want {want}"
        );
    }
    for op in ["log", "log1p", "sqrt", "rsqrt"] {
        assert!(value(op, -2.0)?.is_nan(), "{op}(-2) is outside the domain");
    }
    for op in all_ops() {
        assert!(value(op, f64::NAN)?.is_nan(), "{op}(NaN)");
    }
    Ok(())
}

#[test]
fn complex_unary_into_follows_the_allocating_admission() -> TR<()> {
    let admitted = [
        "exp", "sign", "log", "expm1", "log1p", "sin", "cos", "tanh", "sqrt", "rsqrt", "neg",
        "conj",
    ];
    let mut engine = CpuEngine::serial();
    let mut parts = vec![(0.0, 0.0), (-0.0, 0.0), (0.0, -0.0), (-1.0, 0.0)];
    parts.extend([
        (-1.0, -0.0),
        (f64::NAN, 1.0),
        (f64::INFINITY, 0.0),
        (3.0, 4.0),
    ]);
    parts.extend((0..7).map(|i| (f64::from(i) * 0.4 - 1.3, 0.9 - f64::from(i) * 0.3)));
    let c64 = parts.iter().map(|&(re, im)| Complex64::new(re, im));
    let c64 = Tensor::from_vec_col_major(vec![3, 5], c64.collect::<Vec<_>>())?;
    let c32 = parts
        .iter()
        .map(|&(re, im)| Complex32::new(re as f32, im as f32));
    let c32 = Tensor::from_vec_col_major(vec![3, 5], c32.collect::<Vec<_>>())?;
    let poison = Complex64::new(f64::NAN, -7.5);
    assert_eq!(check(&mut engine, "C64", &c64.as_read(), poison)?, admitted);
    let poison = Complex32::new(f32::NAN, -7.5);
    assert_eq!(check(&mut engine, "C32", &c32.as_read(), poison)?, admitted);
    Ok(())
}

#[test]
fn integer_and_bool_unary_into_follow_the_allocating_admission() -> TR<()> {
    let mut engine = CpuEngine::serial();
    let i32s = Tensor::from_vec_col_major(vec![2, 2], vec![0_i32, -7, i32::MIN, i32::MAX])?;
    let i64s = Tensor::from_vec_col_major(vec![2, 2], vec![0_i64, -7, i64::MIN, i64::MAX])?;
    let bools = Tensor::from_vec_col_major(vec![2, 2], vec![true, false, false, true])?;
    let admitted = ["sign", "neg"];
    assert_eq!(
        check(&mut engine, "I32", &i32s.as_read(), 99_i32)?,
        admitted
    );
    assert_eq!(
        check(&mut engine, "I64", &i64s.as_read(), 99_i64)?,
        admitted
    );
    let none: [&str; 0] = [];
    assert_eq!(check(&mut engine, "Bool", &bools.as_read(), true)?, none);
    Ok(())
}

/// The parallel split must not change a value either.
#[test]
fn unary_into_on_a_pool_matches_the_allocating_operation() -> TR<()> {
    let (rows, cols) = (257, 129);
    let data: Vec<f64> = (0..rows * cols)
        .map(|i| (i as f64) * 1.0e-3 - 15.0)
        .collect();
    let input = Tensor::from_vec_col_major(vec![rows, cols], data)?;
    let mut engine = CpuEngine::new(Pool::builder().threads(2).build()?);
    let admitted = check(&mut engine, "two threads", &input.as_read(), f64::NAN)?;
    assert_eq!(admitted, all_ops());
    Ok(())
}

#[test]
fn unary_into_refuses_accumulation_and_scaling_unchanged() -> TR<()> {
    let mut engine = CpuEngine::serial();
    let input = Tensor::from_vec_col_major(vec![2], vec![0.5_f64, 2.0])?;
    let sentinel = [7.5_f64, -0.0];
    type Mk = for<'a> fn(&'a mut Tensor) -> Dest<TensorWrite<'a>>;
    let modes: [(&str, Mk); 3] = [
        ("accumulate", |out| Dest::accumulate(out)),
        ("scaled", |out| Dest::scaled(out, 2.0_f64, 1.0_f64)),
        ("scaled by beta = 0", |out| {
            Dest::scaled(out, 1.0_f64, 0.0_f64)
        }),
    ];
    for (op, _, into) in UNARY {
        for (mode, mk) in modes {
            let mut out = Tensor::from_vec_col_major(vec![2], sentinel.to_vec())?;
            let err = into(&input.as_read(), &mut engine, mk(&mut out))
                .expect_err("only overwrite is declared");
            assert_eq!(err.kind(), ErrorKind::Unsupported, "{op} {mode}: {err}");
            assert_same(out.as_slice::<f64>()?, &sentinel, &format!("{op} {mode}"));
        }
    }
    Ok(())
}

/// The documented CPU route: a compact destination is written directly, so nothing enters the
/// pool; a strided one stages a vectorized real result, and only that.
#[test]
fn unary_into_stages_only_where_documented() -> TR<()> {
    fn retained<T: Bits>(into: Into, view: TypedTensorView<'_, T>, stride: isize) -> TR<usize> {
        let mut engine = CpuEngine::serial();
        let mut storage = view.as_slice()?.repeat(2);
        let out = TypedTensorViewMut::from_slice(vec![64], vec![stride], 0, &mut storage)?;
        let read = TensorRead::from_view(T::tensor_view(view));
        into(&read, &mut engine, Dest::overwrite(T::tensor_view_mut(out)))?;
        Ok(engine.buffer_pool_len())
    }
    let real = TypedTensor::from_vec_col_major(vec![64], vec![0.5_f64; 64])?;
    let complex = TypedTensor::from_vec_col_major(vec![64], vec![Complex64::new(0.5, 0.25); 64])?;
    let direct_everywhere = ["sign", "sqrt", "rsqrt", "neg", "conj"];
    for &(op, _, into) in UNARY {
        assert_eq!(retained(into, real.as_view(), 1)?, 0, "{op}_into compact");
        let staged = usize::from(!direct_everywhere.contains(&op));
        assert_eq!(
            retained(into, real.as_view(), 2)?,
            staged,
            "{op}_into strided"
        );
        if op == "exp" || op == "tanh" {
            assert_eq!(retained(into, complex.as_view(), 2)?, 0, "{op}_into C64");
        }
    }
    Ok(())
}

#[test]
fn unary_table_covers_the_family() {
    use crate::api::registry::API_OPS;
    for op in all_ops() {
        let entry = API_OPS.iter().find(|entry| entry.name == op);
        assert_eq!(entry.map(|e| e.into), Some(&["overwrite"][..]), "{op}");
    }
    assert_eq!(UNARY.len(), 19);
}

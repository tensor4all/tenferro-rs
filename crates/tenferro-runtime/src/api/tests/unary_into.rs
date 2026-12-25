//! Table-driven overwrite destination tests for same-dtype unary core
//! operations (#3355).

use std::collections::HashSet;

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    Dest, ErrorKind, Tensor, TensorScalar, TensorWrite, TypedTensor, TypedTensorViewMut,
    TypedTensorWrite,
};

use crate::CoreOps;

type TR<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnaryOp {
    Exp,
    Sign,
    Log,
    Expm1,
    Log1p,
    Erf,
    Erfc,
    Sin,
    Cos,
    Tanh,
    Sqrt,
    Rsqrt,
    Sigmoid,
    Silu,
    Softplus,
    Gelu,
    GeluTanh,
    Neg,
    Conj,
}

const UNARY_OPS: [UnaryOp; 19] = [
    UnaryOp::Exp,
    UnaryOp::Sign,
    UnaryOp::Log,
    UnaryOp::Expm1,
    UnaryOp::Log1p,
    UnaryOp::Erf,
    UnaryOp::Erfc,
    UnaryOp::Sin,
    UnaryOp::Cos,
    UnaryOp::Tanh,
    UnaryOp::Sqrt,
    UnaryOp::Rsqrt,
    UnaryOp::Sigmoid,
    UnaryOp::Silu,
    UnaryOp::Softplus,
    UnaryOp::Gelu,
    UnaryOp::GeluTanh,
    UnaryOp::Neg,
    UnaryOp::Conj,
];

impl UnaryOp {
    fn name(self) -> &'static str {
        match self {
            UnaryOp::Exp => "exp",
            UnaryOp::Sign => "sign",
            UnaryOp::Log => "log",
            UnaryOp::Expm1 => "expm1",
            UnaryOp::Log1p => "log1p",
            UnaryOp::Erf => "erf",
            UnaryOp::Erfc => "erfc",
            UnaryOp::Sin => "sin",
            UnaryOp::Cos => "cos",
            UnaryOp::Tanh => "tanh",
            UnaryOp::Sqrt => "sqrt",
            UnaryOp::Rsqrt => "rsqrt",
            UnaryOp::Sigmoid => "sigmoid",
            UnaryOp::Silu => "silu",
            UnaryOp::Softplus => "softplus",
            UnaryOp::Gelu => "gelu",
            UnaryOp::GeluTanh => "gelu_tanh",
            UnaryOp::Neg => "neg",
            UnaryOp::Conj => "conj",
        }
    }

    fn run_erased(
        self,
        a: &Tensor,
        e: &mut CpuEngine,
        dest: Dest<TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        match self {
            UnaryOp::Exp => a.exp_into(e, dest),
            UnaryOp::Sign => a.sign_into(e, dest),
            UnaryOp::Log => a.log_into(e, dest),
            UnaryOp::Expm1 => a.expm1_into(e, dest),
            UnaryOp::Log1p => a.log1p_into(e, dest),
            UnaryOp::Erf => a.erf_into(e, dest),
            UnaryOp::Erfc => a.erfc_into(e, dest),
            UnaryOp::Sin => a.sin_into(e, dest),
            UnaryOp::Cos => a.cos_into(e, dest),
            UnaryOp::Tanh => a.tanh_into(e, dest),
            UnaryOp::Sqrt => a.sqrt_into(e, dest),
            UnaryOp::Rsqrt => a.rsqrt_into(e, dest),
            UnaryOp::Sigmoid => a.sigmoid_into(e, dest),
            UnaryOp::Silu => a.silu_into(e, dest),
            UnaryOp::Softplus => a.softplus_into(e, dest),
            UnaryOp::Gelu => a.gelu_into(e, dest),
            UnaryOp::GeluTanh => a.gelu_tanh_into(e, dest),
            UnaryOp::Neg => a.neg_into(e, dest),
            UnaryOp::Conj => a.conj_into(e, dest),
        }
    }
}

trait UnaryScalar: TensorScalar + Copy + std::fmt::Debug {
    const SHAPE: [usize; 2] = [2, 4];
    fn samples() -> Vec<Self>;
    fn poison() -> Self;
    fn sentinel() -> Self;
    fn same_value(self, other: Self) -> bool;
    fn run_alloc(
        op: UnaryOp,
        a: &TypedTensor<Self>,
        e: &mut CpuEngine,
    ) -> tenferro_tensor::Result<TypedTensor<Self>>;
    fn run_into(
        op: UnaryOp,
        a: &TypedTensor<Self>,
        e: &mut CpuEngine,
        dest: Dest<TypedTensorWrite<'_, Self>>,
    ) -> tenferro_tensor::Result<()>;
}

macro_rules! impl_unary_scalar {
    ($ty:ty, $samples:expr, $poison:expr, $sentinel:expr, $same:expr) => {
        impl UnaryScalar for $ty {
            fn samples() -> Vec<Self> {
                $samples
            }

            fn poison() -> Self {
                $poison
            }

            fn sentinel() -> Self {
                $sentinel
            }

            fn same_value(self, other: Self) -> bool {
                ($same)(self, other)
            }

            fn run_alloc(
                op: UnaryOp,
                a: &TypedTensor<Self>,
                e: &mut CpuEngine,
            ) -> tenferro_tensor::Result<TypedTensor<Self>> {
                Ok(match op {
                    UnaryOp::Exp => a.exp(e)?,
                    UnaryOp::Sign => a.sign(e)?,
                    UnaryOp::Log => a.log(e)?,
                    UnaryOp::Expm1 => a.expm1(e)?,
                    UnaryOp::Log1p => a.log1p(e)?,
                    UnaryOp::Erf => a.erf(e)?,
                    UnaryOp::Erfc => a.erfc(e)?,
                    UnaryOp::Sin => a.sin(e)?,
                    UnaryOp::Cos => a.cos(e)?,
                    UnaryOp::Tanh => a.tanh(e)?,
                    UnaryOp::Sqrt => a.sqrt(e)?,
                    UnaryOp::Rsqrt => a.rsqrt(e)?,
                    UnaryOp::Sigmoid => a.sigmoid(e)?,
                    UnaryOp::Silu => a.silu(e)?,
                    UnaryOp::Softplus => a.softplus(e)?,
                    UnaryOp::Gelu => a.gelu(e)?,
                    UnaryOp::GeluTanh => a.gelu_tanh(e)?,
                    UnaryOp::Neg => a.neg(e)?,
                    UnaryOp::Conj => a.conj(e)?,
                })
            }

            fn run_into(
                op: UnaryOp,
                a: &TypedTensor<Self>,
                e: &mut CpuEngine,
                dest: Dest<TypedTensorWrite<'_, Self>>,
            ) -> tenferro_tensor::Result<()> {
                match op {
                    UnaryOp::Exp => a.exp_into(e, dest),
                    UnaryOp::Sign => a.sign_into(e, dest),
                    UnaryOp::Log => a.log_into(e, dest),
                    UnaryOp::Expm1 => a.expm1_into(e, dest),
                    UnaryOp::Log1p => a.log1p_into(e, dest),
                    UnaryOp::Erf => a.erf_into(e, dest),
                    UnaryOp::Erfc => a.erfc_into(e, dest),
                    UnaryOp::Sin => a.sin_into(e, dest),
                    UnaryOp::Cos => a.cos_into(e, dest),
                    UnaryOp::Tanh => a.tanh_into(e, dest),
                    UnaryOp::Sqrt => a.sqrt_into(e, dest),
                    UnaryOp::Rsqrt => a.rsqrt_into(e, dest),
                    UnaryOp::Sigmoid => a.sigmoid_into(e, dest),
                    UnaryOp::Silu => a.silu_into(e, dest),
                    UnaryOp::Softplus => a.softplus_into(e, dest),
                    UnaryOp::Gelu => a.gelu_into(e, dest),
                    UnaryOp::GeluTanh => a.gelu_tanh_into(e, dest),
                    UnaryOp::Neg => a.neg_into(e, dest),
                    UnaryOp::Conj => a.conj_into(e, dest),
                }
            }
        }
    };
}

impl_unary_scalar!(
    f32,
    vec![
        f32::NAN,
        -0.0,
        0.0,
        0.5,
        1.0,
        -2.0,
        f32::INFINITY,
        f32::NEG_INFINITY
    ],
    f32::NAN,
    7.5,
    |a: f32, b: f32| a.to_bits() == b.to_bits()
);
impl_unary_scalar!(
    f64,
    vec![
        f64::NAN,
        -0.0,
        0.0,
        0.5,
        1.0,
        -2.0,
        f64::INFINITY,
        f64::NEG_INFINITY
    ],
    f64::NAN,
    7.5,
    |a: f64, b: f64| a.to_bits() == b.to_bits()
);
impl_unary_scalar!(
    Complex32,
    vec![
        Complex32::new(0.5, -0.25),
        Complex32::new(-0.0, -0.0),
        Complex32::new(0.0, 1.0),
        Complex32::new(-2.0, 0.5),
        Complex32::new(f32::NAN, 0.0),
        Complex32::new(1.0, f32::INFINITY),
        Complex32::new(0.0, 0.0),
        Complex32::new(-1.0, -1.0),
    ],
    Complex32::new(f32::NAN, f32::NAN),
    Complex32::new(7.5, -3.25),
    |a: Complex32, b: Complex32| a.re.to_bits() == b.re.to_bits()
        && a.im.to_bits() == b.im.to_bits()
);
impl_unary_scalar!(
    Complex64,
    vec![
        Complex64::new(0.5, -0.25),
        Complex64::new(-0.0, -0.0),
        Complex64::new(0.0, 1.0),
        Complex64::new(-2.0, 0.5),
        Complex64::new(f64::NAN, 0.0),
        Complex64::new(1.0, f64::INFINITY),
        Complex64::new(0.0, 0.0),
        Complex64::new(-1.0, -1.0),
    ],
    Complex64::new(f64::NAN, f64::NAN),
    Complex64::new(7.5, -3.25),
    |a: Complex64, b: Complex64| a.re.to_bits() == b.re.to_bits()
        && a.im.to_bits() == b.im.to_bits()
);
impl_unary_scalar!(
    i32,
    vec![0, 1, -2, 3, -1, 2, 5, -4],
    0,
    7,
    |a: i32, b: i32| a == b
);

fn check_typed_admission<T: UnaryScalar>() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = TypedTensor::<T>::from_vec_col_major(T::SHAPE.to_vec(), T::samples())?;
    for op in UNARY_OPS {
        let context = format!("{} on {}", op.name(), std::any::type_name::<T>());
        match T::run_alloc(op, &a, &mut e) {
            Ok(want) => {
                let mut out =
                    TypedTensor::<T>::from_vec_col_major(T::SHAPE.to_vec(), vec![T::poison(); 8])?;
                T::run_into(op, &a, &mut e, Dest::overwrite(&mut out))?;
                assert_eq!(out.shape(), want.shape(), "{context}: shape");
                for (index, (&got, &expected)) in out
                    .host_data()?
                    .iter()
                    .zip(want.host_data()?.iter())
                    .enumerate()
                {
                    assert!(
                        got.same_value(expected),
                        "{context}: element {index}: {got:?} vs {expected:?}"
                    );
                }

                // Offset, strided destination with guard elements.
                let shape = T::SHAPE;
                let strides = [2isize, 4];
                let offset = 1isize;
                let len = 1 + 1 * 2 + 3 * 4 + 2;
                let mut storage = vec![T::sentinel(); len];
                let mut logical = Vec::new();
                for j in 0..shape[1] {
                    for i in 0..shape[0] {
                        let physical =
                            (offset + i as isize * strides[0] + j as isize * strides[1]) as usize;
                        storage[physical] = T::poison();
                        logical.push(physical);
                    }
                }
                {
                    let view = TypedTensorViewMut::<T>::from_slice(
                        shape.to_vec(),
                        strides.to_vec(),
                        offset,
                        &mut storage,
                    )?;
                    T::run_into(op, &a, &mut e, Dest::overwrite(view))?;
                }
                for (index, (&got, &expected)) in
                    logical.iter().zip(want.host_data()?.iter()).enumerate()
                {
                    assert!(
                        storage[got].same_value(expected),
                        "{context}: offset element {index}: {:?} vs {expected:?}",
                        storage[got]
                    );
                }
                let logical_set: HashSet<usize> = logical.into_iter().collect();
                for (physical, &value) in storage.iter().enumerate() {
                    if !logical_set.contains(&physical) {
                        assert!(
                            value.same_value(T::sentinel()),
                            "{context}: guard {physical} changed"
                        );
                    }
                }
            }
            Err(alloc_err) => {
                let mut out = TypedTensor::<T>::from_vec_col_major(
                    T::SHAPE.to_vec(),
                    vec![T::sentinel(); 8],
                )?;
                let before = out.host_data()?.to_vec();
                let into_err =
                    T::run_into(op, &a, &mut e, Dest::overwrite(&mut out)).expect_err(&context);
                assert_eq!(
                    into_err.kind(),
                    alloc_err.kind(),
                    "{context}: {into_err} vs {alloc_err}"
                );
                for (index, (&got, &expected)) in
                    out.host_data()?.iter().zip(before.iter()).enumerate()
                {
                    assert!(
                        got.same_value(expected),
                        "{context}: rejected write at {index}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn unary_into_matches_allocating_for_supported_dtypes() -> TR<()> {
    check_typed_admission::<f32>()?;
    check_typed_admission::<f64>()
}

#[test]
fn unary_into_complex_and_integer_admission_matches_allocating() -> TR<()> {
    check_typed_admission::<Complex32>()?;
    check_typed_admission::<Complex64>()?;
    check_typed_admission::<i32>()
}

#[test]
fn unary_into_rejects_accumulate_and_scaled_without_writing() -> TR<()> {
    let mut e = CpuEngine::serial();
    let sentinel = [7.5_f64, -3.25, 1.0, 2.0, 3.0, 4.0];
    let a = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![0.5, 1.0, 2.0, 3.0, 4.0, 5.0])?;
    let a_erased = Tensor::from_typed(a.duplicate()?);
    for op in UNARY_OPS {
        for label in ["accumulate", "scaled"] {
            let mut out = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], sentinel.to_vec())?;
            let before = out.host_data()?.to_vec();
            let dest = if label == "accumulate" {
                Dest::accumulate(&mut out)
            } else {
                Dest::scaled(&mut out, 2.0_f64, 0.0_f64)
            };
            let err = f64::run_into(op, &a, &mut e, dest).expect_err(label);
            assert_eq!(
                err.kind(),
                ErrorKind::Unsupported,
                "{} typed {label}: {err}",
                op.name()
            );
            assert_eq!(out.host_data()?, before.as_slice());

            let mut out_e = Tensor::from_vec_col_major(vec![2, 3], sentinel.to_vec())?;
            let before_e = out_e.as_slice::<f64>()?.to_vec();
            let dest_e = if label == "accumulate" {
                Dest::accumulate(&mut out_e)
            } else {
                Dest::scaled(&mut out_e, 2.0_f64, 0.0_f64)
            };
            let err = op.run_erased(&a_erased, &mut e, dest_e).expect_err(label);
            assert_eq!(
                err.kind(),
                ErrorKind::Unsupported,
                "{} erased {label}: {err}",
                op.name()
            );
            assert_eq!(out_e.as_slice::<f64>()?, before_e.as_slice());
        }
    }
    Ok(())
}

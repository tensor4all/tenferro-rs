//! Checked and explicit dtype conversions.

use std::mem::MaybeUninit;

use num_complex::{Complex32, Complex64};
use strided_kernel::{
    ErasedRawStridedPtr, ErasedRawStridedRef, ErasedRawStridedUninitMut, Exec,
    KernelStorageElement, StridedView, StridedViewMut,
};

use crate::host::{map_strided, with_host_exec, write_target};
use tenferro_core::{
    op::{Call, Error, Meta, Metas, Op, Operand, Shapes},
    target::Target,
    tensor::{DType, Element, View},
};

fn builtin(dtype: DType) -> bool {
    !matches!(dtype, DType::External(_))
}

/// The promotion lattice of the seven built-in dtypes.
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::DType;
/// use tenferro_route_ops::cast::promote_dtype;
/// assert_eq!(promote_dtype(DType::I32, DType::F32), Some(DType::F64));
/// assert_eq!(promote_dtype(DType::F32, DType::C32), Some(DType::C32));
/// ```
pub fn promote_dtype(lhs: DType, rhs: DType) -> Option<DType> {
    use DType::{Bool, C32, C64, F32, F64, I32, I64};
    Some(match (lhs, rhs) {
        (Bool, Bool) => Bool,
        (Bool, other) | (other, Bool) => other,
        (I32, I32) => I32,
        (I32 | I64, I32 | I64) => I64,
        (I32 | I64, F32 | F64) | (F32 | F64, I32 | I64) => F64,
        (I32 | I64, C32 | C64) | (C32 | C64, I32 | I64) => C64,
        (F32, F32) => F32,
        (F32 | F64, F32 | F64) => F64,
        (C32, C32) => C32,
        (C32 | C64, C32 | C64) => C64,
        (F32, C32) | (C32, F32) => C32,
        (F32, C64) | (C64, F32) | (F64, C32) | (C32, F64) | (F64, C64) | (C64, F64) => C64,
        _ => return None,
    })
}

/// Whether `convert` accepts `from -> to`.
///
/// Checked conversion follows the dtype promotion lattice; explicit lossy
/// projections belong to [`Cast`].
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::DType;
/// use tenferro_route_ops::cast::can_convert_dtype;
/// assert!(can_convert_dtype(DType::F32, DType::F64));
/// assert!(!can_convert_dtype(DType::F64, DType::I32));
/// ```
pub fn can_convert_dtype(from: DType, to: DType) -> bool {
    builtin(from) && builtin(to) && promote_dtype(from, to) == Some(to)
}

/// Checked dtype conversion along the promotion lattice.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::apply;
/// use tenferro_core::tensor::{DType, Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Convert;
///
/// let x = Tensor::new([2], &[1.0_f64, 2.0])?;
/// let y = apply(&Convert { to: DType::C64 }, &mut serial(), [&x])?;
/// assert_eq!(y.dtype(), DType::C64);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Convert {
    /// Destination dtype.
    pub to: DType,
}

/// Explicit, possibly lossy dtype projection.
///
/// The checked cast semantics of `strided-kernel` apply: float and complex
/// values cast to an integer must be finite and in range, `i64 -> i32` wraps,
/// and complex -> real drops the imaginary part.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::apply;
/// use tenferro_core::tensor::{DType, Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Cast;
///
/// let x = Tensor::new([2], &[1.5_f64, -2.0])?;
/// let y = apply(&Cast { to: DType::I32 }, &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<i32>()?.data(), &[1, -2]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cast {
    /// Destination dtype.
    pub to: DType,
}

impl Convert {
    /// A checked conversion to `to`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::DType;
    /// use tenferro_route_ops::Convert;
    /// assert_eq!(Convert::new(DType::F64).to, DType::F64);
    /// ```
    pub const fn new(to: DType) -> Self {
        Self { to }
    }
}

impl Cast {
    /// An explicit projection to `to`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::DType;
    /// use tenferro_route_ops::Cast;
    /// assert_eq!(Cast::new(DType::I32).to, DType::I32);
    /// ```
    pub const fn new(to: DType) -> Self {
        Self { to }
    }
}

fn infer_conversion(from: DType, to: DType, checked: bool) -> Result<(), Error> {
    if !builtin(from) || !builtin(to) {
        return Err(Error::Unsupported);
    }
    if checked && !can_convert_dtype(from, to) {
        return Err(Error::Unsupported);
    }
    Ok(())
}

impl Op for Convert {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [x] = x else {
            return Err(Error::Shape);
        };
        infer_conversion(x.dtype, self.to, true)?;
        y.push(Meta::new(self.to, x.dims.clone()));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run_conversion_op(self, call)
    }
}

impl Op for Cast {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [x] = x else {
            return Err(Error::Shape);
        };
        infer_conversion(x.dtype, self.to, false)?;
        y.push(Meta::new(self.to, x.dims.clone()));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run_conversion_op(self, call)
    }
}

fn run_conversion_op(op: &impl Op, call: Call<'_>) -> Result<(), Error> {
    let (mut e, x, y) = call.open(op)?;
    with_host_exec(&mut e, |exec| run_conversion(x, y, exec))
}

fn run_conversion(x: &[Operand<'_>], y: &mut [Target<'_>], exec: Exec<'_>) -> Result<(), Error> {
    let [operand] = x else {
        return Err(Error::Shape);
    };
    let [target] = y else {
        return Err(Error::Shape);
    };
    let Operand::Read { view, conj } = *operand else {
        return Err(Error::Unsupported);
    };
    run_cast_view(view, conj, target, exec)
}

fn run_cast_view(
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    if conj
        && matches!(input.dtype(), DType::C32 | DType::C64)
        && matches!(y.dtype(), DType::C32 | DType::C64)
    {
        return run_conjugated_complex_cast(input, y, exec);
    }
    // A real output only reads the real part (or tests non-zero), which
    // conjugation leaves unchanged; non-complex inputs never carry `conj`.
    run_cast_view_unconjugated(input, y, exec)
}

fn run_cast_view_unconjugated(
    input: View<'_>,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    macro_rules! arm {
        ($ty:ty) => {
            run_cast_typed::<$ty>(input, y, exec)
        };
    }
    match input.dtype() {
        DType::F32 => arm!(f32),
        DType::F64 => arm!(f64),
        DType::I32 => arm!(i32),
        DType::I64 => arm!(i64),
        DType::Bool => arm!(bool),
        DType::C32 => arm!(num_complex::Complex32),
        DType::C64 => arm!(num_complex::Complex64),
        _ => Err(Error::Unsupported),
    }
}

fn run_cast_typed<InT: KernelStorageElement + Element>(
    input: View<'_>,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let guard = input.map()?;
    let view = guard.host::<InT>()?;
    let erased = ErasedRawStridedRef::from_slice::<InT>(
        view.data(),
        view.dims(),
        view.strides(),
        view.offset(),
    )
    .map_err(map_strided)?;
    let src = ErasedRawStridedPtr::from_ref(&erased);
    match y.dtype() {
        DType::F32 => cast_into_out::<f32>(&src, y, exec),
        DType::F64 => cast_into_out::<f64>(&src, y, exec),
        DType::I32 => cast_into_out::<i32>(&src, y, exec),
        DType::I64 => cast_into_out::<i64>(&src, y, exec),
        DType::Bool => cast_into_out::<bool>(&src, y, exec),
        DType::C32 => cast_into_out::<num_complex::Complex32>(&src, y, exec),
        DType::C64 => cast_into_out::<num_complex::Complex64>(&src, y, exec),
        _ => Err(Error::Unsupported),
    }
}

fn run_conjugated_complex_cast(
    input: View<'_>,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    macro_rules! arm {
        ($in_ty:ty, $out_ty:ty, $conv:expr) => {{
            let guard = input.map()?;
            let view = guard.host::<$in_ty>()?;
            let src =
                StridedView::<$in_ty>::new(view.data(), view.dims(), view.strides(), view.offset())
                    .map_err(map_strided)?
                    .conj();
            let conv = $conv;
            write_target::<$out_ty>(y, |dest, dims, strides| {
                let mut dst = StridedViewMut::<MaybeUninit<$out_ty>>::new(dest, dims, strides, 0)
                    .map_err(map_strided)?;
                strided_kernel::map_into(
                    &mut dst,
                    &src,
                    |value| MaybeUninit::new(conv(value)),
                    exec,
                )
                .map_err(map_strided)
            })
        }};
    }
    match (input.dtype(), y.dtype()) {
        (DType::C32, DType::C32) => arm!(Complex32, Complex32, |z: Complex32| z),
        (DType::C32, DType::C64) => arm!(Complex32, Complex64, |z: Complex32| {
            Complex64::new(z.re as f64, z.im as f64)
        }),
        (DType::C64, DType::C32) => arm!(Complex64, Complex32, |z: Complex64| {
            Complex32::new(z.re as f32, z.im as f32)
        }),
        (DType::C64, DType::C64) => arm!(Complex64, Complex64, |z: Complex64| z),
        _ => Err(Error::Unsupported),
    }
}

fn cast_into_out<OutT>(
    src: &ErasedRawStridedPtr<'_>,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error>
where
    OutT: KernelStorageElement + Element,
{
    write_target::<OutT>(y, |dest, dims, strides| {
        let mut dst = ErasedRawStridedUninitMut::from_uninit_slice::<OutT>(dest, dims, strides, 0)
            .map_err(map_strided)?;
        strided_kernel::erased_cast_into_uninit(&mut dst, src, exec).map_err(map_strided)
    })
}

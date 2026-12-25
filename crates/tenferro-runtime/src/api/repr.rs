//! Result types of the core grammar per input representation.

use tenferro_tensor::{
    AsView, DType, Erased, Error, Repr, Tensor, TensorScalar, TensorWrite, Typed, TypedTensor,
    TypedTensorWrite, ValidationError,
};

/// The core result types for an input representation.
///
/// `Erased` returns [`Tensor`] everywhere. `Typed<T>` returns
/// `TypedTensor<T::Real>` for real-valued results (`abs`) and
/// `TypedTensor<bool>` for predicates (`compare`).
///
/// # Examples
///
/// ```
/// use tenferro_runtime::CoreRepr;
/// use tenferro_tensor::{Erased, Tensor, Typed};
///
/// let t = Tensor::from_vec_col_major(vec![1], vec![true])?;
/// let erased = <Erased as CoreRepr>::wrap_bool("compare", t.duplicate()?)?;
/// let typed = <Typed<f64> as CoreRepr>::wrap_bool("compare", t.duplicate()?)?;
/// assert_eq!(erased.shape(), typed.shape());
/// // A typed result of another dtype is a validation error naming the op.
/// assert!(<Typed<f64> as CoreRepr>::wrap_value_of("add", t).is_err());
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub trait CoreRepr: Repr {
    /// The real-valued result type (`Tensor` or `TypedTensor<T::Real>`).
    type Real;
    /// The predicate result type (`Tensor` or `TypedTensor<bool>`).
    type Bool;
    /// The writable target type for a real-valued result.
    type RealWrite<'a>;
    /// The writable target type for a predicate result.
    type BoolWrite<'a>;

    /// Wrap the erased result of `op` in this representation's value type;
    /// typed representations check the dtype.
    ///
    /// # Errors
    ///
    /// Returns `Error::Validation` with `ValidationError::DTypeMismatch` (op
    /// `op`) when a typed representation receives a tensor of another dtype.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::CoreRepr;
    /// use tenferro_tensor::{Tensor, Typed};
    ///
    /// let t = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// assert!(<Typed<f64> as CoreRepr>::wrap_value_of("add", t.duplicate()?).is_ok());
    /// assert!(<Typed<f32> as CoreRepr>::wrap_value_of("add", t).is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn wrap_value_of(op: &'static str, t: Tensor) -> tenferro_tensor::Result<Self::Value>;

    /// Wrap the erased real-valued result of `op`; typed representations
    /// check the dtype.
    ///
    /// # Errors
    ///
    /// Returns `Error::Validation` with `ValidationError::DTypeMismatch` when a
    /// typed representation receives a tensor of another dtype.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::CoreRepr;
    /// use tenferro_tensor::{Tensor, Typed};
    ///
    /// let t = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// assert!(<Typed<f64> as CoreRepr>::wrap_real("abs", t.duplicate()?).is_ok());
    /// assert!(<Typed<f32> as CoreRepr>::wrap_real("abs", t).is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn wrap_real(op: &'static str, t: Tensor) -> tenferro_tensor::Result<Self::Real>;

    /// Wrap the erased predicate result of `op`; typed representations check
    /// the dtype.
    ///
    /// # Errors
    ///
    /// Returns `Error::Validation` with `ValidationError::DTypeMismatch` when a
    /// typed representation receives a tensor of another dtype.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::CoreRepr;
    /// use tenferro_tensor::{Tensor, Typed};
    ///
    /// let flags = Tensor::from_vec_col_major(vec![2], vec![true, false])?;
    /// assert!(<Typed<f64> as CoreRepr>::wrap_bool("compare", flags).is_ok());
    /// let real = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// assert!(<Typed<f64> as CoreRepr>::wrap_bool("compare", real).is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn wrap_bool(op: &'static str, t: Tensor) -> tenferro_tensor::Result<Self::Bool>;

    /// Erase a real-result writable target to [`TensorWrite`]. Metadata only.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::CoreRepr;
    /// use tenferro_tensor::{Erased, Tensor, TensorWrite};
    ///
    /// let mut t = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// let erased = <Erased as CoreRepr>::erase_real_write(TensorWrite::from_tensor(&mut t));
    /// assert_eq!(erased.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn erase_real_write<'a>(w: Self::RealWrite<'a>) -> TensorWrite<'a>;

    /// Erase a predicate-result writable target to [`TensorWrite`]. Metadata only.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::CoreRepr;
    /// use tenferro_tensor::{Erased, Tensor, TensorWrite};
    ///
    /// let mut t = Tensor::from_vec_col_major(vec![2], vec![true, false])?;
    /// let erased = <Erased as CoreRepr>::erase_bool_write(TensorWrite::from_tensor(&mut t));
    /// assert_eq!(erased.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn erase_bool_write<'a>(w: Self::BoolWrite<'a>) -> TensorWrite<'a>;
}

impl CoreRepr for Erased {
    type Real = Tensor;
    type Bool = Tensor;
    type RealWrite<'a> = TensorWrite<'a>;
    type BoolWrite<'a> = TensorWrite<'a>;

    fn wrap_value_of(_op: &'static str, t: Tensor) -> tenferro_tensor::Result<Tensor> {
        Ok(t)
    }

    fn wrap_real(_op: &'static str, t: Tensor) -> tenferro_tensor::Result<Tensor> {
        Ok(t)
    }

    fn wrap_bool(_op: &'static str, t: Tensor) -> tenferro_tensor::Result<Tensor> {
        Ok(t)
    }

    fn erase_real_write<'a>(w: Self::RealWrite<'a>) -> TensorWrite<'a> {
        w
    }

    fn erase_bool_write<'a>(w: Self::BoolWrite<'a>) -> TensorWrite<'a> {
        w
    }
}

impl<T: TensorScalar> CoreRepr for Typed<T> {
    type Real = TypedTensor<<T as TensorScalar>::Real>;
    type Bool = TypedTensor<bool>;
    type RealWrite<'a> = TypedTensorWrite<'a, <T as TensorScalar>::Real>;
    type BoolWrite<'a> = TypedTensorWrite<'a, bool>;

    fn wrap_value_of(op: &'static str, t: Tensor) -> tenferro_tensor::Result<TypedTensor<T>> {
        typed_result::<T>(op, t)
    }

    fn wrap_real(op: &'static str, t: Tensor) -> tenferro_tensor::Result<Self::Real> {
        typed_result::<<T as TensorScalar>::Real>(op, t)
    }

    fn wrap_bool(op: &'static str, t: Tensor) -> tenferro_tensor::Result<Self::Bool> {
        typed_result::<bool>(op, t)
    }

    fn erase_real_write<'a>(w: Self::RealWrite<'a>) -> TensorWrite<'a> {
        w.into_tensor_write()
    }

    fn erase_bool_write<'a>(w: Self::BoolWrite<'a>) -> TensorWrite<'a> {
        w.into_tensor_write()
    }
}

/// The typed result of `op`, or the dtype mismatch the typed surface has
/// always reported for a provider result of another dtype.
fn typed_result<U: TensorScalar>(
    op: &'static str,
    t: Tensor,
) -> tenferro_tensor::Result<TypedTensor<U>> {
    let actual: DType = t.dtype();
    t.into_typed::<U>().map_err(|_| {
        Error::validation(
            op,
            ValidationError::DTypeMismatch {
                expected: U::dtype(),
                actual,
            },
        )
    })
}

/// A representation that can be the condition of `where_select`: the erased
/// representation (checked at run time) or `Typed<bool>`.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::SelectCondition;
/// use tenferro_tensor::{Erased, Typed};
///
/// fn is_condition<C: SelectCondition>() {}
/// is_condition::<Erased>();
/// is_condition::<Typed<bool>>();
/// ```
pub trait SelectCondition: Repr {}

impl SelectCondition for Erased {}
impl SelectCondition for Typed<bool> {}

/// The branches of `where_select` for a condition representation `C`: any
/// [`AsView`] input, available only when `C` is a [`SelectCondition`], so a
/// typed non-`bool` receiver does not offer `where_select`.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::SelectOperand;
/// use tenferro_tensor::{Tensor, Typed};
///
/// fn branch<Y: SelectOperand<Typed<bool>> + ?Sized>(_: &Y) {}
/// branch(&Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub trait SelectOperand<C>: AsView {}

impl<Y: AsView + ?Sized, C: SelectCondition> SelectOperand<C> for Y {}

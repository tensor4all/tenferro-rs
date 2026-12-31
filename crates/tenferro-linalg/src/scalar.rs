//! Sealed scalar trait of the statically typed linear algebra methods.

use num_complex::{Complex32, Complex64};
use tenferro_cpu::PoolScalar;
use tenferro_tensor::TensorScalar;

/// Scalar types supported by statically typed linear algebra methods: `f32`, `f64`,
/// `Complex32` and `Complex64`.
///
/// The trait is sealed: its supertrait lives in a private module, so no other type can implement
/// it. It names the two output scalars a factorization of `Self` can return.
///
/// | `Self` | [`RealScalar`](LinalgScalar::RealScalar) | [`Complex`](LinalgScalar::Complex) |
/// | --- | --- | --- |
/// | `f32` | `f32` | `Complex32` |
/// | `f64` | `f64` | `Complex64` |
/// | `Complex32` | `f32` | `Complex32` |
/// | `Complex64` | `f64` | `Complex64` |
///
/// # Examples
///
/// ```rust
/// use num_complex::Complex64;
/// use tenferro_linalg::LinalgScalar;
///
/// fn accepts_linalg_scalar<T: LinalgScalar>() {}
/// accepts_linalg_scalar::<f64>();
///
/// fn spectrum_scalar<T: LinalgScalar>() -> &'static str {
///     std::any::type_name::<T::RealScalar>()
/// }
/// assert_eq!(spectrum_scalar::<Complex64>(), "f64");
/// ```
pub trait LinalgScalar: TensorScalar + private::Sealed {
    /// Complex counterpart used by general eigendecomposition.
    type Complex: TensorScalar + PoolScalar + Default;
    /// Real scalar of singular values and Hermitian eigenvalues.
    type RealScalar: TensorScalar + PoolScalar + Default;
}

pub(crate) mod private {
    use tcontract_exec::Exec;
    use tenferro_cpu::BufferPool;
    use tenferro_tensor::{TypedTensor, TypedTensorView};

    /// `(U, S, Vᴴ)` of the borrowed SVD entry.
    pub type Svd<T> = (
        TypedTensor<T>,
        TypedTensor<<T as super::LinalgScalar>::RealScalar>,
        TypedTensor<T>,
    );

    /// The sealing supertrait of [`LinalgScalar`](super::LinalgScalar).
    ///
    /// `pub` inside a private module: nameable as a supertrait, unreachable outside the crate.
    /// Its methods route the public borrowed-`Exec` entries to the compiled provider route's typed
    /// bodies per concrete type, which is what lets the public bound stay free of the provider's
    /// own scalar traits (whose `Real`/`Complex` names would otherwise collide with
    /// `LinalgScalar::Complex`).
    pub trait Sealed {
        /// The body of the public `svd_on_exec`.
        ///
        /// # Errors
        ///
        /// As the public `svd_on_exec`: `ValidationError::RankMismatch` below rank 2,
        /// `Error::Unsupported` for a negative stride, `Error::RuntimeState` for non-host storage,
        /// `ValidationError::InvalidArgument` for an overflowing count or out-of-range layout, and
        /// a provider failure mapped by `map_error`.
        fn svd_on_exec(
            exec: &mut Exec<'_>,
            buffers: &mut BufferPool,
            view: &TypedTensorView<'_, Self>,
            full: bool,
        ) -> tenferro_tensor::Result<Svd<Self>>
        where
            Self: super::LinalgScalar + Sized;
        /// The body of the public `svd_values_on_exec`.
        ///
        /// # Errors
        ///
        /// As the public `svd_values_on_exec`: `ValidationError::RankMismatch` below rank 2,
        /// `Error::Unsupported` for a negative stride, `Error::RuntimeState` for non-host storage,
        /// `ValidationError::InvalidArgument` for an overflowing count or out-of-range layout, and
        /// a provider failure mapped by `map_error`.
        fn svd_values_on_exec(
            exec: &mut Exec<'_>,
            buffers: &mut BufferPool,
            view: &TypedTensorView<'_, Self>,
        ) -> tenferro_tensor::Result<TypedTensor<<Self as super::LinalgScalar>::RealScalar>>
        where
            Self: super::LinalgScalar + Sized;
        /// The body of the public `qr_on_exec`.
        ///
        /// # Errors
        ///
        /// As the public `qr_on_exec`: `ValidationError::RankMismatch` below rank 2,
        /// `Error::Unsupported` for a negative stride, `Error::RuntimeState` for non-host storage,
        /// `ValidationError::InvalidArgument` for an overflowing count or out-of-range layout, and
        /// a provider failure mapped by `map_error`.
        fn qr_on_exec(
            exec: &mut Exec<'_>,
            buffers: &mut BufferPool,
            view: &TypedTensorView<'_, Self>,
            positive: bool,
        ) -> tenferro_tensor::Result<(TypedTensor<Self>, TypedTensor<Self>)>
        where
            Self: super::LinalgScalar + Sized;
        /// The body of the public `eigh_on_exec`.
        ///
        /// # Errors
        ///
        /// As the public `eigh_on_exec`: `ValidationError::RankMismatch` below rank 2, `ValidationError::ShapeMismatch` for a non-square matrix,
        /// `Error::Unsupported` for a negative stride, `Error::RuntimeState` for non-host storage,
        /// `ValidationError::InvalidArgument` for an overflowing count or out-of-range layout, and
        /// a provider failure mapped by `map_error`.
        #[allow(clippy::type_complexity)]
        fn eigh_on_exec(
            exec: &mut Exec<'_>,
            buffers: &mut BufferPool,
            view: &TypedTensorView<'_, Self>,
        ) -> tenferro_tensor::Result<(
            TypedTensor<<Self as super::LinalgScalar>::RealScalar>,
            TypedTensor<Self>,
        )>
        where
            Self: super::LinalgScalar + Sized;
        /// The body of the public `eigh_values_on_exec`.
        ///
        /// # Errors
        ///
        /// As the public `eigh_values_on_exec`: `ValidationError::RankMismatch` below rank 2, `ValidationError::ShapeMismatch` for a non-square matrix,
        /// `Error::Unsupported` for a negative stride, `Error::RuntimeState` for non-host storage,
        /// `ValidationError::InvalidArgument` for an overflowing count or out-of-range layout, and
        /// a provider failure mapped by `map_error`.
        fn eigh_values_on_exec(
            exec: &mut Exec<'_>,
            buffers: &mut BufferPool,
            view: &TypedTensorView<'_, Self>,
        ) -> tenferro_tensor::Result<TypedTensor<<Self as super::LinalgScalar>::RealScalar>>
        where
            Self: super::LinalgScalar + Sized;
        /// The body of the public `eig_values_on_exec`.
        ///
        /// # Errors
        ///
        /// As the public `eig_values_on_exec`: `ValidationError::RankMismatch` below rank 2, `ValidationError::ShapeMismatch` for a non-square matrix,
        /// `Error::Unsupported` for a negative stride, `Error::RuntimeState` for non-host storage,
        /// `ValidationError::InvalidArgument` for an overflowing count or out-of-range layout, and
        /// a provider failure mapped by `map_error`.
        fn eig_values_on_exec(
            exec: &mut Exec<'_>,
            buffers: &mut BufferPool,
            view: &TypedTensorView<'_, Self>,
        ) -> tenferro_tensor::Result<TypedTensor<<Self as super::LinalgScalar>::Complex>>
        where
            Self: super::LinalgScalar + Sized;
    }

    macro_rules! impl_sealed {
        ($($scalar:ty),*) => {$(
            impl Sealed for $scalar {
                fn svd_on_exec(
                    exec: &mut Exec<'_>,
                    buffers: &mut BufferPool,
                    view: &TypedTensorView<'_, Self>,
                    full: bool,
                ) -> tenferro_tensor::Result<Svd<Self>> {
                    crate::cpu::linalg::faer_linalg::svd_typed(exec, buffers, view, full)
                }
                fn svd_values_on_exec(
                    exec: &mut Exec<'_>,
                    buffers: &mut BufferPool,
                    view: &TypedTensorView<'_, Self>,
                ) -> tenferro_tensor::Result<TypedTensor<<Self as super::LinalgScalar>::RealScalar>> {
                    crate::cpu::linalg::faer_linalg::svd_values_typed(exec, buffers, view)
                }
                fn qr_on_exec(
                    exec: &mut Exec<'_>,
                    buffers: &mut BufferPool,
                    view: &TypedTensorView<'_, Self>,
                    positive: bool,
                ) -> tenferro_tensor::Result<(TypedTensor<Self>, TypedTensor<Self>)> {
                    crate::cpu::linalg::faer_linalg::qr_typed(exec, buffers, view, positive)
                }
                fn eigh_on_exec(
                    exec: &mut Exec<'_>,
                    buffers: &mut BufferPool,
                    view: &TypedTensorView<'_, Self>,
                ) -> tenferro_tensor::Result<(
                    TypedTensor<<Self as super::LinalgScalar>::RealScalar>,
                    TypedTensor<Self>,
                )> {
                    crate::cpu::linalg::faer_linalg::eigh_typed(exec, buffers, view)
                }
                fn eigh_values_on_exec(
                    exec: &mut Exec<'_>,
                    buffers: &mut BufferPool,
                    view: &TypedTensorView<'_, Self>,
                ) -> tenferro_tensor::Result<TypedTensor<<Self as super::LinalgScalar>::RealScalar>> {
                    crate::cpu::linalg::faer_linalg::eigh_values_typed(exec, buffers, view)
                }
                fn eig_values_on_exec(
                    exec: &mut Exec<'_>,
                    buffers: &mut BufferPool,
                    view: &TypedTensorView<'_, Self>,
                ) -> tenferro_tensor::Result<TypedTensor<<Self as super::LinalgScalar>::Complex>> {
                    crate::cpu::linalg::faer_linalg::eig_values_typed(exec, buffers, view)
                }
            }
        )*};
    }
    #[cfg(feature = "dtype-f32")]
    impl_sealed!(f32);
    #[cfg(feature = "dtype-f64")]
    impl_sealed!(f64);
    #[cfg(feature = "dtype-c32")]
    impl_sealed!(num_complex::Complex32);
    #[cfg(feature = "dtype-c64")]
    impl_sealed!(num_complex::Complex64);
}

#[cfg(feature = "dtype-f32")]
impl LinalgScalar for f32 {
    type Complex = Complex32;
    type RealScalar = f32;
}
#[cfg(feature = "dtype-f64")]
impl LinalgScalar for f64 {
    type Complex = Complex64;
    type RealScalar = f64;
}
#[cfg(feature = "dtype-c32")]
impl LinalgScalar for Complex32 {
    type Complex = Complex32;
    type RealScalar = f32;
}
#[cfg(feature = "dtype-c64")]
impl LinalgScalar for Complex64 {
    type Complex = Complex64;
    type RealScalar = f64;
}

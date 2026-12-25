//! Vectorized kernels for the elementwise analytic operations.
//!
//! `tenferro-cpu` evaluates `exp`/`log`/`sin`/`cos`/`tanh`/`expm1`/`log1p`/`erf` one element at a time
//! through `strided_kernel::map_into`, and Rust does not vectorize calls into libm, so those paths
//! run at the speed of the scalar C library. This module maps an operation onto `elem-simd-math`,
//! which selects the best SIMD level for the running CPU.
//!
//! `strided_basic::map_into_uninit_with_kernel` owns everything else: which flat runs exist, how
//! the destination slices are built, and how many threads run the operation. It calls back here
//! once per run, so the kernel sits inside the parallel leaf rather than beside it. Every other
//! layout keeps the `map_into` path, so the two agree element for element; only the rounding
//! differs, by at most the bound documented for the kernel (1.0 ULP for these operations).
//!
//! `pow` is deliberately absent. SLEEF's `pow` — the source of `elem-simd-math` — is slower than the
//! platform `libm`, and glibc's is also correctly rounded, so `pow` keeps the scalar path. The
//! measurements are in that crate's `docs/findings-pow.md`.
//!
//! # Sampled `log1p`/`expm1` boundary contract
//!
//! The `log1p` and `expm1` boundary regression tables live in
//! `tests/simd_math_cases/table.rs` (generated offline with MPFR, round-to-nearest
//! ties-to-even; see `scripts/generate_simd_math_bounds.py`) and are shared by
//! the SIMD kernels and the CPU scalar path. They pin exact input bits and
//! correctly rounded reference bits for `±0`, subnormals, normal boundaries,
//! `±epsilon/4`, `±epsilon`, `±1`, infinities, NaN, the neighbours of `-1` and
//! maximum finite for `log1p`, and the overflow transition and large negative
//! inputs for `expm1`.
//!
//! A finite nonzero reference allows at most two representable steps in the
//! target dtype under monotonic integer ordering, and requires a finite,
//! nonzero result of the right sign (even at the smallest subnormal). Zero must
//! match its exact sign, infinity its exact sign, and NaN only its
//! classification. This is a sampled integration tolerance for those tables,
//! separate from the provider's own accuracy claim (1.0 ULP for these kernels).
//!
//! The SIMD kernel tests live in `simd_math/tests.rs`; the routed operator and
//! adapter accept/decline tests live in `tests/cpu_tests/simd_math_bounds.rs`
//! and run both with and without the `simd-math` feature.
//!
//! Known provider exception: `elem-simd-math` 0.1.3 `log1p` returns `+0` for
//! both signs of the minimum subnormal, violating the nonzero/sign clause
//! above. The enabled SIMD and routed cycle tests therefore omit those two
//! rows; the ignored reproducers
//! `simd_math::tests::{f64,f32}_log1p_min_subnormal_simd_provider_reproducer`
//! and
//! `tests::simd_math_bounds::{f64,f32}_log1p_min_subnormal_cpu_operator_provider_reproducer`
//! cycle the full table and pin the violation for the separate provider fix.
//! The non-SIMD scalar path passes all rows, including both subnormals.

use core::any::TypeId;
use core::mem::MaybeUninit;

#[cfg(feature = "simd-math")]
use elem_simd_math::{f32 as kernels32, f64 as kernels64};
use tenferro_core_ops::PrimitiveOpKind;

/// Which vectorized kernel an operation should try, resolved once at the dispatch boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VectorKernel {
    /// The operation has no vectorized kernel.
    None,
    Exp,
    Log,
    Sin,
    Cos,
    Tanh,
    Expm1,
    Log1p,
    Erf,
    Erfc,
}

impl VectorKernel {
    /// Resolves the vectorized kernel for a primitive operation, if one exists.
    pub(crate) fn from_primitive_op(op: PrimitiveOpKind) -> Self {
        match op {
            PrimitiveOpKind::Exp => Self::Exp,
            PrimitiveOpKind::Log => Self::Log,
            PrimitiveOpKind::Sin => Self::Sin,
            PrimitiveOpKind::Cos => Self::Cos,
            PrimitiveOpKind::Tanh => Self::Tanh,
            PrimitiveOpKind::Expm1 => Self::Expm1,
            PrimitiveOpKind::Log1p => Self::Log1p,
            PrimitiveOpKind::Erf => Self::Erf,
            PrimitiveOpKind::Erfc => Self::Erfc,
            _ => Self::None,
        }
    }
}

/// Applies `kernel` to `src`, writing `dst`.
///
/// Returns `false` when there is no vectorized kernel for `T`, leaving `dst` untouched. Without the
/// `simd-math` feature there is never one, and the caller runs the scalar `libm` path.
#[cfg(not(feature = "simd-math"))]
pub(crate) fn apply<T: 'static>(
    _kernel: VectorKernel,
    _src: &[T],
    _dst: &mut [MaybeUninit<T>],
) -> bool {
    false
}

/// Applies `kernel` to `src`, writing `dst`; the `simd-math` build of [`apply`].
///
/// Returns `false` when there is no vectorized kernel for `T`, leaving `dst` untouched.
#[cfg(feature = "simd-math")]
pub(crate) fn apply<T: 'static>(
    kernel: VectorKernel,
    src: &[T],
    dst: &mut [MaybeUninit<T>],
) -> bool {
    if kernel == VectorKernel::None || src.is_empty() || src.len() != dst.len() {
        return false;
    }
    // SAFETY: `TypeId` is injective, so each comparison proves that `T` is that scalar; the
    // reinterpreted slices then have the element type and the length the callee expects. `dst` is a
    // full-overwrite destination, so no element is read before it is written.
    if TypeId::of::<T>() == TypeId::of::<f64>() {
        let src = unsafe { core::slice::from_raw_parts(src.as_ptr().cast::<f64>(), src.len()) };
        let dst = unsafe {
            core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<f64>>(), dst.len())
        };
        let result = match kernel {
            VectorKernel::Exp => kernels64::exp(src, dst),
            VectorKernel::Log => kernels64::log(src, dst),
            VectorKernel::Sin => kernels64::sin(src, dst),
            VectorKernel::Cos => kernels64::cos(src, dst),
            VectorKernel::Tanh => kernels64::tanh(src, dst),
            VectorKernel::Expm1 => kernels64::expm1(src, dst),
            VectorKernel::Log1p => kernels64::log1p(src, dst),
            VectorKernel::Erf => kernels64::erf(src, dst),
            VectorKernel::Erfc => kernels64::erfc(src, dst),
            VectorKernel::None => unreachable!("guarded above"),
        };
        result.is_ok()
    } else if TypeId::of::<T>() == TypeId::of::<f32>() {
        let src = unsafe { core::slice::from_raw_parts(src.as_ptr().cast::<f32>(), src.len()) };
        let dst = unsafe {
            core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<f32>>(), dst.len())
        };
        let result = match kernel {
            VectorKernel::Exp => kernels32::exp(src, dst),
            VectorKernel::Log => kernels32::log(src, dst),
            VectorKernel::Sin => kernels32::sin(src, dst),
            VectorKernel::Cos => kernels32::cos(src, dst),
            VectorKernel::Tanh => kernels32::tanh(src, dst),
            VectorKernel::Expm1 => kernels32::expm1(src, dst),
            VectorKernel::Log1p => kernels32::log1p(src, dst),
            VectorKernel::Erf => kernels32::erf(src, dst),
            VectorKernel::Erfc => kernels32::erfc(src, dst),
            VectorKernel::None => unreachable!("guarded above"),
        };
        result.is_ok()
    } else {
        false
    }
}

/// Whether [`apply`] has a vectorized `kernel` for `T`.
pub(crate) fn has_kernel<T: 'static>(kernel: VectorKernel) -> bool {
    kernel != VectorKernel::None && is_vector_scalar::<T>()
}

/// Whether the vectorized `xlogy` slice kernel is available for `T`.
pub(crate) fn has_xlogy<T: 'static>() -> bool {
    is_vector_scalar::<T>()
}

/// The scalar types every slice kernel of this module covers.
fn is_vector_scalar<T: 'static>() -> bool {
    #[cfg(feature = "simd-math")]
    {
        TypeId::of::<T>() == TypeId::of::<f64>() || TypeId::of::<T>() == TypeId::of::<f32>()
    }
    #[cfg(not(feature = "simd-math"))]
    {
        false
    }
}

/// Applies vectorized `xlogy(lhs, rhs)` into `dst`.
///
/// Returns `false` when there is no vectorized kernel for `T` or lengths differ, leaving `dst`
/// untouched. Without the `simd-math` feature there is never one, and the caller runs the scalar
/// fallback path.
#[cfg(not(feature = "simd-math"))]
pub(crate) fn apply_xlogy<T: 'static>(_lhs: &[T], _rhs: &[T], _dst: &mut [MaybeUninit<T>]) -> bool {
    false
}

/// Applies vectorized `xlogy(lhs, rhs)` into `dst`; the `simd-math` build of [`apply_xlogy`].
#[cfg(feature = "simd-math")]
pub(crate) fn apply_xlogy<T: 'static>(lhs: &[T], rhs: &[T], dst: &mut [MaybeUninit<T>]) -> bool {
    if lhs.is_empty() || lhs.len() != rhs.len() || lhs.len() != dst.len() {
        return false;
    }
    // SAFETY: `TypeId` is injective, so each comparison proves that `T` is that scalar; the
    // reinterpreted slices then have the element type and length the callee expects. `dst` is a
    // full-overwrite destination, so no element is read before it is written.
    if TypeId::of::<T>() == TypeId::of::<f64>() {
        let lhs = unsafe { core::slice::from_raw_parts(lhs.as_ptr().cast::<f64>(), lhs.len()) };
        let rhs = unsafe { core::slice::from_raw_parts(rhs.as_ptr().cast::<f64>(), rhs.len()) };
        let dst = unsafe {
            core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<f64>>(), dst.len())
        };
        kernels64::xlogy(lhs, rhs, dst).is_ok()
    } else if TypeId::of::<T>() == TypeId::of::<f32>() {
        let lhs = unsafe { core::slice::from_raw_parts(lhs.as_ptr().cast::<f32>(), lhs.len()) };
        let rhs = unsafe { core::slice::from_raw_parts(rhs.as_ptr().cast::<f32>(), rhs.len()) };
        let dst = unsafe {
            core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<f32>>(), dst.len())
        };
        kernels32::xlogy(lhs, rhs, dst).is_ok()
    } else {
        false
    }
}

#[cfg(all(test, feature = "simd-math"))]
mod tests;

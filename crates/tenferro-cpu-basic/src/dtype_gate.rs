//! Which dtype kernels this build contains.
//!
//! The `dtype-*` features of `tenferro-cpu` (forwarded to this crate) compile kernels in or out of
//! the dispatch tables. A table arm for a compiled-out dtype is absent, so the dispatch falls to
//! the helpers here, which report [`Error::Unsupported`] naming the missing feature. They never
//! cast to another dtype and never take a slower path.
//!
//! This module is the only place that names the features; the kernels themselves carry no `cfg`.

use tenferro_tensor::{DType, Error};

macro_rules! gate {
    ($($name:ident = $feature:literal),+ $(,)?) => {
        $(
            #[cfg(feature = $feature)]
            const $name: bool = true;
            #[cfg(not(feature = $feature))]
            const $name: bool = false;
        )+
    };
}

gate!(
    F64 = "dtype-f64",
    F32 = "dtype-f32",
    C64 = "dtype-c64",
    C32 = "dtype-c32",
    I32 = "dtype-i32",
    I64 = "dtype-i64",
    BOOL = "dtype-bool",
);

/// Whether this build contains the kernels of `dtype`.
///
/// A dtype outside the CPU set (`DType::External`) is reported as enabled: it is refused by the
/// dispatch for its own reason, not for a missing feature.
///
/// # Examples
///
/// ```rust
/// use tenferro_cpu_basic::{dtype_enabled, DType};
///
/// // The default build has every kernel.
/// assert!(dtype_enabled(DType::F64));
/// ```
pub fn dtype_enabled(dtype: DType) -> bool {
    match dtype {
        DType::F64 => F64,
        DType::F32 => F32,
        DType::C64 => C64,
        DType::C32 => C32,
        DType::I32 => I32,
        DType::I64 => I64,
        DType::Bool => BOOL,
        DType::External(_) => true,
    }
}

/// The Cargo feature that provides the kernels of `dtype`, if it has one.
///
/// # Examples
///
/// ```rust
/// use tenferro_cpu_basic::{dtype_feature, DType};
///
/// assert_eq!(dtype_feature(DType::C64), Some("dtype-c64"));
/// ```
pub fn dtype_feature(dtype: DType) -> Option<&'static str> {
    Some(match dtype {
        DType::F64 => "dtype-f64",
        DType::F32 => "dtype-f32",
        DType::C64 => "dtype-c64",
        DType::C32 => "dtype-c32",
        DType::I32 => "dtype-i32",
        DType::I64 => "dtype-i64",
        DType::Bool => "dtype-bool",
        DType::External(_) => return None,
    })
}

/// The error for dispatching `op` on a dtype whose kernels were compiled out.
///
/// # Examples
///
/// ```rust
/// use tenferro_cpu_basic::{dtype_disabled, DType, Error};
///
/// let err = dtype_disabled("add", DType::C32);
/// assert!(matches!(err, Error::Unsupported { op: "add", .. }));
/// assert!(err.to_string().contains("`dtype-c32` is not enabled"));
/// ```
pub fn dtype_disabled(op: &'static str, dtype: DType) -> Error {
    let feature = dtype_feature(dtype).unwrap_or("a dtype feature");
    Error::unsupported(
        op,
        format!(
            "{dtype:?} kernels are not compiled in: `{feature}` is not enabled on tenferro-cpu \
             (enable the feature; the operation never casts or falls back to another dtype)"
        ),
    )
}

/// The refusal for a dtype `op` has no kernel for: [`dtype_disabled`] when the kernels were compiled
/// out, otherwise the ordinary `Error::unsupported_dtype` carrying `message`.
///
/// # Examples
///
/// ```rust
/// use tenferro_cpu_basic::{unsupported_dtype_or_disabled, DType, Error};
///
/// let err = unsupported_dtype_or_disabled("add", DType::Bool, "Bool has no add");
/// assert!(matches!(err, Error::UnsupportedDType { op: "add", .. }));
/// ```
pub fn unsupported_dtype_or_disabled(
    op: &'static str,
    dtype: DType,
    message: impl Into<String>,
) -> Error {
    if dtype_enabled(dtype) {
        Error::unsupported_dtype(op, dtype, message)
    } else {
        dtype_disabled(op, dtype)
    }
}

/// `Ok` when `dtype` is compiled in, otherwise [`dtype_disabled`].
///
/// # Errors
///
/// Returns the [`dtype_disabled`] error (`Error::Unsupported`) when the `dtype-*` feature for
/// `dtype` is not enabled.
///
/// # Examples
///
/// ```rust
/// use tenferro_cpu_basic::{check_dtype_enabled, DType};
///
/// assert!(check_dtype_enabled("add", DType::F64).is_ok());
/// ```
pub fn check_dtype_enabled(op: &'static str, dtype: DType) -> Result<(), Error> {
    if dtype_enabled(dtype) {
        Ok(())
    } else {
        Err(dtype_disabled(op, dtype))
    }
}

/// The error for a dtype pair no arm of `op` accepted: a missing feature when one operand's kernels
/// are compiled out, otherwise the ordinary dtype mismatch.
///
/// # Examples
///
/// ```rust
/// use tenferro_cpu_basic::{dtype_mismatch_or_disabled, DType, Error};
///
/// let err = dtype_mismatch_or_disabled("add", DType::F64, DType::F32);
/// assert!(!matches!(err, Error::Unsupported { .. }));
/// ```
pub fn dtype_mismatch_or_disabled(op: &'static str, lhs: DType, rhs: DType) -> Error {
    if !dtype_enabled(lhs) {
        dtype_disabled(op, lhs)
    } else if !dtype_enabled(rhs) {
        dtype_disabled(op, rhs)
    } else {
        Error::dtype_mismatch(op, lhs, rhs)
    }
}

#[cfg(test)]
mod tests;

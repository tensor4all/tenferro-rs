//! Complex-to-complex FFT on ROCm through rocFFT (tenferro-rs#2489 M5).
//!
//! # Route
//!
//! A column-major host slice is staged to the device, one in-place rocFFT plan is created and
//! executed over **all** axes, the stream is synchronised and the result is read back. rocFFT is
//! loaded at run time (`librocfft.so`, search list overridable with `TENFERRO_ROCFFT_PATH`), so no
//! ROCm library is linked at build time, and the HIP memory calls are the ones `rocm_contract`
//! already loads. Which vendor serves the call is decided at run time by [`select`] with
//! [`Request::Vendor`]`(`[`Vendor::Rocm`]`)`; an unavailable vendor is an error, never a reroute.
//! Shape validation precedes the machine query, so it fails the same way on every host.
//!
//! Column-major makes axis 0 the contiguous one, which is rocFFT's first (fastest) length, so
//! `shape` is passed as the rocFFT `lengths` unchanged.
//!
//! The entry is tensor-free (shape plus a host slice) because the ROCm tensor engine does not exist
//! yet (#2489 M1/M2); no tensor-level FFT entry dispatches to it.
//!
//! # Not supported
//!
//! Real transforms (R2C/C2R), batched transforms (`number_of_transforms` is 1), a transform over a
//! subset of axes, and plan reuse across calls (a plan is created and destroyed per call).
//! Normalisation follows [`Norm`](crate::rocm_fft::Norm) (`Backward`, `Forward`, `Ortho`) and is
//! applied on the host after readback.

use std::ffi::c_void;
use std::sync::OnceLock;

use libloading::Library;
use num_complex::{Complex32, Complex64};

use crate::gpu_provider::{select, Request, SystemProbe, Vendor};
use crate::rocm_contract::{
    hip, hip_status, DeviceBuf, RocmContractError, HIP_MEMCPY_D2H, HIP_MEMCPY_H2D,
};

/// Why a ROCm FFT did not run.
///
/// # Examples
///
/// ```
/// use num_complex::Complex32;
/// use tenferro_linalg::rocm_fft::{fft, Direction, Norm, RocmFftError};
///
/// // A length that disagrees with the shape fails the same way on every host.
/// let err = fft(&[4], &[Complex32::new(0.0, 0.0); 3], Direction::Forward, Norm::Backward).unwrap_err();
/// assert!(matches!(err, RocmFftError::Shape(_)));
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RocmFftError {
    /// The shape or data length is not a supported transform. Independent of the machine.
    #[error("shape mismatch: {0}")]
    Shape(String),
    /// The run-time vendor selection has no ROCm provider, or rocFFT/HIP did not load.
    #[error("no ROCm provider: {0}")]
    Unavailable(String),
    /// A HIP or rocFFT call failed.
    #[error("{call} failed: {detail}")]
    Runtime {
        /// The call.
        call: &'static str,
        /// Status or message.
        detail: String,
    },
}

impl From<RocmContractError> for RocmFftError {
    fn from(e: RocmContractError) -> Self {
        match e {
            RocmContractError::Unavailable(s) => Self::Unavailable(s),
            RocmContractError::Runtime { call, detail } => Self::Runtime { call, detail },
            other => Self::Shape(other.to_string()),
        }
    }
}

/// Transform direction (`e^{-i...}` forward, `e^{+i...}` inverse).
///
/// # Examples
///
/// ```
/// use tenferro_linalg::rocm_fft::Direction;
/// assert_ne!(Direction::Forward, Direction::Inverse);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// Forward transform.
    Forward,
    /// Inverse transform.
    Inverse,
}

/// FFT normalisation convention (backward `1/N`, forward `1/N`, or symmetric `1/sqrt(N)`).
///
/// # Examples
///
/// ```
/// use tenferro_linalg::rocm_fft::Norm;
/// assert_eq!(Norm::default(), Norm::Backward);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Norm {
    /// Scale the inverse by `1/N`.
    #[default]
    Backward,
    /// Scale the forward by `1/N`.
    Forward,
    /// Scale both by `1/sqrt(N)`.
    Ortho,
}

/// What served a call, for reports.
///
/// # Examples
///
/// ```
/// use tenferro_linalg::rocm_fft::FftReport;
/// let r = FftReport { route: "rocfft", rocfft_version: "1.0.36".into() };
/// assert_eq!(r.route, "rocfft");
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FftReport {
    /// Always `"rocfft"`.
    pub route: &'static str,
    /// The loaded rocFFT's version string.
    pub rocfft_version: String,
}

/// The transform result: column-major data of the input's shape.
///
/// # Examples
///
/// ```
/// use num_complex::Complex32;
/// use tenferro_linalg::rocm_fft::{FftReport, Transform};
/// let t = Transform { shape: vec![1], data: vec![Complex32::new(1.0, 0.0)],
///     report: FftReport { route: "rocfft", rocfft_version: String::new() } };
/// assert_eq!(t.data.len(), t.shape[0]);
/// ```
#[derive(Clone, Debug)]
pub struct Transform<T> {
    /// Output extents (equal to the input's).
    pub shape: Vec<usize>,
    /// Column-major output.
    pub data: Vec<T>,
    /// What produced it.
    pub report: FftReport,
}

mod sealed {
    pub trait Sealed {}
}

/// Complex element types rocFFT has a C2C transform for.
///
/// # Examples
///
/// ```
/// use num_complex::{Complex32, Complex64};
/// use tenferro_linalg::rocm_fft::RocmFftScalar;
/// fn takes<T: RocmFftScalar>() {}
/// takes::<Complex32>();
/// takes::<Complex64>();
/// ```
pub trait RocmFftScalar: sealed::Sealed + Copy + 'static {
    #[doc(hidden)]
    const PRECISION: i32;
    #[doc(hidden)]
    fn scale(self, s: f64) -> Self;
}
impl sealed::Sealed for Complex32 {}
impl sealed::Sealed for Complex64 {}
impl RocmFftScalar for Complex32 {
    const PRECISION: i32 = 0; // rocfft_precision_single
    fn scale(self, s: f64) -> Self {
        self * (s as f32)
    }
}
impl RocmFftScalar for Complex64 {
    const PRECISION: i32 = 1; // rocfft_precision_double
    fn scale(self, s: f64) -> Self {
        self * s
    }
}

// ---- rocFFT, loaded at run time ----------------------------------------------------------------

type Status = i32;
type Plan = *mut c_void;
type Info = *mut c_void;
type SetupFn = unsafe extern "C" fn() -> Status;
type VersionFn = unsafe extern "C" fn(*mut u8, usize) -> Status;
type PlanCreateFn = unsafe extern "C" fn(
    *mut Plan,
    i32,
    i32,
    i32,
    usize,
    *const usize,
    usize,
    *const c_void,
) -> Status;
type PlanDestroyFn = unsafe extern "C" fn(Plan) -> Status;
type InfoCreateFn = unsafe extern "C" fn(*mut Info) -> Status;
type InfoDestroyFn = unsafe extern "C" fn(Info) -> Status;
type ExecuteFn = unsafe extern "C" fn(Plan, *mut *mut c_void, *mut *mut c_void, Info) -> Status;

const PLACEMENT_INPLACE: i32 = 0;
const TRANSFORM_COMPLEX_FORWARD: i32 = 0;
const TRANSFORM_COMPLEX_INVERSE: i32 = 1;

struct Rocfft {
    _lib: Library,
    plan_create: PlanCreateFn,
    plan_destroy: PlanDestroyFn,
    info_create: InfoCreateFn,
    info_destroy: InfoDestroyFn,
    execute: ExecuteFn,
    version: String,
}

fn rocfft() -> Result<&'static Rocfft, RocmFftError> {
    static LIB: OnceLock<Result<Rocfft, String>> = OnceLock::new();
    LIB.get_or_init(|| {
        let paths: Vec<String> = match std::env::var("TENFERRO_ROCFFT_PATH") {
            Ok(v) => v
                .split(':')
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
            Err(_) => ["librocfft.so.0", "librocfft.so"]
                .map(String::from)
                .to_vec(),
        };
        let mut errors = Vec::new();
        for p in &paths {
            // SAFETY: opens the rocFFT library named by the search list (RTLD_LOCAL on Unix).
            let lib = match unsafe { Library::new(p) } {
                Ok(l) => l,
                Err(e) => {
                    errors.push(format!("{p}: {e}"));
                    continue;
                }
            };
            // SAFETY: each type is that symbol's rocFFT signature (rocfft.h).
            let loaded = unsafe {
                (
                    lib.get::<SetupFn>(b"rocfft_setup\0").map(|s| *s),
                    lib.get::<VersionFn>(b"rocfft_get_version_string\0")
                        .map(|s| *s),
                    lib.get::<PlanCreateFn>(b"rocfft_plan_create\0").map(|s| *s),
                    lib.get::<PlanDestroyFn>(b"rocfft_plan_destroy\0")
                        .map(|s| *s),
                    lib.get::<InfoCreateFn>(b"rocfft_execution_info_create\0")
                        .map(|s| *s),
                    lib.get::<InfoDestroyFn>(b"rocfft_execution_info_destroy\0")
                        .map(|s| *s),
                    lib.get::<ExecuteFn>(b"rocfft_execute\0").map(|s| *s),
                )
            };
            let (
                Ok(setup),
                Ok(ver),
                Ok(plan_create),
                Ok(plan_destroy),
                Ok(info_create),
                Ok(info_destroy),
                Ok(execute),
            ) = loaded
            else {
                return Err(format!("{p}: a rocFFT symbol is missing"));
            };
            // SAFETY: setup takes no arguments; it is idempotent and never paired with cleanup
            // here, because the library lives for the process (a `OnceLock` static).
            let st = unsafe { setup() };
            if st != 0 {
                return Err(format!("{p}: rocfft_setup returned {st}"));
            }
            let mut buf = [0u8; 64];
            // SAFETY: `buf` is 64 writable bytes.
            unsafe { ver(buf.as_mut_ptr(), buf.len()) };
            let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            return Ok(Rocfft {
                _lib: lib,
                plan_create,
                plan_destroy,
                info_create,
                info_destroy,
                execute,
                version: String::from_utf8_lossy(&buf[..n]).into_owned(),
            });
        }
        Err(errors.join("; "))
    })
    .as_ref()
    .map_err(|e| RocmFftError::Unavailable(format!("rocFFT: {e}")))
}

fn rocfft_status(call: &'static str, status: Status) -> Result<(), RocmFftError> {
    if status == 0 {
        Ok(())
    } else {
        Err(RocmFftError::Runtime {
            call,
            detail: format!("rocfft_status {status}"),
        })
    }
}

/// Transform `data` (column-major, extents `shape`) over every axis on the AMD GPU.
///
/// # Errors
///
/// [`RocmFftError::Shape`] for an empty shape, a zero extent or a length that disagrees with
/// `shape` (checked before the machine is asked); [`RocmFftError::Unavailable`] when the run-time
/// selection finds no ROCm provider or rocFFT/HIP does not load; [`RocmFftError::Runtime`] when a
/// HIP or rocFFT call fails.
///
/// # Examples
///
/// ```
/// use num_complex::Complex32;
/// use tenferro_linalg::rocm_fft::{fft, Direction, Norm};
///
/// // Validation precedes the machine query, so this runs on a host without ROCm.
/// assert!(fft::<Complex32>(&[0], &[], Direction::Forward, Norm::Backward).is_err());
/// ```
pub fn fft<T: RocmFftScalar>(
    shape: &[usize],
    data: &[T],
    direction: Direction,
    norm: Norm,
) -> Result<Transform<T>, RocmFftError> {
    if shape.is_empty() || shape.contains(&0) {
        return Err(RocmFftError::Shape(format!(
            "shape {shape:?} must be non-empty with no zero extent"
        )));
    }
    let count = shape
        .iter()
        .try_fold(1usize, |a, &n| a.checked_mul(n))
        .ok_or_else(|| RocmFftError::Shape(format!("shape {shape:?} overflows usize")))?;
    if data.len() != count {
        return Err(RocmFftError::Shape(format!(
            "shape {shape:?} needs {count} elements, got {}",
            data.len()
        )));
    }
    let selection = select(&SystemProbe, Request::Vendor(Vendor::Rocm));
    if selection.chosen != Some(Vendor::Rocm) {
        return Err(RocmFftError::Unavailable(selection.to_string()));
    }
    let lib = rocfft()?;
    let hip = hip()?;
    let bytes = count * std::mem::size_of::<T>();
    let dev = DeviceBuf::new(hip, bytes)?;
    // SAFETY: `dev` holds `bytes` device bytes and `data` is `bytes` host bytes.
    hip_status("hipMemcpy", unsafe {
        (hip.memcpy)(dev.ptr, data.as_ptr().cast(), bytes, HIP_MEMCPY_H2D)
    })?;

    let kind = match direction {
        Direction::Forward => TRANSFORM_COMPLEX_FORWARD,
        Direction::Inverse => TRANSFORM_COMPLEX_INVERSE,
    };
    let mut plan: Plan = std::ptr::null_mut();
    // SAFETY: `shape` is a valid `lengths` array of `shape.len()` entries; no description.
    rocfft_status("rocfft_plan_create", unsafe {
        (lib.plan_create)(
            &mut plan,
            PLACEMENT_INPLACE,
            kind,
            T::PRECISION,
            shape.len(),
            shape.as_ptr(),
            1,
            std::ptr::null(),
        )
    })?;
    let run = || -> Result<(), RocmFftError> {
        let mut info: Info = std::ptr::null_mut();
        // SAFETY: valid out pointer.
        rocfft_status("rocfft_execution_info_create", unsafe {
            (lib.info_create)(&mut info)
        })?;
        let mut buf = dev.ptr;
        // SAFETY: in-place: one input buffer of the planned size, no output buffer; rocFFT
        // allocates its own work buffer because none is set on `info`.
        let exec = rocfft_status("rocfft_execute", unsafe {
            (lib.execute)(plan, &mut buf, std::ptr::null_mut(), info)
        });
        // SAFETY: `info` was created above and is destroyed once.
        unsafe { (lib.info_destroy)(info) };
        exec?;
        // SAFETY: no arguments.
        hip_status("hipDeviceSynchronize", unsafe { (hip.sync)() })?;
        Ok(())
    };
    let ran = run();
    // SAFETY: `plan` was created above and is destroyed once, after the synchronise.
    unsafe { (lib.plan_destroy)(plan) };
    ran?;

    let mut out = data.to_vec();
    // SAFETY: `out` is `bytes` writable host bytes; `dev` holds the result.
    hip_status("hipMemcpy", unsafe {
        (hip.memcpy)(out.as_mut_ptr().cast(), dev.ptr, bytes, HIP_MEMCPY_D2H)
    })?;
    let n = count as f64;
    let scale = match (norm, direction) {
        (Norm::Backward, Direction::Inverse) | (Norm::Forward, Direction::Forward) => 1.0 / n,
        (Norm::Ortho, _) => 1.0 / n.sqrt(),
        _ => 1.0,
    };
    if scale != 1.0 {
        for v in &mut out {
            *v = v.scale(scale);
        }
    }
    Ok(Transform {
        shape: shape.to_vec(),
        data: out,
        report: FftReport {
            route: "rocfft",
            rocfft_version: lib.version.clone(),
        },
    })
}

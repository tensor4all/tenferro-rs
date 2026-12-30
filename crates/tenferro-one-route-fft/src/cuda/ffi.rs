//! cuFFT, loaded at run time.
//!
//! Taken from `tenferro-fft` (tensor4all/tenferro-sci-rs `87032c7`,
//! `crates/tenferro-fft/src/cuda/ffi.rs`, MIT OR Apache-2.0) and reduced to
//! complex transforms. The signatures follow `cufft.h`.

use std::{
    ffi::{c_void, OsStr, OsString},
    sync::OnceLock,
};

use libloading::Library;
use tenferro_core::op::Error;

/// Newest first, as for the other vendor libraries.
const SONAMES: [&str; 4] = [
    "libcufft.so.12",
    "libcufft.so.11",
    "libcufft.so.10",
    "libcufft.so",
];

pub(super) type Handle = i32;
type Status = i32;

pub(super) const FORWARD: i32 = -1;
pub(super) const INVERSE: i32 = 1;
pub(super) const C2C: i32 = 0x29;
pub(super) const Z2Z: i32 = 0x69;

/// `cufftMakePlanMany64` and `cufftGetSizeMany64`.
pub(super) type PlanMany = unsafe extern "C" fn(
    plan: Handle,
    rank: i32,
    n: *mut i64,
    inembed: *mut i64,
    istride: i64,
    idist: i64,
    onembed: *mut i64,
    ostride: i64,
    odist: i64,
    kind: i32,
    batch: i64,
    work_size: *mut usize,
) -> Status;

/// `cufftExecC2C` and `cufftExecZ2Z`.
pub(super) type Exec =
    unsafe extern "C" fn(plan: Handle, *mut c_void, *mut c_void, direction: i32) -> Status;

/// The functions of cuFFT that this crate calls.
pub(super) struct Cufft {
    pub(super) get_version: unsafe extern "C" fn(*mut i32) -> Status,
    pub(super) create: unsafe extern "C" fn(*mut Handle) -> Status,
    pub(super) set_auto_allocation: unsafe extern "C" fn(Handle, i32) -> Status,
    pub(super) get_size_many: PlanMany,
    pub(super) make_plan_many: PlanMany,
    pub(super) set_work_area: unsafe extern "C" fn(Handle, *mut c_void) -> Status,
    pub(super) set_stream: unsafe extern "C" fn(Handle, *mut c_void) -> Status,
    pub(super) exec_c2c: Exec,
    pub(super) exec_z2z: Exec,
    pub(super) destroy: unsafe extern "C" fn(Handle) -> Status,
    /// Keeps the functions loaded; `None` for the table of a test.
    pub(super) _library: Option<Library>,
}

impl Cufft {
    /// The cuFFT of this process. It is loaded on first success and never
    /// unloaded, so every plan may outlive its engine.
    ///
    /// `TENFERRO_CUFFT_PATH` names libraries to try first.
    pub(super) fn load() -> Result<&'static Self, Error> {
        static LOADED: OnceLock<Cufft> = OnceLock::new();
        if let Some(cufft) = LOADED.get() {
            return Ok(cufft);
        }
        let first = std::env::var_os("TENFERRO_CUFFT_PATH");
        let cufft = Self::open(&candidates(first.as_deref()))?;
        Ok(LOADED.get_or_init(|| cufft))
    }

    fn open(paths: &[OsString]) -> Result<Self, Error> {
        let mut attempts = Vec::new();
        for path in paths {
            // SAFETY: cuFFT has no unsound initialiser, and the library stays
            // loaded as long as the functions taken from it.
            match unsafe { Library::new(path) } {
                Ok(library) => return Self::resolve(library),
                Err(error) => attempts.push(error.to_string()),
            }
        }
        let attempts = attempts.join("; ");
        Err(Error::Device(format!("cuFFT cannot be loaded: {attempts}")))
    }

    fn resolve(library: Library) -> Result<Self, Error> {
        // SAFETY: each field has the type that `cufft.h` declares for the
        // function of this name.
        let table = unsafe {
            Self {
                get_version: symbol(&library, "cufftGetVersion")?,
                create: symbol(&library, "cufftCreate")?,
                set_auto_allocation: symbol(&library, "cufftSetAutoAllocation")?,
                get_size_many: symbol(&library, "cufftGetSizeMany64")?,
                make_plan_many: symbol(&library, "cufftMakePlanMany64")?,
                set_work_area: symbol(&library, "cufftSetWorkArea")?,
                set_stream: symbol(&library, "cufftSetStream")?,
                exec_c2c: symbol(&library, "cufftExecC2C")?,
                exec_z2z: symbol(&library, "cufftExecZ2Z")?,
                destroy: symbol(&library, "cufftDestroy")?,
                _library: Some(library),
            }
        };
        #[cfg(feature = "test-hooks")]
        let table = faults::install(table);
        Ok(table)
    }
}

/// # Safety
/// `T` is the type of the function `name`, and is not used after `library`.
unsafe fn symbol<T: Copy>(library: &Library, name: &str) -> Result<T, Error> {
    // SAFETY: forwarded to the caller.
    match unsafe { library.get::<T>(name.as_bytes()) } {
        Ok(function) => Ok(*function),
        Err(error) => Err(Error::Device(format!("cuFFT has no {name}: {error}"))),
    }
}

/// The libraries to try, in order.
fn candidates(first: Option<&OsStr>) -> Vec<OsString> {
    first
        .into_iter()
        .flat_map(std::env::split_paths)
        .filter(|path| !path.as_os_str().is_empty())
        .map(|path| path.into_os_string())
        .chain(SONAMES.map(OsString::from))
        .collect()
}

/// The result of the cuFFT call `function`.
pub(super) fn check(function: &str, status: Status) -> Result<(), Error> {
    let name = match status {
        0 => return Ok(()),
        1 => "INVALID_PLAN",
        2 => "ALLOC_FAILED",
        3 => "INVALID_TYPE",
        4 => "INVALID_VALUE",
        5 => "INTERNAL_ERROR",
        6 => "EXEC_FAILED",
        7 => "SETUP_FAILED",
        8 => "INVALID_SIZE",
        11 => "INVALID_DEVICE",
        13 => "NO_WORKSPACE",
        14 => "NOT_IMPLEMENTED",
        16 => "NOT_SUPPORTED",
        _ => "see `cufftResult`",
    };
    Err(Error::Device(format!(
        "{function} failed with status {status} ({name})"
    )))
}

/// Launches that fail on demand, in the table of cuFFT (feature `test-hooks`).
#[cfg(feature = "test-hooks")]
pub(super) mod faults {
    use std::cell::Cell;

    use super::{c_void, Cufft, Exec, Handle, OnceLock, Status};

    const INTERNAL_ERROR: Status = 5;
    const EXEC_FAILED: Status = 6;

    /// The launches of cuFFT itself, for C2C and Z2Z.
    static VENDOR: OnceLock<[Exec; 2]> = OnceLock::new();

    thread_local! {
        /// Launches up to the one that fails, or zero.
        static LEFT: Cell<u32> = const { Cell::new(0) };
        /// As above, for the one that panics.
        static LEFT_TO_PANIC: Cell<u32> = const { Cell::new(0) };
    }

    /// Lets the `nth` launch of this thread fail, counted from one.
    pub(in crate::cuda) fn arm(nth: u32) {
        LEFT.set(nth);
    }

    pub(in crate::cuda) fn arm_panic(nth: u32) {
        LEFT_TO_PANIC.set(nth);
    }

    /// Runs before every launch, in Rust: a function of C cannot unwind.
    pub(in crate::cuda) fn before_launch() {
        let left = LEFT_TO_PANIC.get();
        LEFT_TO_PANIC.set(left.saturating_sub(1));
        if left == 1 {
            std::panic::panic_any("injected before a launch");
        }
    }

    pub(super) fn install(cufft: Cufft) -> Cufft {
        VENDOR.get_or_init(|| [cufft.exec_c2c, cufft.exec_z2z]);
        Cufft {
            exec_c2c: exec::<0>,
            exec_z2z: exec::<1>,
            ..cufft
        }
    }

    /// # Safety
    /// As for the launch of cuFFT that it stands for.
    pub(super) unsafe extern "C" fn exec<const KIND: usize>(
        plan: Handle,
        from: *mut c_void,
        to: *mut c_void,
        direction: i32,
    ) -> Status {
        let left = LEFT.get();
        LEFT.set(left.saturating_sub(1));
        if left == 1 {
            return EXEC_FAILED;
        }
        match VENDOR.get() {
            // SAFETY: forwarded to the caller.
            Some(vendor) => unsafe { vendor[KIND](plan, from, to, direction) },
            None => INTERNAL_ERROR,
        }
    }
}

#[cfg(test)]
mod tests;

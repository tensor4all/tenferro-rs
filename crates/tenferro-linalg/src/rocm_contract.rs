//! Binary contraction on ROCm through rocBLAS GEMM (tenferro-rs#2489 M4).
//!
//! # Route
//!
//! hipTensor is **not** used. It is installed with ROCm 7.2.1 (library and headers), but on gfx1150
//! the process exits at library load with `Cannot proceed: unsupported host device detected`, so it
//! cannot even be probed in-process. Nothing here loads `libhiptensor`. The route is the GEMM
//! fallback: a two-operand contraction spec is lowered to `[batch, free, contracted]` matrices, one
//! rocBLAS GEMM runs per batch entry, and the result is permuted to the requested output order.
//! This keeps one code path for `dot_general` and its correctness; it gives up contraction-tree
//! plans (only pairwise specs), fused transfers (operands are staged through the host and permuted
//! there) and strided-batched GEMM (the batch is a loop).
//!
//! The entry is tensor-free (shapes and column-major host slices) because the ROCm tensor engine
//! does not exist yet (#2489 M1/M2). It goes through the same seam as the M3 vendor selection:
//! [`select`] with [`Request::Vendor`]`(`[`Vendor::Rocm`]`)` decides at run time whether the call can
//! run, and an unavailable vendor is an error, never a reroute.
//!
//! Spec validation happens before the machine is asked, so malformed or unsupported specs fail the
//! same way on every host.
//!
//! # Not supported
//!
//! Single-operand terms (traces, partial sums over a label that appears in one operand only),
//! repeated labels within one operand, implicit output (`"ij,jk"`), and more than two operands.
//! They stay with the CPU route.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::OnceLock;

use libloading::Library;
use num_complex::{Complex32, Complex64};
use tlinalg_gpu::vendor::rocm::rocblas::{RocblasHandle, RocblasOperation};

use crate::gpu_provider::{select, Request, SystemProbe, Vendor};

/// Why a ROCm contraction did not run.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RocmContractError {
    /// The spec is not a supported binary contraction. Independent of the machine.
    #[error("unsupported contraction spec {spec:?}: {reason}")]
    Spec {
        /// The spec as given.
        spec: String,
        /// What is wrong.
        reason: String,
    },
    /// An operand's shape or data length disagrees with the spec.
    #[error("shape mismatch: {0}")]
    Shape(String),
    /// The run-time vendor selection has no ROCm provider on this machine.
    #[error("no ROCm provider: {0}")]
    Unavailable(String),
    /// A HIP or rocBLAS call failed.
    #[error("{call} failed: {detail}")]
    Runtime {
        /// The call.
        call: &'static str,
        /// Status or message.
        detail: String,
    },
}

/// What route served a call, for reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteReport {
    /// Always `"rocblas-gemm"`: see the module docs for why not hipTensor.
    pub route: &'static str,
    /// Rows of each GEMM (product of the free extents of the first operand).
    pub m: usize,
    /// Columns of each GEMM (product of the free extents of the second operand).
    pub n: usize,
    /// Contracted extent (product over contracted labels).
    pub k: usize,
    /// Number of GEMM calls (product over batch labels).
    pub batch: usize,
}

/// The contraction result: column-major data in the output label order.
#[derive(Clone, Debug)]
pub struct Contraction<T> {
    /// Output extents, in the spec's output order.
    pub shape: Vec<usize>,
    /// Column-major output.
    pub data: Vec<T>,
    /// The route that produced it.
    pub report: RouteReport,
}

mod sealed {
    pub trait Sealed {}
}

/// Element types rocBLAS has a GEMM for.
pub trait RocmScalar: sealed::Sealed + Copy + Default + 'static {
    #[doc(hidden)]
    fn one() -> Self;
    #[doc(hidden)]
    fn zero() -> Self;
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm(
        h: &RocblasHandle,
        m: i32,
        n: i32,
        k: i32,
        a: *const Self,
        lda: i32,
        b: *const Self,
        ldb: i32,
        c: *mut Self,
        ldc: i32,
    ) -> tlinalg_gpu::Result<()>;
}

macro_rules! scalar {
    ($t:ty, $method:ident, $one:expr, $zero:expr) => {
        impl sealed::Sealed for $t {}
        impl RocmScalar for $t {
            fn one() -> Self {
                $one
            }
            fn zero() -> Self {
                $zero
            }
            unsafe fn gemm(
                h: &RocblasHandle,
                m: i32,
                n: i32,
                k: i32,
                a: *const Self,
                lda: i32,
                b: *const Self,
                ldb: i32,
                c: *mut Self,
                ldc: i32,
            ) -> tlinalg_gpu::Result<()> {
                // SAFETY: forwarded; the caller owns device buffers of the stated extents.
                unsafe {
                    h.$method(
                        "rocm_contract",
                        RocblasOperation::N,
                        RocblasOperation::N,
                        m,
                        n,
                        k,
                        $one,
                        a,
                        lda,
                        b,
                        ldb,
                        $zero,
                        c,
                        ldc,
                    )
                }
            }
        }
    };
}
scalar!(f32, sgemm, 1.0, 0.0);
scalar!(f64, dgemm, 1.0, 0.0);
scalar!(
    Complex32,
    cgemm,
    Complex32::new(1.0, 0.0),
    Complex32::new(0.0, 0.0)
);
scalar!(
    Complex64,
    zgemm,
    Complex64::new(1.0, 0.0),
    Complex64::new(0.0, 0.0)
);

// ---- the HIP memory calls (tlinalg-gpu's HIP binding is device-count only) -------------------

pub(crate) type MallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
pub(crate) type FreeFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub(crate) type MemcpyFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
pub(crate) type SyncFn = unsafe extern "C" fn() -> i32;
pub(crate) const HIP_MEMCPY_H2D: i32 = 1;
pub(crate) const HIP_MEMCPY_D2H: i32 = 2;

pub(crate) struct Hip {
    _lib: Library,
    pub(crate) malloc: MallocFn,
    pub(crate) free: FreeFn,
    pub(crate) memcpy: MemcpyFn,
    pub(crate) sync: SyncFn,
}

pub(crate) fn hip() -> Result<&'static Hip, RocmContractError> {
    static HIP: OnceLock<Result<Hip, String>> = OnceLock::new();
    HIP.get_or_init(|| {
        let paths: Vec<String> = match std::env::var("TENFERRO_HIP_PATH") {
            Ok(v) => v
                .split(':')
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
            Err(_) => ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"]
                .map(String::from)
                .to_vec(),
        };
        let mut errors = Vec::new();
        for p in &paths {
            // SAFETY: opens the HIP runtime named by the search list (RTLD_LOCAL on Unix).
            match unsafe { Library::new(p) } {
                Ok(lib) => {
                    // SAFETY: each type is that symbol's HIP signature.
                    let sym = unsafe {
                        (
                            lib.get::<MallocFn>(b"hipMalloc\0").map(|s| *s),
                            lib.get::<FreeFn>(b"hipFree\0").map(|s| *s),
                            lib.get::<MemcpyFn>(b"hipMemcpy\0").map(|s| *s),
                            lib.get::<SyncFn>(b"hipDeviceSynchronize\0").map(|s| *s),
                        )
                    };
                    return match sym {
                        (Ok(malloc), Ok(free), Ok(memcpy), Ok(sync)) => Ok(Hip {
                            _lib: lib,
                            malloc,
                            free,
                            memcpy,
                            sync,
                        }),
                        _ => Err(format!("{p}: a HIP memory symbol is missing")),
                    };
                }
                Err(e) => errors.push(format!("{p}: {e}")),
            }
        }
        Err(errors.join("; "))
    })
    .as_ref()
    .map_err(|e| RocmContractError::Unavailable(format!("HIP runtime: {e}")))
}

pub(crate) fn hip_status(call: &'static str, status: i32) -> Result<(), RocmContractError> {
    if status == 0 {
        Ok(())
    } else {
        Err(RocmContractError::Runtime {
            call,
            detail: format!("hipError {status}"),
        })
    }
}

/// A device allocation freed on drop.
pub(crate) struct DeviceBuf {
    pub(crate) hip: &'static Hip,
    pub(crate) ptr: *mut c_void,
}

impl DeviceBuf {
    pub(crate) fn new(hip: &'static Hip, bytes: usize) -> Result<Self, RocmContractError> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid out pointer; sizes of zero never reach here.
        hip_status("hipMalloc", unsafe { (hip.malloc)(&mut ptr, bytes.max(1)) })?;
        Ok(Self { hip, ptr })
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from hipMalloc and is freed once.
        unsafe { (self.hip.free)(self.ptr) };
    }
}

// ---- spec lowering (pure host code) ------------------------------------------------------------

struct Lowering {
    /// Label order of A as `[free_a, contracted, batch]`.
    a_order: Vec<u8>,
    /// Label order of B as `[contracted, free_b, batch]`.
    b_order: Vec<u8>,
    /// Label order of the GEMM result `[free_a, free_b, batch]`.
    c_order: Vec<u8>,
    out: Vec<u8>,
    a_labels: Vec<u8>,
    b_labels: Vec<u8>,
    dims: HashMap<u8, usize>,
    m: usize,
    n: usize,
    k: usize,
    batch: usize,
}

fn checked_product(
    factors: impl IntoIterator<Item = usize>,
    what: &str,
) -> Result<usize, RocmContractError> {
    factors
        .into_iter()
        .try_fold(1usize, |acc, f| acc.checked_mul(f))
        .ok_or_else(|| RocmContractError::Shape(format!("{what} overflows usize")))
}

fn spec_err(spec: &str, reason: impl Into<String>) -> RocmContractError {
    RocmContractError::Spec {
        spec: spec.to_owned(),
        reason: reason.into(),
    }
}

fn lower(spec: &str, a_shape: &[usize], b_shape: &[usize]) -> Result<Lowering, RocmContractError> {
    let (lhs, rhs) = spec
        .split_once("->")
        .ok_or_else(|| spec_err(spec, "an explicit `->` output is required"))?;
    let terms: Vec<&str> = lhs.split(',').collect();
    if terms.len() != 2 {
        return Err(spec_err(spec, "exactly two operands are supported"));
    }
    let parse = |t: &str| -> Result<Vec<u8>, RocmContractError> {
        let v = t.as_bytes().to_vec();
        if !v.iter().all(u8::is_ascii_alphabetic) {
            return Err(spec_err(spec, "labels must be ASCII letters"));
        }
        let mut seen = v.clone();
        seen.sort_unstable();
        seen.dedup();
        if seen.len() != v.len() {
            return Err(spec_err(
                spec,
                "a repeated label within one term (diagonal) is not supported",
            ));
        }
        Ok(v)
    };
    let (a_labels, b_labels, out) = (parse(terms[0])?, parse(terms[1])?, parse(rhs)?);
    if a_labels.len() != a_shape.len() || b_labels.len() != b_shape.len() {
        return Err(RocmContractError::Shape(format!(
            "spec {spec:?} has {} and {} labels, operands have rank {} and {}",
            a_labels.len(),
            b_labels.len(),
            a_shape.len(),
            b_shape.len()
        )));
    }
    let mut dims: HashMap<u8, usize> = HashMap::new();
    for (labels, shape) in [(&a_labels, a_shape), (&b_labels, b_shape)] {
        for (&l, &d) in labels.iter().zip(shape) {
            if *dims.entry(l).or_insert(d) != d {
                return Err(RocmContractError::Shape(format!(
                    "label {:?} has extents {} and {d}",
                    l as char, dims[&l]
                )));
            }
        }
    }
    let in_a = |l: &u8| a_labels.contains(l);
    let in_b = |l: &u8| b_labels.contains(l);
    for l in &out {
        if !in_a(l) && !in_b(l) {
            return Err(spec_err(
                spec,
                format!("output label {:?} is in no input", *l as char),
            ));
        }
    }
    for l in a_labels.iter().chain(&b_labels) {
        if !out.contains(l) && !(in_a(l) && in_b(l)) {
            return Err(spec_err(
                spec,
                format!(
                    "label {:?} is summed within one operand; use the CPU route",
                    *l as char
                ),
            ));
        }
    }
    let batch_l: Vec<u8> = out.iter().copied().filter(|l| in_a(l) && in_b(l)).collect();
    let free_a: Vec<u8> = a_labels.iter().copied().filter(|l| !in_b(l)).collect();
    let free_b: Vec<u8> = b_labels.iter().copied().filter(|l| !in_a(l)).collect();
    let contracted: Vec<u8> = a_labels
        .iter()
        .copied()
        .filter(|l| in_b(l) && !out.contains(l))
        .collect();
    let prod = |ls: &[u8], what: &str| checked_product(ls.iter().map(|l| dims[l]), what);
    let m = prod(&free_a, "m")?;
    let n = prod(&free_b, "n")?;
    let k = prod(&contracted, "k")?;
    let batch = prod(&batch_l, "batch")?;
    let cat = |parts: [&[u8]; 3]| parts.concat();
    Ok(Lowering {
        a_order: cat([&free_a, &contracted, &batch_l]),
        b_order: cat([&contracted, &free_b, &batch_l]),
        c_order: cat([&free_a, &free_b, &batch_l]),
        m,
        n,
        k,
        batch,
        out,
        a_labels,
        b_labels,
        dims,
    })
}

/// Reorder a column-major array from `src` label order to `dst` label order (a permutation of it).
fn permute<T: Copy>(
    data: &[T],
    src: &[u8],
    dst: &[u8],
    dims: &HashMap<u8, usize>,
) -> Result<Vec<T>, RocmContractError> {
    if src == dst {
        return Ok(data.to_vec());
    }
    let mut src_stride = HashMap::new();
    let mut s = 1usize;
    for l in src {
        src_stride.insert(*l, s);
        s = checked_product([s, dims[l]], "permute stride")?;
    }
    let mut steps = Vec::with_capacity(dst.len());
    for l in dst {
        let ext = dims[l];
        let st = src_stride[l];
        let reset = checked_product([st, ext], "permute stride")?;
        steps.push((ext, st, reset));
    }
    let mut out = Vec::with_capacity(data.len());
    let mut idx = vec![0usize; steps.len()];
    let mut off = 0usize;
    for _ in 0..data.len() {
        out.push(data[off]);
        for (d, &(ext, st, reset)) in steps.iter().enumerate() {
            idx[d] += 1;
            off += st;
            if idx[d] < ext {
                break;
            }
            off -= reset;
            idx[d] = 0;
        }
    }
    Ok(out)
}

fn to_i32(v: usize, what: &str) -> Result<i32, RocmContractError> {
    i32::try_from(v).map_err(|_| {
        RocmContractError::Shape(format!("{what} = {v} exceeds the rocBLAS i32 range"))
    })
}

/// Contract two column-major host operands with an explicit-output contraction `spec` on the AMD GPU.
///
/// Validation order: spec, shapes, then the run-time vendor selection (so a bad spec reports the
/// same on every host), then the device work: upload, one GEMM per batch entry, synchronize, download.
///
/// # Errors
///
/// [`RocmContractError::Spec`] / [`RocmContractError::Shape`] for input problems,
/// [`RocmContractError::Unavailable`] when the run-time selection has no ROCm provider (the build's
/// `rocm` feature does not imply a device), [`RocmContractError::Runtime`] when HIP or rocBLAS fails.
///
/// # Examples
///
/// ```no_run
/// use tenferro_linalg::rocm_contract::contract;
///
/// // ij,jk->ik with A = [[1,2],[3,4]], B = [[5,6],[7,8]] (column-major data).
/// let a = [1.0_f64, 3.0, 2.0, 4.0];
/// let b = [5.0_f64, 7.0, 6.0, 8.0];
/// let c = contract("ij,jk->ik", (&[2, 2], &a), (&[2, 2], &b))?;
/// assert_eq!(c.data, [19.0, 43.0, 22.0, 50.0]);
/// # Ok::<(), tenferro_linalg::rocm_contract::RocmContractError>(())
/// ```
pub fn contract<T: RocmScalar>(
    spec: &str,
    a: (&[usize], &[T]),
    b: (&[usize], &[T]),
) -> Result<Contraction<T>, RocmContractError> {
    let low = lower(spec, a.0, b.0)?;
    for (name, (shape, data)) in [("A", a), ("B", b)] {
        let len = checked_product(
            shape.iter().copied(),
            &format!("operand {name} shape {shape:?}"),
        )?;
        if data.len() != len {
            return Err(RocmContractError::Shape(format!(
                "operand {name} has {} elements, shape {shape:?} needs {len}",
                data.len()
            )));
        }
    }
    let c_len = checked_product(
        [low.m, low.n, low.batch],
        "output element count (m * n * batch)",
    )?;
    let sz = std::mem::size_of::<T>();
    let c_bytes = checked_product([c_len, sz], "output byte length")?;
    let selection = select(&SystemProbe, Request::Vendor(Vendor::Rocm));
    if selection.chosen != Some(Vendor::Rocm) {
        return Err(RocmContractError::Unavailable(selection.to_string()));
    }

    let out_shape: Vec<usize> = low.out.iter().map(|l| low.dims[l]).collect();
    let report = RouteReport {
        route: "rocblas-gemm",
        m: low.m,
        n: low.n,
        k: low.k,
        batch: low.batch,
    };
    if c_len == 0 || low.k == 0 {
        return Ok(Contraction {
            shape: out_shape,
            data: vec![T::zero(); c_len],
            report,
        });
    }

    let a_host = permute(a.1, &low.a_labels, &low.a_order, &low.dims)?;
    let b_host = permute(b.1, &low.b_labels, &low.b_order, &low.dims)?;
    let (m, n, k) = (
        to_i32(low.m, "m")?,
        to_i32(low.n, "n")?,
        to_i32(low.k, "k")?,
    );
    let a_bytes = checked_product([a_host.len(), sz], "operand A byte length")?;
    let b_bytes = checked_product([b_host.len(), sz], "operand B byte length")?;
    let a_stride = checked_product([low.m, low.k], "operand A batch stride (m * k)")?;
    let b_stride = checked_product([low.k, low.n], "operand B batch stride (k * n)")?;
    let c_stride = checked_product([low.m, low.n], "output batch stride (m * n)")?;

    let hip = hip()?;
    let handle =
        RocblasHandle::load().map_err(|e| RocmContractError::Unavailable(e.to_string()))?;
    let (da, db, dc) = (
        DeviceBuf::new(hip, a_bytes)?,
        DeviceBuf::new(hip, b_bytes)?,
        DeviceBuf::new(hip, c_bytes)?,
    );
    // SAFETY: host slices and device buffers have the stated byte lengths.
    unsafe {
        hip_status(
            "hipMemcpy(H2D, A)",
            (hip.memcpy)(da.ptr, a_host.as_ptr().cast(), a_bytes, HIP_MEMCPY_H2D),
        )?;
        hip_status(
            "hipMemcpy(H2D, B)",
            (hip.memcpy)(db.ptr, b_host.as_ptr().cast(), b_bytes, HIP_MEMCPY_H2D),
        )?;
    }
    for t in 0..low.batch {
        let a_off = checked_product([t, a_stride], "operand A batch offset")?;
        let b_off = checked_product([t, b_stride], "operand B batch offset")?;
        let c_off = checked_product([t, c_stride], "output batch offset")?;
        // SAFETY: each batch slice lies inside its buffer: A is m*k, B k*n, C m*n per entry.
        unsafe {
            let pa = da.ptr.cast::<T>().add(a_off).cast_const();
            let pb = db.ptr.cast::<T>().add(b_off).cast_const();
            let pc = dc.ptr.cast::<T>().add(c_off);
            T::gemm(&handle, m, n, k, pa, m, pb, k, pc, m).map_err(|e| {
                RocmContractError::Runtime {
                    call: "rocblas gemm",
                    detail: e.to_string(),
                }
            })?;
        }
    }
    let mut c_host = vec![T::zero(); c_len];
    // SAFETY: `c_host` has `c_bytes` bytes; the sync orders the GEMMs before the copy.
    unsafe {
        hip_status("hipDeviceSynchronize", (hip.sync)())?;
        hip_status(
            "hipMemcpy(D2H, C)",
            (hip.memcpy)(c_host.as_mut_ptr().cast(), dc.ptr, c_bytes, HIP_MEMCPY_D2H),
        )?;
    }
    let data = permute(&c_host, &low.c_order, &low.out, &low.dims)?;
    Ok(Contraction {
        shape: out_shape,
        data,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_errors_do_not_need_a_device() {
        let a = [1.0_f64; 4];
        for spec in [
            "ij,jk",
            "ij,jk,kl->il",
            "ii,jk->jk",
            "ij,jk->ikz",
            "i1,jk->ik",
            "ij,kl->i",
        ] {
            let e = contract(spec, (&[2, 2], &a), (&[2, 2], &a)).unwrap_err();
            assert!(matches!(e, RocmContractError::Spec { .. }), "{spec}: {e}");
        }
        let e = contract("ij,jk->ik", (&[2, 3], &a), (&[2, 2], &a)).unwrap_err();
        assert!(matches!(e, RocmContractError::Shape(_)), "{e}");
    }

    #[test]
    fn permute_matches_index_arithmetic() {
        // 2x3 column-major with labels "ab" to "ba".
        let dims = HashMap::from([(b'a', 2), (b'b', 3)]);
        let data: Vec<i32> = (0..6).collect(); // a + 2*b
        let out = permute(&data, b"ab", b"ba", &dims).unwrap();
        for a in 0..2 {
            for b in 0..3 {
                assert_eq!(out[b + 3 * a], (a + 2 * b) as i32);
            }
        }
    }
}

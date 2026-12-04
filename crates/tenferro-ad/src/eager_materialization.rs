//! Test-visible counters of eager value materializations.
//!
//! Copies are counted at their source, one site per copy helper, and always as
//! calls and bytes rather than as global allocations (tenferro-rs#2779
//! acceptance). A test takes the difference around the operation under test:
//!
//! ```
//! use tenferro_ad::{
//!     eager_materialization_counts as counts, EagerMaterializationCounts, EagerRuntime, Tensor,
//! };
//!
//! let ctx = EagerRuntime::new()?;
//! let data: Vec<f32> = (0..64 * 64).map(|i| i as f32).collect();
//! let before = counts();
//! let _x = ctx.variable_from(Tensor::from_vec_col_major(vec![64, 64], data)?)?;
//! assert_eq!(counts().since(before), EagerMaterializationCounts::zero());
//! # Ok::<(), tenferro_ad::Error>(())
//! ```

use tenferro_tensor::{DType, Engine, Tensor, TensorRead};

/// One site's calls and bytes.
pub(crate) type SiteCounts = (u64, u64);

/// Calls and bytes of eager value materializations, per copy helper, on the
/// current thread.
///
/// Take the difference around the operation under test. This is test and
/// benchmark instrumentation, not part of the stable API.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[doc(hidden)]
pub struct EagerMaterializationCounts {
    /// Copies made by asking an engine for a contiguous read, i.e.
    /// [`tenferro_tensor::TensorStructural::to_contiguous_read`].
    pub to_contiguous_read: SiteCounts,
    /// Copies made by [`crate::EagerTensor::duplicate_value_in_session`] with a
    /// host clone or an engine read.
    pub duplicate_value_in_session: SiteCounts,
    /// Copies made by the session-free host clone of an owned read, i.e.
    /// `cpu_host_owned_read`.
    pub cpu_host_owned_read: SiteCounts,
}

impl EagerMaterializationCounts {
    /// All three sites at zero, the expected difference on a path that copies
    /// nothing.
    pub fn zero() -> Self {
        Self::default()
    }

    /// `self` minus `before`: the copies one operation made on this thread.
    pub fn since(self, before: Self) -> Self {
        Self {
            to_contiguous_read: subtract(self.to_contiguous_read, before.to_contiguous_read),
            duplicate_value_in_session: subtract(
                self.duplicate_value_in_session,
                before.duplicate_value_in_session,
            ),
            cpu_host_owned_read: subtract(self.cpu_host_owned_read, before.cpu_host_owned_read),
        }
    }

    /// The sum over all sites.
    pub fn total(self) -> SiteCounts {
        let sites = [
            self.to_contiguous_read,
            self.duplicate_value_in_session,
            self.cpu_host_owned_read,
        ];
        sites
            .into_iter()
            .fold((0, 0), |(calls, bytes), (c, b)| (calls + c, bytes + b))
    }
}

fn subtract(after: SiteCounts, before: SiteCounts) -> SiteCounts {
    (after.0 - before.0, after.1 - before.1)
}

/// The site a counted copy is attributed to.
#[derive(Clone, Copy)]
pub(crate) enum Site {
    ToContiguousRead,
    DuplicateValueInSession,
    CpuHostOwnedRead,
}

thread_local! {
    static COUNTS: std::cell::Cell<[(u64, u64); 3]> =
        const { std::cell::Cell::new([(0, 0); 3]) };
}

const TO_CONTIGUOUS_READ: usize = 0;
const DUPLICATE_VALUE_IN_SESSION: usize = 1;
const CPU_HOST_OWNED_READ: usize = 2;

const fn element_bytes(dtype: DType) -> u64 {
    match dtype {
        DType::F32 | DType::I32 => 4,
        DType::F64 | DType::I64 | DType::C32 => 8,
        DType::C64 => 16,
        DType::Bool => 1,
        // A caller-owned payload has no fixed element width; count its calls
        // but no bytes.
        _ => 0,
    }
}

/// Count one materialization of `tensor` at `site`.
pub(crate) fn count_materialization(site: Site, tensor: &Tensor) {
    let index = match site {
        Site::ToContiguousRead => TO_CONTIGUOUS_READ,
        Site::DuplicateValueInSession => DUPLICATE_VALUE_IN_SESSION,
        Site::CpuHostOwnedRead => CPU_HOST_OWNED_READ,
    };
    let bytes = tensor.shape().iter().product::<usize>() as u64 * element_bytes(tensor.dtype());
    COUNTS.with(|cell| {
        let mut counts = cell.get();
        counts[index].0 += 1;
        counts[index].1 += bytes;
        cell.set(counts);
    });
}

/// Ask `engine` for a contiguous read, counting the copy at its source.
///
/// Every eager path that materializes a retained value goes through here, so the
/// counter sees the copies the issue names and nothing else (tenferro-rs#2779).
pub(crate) fn to_contiguous_read(
    engine: &mut dyn Engine,
    read: TensorRead<'_>,
) -> tenferro_tensor::Result<Tensor> {
    let tensor = engine.to_contiguous_read(read)?;
    count_materialization(Site::ToContiguousRead, &tensor);
    Ok(tensor)
}

/// Clone an owned host read, counting the copy at its source.
pub(crate) fn cpu_host_owned_read(tensor: Tensor) -> Tensor {
    count_materialization(Site::CpuHostOwnedRead, &tensor);
    tensor
}

/// Count one `duplicate_value_in_session` copy.
pub(crate) fn count_duplicate_value_in_session(tensor: &Tensor) {
    count_materialization(Site::DuplicateValueInSession, tensor);
}

/// Calls and bytes of each eager materialization site on this thread.
#[doc(hidden)]
#[must_use]
pub fn eager_materialization_counts() -> EagerMaterializationCounts {
    COUNTS.with(|cell| {
        let [to_contiguous_read, duplicate_value_in_session, cpu_host_owned_read] = cell.get();
        EagerMaterializationCounts {
            to_contiguous_read,
            duplicate_value_in_session,
            cpu_host_owned_read,
        }
    })
}

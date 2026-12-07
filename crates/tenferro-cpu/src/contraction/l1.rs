//! Per-engine, lock-free L1 plan slots for compact rank-2 `f64`/`c64` contractions.
//!
//! The eager `dot_general_read_into` call pays an envelope around a ~25 ns
//! kernel: it builds a 688-byte view per operand, validates the request three
//! times, hashes a cache slot, and takes two locks of the shared plan cache to
//! compare a ~900-byte key (tenferro-rs#2769). For an owned compact rank-2
//! operand triple that envelope is a function of the request's geometry alone,
//! so this table does it once per engine and shape: the first call validates
//! through the unchanged general checks, takes the plan from the shared cache
//! and remembers it here; later calls with the same geometry compare a few
//! integers and replay the plan.
//!
//! The table is a field of the engine, which every call takes by `&mut`, so no
//! lock or atomic read-modify-write is involved on a hit besides the one
//! relaxed counter that reports the hit to the shared cache. Anything the table
//! does not recognise - a view operand, another rank or dtype, a non-host
//! payload, a request that fails validation - returns `None` and runs the
//! general path untouched, which also produces every error.
//!
//! # Direct GEMM replay
//!
//! When the stored plan is one serial faer GEMM (`Algorithm::Faer`,
//! `SmallGemm::General`, thread budget 1, plain `m x k * k x n`), a `beta == 0`
//! hit calls the GEMM with the arguments the plan would (`Accum::Replace`,
//! `Par::Seq`, the same conjugation flags and `alpha`) and skips the plan's
//! slice, mode and route checks. Fixed-size kernels, the packed driver, batched
//! plans and `beta != 0` keep the plan replay, so the result is bitwise the
//! plan's (`direct_gemm_replay_is_bitwise_the_plan_replay`).
//!
//! # Hit accounting and retained plans
//!
//! The table stores a plan only when the shared cache retained it. A plan that
//! alone exceeds the cache's byte bound is handed out for its call and kept
//! nowhere, so the next call repeats the envelope and the shared miss, exactly
//! as the general path does; in particular a zero byte limit retains nothing.
//!
//! The reported hit and miss counts match the general path while no other plan
//! competes for the shared slot or its byte bound. An L1 hit does not advance
//! the shared cache's recency, so a slot collision or LRU eviction can make the
//! shared cache miss (or evict) a plan the table still replays. That affects
//! only the accounting and the shared cache's retained-byte bound; the replayed
//! plan is still the correct one. The table's extra `Arc` also defeats #2314's
//! in-place rebuild, so a colliding miss allocates a fresh `Arc`.

use super::{BinaryPlanSource, Key, Layout, LowerContractionError, Scalar};
use cpueinsum::{BinaryPlan, Exec, SliceAccumulationSource};
use num_complex::{Complex32, Complex64};
use std::sync::Arc;
use tenferro_tensor::{
    ContractionScalar, DType, DotGeneralAccumulation, DotGeneralConfig, Tensor, TensorRead,
    TensorScalar, TensorWrite,
};

/// Entries per engine. A direct-mapped table: a colliding shape replaces the
/// previous one, which costs one more locked lookup, never a wrong plan.
const SLOTS: usize = 16;

/// Counts of the envelope work an engine's table did, for tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DotL1Stats {
    /// Requests the table served from a stored plan.
    pub(crate) hits: u64,
    /// Requests that ran the full validation and the shared cache lookup, then
    /// stored their plan.
    pub(crate) fills: u64,
}

enum StoredPlan {
    #[cfg(feature = "dtype-f32")]
    F32(Arc<BinaryPlan<f32>>),
    F64(Arc<BinaryPlan<f64>>),
    #[cfg(feature = "dtype-c32")]
    C32(Arc<BinaryPlan<Complex32>>),
    C64(Arc<BinaryPlan<Complex64>>),
}

struct Entry {
    /// The plan cache generation the entry was filled under.
    epoch: u64,
    /// The execution token's thread budget the plan was prepared for.
    budget: usize,
    lhs_conj: bool,
    rhs_conj: bool,
    /// `lhs` dims, `rhs` dims, output dims.
    dims: [usize; 6],
    config: DotGeneralConfig,
    plan: StoredPlan,
    /// The plan is a serial, copy-free faer GEMM on this entry's compact
    /// column-major operands, so a `beta == 0` replay may call the GEMM itself.
    direct: bool,
}

/// A scalar the table specialises.
trait L1Scalar: Scalar + TensorScalar + Copy + Default + PartialEq {
    const TAG: DType;
    fn from_contraction(scalar: ContractionScalar) -> Option<Self>;
    fn wrap(plan: Arc<BinaryPlan<Self>>) -> StoredPlan;
    fn stored(plan: &StoredPlan) -> Option<&Arc<BinaryPlan<Self>>>;
}

impl L1Scalar for f64 {
    const TAG: DType = DType::F64;
    fn from_contraction(scalar: ContractionScalar) -> Option<Self> {
        match scalar {
            ContractionScalar::F64(value) => Some(value),
            _ => None,
        }
    }
    fn wrap(plan: Arc<BinaryPlan<Self>>) -> StoredPlan {
        StoredPlan::F64(plan)
    }
    fn stored(plan: &StoredPlan) -> Option<&Arc<BinaryPlan<Self>>> {
        match plan {
            StoredPlan::F64(plan) => Some(plan),
            _ => None,
        }
    }
}

impl L1Scalar for Complex64 {
    const TAG: DType = DType::C64;
    fn from_contraction(scalar: ContractionScalar) -> Option<Self> {
        match scalar {
            ContractionScalar::C64(value) => Some(value),
            _ => None,
        }
    }
    fn wrap(plan: Arc<BinaryPlan<Self>>) -> StoredPlan {
        StoredPlan::C64(plan)
    }
    fn stored(plan: &StoredPlan) -> Option<&Arc<BinaryPlan<Self>>> {
        match plan {
            StoredPlan::C64(plan) => Some(plan),
            _ => None,
        }
    }
}

#[cfg(feature = "dtype-f32")]
impl L1Scalar for f32 {
    const TAG: DType = DType::F32;
    fn from_contraction(scalar: ContractionScalar) -> Option<Self> {
        match scalar {
            ContractionScalar::F32(value) => Some(value),
            _ => None,
        }
    }
    fn wrap(plan: Arc<BinaryPlan<Self>>) -> StoredPlan {
        StoredPlan::F32(plan)
    }
    fn stored(plan: &StoredPlan) -> Option<&Arc<BinaryPlan<Self>>> {
        match plan {
            StoredPlan::F32(plan) => Some(plan),
            _ => None,
        }
    }
}

#[cfg(feature = "dtype-c32")]
impl L1Scalar for Complex32 {
    const TAG: DType = DType::C32;
    fn from_contraction(scalar: ContractionScalar) -> Option<Self> {
        match scalar {
            ContractionScalar::C32(value) => Some(value),
            _ => None,
        }
    }
    fn wrap(plan: Arc<BinaryPlan<Self>>) -> StoredPlan {
        StoredPlan::C32(plan)
    }
    fn stored(plan: &StoredPlan) -> Option<&Arc<BinaryPlan<Self>>> {
        match plan {
            StoredPlan::C32(plan) => Some(plan),
            _ => None,
        }
    }
}

/// The engine's table of stored rank-2 plans.
#[derive(Default)]
pub(crate) struct DotL1 {
    slots: Vec<Option<Entry>>,
    stats: DotL1Stats,
    /// Hits replayed as a direct GEMM call, for tests.
    #[cfg(test)]
    direct_runs: u64,
}

fn dims_of(lhs: &Tensor, rhs: &Tensor, out: &Tensor) -> Option<[usize; 6]> {
    match (lhs.shape(), rhs.shape(), out.shape()) {
        (&[a, b], &[c, d], &[e, f]) => Some([a, b, c, d, e, f]),
        _ => None,
    }
}

/// A cheap, deterministic index; only the spread matters, a collision is a miss.
fn slot_index(dims: &[usize; 6], dtype: DType, lhs_conj: bool, rhs_conj: bool) -> usize {
    let mut h = (u64::from(dtype == DType::C64)
        | u64::from(dtype == DType::F32) << 1
        | u64::from(dtype == DType::C32) << 2)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(u64::from(lhs_conj) | u64::from(rhs_conj) << 1);
    for &d in dims {
        h = (h ^ d as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 29;
    }
    (h % SLOTS as u64) as usize
}

/// The host slices of a validated request, or `None` when the request must run
/// the general path (non-host or non-compact payload).
fn host_slices<'a, T: L1Scalar>(
    lhs_t: &'a Tensor,
    rhs_t: &'a Tensor,
    out_t: &'a mut Tensor,
) -> Option<(&'a [T], &'a [T], &'a mut [T])> {
    let a = lhs_t.as_typed::<T>()?;
    let b = rhs_t.as_typed::<T>()?;
    let d = out_t.as_typed_mut::<T>()?;
    if !(a.is_host_memory() && b.is_host_memory() && d.is_host_memory()) {
        return None;
    }
    Some((
        a.host_data().ok()?,
        b.host_data().ok()?,
        d.host_data_mut().ok()?,
    ))
}

/// Whether `plan` is, for this standard `m x k * k x n` request at a serial
/// budget, exactly one faer GEMM call with `Par::Seq` (no fixed-size kernel, no
/// packed driver, no batch): the one case where replaying the plan and calling
/// the GEMM with the same arguments run the same instructions.
fn is_direct_gemm<T: L1Scalar>(
    plan: &BinaryPlan<T>,
    budget: usize,
    dims: &[usize; 6],
    config: &DotGeneralConfig,
) -> bool {
    use cpueinsum::tcontract::{Algorithm, SmallGemm};
    let [m, k, k2, n, om, on] = *dims;
    let report = plan.report();
    budget == 1
        && config.lhs_contracting_dims.as_slice() == [1]
        && config.rhs_contracting_dims.as_slice() == [0]
        && config.lhs_batch_dims.is_empty()
        && config.rhs_batch_dims.is_empty()
        && k == k2
        && (om, on) == (m, n)
        && m > 0
        && n > 0
        && k > 0
        && report.algorithm == Algorithm::Faer
        && report.small_gemm == SmallGemm::General
}

/// `d = alpha * op(a) * op(b)` on compact column-major operands: the call the
/// serial faer plan makes (`Accum::Replace`, `Par::Seq`).
#[allow(clippy::too_many_arguments)]
fn run_direct<T: L1Scalar>(
    dims: &[usize; 6],
    conj: (bool, bool),
    alpha: T,
    a: &[T],
    b: &[T],
    d: &mut [T],
) {
    use cpueinsum::tcontract::api::FaerGemm;
    let [m, k, _, n, _, _] = *dims;
    // SAFETY: the tensors are compact column-major `m x k`, `k x n`, `m x n`
    // (checked when the entry was filled), so the slices cover every element
    // addressed; `d` is a unique borrow and cannot alias `a` or `b`.
    unsafe {
        <T as FaerGemm>::matmul(
            false,
            (m, n, k),
            d.as_mut_ptr(),
            (1, m as isize),
            a.as_ptr(),
            (1, m as isize),
            conj.0,
            b.as_ptr(),
            (1, k as isize),
            conj.1,
            alpha,
            faer::Par::Seq,
        );
    }
}

fn run_plan<T: L1Scalar>(
    plan: &BinaryPlan<T>,
    exec: &mut Exec<'_>,
    alpha: T,
    beta: T,
    a: &[T],
    b: &[T],
    d: &mut [T],
) -> crate::Result<()> {
    #[cfg(any(test, feature = "route-report"))]
    super::record_dot_route(plan);
    let result = plan.execute_slices_accum(
        exec,
        alpha,
        (a, 0),
        (b, 0),
        beta,
        SliceAccumulationSource::Output,
        (d, 0),
    );
    #[cfg(test)]
    if let Ok(route) = &result {
        super::record_contraction_route(*route);
    }
    #[cfg(any(test, feature = "route-report"))]
    if let Ok(route) = &result {
        super::record_execution_route(*route);
    }
    result
        .map(|_| ())
        .map_err(|error| error.into_crate_error("dot_general"))
}

impl DotL1 {
    /// Drop every stored plan.
    pub(crate) fn clear(&mut self) {
        self.slots.clear();
    }

    /// Hits that called the GEMM directly instead of replaying the plan.
    #[cfg(test)]
    pub(crate) fn direct_runs(&self) -> u64 {
        self.direct_runs
    }

    /// The table's counters.
    #[cfg(test)]
    pub(crate) fn stats(&self) -> DotL1Stats {
        self.stats
    }

    /// Run a compact rank-2 `f64`/`c64` request from its stored plan, filling
    /// the table on the first request of a geometry.
    ///
    /// Returns `None` when the request is not one the table specialises, or
    /// when its first validation fails; the caller then runs the general path,
    /// which gives the identical result or error. `slot_of` computes the shared
    /// cache slot and is called only on a fill.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &mut self,
        exec: &mut Exec<'_>,
        plans: &impl BinaryPlanSource,
        lhs: &TensorRead<'_>,
        rhs: &TensorRead<'_>,
        config: &DotGeneralConfig,
        accumulation: &DotGeneralAccumulation,
        out: &mut TensorWrite<'_>,
        slot_of: impl FnOnce() -> Option<usize>,
    ) -> Option<crate::Result<()>> {
        let (TensorRead::Tensor(lhs_t), TensorRead::Tensor(rhs_t), TensorWrite::Tensor(out_t)) =
            (lhs, rhs, &mut *out)
        else {
            return None;
        };
        match lhs_t.dtype() {
            #[cfg(feature = "dtype-f32")]
            DType::F32 => self.run_typed::<f32>(
                exec,
                plans,
                (lhs, rhs),
                (lhs_t, rhs_t, out_t),
                config,
                accumulation,
                slot_of,
            ),
            #[cfg(feature = "dtype-c32")]
            DType::C32 => self.run_typed::<Complex32>(
                exec,
                plans,
                (lhs, rhs),
                (lhs_t, rhs_t, out_t),
                config,
                accumulation,
                slot_of,
            ),
            DType::F64 => self.run_typed::<f64>(
                exec,
                plans,
                (lhs, rhs),
                (lhs_t, rhs_t, out_t),
                config,
                accumulation,
                slot_of,
            ),
            DType::C64 => self.run_typed::<Complex64>(
                exec,
                plans,
                (lhs, rhs),
                (lhs_t, rhs_t, out_t),
                config,
                accumulation,
                slot_of,
            ),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_typed<T: L1Scalar>(
        &mut self,
        exec: &mut Exec<'_>,
        plans: &impl BinaryPlanSource,
        reads: (&TensorRead<'_>, &TensorRead<'_>),
        tensors: (&Tensor, &Tensor, &mut &mut Tensor),
        config: &DotGeneralConfig,
        accumulation: &DotGeneralAccumulation,
        slot_of: impl FnOnce() -> Option<usize>,
    ) -> Option<crate::Result<()>> {
        let (lhs_t, rhs_t, out_t) = tensors;
        if rhs_t.dtype() != T::TAG || out_t.dtype() != T::TAG {
            return None;
        }
        let alpha = T::from_contraction(accumulation.alpha)?;
        let beta = T::from_contraction(accumulation.beta)?;
        let dims = dims_of(lhs_t, rhs_t, out_t)?;
        let (lhs_conj, rhs_conj) = (accumulation.lhs_conj, accumulation.rhs_conj);
        let budget = exec.budget();
        let index = slot_index(&dims, T::TAG, lhs_conj, rhs_conj);

        let epoch = plans.l1_epoch();
        let hit = self
            .slots
            .get(index)
            .and_then(Option::as_ref)
            .filter(|entry| {
                entry.epoch == epoch
                    && entry.budget == budget
                    && entry.lhs_conj == lhs_conj
                    && entry.rhs_conj == rhs_conj
                    && entry.dims == dims
                    && entry.config == *config
            })
            .and_then(|entry| Some((Arc::clone(T::stored(&entry.plan)?), entry.direct)));
        let plan = match hit {
            Some((plan, direct)) => {
                let (a, b, d) = host_slices::<T>(lhs_t, rhs_t, out_t)?;
                // Count only after every check that can still decline the
                // request: the general path would otherwise count it again.
                self.stats.hits += 1;
                plans.record_l1_hit();
                if direct && beta == T::default() {
                    #[cfg(any(test, feature = "route-report"))]
                    super::record_dot_route(&plan);
                    run_direct(&dims, (lhs_conj, rhs_conj), alpha, a, b, d);
                    #[cfg(test)]
                    {
                        self.direct_runs += 1;
                    }
                    #[cfg(test)]
                    super::record_contraction_route(cpueinsum::ExecutionRoute::Faer);
                    #[cfg(any(test, feature = "route-report"))]
                    super::record_execution_route(cpueinsum::ExecutionRoute::Faer);
                    return Some(Ok(()));
                }
                return Some(run_plan(&plan, exec, alpha, beta, a, b, d));
            }
            None => match self.fill::<T>(
                exec,
                plans,
                reads,
                out_t,
                dims,
                config,
                accumulation,
                index,
                epoch,
                slot_of,
            )? {
                Ok(plan) => plan,
                Err(error) => return Some(Err(error)),
            },
        };

        let (a, b, d) = host_slices::<T>(lhs_t, rhs_t, out_t)?;
        Some(run_plan(&plan, exec, alpha, beta, a, b, d))
    }

    /// The first request of a geometry: validate it through the general checks,
    /// take the plan from the shared cache and store it.
    #[allow(clippy::too_many_arguments)]
    fn fill<T: L1Scalar>(
        &mut self,
        exec: &mut Exec<'_>,
        plans: &impl BinaryPlanSource,
        reads: (&TensorRead<'_>, &TensorRead<'_>),
        out_t: &mut &mut Tensor,
        dims: [usize; 6],
        config: &DotGeneralConfig,
        accumulation: &DotGeneralAccumulation,
        index: usize,
        epoch: u64,
        slot_of: impl FnOnce() -> Option<usize>,
    ) -> Option<crate::Result<Arc<BinaryPlan<T>>>> {
        let (lhs, rhs) = reads;
        let write = TensorWrite::from_tensor(out_t);
        // Any failure here is reproduced, with its exact error, by the general path.
        crate::dot_runtime::validate_dot_general(lhs, rhs, &write, config, *accumulation).ok()?;
        let [_, _, _, _, om, on] = dims;
        let (lhs_t, rhs_t) = match (lhs, rhs) {
            (TensorRead::Tensor(l), TensorRead::Tensor(r)) => (*l, *r),
            _ => return None,
        };
        let layout = |tensor: &Tensor, shape: [usize; 2]| -> Option<Layout> {
            let typed = tensor.as_typed::<T>()?;
            // The entry remembers dims only, so it may store only a plan whose
            // layout follows from them. Owned tensors are compact column-major
            // by construction; this keeps an unexpected strided one on the
            // general path instead of letting a later compact request replay it.
            let compact = tenferro_tensor::col_major_strides(&shape).ok()?;
            if typed.strides() != compact.as_slice() {
                return None;
            }
            Some(Layout::new(&shape, typed.strides(), 0))
        };
        let key = Key {
            dtype: <T as cpueinsum::tcontract::api::Scalar>::STORAGE,
            lhs: layout(lhs_t, [dims[0], dims[1]])?,
            rhs: layout(rhs_t, [dims[2], dims[3]])?,
            out: layout(out_t, [om, on])?,
            lhs_conj: accumulation.lhs_conj,
            rhs_conj: accumulation.rhs_conj,
            budget: exec.budget(),
        };
        let budget = key.budget;
        let slot = slot_of();
        let (plan, retained) = match plans.binary_plan_retained::<T>(slot, key.as_key_ref(), config)
        {
            Ok(lookup) => lookup,
            // The general path would repeat the same lookup and the same miss
            // before producing this error; hand the error out directly instead.
            Err(error) => return Some(Err(error)),
        };
        // Only a plan the shared cache retained is worth remembering: with no
        // slot (capacity zero) or a plan over the byte bound the cache keeps
        // nothing and neither does the table.
        if retained {
            if self.slots.is_empty() {
                self.slots.resize_with(SLOTS, || None);
            }
            self.slots[index] = Some(Entry {
                epoch,
                budget,
                lhs_conj: accumulation.lhs_conj,
                rhs_conj: accumulation.rhs_conj,
                dims,
                config: config.clone(),
                plan: T::wrap(Arc::clone(&plan)),
                direct: is_direct_gemm(&plan, budget, &dims, config),
            });
        }
        self.stats.fills += 1;
        Some(Ok(plan))
    }
}

#[cfg(test)]
mod tests;

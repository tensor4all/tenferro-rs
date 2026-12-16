//! In-place C2C transforms of a caller's device buffer (#3025).
//!
//! Every selected axis is one set of strided, batched rank-one cuFFT calls with
//! the same device pointer as input and output, so no grid-sized tensor is
//! allocated. The only device scratch is cuFFT's work area: one allocation,
//! sized for the largest plan of the call and shared by all of them.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use num_complex::{Complex32, Complex64};
use tenferro_gpu::cuda::raw::{Session, TensorMut};
use tenferro_gpu::cuda::CudaEngine;
use tenferro_runtime::{ExecutionEngine, ExtensionCacheKey, ExtensionCacheStore};
use tenferro_tensor::{TensorScalar, TensorViewMut, TensorWrite};

use super::descriptor::{CufftDirection, CufftPlanDescriptor, CufftPlanKey, CufftTransformKind};
use super::error::{into_tensor_error, CudaFftError};
use super::ffi::{map_cufft_status, CufftApi, CufftExecC2cFn};
use super::plan::{
    bind_plan_to_stream, bind_workspace_to_plan, direction, extension_plan_key_for_runtime,
    merge_execution_errors, CufftPlanEntry,
};
use super::{checked_shape_product, fft_scale, transform_mapping, validate_cuda_read_domain, OP};
use crate::{FftNorm, FftOperation};

/// The most cuFFT work area, in bytes, a batched in-place transform may use.
///
/// An axis whose lines need more together is split into smaller batches. One
/// transform that covers the whole buffer cannot be split and is exempt.
pub(crate) const WORK_AREA_LIMIT_BYTES: usize = 256 << 20;

/// How the lines along one axis lie in a compact column-major buffer, in
/// elements.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct AxisLines {
    pub(crate) n: usize,
    /// Distance between neighbouring elements of a line.
    pub(crate) stride: usize,
    /// Lines in one block, and the distance between them.
    pub(crate) batch: usize,
    pub(crate) dist: usize,
    /// Blocks, and the distance between them.
    pub(crate) blocks: usize,
    pub(crate) block_dist: usize,
}

impl AxisLines {
    /// The lines of `axis`, batched over the larger of the extents before and
    /// after it: a cuFFT batch has one distance, and a middle axis needs two.
    ///
    /// The whole `shape` is checked first, so every offset below its element
    /// count fits as well.
    pub(crate) fn new(
        op: &'static str,
        shape: &[usize],
        axis: usize,
    ) -> tenferro_tensor::Result<Self> {
        checked_shape_product(op, "shape", shape)?;
        let n = shape[axis];
        let inner = checked_shape_product(op, "shape", &shape[..axis])?;
        let outer = checked_shape_product(op, "shape", &shape[axis + 1..])?;
        let outer_dist = checked_shape_product(op, "shape", &shape[..=axis])?;
        let (batch, dist, blocks, block_dist) = if outer > inner {
            (outer, outer_dist, inner, 1)
        } else {
            (inner, 1, outer, outer_dist)
        };
        Ok(Self {
            n,
            stride: inner,
            batch,
            dist,
            blocks,
            block_dist,
        })
    }

    /// True when one line is the whole buffer, so there is no batch to split.
    fn is_whole_buffer(&self) -> bool {
        self.batch == 1 && self.blocks == 1
    }
}

/// Consecutive executions of one plan inside each block of an axis.
struct PlanRun {
    plan: Arc<CufftPlanEntry>,
    first_line: usize,
    executions: usize,
}

struct AxisPass {
    lines: AxisLines,
    runs: Vec<PlanRun>,
}

/// Transform `axes` of `data` in place on the engine that owns it.
///
/// `axes` are validated, distinct and non-empty, and every selected extent is
/// positive. Nothing is written until every plan and the work area exist.
pub(crate) fn execute_c2c(
    engine: &mut CudaEngine,
    data: &mut TensorWrite<'_>,
    axes: &[usize],
    operation: FftOperation,
    norm: FftNorm,
    op: &'static str,
) -> tenferro_tensor::Result<()> {
    execute_c2c_with_limit(
        engine,
        data,
        axes,
        operation,
        norm,
        op,
        WORK_AREA_LIMIT_BYTES,
    )
}

/// [`execute_c2c`] with the work-area limit as a parameter, for tests that
/// split a small batch.
pub(crate) fn execute_c2c_with_limit(
    engine: &mut CudaEngine,
    data: &mut TensorWrite<'_>,
    axes: &[usize],
    operation: FftOperation,
    norm: FftNorm,
    op: &'static str,
    work_area_limit: usize,
) -> tenferro_tensor::Result<()> {
    validate_cuda_read_domain(&data.as_read(), engine.runtime().allocation_domain_id())?;
    if !data.is_col_major_contiguous()? {
        return Err(tenferro_tensor::Error::unsupported(
            op,
            "in-place FFT requires a compact column-major buffer",
        ));
    }
    let (kind, direction, _) = transform_mapping(operation, data.dtype())?;
    let elements = checked_shape_product(op, "shape", data.shape())?;
    if elements == 0 {
        return Ok(());
    }

    // An axis of extent 1 is the identity.
    let lines: Vec<AxisLines> = axes
        .iter()
        .filter(|&&axis| data.shape()[axis] > 1)
        .map(|&axis| AxisLines::new(op, data.shape(), axis))
        .collect::<tenferro_tensor::Result<_>>()?;
    if lines.is_empty() {
        return Ok(());
    }
    // The plans are device-bound and live in this engine's own store (#2206).
    // They are held here as well, because planning a later axis may evict the
    // plan of an earlier one.
    let mut store = engine.take_extension_caches();
    let passes = lines
        .iter()
        .map(|&lines| plan_axis(engine, &mut store, kind, direction, lines, work_area_limit))
        .collect::<Result<Vec<_>, _>>();
    engine.restore_extension_caches(store);
    let passes = passes.map_err(|source| into_tensor_error(op, source))?;

    match kind {
        CufftTransformKind::C2c32 => {
            run::<Complex32>(engine, data, &passes, "cufftExecC2C", |api| api.exec_c2c)
        }
        CufftTransformKind::C2c64 => {
            run::<Complex64>(engine, data, &passes, "cufftExecZ2Z", |api| api.exec_z2z)
        }
        _ => Err(CudaFftError::internal(
            "an in-place C2C request mapped to a real transform",
        )),
    }
    .map_err(|source| into_tensor_error(op, source))?;

    // The product of the selected extents divides `elements`.
    let transformed: usize = lines.iter().map(|lines| lines.n).product();
    let inverse = operation == FftOperation::C2cInverse;
    let factor = fft_scale(norm, inverse, transformed);
    if factor == 1.0 {
        return Ok(());
    }
    // A view is scaled as one line: the strided kernel has a rank ceiling that
    // a compact view need not respect.
    let flat = match data {
        TensorWrite::Tensor(tensor) => TensorWrite::from_tensor(tensor),
        TensorWrite::View(TensorViewMut::C32(view)) => {
            TensorWrite::from_view(TensorViewMut::C32(view.reshape_view(&[elements])?))
        }
        TensorWrite::View(TensorViewMut::C64(view)) => {
            TensorWrite::from_view(TensorViewMut::C64(view.reshape_view(&[elements])?))
        }
        TensorWrite::View(view) => {
            return Err(crate::tensor_unsupported_dtype(
                op,
                view.dtype(),
                "C32 or C64",
            ))
        }
    };
    engine.scale_tensor_write(flat, factor, op)
}

/// Get or build the plans that cover every line of one block.
fn plan_axis(
    engine: &mut CudaEngine,
    store: &mut ExtensionCacheStore,
    kind: CufftTransformKind,
    direction: CufftDirection,
    lines: AxisLines,
    work_area_limit: usize,
) -> Result<AxisPass, CudaFftError> {
    let limit = (!lines.is_whole_buffer()).then_some(work_area_limit);
    let mut runs = Vec::new();
    let mut first_line = 0;
    // A shrunk plan leaves a remainder, which gets its own plan.
    while first_line < lines.batch {
        let remaining = lines.batch - first_line;
        let descriptor = CufftPlanDescriptor::in_place_c2c(
            kind,
            direction,
            lines.n,
            remaining,
            lines.stride,
            lines.dist,
            limit,
        )?;
        let plan = cached_plan(engine, store, descriptor, lines.n, remaining)?;
        let executions = remaining / plan.batch;
        let covered = executions * plan.batch;
        runs.push(PlanRun {
            plan,
            first_line,
            executions,
        });
        first_line += covered;
    }
    Ok(AxisPass { lines, runs })
}

fn cached_plan(
    engine: &mut CudaEngine,
    store: &mut ExtensionCacheStore,
    descriptor: CufftPlanDescriptor,
    n: usize,
    batch: usize,
) -> Result<Arc<CufftPlanEntry>, CudaFftError> {
    let device_ordinal = usize::try_from(engine.runtime().device_id().ordinal()).map_err(|_| {
        CudaFftError::InvalidConfiguration {
            field: "device_ordinal",
        }
    })?;
    let key = CufftPlanKey {
        runtime_identity: engine.runtime_identity(),
        usage: descriptor.usage,
        device_ordinal,
        kind: descriptor.kind,
        direction: descriptor.direction,
        n,
        batch,
        istride: descriptor.istride,
        idist: descriptor.idist,
        ostride: descriptor.ostride,
        odist: descriptor.odist,
    };
    let cache_key = extension_plan_key_for_runtime(&key);
    if let Some(entry) = store.get::<Arc<CufftPlanEntry>>(&cache_key) {
        if entry.matches_key(&key) {
            return Ok(Arc::clone(entry));
        }
    }
    let entry = Arc::new(CufftPlanEntry::create(engine, key, descriptor)?);
    retain_within_limit(store, cache_key, &entry, entry.retained_bytes());
    Ok(entry)
}

/// Cache `value` unless it alone exceeds the store's byte limit.
///
/// The store would evict every other entry before dropping an oversized one.
/// Such a plan serves the current call only and is destroyed after it.
pub(crate) fn retain_within_limit<T: Send + Sync + 'static>(
    store: &mut ExtensionCacheStore,
    key: ExtensionCacheKey,
    value: &Arc<T>,
    retained_bytes: usize,
) {
    let limit = store.limits().max_retained_bytes();
    if limit.is_none_or(|limit| retained_bytes <= limit.get()) {
        store.put(key, Arc::clone(value), retained_bytes);
    }
}

/// Enqueue every planned execution, in order, and wait for the last one.
fn run<T: TensorScalar>(
    engine: &mut CudaEngine,
    data: &mut TensorWrite<'_>,
    passes: &[AxisPass],
    function: &'static str,
    exec: impl Fn(&CufftApi) -> CufftExecC2cFn,
) -> Result<(), CudaFftError> {
    let mut execution_error = None;
    let mut synchronization_error = None;
    engine
        .with_raw(OP, |raw| {
            let span = match prepare::<T>(raw, data, passes) {
                Ok(span) => span,
                Err(error) => {
                    // Nothing was enqueued, so there is nothing to wait for.
                    execution_error = Some(error);
                    return Ok(());
                }
            };
            execution_error = enqueue::<T>(span.raw_ptr(), passes, function, exec).err();
            // Earlier executions may be running even when a later one failed.
            if let Err(error) = raw.synchronize() {
                synchronization_error =
                    Some(CudaFftError::interop("cufft_execute_synchronize", error));
                // Completion is unproven, so retiring a plan must leak it. The
                // caller's buffer and the work area are freed in stream order,
                // after whatever the stream still holds.
                for run in passes.iter().flat_map(|pass| &pass.runs) {
                    run.plan.retirement_unproven.store(true, Ordering::Relaxed);
                }
            }
            Ok(())
        })
        .map_err(|source| CudaFftError::interop("cufft_execute_session", source))?;
    merge_execution_errors(execution_error, synchronization_error)
}

/// Resolve the buffer and bind every plan to the session's stream and to one
/// work area. Nothing is enqueued.
fn prepare<'a, T: TensorScalar>(
    raw: &'a Session<'_>,
    data: &'a mut TensorWrite<'_>,
    passes: &[AxisPass],
) -> Result<TensorMut<'a, T>, CudaFftError> {
    let span = raw
        .tensor_write::<T>(data, OP)
        .map_err(|error| CudaFftError::interop("cufft_in_place_pointer", error))?;
    let runs = || passes.iter().flat_map(|pass| &pass.runs);
    let work_area_bytes = runs()
        .map(|run| run.plan.workspace_bytes)
        .max()
        .unwrap_or(0);
    // Plans that run one after another on one stream may share a work area. The
    // scope keeps it alive until the stream is done with it.
    let work_area = raw
        .alloc_bytes_uninit(work_area_bytes.max(1), OP)
        .map_err(|error| CudaFftError::interop("cufft_workspace_allocate", error))?;
    let stream = raw.stream().raw_handle();
    for run in runs() {
        bind_plan_to_stream(&run.plan.library, run.plan.plan, stream)?;
        bind_workspace_to_plan(&run.plan.library, run.plan.plan, &work_area)?;
    }
    Ok(span)
}

/// Enqueue the executions of every pass on the buffer that starts at `base`.
fn enqueue<T>(
    base: *mut std::ffi::c_void,
    passes: &[AxisPass],
    function: &'static str,
    exec: impl Fn(&CufftApi) -> CufftExecC2cFn,
) -> Result<(), CudaFftError> {
    for AxisPass { lines, runs } in passes {
        for block in 0..lines.blocks {
            for run in runs {
                for execution in 0..run.executions {
                    let line = run.first_line + execution * run.plan.batch;
                    let element = block * lines.block_dist + line * lines.dist;
                    // Device addresses are never dereferenced here, and the
                    // first element of a line lies inside the buffer.
                    let data = base.wrapping_byte_add(element * std::mem::size_of::<T>());
                    // SAFETY: `base` is the checked device span of the
                    // exclusively borrowed buffer, and the lines of this
                    // execution stay inside it. Equal input and output pointers
                    // with equal layouts are cuFFT's in-place transform. The
                    // plan is bound to the session's stream and to a work area
                    // of at least its size.
                    let status = unsafe {
                        exec(&run.plan.library.api)(
                            run.plan.plan,
                            data,
                            data,
                            direction(run.plan.key.direction),
                        )
                    };
                    map_cufft_status(function, status)?;
                }
            }
        }
    }
    Ok(())
}

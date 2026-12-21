//! Running a sampled einsum program on the concrete layer (any engine) or the
//! eager layer (recorded for reverse mode).
//!
//! Provenance: adapted from `src/exec.rs` of Fanerst/sampled-einsum at commit
//! c482b79a0f1e407390ef7822a89e7706220021d1 (Feng Pan, Apache-2.0): the slot
//! table with live-element accounting, the gather of one axis through a
//! `[prefix, extent, suffix]` view (tenferro's CUDA gather has fast kernels up
//! to rank 8 only; the prototype measured the circuit network's 30-axis gathers
//! 30 times slower than their memory traffic otherwise), and the upload of
//! host indices for a device engine. The gathered-pairs step is new: on the
//! concrete layer it runs through the chunk loop shared with the sliced einsum
//! (`crate::chunked`), writing each chunk into a window of the preallocated
//! step result instead of concatenating pieces.

use std::cell::Cell;

#[cfg(feature = "autodiff")]
use tenferro_ad::{EagerSession, EagerTensor};
use tenferro_tensor::{
    ContractionScalar, DotGeneralAccumulation, Engine, GatherConfig, MemoryKind, Tensor,
    TensorRead, TensorViewMut, TensorWrite,
};

use super::jobs::{pair_jobs, PairGeometry};
use super::plan::chunk_held;
use super::plan::{Instr, PairStep, Program};
use crate::chunked::{
    reshaped_read, reshaped_view_mut, run_chunks, run_chunks_staged, ChunkSource,
};
use crate::{ConcreteEinsumPlan, Error, Result};

/// What one run measured.
#[derive(Clone, Debug, Default)]
pub(crate) struct ExecStats {
    pub(crate) peak_elements: usize,
    pub(crate) chunks: usize,
    /// Rows passed through `index_select`, counted at the call (leaf
    /// restrictions, one-sided steps and gathered pairs alike).
    pub(crate) gathered_rows: usize,
    #[cfg(all(test, feature = "autodiff"))]
    grouped_calls: usize,
    #[cfg(all(test, feature = "autodiff"))]
    matrix_rows: usize,
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// `shape` with the axes before and after `axis` merged into one each.
fn around(shape: &[usize], axis: usize) -> [usize; 3] {
    [
        shape[..axis].iter().product(),
        shape[axis],
        shape[axis + 1..].iter().product(),
    ]
}

/// `read` seen as `[prefix, extent, suffix]` around `axis`: a relabeling of a
/// compact column-major tensor, not a copy.
fn merged_read<'a>(read: &TensorRead<'a>, axis: usize) -> Result<TensorRead<'a>> {
    Ok(reshaped_read(read, &around(read.shape(), axis))?)
}

/// `index_select` of `positions` along `axis` (positions may repeat).
fn index_select(
    exec: &mut dyn Engine,
    read: &TensorRead<'_>,
    axis: usize,
    positions: &[usize],
    gathered: &Cell<usize>,
) -> Result<Tensor> {
    gathered.set(gathered.get() + positions.len());
    let mut out_shape = read.shape().to_vec();
    out_shape[axis] = positions.len();
    let [prefix, _, suffix] = around(read.shape(), axis);
    let config = GatherConfig {
        offset_dims: vec![0, 2],
        collapsed_slice_dims: vec![1],
        start_index_map: vec![1],
        index_vector_dim: 1,
        slice_sizes: vec![prefix, 1, suffix],
    };
    let index: Vec<i64> = positions
        .iter()
        .map(|&p| {
            i64::try_from(p).map_err(|_| {
                Error::invalid_argument(super::OP, "samples", format!("position {p} exceeds i64"))
            })
        })
        .collect::<Result<_>>()?;
    let host = Tensor::from_vec_col_major(vec![positions.len(), 1], index)?;
    // The merged view is a relabeling only of a compact layout; a strided
    // operand (a transposed or reversed caller view) is gathered at full rank.
    let (operand, config) = match merged_read(read, axis) {
        Ok(merged) => (merged, config),
        Err(_) => {
            let mut slice_sizes = read.shape().to_vec();
            slice_sizes[axis] = 1;
            let full = GatherConfig {
                offset_dims: (0..read.shape().len()).filter(|&d| d != axis).collect(),
                collapsed_slice_dims: vec![axis],
                start_index_map: vec![axis],
                index_vector_dim: 1,
                slice_sizes,
            };
            (read.clone(), full)
        }
    };
    // A device engine refuses host indices rather than copy them implicitly.
    let uploaded = match operand.placement().memory_kind {
        MemoryKind::Device => Some(exec.upload_host_tensor(TensorRead::from_tensor(&host))?),
        _ => None,
    };
    let indices = TensorRead::from_tensor(uploaded.as_ref().unwrap_or(&host));
    let out = exec.gather_read(operand, indices, &config)?;
    Ok(exec.reshape_read(TensorRead::from_tensor(&out), &out_shape)?)
}

/// A gathered-pairs step as chunks of the shared chunk loop: chunk `id`
/// gathers its pairs' rows of both children and writes its window of the
/// step result.
struct PairChunks<'p, 'a> {
    step: &'p PairStep,
    plans: &'p [ConcreteEinsumPlan],
    left: TensorRead<'a>,
    right: TensorRead<'a>,
    gathered: &'p Cell<usize>,
}

impl ChunkSource for PairChunks<'_, '_> {
    type Held = (Tensor, Tensor);

    fn hold(&self, id: usize, exec: &mut dyn Engine) -> tenferro_tensor::Result<(Tensor, Tensor)> {
        let range = self.step.range(id);
        let err = |e: Error| e.into_tensor_error(super::OP);
        let a = index_select(
            exec,
            &self.left,
            self.step.axis_left,
            &self.step.left_rows[range.clone()],
            self.gathered,
        )
        .map_err(err)?;
        let b = index_select(
            exec,
            &self.right,
            self.step.axis_right,
            &self.step.right_rows[range],
            self.gathered,
        )
        .map_err(err)?;
        Ok((a, b))
    }

    fn reads<'s>(
        &'s self,
        held: &'s (Tensor, Tensor),
    ) -> tenferro_tensor::Result<Vec<TensorRead<'s>>> {
        Ok(vec![
            TensorRead::from_tensor(&held.0),
            TensorRead::from_tensor(&held.1),
        ])
    }

    fn plan(&self, id: usize) -> &ConcreteEinsumPlan {
        &self.plans[self.step.contraction(id)]
    }

    fn window(&self, id: usize) -> Option<(usize, std::ops::Range<usize>)> {
        Some((self.step.out_axis, self.step.range(id)))
    }

    fn held_elements(held: &(Tensor, Tensor)) -> usize {
        numel(held.0.shape()) + numel(held.1.shape())
    }
}

/// Whether a pairs step writes its windows by copy: when the operands are on a
/// device (see the comment at the call). Unit tests can force it on the host.
fn stage_windows(left: &TensorRead<'_>) -> bool {
    let device = matches!(left.placement().memory_kind, MemoryKind::Device);
    #[cfg(test)]
    {
        device || tests::FORCE_STAGED.with(Cell::get)
    }
    #[cfg(not(test))]
    {
        device
    }
}

/// A gathered-pairs step on the grouped CPU route (#2862): the children are
/// laid out `[M, K, B, P]` / `[K, N, B, P]`, so every pair is `batch` GEMMs
/// addressing both slots in place, one `GroupedPlan` call for all pairs (one
/// pair per job, the jobs of one left row next to each other). `None` when the
/// route does not apply (a device engine, a non-GEMM dtype, a strided operand):
/// the caller then runs the chunked gather on the same layout.
fn grouped_pairs(
    exec: &mut dyn Engine,
    step: &PairStep,
    geometry: PairGeometry,
    left: &TensorRead<'_>,
    right: &TensorRead<'_>,
) -> Result<Option<Tensor>> {
    use tenferro_tensor::{Complex32, Complex64, DType};
    let dtype = left.dtype();
    if right.dtype() != dtype
        || !matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64)
        || stage_windows(left)
        || !left.is_host_memory()
        || !right.is_host_memory()
        || !left.is_col_major_contiguous().unwrap_or(false)
        || !right.is_col_major_contiguous().unwrap_or(false)
    {
        return Ok(None);
    }
    let ran = tenferro_cpu::with_cpu_engine(exec, |cpu| {
        // The result comes from the engine's buffer pool, like every other
        // temporary, so a freed relayout buffer is reused instead of a plain
        // heap allocation standing next to the retained pool (#2862).
        let mut result = cpu.fill_scalar(&step.out_shape, ContractionScalar::zero(dtype)?)?;
        cpu.with_contraction_exec(|cexec, _, _| {
            fn run<T: tenferro_tensor::TensorScalar + cpueinsum::Scalar>(
                cexec: &mut cpueinsum::Exec<'_>,
                step: &PairStep,
                geometry: PairGeometry,
                left: &TensorRead<'_>,
                right: &TensorRead<'_>,
                result: &mut Tensor,
            ) -> tenferro_tensor::Result<()> {
                let backend = |e: cpueinsum::Error| {
                    tenferro_tensor::Error::backend_source("sampled einsum grouped pairs", e)
                };
                let out = result.as_slice_mut::<T>()?;
                let block = geometry.out_block();
                // One chunk at a time: the job list and the prepared plan are
                // bounded by the chunk (`GROUPED_JOB_ELEMS` per job, counted
                // by `peaks()`), not by the whole step.
                for id in 0..step.chunks() {
                    let range = step.range(id);
                    let jobs =
                        pair_jobs(geometry, &step.left_rows, &step.right_rows, range.clone());
                    let plan = cpueinsum::GroupedPlan::<T>::new(&jobs, &Default::default())
                        .map_err(backend)?;
                    plan.execute_into(
                        cexec,
                        T::ONE,
                        left.as_slice::<T>()?,
                        right.as_slice::<T>()?,
                        &mut out[range.start * block..range.end * block],
                    )
                    .map_err(backend)?;
                }
                Ok(())
            }
            match dtype {
                DType::F32 => run::<f32>(cexec, step, geometry, left, right, &mut result),
                DType::F64 => run::<f64>(cexec, step, geometry, left, right, &mut result),
                DType::C32 => run::<Complex32>(cexec, step, geometry, left, right, &mut result),
                _ => run::<Complex64>(cexec, step, geometry, left, right, &mut result),
            }?;
            Ok(result)
        })
    });
    match ran {
        None => Ok(None),
        Some(result) => Ok(Some(result?)),
    }
}

fn slot<'a>(
    operands: &[TensorRead<'a>],
    temps: &'a [Option<Tensor>],
    s: usize,
) -> Result<TensorRead<'a>> {
    if s < operands.len() {
        Ok(operands[s].clone())
    } else {
        temps[s]
            .as_ref()
            .map(TensorRead::from_tensor)
            .ok_or_else(|| Error::planning(format!("slot {s} read before it was written")))
    }
}

/// Erased mutable view of an owned tensor.
fn view_mut(tensor: &mut Tensor) -> Result<TensorViewMut<'_>> {
    use tenferro_tensor::{Complex32, Complex64, DType};
    let dtype = tensor.dtype();
    let missing = || {
        Error::Tensor(tenferro_tensor::Error::unsupported_dtype(
            super::OP,
            dtype,
            "a step result without a typed payload",
        ))
    };
    Ok(match dtype {
        DType::F32 => TensorViewMut::F32(
            tensor
                .as_typed_mut::<f32>()
                .ok_or_else(missing)?
                .as_view_mut(),
        ),
        DType::F64 => TensorViewMut::F64(
            tensor
                .as_typed_mut::<f64>()
                .ok_or_else(missing)?
                .as_view_mut(),
        ),
        DType::I32 => TensorViewMut::I32(
            tensor
                .as_typed_mut::<i32>()
                .ok_or_else(missing)?
                .as_view_mut(),
        ),
        DType::I64 => TensorViewMut::I64(
            tensor
                .as_typed_mut::<i64>()
                .ok_or_else(missing)?
                .as_view_mut(),
        ),
        DType::Bool => TensorViewMut::Bool(
            tensor
                .as_typed_mut::<bool>()
                .ok_or_else(missing)?
                .as_view_mut(),
        ),
        DType::C32 => TensorViewMut::C32(
            tensor
                .as_typed_mut::<Complex32>()
                .ok_or_else(missing)?
                .as_view_mut(),
        ),
        DType::C64 => TensorViewMut::C64(
            tensor
                .as_typed_mut::<Complex64>()
                .ok_or_else(missing)?
                .as_view_mut(),
        ),
        DType::External(_) => return Err(missing()),
    })
}

/// Run `program` on concrete operands.
pub(crate) fn execute_concrete(
    program: &Program,
    plans: &[ConcreteEinsumPlan],
    operands: &[TensorRead<'_>],
    exec: &mut dyn Engine,
) -> Result<(Tensor, ExecStats)> {
    let mut temps: Vec<Option<Tensor>> = (0..program.n_slots).map(|_| None).collect();
    let mut live = 0usize;
    let mut stats = ExecStats::default();
    let gathered = Cell::new(0usize);
    for instr in &program.instrs {
        let (out, value) = match instr {
            Instr::Free { slot } => {
                if let Some(t) = temps[*slot].take() {
                    live -= numel(t.shape());
                }
                continue;
            }
            Instr::Einsum {
                inputs,
                contraction,
                out,
            } => {
                let reads = inputs
                    .iter()
                    .map(|&s| slot(operands, &temps, s))
                    .collect::<Result<Vec<_>>>()?;
                (*out, plans[*contraction].run_reads(&reads[..], exec)?)
            }
            Instr::IndexSelect {
                input,
                axis,
                positions,
                out,
            } => {
                let read = slot(operands, &temps, *input)?;
                (
                    *out,
                    index_select(exec, &read, *axis, positions, &gathered)?,
                )
            }
            Instr::Reshape { input, shape, out } => {
                let read = slot(operands, &temps, *input)?;
                (*out, exec.reshape_read(read, shape)?)
            }
            Instr::Pairs(step) => {
                if let Some(geometry) = step.grouped {
                    let grouped = grouped_pairs(
                        exec,
                        step,
                        geometry,
                        &slot(operands, &temps, step.left)?,
                        &slot(operands, &temps, step.right)?,
                    )?;
                    if let Some(result) = grouped {
                        live += numel(result.shape());
                        stats.peak_elements = stats
                            .peak_elements
                            .max(live + chunk_held(&program.slot_shapes, step));
                        stats.chunks += step.chunks();
                        temps[step.out] = Some(result);
                        continue;
                    }
                }
                let dtype = slot(operands, &temps, step.left)?.dtype();
                // A device engine takes a destination view of at most 8 modes
                // (CUDA dot copy ABI), and a step result has one axis per
                // label (rank 22 on the 30-qubit circuit). Its windows are
                // taken on a rank-3 view `[prefix, rows, suffix]` of it, and
                // each chunk is contracted into an owned tensor and copied in.
                let staged = stage_windows(&slot(operands, &temps, step.left)?);
                let mut result =
                    exec.fill_scalar(&step.out_shape, ContractionScalar::zero(dtype)?)?;
                live += numel(result.shape());
                stats.peak_elements = stats.peak_elements.max(live);
                let held = {
                    let source = PairChunks {
                        step,
                        plans,
                        left: slot(operands, &temps, step.left)?,
                        right: slot(operands, &temps, step.right)?,
                        gathered: &gathered,
                    };
                    let mut full = view_mut(&mut result)?;
                    if staged {
                        let rank3 = around(&step.out_shape, step.out_axis);
                        let mut out = TensorWrite::from_view(reshaped_view_mut(&mut full, &rank3)?);
                        run_chunks_staged(
                            &source,
                            0..step.chunks(),
                            exec,
                            &mut out,
                            &step.out_shape,
                        )?
                    } else {
                        let overwrite = DotGeneralAccumulation::overwrite(dtype)?;
                        let mut out = TensorWrite::from_view(full);
                        run_chunks(
                            &source,
                            0..step.chunks(),
                            exec,
                            &mut out,
                            overwrite,
                            overwrite,
                        )?
                    }
                };
                stats.peak_elements = stats.peak_elements.max(live + held);
                stats.chunks += step.chunks();
                temps[step.out] = Some(result);
                continue;
            }
        };
        live += numel(value.shape());
        stats.peak_elements = stats.peak_elements.max(live);
        temps[out] = Some(value);
    }
    stats.gathered_rows = gathered.get();
    let result = temps[program.result]
        .take()
        .ok_or_else(|| Error::planning("the plan produced no result"))?;
    if result.shape() != program.output_shape.as_slice() {
        return Err(Error::shape_mismatch(
            super::OP,
            program.output_shape.clone(),
            result.shape().to_vec(),
        ));
    }
    Ok((result, stats))
}

#[cfg(feature = "autodiff")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EagerSchedule {
    Automatic,
    Reported,
}

/// Pack vectors in column-major [L, width, groups] order, leaving the
/// restricted [L, R, groups] matrix slot intact. The last gather drops
/// padding and restores the pair order expected by later instructions.
#[cfg(feature = "autodiff")]
fn packed_pair(
    session: &mut EagerSession<'_>,
    x: &EagerTensor,
    a: &EagerTensor,
    rows: &super::plan::PackedRows,
    live: usize,
    stats: &mut ExecStats,
) -> tenferro_ad::Result<EagerTensor> {
    let mut observe = |first: &EagerTensor, second: &EagerTensor| {
        // INVARIANT: peaks checked the simultaneous sizes with this
        // live count, and run_eager validated the operand shapes before use.
        let held = numel(first.shape()) + numel(second.shape());
        stats.peak_elements = stats.peak_elements.max(live + held);
    };
    let (l, r, groups) = (a.shape()[0], a.shape()[1], a.shape()[2]);
    let width = rows.order.len() / groups;
    let packed = if rows.padded_elements != 0 {
        // Pad's VJP discards the dummy column, even if its cotangent is NaN.
        let padded = session.pad(
            x,
            tenferro_tensor::PadConfig {
                edge_padding_low: vec![0, 0],
                edge_padding_high: vec![0, 1],
                interior_padding: vec![0, 0],
            },
        )?;
        let packed = session.index_select(&padded, 1, &rows.order)?;
        observe(&padded, &packed);
        packed
    } else {
        session.index_select(x, 1, &rows.order)?
    };
    stats.gathered_rows += rows.order.len();
    let vectors = session.reshape(&packed, [l, width, groups])?;
    observe(&packed, &vectors);
    drop(packed);
    let product = session.dot_general(
        a,
        &vectors,
        tenferro_tensor::DotGeneralConfig {
            lhs_contracting_dims: [0].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [2].as_slice().into(),
            rhs_batch_dims: [2].as_slice().into(),
        },
    )?;
    stats.chunks += 1;
    #[cfg(test)]
    {
        stats.grouped_calls += 1;
    }
    observe(&vectors, &product);
    drop(vectors);
    let flat = session.reshape(&product, [r, rows.order.len()])?;
    observe(&product, &flat);
    drop(product);
    let value = session.index_select(&flat, 1, &rows.restore)?;
    stats.gathered_rows += rows.restore.len();
    observe(&flat, &value);
    Ok(value)
}

#[cfg(feature = "autodiff")]
fn bucketed_pair(
    session: &mut EagerSession<'_>,
    x: &EagerTensor,
    a: &EagerTensor,
    left_rows: &[usize],
    rows: &super::packing::BucketedRows,
    live: usize,
    stats: &mut ExecStats,
) -> tenferro_ad::Result<EagerTensor> {
    let (l, r) = (x.shape()[0], a.shape()[1]);
    // INVARIANT: run_eager validates the planned operand shapes, and the
    // nonempty matrix axis makes l * r fit within the validated matrix slot.
    let held = rows.held(l, l * r, r).ok_or_else(|| {
        crate::api::traced::runtime_err(
            Error::planning("bucketed temporary size overflow".to_owned()),
            super::OP,
        )
    })?;
    // INVARIANT: plan::peaks checked this sum for the validated slot shapes.
    stats.peak_elements = stats.peak_elements.max(live + held);
    // Gather once in the generic pair order. Bucket selects address distinct
    // real pairs, so only the transpose of this gather sums into shared vectors.
    let pair_vectors = session.index_select(x, 1, left_rows)?;
    stats.gathered_rows += left_rows.len();
    let pair_vectors = if rows.padded_pair_count.is_some() {
        let padded = session.pad(
            &pair_vectors,
            tenferro_tensor::PadConfig {
                edge_padding_low: vec![0, 0],
                edge_padding_high: vec![0, 1],
                interior_padding: vec![0, 0],
            },
        )?;
        drop(pair_vectors);
        padded
    } else {
        pair_vectors
    };
    let mut pieces = Vec::with_capacity(rows.buckets.len());
    for bucket in &rows.buckets {
        let groups = bucket.matrices.len();
        let matrices = session.index_select(a, 2, &bucket.matrices)?;
        let vectors = session.index_select(&pair_vectors, 1, &bucket.order)?;
        stats.gathered_rows += groups + bucket.order.len();
        stats.chunks += 1;
        #[cfg(test)]
        {
            stats.grouped_calls += 1;
            stats.matrix_rows += groups;
        }
        let batch = session.reshape(&vectors, [l, bucket.width, groups])?;
        drop(vectors);
        let product = session.dot_general(
            &matrices,
            &batch,
            tenferro_tensor::DotGeneralConfig {
                lhs_contracting_dims: [0].as_slice().into(),
                rhs_contracting_dims: [0].as_slice().into(),
                lhs_batch_dims: [2].as_slice().into(),
                rhs_batch_dims: [2].as_slice().into(),
            },
        )?;
        drop(matrices);
        drop(batch);
        pieces.push(session.reshape(&product, [r, bucket.order.len()])?);
    }
    drop(pair_vectors);
    let packed = session.concatenate(&pieces.iter().collect::<Vec<_>>(), 1)?;
    drop(pieces);
    stats.gathered_rows += rows.restore.len();
    session.index_select(&packed, 1, &rows.restore)
}

/// Run `program` on eager tensors: every operation is recorded on the tape.
#[cfg(feature = "autodiff")]
pub(super) fn execute_eager(
    program: &Program,
    session: &mut EagerSession<'_>,
    operands: &[&EagerTensor],
    schedule: EagerSchedule,
) -> tenferro_ad::Result<(EagerTensor, ExecStats)> {
    use crate::EagerEinsumOps;

    let internal = |message: &str| {
        crate::api::traced::runtime_err(Error::planning(message.to_string()), super::OP)
    };
    let mut temps: Vec<Option<EagerTensor>> = (0..program.n_slots).map(|_| None).collect();
    let mut live = 0usize;
    let mut stats = ExecStats::default();
    macro_rules! get {
        ($s:expr) => {{
            let s = $s;
            if s < operands.len() {
                operands[s]
            } else {
                temps[s]
                    .as_ref()
                    .ok_or_else(|| internal("a slot was read before it was written"))?
            }
        }};
    }
    for instr in &program.instrs {
        let (out, value) = match instr {
            Instr::Free { slot } => {
                if let Some(t) = temps[*slot].take() {
                    live -= numel(t.shape());
                }
                continue;
            }
            Instr::Einsum {
                inputs,
                contraction,
                out,
            } => {
                let refs = inputs
                    .iter()
                    .map(|&s| Ok(get!(s)))
                    .collect::<tenferro_ad::Result<Vec<_>>>()?;
                let subscripts = &program.contractions[*contraction].subscripts;
                let spec = crate::EinsumSubscripts::from(subscripts);
                (*out, session.einsum(&refs, &spec)?)
            }
            Instr::IndexSelect {
                input,
                axis,
                positions,
                out,
            } => {
                let t = get!(*input);
                stats.gathered_rows += positions.len();
                (*out, session.index_select(t, *axis as isize, positions)?)
            }
            Instr::Reshape { input, shape, out } => {
                let t = get!(*input);
                (*out, session.reshape(t, shape.clone())?)
            }
            Instr::Pairs(step) => {
                if let Some(packing) = step.packed.as_ref().filter(|_| {
                    schedule == EagerSchedule::Automatic
                        && tenferro_cpu::with_cpu_engine(session.engine(), |_| ()).is_some()
                }) {
                    let x = get!(step.left);
                    let a = get!(step.right);
                    let value = match packing {
                        super::plan::EagerPacking::Uniform(rows) => {
                            packed_pair(session, x, a, rows, live, &mut stats)?
                        }
                        super::plan::EagerPacking::Bucketed(rows) => {
                            bucketed_pair(session, x, a, &step.left_rows, rows, live, &mut stats)?
                        }
                    };
                    live += numel(value.shape());
                    temps[step.out] = Some(value);
                    continue;
                }
                let spec_full =
                    crate::EinsumSubscripts::from(&program.contractions[step.full].subscripts);
                let spec_tail = step
                    .tail
                    .map(|t| crate::EinsumSubscripts::from(&program.contractions[t].subscripts));
                let mut pieces = Vec::with_capacity(step.chunks());
                for id in 0..step.chunks() {
                    let range = step.range(id);
                    stats.gathered_rows += 2 * range.len();
                    let a = session.index_select(
                        get!(step.left),
                        step.axis_left as isize,
                        &step.left_rows[range.clone()],
                    )?;
                    let b = session.index_select(
                        get!(step.right),
                        step.axis_right as isize,
                        &step.right_rows[range],
                    )?;
                    #[cfg(test)]
                    {
                        stats.matrix_rows += b.shape()[step.axis_right];
                    }
                    let held = numel(a.shape()) + numel(b.shape());
                    let spec = match (&spec_tail, step.contraction(id) == step.full) {
                        (Some(tail), false) => tail,
                        _ => &spec_full,
                    };
                    let piece = session.einsum(&[&a, &b], spec)?;
                    live += numel(piece.shape());
                    stats.peak_elements = stats.peak_elements.max(live + held);
                    pieces.push(piece);
                }
                stats.chunks += pieces.len();
                if pieces.len() == 1 {
                    let piece = pieces.pop().expect("one piece");
                    temps[step.out] = Some(piece);
                } else {
                    let refs: Vec<&EagerTensor> = pieces.iter().collect();
                    let joined = session.concatenate(&refs, step.out_axis as isize)?;
                    stats.peak_elements = stats.peak_elements.max(live + numel(joined.shape()));
                    // The pieces are dropped; `joined` takes their count.
                    temps[step.out] = Some(joined);
                }
                continue;
            }
        };
        live += numel(value.shape());
        stats.peak_elements = stats.peak_elements.max(live);
        temps[out] = Some(value);
    }
    let result = temps[program.result]
        .take()
        .ok_or_else(|| internal("the plan produced no result"))?;
    if result.shape() != program.output_shape.as_slice() {
        return Err(internal("the result has another shape than planned"));
    }
    Ok((result, stats))
}

#[cfg(test)]
mod tests;

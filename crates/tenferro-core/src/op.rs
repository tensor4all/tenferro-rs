//! Validated invocation entry and operation trait (K1–K5, K3a, K3b).

use crate::{
    engine::{Engine, EngineTarget, Execution},
    layout::Layout,
    target::{Coeff, Target, TargetMeta, TargetMode, TargetRecord, TargetState},
    tensor::{DType, Element, Tensor, TensorError},
};
use std::{
    any::TypeId,
    fmt::Debug,
    ops::{Deref, DerefMut},
    panic::{catch_unwind, AssertUnwindSafe},
};

/// Failure of validation or execution.
///
/// ```
/// use tenferro_core::op::Error;
/// assert_eq!(Error::Shape.to_string(), "invalid operation shape or arity");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Invalid inferred or supplied geometry.
    #[error("invalid operation shape or arity")]
    Shape,
    /// No kernel for this invocation.
    #[error("unsupported invocation")]
    Unsupported,
    /// The call belongs to a different op instance.
    #[error("validated call opened by a different op")]
    WrongOp,
    /// A kernel returned without a complete output.
    #[error("output was not completed")]
    Unwritten,
    /// A target layout is not injective or falls outside its storage.
    #[error("invalid target layout")]
    Layout,
    /// A fresh-only operation was requested on an initialized target.
    #[error("target is not fresh")]
    NotFresh,
    /// An initialized-only operation was requested on a fresh target.
    #[error("target is not initialized")]
    NotInitialised,
    /// Two destination or read spans overlap physically.
    #[error("target overlaps another operand")]
    Overlap,
    /// A combine coefficient is not representable in the output dtype.
    #[error("combine coefficient is not representable in the output dtype")]
    Coefficient,
    /// A submission token belongs to another target.
    #[error("submission token belongs to another target")]
    WrongTarget,
    /// A submission token belongs to an earlier target generation.
    #[error("submission token is stale")]
    StaleToken,
    /// A panic broke this engine; recovery is required.
    #[error("engine broken: {0}")]
    EngineBroken(String),
    /// The tensor cannot be constructed or mapped.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

/// Inferred dtype and shape of one output.
///
/// ```
/// use tenferro_core::{op::Meta, tensor::DType};
/// let meta = Meta { dtype: DType::F64, dims: vec![2, 3] };
/// assert_eq!(meta.dims, [2, 3]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Meta {
    /// Output dtype.
    pub dtype: DType,
    /// Output dimensions.
    pub dims: Vec<usize>,
}

/// Whether an operation can produce the requested destination directly.
///
/// ```
/// use tenferro_core::op::Support;
/// assert_ne!(Support::Native, Support::WithTemporary);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    /// The requested result is written without staging a full result.
    Native,
    /// The result needs a temporary for K4, the destination layout or O3.
    WithTemporary,
    /// The invocation is not supported on this target.
    Unsupported,
}

/// How an output may reuse an input's storage (S2, K4).
///
/// ```
/// use tenferro_core::op::AliasKind;
/// assert_eq!(AliasKind::SameLayout, AliasKind::SameLayout);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AliasKind {
    /// The output keeps the input's layout.
    SameLayout,
    /// The output relabels the input as a compact layout.
    CompactRelabel,
}

/// Declaration that an output may overwrite an input (S2).
///
/// ```
/// use tenferro_core::op::{Alias, AliasKind};
/// let alias = Alias { input: 0, output: 0, kind: AliasKind::SameLayout };
/// assert_eq!(alias.output, 0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Alias {
    /// Input operand index.
    pub input: usize,
    /// Output destination index.
    pub output: usize,
    /// Layout condition for reusing the input storage.
    pub kind: AliasKind,
}

/// An operation with validated host outputs.
///
/// ```
/// use tenferro_core::op::Op;
/// fn takes_op(_: &impl Op) {}
/// ```
pub trait Op: Debug + Send + Sync + 'static {
    /// Validates input metadata and infers every output dtype and shape.
    ///
    /// # Errors
    /// Returns [`Error::Shape`] or [`Error::Unsupported`] when the inputs do
    /// not satisfy this operation's arity, dtype, placement or shape rules.
    fn infer(&self, inputs: &[&Tensor]) -> Result<Vec<Meta>, Error>;
    /// Executes a validated invocation and completes every target.
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`] when the engine is unavailable, or any
    /// kernel error, including [`Error::Unwritten`] for an incomplete target.
    fn run(&self, call: Call<'_>) -> Result<(), Error>;

    /// Reports whether the complete invocation can write the requested
    /// destinations directly.
    ///
    /// The default stages only `Combine` requests, matching K4's fallback.
    ///
    /// ```
    /// use tenferro_core::op::{Op, Support};
    /// fn support(op: &impl Op, target: &tenferro_core::engine::EngineTarget) -> Support {
    ///     op.support(target, &[], &[])
    /// }
    /// ```
    fn support(&self, _target: &EngineTarget, _inputs: &[Meta], outputs: &[TargetMeta]) -> Support {
        if outputs
            .iter()
            .all(|output| matches!(output.mode, TargetMode::Overwrite))
        {
            Support::Native
        } else {
            Support::WithTemporary
        }
    }

    /// Declares outputs that may reuse an owned input's storage (S2).
    ///
    /// ```
    /// use tenferro_core::op::{Alias, Op};
    /// fn aliases(op: &impl Op) -> &[Alias] { op.aliases() }
    /// ```
    fn aliases(&self) -> &[Alias] {
        &[]
    }
}

/// A single-use invocation bound to the validated operation instance.
///
/// ```
/// use tenferro_core::op::Call;
/// fn takes_call(_: Call<'_>) {}
/// ```
pub struct Call<'a> {
    op: (TypeId, *const ()),
    engine: &'a mut Engine,
    inputs: &'a [&'a Tensor],
    targets: Targets<'a>,
}

/// Validated targets of one invocation.
///
/// ```
/// use tenferro_core::op::Targets;
/// fn count(targets: &Targets<'_>) -> usize { targets.len() }
/// ```
pub struct Targets<'a>(Vec<Target<'a>>);

impl<'a> Deref for Targets<'a> {
    type Target = [Target<'a>];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a> DerefMut for Targets<'a> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

fn identity<O: Op>(op: &O) -> (TypeId, *const ()) {
    (
        TypeId::of::<O>(),
        if size_of::<O>() == 0 {
            std::ptr::null()
        } else {
            std::ptr::from_ref(op).cast()
        },
    )
}

impl<'a> Call<'a> {
    /// Consumes the call, exposing its validated resources to the original op.
    ///
    /// # Errors
    /// Returns [`Error::WrongOp`] for a different op type or a different
    /// non-zero-sized instance.
    ///
    /// ```
    /// use tenferro_core::op::{Call, Error, Op};
    /// fn validate(call: Call<'_>, op: &impl Op) -> Result<(), Error> {
    ///     let (_, _, _) = call.open(op)?;
    ///     Ok(())
    /// }
    /// ```
    pub fn open(
        self,
        op: &impl Op,
    ) -> Result<(Execution<'a>, &'a [&'a Tensor], Targets<'a>), Error> {
        if self.op != identity(op) {
            return Err(Error::WrongOp);
        }
        Ok((Execution(self.engine), self.inputs, self.targets))
    }
}

/// Runs an op through the validated entry and publishes one fresh output.
///
/// # Errors
/// Rejects invalid metadata or storage and propagates execution failures.
///
/// ```
/// use tenferro_core::{engine::Engine, op::{apply, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: &Tensor) -> Result<Tensor, Error> {
///     apply(op, e, &[x])
/// }
/// ```
pub fn apply(op: &impl Op, engine: &mut Engine, inputs: &[&Tensor]) -> Result<Tensor, Error> {
    let metas = prepare(op, engine, inputs)?;
    if metas.len() != 1 {
        return Err(Error::Shape);
    }
    let mut outputs = invoke(op, engine, inputs, metas, None, &[])?;
    outputs.pop().ok_or(Error::Shape)
}

/// Runs an op through the validated entry with owned inputs, donating a
/// suitable input storage when S2 holds.
///
/// # Errors
/// Rejects invalid metadata or storage and propagates execution failures.
///
/// ```
/// use tenferro_core::{engine::Engine, op::{apply_owned, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: Tensor) -> Result<Tensor, Error> {
///     apply_owned(op, e, vec![x])
/// }
/// ```
pub fn apply_owned(
    op: &impl Op,
    engine: &mut Engine,
    inputs: Vec<Tensor>,
) -> Result<Tensor, Error> {
    let metas = {
        let refs: Vec<&Tensor> = inputs.iter().collect();
        prepare(op, engine, &refs)?
    };
    if metas.len() != 1 {
        return Err(Error::Shape);
    }
    if let Some(index) = donation_candidate(op, &inputs, &metas[0]) {
        return invoke_donated(op, engine, inputs, metas, index);
    }
    let refs: Vec<&Tensor> = inputs.iter().collect();
    let mut outputs = invoke(op, engine, &refs, metas, None, &[])?;
    outputs.pop().ok_or(Error::Shape)
}

fn donation_candidate(op: &impl Op, inputs: &[Tensor], meta: &Meta) -> Option<usize> {
    let compact = Layout::compact(&meta.dims).ok()?;
    for alias in op.aliases() {
        if alias.output != 0 {
            continue;
        }
        let Some(input) = inputs.get(alias.input) else {
            continue;
        };
        if input.dtype() != meta.dtype
            || input.layout() != &compact
            || input.is_read_only()
            || !input.writable_exclusive()
        {
            continue;
        }
        let identity = input.storage_identity();
        if inputs
            .iter()
            .enumerate()
            .any(|(index, other)| index != alias.input && other.storage_identity() == identity)
        {
            continue;
        }
        let Ok(span) = input.layout().span() else {
            continue;
        };
        if span.end > input.backing_len() {
            continue;
        }
        return Some(alias.input);
    }
    None
}

fn invoke_donated(
    op: &impl Op,
    engine: &mut Engine,
    mut inputs: Vec<Tensor>,
    metas: Vec<Meta>,
    index: usize,
) -> Result<Tensor, Error> {
    let _ = metas.into_iter().next().ok_or(Error::Shape)?;
    let borrowed = inputs[index].borrowed_storage()?;
    let layout = inputs[index].layout().clone();
    let dtype = inputs[index].dtype();
    let borrowed_tensor = Tensor::from_block(layout.clone(), dtype, borrowed);
    let original = std::mem::replace(&mut inputs[index], borrowed_tensor);
    let (block, _, _) = original.into_parts();
    let mut records = vec![TargetRecord::donated(dtype, layout, block)];
    let input_refs: Vec<&Tensor> = inputs.iter().collect();
    let outcome = {
        let call = Call {
            op: identity(op),
            engine,
            inputs: &input_refs,
            targets: Targets(vec![Target::fresh(&mut records[0])]),
        };
        catch_unwind(AssertUnwindSafe(|| op.run(call)))
    };
    match outcome {
        Ok(result) => result?,
        Err(payload) => {
            let cause = panic_cause(payload.as_ref());
            engine.broken = Some(cause.clone());
            return Err(Error::EngineBroken(cause));
        }
    }
    let record = records.pop().ok_or(Error::Shape)?;
    if !record.written {
        return Err(Error::Unwritten);
    }
    let block = record.block.ok_or(Error::Unwritten)?;
    Ok(Tensor::from_block(record.layout, record.dtype, block))
}

fn panic_cause(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("non-string kernel panic")
        .to_owned()
}

/// Runs an op through the validated entry and publishes every fresh output.
///
/// # Errors
/// Rejects invalid metadata or storage and propagates execution failures.
///
/// ```
/// use tenferro_core::{engine::Engine, op::{apply_outputs, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: &Tensor) -> Result<Vec<Tensor>, Error> {
///     apply_outputs(op, e, &[x])
/// }
/// ```
pub fn apply_outputs(
    op: &impl Op,
    engine: &mut Engine,
    inputs: &[&Tensor],
) -> Result<Vec<Tensor>, Error> {
    let metas = prepare(op, engine, inputs)?;
    invoke(op, engine, inputs, metas, None, &[])
}

/// Runs an op into caller destinations, overwriting every output.
///
/// # Errors
/// Rejects invalid metadata, shapes, overlapping targets, shared or read-only
/// storage, and propagates execution failures.
///
/// ```
/// use tenferro_core::{engine::Engine, op::{run_into, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: &Tensor, y: &mut Tensor) -> Result<(), Error> {
///     run_into(op, e, &[x], std::slice::from_mut(y))
/// }
/// ```
pub fn run_into(
    op: &impl Op,
    engine: &mut Engine,
    inputs: &[&Tensor],
    outputs: &mut [Tensor],
) -> Result<(), Error> {
    let metas = prepare(op, engine, inputs)?;
    let modes = vec![TargetMode::Overwrite; outputs.len()];
    invoke(op, engine, inputs, metas, Some(outputs), &modes)?;
    Ok(())
}

/// Runs an op into caller destinations with explicit target modes.
///
/// # Errors
/// Rejects invalid metadata, shapes, modes, overlapping targets, shared or
/// read-only storage, and propagates execution failures.
///
/// ```
/// use tenferro_core::{engine::Engine, op::{run_into_with_modes, Error, Op}, tensor::Tensor, target::TargetMode};
/// fn run(op: &impl Op, e: &mut Engine, x: &Tensor, y: &mut Tensor) -> Result<(), Error> {
///     run_into_with_modes(op, e, &[x], std::slice::from_mut(y), &[TargetMode::Overwrite])
/// }
/// ```
pub fn run_into_with_modes(
    op: &impl Op,
    engine: &mut Engine,
    inputs: &[&Tensor],
    outputs: &mut [Tensor],
    modes: &[TargetMode],
) -> Result<(), Error> {
    if modes.len() != outputs.len() {
        return Err(Error::Shape);
    }
    if modes
        .iter()
        .all(|mode| matches!(mode, TargetMode::Overwrite))
    {
        return run_into(op, engine, inputs, outputs);
    }
    let metas = prepare(op, engine, inputs)?;
    invoke(op, engine, inputs, metas, Some(outputs), modes)?;
    Ok(())
}

fn prepare(op: &impl Op, engine: &Engine, inputs: &[&Tensor]) -> Result<Vec<Meta>, Error> {
    if let Some(cause) = &engine.broken {
        return Err(Error::EngineBroken(cause.clone()));
    }
    for input in inputs {
        input.map()?;
    }
    let metas = op.infer(inputs)?;
    for meta in &metas {
        Layout::compact(&meta.dims).map_err(TensorError::from)?;
    }
    Ok(metas)
}

fn validate_destination(meta: &Meta, dest: &Tensor, mode: TargetMode) -> Result<(), Error> {
    if dest.dtype() != meta.dtype {
        return Err(TensorError::DType.into());
    }
    if dest.layout().dims() != meta.dims.as_slice() {
        return Err(Error::Shape);
    }
    if !dest.layout().is_injective() {
        return Err(Error::Layout);
    }
    let span = dest.layout().span().map_err(TensorError::from)?;
    if span.end > dest.backing_len() {
        return Err(Error::Layout);
    }
    match mode {
        TargetMode::Overwrite => {}
        TargetMode::Combine { alpha, beta } => {
            alpha.validate(dest.dtype())?;
            beta.validate(dest.dtype())?;
        }
    }
    if dest.is_read_only() {
        return Err(TensorError::ReadOnly.into());
    }
    if !dest.writable_exclusive() {
        return Err(TensorError::SharedStorage.into());
    }
    Ok(())
}

fn ranges_overlap(a: &std::ops::Range<usize>, b: &std::ops::Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

fn validate_overlaps(inputs: &[&Tensor], destinations: &[&Tensor]) -> Result<(), Error> {
    let mut spans = Vec::with_capacity(inputs.len() + destinations.len());
    for input in inputs {
        let span = input.layout().span().map_err(TensorError::from)?;
        spans.push((input.storage_identity(), span, false));
    }
    for dest in destinations {
        let span = dest.layout().span().map_err(TensorError::from)?;
        spans.push((dest.storage_identity(), span, true));
    }
    for i in 0..spans.len() {
        for j in (i + 1)..spans.len() {
            let (id_a, span_a, dest_a) = &spans[i];
            let (id_b, span_b, dest_b) = &spans[j];
            if id_a == id_b && (*dest_a || *dest_b) && ranges_overlap(span_a, span_b) {
                return Err(Error::Overlap);
            }
        }
    }
    Ok(())
}

fn invoke(
    op: &impl Op,
    engine: &mut Engine,
    inputs: &[&Tensor],
    metas: Vec<Meta>,
    mut outputs: Option<&mut [Tensor]>,
    modes: &[TargetMode],
) -> Result<Vec<Tensor>, Error> {
    let fresh_only = outputs.is_none();
    if fresh_only && !modes.is_empty() {
        return Err(Error::Shape);
    }
    let count = metas.len();
    let input_metas: Vec<Meta> = inputs
        .iter()
        .map(|input| Meta {
            dtype: input.dtype(),
            dims: input.layout().dims().to_vec(),
        })
        .collect();
    let mut target_metas = Vec::with_capacity(count);
    match &outputs {
        None => {
            for meta in &metas {
                let layout = Layout::compact(&meta.dims).map_err(TensorError::from)?;
                target_metas.push(TargetMeta {
                    dtype: meta.dtype,
                    layout,
                    mode: TargetMode::Overwrite,
                });
            }
        }
        Some(outputs) => {
            if outputs.len() != count || modes.len() != count {
                return Err(Error::Shape);
            }
            for ((meta, dest), &mode) in metas.iter().zip(outputs.iter()).zip(modes) {
                validate_destination(meta, dest, mode)?;
            }
            let refs: Vec<&Tensor> = outputs.iter().collect();
            validate_overlaps(inputs, &refs)?;
            for ((meta, dest), &mode) in metas.iter().zip(outputs.iter()).zip(modes) {
                target_metas.push(TargetMeta {
                    dtype: meta.dtype,
                    layout: dest.layout().clone(),
                    mode,
                });
            }
        }
    }
    let support = op.support(&engine.engine_target(), &input_metas, &target_metas);
    if matches!(support, Support::Unsupported) {
        return Err(Error::Unsupported);
    }

    let pool = engine.pool.clone();
    let mut records = Vec::with_capacity(count);
    match &outputs {
        None => {
            for meta in &metas {
                let layout = Layout::compact(&meta.dims).map_err(TensorError::from)?;
                records.push(TargetRecord::fresh(meta.dtype, layout, pool.clone())?);
            }
        }
        Some(outputs) => {
            for ((meta, dest), &mode) in metas.iter().zip(outputs.iter()).zip(modes) {
                let state = match (mode, support) {
                    (TargetMode::Overwrite, Support::Native) => TargetState::Overwrite,
                    (TargetMode::Overwrite, Support::WithTemporary) => TargetState::StagedOverwrite,
                    (TargetMode::Combine { alpha, beta }, Support::Native) => {
                        TargetState::NativeCombine { alpha, beta }
                    }
                    (TargetMode::Combine { alpha, beta }, Support::WithTemporary) => {
                        TargetState::Combine { alpha, beta }
                    }
                    (_, Support::Unsupported) => unreachable!("checked above"),
                };
                match state {
                    TargetState::Overwrite | TargetState::NativeCombine { .. } => {
                        records.push(TargetRecord::caller(
                            meta.dtype,
                            dest.layout().clone(),
                            state,
                            pool.clone(),
                        ));
                    }
                    TargetState::StagedOverwrite | TargetState::Combine { .. } => {
                        let layout = Layout::compact(&meta.dims).map_err(TensorError::from)?;
                        let mut record = TargetRecord::fresh(meta.dtype, layout, pool.clone())?;
                        record.state = state;
                        records.push(record);
                    }
                    TargetState::Fresh => unreachable!("fresh state is built below"),
                }
            }
        }
    }

    let mut targets = Vec::with_capacity(count);
    match &mut outputs {
        None => {
            for record in records.iter_mut() {
                targets.push(Target::fresh(record));
            }
        }
        Some(outputs) => {
            let mut slot_iter = records.iter_mut();
            let mut out_iter = outputs.iter_mut();
            for &mode in modes {
                let record = slot_iter.next().expect("record count matches modes");
                let out = out_iter.next().expect("output count matches modes");
                match (mode, support) {
                    (_, Support::Native) => targets.push(Target::overwrite(record, out)),
                    _ => targets.push(Target::fresh(record)),
                }
            }
        }
    }

    let call = Call {
        op: identity(op),
        engine,
        inputs,
        targets: Targets(targets),
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| op.run(call)));
    match outcome {
        Ok(result) => result?,
        Err(payload) => {
            let cause = panic_cause(payload.as_ref());
            engine.broken = Some(cause.clone());
            return Err(Error::EngineBroken(cause));
        }
    }
    for record in &records {
        if !record.written {
            return Err(Error::Unwritten);
        }
    }
    let mut results = Vec::with_capacity(count);
    for (index, record) in records.into_iter().enumerate() {
        match record.state {
            TargetState::Fresh => {
                let block = record.block.ok_or(Error::Unwritten)?;
                results.push(Tensor::from_block(record.layout, record.dtype, block));
            }
            TargetState::Overwrite | TargetState::NativeCombine { .. } => {}
            TargetState::StagedOverwrite => {
                let block = record.block.ok_or(Error::Unwritten)?;
                let temp = Tensor::from_block(record.layout, record.dtype, block);
                let dest = outputs
                    .as_mut()
                    .and_then(|outputs| outputs.get_mut(index))
                    .ok_or(Error::Shape)?;
                copy_into(dest, &temp)?;
            }
            TargetState::Combine { alpha, beta } => {
                let block = record.block.ok_or(Error::Unwritten)?;
                let temp = Tensor::from_block(record.layout, record.dtype, block);
                let dest = outputs
                    .as_mut()
                    .and_then(|outputs| outputs.get_mut(index))
                    .ok_or(Error::Shape)?;
                combine_into(dest, &temp, alpha, beta)?;
            }
        }
    }
    Ok(results)
}

fn copy_into(dest: &mut Tensor, temp: &Tensor) -> Result<(), Error> {
    let layout = dest.layout().clone();
    let count = layout.element_count().expect("validated layout");
    match dest.dtype() {
        DType::F32 => copy_typed::<f32>(dest, temp, &layout, count),
        DType::F64 => copy_typed::<f64>(dest, temp, &layout, count),
        DType::I32 => copy_typed::<i32>(dest, temp, &layout, count),
        DType::I64 => copy_typed::<i64>(dest, temp, &layout, count),
        DType::Bool => copy_typed::<bool>(dest, temp, &layout, count),
        DType::C32 => copy_typed::<num_complex::Complex32>(dest, temp, &layout, count),
        DType::C64 => copy_typed::<num_complex::Complex64>(dest, temp, &layout, count),
    }
}

fn copy_typed<T: Element>(
    dest: &mut Tensor,
    temp: &Tensor,
    dest_layout: &Layout,
    count: usize,
) -> Result<(), Error> {
    let dest_slice = dest.writable_slice_mut::<T>()?;
    let guard = temp.map()?;
    let view = guard.host::<T>()?;
    let temp_data = view.data();
    let temp_layout = temp.layout().clone();
    for linear in 0..count {
        let d = dest_layout.offset_at(linear).map_err(TensorError::from)? as usize;
        let s = temp_layout.offset_at(linear).map_err(TensorError::from)? as usize;
        dest_slice[d] = temp_data[s];
    }
    Ok(())
}

fn combine_into(dest: &mut Tensor, temp: &Tensor, alpha: Coeff, beta: Coeff) -> Result<(), Error> {
    let layout = dest.layout().clone();
    let count = layout.element_count().expect("validated layout");
    match dest.dtype() {
        DType::F32 => {
            combine_typed::<f32>(dest, temp, &layout, count, alpha.re as f32, beta.re as f32)
        }
        DType::F64 => combine_typed::<f64>(dest, temp, &layout, count, alpha.re, beta.re),
        DType::C32 => combine_typed::<num_complex::Complex32>(
            dest,
            temp,
            &layout,
            count,
            num_complex::Complex32 {
                re: alpha.re as f32,
                im: alpha.im as f32,
            },
            num_complex::Complex32 {
                re: beta.re as f32,
                im: beta.im as f32,
            },
        ),
        DType::C64 => combine_typed::<num_complex::Complex64>(
            dest,
            temp,
            &layout,
            count,
            num_complex::Complex64 {
                re: alpha.re,
                im: alpha.im,
            },
            num_complex::Complex64 {
                re: beta.re,
                im: beta.im,
            },
        ),
        _ => Err(Error::Unsupported),
    }
}

trait CombineElement: Element {
    fn scale(new: Self, alpha: Self) -> Self;
    fn combine(new: Self, old: Self, alpha: Self, beta: Self) -> Self;
    fn is_zero(self) -> bool;
}

macro_rules! real_combine {
    ($($t:ty),*) => {$(
        impl CombineElement for $t {
            fn scale(new: Self, alpha: Self) -> Self { alpha * new }
            fn combine(new: Self, old: Self, alpha: Self, beta: Self) -> Self {
                alpha * new + beta * old
            }
            fn is_zero(self) -> bool { self == 0.0 }
        }
    )*};
}
real_combine!(f32, f64);

macro_rules! complex_combine {
    ($($t:ty),*) => {$(
        impl CombineElement for $t {
            fn scale(new: Self, alpha: Self) -> Self { alpha * new }
            fn combine(new: Self, old: Self, alpha: Self, beta: Self) -> Self {
                alpha * new + beta * old
            }
            fn is_zero(self) -> bool { self.re == 0.0 && self.im == 0.0 }
        }
    )*};
}
complex_combine!(num_complex::Complex32, num_complex::Complex64);

fn combine_typed<T: CombineElement>(
    dest: &mut Tensor,
    temp: &Tensor,
    dest_layout: &Layout,
    count: usize,
    alpha: T,
    beta: T,
) -> Result<(), Error> {
    let dest_slice = dest.writable_slice_mut::<T>()?;
    let guard = temp.map()?;
    let view = guard.host::<T>()?;
    let temp_data = view.data();
    let temp_layout = temp.layout().clone();
    let beta_zero = beta.is_zero();
    for linear in 0..count {
        let d = dest_layout.offset_at(linear).map_err(TensorError::from)? as usize;
        let s = temp_layout.offset_at(linear).map_err(TensorError::from)? as usize;
        let new = temp_data[s];
        dest_slice[d] = if beta_zero {
            T::scale(new, alpha)
        } else {
            T::combine(new, dest_slice[d], alpha, beta)
        };
    }
    Ok(())
}

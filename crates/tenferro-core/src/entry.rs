//! The one validated invocation (K1) and the public calls that build it.

use std::{
    fmt, mem,
    panic::{catch_unwind, AssertUnwindSafe},
};

use crate::{
    engine::Engine,
    error::{panic_cause, Error},
    inline::{InlineVec, Slots},
    layout::Layout,
    op::{Alias, Call, Combine, Extent, Meta, Metas, Op, Operand, Shapes, Support},
    storage::{Reach, Storage},
    target::{Origin, Target, TargetMeta, TargetMode, TargetState},
    tensor::{DType, Rk, Tensor, TensorError, Ty, View},
};

/// An operand of a call: a borrowed tensor or view, or an owned tensor.
///
/// An owned tensor is consumed. An output that the op declares as an alias
/// takes over its storage if nobody else holds it (S2).
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::Input, tensor::Tensor};
/// let x = Tensor::new([1], &[1.0])?;
/// let _borrowed = Input::from(&x).conj();
/// let _consumed = Input::from(x);
/// # Ok::<(), tenferro_core::tensor::TensorError>(())
/// ```
pub struct Input<'a> {
    source: Source<'a>,
    conj: bool,
    /// The output that took the storage of an owned tensor.
    taken_by: Option<usize>,
}

// INVARIANT: the owned tensor stays on the stack, because a box would allocate
// in every call; `Input` lives only as long as the call.
#[allow(clippy::large_enum_variant)]
enum Source<'a> {
    Read(View<'a>),
    Owned(Tensor),
}

/// The operands of an op that has none.
///
/// # Examples
///
/// ```
/// use tenferro_core::{engine::Engine, op::{apply, Error, Op, NO_INPUTS}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine) -> Result<Tensor, Error> { apply(op, e, NO_INPUTS) }
/// ```
pub const NO_INPUTS: [Input<'static>; 0] = [];

impl Input<'_> {
    /// The operand's complex conjugate. Nothing is computed here: the kernel
    /// receives the flag.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Engine, op::{apply, Error, Input, Op}, tensor::Tensor};
    /// fn run(op: &impl Op, e: &mut Engine, x: &Tensor) -> Result<Tensor, Error> {
    ///     apply(op, e, [Input::from(x).conj()])
    /// }
    /// ```
    #[must_use = "use the returned operand: `let x = x.conj();`"]
    #[inline]
    pub fn conj(mut self) -> Self {
        self.conj = !self.conj;
        self
    }

    #[inline]
    fn tensor(&self) -> &Tensor {
        match &self.source {
            Source::Read(view) => view.tensor(),
            Source::Owned(tensor) => tensor,
        }
    }

    #[inline]
    fn operand(&self) -> Operand<'_> {
        let view = self.tensor().view();
        // Conjugating anything else changes nothing.
        let conj =
            self.conj && matches!(view.dtype(), DType::C32 | DType::C64 | DType::External(_));
        match self.taken_by {
            Some(output) => Operand::InTarget { output, conj },
            None => Operand::Read { view, conj },
        }
    }
}

impl<'a> From<View<'a>> for Input<'a> {
    #[inline]
    fn from(view: View<'a>) -> Self {
        Self {
            source: Source::Read(view),
            conj: false,
            taken_by: None,
        }
    }
}

impl<'a, D: Ty, R: Rk> From<&'a Tensor<D, R>> for Input<'a> {
    #[inline]
    fn from(tensor: &'a Tensor<D, R>) -> Self {
        tensor.view().into()
    }
}

impl<'a, D: Ty, R: Rk> From<&&'a Tensor<D, R>> for Input<'a> {
    #[inline]
    fn from(tensor: &&'a Tensor<D, R>) -> Self {
        tensor.view().into()
    }
}

impl<D: Ty, R: Rk> From<Tensor<D, R>> for Input<'_> {
    #[inline]
    fn from(tensor: Tensor<D, R>) -> Self {
        Self {
            source: Source::Owned(tensor.into_dyn()),
            conj: false,
            taken_by: None,
        }
    }
}

impl fmt::Debug for Input<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Input")
            .field("tensor", self.tensor())
            .field("owned", &matches!(self.source, Source::Owned(_)))
            .field("conj", &self.conj)
            .finish()
    }
}

/// Runs an op with one output and returns the output.
///
/// # Errors
/// Returns [`Error::Shape`] if the op does not have exactly one output, and
/// otherwise the errors of [`apply_outputs`].
///
/// # Examples
///
/// ```
/// use tenferro_core::{engine::Engine, op::{apply, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: Tensor) -> Result<Tensor, Error> {
///     let y = apply(op, e, [&x])?;
///     drop(y);
///     apply(op, e, [x]) // consumes `x` and may reuse its storage
/// }
/// ```
#[inline]
pub fn apply<'x, I>(op: &impl Op, engine: &mut Engine, inputs: I) -> Result<Tensor, Error>
where
    I: IntoIterator<Item: Into<Input<'x>>>,
{
    // The output is built in the place of the result.
    let mut result = Ok(Tensor::vacant(DType::F64));
    if let Ok(place) = &mut result {
        let mut inputs = collect(inputs);
        if let Err(error) = invoke(op, engine, &mut inputs, Request::One, &mut One(place)) {
            result = Err(error);
        }
    }
    result
}

/// Runs an op and returns all outputs.
///
/// # Errors
/// Returns [`Error::Shape`] or [`Error::Unsupported`] if the op refuses the
/// operands, [`Error::Placement`], [`Error::Domain`] or
/// [`Error::Quarantined`] for an operand that the engine cannot use,
/// [`Error::Unwritten`] if the kernel leaves an output incomplete, and errors
/// of the kernel. A panic in the kernel is [`Error::EngineBroken`], and so is
/// every call until [`Engine::recover`].
///
/// # Examples
///
/// ```
/// use tenferro_core::{engine::Engine, op::{apply_outputs, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: &Tensor) -> Result<Vec<Tensor>, Error> {
///     apply_outputs(op, e, [x])
/// }
/// ```
pub fn apply_outputs<'x, I>(
    op: &impl Op,
    engine: &mut Engine,
    inputs: I,
) -> Result<Vec<Tensor>, Error>
where
    I: IntoIterator<Item: Into<Input<'x>>>,
{
    // The outputs are built in the allocation of the result.
    let mut outputs = Vec::new();
    invoke(op, engine, &mut collect(inputs), Request::All, &mut outputs)?;
    Ok(outputs)
}

/// Runs an op into the caller's tensors, which it overwrites.
///
/// A rejected invocation leaves every destination unchanged. After a kernel
/// error the destinations are initialised but unspecified (K5).
///
/// # Errors
/// As for [`apply_outputs`]. In addition [`Error::Shape`],
/// [`Error::Layout`], [`Error::Overlap`] or a [`TensorError`] (dtype, shared
/// or read-only storage) if a destination cannot take its output.
///
/// # Examples
///
/// ```
/// use tenferro_core::{engine::Engine, op::{run_into, Error, Op}, tensor::Tensor};
/// fn run(op: &impl Op, e: &mut Engine, x: &Tensor, y: &mut Tensor) -> Result<(), Error> {
///     run_into(op, e, [x], std::slice::from_mut(y))
/// }
/// ```
pub fn run_into<'x, I>(
    op: &impl Op,
    engine: &mut Engine,
    inputs: I,
    outputs: &mut [Tensor],
) -> Result<(), Error>
where
    I: IntoIterator<Item: Into<Input<'x>>>,
{
    let request = Request::Into {
        outputs,
        modes: None,
    };
    invoke(
        op,
        engine,
        &mut collect(inputs),
        request,
        &mut Outputs::new(),
    )
}

/// Runs an op into the caller's tensors with one update mode per output (K4).
///
/// # Errors
/// As for [`run_into`], and [`Error::Coefficient`] for a coefficient that the
/// output dtype cannot represent.
///
/// # Examples
///
/// ```
/// use tenferro_core::{engine::Engine, op::{run_into_with_modes, Error, Op}};
/// use tenferro_core::{target::{Coeff, TargetMode}, tensor::Tensor};
/// fn add(op: &impl Op, e: &mut Engine, x: &Tensor, y: &mut Tensor) -> Result<(), Error> {
///     let mode = TargetMode::Combine { alpha: Coeff::real(1.0), beta: Coeff::real(1.0) };
///     run_into_with_modes(op, e, [x], std::slice::from_mut(y), &[mode])
/// }
/// ```
pub fn run_into_with_modes<'x, I>(
    op: &impl Op,
    engine: &mut Engine,
    inputs: I,
    outputs: &mut [Tensor],
    modes: &[TargetMode],
) -> Result<(), Error>
where
    I: IntoIterator<Item: Into<Input<'x>>>,
{
    let request = Request::Into {
        outputs,
        modes: Some(modes),
    };
    invoke(
        op,
        engine,
        &mut collect(inputs),
        request,
        &mut Outputs::new(),
    )
}

type Inputs<'a> = InlineVec<Input<'a>, 4>;
type Outputs = InlineVec<Tensor, 4>;

/// Where the entry builds the outputs that it allocates. They are large, so
/// each one is completed where it stays.
trait Places {
    /// Makes room for `count` outputs.
    fn reserve(&mut self, _count: usize) {}
    /// Adds an output without extents and storage.
    fn add(&mut self, dtype: DType) -> &mut Tensor;
    /// All outputs that were added.
    fn all(&mut self) -> &mut [Tensor];
}

impl Places for Outputs {
    #[inline]
    fn add(&mut self, dtype: DType) -> &mut Tensor {
        self.push_with(|| Tensor::vacant(dtype))
    }

    #[inline]
    fn all(&mut self) -> &mut [Tensor] {
        self
    }
}

/// The result of [`Request::All`].
impl Places for Vec<Tensor> {
    #[inline]
    fn reserve(&mut self, count: usize) {
        self.reserve_exact(count);
    }

    #[inline]
    fn add(&mut self, dtype: DType) -> &mut Tensor {
        let index = self.len();
        self.reserve(1);
        // `push` would build the tensor elsewhere and copy it.
        self.spare_capacity_mut()[0].write(Tensor::vacant(dtype));
        // SAFETY: the element at `index` was just written, within the capacity.
        unsafe { self.set_len(index + 1) };
        &mut self[index]
    }

    #[inline]
    fn all(&mut self) -> &mut [Tensor] {
        self
    }
}

/// The vacant place of a single result, for [`Request::One`].
struct One<'a>(&'a mut Tensor);

impl Places for One<'_> {
    #[inline]
    fn add(&mut self, dtype: DType) -> &mut Tensor {
        self.0.set_vacant_dtype(dtype);
        self.0
    }

    #[inline]
    fn all(&mut self) -> &mut [Tensor] {
        std::slice::from_mut(self.0)
    }
}

#[inline]
fn collect<'x>(inputs: impl IntoIterator<Item: Into<Input<'x>>>) -> Inputs<'x> {
    let mut collected = Inputs::new();
    for input in inputs {
        collected.push(input.into());
    }
    collected
}

/// Where the results go.
enum Request<'a> {
    /// One fresh output.
    One,
    /// All outputs, fresh.
    All,
    /// The caller's tensors; `None` overwrites all of them.
    Into {
        outputs: &'a mut [Tensor],
        modes: Option<&'a [TargetMode]>,
    },
}

/// Mode of output `index` once the number of modes has been checked.
#[inline]
fn mode_of(modes: Option<&[TargetMode]>, index: usize) -> TargetMode {
    modes.map_or(TargetMode::Overwrite, |modes| modes[index])
}

/// K1: validates, chooses storage, runs the kernel once and publishes.
///
/// `places` receives the outputs that the entry allocates. They are built in
/// place there: first the layout, then the storage, then the elements.
#[inline]
fn invoke<O: Op>(
    op: &O,
    engine: &mut Engine,
    inputs: &mut [Input<'_>],
    mut request: Request<'_>,
    places: &mut impl Places,
) -> Result<(), Error> {
    engine.check_usable()?;
    let mut x = InlineVec::<Meta, 4>::new();
    for input in &*inputs {
        engine.check_access(input.tensor())?;
        x.push_with(|| input.tensor().meta());
    }
    let mut y = Metas::new();
    let mut shapes = Shapes::new();
    op.infer(&mut shapes, &x, &mut y)?;
    // O3: while an actual shape can still be refused, no destination of the
    // call may change, so all of them are staged.
    let open = y.iter().any(|y| y.extent != Extent::Exact);
    if !open && !shapes.guards().is_empty() {
        // A recorded guard has a symbolic side, and exact outputs give it no
        // value later: nothing will ever decide it.
        return Err(Error::Shape);
    }

    let support = match &request {
        Request::Into { outputs, modes } => {
            validate_destinations(engine, inputs, &y, outputs, *modes)?;
            let layouts = outputs.iter().map(|output| Some(output.layout()));
            support_of(op, engine, &x, &y, layouts, *modes)?
        }
        Request::One if y.len() != 1 => return Err(Error::Shape),
        Request::One | Request::All => {
            places.reserve(y.len());
            for meta in y.iter() {
                vacant(places, meta)?;
            }
            let layouts =
                places.all().iter().zip(y.iter()).map(|(output, meta)| {
                    (meta.extent != Extent::Deferred).then_some(output.layout())
                });
            support_of(op, engine, &x, &y, layouts, None)?
        }
    };

    let mut states = Slots::<TargetState, 4>::new();
    let mut targets = Slots::<Target<'_>, 4>::new();
    let direct = support == Support::Native && !open;
    let staged = !direct && matches!(request, Request::Into { .. });
    match &mut request {
        Request::Into { outputs, modes } if !staged => {
            for (index, meta) in y.iter().enumerate() {
                let mode = mode_of(*modes, index);
                states.push(TargetState::new(Origin::Caller, mode, meta.extent));
            }
            for ((output, state), meta) in outputs.iter_mut().zip(&mut *states).zip(y.iter()) {
                targets.push(Target::new(output, state, meta));
            }
        }
        _ => {
            if staged {
                if !engine.target().can_combine() {
                    return Err(Error::Unsupported);
                }
                for meta in y.iter() {
                    vacant(places, meta)?;
                }
            }
            let fresh = places.all();
            let first_touch_depth = op.first_touch_depth(&x);
            for meta in y.iter() {
                let mode = TargetMode::Overwrite;
                states.push(TargetState::new(Origin::Fresh, mode, meta.extent));
            }
            if !staged {
                donate(op, inputs, &y, fresh, &mut states)?;
            }
            for ((output, state), meta) in fresh.iter_mut().zip(&mut *states).zip(y.iter()) {
                let deferred = meta.extent == Extent::Deferred;
                let external = matches!(meta.dtype, DType::External(_));
                if output.storage().is_vacant() && !deferred && !external {
                    let count = output.layout().element_count();
                    *output.storage_mut() =
                        engine.allocate(meta.dtype, count, first_touch_depth)?;
                }
                targets.push(Target::new(output, state, meta));
            }
        }
    }

    let mut operands = Slots::<Operand<'_>, 4>::new();
    for input in &*inputs {
        operands.push(input.operand());
    }
    let mut result = Ok(());
    // The closure captures references only and returns nothing, so no record
    // is copied on the way in or out.
    let (out, lent) = (&mut result, &mut *engine);
    let (operands, targets) = (&*operands, &mut *targets);
    let unwound = catch_unwind(AssertUnwindSafe(move || {
        // Moved, not reborrowed: the call lives as long as its parts.
        let (lent, targets) = (lent, targets);
        // Only an error is stored; an `Ok` would copy the whole `Result`.
        if let Err(error) = op.run(Call::new(op, lent, operands, targets)) {
            *out = Err(error);
        }
    }));
    if let Err(panic) = unwound {
        return Err(engine.break_with(panic_cause(panic)));
    }
    // A nested call may have broken the engine although this op went on.
    engine.check_usable()?;
    result?;
    if !states.iter().all(|state| state.written) {
        return Err(Error::Unwritten);
    }
    let fresh = places.all();
    for output in fresh.iter_mut() {
        // SAFETY (K2, S6): the kernel declared every logical element written,
        // and a fresh output is compact, so its span has no other elements.
        unsafe { output.set_readable() };
    }
    if !open && !staged {
        return Ok(());
    }
    let mut destinations = match request {
        Request::Into { outputs, modes } => Some((outputs, modes)),
        Request::One | Request::All => None,
    };
    if open {
        let requested = destinations
            .as_ref()
            .map(|(outputs, modes)| (&**outputs, *modes));
        accept_actual(op, engine, &x, &y, &shapes, fresh, requested)?;
    }
    match &mut destinations {
        Some((outputs, modes)) => commit_staged(engine, &y, fresh, outputs, *modes),
        None => Ok(()),
    }
}

/// O3: decides again, for the actual shapes, what was provisional while some
/// extents were open. All outputs are accepted, or no caller byte changes.
#[cold]
fn accept_actual(
    op: &impl Op,
    engine: &Engine,
    x: &[Meta],
    y: &[Meta],
    shapes: &Shapes,
    fresh: &[Tensor],
    destinations: Option<(&[Tensor], Option<&[TargetMode]>)>,
) -> Result<(), Error> {
    let deferred = y.iter().zip(fresh);
    shapes.check_actual(
        deferred
            .filter(|(meta, _)| meta.extent == Extent::Deferred)
            .flat_map(|(meta, output)| {
                let actual = output.layout().dims().iter().copied();
                meta.dims.iter().copied().zip(actual)
            }),
    )?;
    let mut actual = Metas::new();
    for output in fresh {
        actual.push(output.meta());
    }
    let (written, modes) = destinations.unwrap_or((fresh, None));
    let mut shaped = written.iter().zip(actual.iter());
    if !shaped.all(|(output, meta)| meta.dims.is(output.layout().dims())) {
        return Err(Error::Shape);
    }
    let layouts = written.iter().map(|output| Some(output.layout()));
    support_of(op, engine, x, &actual, layouts, modes).map(|_| ())
}

/// Adds an output with its layout but without storage. A deferred output has
/// zero extents until the kernel allocates it.
#[inline(always)]
fn vacant(places: &mut impl Places, meta: &Meta) -> Result<(), Error> {
    let dims = &*meta.dims;
    let known = meta.extent != Extent::Deferred;
    if known && dims.iter().any(|dim| dim.concrete().is_none()) {
        return Err(Error::Shape);
    }
    let extent = |axis: usize| dims[axis].concrete().filter(|_| known).unwrap_or(0);
    places
        .add(meta.dtype)
        .layout_mut()
        .set_compact(dims.len(), extent)
        .map_err(TensorError::from)?;
    Ok(())
}

/// Asks the op, once per call on the warm path.
#[inline(always)]
fn support_of<'a>(
    op: &impl Op,
    engine: &Engine,
    x: &[Meta],
    y: &'a [Meta],
    layouts: impl Iterator<Item = Option<&'a Layout>>,
    modes: Option<&[TargetMode]>,
) -> Result<Support, Error> {
    let mut request = Slots::<TargetMeta<'_>, 4>::new();
    for (index, (meta, layout)) in y.iter().zip(layouts).enumerate() {
        request.push(TargetMeta {
            meta,
            layout,
            mode: mode_of(modes, index),
            placement: engine.target().placement(),
        });
    }
    match op.support(engine.target(), x, &request) {
        Support::Unsupported => Err(Error::Unsupported),
        support => Ok(support),
    }
}

/// Whether a destination of extents `dims` can still receive the output.
fn may_have_extents(meta: &Meta, dims: &[usize]) -> bool {
    match meta.extent {
        Extent::Exact => meta.dims.is(dims),
        Extent::Bounded => {
            let fits = |(cap, &dim): (&crate::op::Dim, _)| cap.concrete().is_some_and(|c| dim <= c);
            meta.dims.len() == dims.len() && meta.dims.iter().zip(dims).all(fits)
        }
        Extent::Deferred => {
            let agrees = |(known, &dim): (&crate::op::Dim, _)| {
                known.concrete().is_none_or(|known| dim == known)
            };
            meta.dims.len() == dims.len() && meta.dims.iter().zip(dims).all(agrees)
        }
    }
}

/// K3, K3b: everything that can refuse a caller destination, before any byte
/// of any of them changes.
fn validate_destinations(
    engine: &Engine,
    inputs: &[Input<'_>],
    y: &[Meta],
    outputs: &[Tensor],
    modes: Option<&[TargetMode]>,
) -> Result<(), Error> {
    if outputs.len() != y.len() || modes.is_some_and(|modes| modes.len() != y.len()) {
        return Err(Error::Shape);
    }
    let mut written = Slots::<Reach, 4>::new();
    for (index, (output, meta)) in outputs.iter().zip(y).enumerate() {
        engine.check_access(output)?;
        let (dtype, layout) = (output.dtype(), output.layout());
        if dtype != meta.dtype {
            return Err(TensorError::DType.into());
        }
        if !may_have_extents(meta, layout.dims()) {
            return Err(Error::Shape);
        }
        // An external payload is opaque and never written in place.
        let size = dtype.size().ok_or(Error::Unsupported)?;
        let span = layout.span();
        if !layout.is_injective() || !output.storage().holds(span.end, size) {
            return Err(Error::Layout);
        }
        if let TargetMode::Combine { alpha, beta } = mode_of(modes, index) {
            alpha.validate(dtype)?;
            beta.validate(dtype)?;
        }
        output.storage().check_writable()?;
        let reach = output.storage().reach(span, size)?;
        if written.iter().any(|&other| reach.overlaps(other)) {
            return Err(Error::Overlap);
        }
        written.push(reach);
    }
    for input in inputs {
        let reach = reach_of(input.tensor())?;
        if written.iter().any(|&output| reach.overlaps(output)) {
            return Err(Error::Overlap);
        }
    }
    Ok(())
}

/// The bytes that a guard of `tensor` borrows: the enclosing span of its
/// layout, not the whole allocation.
fn reach_of(tensor: &Tensor) -> Result<Reach, Error> {
    let span = tensor.layout().span();
    tensor
        .storage()
        .reach(span, tensor.dtype().size().unwrap_or(0))
}

/// S2: moves the storage of consumed operands into the outputs that the op
/// declared as aliases, where every condition holds.
#[inline(always)]
fn donate(
    op: &impl Op,
    inputs: &mut [Input<'_>],
    y: &[Meta],
    fresh: &mut [Tensor],
    states: &mut [TargetState],
) -> Result<(), Error> {
    let owned = |input: &Input<'_>| matches!(input.source, Source::Owned(_));
    if !inputs.iter().any(owned) {
        return Ok(());
    }
    take_over(op.aliases(), inputs, y, fresh, states)
}

/// [`donate`] for a call that consumes an operand.
#[inline(never)]
fn take_over(
    aliases: &[Alias],
    inputs: &mut [Input<'_>],
    y: &[Meta],
    fresh: &mut [Tensor],
    states: &mut [TargetState],
) -> Result<(), Error> {
    for alias in aliases {
        let (Some(output), Some(meta), Some(input)) = (
            fresh.get_mut(alias.output),
            y.get(alias.output),
            inputs.get(alias.input),
        ) else {
            continue;
        };
        let Source::Owned(tensor) = &input.source else {
            continue;
        };
        if meta.extent != Extent::Exact
            || !output.storage().is_vacant()
            || tensor.dtype() != meta.dtype
            || !alias.kind.admits(tensor.layout(), output.layout())
            || !tensor.storage().is_donatable()
        {
            continue;
        }
        // An exclusive handle has no other reader among tensors, but a
        // foreign descriptor may still describe the same bytes.
        let reach = reach_of(tensor)?;
        let mut others = inputs
            .iter()
            .enumerate()
            .filter(|&(index, _)| index != alias.input);
        if others.try_fold(false, |any, (_, other)| {
            Ok::<_, Error>(any || reach_of(other.tensor())?.overlaps(reach))
        })? {
            continue;
        }
        let input = &mut inputs[alias.input];
        if let Source::Owned(tensor) = &mut input.source {
            *output.storage_mut() = mem::replace(tensor.storage_mut(), Storage::Vacant);
            // SAFETY (S6): `check_access` found the operand readable, and the
            // output's compact span holds the same elements.
            unsafe { output.set_readable() };
            input.taken_by = Some(alias.output);
            states[alias.output].origin = Origin::Donated {
                output: alias.output,
            };
        }
    }
    Ok(())
}

/// K4, O3: updates the destinations from the staged results, whose shapes were
/// accepted. The combine kernel has to take all of them before the first one
/// changes.
fn commit_staged(
    engine: &mut Engine,
    y: &[Meta],
    staged: &[Tensor],
    outputs: &mut [Tensor],
    modes: Option<&[TargetMode]>,
) -> Result<(), Error> {
    for (index, (output, result)) in outputs.iter().zip(staged).enumerate() {
        let x = [result.meta()];
        let layout = std::iter::once(Some(output.layout()));
        let mode = [mode_of(modes, index)];
        support_of(&Combine, engine, &x, &x, layout, Some(&mode))?;
    }
    for (index, ((output, result), meta)) in outputs.iter_mut().zip(staged).zip(y).enumerate() {
        let mode = mode_of(modes, index);
        let mut state = TargetState::new(Origin::Caller, mode, Extent::Exact);
        let mut target = Target::new(output, &mut state, meta);
        engine.combine(result.view(), false, &mut target, mode)?;
        engine.count_staged(result.layout().element_count());
        if !state.written {
            return Err(Error::Unwritten);
        }
    }
    Ok(())
}

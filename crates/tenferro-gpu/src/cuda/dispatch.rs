//! Per-family dispatch: plan through the kernel crate, marshal the ABI arguments, launch.
//!
//! Every plan comes from the kernel crate's `plan_*` function — this module adds no
//! validation of its own — and every argument order follows the documented ABI.

use t4a_cuda_kernels::{
    plan_binary, plan_clamp, plan_compare, plan_contiguous_to_view, plan_convert, plan_copy_exact,
    plan_dynamic_slice, plan_dynamic_update_slice, plan_elementwise, plan_pad, plan_reduce,
    plan_scatter_add, plan_select, plan_slice, plan_tril_view, plan_triu_view, plan_unary,
    plan_validate_float_indices, plan_validate_real_cast, BinaryOp, DType, Entry, GatherPlan,
    Layout, ReduceOp, ReductionPlan, ScalarSide, ScatterPlan, UnaryOp,
};
use t4a_cuda_runtime::{Arg, BoundFunction, LaunchConfig};

use super::engine::CudaEngine;
use super::launch::{layout_arg, KernelModules};

/// Where a compact index operand's kernel parameter points.
///
/// The catalogue's gather, scatter and dynamic-slice planners take a compact index layout with
/// offset zero (`require_compact`). An owned tensor or a staged compact copy names its
/// allocation's base. A borrowed view whose strides are compact is one contiguous span that may
/// start at a nonzero element offset, so its parameter is the allocation's base rebased by that
/// offset; the runtime validates the span inside the raw scope before the launch embeds it.
#[derive(Clone, Copy)]
pub(crate) enum IndexPointer<'a> {
    /// The allocation's own base pointer.
    Direct(&'a t4a_cuda_runtime::Buffer),
    /// A checked span beginning `offset_bytes` into `buffer`, covering `len_bytes`.
    Rebased {
        /// The allocation the span lies in.
        buffer: &'a t4a_cuda_runtime::Buffer,
        /// Byte offset of the operand's first element.
        offset_bytes: usize,
        /// Bytes the operand's compact layout covers.
        len_bytes: usize,
    },
}

/// Where a launch writes its destination.
///
/// Every entry that takes a `Dest` writes each of its `len` destination elements exactly once, so a
/// destination the caller has not initialised needs no zero fill first. Passing `Init` for such a
/// launch costs one `cuMemsetD8Async` over the whole buffer plus the device pass that the launch
/// overwrites in the next step.
#[derive(Clone, Copy)]
pub(crate) enum Dest<'a> {
    /// Storage whose contents are initialised: a caller-owned output, or an in-place operand.
    Init(&'a t4a_cuda_runtime::Buffer),
    /// Storage the launch fully overwrites, converted with `UninitBuffer::assume_init` after it.
    Uninit(&'a t4a_cuda_runtime::UninitBuffer),
}

impl<'a> Dest<'a> {
    /// The ABI argument this destination is passed as.
    fn arg(self) -> Arg<'a> {
        match self {
            Dest::Init(buffer) => Arg::DevicePtr(buffer),
            Dest::Uninit(buffer) => Arg::DevicePtrUninit(buffer),
        }
    }
}

/// One runtime's dispatcher over a prepared module set.
pub(crate) struct Dispatcher {
    modules: KernelModules,
}

/// Dispatchers whose translation units have been prepared, reused across operations.
///
/// A [`KernelModules`] prepares its artifacts through the runtime, which is a round trip of about
/// a millisecond per module set; an engine that rebuilt one per operation paid it on every call.
#[derive(Default)]
pub(crate) struct PreparedDispatchers {
    entries: Vec<Entry>,
    dispatcher: Option<Dispatcher>,
}

impl PreparedDispatchers {
    /// A dispatcher that covers `entries`, extending the prepared set when it does not yet.
    ///
    /// Extending keeps the artifacts and bound functions the set already holds, so an
    /// interleaved sequence of auxiliary launches binds each function once instead of replacing
    /// the whole dispatcher whenever a new entry appears.
    fn ensure(
        &mut self,
        runtime: &super::runtime::CudaRuntime,
        entries: &[Entry],
    ) -> crate::Result<&mut Dispatcher> {
        let missing: Vec<Entry> = entries
            .iter()
            .filter(|entry| !self.entries.contains(entry))
            .copied()
            .collect();
        if !missing.is_empty() {
            match self.dispatcher.as_mut() {
                Some(dispatcher) => dispatcher.prepare(&missing)?,
                None => self.dispatcher = Some(Dispatcher::for_entries(runtime, &missing)?),
            }
            self.entries.extend(missing);
        }
        self.dispatcher
            .as_mut()
            .ok_or_else(|| crate::Error::runtime_state("cuda prepare", "no dispatcher was kept"))
    }
}

impl CudaEngine {
    /// The engine's shared dispatcher, prepared for `entries`.
    ///
    /// # Errors
    ///
    /// The runtime's failure to prepare a translation unit.
    pub(crate) fn dispatcher(
        &self,
        entries: &[Entry],
    ) -> crate::Result<std::cell::RefMut<'_, Dispatcher>> {
        let mut cell = self.prepared.borrow_mut();
        cell.ensure(self.runtime(), entries)?;
        Ok(std::cell::RefMut::map(cell, |prepared| {
            prepared
                .dispatcher
                .as_mut()
                .expect("the dispatcher was prepared above")
        }))
    }
}

impl Dispatcher {
    /// Prepare exactly the modules `entries` need.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeStateSource`] when NVRTC rejects a module or the runtime
    /// cannot prepare its artifact.
    pub(crate) fn for_entries(
        runtime: &super::runtime::CudaRuntime,
        entries: &[Entry],
    ) -> crate::Result<Self> {
        Ok(Dispatcher {
            modules: KernelModules::for_entries(runtime, entries)?,
        })
    }

    /// Prepare the modules of `entries` this dispatcher does not hold yet, keeping the
    /// artifacts and bound functions it already has.
    ///
    /// # Errors
    ///
    /// As [`KernelModules::prepare`].
    pub(crate) fn prepare(&mut self, entries: &[Entry]) -> crate::Result<()> {
        self.modules.prepare(entries)
    }

    /// Enqueue one launch of `symbol` (bound from `entry`'s module) inside the runtime's raw
    /// scope, from this dispatcher's prepared module set.
    ///
    /// `resources` must list every buffer the parameters name, because a general-path launch
    /// embeds device addresses the caller can only read through the scope.
    ///
    /// # Safety
    ///
    /// As [`KernelModules::in_scope`], and every address the closure embeds must stay valid for
    /// the scope's work.
    ///
    /// # Errors
    ///
    /// As [`KernelModules::in_scope`].
    pub(crate) unsafe fn in_scope<R>(
        &mut self,
        entry: Entry,
        symbol: &'static str,
        resources: Vec<t4a_cuda_runtime::RawResource<'_>>,
        run: impl FnOnce(&t4a_cuda_runtime::RawScope<'_>, &BoundFunction) -> crate::Result<R>,
    ) -> crate::Result<R> {
        // SAFETY: forwarded to the caller's contract.
        unsafe { self.modules.in_scope(entry, symbol, resources, run) }
    }

    /// Enqueue one launch with the plan's own geometry.
    fn run(
        &mut self,
        entry: Entry,
        plan: t4a_cuda_kernels::Launch,
        args: &[Arg<'_>],
    ) -> crate::Result<()> {
        if plan.grid[0] == 0 {
            // An empty domain has no element to visit: an element-driven family leaves the
            // destination as its allocation found it. A reduction is the exception — its
            // identity fill is the kernel's, so an empty reduction keeps whatever the
            // planner and the runtime decide.
            match entry {
                Entry::Reduce | Entry::ReducePartials => {}
                _ => return Ok(()),
            }
        }
        // SAFETY: every caller below builds the argument list in the documented ABI order
        // after the kernel crate's planner accepted the invocation.
        unsafe { self.modules.launch(entry, launch_config(&plan), args) }
    }

    /// Enqueue one launch whose compact index operand may name a rebased span.
    ///
    /// `arguments` is the complete ABI argument list and `pointer_argument` indexes the operand
    /// named by `pointer`. A [`IndexPointer::Direct`] operand is the ordinary launch. A
    /// [`IndexPointer::Rebased`] operand is resolved inside the runtime's raw scope, where
    /// `device_ptr_range` checks the span against the registered allocation before the launch
    /// embeds the rebased address. `resources` names the other buffers the parameters use; the
    /// operand's own allocation is registered from `pointer`.
    ///
    /// # Safety
    ///
    /// As [`KernelModules::launch`]: the arguments must match the entry's ABI, and `resources`
    /// plus the operand allocation must name every buffer the parameters read or write.
    unsafe fn run_compact<'args, 'ptr: 'args>(
        &mut self,
        entry: Entry,
        plan: t4a_cuda_kernels::Launch,
        arguments: &mut [Arg<'args>],
        pointer_argument: usize,
        pointer: IndexPointer<'ptr>,
        resources: &[&t4a_cuda_runtime::Buffer],
    ) -> crate::Result<()> {
        match pointer {
            IndexPointer::Direct(buffer) => {
                arguments[pointer_argument] = Arg::DevicePtr(buffer);
                self.run(entry, plan, arguments)
            }
            IndexPointer::Rebased {
                buffer,
                offset_bytes,
                len_bytes,
            } => {
                if plan.grid[0] == 0 {
                    return Ok(());
                }
                // The raw scope needs one resource per buffer the parameters name; the rebased
                // allocation is the one the caller cannot list without the pointer.
                let mut raw = Vec::with_capacity(resources.len() + 1);
                raw.extend(
                    resources
                        .iter()
                        .map(|buffer| t4a_cuda_runtime::RawResource::Buffer(buffer)),
                );
                raw.push(t4a_cuda_runtime::RawResource::Buffer(buffer));
                // SAFETY: forwarded to the caller's contract; the span is checked below.
                unsafe {
                    self.in_scope(entry, entry.name(), raw, |scope, function| {
                        let address = scope
                            .device_ptr_range(buffer, offset_bytes, len_bytes)
                            .map_err(|error| {
                                crate::Error::runtime_state_source("cuda launch", error)
                            })?;
                        arguments[pointer_argument] = Arg::U64(address);
                        scope
                            .launch(function, launch_config(&plan), arguments)
                            .map_err(|error| {
                                crate::Error::runtime_state_source("cuda launch", error)
                            })
                    })
                }
            }
        }
    }

    /// Enqueue one launch the caller planned itself.
    ///
    /// The raw auxiliary paths (`structural.rs`) plan with the kernel crate directly, but the
    /// module set and its bound functions still come from this prepared dispatcher, so a
    /// repeated launch costs a lookup instead of a fresh module set and a fresh bind.
    pub(crate) fn run_planned(
        &mut self,
        entry: Entry,
        plan: t4a_cuda_kernels::Launch,
        args: &[Arg<'_>],
    ) -> crate::Result<()> {
        self.run(entry, plan, args)
    }

    /// `t4a_cuda_copy_exact`: a compact-to-compact byte copy of `len` elements.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the kernel crate's planner refuses the
    /// invocation, and [`crate::Error::RuntimeStateSource`] when binding or admitting the
    /// launch fails.
    pub(crate) fn copy_exact(
        &mut self,
        dtype: DType,
        len: i64,
        out: &t4a_cuda_runtime::Buffer,
        input: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let plan = plan_copy_exact(dtype, len).map_err(plan_error)?;
        self.run(
            Entry::CopyExact,
            plan,
            &[
                Arg::DevicePtr(out),
                Arg::DevicePtr(input),
                Arg::U32(dtype.tag() as u32),
                Arg::U64(len as u64),
            ],
        )
    }

    /// One arithmetic elementwise entry (`add`, `sub`, `mul`, `div`) over `len` elements.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the kernel crate's planner refuses the
    /// invocation, and [`crate::Error::RuntimeStateSource`] when binding or admitting the
    /// launch fails.
    pub(crate) fn arithmetic(
        &mut self,
        entry: Entry,
        dtype: DType,
        len: i64,
        out: Dest<'_>,
        lhs: &t4a_cuda_runtime::Buffer,
        rhs: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let plan = plan_elementwise(entry, dtype, len).map_err(plan_error)?;
        self.run(
            entry,
            plan,
            &[
                out.arg(),
                Arg::DevicePtr(lhs),
                Arg::DevicePtr(rhs),
                Arg::U32(dtype.tag() as u32),
                Arg::U64(len as u64),
            ],
        )
    }

    /// `t4a_cuda_clamp`: per-element lower and upper bounds over `len` elements.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the kernel crate's planner refuses the
    /// invocation, and [`crate::Error::RuntimeStateSource`] when binding or admitting the
    /// launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn clamp_buffers(
        &mut self,
        dtype: DType,
        len: i64,
        out: Dest<'_>,
        input: &t4a_cuda_runtime::Buffer,
        lower: &t4a_cuda_runtime::Buffer,
        upper: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let plan = plan_clamp(dtype, len).map_err(plan_error)?;
        self.run(
            Entry::Clamp,
            plan,
            &[
                out.arg(),
                Arg::DevicePtr(input),
                Arg::DevicePtr(lower),
                Arg::DevicePtr(upper),
                Arg::U32(dtype.tag() as u32),
                Arg::U64(len as u64),
            ],
        )
    }

    /// `t4a_cuda_unary`: one unary operation over `len` elements.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the kernel crate's planner refuses the
    /// invocation, and [`crate::Error::RuntimeStateSource`] when binding or admitting the
    /// launch fails.
    pub(crate) fn unary(
        &mut self,
        op: UnaryOp,
        dst: DType,
        src: DType,
        len: i64,
        out: Dest<'_>,
        input: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let plan = plan_unary(op, dst, src, len).map_err(plan_error)?;
        self.run(
            Entry::Unary,
            plan,
            &[
                out.arg(),
                Arg::DevicePtr(input),
                Arg::U32(dst.tag() as u32),
                Arg::U32(src.tag() as u32),
                Arg::I32(op.tag()),
                Arg::U64(len as u64),
            ],
        )
    }

    /// `t4a_cuda_binary`: one binary operation, optionally with a scalar side.
    ///
    /// The trailing status word is the entry's checked-integer error flag: a checked operation's
    /// caller supplies it zeroed and inspects it afterwards, and every other operation passes
    /// `None`, since the entry writes the word only for the checked tags.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the invocation, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn binary(
        &mut self,
        op: BinaryOp,
        dtype: DType,
        side: ScalarSide,
        len: i64,
        out: Dest<'_>,
        lhs: &t4a_cuda_runtime::Buffer,
        rhs: &t4a_cuda_runtime::Buffer,
        status: Option<&t4a_cuda_runtime::Buffer>,
    ) -> crate::Result<()> {
        let plan = plan_binary(op, dtype, side, len).map_err(plan_error)?;
        // Only the checked integer operations write the status word; the others take a null
        // pointer and never touch it.
        let status = match status {
            Some(buffer) => Arg::DevicePtr(buffer),
            None => Arg::U64(0),
        };
        self.run(
            Entry::Binary,
            plan,
            &[
                out.arg(),
                Arg::DevicePtr(lhs),
                Arg::DevicePtr(rhs),
                Arg::U32(dtype.tag() as u32),
                Arg::I32(op.tag()),
                Arg::I32(side.tag()),
                Arg::U64(len as u64),
                status,
            ],
        )
    }

    /// `t4a_cuda_compare`: ordered comparison of two operands into `len` Bool bytes.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the invocation, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compare(
        &mut self,
        op: t4a_cuda_kernels::CompareOp,
        dtype: DType,
        len: i64,
        out: Dest<'_>,
        lhs: &t4a_cuda_runtime::Buffer,
        rhs: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let plan = plan_compare(dtype, len).map_err(plan_error)?;
        self.run(
            Entry::Compare,
            plan,
            &[
                out.arg(),
                Arg::DevicePtr(lhs),
                Arg::DevicePtr(rhs),
                Arg::U32(dtype.tag() as u32),
                Arg::I32(op.tag()),
                Arg::U64(len as u64),
            ],
        )
    }

    /// `t4a_cuda_select`: `len` predicate bytes choose between two operands.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the invocation, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select(
        &mut self,
        dtype: DType,
        len: i64,
        out: Dest<'_>,
        predicate: &t4a_cuda_runtime::Buffer,
        on_true: &t4a_cuda_runtime::Buffer,
        on_false: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let plan = plan_select(dtype, len).map_err(plan_error)?;
        self.run(
            Entry::Select,
            plan,
            &[
                out.arg(),
                Arg::DevicePtr(predicate),
                Arg::DevicePtr(on_true),
                Arg::DevicePtr(on_false),
                Arg::U32(dtype.tag() as u32),
                Arg::U64(len as u64),
            ],
        )
    }

    /// `t4a_cuda_clamp`: clamp `len` elements between the two bounds.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the invocation, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    // Only the dispatch tests exercise this form; the engine clamps through the buffer entry.
    #[allow(dead_code)]
    pub(crate) fn clamp(
        &mut self,
        dtype: DType,
        len: i64,
        out: Dest<'_>,
        input: &t4a_cuda_runtime::Buffer,
        lower: &t4a_cuda_runtime::Buffer,
        upper: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let plan = plan_clamp(dtype, len).map_err(plan_error)?;
        self.run(
            Entry::Clamp,
            plan,
            &[
                out.arg(),
                Arg::DevicePtr(input),
                Arg::DevicePtr(lower),
                Arg::DevicePtr(upper),
                Arg::U32(dtype.tag() as u32),
                Arg::U64(len as u64),
            ],
        )
    }

    /// `t4a_cuda_convert`: convert `len` elements between two dtypes.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the invocation, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    pub(crate) fn convert(
        &mut self,
        dst: DType,
        src: DType,
        len: i64,
        out: &t4a_cuda_runtime::Buffer,
        input: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let plan = plan_convert(dst, src, len).map_err(plan_error)?;
        self.run(
            Entry::Convert,
            plan,
            &[
                Arg::DevicePtr(out),
                Arg::DevicePtr(input),
                Arg::U32(dst.tag() as u32),
                Arg::U32(src.tag() as u32),
                Arg::U64(len as u64),
            ],
        )
    }

    /// `t4a_cuda_gather`: the XLA-style gather described by `plan`, launched with the geometry
    /// and output element count the caller planned.
    ///
    /// The caller runs `plan_gather` and passes its result, so the plan the entry validated is
    /// exactly the one launched.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gather(
        &mut self,
        dtype: DType,
        index_dtype: DType,
        out: &t4a_cuda_kernels::Layout,
        operand: &t4a_cuda_kernels::Layout,
        indices: &t4a_cuda_kernels::Layout,
        plan: &GatherPlan,
        launch: t4a_cuda_kernels::Launch,
        output_len: i64,
        out_buffer: &t4a_cuda_runtime::Buffer,
        operand_buffer: &t4a_cuda_runtime::Buffer,
        indices_buffer: IndexPointer<'_>,
    ) -> crate::Result<()> {
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let operand_layout = t4a_cuda_kernels::CLayout::new(operand);
        let indices_layout = t4a_cuda_kernels::CLayout::new(indices);
        let mirror = t4a_cuda_kernels::CGatherPlan::new(plan, out.rank()).map_err(plan_error)?;
        let mut arguments = [
            Arg::DevicePtr(out_buffer),
            Arg::DevicePtr(operand_buffer),
            // The index operand's pointer is set by `run_compact`.
            Arg::U64(0),
            Arg::U32(dtype.tag() as u32),
            Arg::U32(index_dtype.tag() as u32),
            layout_arg(&out_layout),
            layout_arg(&operand_layout),
            layout_arg(&indices_layout),
            pod_arg(&mirror),
            Arg::U64(output_len as u64),
        ];
        // SAFETY: `plan_gather` accepted the three layouts and the plan, the argument order is
        // the entry's documented ABI, and `resources` names every buffer it addresses.
        unsafe {
            self.run_compact(
                Entry::Gather,
                launch,
                &mut arguments,
                2,
                indices_buffer,
                &[out_buffer, operand_buffer],
            )
        }
    }

    /// `t4a_cuda_scatter_add`: the additive scatter described by `plan`.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the invocation or the
    /// gather/scatter plan, and [`crate::Error::RuntimeStateSource`] when binding or
    /// admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scatter_add(
        &mut self,
        dtype: DType,
        index_dtype: DType,
        out: &t4a_cuda_kernels::Layout,
        out_len: i64,
        indices: &t4a_cuda_kernels::Layout,
        indices_len: i64,
        updates: &t4a_cuda_kernels::Layout,
        updates_len: i64,
        plan: &ScatterPlan,
        out_buffer: &t4a_cuda_runtime::Buffer,
        indices_buffer: IndexPointer<'_>,
        updates_buffer: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let launch = plan_scatter_add(
            dtype,
            index_dtype,
            out,
            out_len,
            indices,
            indices_len,
            updates,
            updates_len,
            plan,
        )
        .map_err(plan_error)?;
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let indices_layout = t4a_cuda_kernels::CLayout::new(indices);
        let updates_layout = t4a_cuda_kernels::CLayout::new(updates);
        let mirror = t4a_cuda_kernels::CScatterPlan::new(out.rank(), updates.rank(), plan)
            .map_err(plan_error)?;
        let update_len = updates.element_count().map_err(plan_error)?;
        let mut arguments = [
            Arg::DevicePtr(out_buffer),
            // The index operand's pointer is set by `run_compact`.
            Arg::U64(0),
            Arg::DevicePtr(updates_buffer),
            Arg::U32(dtype.tag() as u32),
            Arg::U32(index_dtype.tag() as u32),
            layout_arg(&out_layout),
            layout_arg(&indices_layout),
            layout_arg(&updates_layout),
            pod_arg(&mirror),
            Arg::U64(update_len as u64),
        ];
        // SAFETY: `plan_scatter_add` accepted the three layouts and the plan, the argument order
        // is the entry's documented ABI, and `resources` names every buffer it addresses.
        unsafe {
            self.run_compact(
                Entry::ScatterAdd,
                launch,
                &mut arguments,
                1,
                indices_buffer,
                &[out_buffer, updates_buffer],
            )
        }
    }

    /// `t4a_cuda_slice`: the window `starts`/`steps` describes, into a compact destination.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the window, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn slice(
        &mut self,
        dtype: DType,
        out: &t4a_cuda_kernels::Layout,
        out_len: i64,
        operand: &t4a_cuda_kernels::Layout,
        operand_len: i64,
        starts: &[i64],
        steps: &[i64],
        out_buffer: &t4a_cuda_runtime::Buffer,
        operand_buffer: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let launch = plan_slice(dtype, out, out_len, operand, operand_len, starts, steps)
            .map_err(plan_error)?;
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let operand_layout = t4a_cuda_kernels::CLayout::new(operand);
        let starts = t4a_cuda_kernels::CAxisValues::new(starts).map_err(plan_error)?;
        let steps = t4a_cuda_kernels::CAxisValues::new(steps).map_err(plan_error)?;
        self.run(
            Entry::Slice,
            launch,
            &[
                Arg::DevicePtr(out_buffer),
                Arg::DevicePtr(operand_buffer),
                Arg::U32(dtype.tag() as u32),
                layout_arg(&out_layout),
                layout_arg(&operand_layout),
                pod_arg(&starts),
                pod_arg(&steps),
                Arg::U64(out_len as u64),
            ],
        )
    }

    /// `t4a_cuda_dynamic_slice`: the window whose starts are device-resident.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the window, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dynamic_slice(
        &mut self,
        dtype: DType,
        index_dtype: DType,
        out: &t4a_cuda_kernels::Layout,
        out_len: i64,
        operand: &t4a_cuda_kernels::Layout,
        operand_len: i64,
        starts_rank: u32,
        out_buffer: &t4a_cuda_runtime::Buffer,
        operand_buffer: &t4a_cuda_runtime::Buffer,
        starts_buffer: IndexPointer<'_>,
    ) -> crate::Result<()> {
        let launch = plan_dynamic_slice(
            dtype,
            index_dtype,
            out,
            out_len,
            operand,
            operand_len,
            starts_rank,
        )
        .map_err(plan_error)?;
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let operand_layout = t4a_cuda_kernels::CLayout::new(operand);
        let mut arguments = [
            Arg::DevicePtr(out_buffer),
            Arg::DevicePtr(operand_buffer),
            // The starts operand's pointer is set by `run_compact`.
            Arg::U64(0),
            Arg::U32(dtype.tag() as u32),
            Arg::U32(index_dtype.tag() as u32),
            layout_arg(&out_layout),
            layout_arg(&operand_layout),
            Arg::U64(out_len as u64),
        ];
        // SAFETY: `plan_dynamic_slice` accepted the two layouts, the argument order is the
        // entry's documented ABI, and `resources` names every buffer it addresses.
        unsafe {
            self.run_compact(
                Entry::DynamicSlice,
                launch,
                &mut arguments,
                2,
                starts_buffer,
                &[out_buffer, operand_buffer],
            )
        }
    }

    /// `t4a_cuda_tril_view` / `t4a_cuda_triu_view`: the triangle mask of a strided input
    /// into a compact destination of the input's extents.
    ///
    /// `len` is both the destination's allocation length and the launch's element count: the
    /// view entries write the whole compact output.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the invocation, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn triangular_view(
        &mut self,
        entry: Entry,
        dtype: DType,
        len: i64,
        in_layout: &t4a_cuda_kernels::Layout,
        in_len: i64,
        k: i64,
        out_buffer: &t4a_cuda_runtime::Buffer,
        in_buffer: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let launch = if entry == Entry::TrilView {
            plan_tril_view(dtype, len, in_layout, in_len)
        } else {
            plan_triu_view(dtype, len, in_layout, in_len)
        }
        .map_err(plan_error)?;
        let in_layout = t4a_cuda_kernels::CLayout::new(in_layout);
        self.run(
            entry,
            launch,
            &[
                Arg::DevicePtr(out_buffer),
                Arg::DevicePtr(in_buffer),
                Arg::U32(dtype.tag() as u32),
                layout_arg(&in_layout),
                pod_arg(&k),
                Arg::U64(len as u64),
            ],
        )
    }

    /// `t4a_cuda_dynamic_update_slice`: write the update into the compact operand at the
    /// device-resident window origin.
    ///
    /// `out_len` and `update_len` are the two allocations' lengths for the planner; the launch
    /// itself visits exactly the update's element count, so an empty update plans nothing. The
    /// caller has already copied the operand into `out`, ordered before this launch on the same
    /// stream.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the window, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dynamic_update_slice(
        &mut self,
        dtype: DType,
        index_dtype: DType,
        out: &t4a_cuda_kernels::Layout,
        out_len: i64,
        update: &t4a_cuda_kernels::Layout,
        update_len: i64,
        starts_rank: u32,
        out_buffer: &t4a_cuda_runtime::Buffer,
        update_buffer: &t4a_cuda_runtime::Buffer,
        starts_buffer: IndexPointer<'_>,
    ) -> crate::Result<()> {
        let launch = plan_dynamic_update_slice(
            dtype,
            index_dtype,
            out,
            out_len,
            update,
            update_len,
            starts_rank,
        )
        .map_err(plan_error)?;
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let update_layout = t4a_cuda_kernels::CLayout::new(update);
        let len = update.element_count().map_err(plan_error)?;
        let mut arguments = [
            Arg::DevicePtr(out_buffer),
            Arg::DevicePtr(update_buffer),
            // The starts operand's pointer is set by `run_compact`.
            Arg::U64(0),
            Arg::U32(dtype.tag() as u32),
            Arg::U32(index_dtype.tag() as u32),
            layout_arg(&out_layout),
            layout_arg(&update_layout),
            Arg::U64(len as u64),
        ];
        // SAFETY: `plan_dynamic_update_slice` accepted the two layouts, the argument order is
        // the entry's documented ABI, and `resources` names every buffer it addresses.
        unsafe {
            self.run_compact(
                Entry::DynamicUpdateSlice,
                launch,
                &mut arguments,
                2,
                starts_buffer,
                &[out_buffer, update_buffer],
            )
        }
    }

    /// `t4a_cuda_pad`: edge and interior padding into a compact destination.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the padding, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pad(
        &mut self,
        dtype: DType,
        out: &t4a_cuda_kernels::Layout,
        out_len: i64,
        operand: &t4a_cuda_kernels::Layout,
        operand_len: i64,
        edge_low: &[i64],
        edge_high: &[i64],
        interior: &[i64],
        out_buffer: &t4a_cuda_runtime::Buffer,
        operand_buffer: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let launch = plan_pad(
            dtype,
            out,
            out_len,
            operand,
            operand_len,
            edge_low,
            edge_high,
            interior,
        )
        .map_err(plan_error)?;
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let operand_layout = t4a_cuda_kernels::CLayout::new(operand);
        let edge_low = t4a_cuda_kernels::CAxisValues::new(edge_low).map_err(plan_error)?;
        let edge_high = t4a_cuda_kernels::CAxisValues::new(edge_high).map_err(plan_error)?;
        let interior = t4a_cuda_kernels::CAxisValues::new(interior).map_err(plan_error)?;
        self.run(
            Entry::Pad,
            launch,
            &[
                Arg::DevicePtr(out_buffer),
                Arg::DevicePtr(operand_buffer),
                Arg::U32(dtype.tag() as u32),
                layout_arg(&out_layout),
                layout_arg(&operand_layout),
                pod_arg(&edge_low),
                pod_arg(&edge_high),
                pod_arg(&interior),
                Arg::U64(out_len as u64),
            ],
        )
    }

    /// `t4a_cuda_validate_float_indices`: record the lowest index that is not an exact
    /// integer.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the invocation, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    pub(crate) fn validate_float_indices(
        &mut self,
        dtype: DType,
        len: i64,
        max_exact_integer: f64,
        indices: IndexPointer<'_>,
        flag: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let plan = plan_validate_float_indices(dtype, len).map_err(plan_error)?;
        let mut arguments = [
            // The index operand's pointer is set by `run_compact`.
            Arg::U64(0),
            Arg::DevicePtr(flag),
            Arg::U32(dtype.tag() as u32),
            Arg::F64(max_exact_integer),
            Arg::U64(len as u64),
        ];
        // SAFETY: `plan_validate_float_indices` accepted the dtype and count, the argument order
        // is the entry's documented ABI, and `resources` names both buffers it addresses.
        unsafe {
            self.run_compact(
                Entry::ValidateFloatIndices,
                plan,
                &mut arguments,
                0,
                indices,
                &[flag],
            )
        }
    }

    /// `t4a_cuda_validate_real_cast`: record the first sampled value a cast to a signed
    /// integer cannot represent.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the invocation, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_real_cast(
        &mut self,
        dtype: DType,
        len: i64,
        stride: i64,
        min: f64,
        max: f64,
        max_inclusive: bool,
        input: &t4a_cuda_runtime::Buffer,
        flag: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let plan = plan_validate_real_cast(dtype, len, stride).map_err(plan_error)?;
        self.run(
            Entry::ValidateRealCast,
            plan,
            &[
                Arg::DevicePtr(input),
                Arg::DevicePtr(flag),
                Arg::U32(dtype.tag() as u32),
                Arg::F64(min),
                Arg::F64(max),
                Arg::U64(stride as u64),
                Arg::I32(i32::from(max_inclusive)),
                Arg::U64(len as u64),
            ],
        )
    }

    /// `t4a_cuda_combined_strided`: one logical domain re-addressed through each operand layout.
    ///
    /// `AXPBY` computes `out = coefficients[0] * a + coefficients[1] * b`, and the ABI allows it in
    /// place on `b` when the two layouts are identical.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the layouts, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn combined_strided(
        &mut self,
        op: t4a_cuda_kernels::StridedOp,
        dtype: DType,
        out: &t4a_cuda_kernels::Layout,
        out_len: i64,
        a: &t4a_cuda_kernels::Layout,
        a_len: i64,
        b: &t4a_cuda_kernels::Layout,
        b_len: i64,
        out_buffer: &t4a_cuda_runtime::Buffer,
        a_buffer: &t4a_cuda_runtime::Buffer,
        b_buffer: &t4a_cuda_runtime::Buffer,
        coefficients: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let launch =
            t4a_cuda_kernels::plan_combined_strided(op, dtype, out, out_len, a, a_len, b, b_len)
                .map_err(plan_error)?;
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let a_layout = t4a_cuda_kernels::CLayout::new(a);
        let b_layout = t4a_cuda_kernels::CLayout::new(b);
        let out_count = out.element_count().map_err(plan_error)?;
        self.run(
            Entry::CombinedStrided,
            launch,
            &[
                Arg::DevicePtr(out_buffer),
                Arg::DevicePtr(a_buffer),
                Arg::DevicePtr(b_buffer),
                Arg::DevicePtr(coefficients),
                layout_arg(&out_layout),
                layout_arg(&a_layout),
                layout_arg(&b_layout),
                Arg::U32(dtype.tag() as u32),
                Arg::I32(op.tag()),
                Arg::U64(out_count as u64),
            ],
        )
    }

    /// `t4a_cuda_strided_unary`: [`Self::unary`]'s operation over one logical domain, reading the
    /// input through its own layout and writing the destination through its layout (#2701).
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the layouts, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn strided_unary(
        &mut self,
        op: UnaryOp,
        dst_dtype: DType,
        src_dtype: DType,
        out: &Layout,
        out_len: i64,
        input: &Layout,
        in_len: i64,
        out_buffer: Dest<'_>,
        in_buffer: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let launch = t4a_cuda_kernels::plan_strided_unary(
            op, dst_dtype, src_dtype, out, out_len, input, in_len,
        )
        .map_err(plan_error)?;
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let in_layout = t4a_cuda_kernels::CLayout::new(input);
        let count = out.element_count().map_err(plan_error)?;
        self.run(
            Entry::StridedUnary,
            launch,
            &[
                out_buffer.arg(),
                Arg::DevicePtr(in_buffer),
                layout_arg(&out_layout),
                layout_arg(&in_layout),
                Arg::U32(dst_dtype.tag() as u32),
                Arg::U32(src_dtype.tag() as u32),
                Arg::I32(op.tag()),
                Arg::U64(count as u64),
            ],
        )
    }

    /// `t4a_cuda_strided_binary`: one logical domain re-addressed through each operand layout.
    ///
    /// `status` is the zeroed 4-byte word a checked integer operation reports through; the other
    /// operations never touch it and take a null pointer.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the layouts, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn strided_binary(
        &mut self,
        op: t4a_cuda_kernels::StridedBinaryOp,
        dtype: DType,
        out: &Layout,
        out_len: i64,
        lhs: &Layout,
        lhs_len: i64,
        rhs: &Layout,
        rhs_len: i64,
        out_buffer: Dest<'_>,
        lhs_buffer: &t4a_cuda_runtime::Buffer,
        rhs_buffer: &t4a_cuda_runtime::Buffer,
        status: Option<&t4a_cuda_runtime::Buffer>,
    ) -> crate::Result<()> {
        let launch = t4a_cuda_kernels::plan_strided_binary(
            op, dtype, out, out_len, lhs, lhs_len, rhs, rhs_len,
        )
        .map_err(plan_error)?;
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let lhs_layout = t4a_cuda_kernels::CLayout::new(lhs);
        let rhs_layout = t4a_cuda_kernels::CLayout::new(rhs);
        let count = out.element_count().map_err(plan_error)?;
        let status = match status {
            Some(buffer) => Arg::DevicePtr(buffer),
            None => Arg::U64(0),
        };
        self.run(
            Entry::StridedBinary,
            launch,
            &[
                out_buffer.arg(),
                Arg::DevicePtr(lhs_buffer),
                Arg::DevicePtr(rhs_buffer),
                layout_arg(&out_layout),
                layout_arg(&lhs_layout),
                layout_arg(&rhs_layout),
                Arg::U32(dtype.tag() as u32),
                Arg::I32(op.tag()),
                Arg::U64(count as u64),
                status,
            ],
        )
    }

    /// `t4a_cuda_tiled_unary`: [`Self::strided_unary`]'s operation and result, walked in 32 x 32
    /// tiles of `axes` so a transposed input is staged through shared memory and both the read and
    /// the write are coalesced (#2973).
    ///
    /// # Errors
    ///
    /// [`crate::Error::Unsupported`] when `out` or `input` has a nonzero offset, a broadcast
    /// operand or more than two axes of extent above one (see `tiled_route`); otherwise as
    /// [`Self::strided_unary`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tiled_unary(
        &mut self,
        op: UnaryOp,
        dst_dtype: DType,
        src_dtype: DType,
        out: &Layout,
        out_len: i64,
        input: &Layout,
        in_len: i64,
        axes: t4a_cuda_kernels::TileAxes,
        out_buffer: Dest<'_>,
        in_buffer: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        super::tiled_route::require_tiled_operands(out, &[input])?;
        let launch = t4a_cuda_kernels::plan_tiled_unary(
            op, dst_dtype, src_dtype, out, out_len, input, in_len, axes,
        )
        .map_err(plan_error)?;
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let in_layout = t4a_cuda_kernels::CLayout::new(input);
        self.run(
            Entry::TiledUnary,
            launch,
            &[
                out_buffer.arg(),
                Arg::DevicePtr(in_buffer),
                layout_arg(&out_layout),
                layout_arg(&in_layout),
                Arg::U32(dst_dtype.tag() as u32),
                Arg::U32(src_dtype.tag() as u32),
                Arg::I32(op.tag()),
                Arg::I32(tile_axis(axes.x)?),
                Arg::I32(tile_axis(axes.y)?),
            ],
        )
    }

    /// `t4a_cuda_tiled_binary`: [`Self::strided_binary`]'s operation, result and status word,
    /// walked in 32 x 32 tiles of `axes` (#2973).
    ///
    /// # Errors
    ///
    /// [`crate::Error::Unsupported`] for the layouts [`Self::tiled_unary`] refuses; otherwise as
    /// [`Self::strided_binary`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tiled_binary(
        &mut self,
        op: t4a_cuda_kernels::StridedBinaryOp,
        dtype: DType,
        out: &Layout,
        out_len: i64,
        lhs: &Layout,
        lhs_len: i64,
        rhs: &Layout,
        rhs_len: i64,
        axes: t4a_cuda_kernels::TileAxes,
        out_buffer: Dest<'_>,
        lhs_buffer: &t4a_cuda_runtime::Buffer,
        rhs_buffer: &t4a_cuda_runtime::Buffer,
        status: Option<&t4a_cuda_runtime::Buffer>,
    ) -> crate::Result<()> {
        super::tiled_route::require_tiled_operands(out, &[lhs, rhs])?;
        let launch = t4a_cuda_kernels::plan_tiled_binary(
            op, dtype, out, out_len, lhs, lhs_len, rhs, rhs_len, axes,
        )
        .map_err(plan_error)?;
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let lhs_layout = t4a_cuda_kernels::CLayout::new(lhs);
        let rhs_layout = t4a_cuda_kernels::CLayout::new(rhs);
        let status = match status {
            Some(buffer) => Arg::DevicePtr(buffer),
            None => Arg::U64(0),
        };
        self.run(
            Entry::TiledBinary,
            launch,
            &[
                out_buffer.arg(),
                Arg::DevicePtr(lhs_buffer),
                Arg::DevicePtr(rhs_buffer),
                layout_arg(&out_layout),
                layout_arg(&lhs_layout),
                layout_arg(&rhs_layout),
                Arg::U32(dtype.tag() as u32),
                Arg::I32(op.tag()),
                Arg::I32(tile_axis(axes.x)?),
                Arg::I32(tile_axis(axes.y)?),
                status,
            ],
        )
    }

    /// `t4a_cuda_strided_compare`: [`Self::compare`]'s predicate over operand layouts, one Bool
    /// byte per element written through the destination layout.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the layouts, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn strided_compare(
        &mut self,
        op: t4a_cuda_kernels::CompareOp,
        dtype: DType,
        out: &Layout,
        out_len: i64,
        lhs: &Layout,
        lhs_len: i64,
        rhs: &Layout,
        rhs_len: i64,
        out_buffer: Dest<'_>,
        lhs_buffer: &t4a_cuda_runtime::Buffer,
        rhs_buffer: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let launch = t4a_cuda_kernels::plan_strided_compare(
            op, dtype, out, out_len, lhs, lhs_len, rhs, rhs_len,
        )
        .map_err(plan_error)?;
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let lhs_layout = t4a_cuda_kernels::CLayout::new(lhs);
        let rhs_layout = t4a_cuda_kernels::CLayout::new(rhs);
        let count = out.element_count().map_err(plan_error)?;
        self.run(
            Entry::StridedCompare,
            launch,
            &[
                out_buffer.arg(),
                Arg::DevicePtr(lhs_buffer),
                Arg::DevicePtr(rhs_buffer),
                layout_arg(&out_layout),
                layout_arg(&lhs_layout),
                layout_arg(&rhs_layout),
                Arg::U32(dtype.tag() as u32),
                Arg::I32(op.tag()),
                Arg::U64(count as u64),
            ],
        )
    }

    /// `t4a_cuda_strided_select`: [`Self::select`]'s selection over operand layouts.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the layouts, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn strided_select(
        &mut self,
        dtype: DType,
        out: &Layout,
        out_len: i64,
        predicate: (&Layout, i64, &t4a_cuda_runtime::Buffer),
        on_true: (&Layout, i64, &t4a_cuda_runtime::Buffer),
        on_false: (&Layout, i64, &t4a_cuda_runtime::Buffer),
        out_buffer: Dest<'_>,
    ) -> crate::Result<()> {
        let launch = t4a_cuda_kernels::plan_strided_select(
            dtype,
            out,
            out_len,
            predicate.0,
            predicate.1,
            on_true.0,
            on_true.1,
            on_false.0,
            on_false.1,
        )
        .map_err(plan_error)?;
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let predicate_layout = t4a_cuda_kernels::CLayout::new(predicate.0);
        let true_layout = t4a_cuda_kernels::CLayout::new(on_true.0);
        let false_layout = t4a_cuda_kernels::CLayout::new(on_false.0);
        let count = out.element_count().map_err(plan_error)?;
        self.run(
            Entry::StridedSelect,
            launch,
            &[
                out_buffer.arg(),
                Arg::DevicePtr(predicate.2),
                Arg::DevicePtr(on_true.2),
                Arg::DevicePtr(on_false.2),
                layout_arg(&out_layout),
                layout_arg(&predicate_layout),
                layout_arg(&true_layout),
                layout_arg(&false_layout),
                Arg::U32(dtype.tag() as u32),
                Arg::U64(count as u64),
            ],
        )
    }

    /// `t4a_cuda_contiguous_to_view`: scatter a compact source into a strided destination.
    ///
    /// The destination may be any write-injective region of a larger allocation; the planner
    /// proves its span and that no destination axis broadcasts. Only the by-value layout form is
    /// served: a caller whose rank can exceed [`t4a_cuda_kernels::MAX_RANK`] keeps its general
    /// path.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the layout, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    pub(crate) fn contiguous_to_view(
        &mut self,
        dtype: DType,
        dst: &Layout,
        dst_len: i64,
        dst_buffer: &t4a_cuda_runtime::Buffer,
        src_buffer: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let launch = plan_contiguous_to_view(dtype, dst, dst_len).map_err(plan_error)?;
        let dst_layout = t4a_cuda_kernels::CLayout::new(dst);
        // The destination layout carries the logical count of both sides.
        let len = dst.element_count().map_err(plan_error)?;
        self.run(
            Entry::ContiguousToView,
            launch,
            &[
                Arg::DevicePtr(dst_buffer),
                Arg::DevicePtr(src_buffer),
                Arg::U32(dtype.tag() as u32),
                layout_arg(&dst_layout),
                Arg::U64(len as u64),
            ],
        )
    }

    /// `t4a_cuda_strided_to_strided`: copy between two layouts of equal extents.
    ///
    /// The destination may be one region of a larger allocation (an output slab or a diagonal
    /// sub-region); the planner proves both spans and that no destination axis broadcasts. Only
    /// the by-value layout form is served: a caller whose rank can exceed
    /// [`t4a_cuda_kernels::MAX_RANK`] keeps its general path.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the layouts, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn strided_to_strided(
        &mut self,
        dtype: DType,
        src: &t4a_cuda_kernels::Layout,
        src_len: i64,
        dst: &t4a_cuda_kernels::Layout,
        dst_len: i64,
        dst_buffer: &t4a_cuda_runtime::Buffer,
        src_buffer: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let launch = t4a_cuda_kernels::plan_strided_to_strided(dtype, src, src_len, dst, dst_len)
            .map_err(plan_error)?;
        let src_layout = t4a_cuda_kernels::CLayout::new(src);
        let dst_layout = t4a_cuda_kernels::CLayout::new(dst);
        // The source layout carries the logical count both sides share.
        let len = src.element_count().map_err(plan_error)?;
        self.run(
            Entry::StridedToStrided,
            launch,
            &[
                Arg::DevicePtr(dst_buffer),
                Arg::DevicePtr(src_buffer),
                Arg::U32(dtype.tag() as u32),
                layout_arg(&src_layout),
                layout_arg(&dst_layout),
                Arg::U64(len as u64),
            ],
        )
    }
}

/// The runtime launch geometry of one catalogue plan.
///
/// Every dimension the planner chose reaches the driver: the tiled transpose plans its tile
/// columns on `x`, its tile rows on `y`, its batches on `z`, and asks for dynamic shared memory
/// for the tile itself, while a one-dimensional plan carries `1` in the axes it does not use.
/// Truncating any of them launches a kernel that covers part of its destination.
fn launch_config(plan: &t4a_cuda_kernels::Launch) -> LaunchConfig {
    LaunchConfig {
        grid: (plan.grid[0], plan.grid[1], plan.grid[2]),
        block: (plan.block[0], plan.block[1], plan.block[2]),
        shared_bytes: plan.shared_bytes,
    }
}

/// A planner refusal as the seam's typed cause.
/// A tile axis index as the ABI's `i32`, refusing rather than wrapping.
fn tile_axis(axis: impl TryInto<i32>) -> crate::Result<i32> {
    axis.try_into().map_err(|_| {
        crate::Error::runtime_state(
            "cuda tiled elementwise",
            "tile axis exceeds i32".to_string(),
        )
    })
}

fn plan_error(error: t4a_cuda_kernels::Error) -> crate::Error {
    match error {
        // A planner refusal about the operation or dtype is the backend not serving the
        // request, not a runtime failure; keep the two classes apart for the caller.
        t4a_cuda_kernels::Error::UnsupportedDType | t4a_cuda_kernels::Error::UnsupportedOp => {
            crate::Error::unsupported("cuda plan", error.to_string())
        }
        error => crate::Error::runtime_state("cuda plan", error.to_string()),
    }
}

/// A by-value parameter view of a plain-data ABI struct, borrowing it for the launch.
///
/// # Safety contract
///
/// `T` must be `repr(C)` plain data with no padding and entirely initialised; the four
/// ABI structs this module passes (`CLayout` is handled by
/// [`layout_arg`](super::layout_arg)) are asserted by the kernel crate.
pub(crate) fn pod_arg<T>(value: &T) -> Arg<'_> {
    // SAFETY: the callers pass the kernel crate's `repr(C)` parameter structs, which the
    // crate asserts are sized without padding; the slice borrows `value` for the launch.
    let bytes = unsafe {
        std::slice::from_raw_parts((value as *const T).cast::<u8>(), std::mem::size_of::<T>())
    };
    Arg::Bytes {
        bytes,
        align: std::mem::align_of::<T>(),
    }
}

impl Dispatcher {
    /// `t4a_cuda_reduce`: one reduction pass with the crate's strategy.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the invocation, and
    /// [`crate::Error::RuntimeStateSource`] when binding or admitting the launch fails.
    #[allow(clippy::too_many_arguments)]
    // Only the dispatch tests exercise the explicit-strategy form; the engine plans with
    // `plan_reduction` and runs `reduce_planned`.
    #[allow(dead_code)]
    pub(crate) fn reduce(
        &mut self,
        dtype: DType,
        op: ReduceOp,
        strategy: t4a_cuda_kernels::ReduceStrategy,
        out: &Layout,
        out_len: i64,
        input: &Layout,
        in_len: i64,
        axis: u32,
        plane_width: u32,
        out_buffer: &t4a_cuda_runtime::Buffer,
        in_buffer: &t4a_cuda_runtime::Buffer,
    ) -> crate::Result<()> {
        let plan = plan_reduce(
            dtype,
            op,
            strategy,
            out,
            out_len,
            input,
            in_len,
            axis,
            plane_width,
        )
        .map_err(plan_error)?;
        let out_layout = t4a_cuda_kernels::CLayout::new(out);
        let in_layout = t4a_cuda_kernels::CLayout::new(input);
        let output_len = out.element_count().map_err(plan_error)?;
        self.run(
            Entry::Reduce,
            plan,
            &[
                Arg::DevicePtr(out_buffer),
                Arg::DevicePtr(in_buffer),
                Arg::U32(dtype.tag() as u32),
                Arg::I32(op.tag()),
                Arg::I32(strategy.tag()),
                layout_arg(&out_layout),
                layout_arg(&in_layout),
                Arg::I32(axis as i32),
                Arg::U64(output_len as u64),
            ],
        )
    }

    /// Run a reduction `plan` from [`plan_reduction`] for the same invocation: one direct launch,
    /// or the partials pass and the combine pass of a split.
    ///
    /// Both destinations are uninitialised, because the reduction overwrites them completely:
    /// the direct or combine launch writes each of the `out_len` outputs once, and pass 1
    /// writes each `(output, split)` partial once. `out_buffer` therefore holds the result once
    /// this returns `Ok`, in stream order. `partials_buffer` must be `Some` exactly when `plan` splits,
    /// holding the partials layout's elements and nothing more. It is freed in stream order
    /// after the combine pass that reads it.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the planner refuses the invocation or
    /// `partials_buffer` does not match the plan, and [`crate::Error::RuntimeStateSource`] when binding or
    /// admitting a launch fails.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reduce_planned(
        &mut self,
        plan: &ReductionPlan,
        dtype: DType,
        op: ReduceOp,
        out: &Layout,
        input: &Layout,
        axis: u32,
        out_buffer: &t4a_cuda_runtime::UninitBuffer,
        in_buffer: &t4a_cuda_runtime::Buffer,
        partials_buffer: Option<t4a_cuda_runtime::UninitBuffer>,
    ) -> crate::Result<()> {
        // The caller reads `out_buffer` as initialised afterwards, which holds only if the
        // launches below cover all of it: exactly `out`'s elements.
        let out_bytes = usize::try_from(out.element_count().map_err(plan_error)?)
            .ok()
            .and_then(|len| len.checked_mul(dtype.size()));
        if Some(out_buffer.len()) != out_bytes {
            return Err(crate::Error::runtime_state(
                "reduce",
                "the reduction output buffer must hold exactly the output layout",
            ));
        }
        match plan {
            ReductionPlan::Direct { strategy, launch } => {
                if partials_buffer.is_some() {
                    return Err(crate::Error::runtime_state(
                        "reduce",
                        "a direct reduction takes no partials buffer",
                    ));
                }
                let out_layout = t4a_cuda_kernels::CLayout::new(out);
                let in_layout = t4a_cuda_kernels::CLayout::new(input);
                let output_len = out.element_count().map_err(plan_error)?;
                self.run(
                    Entry::Reduce,
                    *launch,
                    &[
                        Arg::DevicePtrUninit(out_buffer),
                        Arg::DevicePtr(in_buffer),
                        Arg::U32(dtype.tag() as u32),
                        Arg::I32(op.tag()),
                        Arg::I32(strategy.tag()),
                        layout_arg(&out_layout),
                        layout_arg(&in_layout),
                        Arg::I32(axis as i32),
                        Arg::U64(output_len as u64),
                    ],
                )?;
            }
            ReductionPlan::Split {
                split,
                pass1,
                combine_op,
                combine_strategy,
                pass2,
            } => {
                let out_layout = t4a_cuda_kernels::CLayout::new(out);
                let in_layout = t4a_cuda_kernels::CLayout::new(input);
                let partials =
                    t4a_cuda_kernels::reduction_partials_layout(input, axis, split.splits)
                        .map_err(plan_error)?;
                let partials_len = partials.element_count().map_err(plan_error)?;
                let partials_layout =
                    t4a_cuda_kernels::CLayout::from_wide(&partials).map_err(plan_error)?;
                let output_len = out.element_count().map_err(plan_error)?;
                let partials_bytes = usize::try_from(partials_len)
                    .ok()
                    .and_then(|len| len.checked_mul(dtype.size()));
                let partials_buffer = match partials_buffer {
                    Some(buffer) if Some(buffer.len()) == partials_bytes => buffer,
                    _ => {
                        return Err(crate::Error::runtime_state(
                            "reduce",
                            "a split reduction needs a partials buffer of exactly its layout",
                        ))
                    }
                };
                self.run(
                    Entry::ReducePartials,
                    *pass1,
                    &[
                        Arg::DevicePtrUninit(&partials_buffer),
                        Arg::DevicePtr(in_buffer),
                        Arg::U32(dtype.tag() as u32),
                        Arg::I32(op.tag()),
                        layout_arg(&partials_layout),
                        layout_arg(&in_layout),
                        Arg::I32(axis as i32),
                        Arg::U64(output_len as u64),
                        // The kernel's `long long` parameters carry the same bits.
                        Arg::U64(split.splits as u64),
                        Arg::U64(split.chunk_len as u64),
                    ],
                )?;
                // SAFETY: pass 1 was just admitted on this buffer's stream. It runs one block
                // per `(output, split)` cube of the partials layout, and each block writes its
                // own partial, so the buffer, sized to exactly that layout above, is fully
                // written before the combine pass reads it in stream order.
                let partials_buffer = unsafe { partials_buffer.assume_init() };
                self.run(
                    Entry::Reduce,
                    *pass2,
                    &[
                        Arg::DevicePtrUninit(out_buffer),
                        Arg::DevicePtr(&partials_buffer),
                        Arg::U32(dtype.tag() as u32),
                        Arg::I32(combine_op.tag()),
                        Arg::I32(combine_strategy.tag()),
                        layout_arg(&out_layout),
                        layout_arg(&partials_layout),
                        Arg::I32(axis as i32),
                        Arg::U64(output_len as u64),
                    ],
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod prepare_tests;
#[cfg(test)]
mod reduce_tests;
#[cfg(test)]
mod tests;

//! The update `y = alpha * x + beta * y` of K4, made of the strided entries of
//! the kernel catalogue.

use std::mem;

use t4a_cuda_kernels as catalogue;
use t4a_cuda_kernels::{
    plan_combined_strided, plan_strided_binary, plan_strided_to_strided, plan_strided_unary,
    source::{compose, module_of},
    CLayout, Entry, Launch, StridedBinaryOp, StridedOp, UnaryOp,
};
use t4a_cuda_runtime as rt;
use t4a_cuda_runtime::Arg;
use tenferro_core::{
    layout::Layout,
    op::Error,
    storage::DeviceMemory,
    target::{Coeff, TargetMode},
    tensor::DType,
};

use super::{
    super::{launch::layout_arg, structural::coalesce_strided_pair},
    memory::Buffer,
    raw::describe,
    Cuda, Memory,
};

/// What one launch computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// `y = x`
    Copy,
    /// `y = conj(x)`
    Conjugate,
    /// `y = alpha * x`, without a look at the old `y`
    Scale,
    /// `y = alpha * x + beta * y`
    Accumulate,
    /// `y = conj(y)`
    Flip,
}

impl Step {
    /// The steps of an update. The catalogue does not scale a conjugate, so
    /// `alpha * conj(x) + beta * y` is computed as the conjugate of
    /// `conj(alpha) * x + conj(beta) * conj(y)`. That rounds in the same way
    /// and needs no memory.
    fn of(conj: bool, mode: TargetMode) -> &'static [Self] {
        match (mode, conj) {
            (TargetMode::Overwrite, false) => &[Self::Copy],
            (TargetMode::Overwrite, true) => &[Self::Conjugate],
            (TargetMode::Combine { beta, .. }, conj) => match (beta.is_zero(), conj) {
                (true, false) => &[Self::Scale],
                (true, true) => &[Self::Scale, Self::Flip],
                (false, false) => &[Self::Accumulate],
                (false, true) => &[Self::Flip, Self::Accumulate, Self::Flip],
            },
        }
    }

    fn entry(self) -> Entry {
        match self {
            Self::Copy => Entry::StridedToStrided,
            Self::Conjugate | Self::Flip => Entry::StridedUnary,
            Self::Scale => Entry::StridedBinary,
            Self::Accumulate => Entry::CombinedStrided,
        }
    }
}

/// The launches of one update. The catalogue has checked that they stay inside
/// both memories.
#[derive(Debug)]
struct Plan {
    dtype: catalogue::DType,
    x: catalogue::Layout,
    y: catalogue::Layout,
    /// One coefficient for all elements.
    scalar: catalogue::Layout,
    /// `alpha` and `beta` as the device reads them.
    coefficients: Option<Coefficients>,
    len: i64,
    launches: Vec<(Step, Launch)>,
}

/// Two elements of any dtype; the rest is zero.
type Coefficients = [u8; 32];

fn encode(dtype: DType, values: [Coeff; 2]) -> Result<Coefficients, Error> {
    let [a, b] = values;
    let parts = match dtype {
        DType::F32 | DType::F64 => [a.re, b.re, 0.0, 0.0],
        DType::C32 | DType::C64 => [a.re, a.im, b.re, b.im],
        _ => return Err(Error::Unsupported),
    };
    let mut bytes = [0; 32];
    if matches!(dtype, DType::F32 | DType::C32) {
        for (slot, part) in bytes.as_chunks_mut().0.iter_mut().zip(parts) {
            *slot = (part as f32).to_ne_bytes();
        }
    } else {
        for (slot, part) in bytes.as_chunks_mut().0.iter_mut().zip(parts) {
            *slot = part.to_ne_bytes();
        }
    }
    Ok(bytes)
}

fn refuse(error: catalogue::Error) -> Error {
    match error {
        catalogue::Error::RankOutOfRange
        | catalogue::Error::LaunchLimit
        | catalogue::Error::UnsupportedDType
        | catalogue::Error::UnsupportedOp => Error::Unsupported,
        _ => Error::Layout,
    }
}

fn dtype_of(dtype: DType) -> Result<catalogue::DType, Error> {
    Ok(match dtype {
        DType::F32 => catalogue::DType::F32,
        DType::F64 => catalogue::DType::F64,
        DType::I32 => catalogue::DType::I32,
        DType::I64 => catalogue::DType::I64,
        DType::Bool => catalogue::DType::Bool,
        DType::C32 => catalogue::DType::C32,
        DType::C64 => catalogue::DType::C64,
        _ => return Err(Error::Unsupported),
    })
}

/// Layouts of both operands with as few axes as possible: the catalogue
/// divides once for each axis and element.
fn merge(x: &Layout, y: &Layout) -> Result<[catalogue::Layout; 3], Error> {
    if x.dims() != y.dims() {
        return Err(Error::Shape);
    }
    let mut axes = [Vec::new(), Vec::new(), Vec::new()];
    for ((&dim, &from), &to) in x.dims().iter().zip(x.strides()).zip(y.strides()) {
        if dim != 1 {
            let dim = i64::try_from(dim).map_err(|_| Error::Layout)?;
            for (axis, value) in axes.iter_mut().zip([dim, from as i64, to as i64]) {
                axis.push(value);
            }
        }
    }
    let (dims, from, to) = coalesce_strided_pair(&axes[0], &axes[1], &axes[2]);
    let layout = |strides: &[i64], offset| catalogue::Layout::new(&dims, strides, offset);
    Ok([
        layout(&from, x.offset() as i64).map_err(refuse)?,
        layout(&to, y.offset() as i64).map_err(refuse)?,
        layout(&vec![0; dims.len()], 0).map_err(refuse)?,
    ])
}

impl Plan {
    /// Plans an update between memories of `x_bytes` and `y_bytes`.
    fn new(
        dtype: DType,
        (x, x_bytes): (&Layout, usize),
        conj: bool,
        (y, y_bytes): (&Layout, usize),
        mode: TargetMode,
    ) -> Result<Self, Error> {
        let conj = conj && matches!(dtype, DType::C32 | DType::C64);
        let size = dtype.size().ok_or(Error::Unsupported)?;
        let elements = |bytes: usize| i64::try_from(bytes / size).map_err(|_| Error::Layout);
        let (x_len, y_len) = (elements(x_bytes)?, elements(y_bytes)?);
        let coefficients = match mode {
            TargetMode::Overwrite => None,
            TargetMode::Combine { alpha, beta } => {
                let sign = if conj { -1.0 } else { 1.0 };
                let of = |c: Coeff| Coeff::complex(c.re, sign * c.im);
                Some(encode(dtype, [of(alpha), of(beta)])?)
            }
        };
        let dtype = dtype_of(dtype)?;
        let [x, y, scalar] = merge(x, y)?;
        let len = y.element_count().map_err(refuse)?;
        let mut launches = Vec::new();
        if len != 0 {
            for &step in Step::of(conj, mode) {
                let launch = match step {
                    Step::Copy => plan_strided_to_strided(dtype, &x, x_len, &y, y_len),
                    Step::Conjugate => {
                        plan_strided_unary(UnaryOp::Conj, dtype, dtype, &y, y_len, &x, x_len)
                    }
                    Step::Flip => {
                        plan_strided_unary(UnaryOp::Conj, dtype, dtype, &y, y_len, &y, y_len)
                    }
                    Step::Scale => {
                        let op = StridedBinaryOp::Mul;
                        plan_strided_binary(op, dtype, &y, y_len, &scalar, 2, &x, x_len)
                    }
                    Step::Accumulate => {
                        let op = StridedOp::Axpby;
                        plan_combined_strided(op, dtype, &y, y_len, &x, x_len, &y, y_len)
                    }
                };
                launches.push((step, launch.map_err(refuse)?));
            }
        }
        Ok(Self {
            dtype,
            x,
            y,
            scalar,
            coefficients,
            len,
            launches,
        })
    }

    /// Enqueues one step.
    ///
    /// # Safety
    /// `function` is the entry of the step, `x` and `y` are the addresses of
    /// the memories of the plan, and `scalars` that of its coefficients. The
    /// caller may use them as [`Cuda::update`] says.
    unsafe fn launch(
        &self,
        (step, launch): &(Step, Launch),
        raw: &rt::RawScope<'_>,
        function: &rt::BoundFunction,
        [x, y, scalars]: [u64; 3],
    ) -> rt::Result<()> {
        let layouts = [&self.x, &self.y, &self.scalar].map(CLayout::new);
        let [x_layout, y_layout, scalar_layout] = layouts.each_ref().map(layout_arg);
        let (x, y, scalars) = (Arg::U64(x), Arg::U64(y), Arg::U64(scalars));
        let dtype = Arg::I32(self.dtype.tag());
        let len = Arg::U64(self.len as u64);
        let conj = Arg::I32(UnaryOp::Conj.tag());
        let config = rt::LaunchConfig {
            grid: launch.grid.into(),
            block: launch.block.into(),
            shared_bytes: launch.shared_bytes,
        };
        let run = |args: &[Arg<'_>]| {
            // SAFETY: `args` below follow the declaration of the entry, and the
            // catalogue has planned them. The rest is up to the caller.
            unsafe { raw.launch(function, config, args) }
        };
        match step {
            Step::Copy => run(&[y, x, dtype, x_layout, y_layout, len]),
            Step::Conjugate => run(&[y, x, y_layout, x_layout, dtype, dtype, conj, len]),
            Step::Flip => run(&[y, y, y_layout, y_layout, dtype, dtype, conj, len]),
            Step::Scale => {
                let op = Arg::I32(StridedBinaryOp::Mul.tag());
                let no_status = Arg::U64(0);
                run(&[
                    y,
                    scalars,
                    x,
                    y_layout,
                    scalar_layout,
                    x_layout,
                    dtype,
                    op,
                    len,
                    no_status,
                ])
            }
            Step::Accumulate => {
                let op = Arg::I32(StridedOp::Axpby.tag());
                run(&[
                    y, x, y, scalars, y_layout, x_layout, y_layout, dtype, op, len,
                ])
            }
        }
    }
}

/// What the updates of one engine share. It lives as long as the engine and
/// holds at most the four entries of [`Step::entry`] and one small allocation,
/// which [`DeviceStats`](super::DeviceStats) counts.
#[derive(Default)]
pub(super) struct Kernels {
    functions: Vec<(Entry, rt::BoundFunction)>,
    /// The last coefficients. Calls in a row mostly use the same ones.
    coefficients: Option<(Coefficients, Memory)>,
}

impl Kernels {
    /// Finds or compiles `entry` and returns its index.
    fn bind(&mut self, cuda: &mut Cuda, entry: Entry) -> Result<usize, Error> {
        let mut known = self.functions.iter();
        if let Some(index) = known.position(|(known, _)| *known == entry) {
            return Ok(index);
        }
        let module = module_of(entry).ok_or(Error::Unsupported)?;
        let mut request = rt::CompileRequest::new(module.name, compose(module));
        request.output = rt::OutputKind::Cubin;
        request.arch = Some(cuda.arch.clone());
        // The runtime keeps the module, which other entries may share.
        let artifact = cuda.runtime.compile(&request);
        let function = artifact.and_then(|artifact| cuda.runtime.bind(&artifact, entry.name()));
        self.functions
            .push((entry, function.map_err(|error| cuda.refused(error))?));
        Ok(self.functions.len() - 1)
    }

    fn load(&mut self, cuda: &mut Cuda, values: Coefficients) -> Result<(), Error> {
        if !matches!(&self.coefficients, Some((known, _)) if *known == values) {
            let uploaded = cuda.runtime.upload(&values);
            let buffer = uploaded.map_err(|error| cuda.refused(error))?;
            self.coefficients = Some((values, cuda.wrap(Buffer::Filled(buffer))));
        }
        Ok(())
    }
}

impl Cuda {
    /// Enqueues an update as one submission, and does not wait once its
    /// kernels are loaded (E6).
    ///
    /// # Safety
    /// As for [`CudaExt::update`](super::CudaExt::update).
    pub(super) unsafe fn update(
        &mut self,
        dtype: DType,
        (x, x_layout): (&Memory, &Layout),
        conj: bool,
        (y, y_layout): (&Memory, &Layout),
        mode: TargetMode,
    ) -> Result<(), Error> {
        let source = (x_layout, x.byte_len());
        let plan = Plan::new(dtype, source, conj, (y_layout, y.byte_len()), mode)?;
        self.prepare()?;
        // The submission borrows the engine, so the kernels move out for a while.
        let mut kernels = mem::take(&mut self.kernels);
        // SAFETY: forwarded to the caller.
        let result = unsafe { self.launch(&mut kernels, &plan, x, y) };
        self.kernels = kernels;
        result
    }

    /// # Safety
    /// As for [`Cuda::update`], with the memories of `plan`.
    unsafe fn launch(
        &mut self,
        kernels: &mut Kernels,
        plan: &Plan,
        x: &Memory,
        y: &Memory,
    ) -> Result<(), Error> {
        if plan.launches.is_empty() {
            return Ok(());
        }
        let mut functions = Vec::with_capacity(plan.launches.len());
        for (step, _) in &plan.launches {
            functions.push(kernels.bind(self, step.entry())?);
        }
        if let Some(values) = plan.coefficients {
            kernels.load(self, values)?;
        }
        // SAFETY: the launches use the stream of the scope and only the three
        // memories, which the scope registers. The catalogue has checked their
        // spans, and they use no host memory.
        unsafe {
            self.submit(Vec::new(), |scope| {
                let scalars = match &kernels.coefficients {
                    Some((_, memory)) => scope.read(memory)?,
                    None => 0,
                };
                let addresses = [scope.read(x)?, scope.write(y)?, scalars];
                for (step, &function) in plan.launches.iter().zip(&functions) {
                    let (_, function) = &kernels.functions[function];
                    plan.launch(step, scope.raw, function, addresses)
                        .map_err(describe)?;
                }
                Ok(())
            })
        }
    }
}

#[cfg(test)]
mod tests;

// Three-point stencil and deterministic inputs from tenferro-rs#2746.
use std::{any::Any, hash::Hasher, sync::Arc};

use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    self, define_extension_runtime, ExtensionAliasDeclaration, ExtensionEffectDeclaration,
    ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::{
    DType, ExecutionEngine, ExtensionExecutionContext, GraphCompiler, Prepared, Runtime, SymDim,
    Tensor, TensorRead, TraceContext,
};
use tenferro_tensor::{Dest, DestMode, Engine, TensorViewMut, TensorWrite};

const FAMILY: &str = "tenferro-tests.destination-stencil.v1";

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum Stencil {
    Contribution,
    Seeded,
    Panic,
}

impl ExtensionOp for Stencil {
    fn family_id(&self) -> &'static str {
        FAMILY
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write_u8(*self as u8);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>() == Some(self)
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(*self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        match self {
            Self::Contribution | Self::Panic => 1,
            Self::Seeded => 2,
        }
    }

    fn output_count(&self) -> usize {
        1
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        let input = ctx.input_shape(0)?;
        if ctx.input_dtype(0)? != DType::F64 || input.len() != 1 {
            return Err(tenferro_tensor::Error::invalid_argument(
                FAMILY,
                "input",
                "the stencil expects a rank-1 f64 input",
            ));
        }
        let extent = input[0].clone() - 2usize;
        if *self == Self::Seeded {
            ctx.require_equal(extent.clone(), ctx.input_axis(1, 0)?)?;
        }
        Ok(vec![(DType::F64, vec![extent])])
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }
}

define_extension_runtime!(
    runtime = StencilRuntime,
    family_id = FAMILY,
    op_type = Stencil,
    execute_reads = execute_reads,
    execute_into = execute_into,
    destination_modes = modes,
);

fn modes(op: &Stencil) -> &'static [DestMode] {
    match op {
        Stencil::Contribution | Stencil::Panic => &[DestMode::Accumulate],
        Stencil::Seeded => &[],
    }
}

#[inline(never)]
pub(super) fn accumulate(input: &[f64], dst: &mut [f64]) {
    assert_eq!(input.len(), dst.len() + 2);
    for (out, window) in dst.iter_mut().zip(input.windows(3)) {
        *out += 0.125 * (window[0] - 2.0 * window[1] + window[2]);
    }
}

pub(super) fn seeded_output(input: &[f64], seed: &[f64]) -> tenferro_tensor::Result<Tensor> {
    let mut dst = seed.to_vec();
    accumulate(input, &mut dst);
    Tensor::from_vec_col_major([dst.len()], dst)
}

fn execute_reads<B: Engine + ?Sized>(
    op: &Stencil,
    inputs: &[TensorRead<'_>],
    _: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let input = inputs[0].as_slice::<f64>()?;
    let result = match op {
        Stencil::Seeded => seeded_output(input, inputs[1].as_slice::<f64>()?)?,
        Stencil::Contribution | Stencil::Panic => {
            let mut dst = vec![0.0; input.len() - 2];
            accumulate(input, &mut dst);
            Tensor::from_vec_col_major([dst.len()], dst)?
        }
    };
    Ok(vec![result])
}

pub(super) fn accumulate_read(
    input: &TensorRead<'_>,
    dest: TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    let source = input.as_slice::<f64>()?;
    let TensorViewMut::F64(mut out) = dest.try_mut_host(FAMILY)? else {
        return Err(tenferro_tensor::Error::invalid_argument(
            FAMILY,
            "destination",
            "expected f64",
        ));
    };
    out.assert_col_major_contiguous()?;
    let &[len] = out.shape() else {
        return Err(tenferro_tensor::Error::invalid_argument(
            FAMILY,
            "destination",
            "expected a rank-1 destination",
        ));
    };
    if source.len() != len + 2 {
        return Err(tenferro_tensor::Error::invalid_argument(
            FAMILY,
            "input",
            "the stencil expects two halo elements",
        ));
    }
    if len != 0 {
        let offset = out.offset() as usize;
        accumulate(source, &mut out.as_host_slice_mut()[offset..][..len]);
    }
    Ok(())
}

fn execute_into<B: Engine + ?Sized>(
    op: &Stencil,
    inputs: &[TensorRead<'_>],
    dest: Dest<TensorWrite<'_>>,
    _: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<()> {
    assert_ne!(*op, Stencil::Panic, "test callback panic");
    accumulate_read(&inputs[0], dest.into_target())
}

pub(super) fn fixture(len: usize) -> (Vec<f64>, Vec<f64>) {
    let input = (0..len + 2)
        .map(|i| ((i * i + 3 * i) % 251) as f64 / 64.0)
        .collect();
    let seed = (0..len).map(|i| 1.0 + (i % 37) as f64 / 16.0).collect();
    (input, seed)
}

pub(super) fn runtime(engine: &CpuEngine) -> Runtime {
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(engine).unwrap())
        .unwrap();
    builder
        .install_extension_module(
            extension_module::<CpuEngine>(engine.target().engine_id().clone()).unwrap(),
        )
        .unwrap();
    builder.build().unwrap()
}

pub(super) fn prepare_seeded(
    runtime: &Runtime,
    engine: &CpuEngine,
    input: &Tensor,
    seed: &Tensor,
) -> Prepared {
    let trace = TraceContext::new();
    let x = trace
        .input_concrete_shape(DType::F64, input.shape())
        .unwrap();
    let y = trace
        .input_concrete_shape(DType::F64, seed.shape())
        .unwrap();
    let outputs = extension::apply(Arc::new(Stencil::Seeded), &[&x, &y]).unwrap();
    let graph = GraphCompiler::new()
        .compile(&[&outputs[0]], &[&x, &y])
        .unwrap();
    let reads = [
        TensorRead::from_tensor(input),
        TensorRead::from_tensor(seed),
    ];
    runtime.prepare(&graph, &reads, &[engine.target()]).unwrap()
}

pub(super) fn assert_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "stencil output at index {index}"
        );
    }
}

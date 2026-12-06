```rust
use std::{any::Any, hash::Hasher, sync::Arc};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{define_extension_runtime, ExtensionOp, ExtensionShapeContext};
use tenferro_runtime::{DType, ExecutionEngine, ExtensionExecutionContext, InputSignature, Runtime, SymDim, Tensor, TensorRead};
use tenferro_tensor::{Dest, DestMode, Engine, TensorViewMut, TensorWrite, ValidationError};

const FAMILY: &str = "example.accumulating-copy.v1";

#[derive(Clone, Debug)]
struct CopyOp;

impl ExtensionOp for CopyOp {
    fn family_id(&self) -> &'static str { FAMILY }
    fn payload_hash(&self, _: &mut dyn Hasher) {}
    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool { other.as_any().is::<Self>() }
    fn clone_arc(&self) -> Arc<dyn ExtensionOp> { Arc::new(self.clone()) }
    fn as_any(&self) -> &dyn Any { self }
    fn input_count(&self) -> usize { 1 }
    fn output_count(&self) -> usize { 1 }
    fn infer_output_meta(&self, ctx: &mut ExtensionShapeContext<'_>)
        -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>>
    {
        let actual = ctx.input_dtype(0)?;
        if actual != DType::F64 {
            return Err(tenferro_tensor::Error::validation(
                FAMILY, ValidationError::DTypeMismatch { expected: DType::F64, actual },
            ));
        }
        Ok(vec![(DType::F64, ctx.input_shape(0)?.to_vec())])
    }
}

define_extension_runtime!(
    runtime = CopyRuntime,
    family_id = FAMILY,
    op_type = CopyOp,
    execute_reads = copy,
    execute_into = add_to,
    destination_modes = modes,
);

fn modes(_: &CopyOp) -> &'static [DestMode] {
    &[DestMode::Accumulate]
}

fn copy<B: Engine + ?Sized>(
    _: &CopyOp, inputs: &[TensorRead<'_>], _: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    Ok(vec![Tensor::from_vec_col_major(inputs[0].shape().to_vec(), inputs[0].as_slice::<f64>()?.to_vec())?])
}

fn add_to<B: Engine + ?Sized>(
    _: &CopyOp, inputs: &[TensorRead<'_>], dest: Dest<TensorWrite<'_>>,
    _: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<()> {
    let source = inputs[0].as_slice::<f64>()?;
    let TensorViewMut::F64(mut out) = dest.into_target().try_mut_host(FAMILY)? else {
        return Err(tenferro_tensor::Error::invalid_argument(FAMILY, "destination", "expected f64"));
    };
    if !source.is_empty() {
        let start = out.offset() as usize;
        for (y, x) in out.as_host_slice_mut()[start..][..source.len()].iter_mut().zip(source) {
            *y += x;
        }
    }
    Ok(())
}

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let mut engine = CpuEngine::serial();
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
let target = engine.target();
builder.install_extension_module(extension_module::<CpuEngine>(target.engine_id().clone())?)?;
let runtime = builder.build()?;

let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
let mut y = Tensor::from_vec_col_major(vec![2], vec![10.0_f64, 20.0])?;
let inputs = [TensorRead::from_tensor(&x)];
let signature = InputSignature::from_reads(&inputs)?;
let prepared = runtime.prepare_extension_destination(&target, &CopyOp, &signature)?;
for _ in 0..2 {
    runtime.run_extension_into(&mut engine, &prepared, &inputs, Dest::accumulate(&mut y))?;
}
assert_eq!(y.as_slice::<f64>()?, &[12.0, 24.0]);
# Ok(())
# }
```

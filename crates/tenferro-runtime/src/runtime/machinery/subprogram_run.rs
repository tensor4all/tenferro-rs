//! Running a prepared sub-program from inside an extension command.
//!
//! See `docs/design/subprograms.md`, "Execution".

use tenferro_tensor::{Placement, Tensor, TensorRead, TensorWrite};

use crate::error::{Error, ErrorPhase, Result};
use crate::extension_cache::ExtensionCacheStore;
use crate::runtime::contract::signature::read_placement;
use crate::runtime::machinery::execution::execute_nested;
use crate::runtime::machinery::preparation::{PreparedCallee, PreparedSubprograms};
use crate::runtime::{ExecutionEngine, Output};

const CALLER: &str = "ExtensionExecutionContext::run_subprogram";

pub(crate) fn callee(subprograms: &PreparedSubprograms, index: usize) -> Result<&PreparedCallee> {
    subprograms.callees().get(index).ok_or_else(|| {
        invalid(
            "index",
            format!(
                "sub-program {index} does not exist, the operation has {}",
                subprograms.len()
            ),
        )
    })
}

fn invalid(argument: &'static str, message: String) -> Error {
    Error::invalid_argument(CALLER, ErrorPhase::Execution, argument, message)
}

fn execute<'input>(
    engine: &mut dyn ExecutionEngine,
    caches: &mut ExtensionCacheStore,
    callee: &PreparedCallee,
    inputs: &[TensorRead<'input>],
) -> Result<Vec<Output<'input>>> {
    check_inputs(callee, inputs)?;
    execute_nested(
        engine,
        caches,
        callee.plan.root(),
        callee.plan.operations(),
        inputs,
    )
}

fn check_inputs(callee: &PreparedCallee, inputs: &[TensorRead<'_>]) -> Result<()> {
    let expected = callee.signature.entries();
    if inputs.len() != expected.len() {
        return Err(invalid(
            "inputs",
            format!(
                "the sub-program takes {} inputs, got {}",
                expected.len(),
                inputs.len()
            ),
        ));
    }
    for (index, (input, entry)) in inputs.iter().zip(expected).enumerate() {
        if input.dtype() != entry.dtype() || input.shape() != entry.shape() {
            return Err(invalid(
                "inputs",
                format!(
                    "input {index} is {:?}{:?}, the sub-program was prepared for {:?}{:?}",
                    input.dtype(),
                    input.shape(),
                    entry.dtype(),
                    entry.shape()
                ),
            ));
        }
        if !input.is_col_major_contiguous()? || read_placement(input) != Placement::default() {
            return Err(invalid(
                "inputs",
                format!("input {index} is not a compact column-major host tensor"),
            ));
        }
    }
    Ok(())
}

pub(crate) fn run_into<'o>(
    engine: &mut dyn ExecutionEngine,
    caches: &mut ExtensionCacheStore,
    callee: &PreparedCallee,
    inputs: &[TensorRead<'_>],
    outputs: impl IntoIterator<Item = TensorWrite<'o>>,
) -> Result<()> {
    let destinations: Vec<TensorWrite<'o>> = outputs.into_iter().collect();
    let results = execute(engine, caches, callee, inputs)?;
    if destinations.len() != results.len() {
        return Err(invalid(
            "outputs",
            format!(
                "the sub-program has {} outputs, got {}",
                results.len(),
                destinations.len()
            ),
        ));
    }
    for (index, (destination, result)) in destinations.iter().zip(&results).enumerate() {
        let read = result.read();
        if destination.dtype() != read.dtype() || destination.shape() != read.shape() {
            return Err(invalid(
                "outputs",
                format!(
                    "output {index} is {:?}{:?}, the destination is {:?}{:?}",
                    read.dtype(),
                    read.shape(),
                    destination.dtype(),
                    destination.shape()
                ),
            ));
        }
    }
    for (destination, result) in destinations.into_iter().zip(results) {
        engine.copy_read_into(result.read(), destination)?;
        // Back to the pool, so that the next call reuses the buffer.
        if let Output::Owned(tensor) = result {
            engine.reclaim_buffer(tensor);
        }
    }
    Ok(())
}

pub(crate) fn run(
    engine: &mut dyn ExecutionEngine,
    caches: &mut ExtensionCacheStore,
    callee: &PreparedCallee,
    inputs: &[TensorRead<'_>],
) -> Result<Vec<Tensor>> {
    execute(engine, caches, callee, inputs)?
        .into_iter()
        .map(|output| match output {
            Output::Owned(tensor) => Ok(tensor),
            Output::Borrowed(read) => Ok(engine.to_contiguous_read(read)?),
        })
        .collect()
}

//! The CPU scratch and materialization helpers an extension kernel uses (#3199), named
//! through the public `tenferro-cpu` paths only.

use tenferro_cpu::{
    with_borrowed_cpu_engine, with_materialized_tensor_read, BufferPool, ContractionWorkspaces,
    CpuEngine,
};
use tenferro_tensor::{Tensor, TensorRead};

pub(crate) fn check() -> Result<(), Box<dyn std::error::Error>> {
    // Retained contraction scratch: the second call of the same size reuses the first.
    let workspaces = ContractionWorkspaces::default();
    let first = workspaces.with_scratch::<f64, _>(8, 1024, |scratch| Ok(scratch.len()))?;
    let second = workspaces.with_scratch::<f64, _>(8, 1024, |scratch| Ok(scratch.len()))?;
    assert_eq!((first, second), (8, 8));

    // An owned tensor is read in place; a view is materialized from the pool.
    let mut engine = CpuEngine::serial();
    let mut pool = BufferPool::new();
    let tensor = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    let sum = {
        let mut exec = engine.exec()?;
        with_materialized_tensor_read(
            &mut exec,
            &mut pool,
            "fixture_sum",
            TensorRead::from_tensor(&tensor),
            |compact, _pool, _exec| Ok(compact.as_slice::<f64>()?.iter().sum::<f64>()),
        )?
    };
    assert_eq!(sum, 10.0);

    // A lane lends its executor and pool; a plain engine is not a lane.
    let mut pools = [BufferPool::new()];
    let budgets = engine.with_lanes(&[1], &mut pools, |_, lane| {
        with_borrowed_cpu_engine(lane, |exec, _pool| exec.budget())
    })?;
    assert_eq!(budgets, vec![Some(1)]);
    assert!(with_borrowed_cpu_engine(&mut engine, |_, _| ()).is_none());
    Ok(())
}

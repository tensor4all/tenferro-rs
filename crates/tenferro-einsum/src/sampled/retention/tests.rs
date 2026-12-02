//! Unit tests of the plan-scoped buffer retention.

use std::panic::{catch_unwind, AssertUnwindSafe};

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Engine, Tensor, TensorElementwise, TensorRead};

use super::RetentionScope;
use crate::{EinsumOptimize, EinsumOptions, SampleOptions, SampledEinsumPlan, Samples};

/// A retention limit below one large step's output, as the 100 MiB default is
/// below n30m14's 8 GiB temporaries.
const SMALL_LIMIT: usize = 1024;
/// Elements of one large step output: 32 KiB of `f64`.
const LARGE: usize = 4096;
const SCOPED_LIMIT: usize = 1 << 20;

fn large_step(engine: &mut CpuEngine, x: &Tensor) -> Tensor {
    engine
        .add_read(TensorRead::from_tensor(x), TensorRead::from_tensor(x))
        .unwrap()
}

fn data_ptr(t: &Tensor) -> *const f64 {
    t.as_slice::<f64>().unwrap().as_ptr()
}

/// Two consecutive large steps under the scoped limit: the first step's freed
/// output is kept (one retained buffer, its 32 KiB counted), and the second
/// step takes that same allocation (pool back to zero buffers, same data
/// pointer). Without the scope the freed output is evicted at once. The
/// caller's limit is back after the scope, and what the scope kept is gone.
#[test]
fn scoped_limit_keeps_and_reuses_oversized_buffer_then_restores() {
    let x = Tensor::from_vec_col_major(vec![LARGE], vec![1.0_f64; LARGE]).unwrap();
    let large_bytes = LARGE * std::mem::size_of::<f64>();
    let mut engine = CpuEngine::serial();
    engine.set_buffer_pool_limit_bytes(SMALL_LIMIT);
    engine.reset_buffer_pool();

    // Without the scope: evicted, nothing retained.
    drop(large_step(&mut engine, &x));
    assert_eq!(engine.buffer_pool_stats().buffers, 0);

    {
        let mut scope = RetentionScope::enter(&mut engine, SCOPED_LIMIT);
        assert_eq!(scope.buffer_pool_limit_bytes(), SCOPED_LIMIT);

        let first = large_step(&mut scope, &x);
        let first_ptr = data_ptr(&first);
        drop(first);
        let kept = scope.buffer_pool_stats();
        assert_eq!(
            kept.buffers, 1,
            "the freed large output is kept, not evicted"
        );
        assert!(kept.capacity_bytes >= large_bytes);

        let second = large_step(&mut scope, &x);
        assert_eq!(data_ptr(&second), first_ptr, "the second step reuses it");
        assert_eq!(
            scope.buffer_pool_stats().buffers,
            0,
            "checked out, not copied"
        );
        assert!(second.as_slice::<f64>().unwrap().iter().all(|&v| v == 2.0));
    }
    assert_eq!(engine.buffer_pool_limit_bytes(), SMALL_LIMIT);
    assert!(engine.buffer_pool_stats().capacity_bytes <= SMALL_LIMIT);
}

/// The caller's limit is restored when the scoped work returns an error and
/// when it unwinds; a limit the scope must not touch (already larger, or zero
/// = retention disabled) is left alone.
#[test]
fn scoped_limit_restored_on_error_and_unwind() {
    fn failing(engine: &mut dyn Engine) -> Result<(), &'static str> {
        let scope = RetentionScope::enter(engine, SCOPED_LIMIT);
        assert_eq!(scope.buffer_retention_limit_bytes(), Some(SCOPED_LIMIT));
        Err("step failed")
    }

    let mut engine = CpuEngine::serial();
    engine.set_buffer_pool_limit_bytes(SMALL_LIMIT);
    assert!(failing(&mut engine).is_err());
    assert_eq!(engine.buffer_pool_limit_bytes(), SMALL_LIMIT);

    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let scope = RetentionScope::enter(&mut engine, SCOPED_LIMIT);
        assert_eq!(scope.buffer_pool_limit_bytes(), SCOPED_LIMIT);
        panic!("step panicked");
    }));
    assert!(unwound.is_err());
    assert_eq!(engine.buffer_pool_limit_bytes(), SMALL_LIMIT);

    engine.set_buffer_pool_limit_bytes(1 << 30);
    drop(RetentionScope::enter(&mut engine, SCOPED_LIMIT));
    assert_eq!(engine.buffer_pool_limit_bytes(), 1 << 30);

    engine.set_buffer_pool_limit_bytes(0);
    {
        let scope = RetentionScope::enter(&mut engine, SCOPED_LIMIT);
        assert_eq!(scope.buffer_pool_limit_bytes(), 0);
    }
    assert_eq!(engine.buffer_pool_limit_bytes(), 0);
}

/// Through the plan: an execution whose largest temporary (a dense 64 x 64
/// step) exceeds the engine's limit returns the right values and leaves the
/// caller's limit as it was, after a clean run and after a refused one.
#[test]
fn plan_execution_restores_caller_limit() {
    let a = Tensor::from_vec_col_major(vec![64, 64], vec![1.0_f64; 64 * 64]).unwrap();
    let b = Tensor::from_vec_col_major(vec![64, 64], vec![1.0_f64; 64 * 64]).unwrap();
    let c = Tensor::from_vec_col_major(vec![64, 2], vec![1.0_f64; 128]).unwrap();
    let samples = Samples::new([u32::from(b'l')], 1, vec![1]);
    let plan = SampledEinsumPlan::prepare(
        &[&a, &b, &c],
        "ij,jk,kl->il",
        &samples,
        // `a b` first: a dense 64 x 64 temporary no sample touches.
        &SampleOptions::default()
            .einsum(EinsumOptions::default().optimize(EinsumOptimize::Path(vec![(0, 1), (0, 1)]))),
    )
    .unwrap();
    assert!(plan.retention_bytes > SMALL_LIMIT);
    let mut engine = CpuEngine::serial();
    engine.set_buffer_pool_limit_bytes(SMALL_LIMIT);

    let (y, _) = plan.execute_with_stats(&[&a, &b, &c], &mut engine).unwrap();
    assert!(y.as_slice::<f64>().unwrap().iter().all(|&v| v == 4096.0));
    assert_eq!(engine.buffer_pool_limit_bytes(), SMALL_LIMIT);

    let wrong = Tensor::from_vec_col_major(vec![64, 3], vec![1.0_f64; 192]).unwrap();
    assert!(plan
        .execute_with_stats(&[&a, &b, &wrong], &mut engine)
        .is_err());
    assert_eq!(engine.buffer_pool_limit_bytes(), SMALL_LIMIT);
}

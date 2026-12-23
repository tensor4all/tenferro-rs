use super::*;
use crate::Pool;
use crate::{Tensor, TensorRead};
use tenferro_tensor::{TensorDeviceTransfer, TensorElementwise, TensorStructural};

fn pool(threads: usize) -> Pool {
    Pool::builder().threads(threads).build().expect("test pool")
}

fn vector(values: &[f64]) -> Tensor {
    Tensor::from_vec_col_major(vec![values.len()], values.to_vec()).expect("vector")
}

fn engine_error(error: &crate::Error) -> Option<CpuEngineError> {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = source {
        if let Some(found) = current.downcast_ref::<CpuEngineError>() {
            return Some(*found);
        }
        source = current.source();
    }
    None
}

#[test]
fn serial_engine_has_no_pool_and_budget_one() {
    let mut engine = CpuEngine::serial();
    assert_eq!(engine.num_threads(), 1);
    assert_eq!(engine.exec().expect("serial token").budget(), 1);
}

#[test]
fn pooled_engine_budget_is_the_pool_size() {
    let mut engine = CpuEngine::new(pool(3));
    assert_eq!(engine.num_threads(), 3);
    assert_eq!(engine.exec().expect("pooled token").budget(), 3);
}

#[test]
fn operation_from_a_worker_of_a_different_pool_runs_on_the_engine() {
    let engine = std::sync::Mutex::new(CpuEngine::new(pool(2)));
    let a = vector(&[1.0, 2.0]);
    let outer = pool(1);
    // A worker of a different pool may call the engine; a worker of its own
    // pool may too, because the token enters the pool in place (no refusal).
    let ok = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                // `Pool` has no `install`; hand the closure to its only worker
                // through a token fork on a one-slot token.
                let token = threadteam::Exec::new(&outer, 1).unwrap();
                let slot = std::sync::Mutex::new(None);
                token.fork(1, |_, _| {
                    *slot.lock().unwrap() = Some(
                        engine
                            .lock()
                            .unwrap()
                            .add_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&a))
                            .map(|tensor| tensor.as_slice::<f64>().map(<[f64]>::to_vec)),
                    );
                });
                slot.into_inner().unwrap().expect("the job ran")
            })
            .join()
            .expect("foreign pool caller")
    });
    assert_eq!(ok.expect("add").expect("f64"), vec![2.0, 4.0]);
}

#[test]
fn panicking_operation_breaks_the_engine() {
    let mut engine = CpuEngine::serial();
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = engine.with_linalg_pool::<()>(|_, buffers| {
            let _scratch = <f64 as crate::buffer_pool::PoolScalar>::pool_acquire_zeroed(buffers, 8);
            panic!("exercise the broken flag");
        });
    }));
    assert!(unwind.is_err());
    assert!(engine.is_broken());
    let a = vector(&[1.0]);
    let error = engine
        .neg_read(TensorRead::from_tensor(&a))
        .expect_err("broken engine refuses work");
    assert_eq!(engine_error(&error), Some(CpuEngineError::Broken));
}

#[test]
fn engines_share_a_plan_cache_only_when_given_one() {
    let shared = CpuPlanCache::new();
    let first = CpuEngine::serial().with_plan_cache(shared.clone());
    let second = CpuEngine::serial().with_plan_cache(shared.clone());
    let private = CpuEngine::serial();
    assert!(first.plan_cache().shares_with(second.plan_cache()));
    assert!(!first.plan_cache().shares_with(private.plan_cache()));
}

#[test]
fn buffer_limit_and_reset_apply_to_this_engine() {
    let mut engine = CpuEngine::serial();
    let a = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6]).expect("matrix");
    let transposed = engine
        .transpose_read(TensorRead::from_tensor(&a), &[1, 0])
        .expect("transpose");
    tenferro_tensor::TensorBuffer::reclaim_buffer(&mut engine, transposed);
    assert!(engine.buffer_pool_len() > 0);
    engine.set_buffer_pool_limit_bytes(0);
    assert_eq!(engine.buffer_pool_limit_bytes(), 0);
    engine.reset_buffer_pool();
    assert_eq!(engine.buffer_pool_len(), 0);
    engine.clear_runtime_caches();
    assert_eq!(engine.runtime_cache_stats().clears, 1);
}

#[test]
fn batch_policy_setter_returns_previous() {
    let mut engine = CpuEngine::serial();
    let previous = engine.set_batch_policy(crate::CpuBatchPolicy::new(
        crate::CpuBatchStrategy::Sequential,
    ));
    assert_eq!(previous.strategy, crate::CpuBatchStrategy::Auto);
    assert_eq!(
        engine.batch_policy().strategy,
        crate::CpuBatchStrategy::Sequential
    );
}

#[test]
fn nested_engines_keep_their_pools_independent_and_match_the_serial_result() {
    use std::collections::HashSet;
    use std::sync::Barrier;

    const LARGE: usize = crate::tests::native_participants::LARGE_NATIVE_TEST_LEN;
    let mut serial = CpuEngine::serial();
    let (_, expected) = serial
        .with_linalg_pool(|exec, _| {
            Ok(crate::tests::native_participants::run_native_map_of_len(
                LARGE,
                false,
                exec.token(),
            ))
        })
        .expect("serial map");

    for k in [2_usize, 3] {
        for m in [2_usize, 4] {
            let barrier = std::sync::Arc::new(Barrier::new(k));
            let handles: Vec<_> = (0..k)
                .map(|_| {
                    let barrier = std::sync::Arc::clone(&barrier);
                    std::thread::spawn(move || {
                        let mut engine = CpuEngine::new(pool(m));
                        barrier.wait();
                        let (participants, output) = engine
                            .with_linalg_pool(|exec, _| {
                                Ok(crate::tests::native_participants::run_native_map_of_len(
                                    LARGE,
                                    true,
                                    exec.token(),
                                ))
                            })
                            .expect("nested map");
                        // The ledger counts live tasks per token: never more
                        // than the engine's budget, at any moment.
                        #[cfg(feature = "ledger")]
                        assert!(engine.take_ledger_max_live() <= m);
                        (participants, output)
                    })
                })
                .collect();

            let mut workers = HashSet::new();
            for handle in handles {
                let (participants, output) = handle.join().expect("nested caller");
                assert_eq!(output, expected, "k={k} m={m}");
                assert!(
                    participants.max_active() <= m,
                    "k={k} m={m}: {} workers ran at once",
                    participants.max_active()
                );
                assert!(
                    participants.thread_count() <= m,
                    "k={k} m={m}: {} workers participated",
                    participants.thread_count()
                );
                workers.extend(participants.thread_ids());
            }
            assert!(
                workers.len() <= k * m,
                "k={k} m={m}: {} tenferro-controlled workers across {k} engines",
                workers.len()
            );
        }
    }
}

#[test]
fn a_small_strided_operation_stays_on_the_calling_thread_without_a_pool_entry() {
    const SMALL: usize = 64;
    let mut serial = CpuEngine::serial();
    let (_, expected) = serial
        .with_linalg_pool(|exec, _| {
            Ok(crate::tests::native_participants::run_native_map_of_len(
                SMALL,
                false,
                exec.token(),
            ))
        })
        .expect("serial map");
    // A serial engine mints a serial token: no root, no pool.
    #[cfg(feature = "ledger")]
    assert!(serial.take_ledger_roots().is_empty());

    let mut engine = CpuEngine::new(pool(4));
    let caller = std::thread::current().id();
    let (participants, actual) = engine
        .with_linalg_pool(|exec, _| {
            Ok(crate::tests::native_participants::run_native_map_of_len(
                SMALL,
                false,
                exec.token(),
            ))
        })
        .expect("pooled map");
    assert_eq!(actual, expected);
    assert_eq!(participants.thread_ids(), vec![caller]);
    assert_eq!(participants.max_active(), 1);
    assert_eq!(participants.thread_count(), 1);
    #[cfg(feature = "ledger")]
    {
        let roots = engine.take_ledger_roots();
        assert!(!roots.is_empty());
        for root in roots {
            assert_eq!(threadteam::ledger::installs(root), 0);
        }
    }
    assert_eq!(std::thread::current().id(), caller);
}

#[test]
fn a_small_direct_faer_call_stays_on_the_calling_thread_without_a_pool_entry() {
    let mut engine = CpuEngine::new(pool(4));
    let caller = std::thread::current().id();
    let (same_thread, sequential, width) = engine
        .with_linalg_pool(|exec, _| {
            let width = exec
                .batch_decision(&cpueinsum::BatchQuery::new(1, 8.0))
                .item_threads;
            let observed = exec
                .token()
                .limit(std::num::NonZeroUsize::new(width).unwrap())
                .external(|granted| {
                    (
                        std::thread::current().id() == caller,
                        granted.get() == 1,
                        granted.get(),
                    )
                });
            Ok((observed.0, observed.1, width))
        })
        .expect("direct faer decision");
    assert!(same_thread);
    assert!(sequential);
    assert_eq!(width, 1);
    #[cfg(feature = "ledger")]
    assert_eq!(engine.take_ledger_installs(), 0);
}

#[test]
fn elementwise_families_match_serial_on_pooled_engines_at_one_two_and_four_threads() {
    let a = Tensor::from_vec_col_major(
        vec![4096],
        (0..4096)
            .map(|index| index as f64 * 0.25 - 7.0)
            .collect::<Vec<_>>(),
    )
    .expect("a");
    let b = Tensor::from_vec_col_major(
        vec![4096],
        (0..4096)
            .map(|index| (index % 13) as f64 + 1.5)
            .collect::<Vec<_>>(),
    )
    .expect("b");

    let mut serial = CpuEngine::serial();
    let serial_add = serial
        .add_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))
        .expect("serial add");
    let serial_mul = serial
        .mul_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))
        .expect("serial mul");

    for threads in [1, 2, 4] {
        let mut engine = CpuEngine::new(pool(threads));
        let add = engine
            .add_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))
            .expect("pooled add");
        let mul = engine
            .mul_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))
            .expect("pooled mul");
        assert_eq!(
            add.as_slice::<f64>().unwrap(),
            serial_add.as_slice::<f64>().unwrap()
        );
        assert_eq!(
            mul.as_slice::<f64>().unwrap(),
            serial_mul.as_slice::<f64>().unwrap()
        );
    }
}

#[test]
fn fast_paths_refuse_a_broken_engine_before_touching_storage() {
    let mut engine = CpuEngine::serial();
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = engine.with_linalg_pool::<()>(|_, _| panic!("break the engine"));
    }));
    assert!(unwind.is_err());
    assert!(engine.is_broken());

    let input = vector(&[1.0, 2.0]);
    let read = TensorRead::from_tensor(&input);
    let upload = engine
        .upload_host_tensor(read.clone())
        .expect_err("a broken engine refuses upload");
    let download = engine
        .download_to_host(read.clone())
        .expect_err("a broken engine refuses download");
    let reshape = engine
        .reshape_read(read, &[2])
        .expect_err("a broken engine refuses the small reshape fast path");
    for error in [upload, download, reshape] {
        assert_eq!(engine_error(&error), Some(CpuEngineError::Broken));
    }
}

fn carries_team(engine: &mut CpuEngine) -> bool {
    engine
        .with_linalg_pool(|exec, _| Ok(exec.token().carries_team()))
        .expect("token")
}

#[test]
fn a_multi_thread_engine_mints_team_tokens_and_smaller_engines_do_not() {
    for (mut engine, team) in [
        (CpuEngine::new(pool(3)), true),
        (CpuEngine::new(pool(1)), false),
        (CpuEngine::serial(), false),
    ] {
        assert_eq!(engine.has_team(), team);
        assert_eq!(carries_team(&mut engine), team);
    }
}

#[test]
fn exclusive_team_tokens_reuse_the_team_sequentially() {
    let mut resources = crate::contraction::ExecutionResources::new(Some(pool(3)));
    let policy = crate::CpuBatchPolicy::default();
    for _ in 0..2 {
        let mut exec = resources.exec(policy);
        assert!(exec.token().carries_team());
        assert_eq!(exec.budget(), 3);
    }
    let mut exec = resources.exec(policy);
    exec.token()
        .for_ranges(4096, std::num::NonZeroUsize::new(64).unwrap(), |_| {});
}

#[test]
fn two_engines_on_two_threads_each_lead_their_own_team_at_once() {
    // The per-lane pattern: engines are built on one thread and led from
    // scoped threads that are not workers of any engine's pool.
    let engines = [CpuEngine::new(pool(2)), CpuEngine::new(pool(2))];
    let barrier = std::sync::Barrier::new(2);
    let a = vector(&(0..4096).map(f64::from).collect::<Vec<_>>());
    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = engines
            .into_iter()
            .map(|mut engine| {
                let (barrier, a) = (&barrier, &a);
                scope.spawn(move || {
                    // Both teams are led at the same moment.
                    let team = engine
                        .with_linalg_pool(|exec, _| {
                            let team = exec.token().carries_team();
                            barrier.wait();
                            Ok(team)
                        })
                        .expect("token");
                    let sum = engine
                        .add_read(TensorRead::from_tensor(a), TensorRead::from_tensor(a))
                        .expect("add");
                    (team, sum.as_slice::<f64>().expect("f64")[4095])
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(results, vec![(true, 8190.0), (true, 8190.0)]);
}

#[test]
fn with_exec_lends_the_full_budget_and_breaks_the_engine_on_panic() {
    let mut engine = CpuEngine::new(pool(2));
    let caller = std::thread::current().id();
    let (budget, same_thread) = engine
        .with_exec(|exec| (exec.budget(), std::thread::current().id() == caller))
        .expect("healthy engine");
    assert_eq!(budget, engine.num_threads());
    assert!(same_thread);

    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.with_exec(|_| panic!("break the engine"))
    }));
    assert!(unwind.is_err());
    let error = engine.with_exec(|_| ()).expect_err("broken engine refuses");
    assert_eq!(engine_error(&error), Some(CpuEngineError::Broken));
}

#[test]
fn engine_wide_cache_controls_cover_the_extension_store() {
    use tenferro_runtime::{ExecutionEngine, ExtensionCacheKey};

    let mut engine = CpuEngine::serial();
    let before = engine.runtime_cache_stats();
    let key = ExtensionCacheKey::new("tenferro-cpu.test.engine-controls.v1", "entries", 0);
    let mut caches = engine.take_extension_caches();
    caches.put(key, 7_u64, 96);
    engine.restore_extension_caches(caches);

    let stored = engine.runtime_cache_stats();
    assert_eq!(stored.entries, before.entries + 1);
    assert_eq!(stored.retained_bytes, before.retained_bytes + 96);
    assert_eq!(
        (stored.hits, stored.misses, stored.evictions),
        (before.hits, before.misses, before.evictions),
        "extension store events stay out of the plan counters"
    );

    engine.clear_runtime_caches();
    let cleared = engine.runtime_cache_stats();
    assert_eq!((cleared.entries, cleared.retained_bytes), (0, 0));
    let mut caches = engine.take_extension_caches();
    assert!(caches.get::<u64>(&key).is_none());
    engine.restore_extension_caches(caches);
}

#[test]
fn extension_cache_limits_shrink_evicts_immediately() {
    use std::num::NonZeroUsize;
    use tenferro_runtime::{ExecutionEngine, ExtensionCacheKey, ExtensionCacheLimits};

    let mut engine = CpuEngine::serial();
    let first = ExtensionCacheKey::new("tenferro-cpu.test.limits.v1", "entries", 1);
    let second = ExtensionCacheKey::new("tenferro-cpu.test.limits.v1", "entries", 2);
    let mut caches = engine.take_extension_caches();
    assert!(caches.put(first, 1_u64, 48));
    assert!(caches.put(second, 2_u64, 48));
    engine.restore_extension_caches(caches);

    assert_eq!(
        engine.extension_cache_limits(),
        ExtensionCacheLimits::default()
    );
    assert_eq!(engine.runtime_cache_stats().entries, 2);

    let limits =
        ExtensionCacheLimits::default().with_max_retained_bytes(NonZeroUsize::new(48).unwrap());
    engine.set_extension_cache_limits(limits);

    assert_eq!(engine.extension_cache_limits(), limits);
    let stats = engine.runtime_cache_stats();
    assert_eq!(stats.entries, 1);
    assert_eq!(stats.retained_bytes, 48);

    let mut caches = engine.take_extension_caches();
    assert!(caches.get::<u64>(&first).is_none());
    assert_eq!(caches.get::<u64>(&second), Some(&2));
    engine.restore_extension_caches(caches);
}

#[test]
fn extension_cache_limits_set_while_lent_apply_on_restore() {
    use std::num::NonZeroUsize;
    use tenferro_runtime::{ExecutionEngine, ExtensionCacheKey, ExtensionCacheLimits};

    let mut engine = CpuEngine::serial();
    let configured =
        ExtensionCacheLimits::default().with_max_retained_bytes(NonZeroUsize::new(96).unwrap());
    engine.set_extension_cache_limits(configured);

    let first = ExtensionCacheKey::new("tenferro-cpu.test.pending.v1", "entries", 1);
    let second = ExtensionCacheKey::new("tenferro-cpu.test.pending.v1", "entries", 2);
    let mut caches = engine.take_extension_caches();
    assert_eq!(
        engine.extension_cache_limits(),
        configured,
        "lending keeps reporting the store's active limits"
    );
    assert!(caches.put(first, 1_u64, 48));
    assert!(caches.put(second, 2_u64, 48));

    let limits =
        ExtensionCacheLimits::default().with_max_retained_bytes(NonZeroUsize::new(48).unwrap());
    engine.set_extension_cache_limits(limits);
    assert_eq!(engine.extension_cache_limits(), limits);

    engine.restore_extension_caches(caches);
    assert_eq!(engine.extension_cache_limits(), limits);
    let stats = engine.runtime_cache_stats();
    assert_eq!(stats.entries, 1);
    assert_eq!(stats.retained_bytes, 48);

    let caches = engine.take_extension_caches();
    assert_eq!(
        engine.extension_cache_limits(),
        limits,
        "a later lend keeps reporting the restored limits"
    );
    engine.restore_extension_caches(caches);
}

#[test]
fn dispatch_costs_price_every_width_as_the_engines_token_does() {
    use std::num::NonZeroUsize;
    use threadteam::DispatchKind;
    for mut engine in [CpuEngine::new(pool(3)), CpuEngine::serial()] {
        let costs = *engine.dispatch_costs();
        let team = engine.has_team();
        let budget = engine.num_threads();
        let mut exec = engine.exec().expect("token");
        for width in (1..=budget).filter_map(NonZeroUsize::new) {
            let expected = if team && width.get() >= 2 {
                costs.cost(DispatchKind::Team, width)
            } else {
                std::time::Duration::MAX
            };
            assert_eq!(exec.token().dispatch_cost(width), expected, "width {width}");
        }
    }
}

#[test]
fn with_guard_has_the_entry_and_unwind_contract_of_with_exec() {
    for (mut engine, panicking_entry) in [
        (CpuEngine::new(pool(2)), "with_guard"),
        (CpuEngine::new(pool(2)), "with_exec"),
        (CpuEngine::serial(), "with_guard"),
    ] {
        let policy = crate::CpuBatchPolicy::new(crate::CpuBatchStrategy::Outer);
        engine.set_batch_policy(policy);
        let caller = std::thread::current().id();
        let (seen, same_thread) = engine
            .with_guard(|ctx| (ctx.batch_policy(), std::thread::current().id() == caller))
            .expect("healthy engine");
        assert_eq!(seen, policy);
        assert!(same_thread);

        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if panicking_entry == "with_guard" {
                let _ = engine.with_guard(|_| panic!("break the engine"));
            } else {
                let _ = engine.with_exec(|_| panic!("break the engine"));
            }
        }));
        assert!(unwind.is_err());
        assert!(engine.is_broken(), "{panicking_entry}");
        let guard = engine
            .with_guard(|_| ())
            .expect_err("broken engine refuses");
        let exec = engine.with_exec(|_| ()).expect_err("broken engine refuses");
        assert_eq!(engine_error(&guard), Some(CpuEngineError::Broken));
        assert_eq!(engine_error(&exec), Some(CpuEngineError::Broken));
    }
}

#[cfg(feature = "ledger")]
#[test]
fn with_guard_mints_no_token_where_with_exec_mints_one() {
    let mut engine = CpuEngine::new(pool(3));
    assert!(engine.has_team());
    engine.with_guard(|_| ()).expect("healthy engine");
    assert!(engine.take_ledger_roots().is_empty());
    engine.with_exec(|_| ()).expect("healthy engine");
    assert_eq!(engine.take_ledger_roots().len(), 1);
}

#[test]
fn with_guard_bounds_the_workspace_it_lends_on_return_and_unwind() {
    fn grow(ctx: &SerialCtx<'_>) {
        let req = cpueinsum::WorkspaceReq {
            a_bytes: 4096,
            ..Default::default()
        };
        ctx.workspace().with_worker(&req, &mut |_, _, _| {});
    }
    for (limit, retained) in [(0, 0), (usize::MAX, 4096)] {
        let mut engine = CpuEngine::serial();
        engine.set_buffer_pool_limit_bytes(limit);
        let before = engine.runtime_cache_stats().retained_bytes;
        engine.with_guard(|ctx| grow(&ctx)).expect("healthy engine");
        let after = engine.runtime_cache_stats().retained_bytes;
        assert_eq!(after - before, retained, "return, limit {limit}");

        let mut engine = CpuEngine::serial();
        engine.set_buffer_pool_limit_bytes(limit);
        let before = engine.runtime_cache_stats().retained_bytes;
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = engine.with_guard(|ctx| {
                grow(&ctx);
                panic!("break the engine")
            });
        }));
        assert!(unwind.is_err());
        let after = engine.runtime_cache_stats().retained_bytes;
        assert_eq!(after - before, retained, "unwind, limit {limit}");
    }
}

#[cfg(feature = "ledger")]
fn assert_inert_roots(op: &str, pass: &str, roots: &[u64]) {
    assert!(
        !roots.is_empty(),
        "{op} ({pass}): a pooled engine mints one exclusive token root"
    );
    for &root in roots {
        assert_eq!(
            threadteam::ledger::team_activations(root),
            0,
            "{op} ({pass}): width-1 op must not activate the team"
        );
        assert_eq!(
            threadteam::ledger::installs(root),
            0,
            "{op} ({pass}): width-1 op must not enter the pool"
        );
        assert_eq!(
            threadteam::ledger::max_live(root),
            0,
            "{op} ({pass}): width-1 op must run inline"
        );
    }
}

#[cfg(feature = "ledger")]
#[test]
fn width_one_ops_do_not_activate_the_team_on_a_pooled_engine() {
    use tenferro_tensor::{
        ContractionScalar, DotGeneralAccumulation, DotGeneralConfig, Engine, GatherConfig,
        PadConfig, ScatterConfig, SessionCachedDot, SliceConfig, TensorAnalytic, TensorDot,
        TensorFusion, TensorIndexing, TensorReduction, TensorStructural, TensorView, TensorWrite,
        TypedTensorView,
    };

    let mut pooled = CpuEngine::new(pool(8));
    assert!(pooled.has_team());
    let mut serial = CpuEngine::serial();

    let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f32, 2.0, 3.0, 4.0]).unwrap();
    let b = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f32, 0.0, 0.0, 1.0]).unwrap();
    let c32a = Tensor::from_vec_col_major(
        vec![2, 2],
        vec![
            tenferro_tensor::Complex32::new(1.0, 0.0),
            tenferro_tensor::Complex32::new(2.0, 0.0),
            tenferro_tensor::Complex32::new(3.0, 0.0),
            tenferro_tensor::Complex32::new(4.0, 0.0),
        ],
    )
    .unwrap();
    let c32b = Tensor::from_vec_col_major(
        vec![2, 2],
        vec![
            tenferro_tensor::Complex32::new(1.0, 0.0),
            tenferro_tensor::Complex32::new(0.0, 0.0),
            tenferro_tensor::Complex32::new(0.0, 0.0),
            tenferro_tensor::Complex32::new(1.0, 0.0),
        ],
    )
    .unwrap();
    let dot = DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };
    let indices = Tensor::from_vec_col_major(vec![1, 1], vec![1_i64]).unwrap();
    let starts = Tensor::from_vec_col_major(vec![2], vec![1_i64, 0]).unwrap();
    let update = Tensor::from_vec_col_major(vec![1, 2], vec![8.0_f32, 9.0]).unwrap();
    let upd_starts = Tensor::from_vec_col_major(vec![2], vec![1_i64, 0]).unwrap();
    let gather_cfg = GatherConfig {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 2],
    };
    let scatter_cfg = ScatterConfig {
        update_window_dims: vec![1],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    };
    let slice_cfg = SliceConfig {
        starts: vec![0, 0],
        limits: vec![1, 2],
        strides: vec![1, 1],
    };
    let pad_cfg = PadConfig {
        edge_padding_low: vec![0, 0],
        edge_padding_high: vec![1, 1],
        interior_padding: vec![0, 0],
    };

    // Every small operation runs twice on the same pooled engine, with the
    // ledger roots drained between calls. The token is minted each time (the
    // exclusive root) but the team is never activated.
    macro_rules! check_inline {
        ($name:literal, $op:expr) => {{
            let mut op: Box<dyn FnMut(&mut CpuEngine) -> crate::Result<()>> = Box::new($op);
            for pass in ["first", "second"] {
                let _ = pooled.take_ledger_roots();
                op(&mut pooled).expect($name);
                let roots = pooled.take_ledger_roots();
                assert_inert_roots($name, pass, &roots);
            }
            let _ = pooled.take_ledger_roots();
            op(&mut serial).expect($name);
        }};
    }

    check_inline!("exp", |e: &mut CpuEngine| {
        let _ = e.exp_read(TensorRead::from_tensor(&a))?;
        Ok(())
    });
    check_inline!("add", |e: &mut CpuEngine| {
        let _ = e.add_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&a))?;
        Ok(())
    });
    check_inline!("reduce_sum", |e: &mut CpuEngine| {
        let _ = e.reduce_sum_read(TensorRead::from_tensor(&a), &[0, 1])?;
        Ok(())
    });
    check_inline!("transpose", |e: &mut CpuEngine| {
        let _ = e.transpose_read(TensorRead::from_tensor(&a), &[1, 0])?;
        Ok(())
    });
    check_inline!("allocating_dot", |e: &mut CpuEngine| {
        let _ = e.dot_general_read(
            TensorRead::from_tensor(&a),
            TensorRead::from_tensor(&b),
            &dot,
        )?;
        Ok(())
    });
    check_inline!("c32_conjugated_dot", |e: &mut CpuEngine| {
        let _ = e.dot_general_with_conj_read(
            TensorRead::from_tensor(&c32a),
            TensorRead::from_tensor(&c32b),
            &dot,
            true,
            false,
        )?;
        Ok(())
    });
    check_inline!("cached_dot", |e: &mut CpuEngine| {
        let _ = e.dot_general_read_cached(
            Some(0),
            TensorRead::from_tensor(&a),
            TensorRead::from_tensor(&b),
            &dot,
        )?;
        Ok(())
    });
    check_inline!("cached_conj_dot", |e: &mut CpuEngine| {
        let _ = e.dot_general_with_conj_read_cached(
            Some(1),
            TensorRead::from_tensor(&c32a),
            TensorRead::from_tensor(&c32b),
            &dot,
            true,
            false,
        )?;
        Ok(())
    });
    check_inline!("cached_accum", |e: &mut CpuEngine| {
        let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f32; 4]).unwrap();
        e.dot_general_read_into_accum_cached(
            Some(2),
            TensorRead::from_tensor(&a),
            TensorRead::from_tensor(&b),
            &dot,
            DotGeneralAccumulation::overwrite(a.dtype()).unwrap(),
            TensorWrite::from_tensor(&mut out),
        )?;
        Ok(())
    });

    // The compact rank-2 overwrite fills the L1 table on its first call and
    // replays the plan directly (no token at all) on its second.
    {
        let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f32; 4]).unwrap();
        let _ = pooled.take_ledger_roots();
        pooled
            .dot_general_read_into(
                TensorRead::from_tensor(&a),
                TensorRead::from_tensor(&b),
                &dot,
                TensorWrite::from_tensor(&mut out),
            )
            .expect("first dot_into overwrite");
        let first = pooled.take_ledger_roots();
        assert_eq!(first.len(), 1, "first dot_into overwrite mints one token");
        assert_inert_roots("dot_into_overwrite", "first", &first);

        pooled
            .dot_general_read_into(
                TensorRead::from_tensor(&a),
                TensorRead::from_tensor(&b),
                &dot,
                TensorWrite::from_tensor(&mut out),
            )
            .expect("second dot_into overwrite");
        let second = pooled.take_ledger_roots();
        assert!(
            second.is_empty(),
            "warm direct L1 replay of dot_into overwrite mints no token"
        );
    }

    check_inline!("beta_one_accum", |e: &mut CpuEngine| {
        let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f32; 4]).unwrap();
        e.dot_general_read_into_accum(
            TensorRead::from_tensor(&a),
            TensorRead::from_tensor(&b),
            &dot,
            DotGeneralAccumulation {
                lhs_conj: false,
                rhs_conj: false,
                alpha: ContractionScalar::F32(1.0),
                beta: ContractionScalar::F32(1.0),
            },
            TensorWrite::from_tensor(&mut out),
        )?;
        Ok(())
    });
    check_inline!("vdot", |e: &mut CpuEngine| {
        let _ = e.vdot_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))?;
        Ok(())
    });
    check_inline!("gather", |e: &mut CpuEngine| {
        let _ = e.gather_read(
            TensorRead::from_tensor(&a),
            TensorRead::from_tensor(&indices),
            &gather_cfg,
        )?;
        Ok(())
    });
    check_inline!("scatter", |e: &mut CpuEngine| {
        let _ = e.scatter_read(
            TensorRead::from_tensor(&a),
            TensorRead::from_tensor(&indices),
            TensorRead::from_tensor(&update),
            &scatter_cfg,
        )?;
        Ok(())
    });
    check_inline!("dynamic_slice", |e: &mut CpuEngine| {
        let _ = e.dynamic_slice_read(
            TensorRead::from_tensor(&a),
            TensorRead::from_tensor(&starts),
            &[1, 2],
        )?;
        Ok(())
    });
    check_inline!("dynamic_update_slice", |e: &mut CpuEngine| {
        let _ = e.dynamic_update_slice_read(
            TensorRead::from_tensor(&a),
            TensorRead::from_tensor(&update),
            TensorRead::from_tensor(&upd_starts),
        )?;
        Ok(())
    });
    check_inline!("slice", |e: &mut CpuEngine| {
        let _ = e.slice_read(TensorRead::from_tensor(&a), &slice_cfg)?;
        Ok(())
    });
    check_inline!("pad", |e: &mut CpuEngine| {
        let _ = e.pad_read(TensorRead::from_tensor(&a), &pad_cfg)?;
        Ok(())
    });
    check_inline!("concatenate", |e: &mut CpuEngine| {
        let _ = e.concatenate_read(
            &[TensorRead::from_tensor(&a), TensorRead::from_tensor(&b)],
            0,
        )?;
        Ok(())
    });
    check_inline!("reverse", |e: &mut CpuEngine| {
        let _ = e.reverse_read(TensorRead::from_tensor(&a), &[0])?;
        Ok(())
    });
    check_inline!("softmax", |e: &mut CpuEngine| {
        let _ = e.softmax_row_read(TensorRead::from_tensor(&a), None, 0, false)?;
        Ok(())
    });
    check_inline!("view_exp", |e: &mut CpuEngine| {
        let data = [1.0_f32, 2.0, 3.0, 4.0];
        let view = TypedTensorView::from_col_major(&[2, 2], &data).unwrap();
        let read = TensorRead::from_view(TensorView::F32(view));
        let _ = e.exp_read(read)?;
        Ok(())
    });
    check_inline!("typed_copy", |e: &mut CpuEngine| {
        let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f32; 4]).unwrap();
        e.copy_read_into(
            TensorRead::from_tensor(&a),
            TensorWrite::from_tensor(&mut out),
        )?;
        Ok(())
    });
    {
        let a3 = Tensor::from_vec_col_major(vec![2, 2, 2], vec![1.0_f32; 8]).unwrap();
        let b2 = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f32; 4]).unwrap();
        let dot3 = DotGeneralConfig {
            lhs_contracting_dims: [2].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        };
        check_inline!("non_rank2_dot", |e: &mut CpuEngine| {
            let _ = e.dot_general_read(
                TensorRead::from_tensor(&a3),
                TensorRead::from_tensor(&b2),
                &dot3,
            )?;
            Ok(())
        });
    }
    #[cfg(feature = "fused")]
    {
        let lhs = Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
        let rhs = Tensor::from_vec_col_major(vec![4], vec![10.0_f64, 20.0, 30.0, 40.0]).unwrap();
        let plan = tenferro_tensor::backend::ElementwiseFusionPlan::new(
            tenferro_tensor::DType::F64,
            2,
            vec![3],
            vec![
                tenferro_tensor::backend::ElementwiseFusionInst::new(
                    tenferro_tensor::backend::ElementwiseFusionOp::Add,
                    vec![0, 1],
                ),
                tenferro_tensor::backend::ElementwiseFusionInst::new(
                    tenferro_tensor::backend::ElementwiseFusionOp::Multiply,
                    vec![2, 0],
                ),
            ],
        );
        check_inline!("fusion", |e: &mut CpuEngine| {
            // Below the fused executor's floor this declines with `Ok(None)`;
            // either way the entry minted its token without activating the team.
            let _ = e.execute_elementwise_fusion(&[&lhs, &rhs], &plan)?;
            Ok(())
        });
    }
    {
        let _ = pooled.take_ledger_roots();
        pooled
            .with_exec(|exec| assert_eq!(exec.budget(), 8))
            .unwrap();
        let roots = pooled.take_ledger_roots();
        assert_inert_roots("provider_with_exec", "call", &roots);
    }

    // The four-op regression values still match the serial engine.
    assert_eq!(
        pooled
            .exp_read(TensorRead::from_tensor(&a))
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        serial
            .exp_read(TensorRead::from_tensor(&a))
            .unwrap()
            .as_slice::<f32>()
            .unwrap()
    );
    assert_eq!(
        pooled
            .add_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&a))
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        serial
            .add_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&a))
            .unwrap()
            .as_slice::<f32>()
            .unwrap()
    );
    assert_eq!(
        pooled
            .reduce_sum_read(TensorRead::from_tensor(&a), &[0, 1])
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        serial
            .reduce_sum_read(TensorRead::from_tensor(&a), &[0, 1])
            .unwrap()
            .as_slice::<f32>()
            .unwrap()
    );
    assert_eq!(
        pooled
            .transpose_read(TensorRead::from_tensor(&a), &[1, 0])
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        serial
            .transpose_read(TensorRead::from_tensor(&a), &[1, 0])
            .unwrap()
            .as_slice::<f32>()
            .unwrap()
    );
}

#[cfg(feature = "ledger")]
#[test]
fn large_ops_activate_the_team_once_within_budget() {
    use tenferro_tensor::{
        DotGeneralConfig, TensorAnalytic, TensorDot, TensorIndexing, TensorReduction,
        TensorStructural,
    };

    const N: usize = 512;
    let big = Tensor::from_vec_col_major(vec![N, N], vec![0.25_f32; N * N]).unwrap();
    let other = Tensor::from_vec_col_major(vec![N, N], vec![0.5_f32; N * N]).unwrap();
    let dot = DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };

    let mut engine = CpuEngine::new(pool(4));
    macro_rules! check_parallel {
        ($name:literal, $op:expr) => {{
            let _ = engine.take_ledger_roots();
            $op(&mut engine);
            let roots = engine.take_ledger_roots();
            let activations: usize = roots
                .iter()
                .map(|&root| threadteam::ledger::team_activations(root))
                .sum();
            assert_eq!(
                activations, 1,
                "{}: a large op activates the team exactly once",
                $name
            );
            for root in roots {
                assert!(
                    threadteam::ledger::max_live(root) <= 4,
                    "{}: live tasks must stay within the engine budget",
                    $name
                );
            }
        }};
    }

    check_parallel!("exp", |e: &mut CpuEngine| {
        let _ = e.exp_read(TensorRead::from_tensor(&big)).unwrap();
    });
    check_parallel!("reduce_sum", |e: &mut CpuEngine| {
        let _ = e
            .reduce_sum_read(TensorRead::from_tensor(&big), &[0, 1])
            .unwrap();
    });
    check_parallel!("transpose", |e: &mut CpuEngine| {
        let _ = e
            .transpose_read(TensorRead::from_tensor(&big), &[1, 0])
            .unwrap();
    });
    check_parallel!("reverse", |e: &mut CpuEngine| {
        let _ = e.reverse_read(TensorRead::from_tensor(&big), &[0]).unwrap();
    });
    check_parallel!("dot", |e: &mut CpuEngine| {
        let _ = e
            .dot_general_read(
                TensorRead::from_tensor(&big),
                TensorRead::from_tensor(&other),
                &dot,
            )
            .unwrap();
    });
}

#[cfg(feature = "ledger")]
#[test]
fn multi_phase_token_reborrow_activates_once() {
    let mut engine = CpuEngine::new(pool(4));
    let _ = engine.take_ledger_roots();
    engine
        .with_exec(|exec| {
            let grain = std::num::NonZeroUsize::new(64).unwrap();
            exec.token().for_ranges(100_000, grain, |_| {});
            exec.token().for_ranges(100_000, grain, |_| {});
        })
        .expect("two phases");
    let roots = engine.take_ledger_roots();
    assert_eq!(roots.len(), 1, "one root for the whole entry");
    let activations: usize = roots
        .iter()
        .map(|&root| threadteam::ledger::team_activations(root))
        .sum();
    assert_eq!(activations, 1, "two phases share one activation");
    assert!(threadteam::ledger::max_live(roots[0]) <= 4);
}

#[test]
fn reclaim_compact_subrange_returns_only_the_original_block() {
    use tenferro_tensor::{SliceConfig, TensorBuffer, TensorValue};

    let mut engine = CpuEngine::serial();
    engine.set_buffer_pool_limit_bytes(1024);
    let mut output = engine.uninit_output::<f64>(vec![4]).unwrap();
    let pointer = output.as_uninit_slice_mut().as_ptr();
    output
        .as_uninit_slice_mut()
        .fill(std::mem::MaybeUninit::new(1.0));
    // SAFETY: every element was initialized above.
    let tensor = unsafe { output.assume_init() }.unwrap();
    let value = TensorValue::from_tensor(Tensor::from_typed(tensor))
        .slice_view(&SliceConfig {
            starts: vec![1],
            limits: vec![3],
            strides: vec![1],
        })
        .unwrap();
    let (group, slot, _, _) = value.try_into_group_parts().unwrap();
    let subrange = Tensor::from_group(group, slot).unwrap();
    assert_eq!(subrange.shape(), &[2]);
    assert_eq!(engine.buffer_pool_cache_stats().entries, 0);

    engine.reclaim_buffer(subrange);
    let stats = engine.buffer_pool_cache_stats();
    assert_eq!((stats.entries, stats.retained_bytes), (1, 32));
    let mut reused = engine.uninit_output::<f64>(vec![4]).unwrap();
    assert_eq!(reused.as_uninit_slice_mut().as_ptr(), pointer);
    assert_eq!(engine.buffer_pool_cache_stats().hits, 1);
}

#[test]
fn buffer_pool_cache_stats_forwards_hits_misses_evictions_and_clears() {
    let mut engine = CpuEngine::serial();
    let initial = engine.buffer_pool_cache_stats();
    assert_eq!(
        (
            initial.entries,
            initial.hits,
            initial.misses,
            initial.clears
        ),
        (0, 0, 0, 0)
    );

    let tensor =
        tenferro_tensor::TypedTensor::<f64>::from_vec_col_major(vec![4], vec![9.0; 4]).unwrap();
    tenferro_tensor::TensorBuffer::reclaim_buffer(&mut engine, Tensor::from_typed(tensor));
    let stored = engine.buffer_pool_cache_stats();
    assert_eq!(stored.entries, 1);
    assert_eq!(stored.hits, 0);

    let output = engine.uninit_output::<f64>(vec![4]).unwrap();
    let hit = engine.buffer_pool_cache_stats();
    assert_eq!(hit.entries, 0);
    assert_eq!(hit.hits, 1);
    drop(output);

    let _larger = engine.uninit_output::<f64>(vec![8]).unwrap();
    let miss = engine.buffer_pool_cache_stats();
    assert_eq!(miss.misses, 1);
    drop(_larger);

    engine.reset_buffer_pool();
    let cleared = engine.buffer_pool_cache_stats();
    assert_eq!(cleared.entries, 0);
    assert_eq!((cleared.hits, cleared.misses, cleared.clears), (1, 1, 1));

    let tensor =
        tenferro_tensor::TypedTensor::<f64>::from_vec_col_major(vec![8], vec![1.0; 8]).unwrap();
    tenferro_tensor::TensorBuffer::reclaim_buffer(&mut engine, Tensor::from_typed(tensor));
    engine.set_buffer_pool_limit_bytes(0);
    let evicted = engine.buffer_pool_cache_stats();
    assert_eq!(evicted.entries, 0);
    assert_eq!(evicted.evictions, 1);
}

#[test]
fn reclaim_buffer_retains_global_spare_capacity_for_empty_and_scalar_tensors() {
    use std::mem::size_of;
    use tenferro_tensor::{TensorBuffer, TypedTensor};

    let mut engine = CpuEngine::serial();

    let empty_with_spare = Vec::<f64>::with_capacity(8);
    assert_eq!(empty_with_spare.capacity(), 8);
    let empty_ptr = empty_with_spare.as_ptr();
    let empty_tensor = TypedTensor::<f64>::from_vec_col_major(vec![0], empty_with_spare).unwrap();
    engine.reclaim_buffer(Tensor::from_typed(empty_tensor));
    let stats = engine.buffer_pool_cache_stats();
    assert_eq!(
        (stats.entries, stats.retained_bytes),
        (1, 8 * size_of::<f64>())
    );
    let mut reused = engine.uninit_output::<f64>(vec![8]).unwrap();
    assert_eq!(
        reused.as_uninit_slice_mut().as_ptr().cast::<f64>(),
        empty_ptr
    );
    drop(reused);
    engine.reset_buffer_pool();

    let mut one_with_spare = Vec::<f64>::with_capacity(8);
    one_with_spare.push(2.5);
    assert_eq!(one_with_spare.capacity(), 8);
    let one_ptr = one_with_spare.as_ptr();
    let scalar_tensor = TypedTensor::<f64>::from_vec_col_major(vec![1], one_with_spare).unwrap();
    engine.reclaim_buffer(Tensor::from_typed(scalar_tensor));
    let stats = engine.buffer_pool_cache_stats();
    assert_eq!(
        (stats.entries, stats.retained_bytes),
        (1, 8 * size_of::<f64>())
    );
    let mut reused = engine.uninit_output::<f64>(vec![8]).unwrap();
    assert_eq!(reused.as_uninit_slice_mut().as_ptr().cast::<f64>(), one_ptr);
    drop(reused);
    engine.reset_buffer_pool();

    let cap1 = vec![2.5_f64];
    assert_eq!(cap1.capacity(), 1);
    let cap1_tensor = TypedTensor::<f64>::from_vec_col_major(vec![1], cap1).unwrap();
    engine.reclaim_buffer(Tensor::from_typed(cap1_tensor));
    let stats = engine.buffer_pool_cache_stats();
    assert_eq!((stats.entries, stats.retained_bytes), (0, 0));
}

#[test]
fn cpu_engine_new_warns_and_falls_back_to_usable_serial_engine_on_team_refusal() {
    use crate::contraction::TeamReservationTestGuard;
    use std::time::Duration;

    let guard = TeamReservationTestGuard::install(
        Duration::from_millis(15),
        Duration::from_millis(1),
        None,
        threadteam::Refused::Unavailable,
    );
    let test_pool = pool(4);
    let expected_costs = test_pool.dispatch_costs();
    let mut engine = CpuEngine::new(test_pool);

    assert!(!engine.has_team());
    assert_eq!(engine.num_threads(), 1);
    assert_eq!(*engine.dispatch_costs(), expected_costs);

    // Best-effort fallback still produces a usable serial engine.
    let a = vector(&[1.0, 2.0, 3.0]);
    let b = vector(&[4.0, 5.0, 6.0]);
    let sum = engine
        .add_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))
        .expect("serial fallback engine runs operations");
    assert_eq!(sum.as_slice::<f64>().unwrap(), &[5.0, 7.0, 9.0]);

    // The refusal must not be silent: one diagnostic naming requested width,
    // retry duration, refusal reason, and has_team() == false.
    let warnings = guard.warnings();
    assert_eq!(
        warnings.len(),
        1,
        "expected one fallback warning, got: {warnings:?}"
    );
    let warning = &warnings[0];
    assert!(
        warning.contains("4"),
        "warning missing requested width: {warning}"
    );
    assert!(
        warning.contains("has_team() == false"),
        "warning missing has_team() == false: {warning}"
    );
    assert!(
        warning.contains("num_threads() == 1"),
        "warning missing num_threads() == 1: {warning}"
    );
    assert!(
        warning.contains(&threadteam::Refused::Unavailable.to_string()),
        "warning missing refusal reason: {warning}"
    );
}

#[test]
fn cpu_engine_new_warns_on_every_fallback_and_never_for_single_worker_pool() {
    use crate::contraction::TeamReservationTestGuard;
    use std::time::Duration;

    let guard = TeamReservationTestGuard::install(
        Duration::from_millis(10),
        Duration::from_millis(1),
        None,
        threadteam::Refused::Unavailable,
    );

    // A one-worker pool never reserves a team and emits no warning.
    let one = CpuEngine::new(pool(1));
    assert!(!one.has_team());
    assert_eq!(one.num_threads(), 1);
    assert!(guard.warnings().is_empty());

    // Every failed multi-worker fallback emits its own diagnostic.
    let first = CpuEngine::new(pool(2));
    let second = CpuEngine::new(pool(3));
    assert!(!first.has_team());
    assert!(!second.has_team());

    let warnings = guard.warnings();
    assert_eq!(
        warnings.len(),
        2,
        "expected one warning per fallback: {warnings:?}"
    );
    assert!(
        warnings[0].contains("2 workers"),
        "first warning: {}",
        warnings[0]
    );
    assert!(
        warnings[1].contains("3 workers"),
        "second warning: {}",
        warnings[1]
    );
}

#[test]
fn cpu_engine_new_transient_refusal_recovers_without_warning() {
    use crate::contraction::TeamReservationTestGuard;
    use std::time::Duration;

    let guard = TeamReservationTestGuard::install(
        Duration::from_secs(10),
        Duration::from_millis(1),
        Some(2),
        threadteam::Refused::Unavailable,
    );

    let engine = CpuEngine::new(pool(2));
    assert!(engine.has_team());
    assert_eq!(engine.num_threads(), 2);
    assert!(
        guard.warnings().is_empty(),
        "transient refusal that recovers must not warn: {:?}",
        guard.warnings()
    );
}

#[test]
fn cpu_engine_try_new_returns_typed_error_with_pool_and_no_warning_on_refusal() {
    use crate::contraction::TeamReservationTestGuard;
    use std::error::Error as _;
    use std::time::Duration;

    let budget = Duration::from_millis(15);
    let guard = TeamReservationTestGuard::install(
        budget,
        Duration::from_millis(1),
        None,
        threadteam::Refused::Unavailable,
    );

    let err = CpuEngine::try_new(pool(4)).expect_err("persistent refusal returns Err");
    assert_eq!(err.requested_width(), 4);
    assert!(err.elapsed() >= budget);
    assert_eq!(err.reason(), threadteam::Refused::Unavailable);
    assert_eq!(
        err.source()
            .and_then(|s| s.downcast_ref::<threadteam::Refused>()),
        Some(&threadteam::Refused::Unavailable)
    );
    let display = err.to_string();
    assert!(
        display.contains("4 workers"),
        "display missing width: {display}"
    );
    assert!(
        display.contains(&threadteam::Refused::Unavailable.to_string()),
        "display missing reason: {display}"
    );
    assert!(
        guard.warnings().is_empty(),
        "try_new must not emit stderr warnings: {:?}",
        guard.warnings()
    );

    // Recovering the pool hands it back usable once reservation is allowed.
    let recovered = err.into_pool();
    assert_eq!(recovered.width().get(), 4);
    drop(guard);

    let engine = CpuEngine::try_new(recovered).expect("recovered pool reserves cleanly");
    assert!(engine.has_team());
    assert_eq!(engine.num_threads(), 4);
}

#[test]
fn cpu_engine_try_new_succeeds_for_multi_worker_and_single_worker_pools() {
    let pooled = CpuEngine::try_new(pool(2)).expect("2-worker pool");
    assert!(pooled.has_team());
    assert_eq!(pooled.num_threads(), 2);

    let one = CpuEngine::try_new(pool(1)).expect("1-worker pool needs no team");
    assert!(!one.has_team());
    assert_eq!(one.num_threads(), 1);
}

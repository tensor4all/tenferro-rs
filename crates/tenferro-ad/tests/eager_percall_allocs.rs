//! Per-call host cost and allocation audit for untracked eager ops vs direct
//! `_read` entries (tenferro-rs#2635).
//!
//! Runs in its own test binary so a counting `GlobalAlloc` does not perturb
//! other tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use tenferro_ad::{EagerRuntime, Tensor};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{CompareDir, TensorElementwise, TensorRead};

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
const MAX_RECORDED: usize = 64;
static LOG_IDX: AtomicUsize = AtomicUsize::new(0);
static LOG_SIZES: [AtomicUsize; MAX_RECORDED] = [const { AtomicUsize::new(0) }; MAX_RECORDED];

// SAFETY: forwards every call to `System` unchanged; only records counts when
// `COUNTING` is enabled.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
            let idx = LOG_IDX.fetch_add(1, Ordering::Relaxed);
            if idx < MAX_RECORDED {
                LOG_SIZES[idx].store(layout.size(), Ordering::Relaxed);
            }
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
            let idx = LOG_IDX.fetch_add(1, Ordering::Relaxed);
            if idx < MAX_RECORDED {
                LOG_SIZES[idx].store(layout.size(), Ordering::Relaxed);
            }
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
            let idx = LOG_IDX.fetch_add(1, Ordering::Relaxed);
            if idx < MAX_RECORDED {
                LOG_SIZES[idx].store(new_size, Ordering::Relaxed);
            }
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

static MEASURE_LOCK: Mutex<()> = Mutex::new(());

fn count_allocs_with_sizes<T>(
    _lock: &std::sync::MutexGuard<'_, ()>,
    f: impl FnOnce() -> T,
) -> (T, u64, u64, Vec<usize>) {
    ALLOCS.store(0, Ordering::SeqCst);
    BYTES.store(0, Ordering::SeqCst);
    LOG_IDX.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    let out = f();
    COUNTING.store(false, Ordering::SeqCst);
    let count = ALLOCS.load(Ordering::SeqCst);
    let bytes = BYTES.load(Ordering::SeqCst);
    let logged = LOG_IDX.load(Ordering::SeqCst).min(MAX_RECORDED);
    let sizes = (0..logged)
        .map(|i| LOG_SIZES[i].load(Ordering::Relaxed))
        .collect();
    (out, count, bytes, sizes)
}

fn median_ns(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn time_interleaved<D, E>(
    engine: &mut CpuEngine,
    batches: usize,
    warmup: usize,
    batch_len: usize,
    mut run_direct: impl FnMut(&mut CpuEngine, &mut Vec<D>),
    mut run_eager: impl FnMut(&mut CpuEngine, &mut Vec<E>),
) -> (f64, f64) {
    let mut keep_d = Vec::with_capacity(batch_len);
    let mut keep_e = Vec::with_capacity(batch_len);
    for _ in 0..warmup {
        keep_d.clear();
        run_direct(engine, &mut keep_d);
        keep_e.clear();
        run_eager(engine, &mut keep_e);
    }
    let mut direct_samples = Vec::with_capacity(batches);
    let mut eager_samples = Vec::with_capacity(batches);
    for round in 0..batches {
        if round % 2 == 0 {
            keep_d.clear();
            let t0 = Instant::now();
            run_direct(engine, &mut keep_d);
            direct_samples.push(t0.elapsed().as_nanos() as f64 / batch_len as f64);
            black_box(&keep_d);

            keep_e.clear();
            let t1 = Instant::now();
            run_eager(engine, &mut keep_e);
            eager_samples.push(t1.elapsed().as_nanos() as f64 / batch_len as f64);
            black_box(&keep_e);
        } else {
            keep_e.clear();
            let t1 = Instant::now();
            run_eager(engine, &mut keep_e);
            eager_samples.push(t1.elapsed().as_nanos() as f64 / batch_len as f64);
            black_box(&keep_e);

            keep_d.clear();
            let t0 = Instant::now();
            run_direct(engine, &mut keep_d);
            direct_samples.push(t0.elapsed().as_nanos() as f64 / batch_len as f64);
            black_box(&keep_d);
        }
    }
    (median_ns(direct_samples), median_ns(eager_samples))
}

fn warm_engine(engine: &mut CpuEngine, a: &Tensor, b: &Tensor) {
    let mut f64_warm = Vec::new();
    let mut bool_warm = Vec::new();
    for _ in 0..16 {
        f64_warm.push(engine.abs_read(TensorRead::from_tensor(a)).unwrap());
        bool_warm.push(
            engine
                .compare_read(
                    TensorRead::from_tensor(a),
                    TensorRead::from_tensor(b),
                    &CompareDir::Gt,
                )
                .unwrap(),
        );
    }
}

/// Untracked eager `abs`, `add`, `mul`, `compare`, and `where_select` must
/// issue at most one heap allocation per call (the single retained container
/// backing the returned `EagerTensor`) over a warm direct `_read` entry (#2635).
#[test]
fn untracked_eager_ops_add_at_most_one_heap_allocation_over_direct() {
    let lock = MEASURE_LOCK.lock().unwrap();
    let n = 64usize;
    let a_host =
        Tensor::from_vec_col_major(vec![n], (0..n).map(|i| (i as f64) * 0.25 - 4.0).collect())
            .unwrap();
    let b_host =
        Tensor::from_vec_col_major(vec![n], (0..n).map(|i| (i as f64) * 0.5 + 1.0).collect())
            .unwrap();
    let cond_host =
        Tensor::from_vec_col_major(vec![n], (0..n).map(|i| i % 2 == 0).collect()).unwrap();

    let ctx = EagerRuntime::new().unwrap();
    let a_eager = ctx.constant_from(a_host.duplicate().unwrap()).unwrap();
    let b_eager = ctx.constant_from(b_host.duplicate().unwrap()).unwrap();
    let cond_eager = ctx.constant_from(cond_host.duplicate().unwrap()).unwrap();

    let mut engine = CpuEngine::serial();
    warm_engine(&mut engine, &a_host, &b_host);

    let _no_grad = ctx.no_grad();

    // 1. abs
    let (out_d, da, _, _) = count_allocs_with_sizes(&lock, || {
        engine.abs_read(TensorRead::from_tensor(&a_host)).unwrap()
    });
    let (out_e, ea, _, es) = ctx
        .with_eager_session(&mut engine, |s| {
            Ok::<_, tenferro_ad::Error>(count_allocs_with_sizes(&lock, || s.abs(&a_eager).unwrap()))
        })
        .unwrap();
    assert_eq!(
        out_e.value().unwrap().as_slice::<f64>().unwrap(),
        out_d.as_slice::<f64>().unwrap()
    );
    assert_eq!(da, 0, "warm direct abs_read should allocate 0 times");
    assert_eq!(
        ea, 1,
        "untracked eager abs must issue only 1 heap allocation (retained container), got {ea}: {es:?}"
    );
    drop((out_d, out_e));

    // 2. add
    let (out_d, da, _, _) = count_allocs_with_sizes(&lock, || {
        engine
            .add_read(
                TensorRead::from_tensor(&a_host),
                TensorRead::from_tensor(&b_host),
            )
            .unwrap()
    });
    let (out_e, ea, _, es) = ctx
        .with_eager_session(&mut engine, |s| {
            Ok::<_, tenferro_ad::Error>(count_allocs_with_sizes(&lock, || {
                s.add(&a_eager, &b_eager).unwrap()
            }))
        })
        .unwrap();
    assert_eq!(
        out_e.value().unwrap().as_slice::<f64>().unwrap(),
        out_d.as_slice::<f64>().unwrap()
    );
    assert_eq!(da, 0, "warm direct add_read should allocate 0 times");
    assert_eq!(
        ea, 1,
        "untracked eager add must issue only 1 heap allocation (retained container), got {ea}: {es:?}"
    );
    drop((out_d, out_e));

    // 3. mul
    let (out_d, da, _, _) = count_allocs_with_sizes(&lock, || {
        engine
            .mul_read(
                TensorRead::from_tensor(&a_host),
                TensorRead::from_tensor(&b_host),
            )
            .unwrap()
    });
    let (out_e, ea, _, es) = ctx
        .with_eager_session(&mut engine, |s| {
            Ok::<_, tenferro_ad::Error>(count_allocs_with_sizes(&lock, || {
                s.mul(&a_eager, &b_eager).unwrap()
            }))
        })
        .unwrap();
    assert_eq!(
        out_e.value().unwrap().as_slice::<f64>().unwrap(),
        out_d.as_slice::<f64>().unwrap()
    );
    assert_eq!(da, 0, "warm direct mul_read should allocate 0 times");
    assert_eq!(
        ea, 1,
        "untracked eager mul must issue only 1 heap allocation (retained container), got {ea}: {es:?}"
    );
    drop((out_d, out_e));

    // 4. compare
    let (out_d, da, _, _) = count_allocs_with_sizes(&lock, || {
        engine
            .compare_read(
                TensorRead::from_tensor(&a_host),
                TensorRead::from_tensor(&b_host),
                &CompareDir::Gt,
            )
            .unwrap()
    });
    let (out_e, ea, _, es) = ctx
        .with_eager_session(&mut engine, |s| {
            Ok::<_, tenferro_ad::Error>(count_allocs_with_sizes(&lock, || {
                s.compare(&a_eager, &b_eager, CompareDir::Gt).unwrap()
            }))
        })
        .unwrap();
    assert_eq!(
        out_e.value().unwrap().as_slice::<bool>().unwrap(),
        out_d.as_slice::<bool>().unwrap()
    );
    assert_eq!(da, 0, "warm direct compare_read should allocate 0 times");
    assert_eq!(
        ea, 1,
        "untracked eager compare must issue only 1 heap allocation (retained container), got {ea}: {es:?}"
    );
    drop((out_d, out_e));

    // 5. where_select (equal shapes)
    let (out_d, da, _, _) = count_allocs_with_sizes(&lock, || {
        engine
            .select_read(
                TensorRead::from_tensor(&cond_host),
                TensorRead::from_tensor(&a_host),
                TensorRead::from_tensor(&b_host),
            )
            .unwrap()
    });
    let (out_e, ea, _, es) = ctx
        .with_eager_session(&mut engine, |s| {
            Ok::<_, tenferro_ad::Error>(count_allocs_with_sizes(&lock, || {
                s.where_select(&cond_eager, &a_eager, &b_eager).unwrap()
            }))
        })
        .unwrap();
    assert_eq!(
        out_e.value().unwrap().as_slice::<f64>().unwrap(),
        out_d.as_slice::<f64>().unwrap()
    );
    assert_eq!(da, 0, "warm direct select_read should allocate 0 times");
    assert_eq!(
        ea, 1,
        "untracked eager where_select must issue only 1 heap allocation (retained container), got {ea}: {es:?}"
    );
    drop((out_d, out_e));
}

/// Untracked eager results held via `EagerValue::Direct` (no `EagerTensorRecord`,
/// no `GradSlot`) must still return `None` from `grad()`, accept `clear_grad()`,
/// reject `into_value()` when cloned or retained by a residual, and hand back
/// their tensor once unique again.
#[test]
fn untracked_direct_eager_handles_enforce_into_value_uniqueness_and_grad_absence() {
    let _lock = MEASURE_LOCK.lock().unwrap();
    let ctx = EagerRuntime::new().unwrap();
    let a = ctx
        .constant_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap())
        .unwrap();
    let b = ctx
        .constant_from(Tensor::from_vec_col_major(vec![3], vec![4.0_f64, 5.0, 6.0]).unwrap())
        .unwrap();
    let mut engine = CpuEngine::serial();

    let sum = {
        let _no_grad = ctx.no_grad();
        ctx.with_eager_session(&mut engine, |s| s.add(&a, &b))
            .unwrap()
    };
    assert!(!sum.tracks_grad());
    assert!(sum.grad().unwrap().is_none());
    sum.clear_grad().unwrap();

    // Clone shares the underlying retained container: extraction must refuse.
    let clone = sum.clone();
    let sum = match sum.into_value() {
        Ok(_) => panic!("shared direct untracked handle must not extract"),
        Err(tenferro_ad::IntoValueError::NotUnique(handle)) => handle,
        Err(tenferro_ad::IntoValueError::Extract { .. }) => {
            panic!("shared direct untracked handle must fail with NotUnique")
        }
    };
    drop(clone);

    // Passing the untracked direct handle into a tracked op that saves it as a
    // residual (`mul` saves both inputs) also prevents unique extraction while
    // the tracked output lives.
    let var = ctx
        .variable_from(Tensor::from_vec_col_major(vec![3], vec![2.0_f64, 3.0, 4.0]).unwrap())
        .unwrap();
    let tracked = ctx
        .with_eager_session(&mut engine, |s| s.mul(&sum, &var))
        .unwrap();
    let sum = match sum.into_value() {
        Ok(_) => panic!("direct untracked handle retained by a residual must not extract"),
        Err(tenferro_ad::IntoValueError::NotUnique(handle)) => handle,
        Err(tenferro_ad::IntoValueError::Extract { .. }) => {
            panic!("residual-retained direct handle must fail with NotUnique")
        }
    };
    drop(tracked);

    // Once all shares are dropped, unique extraction succeeds with no copy.
    let extracted = sum
        .into_value()
        .expect("unique direct untracked handle must extract");
    assert_eq!(extracted.as_slice::<f64>().unwrap(), &[5.0, 7.0, 9.0]);
}

#[test]
#[ignore = "timing and allocation diagnostic report for #2635"]
fn eager_vs_direct_percall_report() {
    let lock = MEASURE_LOCK.lock().unwrap();
    let n = 64usize;
    let a_host =
        Tensor::from_vec_col_major(vec![n], (0..n).map(|i| (i as f64) * 0.25 - 4.0).collect())
            .unwrap();
    let b_host =
        Tensor::from_vec_col_major(vec![n], (0..n).map(|i| (i as f64) * 0.5 + 1.0).collect())
            .unwrap();
    let cond_host =
        Tensor::from_vec_col_major(vec![n], (0..n).map(|i| i % 2 == 0).collect()).unwrap();

    let ctx = EagerRuntime::new().unwrap();
    let a_eager = ctx.constant_from(a_host.duplicate().unwrap()).unwrap();
    let b_eager = ctx.constant_from(b_host.duplicate().unwrap()).unwrap();
    let cond_eager = ctx.constant_from(cond_host.duplicate().unwrap()).unwrap();

    let mut engine = CpuEngine::serial();
    warm_engine(&mut engine, &a_host, &b_host);

    let _no_grad = ctx.no_grad();

    let report_op = |name: &str,
                     direct_alloc: (u64, u64, Vec<usize>),
                     eager_alloc: (u64, u64, Vec<usize>),
                     direct_ns: f64,
                     eager_ns: f64| {
        eprintln!(
            "{name:<14} | allocs: direct={} ({} B {:?}) eager={} ({} B {:?}) | ns/op: direct={:.1} eager={:.1} ratio={:.2}x delta={:+.1}ns",
            direct_alloc.0,
            direct_alloc.1,
            direct_alloc.2,
            eager_alloc.0,
            eager_alloc.1,
            eager_alloc.2,
            direct_ns,
            eager_ns,
            eager_ns / direct_ns,
            eager_ns - direct_ns,
        );
    };

    // 1. abs
    let (out_d, da, db, ds) = count_allocs_with_sizes(&lock, || {
        engine.abs_read(TensorRead::from_tensor(&a_host)).unwrap()
    });
    drop(out_d);
    let (out_e, ea, eb, es) = ctx
        .with_eager_session(&mut engine, |s| {
            Ok::<_, tenferro_ad::Error>(count_allocs_with_sizes(&lock, || s.abs(&a_eager).unwrap()))
        })
        .unwrap();
    drop(out_e);
    let (d_ns, e_ns) = time_interleaved(
        &mut engine,
        25,
        5,
        256,
        |engine, keep| {
            for _ in 0..256 {
                keep.push(
                    engine
                        .abs_read(TensorRead::from_tensor(black_box(&a_host)))
                        .unwrap(),
                );
            }
        },
        |engine, keep| {
            ctx.with_eager_session(engine, |s| {
                for _ in 0..256 {
                    keep.push(s.abs(black_box(&a_eager))?);
                }
                Ok::<_, tenferro_ad::Error>(())
            })
            .unwrap();
        },
    );
    report_op("abs", (da, db, ds), (ea, eb, es), d_ns, e_ns);

    // 2. add
    let (out_d, da, db, ds) = count_allocs_with_sizes(&lock, || {
        engine
            .add_read(
                TensorRead::from_tensor(&a_host),
                TensorRead::from_tensor(&b_host),
            )
            .unwrap()
    });
    drop(out_d);
    let (out_e, ea, eb, es) = ctx
        .with_eager_session(&mut engine, |s| {
            Ok::<_, tenferro_ad::Error>(count_allocs_with_sizes(&lock, || {
                s.add(&a_eager, &b_eager).unwrap()
            }))
        })
        .unwrap();
    drop(out_e);
    let (d_ns, e_ns) = time_interleaved(
        &mut engine,
        25,
        5,
        256,
        |engine, keep| {
            for _ in 0..256 {
                keep.push(
                    engine
                        .add_read(
                            TensorRead::from_tensor(black_box(&a_host)),
                            TensorRead::from_tensor(black_box(&b_host)),
                        )
                        .unwrap(),
                );
            }
        },
        |engine, keep| {
            ctx.with_eager_session(engine, |s| {
                for _ in 0..256 {
                    keep.push(s.add(black_box(&a_eager), black_box(&b_eager))?);
                }
                Ok::<_, tenferro_ad::Error>(())
            })
            .unwrap();
        },
    );
    report_op("add", (da, db, ds), (ea, eb, es), d_ns, e_ns);

    // 3. mul
    let (out_d, da, db, ds) = count_allocs_with_sizes(&lock, || {
        engine
            .mul_read(
                TensorRead::from_tensor(&a_host),
                TensorRead::from_tensor(&b_host),
            )
            .unwrap()
    });
    drop(out_d);
    let (out_e, ea, eb, es) = ctx
        .with_eager_session(&mut engine, |s| {
            Ok::<_, tenferro_ad::Error>(count_allocs_with_sizes(&lock, || {
                s.mul(&a_eager, &b_eager).unwrap()
            }))
        })
        .unwrap();
    drop(out_e);
    let (d_ns, e_ns) = time_interleaved(
        &mut engine,
        25,
        5,
        256,
        |engine, keep| {
            for _ in 0..256 {
                keep.push(
                    engine
                        .mul_read(
                            TensorRead::from_tensor(black_box(&a_host)),
                            TensorRead::from_tensor(black_box(&b_host)),
                        )
                        .unwrap(),
                );
            }
        },
        |engine, keep| {
            ctx.with_eager_session(engine, |s| {
                for _ in 0..256 {
                    keep.push(s.mul(black_box(&a_eager), black_box(&b_eager))?);
                }
                Ok::<_, tenferro_ad::Error>(())
            })
            .unwrap();
        },
    );
    report_op("mul", (da, db, ds), (ea, eb, es), d_ns, e_ns);

    // 4. compare
    let (out_d, da, db, ds) = count_allocs_with_sizes(&lock, || {
        engine
            .compare_read(
                TensorRead::from_tensor(&a_host),
                TensorRead::from_tensor(&b_host),
                &CompareDir::Gt,
            )
            .unwrap()
    });
    drop(out_d);
    let (out_e, ea, eb, es) = ctx
        .with_eager_session(&mut engine, |s| {
            Ok::<_, tenferro_ad::Error>(count_allocs_with_sizes(&lock, || {
                s.compare(&a_eager, &b_eager, CompareDir::Gt).unwrap()
            }))
        })
        .unwrap();
    drop(out_e);
    let (d_ns, e_ns) = time_interleaved(
        &mut engine,
        25,
        5,
        256,
        |engine, keep| {
            for _ in 0..256 {
                keep.push(
                    engine
                        .compare_read(
                            TensorRead::from_tensor(black_box(&a_host)),
                            TensorRead::from_tensor(black_box(&b_host)),
                            &CompareDir::Gt,
                        )
                        .unwrap(),
                );
            }
        },
        |engine, keep| {
            ctx.with_eager_session(engine, |s| {
                for _ in 0..256 {
                    keep.push(s.compare(
                        black_box(&a_eager),
                        black_box(&b_eager),
                        CompareDir::Gt,
                    )?);
                }
                Ok::<_, tenferro_ad::Error>(())
            })
            .unwrap();
        },
    );
    report_op("compare", (da, db, ds), (ea, eb, es), d_ns, e_ns);

    // 5. where_select
    let (out_d, da, db, ds) = count_allocs_with_sizes(&lock, || {
        engine
            .select_read(
                TensorRead::from_tensor(&cond_host),
                TensorRead::from_tensor(&a_host),
                TensorRead::from_tensor(&b_host),
            )
            .unwrap()
    });
    drop(out_d);
    let (out_e, ea, eb, es) = ctx
        .with_eager_session(&mut engine, |s| {
            Ok::<_, tenferro_ad::Error>(count_allocs_with_sizes(&lock, || {
                s.where_select(&cond_eager, &a_eager, &b_eager).unwrap()
            }))
        })
        .unwrap();
    drop(out_e);
    let (d_ns, e_ns) = time_interleaved(
        &mut engine,
        25,
        5,
        256,
        |engine, keep| {
            for _ in 0..256 {
                keep.push(
                    engine
                        .select_read(
                            TensorRead::from_tensor(black_box(&cond_host)),
                            TensorRead::from_tensor(black_box(&a_host)),
                            TensorRead::from_tensor(black_box(&b_host)),
                        )
                        .unwrap(),
                );
            }
        },
        |engine, keep| {
            ctx.with_eager_session(engine, |s| {
                for _ in 0..256 {
                    keep.push(s.where_select(
                        black_box(&cond_eager),
                        black_box(&a_eager),
                        black_box(&b_eager),
                    )?);
                }
                Ok::<_, tenferro_ad::Error>(())
            })
            .unwrap();
        },
    );
    report_op("where_select", (da, db, ds), (ea, eb, es), d_ns, e_ns);
}

//! Allocation accounting for the CPU linalg routes the extraction is moving.
//!
//! Every family that moves out of `tenferro-linalg` needs a recorded steady-state allocation
//! baseline *before* it moves, or a move that quietly starts reacquiring scratch per call is
//! invisible. The packed-LU family (`lu_factor`, `lu_solve_prepared`, `lu_factor_solve`) landed
//! this way, then the SVD family; the remaining families are recorded below before they move.
//!
//! This target owns the process allocator, so it must stay a separate test binary. Counts are
//! steady-state: the pool is primed by warm-up calls first, because a cold first call legitimately
//! allocates.
//!
//! Byte totals are printed rather than asserted. The *number* of allocations is structural; the
//! sizes are not, because they depend on the shapes a caller chooses. `peak_live_bytes` is
//! indicative only: the balance also subtracts frees of memory that was allocated before the
//! window was armed, so it is not a peak-memory measurement.

// The placement ledger allocates per token, so allocation counts are taken without it.
#![cfg(not(feature = "ledger"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use num_complex::Complex64;
use tenferro_cpu::{with_cpu_engine, CpuEngine};
use tenferro_linalg::provider::LinalgBackend;
use tenferro_linalg::{LinalgOps, RankRevealingQrOptions, TriangularSolveOptions};
use tenferro_tensor::{Engine, Tensor, TypedTensor};

#[path = "cpu_linalg_allocation/warm_into.rs"]
mod warm_into;

/// Counts allocations and live bytes made by the measuring thread while armed.
struct CountingAllocator;

// Per-thread so allocations made by the test harness or another test on a shared process are not
// attributed to the measured call.
thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static ALLOCATED_BYTES: Cell<usize> = const { Cell::new(0) };
    static LIVE_BYTES: Cell<usize> = const { Cell::new(0) };
    static PEAK_BYTES: Cell<usize> = const { Cell::new(0) };
}

fn armed() -> bool {
    ARMED.try_with(Cell::get).unwrap_or(false)
}

// SAFETY: every method forwards to the system allocator with the caller's original layout and
// pointer; the counters only observe.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: `layout` is the caller's, forwarded unchanged.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() && armed() {
            record_allocation(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        if armed() {
            let _ = LIVE_BYTES.try_with(|live| live.set(live.get().saturating_sub(layout.size())));
        }
        // SAFETY: `pointer`/`layout` are the caller's, forwarded unchanged.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: all three arguments are the caller's, forwarded unchanged.
        let new_pointer = unsafe { System.realloc(pointer, layout, new_size) };
        if !new_pointer.is_null() && armed() && new_size > layout.size() {
            record_allocation(new_size - layout.size());
        }
        new_pointer
    }
}

fn record_allocation(size: usize) {
    let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
    let _ = ALLOCATED_BYTES.try_with(|bytes| bytes.set(bytes.get() + size));
    let live = LIVE_BYTES
        .try_with(|live| {
            let updated = live.get() + size;
            live.set(updated);
            updated
        })
        .unwrap_or(size);
    let _ = PEAK_BYTES.try_with(|peak| peak.set(peak.get().max(live)));
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// The tests of this binary take this lock for their whole run, so a runner that shares one
/// process between test threads cannot interleave their measurements.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial_test() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AllocationReport {
    allocations: usize,
    allocated_bytes: usize,
    peak_live_bytes: usize,
}

/// Measure one call with the counters armed on the calling thread.
///
/// The backends below are built with one thread, so the call stays on the measuring thread; other
/// threads of the process (the test harness, for one) are ignored by the per-thread counters.
fn measure(operation: impl FnOnce()) -> AllocationReport {
    let _ = ALLOCATIONS.try_with(|count| count.set(0));
    let _ = ALLOCATED_BYTES.try_with(|bytes| bytes.set(0));
    let _ = LIVE_BYTES.try_with(|live| live.set(0));
    let _ = PEAK_BYTES.try_with(|peak| peak.set(0));
    let _ = ARMED.try_with(|armed| armed.set(true));
    operation();
    let _ = ARMED.try_with(|armed| armed.set(false));
    AllocationReport {
        allocations: ALLOCATIONS.try_with(Cell::get).unwrap_or(0),
        allocated_bytes: ALLOCATED_BYTES.try_with(Cell::get).unwrap_or(0),
        peak_live_bytes: PEAK_BYTES.try_with(Cell::get).unwrap_or(0),
    }
}

fn faer_backend() -> CpuEngine {
    tenferro_cpu::CpuEngine::serial()
}

fn sample_real(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|index| {
            let row = (index % n) as f64;
            let col = (index / n) as f64;
            if row == col {
                n as f64 + 1.0
            } else {
                1.0 + row * 0.25 - col * 0.5
            }
        })
        .collect()
}

fn f64_matrix(n: usize) -> Tensor {
    Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![n, n], sample_real(n)).unwrap())
}

/// A tall column-major `m x n` matrix with `m > n`.
fn f64_tall(m: usize, n: usize) -> Tensor {
    let data: Vec<f64> = (0..m * n)
        .map(|index| {
            let row = index % m;
            let col = index / m;
            0.5 + (row as f64) * 0.25 - (col as f64) * 0.125
        })
        .collect();
    Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![m, n], data).unwrap())
}

/// A symmetric (Hermitian) positive-definite `n x n` matrix, for Cholesky and `eigh`.
fn f64_spd(n: usize) -> Tensor {
    let data = (0..n * n)
        .map(|index| {
            let (row, col) = (index % n, index / n);
            if row == col {
                n as f64 + 1.0
            } else {
                0.25 / (1.0 + row.abs_diff(col) as f64)
            }
        })
        .collect();
    Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![n, n], data).unwrap())
}

/// A Hermitian matrix with a dominant real diagonal.
fn c64_hermitian(n: usize) -> Tensor {
    let data = (0..n * n)
        .map(|index| {
            let (row, col) = (index % n, index / n);
            match row.cmp(&col) {
                std::cmp::Ordering::Equal => Complex64::new(n as f64 + 1.0, 0.0),
                std::cmp::Ordering::Less => Complex64::new(0.25, 0.125),
                std::cmp::Ordering::Greater => Complex64::new(0.25, -0.125),
            }
        })
        .collect();
    Tensor::from_typed::<Complex64>(TypedTensor::from_vec_col_major(vec![n, n], data).unwrap())
}

fn c64_matrix(n: usize) -> Tensor {
    let data = sample_real(n)
        .into_iter()
        .enumerate()
        .map(|(index, real)| {
            let imag = if index % (n + 1) == 0 { 0.5 } else { -0.25 };
            Complex64::new(real, imag)
        })
        .collect();
    Tensor::from_typed::<Complex64>(TypedTensor::from_vec_col_major(vec![n, n], data).unwrap())
}

/// Run `operation` until the report stops shrinking, so pooled scratch is already warm.
fn steady_state(
    host: &mut CpuEngine,
    operation: impl Fn(&mut dyn Engine) + Send + Sync,
) -> AllocationReport {
    let mut best: Option<AllocationReport> = None;
    for _ in 0..4 {
        let report = measure(|| operation(&mut *host));
        if best.is_none_or(|best| report.allocations < best.allocations) {
            best = Some(report);
        }
    }
    best.unwrap_or_default()
}

/// Thin SVD through the public tensor route, so the measured call is the one users make.
fn svd_ext(input: &Tensor, session: &mut dyn Engine) {
    input.svd(session).unwrap();
}

/// Singular values only through the public tensor route.
fn svdvals_ext(input: &Tensor, session: &mut dyn Engine) {
    input.svdvals(session).unwrap();
}

fn with_session<T>(
    session: &mut dyn Engine,
    operation: impl FnOnce(&mut tenferro_cpu::CpuEngine) -> T,
) -> T {
    with_cpu_engine(session, operation).expect("host exposes a CPU exec session")
}

/// Steady-state allocation ceiling per route and case.
///
/// These are the counts the current implementation achieves, not aspirations. They exist to stop a
/// move from quietly reacquiring per-call scratch. The faer route now queries `*_workspace` and
/// writes into pooled `*_into` destinations, so its ceiling is the host-side residual described in
/// `small_linalg_allocation.rs`: the pool's per-operation in-flight accounting node, the provider
/// module's result vector, and the backend's dtype-erased `Vec<Tensor>` mapping.
const F64_LU_CEILINGS: &[(&str, usize)] = &[
    ("faer/lu_factor/48", 3),
    ("faer/lu_solve_prepared/48", 4),
    ("faer/lu_factor_solve/48", 5),
    ("faer/lu_factor/complex32", 3),
    // The SVD family, faer route.
    ("faer/svd/48", 3),
    ("faer/svdvals/48", 1),
    ("faer/svd/tall", 3),
    ("faer/svdvals/tall", 1),
    ("faer/svd/complex32", 1),
    ("faer/svdvals/complex32", 2),
];

/// Baselines for the families that followed SVD and packed LU out of `tenferro-linalg`, measured
/// through the public tensor routes, and lowered to the borrowed-workspace route
/// (`tlinalg 0.3.1`): every family is now the host-side residual.
const REMAINING_FAMILY_CEILINGS: &[(&str, usize)] = &[
    ("faer/cholesky/48", 1),
    ("faer/triangular_solve/48", 1),
    ("faer/lu/48", 3),
    ("faer/full_piv_lu/48", 3),
    ("faer/full_piv_lu_solve/48", 2),
    ("faer/solve/48", 2),
    ("faer/qr/48", 3),
    ("faer/qr/tall", 3),
    ("faer/householder_qr/tall", 1),
    ("faer/rank_revealing_qr/tall", 5),
    ("faer/eigh/48", 3),
    ("faer/eigvalsh/48", 1),
    ("faer/eig/48", 4),
    ("faer/eigvals/48", 3),
    ("faer/solve/complex32", 2),
    ("faer/qr/complex32", 3),
    ("faer/eigh/complex32", 1),
    ("faer/eig/complex32", 3),
];

/// Steady-state ceiling overrides, for a host whose counts differ from the baselines above.
///
/// **Empty on every arch, and that is the measured result, not an omission.** Re-measured
/// 2026-11-08 on `aarch64` (Apple M5 Max, macOS 26.7.2, rustc 1.96.0) against `t4a-faer`
/// 0.32.0 / `t4a-gemm-common` 0.20.4, which is the graph *before* the `t4a-faer` 0.33 bump:
/// **every row measures at or below its baseline**, so no override is needed. The largest
/// aarch64 count is 10
/// (`borrowed/qr/rank9`, baseline 16, the rank-9 metadata spill); every other row is 0-3.
/// Three rows that used to carry an override: `faer/svd/48` is 1 against a baseline of 3,
/// `borrowed/svd/48` and `borrowed/qr/48` are 0 against a baseline of 0.
///
/// The surplus these overrides recorded was two allocations per GEMM call inside
/// `t4a-gemm-common` 0.20.3 `gemm_basic_generic`, attributed by backtrace in #2448: a fresh
/// `dyn_stack::MemBuffer` (`src/gemm.rs:437`) and the `did_pack_lhs` flag vector
/// (`src/gemm.rs:498`). The table budgeted `faer/svd/48` at 33 on 0.30.0 / 0.20.3; that count
/// is gone on this host, not merely cheaper.
///
/// The empty table stays as the place to record a host-specific count, and it is what keeps the
/// gate able to fail: with no override, a reintroduced per-GEMM allocation exceeds the
/// baseline instead of hiding under a 33-allocation budget.
///
/// Scope: one aarch64 host (macOS) measured. Linux aarch64 is unmeasured and stays stated as
/// such; a row that differs there gets an entry with the host and versions named, never a
/// blanket increase.
const ARCH_CEILING_OVERRIDES: &[(&str, usize)] = &[];

fn ceiling(name: &str) -> usize {
    ARCH_CEILING_OVERRIDES
        .iter()
        .chain(F64_LU_CEILINGS)
        .chain(REMAINING_FAMILY_CEILINGS)
        .chain(BORROWED_ENTRY_CEILINGS)
        .find(|(case, _)| *case == name)
        .map(|(_, ceiling)| *ceiling)
        .unwrap_or_else(|| panic!("no recorded allocation ceiling for {name}"))
}

fn check(
    host: &mut CpuEngine,
    failures: &mut Vec<String>,
    name: &str,
    operation: impl Fn(&mut dyn Engine) + Send + Sync,
) {
    let report = steady_state(host, operation);
    eprintln!(
        "{name}: {} allocations, {} bytes, peak {} live bytes",
        report.allocations, report.allocated_bytes, report.peak_live_bytes
    );
    let ceiling = ceiling(name);
    if report.allocations > ceiling {
        failures.push(format!(
            "{name}: {} allocations exceeds the recorded ceiling of {ceiling} \
             ({} bytes, peak {} live bytes)",
            report.allocations, report.allocated_bytes, report.peak_live_bytes
        ));
    }
}

#[test]
fn cpu_linalg_routes_take_their_scratch_from_the_session_buffer_pool() {
    let _serial = serial_test();
    let mut failures = Vec::new();

    let mut faer = faer_backend();
    let a = f64_matrix(48);
    let packed = with_session(&mut faer, |cpu| cpu.lu_factor(&a).unwrap());
    check(&mut faer, &mut failures, "faer/lu_factor/48", |session| {
        with_session(session, |cpu| {
            cpu.lu_factor(&a).unwrap();
        });
    });
    check(
        &mut faer,
        &mut failures,
        "faer/lu_solve_prepared/48",
        |session| {
            with_session(session, |cpu| {
                cpu.lu_solve_prepared(&a, &packed.packed_lu, &packed.pivots, &a, false, false)
                    .unwrap();
            });
        },
    );
    check(
        &mut faer,
        &mut failures,
        "faer/lu_factor_solve/48",
        |session| {
            with_session(session, |cpu| {
                cpu.lu_factor_solve(&a, &a).unwrap();
            });
        },
    );

    let c = c64_matrix(32);
    check(
        &mut faer,
        &mut failures,
        "faer/lu_factor/complex32",
        |session| {
            with_session(session, |cpu| {
                cpu.lu_factor(&c).unwrap();
            });
        },
    );

    // The SVD family on the faer route: thin, values-only, square, tall and complex.
    let tall = f64_tall(64, 24);
    check(&mut faer, &mut failures, "faer/svd/48", |session| {
        svd_ext(&a, session);
    });
    check(&mut faer, &mut failures, "faer/svdvals/48", |session| {
        svdvals_ext(&a, session);
    });
    check(&mut faer, &mut failures, "faer/svd/tall", |session| {
        svd_ext(&tall, session);
    });
    check(&mut faer, &mut failures, "faer/svdvals/tall", |session| {
        svdvals_ext(&tall, session);
    });
    check(&mut faer, &mut failures, "faer/svd/complex32", |session| {
        svd_ext(&c, session);
    });
    check(
        &mut faer,
        &mut failures,
        "faer/svdvals/complex32",
        |session| {
            svdvals_ext(&c, session);
        },
    );

    assert!(
        failures.is_empty(),
        "CPU linalg routes allocate more per call than the recorded ceilings:\n{}",
        failures.join("\n")
    );
}

/// Every remaining family on one CPU kind, through the public tensor routes.
fn check_remaining_families(host: &mut CpuEngine, kind: &str, failures: &mut Vec<String>) {
    let a = f64_matrix(48);
    let spd = f64_spd(48);
    let tall = f64_tall(64, 24);
    let c = c64_matrix(32);
    let herm = c64_hermitian(32);
    let name = |case: &str| format!("{kind}/{case}");
    check(host, failures, &name("cholesky/48"), |session| {
        spd.cholesky(session).unwrap();
    });
    check(host, failures, &name("triangular_solve/48"), |session| {
        spd.triangular_solve_with(&a, &TriangularSolveOptions::default(), session)
            .unwrap();
    });
    check(host, failures, &name("lu/48"), |session| {
        a.lu(session).unwrap();
    });
    check(host, failures, &name("full_piv_lu/48"), |session| {
        a.full_piv_lu(session).unwrap();
    });
    check(host, failures, &name("full_piv_lu_solve/48"), |session| {
        a.full_piv_lu_solve(&a, session).unwrap();
    });
    check(host, failures, &name("solve/48"), |session| {
        a.solve(&a, session).unwrap();
    });
    check(host, failures, &name("qr/48"), |session| {
        a.qr(session).unwrap();
    });
    check(host, failures, &name("qr/tall"), |session| {
        tall.qr(session).unwrap();
    });
    check(host, failures, &name("householder_qr/tall"), |session| {
        tall.householder_qr(session).unwrap();
    });
    check(host, failures, &name("rank_revealing_qr/tall"), |session| {
        tall.rank_revealing_qr_with(&RankRevealingQrOptions::default(), session)
            .unwrap();
    });
    check(host, failures, &name("eigh/48"), |session| {
        spd.eigh(session).unwrap();
    });
    check(host, failures, &name("eigvalsh/48"), |session| {
        spd.eigvalsh(session).unwrap();
    });
    check(host, failures, &name("eig/48"), |session| {
        a.eig(session).unwrap();
    });
    check(host, failures, &name("eigvals/48"), |session| {
        a.eigvals(session).unwrap();
    });
    check(host, failures, &name("solve/complex32"), |session| {
        c.solve(&c, session).unwrap();
    });
    check(host, failures, &name("qr/complex32"), |session| {
        c.qr(session).unwrap();
    });
    check(host, failures, &name("eigh/complex32"), |session| {
        herm.eigh(session).unwrap();
    });
    check(host, failures, &name("eig/complex32"), |session| {
        c.eig(session).unwrap();
    });
}

#[test]
fn remaining_linalg_families_keep_their_steady_state_allocation_counts() {
    let _serial = serial_test();
    let mut failures = Vec::new();
    check_remaining_families(&mut faer_backend(), "faer", &mut failures);
    assert!(
        failures.is_empty(),
        "CPU linalg routes allocate more per call than the recorded ceilings:\n{}",
        failures.join("\n")
    );
}

/// Steady-state ceilings of the borrowed-`Exec` entries (#2462), measured on the caller's lane
/// pool. Their contract is that every output, the provider workspace and a complex input's
/// transient spectrum come from that pool, so they make no host-side allocation at all: zero, as
/// the complex rows (which take the pooled real-spectrum gather) and the values-only rows show on
/// every arch. Off x86_64 the real 48x48 factor rows used to add faer per-GEMM allocations;
/// with `t4a-gemm-common` 0.20.4 they measure zero on the one aarch64 host measured so far
/// (see `ARCH_CEILING_OVERRIDES`).
const BORROWED_ENTRY_CEILINGS: &[(&str, usize)] = &[
    ("borrowed/svd/48", 0),
    ("borrowed/svd_full/48", 0),
    ("borrowed/svd_values/48", 0),
    ("borrowed/qr/48", 0),
    ("borrowed/eigh/48", 0),
    ("borrowed/eigh_values/48", 0),
    ("borrowed/eig_values/48", 0),
    ("borrowed/svd/complex64", 0),
    ("borrowed/eigh/complex64", 0),
    // The rank boundary of the storage guarantee (#2505): metadata up to `INLINE_RANK` is inline,
    // so a rank-8 operand still measures zero, while a rank-9 one spends a small, fixed number of
    // host allocations on the dims and strides that no longer fit. The measured count and the
    // crate documentation are two halves of one claim: `docs` scopes the pool guarantee to the
    // payload and the workspace, and the rank-9 row keeps the spill from quietly becoming "zero"
    // (below) or unbounded (this ceiling).
    ("borrowed/qr/rank8", 0),
    ("borrowed/qr/rank9", 16),
];

#[test]
fn borrowed_entries_keep_their_steady_state_allocation_counts() {
    use tenferro_cpu::BufferPool;
    use tenferro_linalg::{SvdOptions, SvdShape};
    use tenferro_tensor::TensorRead;

    let _serial = serial_test();
    let mut engine = faer_backend();
    let mut lane_pools = [BufferPool::new()];
    let a = f64_matrix(48);
    let spd = f64_spd(48);
    let c = c64_matrix(32);
    let herm = c64_hermitian(32);
    let a = TensorRead::from_tensor(&a);
    let spd = TensorRead::from_tensor(&spd);
    let c = TensorRead::from_tensor(&c);
    let herm = TensorRead::from_tensor(&herm);
    let full = SvdOptions::default().shape(SvdShape::Full);

    let mut failures = Vec::new();
    let mut run = |name: &str, call: &(dyn Fn(&mut dyn Engine) + Sync)| -> AllocationReport {
        // The counter is armed inside the lane closure, so the one-off bookkeeping of
        // `with_lanes` itself is not part of a round.
        let best = engine
            .with_lanes(&[1], &mut lane_pools, |_, lane| {
                let mut best: Option<AllocationReport> = None;
                for _ in 0..4 {
                    let report = measure(|| call(&mut *lane));
                    if best.is_none_or(|best| report.allocations < best.allocations) {
                        best = Some(report);
                    }
                }
                best
            })
            .unwrap()
            .pop()
            .flatten();
        let report = best.unwrap_or_default();
        let ceiling = ceiling(name);
        println!("{name}: {report:?} (ceiling {ceiling})");
        if report.allocations > ceiling {
            failures.push(format!("{name}: {} > {ceiling}", report.allocations));
        }
        report
    };
    run("borrowed/svd/48", &|l| drop(a.svd(l).unwrap()));
    run("borrowed/svd_full/48", &|l| {
        drop(a.svd_with(&full, l).unwrap())
    });
    run("borrowed/svd_values/48", &|l| drop(a.svdvals(l).unwrap()));
    run("borrowed/qr/48", &|l| drop(a.qr(l).unwrap()));
    run("borrowed/eigh/48", &|l| drop(spd.eigh(l).unwrap()));
    run("borrowed/eigh_values/48", &|l| {
        drop(spd.eigvalsh(l).unwrap())
    });
    run("borrowed/eig_values/48", &|l| drop(a.eigvals(l).unwrap()));
    run("borrowed/svd/complex64", &|l| drop(c.svd(l).unwrap()));
    run("borrowed/eigh/complex64", &|l| drop(herm.eigh(l).unwrap()));

    // The rank boundary of the storage guarantee (#2505). One 4x4 operand at two ranks, so only
    // the metadata length differs: at rank 8 the dims and strides still fit `INLINE_RANK`, and at
    // rank 9 they do not, so the same call pays a few small host allocations that the pool cannot
    // hold. This pair is the test half of the "Storage" wording in the crate docs, which scopes
    // the guarantee to the payload and the provider workspace: rank 8 must stay at zero, and rank
    // 9 must not, so neither the wording nor the spill can drift alone.
    let block: Vec<f64> = (0..16).map(|index| 1.0 + index as f64).collect();
    let rank8 = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![4, 4, 1, 1, 1, 1, 1, 1], block.clone()).unwrap(),
    );
    let rank9 = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![4, 4, 1, 1, 1, 1, 1, 1, 1], block).unwrap(),
    );
    let rank8 = TensorRead::from_tensor(&rank8);
    let rank9 = TensorRead::from_tensor(&rank9);

    let report = run("borrowed/qr/rank8", &|l| drop(rank8.qr(l).unwrap()));
    assert_eq!(
        report.allocations, 0,
        "a rank-8 operand fits `INLINE_RANK`, so its metadata stays inline"
    );
    let report = run("borrowed/qr/rank9", &|l| drop(rank9.qr(l).unwrap()));
    assert!(
        report.allocations > 0,
        "a rank-9 operand spilled nothing: the documented metadata spill above `INLINE_RANK` \
         no longer happens, so the \"Storage\" wording owes a correction"
    );

    assert!(
        failures.is_empty(),
        "borrowed entries allocate more per call than the recorded ceilings:\n{}",
        failures.join("\n")
    );
}

/// The `_into` entries (#2770) write into caller-owned destinations with the engine's pooled
/// scratch: after warm-up a call allocates nothing, and the destinations hold exactly what the
/// allocating entries return.
#[test]
fn into_entries_allocate_nothing_per_call_in_steady_state() {
    use tenferro_linalg::{
        CholeskyOptions, Eigh, EighOptions, EigvalshOptions, Qr, QrOptions, Svd, SvdOptions,
        SvdvalsOptions, TriangularSolveOptions,
    };
    use tenferro_tensor::Dest;

    fn zeros(shape: &[usize]) -> Tensor {
        let len = shape.iter().product();
        Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(shape.to_vec(), vec![f64::NAN; len]).unwrap(),
        )
    }
    fn bits(t: &Tensor) -> Vec<u64> {
        t.as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect()
    }
    /// Run `call` until warm, then require zero allocations from the best of a few rounds.
    fn require_zero(host: &mut CpuEngine, name: &str, call: &mut dyn FnMut(&mut dyn Engine)) {
        let mut best = usize::MAX;
        for _ in 0..6 {
            let report = measure(|| call(&mut *host));
            best = best.min(report.allocations);
        }
        eprintln!("{name}: {best} allocations");
        assert_eq!(best, 0, "{name} allocates per call after warm-up");
    }

    let _serial = serial_test();
    let mut host = faer_backend();
    let n = 16;
    let spd = f64_spd(n);
    let general = f64_matrix(n);

    // cholesky_into
    let expected = spd.cholesky(&mut host).unwrap();
    let mut l = zeros(&[n, n]);
    require_zero(&mut host, "cholesky_into/16", &mut |e| {
        spd.cholesky_into(&CholeskyOptions::default(), e, Dest::overwrite(&mut l))
            .unwrap()
    });
    assert_eq!(bits(&l), bits(&expected));

    // eigh_into
    let expected = spd.eigh(&mut host).unwrap();
    let (mut values, mut vectors) = (zeros(&[n]), zeros(&[n, n]));
    require_zero(&mut host, "eigh_into/16", &mut |e| {
        spd.eigh_into(
            &EighOptions::default(),
            e,
            Eigh {
                values: Dest::overwrite(&mut values),
                vectors: Dest::overwrite(&mut vectors),
            },
        )
        .unwrap()
    });
    assert_eq!(bits(&values), bits(&expected.values));
    assert_eq!(bits(&vectors), bits(&expected.vectors));

    // eigvalsh_into, svdvals_into
    let expected = spd.eigvalsh(&mut host).unwrap();
    let mut out = zeros(&[n]);
    require_zero(&mut host, "eigvalsh_into/16", &mut |e| {
        spd.eigvalsh_into(&EigvalshOptions::default(), e, Dest::overwrite(&mut out))
            .unwrap()
    });
    assert_eq!(bits(&out), bits(&expected));
    let expected = general.svdvals(&mut host).unwrap();
    let mut out = zeros(&[n]);
    require_zero(&mut host, "svdvals_into/16", &mut |e| {
        general
            .svdvals_into(&SvdvalsOptions::default(), e, Dest::overwrite(&mut out))
            .unwrap()
    });
    assert_eq!(bits(&out), bits(&expected));

    // svd_into, qr_into
    let expected = general.svd(&mut host).unwrap();
    let (mut u, mut s, mut vh) = (zeros(&[n, n]), zeros(&[n]), zeros(&[n, n]));
    require_zero(&mut host, "svd_into/16", &mut |e| {
        general
            .svd_into(
                &SvdOptions::default(),
                e,
                Svd {
                    u: Dest::overwrite(&mut u),
                    s: Dest::overwrite(&mut s),
                    vh: Dest::overwrite(&mut vh),
                },
            )
            .unwrap()
    });
    assert_eq!(bits(&u), bits(&expected.u));
    assert_eq!(bits(&s), bits(&expected.s));
    assert_eq!(bits(&vh), bits(&expected.vh));
    let expected = general.qr(&mut host).unwrap();
    let (mut q, mut r) = (zeros(&[n, n]), zeros(&[n, n]));
    require_zero(&mut host, "qr_into/16", &mut |e| {
        general
            .qr_into(
                &QrOptions::default(),
                e,
                Qr {
                    q: Dest::overwrite(&mut q),
                    r: Dest::overwrite(&mut r),
                },
            )
            .unwrap()
    });
    assert_eq!(bits(&q), bits(&expected.q));
    assert_eq!(bits(&r), bits(&expected.r));

    let pos_opts = QrOptions::default().gauge(tenferro_linalg::QrGauge::PositiveDiagonal);
    let expected = general.qr_with(&pos_opts, &mut host).unwrap();
    require_zero(&mut host, "qr_into_positive/16", &mut |e| {
        general
            .qr_into(
                &pos_opts,
                e,
                Qr {
                    q: Dest::overwrite(&mut q),
                    r: Dest::overwrite(&mut r),
                },
            )
            .unwrap()
    });
    assert_eq!(bits(&q), bits(&expected.q));
    assert_eq!(bits(&r), bits(&expected.r));

    // triangular_solve_into
    let expected = spd.triangular_solve(&general, &mut host).unwrap();
    let mut x = zeros(&[n, n]);
    require_zero(&mut host, "triangular_solve_into/16", &mut |e| {
        spd.triangular_solve_into(
            &general,
            &TriangularSolveOptions::default(),
            e,
            Dest::overwrite(&mut x),
        )
        .unwrap()
    });
    assert_eq!(bits(&x), bits(&expected));
}

/// The solution-matrix destinations (#3364). `full_piv_lu_solve_into` is one provider call and
/// allocates nothing after warm-up. The composites keep their intermediates, so they are held to
/// their allocating entry: writing the last step into the caller's buffer must save the
/// result-sized buffer that entry takes.
#[test]
fn solution_destinations_do_not_allocate_a_result_sized_buffer() {
    use tenferro_linalg::PinvOptions;
    use tenferro_tensor::Dest;

    /// The smallest report over a few rounds, the first of which warm the pool.
    fn warm(host: &mut CpuEngine, call: &mut dyn FnMut(&mut dyn Engine)) -> AllocationReport {
        (0..6)
            .map(|_| measure(|| call(&mut *host)))
            .min_by_key(|report| report.allocated_bytes)
            .unwrap()
    }

    let _serial = serial_test();
    let mut host = faer_backend();
    let n = 16;
    let (a, b) = (f64_matrix(n), f64_spd(n));
    let result_bytes = n * n * std::mem::size_of::<f64>();
    let mut out = Tensor::from_vec_col_major(vec![n, n], vec![f64::NAN; n * n]).unwrap();

    let report = warm(&mut host, &mut |e| {
        a.full_piv_lu_solve_into(&b, e, Dest::overwrite(&mut out))
            .unwrap()
    });
    assert_eq!(report.allocations, 0, "full_piv_lu_solve_into: {report:?}");

    let rhs_storage: Vec<f64> = (0..2 * n).map(|i| i as f64).collect();
    let rhs = tenferro_tensor::TypedTensorView::from_slice([n], [2], 1, &rhs_storage).unwrap();
    let a_typed = a.as_typed::<f64>().unwrap();
    let expected = a_typed.full_piv_lu_solve(&rhs, &mut host).unwrap();
    let mut vector_out = TypedTensor::from_vec_col_major([n], vec![f64::NAN; n]).unwrap();
    let report = warm(&mut host, &mut |e| {
        a_typed
            .full_piv_lu_solve_into(&rhs, e, Dest::overwrite(&mut vector_out))
            .unwrap()
    });
    assert_eq!(report.allocations, 0, "full-pivot vector RHS: {report:?}");
    assert_eq!(
        vector_out.host_data().unwrap(),
        expected.host_data().unwrap()
    );

    let options = PinvOptions::default();
    type Call<'c> = Box<dyn FnMut(&mut dyn Engine) + 'c>;
    type IntoCall<'c> = Box<dyn FnMut(&mut dyn Engine, &mut Tensor) + 'c>;
    let cases: Vec<(&str, Call<'_>, IntoCall<'_>)> = vec![
        (
            "lstsq",
            Box::new(|e| drop(a.lstsq(&b, e).unwrap())),
            Box::new(|e, out| a.lstsq_into(&b, e, Dest::overwrite(out)).unwrap()),
        ),
        (
            "inv",
            Box::new(|e| drop(a.inv(e).unwrap())),
            Box::new(|e, out| a.inv_into(e, Dest::overwrite(out)).unwrap()),
        ),
        (
            "pinv",
            Box::new(|e| drop(a.pinv(e).unwrap())),
            Box::new(|e, out| a.pinv_into(&options, e, Dest::overwrite(out)).unwrap()),
        ),
    ];
    // A pool that retains nothing takes every tensor-sized buffer from the allocator, so the
    // saved result buffer shows in the byte count instead of being served by an intermediate's.
    // The destination check may allocate the expected matrix shape: two `usize`.
    const SHAPE_BYTES: usize = 2 * std::mem::size_of::<usize>();
    let mut unpooled = faer_backend();
    unpooled.set_buffer_pool_limit_bytes(0);
    for (name, mut allocating, mut into) in cases {
        let baseline = warm(&mut unpooled, &mut allocating);
        let direct = warm(&mut unpooled, &mut |e| into(e, &mut out));
        let warmed = warm(&mut host, &mut |e| into(e, &mut out));
        eprintln!(
            "{name}: unpooled allocating {baseline:?}, unpooled into {direct:?}, warm {warmed:?}"
        );
        assert!(
            direct.allocated_bytes + result_bytes <= baseline.allocated_bytes + SHAPE_BYTES,
            "{name}_into allocates a result-sized buffer: {direct:?} against {baseline:?}"
        );
        assert!(
            warmed.allocated_bytes < result_bytes,
            "{name}_into allocates a tensor-sized buffer per warm call: {warmed:?}"
        );
    }
}

/// The acceptance cases of #2770 that the test above does not cover: `solve_into` on 16x16 f64
/// and the complex `eigh_into` arm (8x8 c64 vectors, f64 values). Every round after one warm-up
/// call must allocate nothing, and the destinations match the allocating entries bit for bit.
#[test]
fn solve_into_and_complex_eigh_into_allocate_nothing_per_call() {
    use tenferro_linalg::{Eigh, EighOptions};
    use tenferro_tensor::Dest;

    fn bits_f64(t: &Tensor) -> Vec<u64> {
        t.as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect()
    }
    fn bits_c64(t: &Tensor) -> Vec<(u64, u64)> {
        t.as_slice::<Complex64>()
            .unwrap()
            .iter()
            .map(|x| (x.re.to_bits(), x.im.to_bits()))
            .collect()
    }
    /// One warm-up call, then every round must allocate nothing.
    fn require_zero_every_round(
        host: &mut CpuEngine,
        name: &str,
        call: &mut dyn FnMut(&mut dyn Engine),
    ) {
        call(&mut *host);
        for round in 0..6 {
            let report = measure(|| call(&mut *host));
            assert_eq!(
                report.allocations, 0,
                "{name} allocated in steady-state round {round}"
            );
        }
    }

    let _serial = serial_test();
    let mut host = faer_backend();

    // solve_into, 16x16 f64
    let n = 16;
    let (a, b) = (f64_spd(n), f64_matrix(n));
    let expected = a.solve(&b, &mut host).unwrap();
    let mut x = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![n, n], vec![f64::NAN; n * n]).unwrap(),
    );
    require_zero_every_round(&mut host, "solve_into/16 f64", &mut |e| {
        a.solve_into(&b, e, Dest::overwrite(&mut x)).unwrap()
    });
    assert_eq!(bits_f64(&x), bits_f64(&expected));

    // eigh_into, 8x8 c64 (values are f64)
    let n = 8;
    let h = c64_hermitian(n);
    let expected = h.eigh(&mut host).unwrap();
    let mut values = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![n], vec![f64::NAN; n]).unwrap(),
    );
    let nan = Complex64::new(f64::NAN, f64::NAN);
    let mut vectors = Tensor::from_typed::<Complex64>(
        TypedTensor::from_vec_col_major(vec![n, n], vec![nan; n * n]).unwrap(),
    );
    require_zero_every_round(&mut host, "eigh_into/8 c64", &mut |e| {
        h.eigh_into(
            &EighOptions::default(),
            e,
            Eigh {
                values: Dest::overwrite(&mut values),
                vectors: Dest::overwrite(&mut vectors),
            },
        )
        .unwrap()
    });
    assert_eq!(bits_f64(&values), bits_f64(&expected.values));
    assert_eq!(bits_c64(&vectors), bits_c64(&expected.vectors));
}

/// The matrix 2-norm of a compact matrix whose axes already lead reads it in place (#2636).
///
/// Compare steady-state allocations against full SVD followed by the same maximum reduction.
/// Compare cold pool retention against values-only SVD followed by that reduction, so a staging
/// copy that is reused in steady state still counts toward the input-sized allocation bound.
#[test]
fn matrix_two_norm_with_leading_axes_does_not_copy_its_input() {
    use tenferro_linalg::{NormOptions, NormOrd};
    use tenferro_tensor::{AxisVec, TensorRead, TensorReduction};

    let _serial = serial_test();
    let mut host = faer_backend();
    let n = 48;
    let input = f64_matrix(n);
    let input_bytes = n * n * std::mem::size_of::<f64>();
    let options = NormOptions::default()
        .ord(NormOrd::P(2.0))
        .axes(Some([0, 1].into_iter().collect::<AxisVec>()));

    let norm = steady_state(&mut host, |e| {
        input.norm_with(&options, e).unwrap();
    });
    let reference = steady_state(&mut host, |e| {
        let s = input.svd(e).unwrap().s;
        e.reduce_max_read(TensorRead::from_tensor(&s), &[0])
            .unwrap();
    });
    let slack = norm
        .allocated_bytes
        .saturating_sub(reference.allocated_bytes);
    println!("matrix 2-norm/{n}: norm {norm:?}, svd + reduce_max {reference:?}");
    assert!(
        slack < input_bytes,
        "norm(ord=2) allocated {slack} bytes beyond svd + reduce_max, at least one {input_bytes}-byte input copy"
    );

    let mut norm_host = faer_backend();
    let mut values_host = faer_backend();
    // Use the documented pool bound even when the process overrides its default.
    let retention_limit = 100 * 1024 * 1024;
    norm_host.set_buffer_pool_limit_bytes(retention_limit);
    values_host.set_buffer_pool_limit_bytes(retention_limit);
    let value = {
        let out = input.norm_with(&options, &mut norm_host).unwrap();
        out.as_slice::<f64>().unwrap()[0]
    };
    let values = LinalgBackend::svd_values(&mut values_host, &input).unwrap();
    drop(
        values_host
            .reduce_max_read(TensorRead::from_tensor(&values), &[0])
            .unwrap(),
    );
    drop(values);
    let norm_retained = norm_host.buffer_pool_stats().capacity_bytes;
    let values_retained = values_host.buffer_pool_stats().capacity_bytes;
    assert!(
        norm_retained.saturating_sub(values_retained) < input_bytes,
        "norm retained {norm_retained} bytes, values-only control {values_retained}; input is {input_bytes} bytes"
    );

    let s = input.svd(&mut host).unwrap().s;
    let expected = host
        .reduce_max_read(TensorRead::from_tensor(&s), &[0])
        .unwrap();
    let expected = expected.as_slice::<f64>().unwrap()[0];
    let residual = (value - expected).abs();
    let tolerance = 1e-10 + 1e-10 * expected.abs();
    assert!(
        residual <= tolerance,
        "matrix 2-norm {value}, full SVD reference {expected}, residual {residual:e}, tolerance {tolerance:e}"
    );
}

/// A strided host view whose axes already lead is read in place by the matrix 2-norm (#2636).
#[test]
fn matrix_two_norm_with_leading_axes_does_not_copy_a_strided_view() {
    use tenferro_linalg::{NormOptions, NormOrd};
    use tenferro_tensor::{AxisVec, TensorRead, TensorReduction, TensorScalar, TypedTensor};

    let _serial = serial_test();
    let mut host = faer_backend();
    let n = 48;
    let owned = TypedTensor::<f64>::from_vec_col_major(vec![n, n], sample_real(n)).unwrap();
    let view = owned.as_view().transpose_view([1, 0]).unwrap();
    let input = TensorRead::from_view(f64::tensor_view(view));
    let input_bytes = n * n * std::mem::size_of::<f64>();
    let options = NormOptions::default()
        .ord(NormOrd::P(2.0))
        .axes(Some([0, 1].into_iter().collect::<AxisVec>()));

    let norm = steady_state(&mut host, |e| {
        input.norm_with(&options, e).unwrap();
    });
    let reference = steady_state(&mut host, |e| {
        let values = input.svdvals(e).unwrap();
        e.reduce_max_read(TensorRead::from_tensor(&values), &[0])
            .unwrap();
    });
    let slack = norm
        .allocated_bytes
        .saturating_sub(reference.allocated_bytes);
    println!("matrix 2-norm view/{n}: norm {norm:?}, svdvals + reduce_max {reference:?}");
    assert!(
        slack < input_bytes,
        "norm(ord=2) on a strided view allocated {slack} bytes beyond svdvals + reduce_max, at least one {input_bytes}-byte input copy"
    );

    let mut norm_host = faer_backend();
    let mut values_host = faer_backend();
    let retention_limit = 100 * 1024 * 1024;
    norm_host.set_buffer_pool_limit_bytes(retention_limit);
    values_host.set_buffer_pool_limit_bytes(retention_limit);
    let value = {
        let out = input.norm_with(&options, &mut norm_host).unwrap();
        out.as_slice::<f64>().unwrap()[0]
    };
    let values = input.svdvals(&mut values_host).unwrap();
    drop(
        values_host
            .reduce_max_read(TensorRead::from_tensor(&values), &[0])
            .unwrap(),
    );
    drop(values);
    let norm_retained = norm_host.buffer_pool_stats().capacity_bytes;
    let values_retained = values_host.buffer_pool_stats().capacity_bytes;
    assert!(
        norm_retained.saturating_sub(values_retained) < input_bytes,
        "norm retained {norm_retained} bytes, svdvals control {values_retained}; input is {input_bytes} bytes"
    );

    let expected = input.svdvals(&mut host).unwrap().as_slice::<f64>().unwrap()[0];
    let residual = (value - expected).abs();
    let tolerance = 1e-10 + 1e-10 * expected.abs();
    assert!(
        residual <= tolerance,
        "matrix 2-norm on a strided view {value}, svdvals reference {expected}, residual {residual:e}, tolerance {tolerance:e}"
    );
}

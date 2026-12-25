//! Destination-taking CPU contractions write into the caller's storage (#3354).
//!
//! `K` is fixed and small while `M` and `N` grow, so a temporary of the result's size stands out
//! from the lower library's packing scratch. Each case reports separately: heap requests per call
//! (count, bytes, largest) with retention on; the same with retention off, which exposes the
//! packing scratch a warm engine reuses; the engine's retained output buffers, where a recycled
//! result temporary would hide from the allocator; and the result's own size. The control runs the
//! same request through the materializing default `dot_general_accum_via_temp` and must show the
//! temporary.
//!
//! Operands and coefficients are small integers, so every sum is exact and results are compared
//! with `==` against an independent reference, whatever order or fused step a kernel uses.
//!
//! This target owns the process allocator, so it must stay a separate test binary with one test.

// The placement ledger allocates per token, so allocation counts are taken without it.
#![cfg(not(feature = "ledger"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt::Debug;
use std::ops::{Add, Mul};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::backend::dot_general_accum_via_temp;
use tenferro_tensor::{
    ContractionScalar, DotGeneralAccumulation, DotGeneralConfig, Tensor, TensorDot, TensorRead,
    TensorScalar, TensorViewMut, TensorWrite, TypedTensorViewMut,
};

struct CountingAllocator;

static ARMED: AtomicBool = AtomicBool::new(false);
static COUNT: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LARGEST: AtomicUsize = AtomicUsize::new(0);

fn record(size: usize) {
    if ARMED.load(Ordering::Relaxed) {
        COUNT.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(size, Ordering::Relaxed);
        LARGEST.fetch_max(size, Ordering::Relaxed);
    }
}

// SAFETY: every method forwards to the system allocator with the caller's original layout and
// pointer; the counters only observe.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: `layout` is the caller's, forwarded unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: `layout` is the caller's, forwarded unchanged.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: `pointer`/`layout` are the caller's, forwarded unchanged.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        // SAFETY: all three arguments are the caller's, forwarded unchanged.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Heap {
    count: usize,
    bytes: usize,
    largest: usize,
}

fn measure(operation: impl FnOnce()) -> Heap {
    for counter in [&COUNT, &BYTES, &LARGEST] {
        counter.store(0, Ordering::SeqCst);
    }
    ARMED.store(true, Ordering::SeqCst);
    operation();
    ARMED.store(false, Ordering::SeqCst);
    Heap {
        count: COUNT.load(Ordering::SeqCst),
        bytes: BYTES.load(Ordering::SeqCst),
        largest: LARGEST.load(Ordering::SeqCst),
    }
}

trait Element:
    TensorScalar + Copy + PartialEq + Debug + Add<Output = Self> + Mul<Output = Self>
{
    const CONJUGATIONS: &'static [(bool, bool)];
    /// A small (Gaussian) integer.
    fn integer(re: i32, im: i32) -> Self;
    fn poison() -> Self;
    fn is_poison(&self) -> bool;
    fn conjugate(self, apply: bool) -> Self;
    fn coefficient(self) -> ContractionScalar;
    fn erase(view: TypedTensorViewMut<'_, Self>) -> TensorViewMut<'_>;
}

impl Element for f64 {
    const CONJUGATIONS: &'static [(bool, bool)] = &[(false, false)];
    fn integer(re: i32, _im: i32) -> Self {
        f64::from(re)
    }
    fn poison() -> Self {
        f64::NAN
    }
    fn is_poison(&self) -> bool {
        self.is_nan()
    }
    fn conjugate(self, _apply: bool) -> Self {
        self
    }
    fn coefficient(self) -> ContractionScalar {
        ContractionScalar::F64(self)
    }
    fn erase(view: TypedTensorViewMut<'_, Self>) -> TensorViewMut<'_> {
        TensorViewMut::F64(view)
    }
}

impl Element for Complex64 {
    const CONJUGATIONS: &'static [(bool, bool)] =
        &[(false, false), (true, false), (false, true), (true, true)];
    fn integer(re: i32, im: i32) -> Self {
        Complex64::new(f64::from(re), f64::from(im))
    }
    fn poison() -> Self {
        Complex64::new(f64::NAN, f64::NAN)
    }
    fn is_poison(&self) -> bool {
        self.re.is_nan() && self.im.is_nan()
    }
    fn conjugate(self, apply: bool) -> Self {
        if apply {
            self.conj()
        } else {
            self
        }
    }
    fn coefficient(self) -> ContractionScalar {
        ContractionScalar::C64(self)
    }
    fn erase(view: TypedTensorViewMut<'_, Self>) -> TensorViewMut<'_> {
        TensorViewMut::C64(view)
    }
}

const K: usize = 4;
/// Odd extents, so every blocked kernel also runs its partial edge tiles.
const SIDES: [(usize, usize); 3] = [(65, 67), (193, 195), (385, 387)];
const BATCH: usize = 3;
/// A first call also builds plan-cache tables, which do not depend on the result's size. Only a
/// result above this bound tells a temporary from them.
const TABLE_BOUND: usize = 4 << 20;

fn values<T: Element>(len: usize, salt: usize) -> Vec<T> {
    (0..len)
        .map(|i| {
            let re = ((i * 7 + salt) % 11) as i32 - 5;
            let im = ((i * 5 + 3 * salt) % 13) as i32 - 6;
            T::integer(re, im)
        })
        .collect()
}

/// `[m, k] x [k, n]`, or `[m, k, b] x [k, n, b]` when `batch` is set.
fn shapes(m: usize, n: usize, batch: Option<usize>) -> [Vec<usize>; 3] {
    [[m, K], [K, n], [m, n]].map(|matrix| matrix.into_iter().chain(batch).collect())
}

fn config(batched: bool) -> DotGeneralConfig {
    let batch: &[usize] = if batched { &[2] } else { &[] };
    DotGeneralConfig {
        lhs_contracting_dims: [1usize].as_slice().into(),
        rhs_contracting_dims: [0usize].as_slice().into(),
        lhs_batch_dims: batch.into(),
        rhs_batch_dims: batch.into(),
    }
}

fn tensor<T: Element>(shape: &[usize], data: Vec<T>) -> Tensor {
    Tensor::from_vec_col_major(shape.to_vec(), data).expect("tensor")
}

/// The exact product, computed without the engine.
fn reference<T: Element>(
    lhs: &[T],
    rhs: &[T],
    (m, n): (usize, usize),
    batches: usize,
    (lhs_conj, rhs_conj): (bool, bool),
) -> Vec<T> {
    let mut out = Vec::with_capacity(m * n * batches);
    for b in 0..batches {
        for j in 0..n {
            for i in 0..m {
                out.push((0..K).fold(T::integer(0, 0), |sum, k| {
                    sum + lhs[i + m * (k + K * b)].conjugate(lhs_conj)
                        * rhs[k + K * (j + n * b)].conjugate(rhs_conj)
                }));
            }
        }
    }
    out
}

fn measure_alternating(mut call: impl FnMut(usize) -> Heap) -> [Heap; 2] {
    let mut best: [Option<Heap>; 2] = [None, None];
    for round in 0..6 {
        let dest = round % 2;
        let sample = call(dest);
        best[dest] = Some(match best[dest] {
            Some(prev) if (prev.count, prev.bytes) <= (sample.count, sample.bytes) => prev,
            _ => sample,
        });
    }
    best.map(|heap| heap.expect("rounds"))
}

fn check_shape<T: Element>(
    engine_name: &str,
    new_engine: &dyn Fn() -> CpuEngine,
    (m, n): (usize, usize),
    batch: Option<usize>,
) {
    let [lhs_shape, rhs_shape, out_shape] = shapes(m, n, batch);
    let batches = batch.unwrap_or(1);
    let out_len = m * n * batches;
    let result_bytes = out_len * std::mem::size_of::<T>();
    let config = config(batch.is_some());
    // Two request sets, so a warm plan sees fresh input and output addresses.
    let inputs = [1usize, 2].map(|salt| {
        (
            values::<T>(m * K * batches, salt),
            values::<T>(K * n * batches, salt + 4),
        )
    });
    let operands = inputs
        .clone()
        .map(|(lhs, rhs)| (tensor(&lhs_shape, lhs), tensor(&rhs_shape, rhs)));
    let initial = values::<T>(out_len, 9);
    let (zero, one) = (T::integer(0, 0), T::integer(1, 0));
    let (alpha, beta) = (T::integer(2, -1), T::integer(-3, 2));

    // One engine for all requests of the shape: conjugation changes alternate on a warm engine.
    let mut engine = new_engine();
    for &(lhs_conj, rhs_conj) in T::CONJUGATIONS {
        let products = [0, 1].map(|set| {
            let (lhs, rhs) = &inputs[set];
            reference(lhs, rhs, (m, n), batches, (lhs_conj, rhs_conj))
        });
        for (mode, alpha, beta) in [
            ("overwrite", one, zero),
            ("add", one, one),
            ("scaled", alpha, beta),
        ] {
            let accumulation = DotGeneralAccumulation {
                lhs_conj,
                rhs_conj,
                alpha: alpha.coefficient(),
                beta: beta.coefficient(),
            };
            let label = format!(
                "{engine_name} {:?} {out_shape:?} conj=({lhs_conj},{rhs_conj}) {mode}",
                T::dtype()
            );
            let start = if beta == zero {
                vec![T::poison(); out_len]
            } else {
                initial.clone()
            };
            let expected = |set: usize| -> Vec<T> {
                products[set]
                    .iter()
                    .zip(&initial)
                    .map(|(&product, &old)| {
                        if beta == zero {
                            alpha * product
                        } else {
                            alpha * product + beta * old
                        }
                    })
                    .collect()
            };
            let mut outputs = [0, 1].map(|_| tensor(&out_shape, start.clone()));
            let run = |engine: &mut CpuEngine, set: usize, out: &mut Tensor| {
                let (lhs, rhs) = &operands[set];
                engine
                    .dot_general_read_into_accum(
                        TensorRead::from_tensor(lhs),
                        TensorRead::from_tensor(rhs),
                        &config,
                        accumulation,
                        TensorWrite::from_tensor(out),
                    )
                    .expect("dot into");
            };

            // The first use of a conjugation builds its plan, plan-cache tables and scratch.
            let first = measure(|| run(&mut engine, 0, &mut outputs[0]));
            assert_eq!(
                outputs[0].as_slice::<T>().expect("host"),
                expected(0),
                "{label}: first output"
            );
            let untouched = outputs[1].as_slice::<T>().expect("host");
            assert!(
                untouched
                    .iter()
                    .zip(&start)
                    .all(|(a, b)| a == b || (a.is_poison() && b.is_poison())),
                "{label}: a call wrote the other output"
            );

            // Same shapes and plan, other addresses.
            let second = measure(|| run(&mut engine, 1, &mut outputs[1]));
            assert_eq!(
                outputs[1].as_slice::<T>().expect("host"),
                expected(1),
                "{label}: alternate output"
            );
            assert_eq!(
                outputs[0].as_slice::<T>().expect("host"),
                expected(0),
                "{label}: the alternate call wrote the first output"
            );

            // Steady state, still alternating. Taking the minimum per destination discards
            // unrelated harness activity without letting one destination hide the other.
            let warm =
                measure_alternating(|dest| measure(|| run(&mut engine, dest, &mut outputs[dest])));
            let pooled = engine.buffer_pool_stats();

            // Packing scratch alone: the plan is warm, but nothing is retained between calls, so
            // every call requests its scratch again.
            let limit = engine.buffer_pool_limit_bytes();
            engine.set_buffer_pool_limit_bytes(0);
            let scratch =
                measure_alternating(|dest| measure(|| run(&mut engine, dest, &mut outputs[dest])));
            engine.set_buffer_pool_limit_bytes(limit);

            // The control: the same request through the materializing default, on an engine whose
            // plan and scratch are already warm, so what is left is the result temporary.
            let mut control_engine = new_engine();
            let mut control_out = tensor(&out_shape, start.clone());
            run(&mut control_engine, 0, &mut control_out);
            let mut control_out = tensor(&out_shape, start.clone());
            let control = measure(|| {
                dot_general_accum_via_temp(
                    &mut control_engine,
                    TensorRead::from_tensor(&operands[0].0),
                    TensorRead::from_tensor(&operands[0].1),
                    &config,
                    accumulation,
                    TensorWrite::from_tensor(&mut control_out),
                )
                .expect("control")
            });
            assert_eq!(
                control_out.as_slice::<T>().expect("host"),
                expected(0),
                "{label}: control"
            );

            println!(
                "{label}: result={result_bytes} first={first:?} second={second:?} warm={warm:?} \
                 scratch={scratch:?} pooled_outputs={} control={control:?}",
                pooled.buffers
            );
            if result_bytes > TABLE_BOUND {
                assert!(
                    first.bytes < result_bytes,
                    "{label}: the first call requested a result's worth of memory: {first:?}"
                );
            }
            for (call, heap) in [
                ("second", second),
                ("unretained[0]", scratch[0]),
                ("unretained[1]", scratch[1]),
            ] {
                assert!(
                    heap.largest < result_bytes,
                    "{label}: the {call} call requested a result-sized block: {heap:?}"
                );
            }
            for (dest, heap) in warm.into_iter().enumerate() {
                assert_eq!(
                    heap.count, 0,
                    "{label}: warm[{dest}] call allocated: {heap:?}"
                );
            }
            assert_eq!(
                pooled.buffers, 0,
                "{label}: a result temporary went through the engine's output pool"
            );
            assert!(
                control.largest >= result_bytes,
                "{label}: the control shows no result-sized temporary: {control:?}"
            );
        }
    }
}

/// A destination with an offset and gaps between elements: values and gaps are checked, and the
/// request is measured like the compact ones.
fn check_strided<T: Element>((m, n): (usize, usize)) {
    let [lhs_shape, rhs_shape, out_shape] = shapes(m, n, None);
    let (lhs, rhs) = (values::<T>(m * K, 1), values::<T>(K * n, 5));
    let product = reference(&lhs, &rhs, (m, n), 1, (false, false));
    let (lhs, rhs) = (tensor(&lhs_shape, lhs), tensor(&rhs_shape, rhs));
    let (offset, row, column) = (3, 2, 2 * m + 1);
    let gap = T::integer(77, 0);
    let mut storage = vec![gap; offset + column * n];
    let accumulation = DotGeneralAccumulation::overwrite(T::dtype()).expect("overwrite");
    let config = config(false);
    let mut engine = CpuEngine::serial();
    let warm = (0..6)
        .map(|_| {
            let view = TypedTensorViewMut::from_slice(
                out_shape.as_slice(),
                [row as isize, column as isize],
                offset as isize,
                &mut storage,
            )
            .expect("view");
            let out = TensorWrite::from_view(T::erase(view));
            measure(|| {
                engine
                    .dot_general_read_into_accum(
                        TensorRead::from_tensor(&lhs),
                        TensorRead::from_tensor(&rhs),
                        &config,
                        accumulation,
                        out,
                    )
                    .expect("strided dot into");
            })
        })
        .min_by_key(|heap| (heap.count, heap.bytes))
        .expect("rounds");
    let mut expected = vec![gap; storage.len()];
    for j in 0..n {
        for i in 0..m {
            expected[offset + row * i + column * j] = product[i + m * j];
        }
    }
    assert_eq!(storage, expected, "strided {:?}", T::dtype());
    println!(
        "serial {:?} {out_shape:?} strided overwrite: result={} warm={warm:?} pooled_outputs={}",
        T::dtype(),
        m * n * std::mem::size_of::<T>(),
        engine.buffer_pool_stats().buffers
    );
}

#[test]
fn dot_into_requests_no_result_sized_temporary() {
    let serial: &dyn Fn() -> CpuEngine = &CpuEngine::serial;
    let pooled: &dyn Fn() -> CpuEngine = &|| {
        let pool = tenferro_cpu::Pool::builder()
            .threads(2)
            .build()
            .expect("pool");
        CpuEngine::try_new(pool).expect("team")
    };
    for (name, new_engine) in [("serial", serial), ("pool(2)", pooled)] {
        for sides in SIDES {
            for batch in [None, Some(BATCH)] {
                check_shape::<f64>(name, new_engine, sides, batch);
                check_shape::<Complex64>(name, new_engine, sides, batch);
            }
        }
    }
    check_strided::<f64>(SIDES[2]);
    check_strided::<Complex64>(SIDES[2]);
}

//! Warm allocation behavior of the normalization and softmax overwrite
//! destinations (#3362).
//!
//! `softmax_into` and the normalization `_into` entries reuse the allocating
//! provider route and copy its same-device result temporary through the
//! engine's validated copy path. On a fresh engine that temporary is the one
//! payload-sized buffer the allocating call also takes; once the pool is warm,
//! a steady-state `_into` call allocates no payload-sized buffer. The provider's
//! reduction scratch is separate and is not counted here as a destination copy.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use tenferro_cpu::CpuEngine;
use tenferro_runtime::{CoreOps, TypedTensor};
use tenferro_tensor::Dest;

const ROWS: usize = 8;
const COLS: usize = 8;
const LEN: usize = ROWS * COLS;
const RESULT_BYTES: usize = LEN * size_of::<f64>();

thread_local! {
    static ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
static LARGE_ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

struct Allocator;

// SAFETY: all allocations and deallocations are forwarded unchanged to System.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ENABLED.try_with(std::cell::Cell::get).unwrap_or(false) && layout.size() >= RESULT_BYTES
        {
            LARGE_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: the caller's layout is forwarded verbatim.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` originate from System.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if ENABLED.try_with(std::cell::Cell::get).unwrap_or(false) && size >= RESULT_BYTES {
            LARGE_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: the caller's pointer and requested size are forwarded.
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Allocator = Allocator;

fn measure(call: impl FnOnce()) -> usize {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ENABLED.with(|enabled| enabled.set(false));
        }
    }
    LARGE_ALLOCATIONS.store(0, Ordering::Relaxed);
    ENABLED.with(|enabled| enabled.set(true));
    let reset = Reset;
    call();
    drop(reset);
    LARGE_ALLOCATIONS.load(Ordering::Relaxed)
}

#[test]
fn overwrite_destinations_reuse_the_provider_temporary_when_warm() {
    let values: Vec<f64> = (0..LEN).map(|i| (i as f64) * 0.125 - 3.0).collect();
    let a = TypedTensor::<f64>::from_vec_col_major(vec![ROWS, COLS], values).unwrap();
    let mask = TypedTensor::<bool>::from_vec_col_major(vec![ROWS, 1], vec![true; ROWS]).unwrap();
    let weight = TypedTensor::<f64>::from_vec_col_major(vec![COLS], vec![1.0; COLS]).unwrap();
    let bias = TypedTensor::<f64>::from_vec_col_major(vec![COLS], vec![0.25; COLS]).unwrap();

    type AllocCall<'a> = Box<dyn FnMut(&mut CpuEngine) + 'a>;
    type IntoCall<'a> = Box<dyn FnMut(&mut CpuEngine, &mut TypedTensor<f64>) + 'a>;
    let cases: Vec<(&str, AllocCall<'_>, IntoCall<'_>)> = vec![
        (
            "softmax",
            Box::new(|e| drop(a.softmax(1, e).unwrap())),
            Box::new(|e, out| a.softmax_into(1, e, Dest::overwrite(out)).unwrap()),
        ),
        (
            "log_softmax",
            Box::new(|e| drop(a.log_softmax(1, e).unwrap())),
            Box::new(|e, out| a.log_softmax_into(1, e, Dest::overwrite(out)).unwrap()),
        ),
        (
            "masked_softmax",
            Box::new(|e| drop(a.masked_softmax(&mask, 1, e).unwrap())),
            Box::new(|e, out| {
                a.masked_softmax_into(&mask, 1, e, Dest::overwrite(out))
                    .unwrap()
            }),
        ),
        (
            "masked_log_softmax",
            Box::new(|e| drop(a.masked_log_softmax(&mask, 1, e).unwrap())),
            Box::new(|e, out| {
                a.masked_log_softmax_into(&mask, 1, e, Dest::overwrite(out))
                    .unwrap()
            }),
        ),
        (
            "layer_norm",
            Box::new(|e| {
                drop(
                    a.layer_norm(1, Some(&weight), Some(&bias), 1e-5, e)
                        .unwrap(),
                )
            }),
            Box::new(|e, out| {
                a.layer_norm_into(1, Some(&weight), Some(&bias), 1e-5, e, Dest::overwrite(out))
                    .unwrap()
            }),
        ),
        (
            "rms_norm",
            Box::new(|e| drop(a.rms_norm(1, Some(&weight), Some(&bias), 1e-5, e).unwrap())),
            Box::new(|e, out| {
                a.rms_norm_into(1, Some(&weight), Some(&bias), 1e-5, e, Dest::overwrite(out))
                    .unwrap()
            }),
        ),
    ];

    for (name, mut allocating, mut into) in cases {
        let mut fresh_alloc = CpuEngine::serial();
        let baseline = measure(|| allocating(&mut fresh_alloc));

        let mut out =
            TypedTensor::<f64>::from_vec_col_major(vec![ROWS, COLS], vec![f64::NAN; LEN]).unwrap();
        let mut fresh_into = CpuEngine::serial();
        let fresh = measure(|| into(&mut fresh_into, &mut out));
        assert_eq!(
            fresh, baseline,
            "{name}_into took {fresh} payload-sized buffers on a fresh engine; allocating took \
             {baseline}"
        );

        let mut warm_engine = CpuEngine::serial();
        for _ in 0..8 {
            into(&mut warm_engine, &mut out);
        }
        let warm = measure(|| into(&mut warm_engine, &mut out));
        eprintln!("{name}_into: fresh {fresh}, allocating {baseline}, warm {warm}");
        assert_eq!(
            warm, 0,
            "{name}_into allocated {warm} payload-sized buffers in steady state"
        );
    }
}

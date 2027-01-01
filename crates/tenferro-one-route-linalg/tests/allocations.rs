//! A warm call allocates nothing for each call: outputs come from the pool, and
//! copies of operands and the workspace of the provider from the scratch of the
//! engine.

mod common;

use common::{c, noise, random, single, strided, tensor, Mat, C};
use std::{
    alloc::{GlobalAlloc, Layout as AllocLayout, System},
    cell::Cell,
};
use tenferro_core::{
    layout::Layout,
    op::{apply, apply_outputs, run_into, Input, Op},
    tensor::Tensor,
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_linalg::{
    Cholesky, Det, Eig, Eigh, Eigvals, Eigvalsh, FullPivLu, FullPivLuSolve, FullPivLuTruncated,
    HouseholderQr, Inv, Lstsq, Lu, Norm, NormOrd, Outer, Pinv, Qr, QrGauge, RankRevealingQr,
    Slogdet, Solve, Svd, Svdvals, TriangularSolve, Uplo, VectorGauge,
};

thread_local! { static ALLOCATIONS: Cell<usize> = const { Cell::new(0) }; }

struct Counting;

fn count() {
    ALLOCATIONS.with(|n| n.set(n.get() + 1));
}

// SAFETY: every request is forwarded unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: AllocLayout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations(f: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    f();
    ALLOCATIONS.with(Cell::get) - before
}

/// Allocations of a warm call into the caller's tensors, and of one that
/// returns new ones.
fn warm(op: &impl Op, inputs: &[&Tensor]) -> (usize, usize) {
    let mut engine = serial();
    let mut y = apply_outputs(op, &mut engine, inputs.iter().copied()).unwrap();
    for _ in 0..2 {
        drop(apply_outputs(op, &mut engine, inputs.iter().copied()).unwrap());
        run_into(op, &mut engine, inputs.iter().copied(), &mut y).unwrap();
    }
    let into = allocations(|| {
        run_into(op, &mut engine, inputs.iter().copied(), &mut y).unwrap();
    });
    let fresh = allocations(|| {
        drop(apply_outputs(op, &mut engine, inputs.iter().copied()).unwrap());
    });
    (into, fresh)
}

fn definite(n: usize) -> Mat {
    let a = random::<C>(1, n, n);
    let mut product = a.dot(&a.h());
    for i in 0..n {
        product.v[i * (n + 1)] = c(product.at(i, i).re + 1.0, 0.0);
    }
    product
}

#[test]
fn a_warm_call_allocates_only_the_list_of_its_outputs() {
    for n in [2, 8] {
        let all = definite(n);
        let compact = single::<C>(&all);
        // A row-major operand with the flag set has to be copied.
        let layout = Layout::new(&[n, n], &[n as isize, 1], 0).unwrap();
        for a in [compact, strided::<C>(layout, &all.v)] {
            let b = tensor::<C>(&[n, 2], &noise::<C>(2, 2 * n));
            let v = tensor::<C>(&[n], &noise::<C>(3, n));
            let canonical = VectorGauge::CanonicalPivot;
            let gauge = QrGauge::PositiveDiagonal;
            let svd = Svd {
                gauge: canonical,
                ..Default::default()
            };
            let eigh = Eigh {
                gauge: canonical,
                uplo: Uplo::Upper,
            };
            let pivoted = RankRevealingQr {
                gauge,
                ..Default::default()
            };
            let truncated = FullPivLuTruncated::default();
            let upper = Cholesky { uplo: Uplo::Upper };
            for (name, counts) in [
                ("svd", warm(&svd, &[&a])),
                ("svdvals", warm(&Svdvals, &[&a])),
                ("eigh", warm(&eigh, &[&a])),
                ("eigvalsh", warm(&Eigvalsh::default(), &[&a])),
                ("eig", warm(&Eig, &[&a])),
                ("eigvals", warm(&Eigvals, &[&a])),
                ("qr", warm(&Qr { gauge }, &[&a])),
                ("pivoted qr", warm(&pivoted, &[&a])),
                ("lu", warm(&Lu, &[&a])),
                ("cholesky", warm(&upper, &[&a])),
                ("solve", warm(&Solve::default(), &[&a, &b])),
                ("full solve", warm(&FullPivLuSolve::default(), &[&a, &b])),
                ("triangular", warm(&TriangularSolve::default(), &[&a, &b])),
                ("det", warm(&Det, &[&a])),
                ("slogdet", warm(&Slogdet, &[&a])),
                ("inv", warm(&Inv, &[&a])),
                ("pinv", warm(&Pinv::default(), &[&a])),
                ("lstsq", warm(&Lstsq, &[&a, &b])),
                ("norm", warm(&Norm::default(), &[&a])),
                ("columns", warm(&Norm::default().axes([0]), &[&a])),
                ("one norm", warm(&Norm::new(NormOrd::P(1.0)), &[&a])),
                ("two norm", warm(&Norm::new(NormOrd::P(2.0)), &[&a])),
                ("moduli", warm(&Norm::default().axes([]), &[&a])),
                ("outer", warm(&Outer, &[&v, &v])),
            ] {
                assert_eq!(counts, (0, 1), "{name}, n = {n}");
            }
            // The entry keeps its records inline for up to four outputs; more
            // cost a number that does not depend on the size.
            for (name, counts) in [
                ("full lu", warm(&FullPivLu, &[&a])),
                ("truncated lu", warm(&truncated, &[&a])),
            ] {
                assert_eq!(counts, (5, 5), "{name}, n = {n}");
            }
        }
    }
}

#[test]
fn a_single_output_needs_no_allocation_at_all() {
    let mut engine = serial();
    let a = single::<C>(&definite(4));
    let b = || tensor::<C>(&[4, 2], &noise::<C>(2, 8));
    let (borrowed, consumed) = (b(), b());
    for _ in 0..2 {
        drop(apply(&Solve::default(), &mut engine, [&a, &borrowed]).unwrap());
    }
    let borrowed = allocations(|| {
        drop(apply(&Solve::default(), &mut engine, [&a, &borrowed]).unwrap());
    });
    let operands = [Input::from(&a), Input::from(consumed)];
    let consumed = allocations(|| drop(apply(&Solve::default(), &mut engine, operands).unwrap()));
    assert_eq!((borrowed, consumed), (0, 0));
}

#[test]
fn a_warm_state_allocates_only_the_list_of_its_two_tensors() {
    let mut engine = serial();
    let a = single::<C>(&random::<C>(1, 8, 3));
    let block = single::<C>(&random::<C>(2, 8, 2));
    let small = single::<C>(&random::<C>(3, 3, 2));
    let gauge = QrGauge::PositiveDiagonal;
    let mut counts = [0; 5];
    for _ in 0..3 {
        let mut qr = None;
        counts[0] = allocations(|| qr = HouseholderQr::factor(&mut engine, &a).ok());
        let qr = qr.unwrap();
        counts[1] = allocations(|| drop(qr.append(&mut engine, &block).unwrap()));
        counts[2] = allocations(|| drop(qr.r(&mut engine, gauge).unwrap()));
        counts[3] = allocations(|| drop(qr.q_columns(&mut engine, 0..8, gauge).unwrap()));
        counts[4] = allocations(|| drop(qr.apply_q(&mut engine, &small, gauge).unwrap()));
    }
    assert_eq!(counts, [1, 1, 0, 0, 0]);
}

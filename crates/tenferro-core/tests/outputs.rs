//! Output extents: exact, bounded and deferred (O3, K3, K4).

use std::sync::Mutex;

use tenferro_core::{
    engine::{Device, Engine},
    layout::Layout,
    op::{
        apply, apply_outputs, run_into, run_into_with_modes, Call, Dims, Error, Extent, Meta,
        Metas, Op, Shapes, NO_INPUTS,
    },
    storage::HostPool,
    target::{Coeff, TargetMode},
    tensor::{DType, Tensor},
};

struct Host;
impl Device for Host {}

/// Produces `0, 1, 2, …` in one output per entry.
#[derive(Debug)]
struct Produce(Vec<Output>);

#[derive(Debug, Clone, Copy)]
struct Output {
    extent: Extent,
    /// Rows are known before the call; columns are `cap` until `cols` is.
    cap: usize,
    cols: usize,
}

const ROWS: usize = 2;

const fn output(extent: Extent, cap: usize, cols: usize) -> Output {
    Output { extent, cap, cols }
}

impl Op for Produce {
    fn infer(&self, cx: &mut Shapes, _: &[Meta], y: &mut Metas) -> Result<(), Error> {
        for output in &self.0 {
            let mut dims = Dims::new(&[ROWS, output.cap]);
            if output.extent == Extent::Deferred {
                dims[1] = cx.symbolic()?;
            }
            y.push(Meta::new(DType::F64, dims).with_extent(output.extent));
        }
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, _, y) = call.open(self)?;
        for (y, output) in y.iter_mut().zip(&self.0) {
            let dims = [ROWS, output.cols];
            if output.extent == Extent::Deferred {
                assert!(matches!(y.acquire_fresh::<f64>(), Err(Error::Extent)));
                e.allocate(y, &dims)?;
                assert!(matches!(e.allocate(y, &dims), Err(Error::Extent)));
            }
            let mut guard = y.acquire_fresh::<f64>()?;
            if output.extent == Extent::Bounded {
                guard.publish(&dims)?;
                assert!(matches!(guard.publish(&dims), Err(Error::Extent)));
            }
            let values: Vec<_> = (0..ROWS * output.cols).map(|i| i as f64).collect();
            guard.copy_from(&values)?;
        }
        Ok(())
    }
}

fn values(tensor: &Tensor) -> Vec<f64> {
    tensor.map().unwrap().host::<f64>().unwrap().data().to_vec()
}

#[test]
fn every_extent_class_gives_a_compact_output() {
    let mut engine = Engine::new(Host);
    let op = Produce(vec![
        output(Extent::Exact, 3, 3),
        output(Extent::Bounded, 3, 1),
        output(Extent::Deferred, 0, 2),
    ]);
    let outputs = apply_outputs(&op, &mut engine, NO_INPUTS).unwrap();
    for (tensor, cols) in outputs.iter().zip([3, 1, 2]) {
        assert_eq!(tensor.layout(), &Layout::compact(&[ROWS, cols]).unwrap());
        let expected: Vec<_> = (0..ROWS * cols).map(|i| i as f64).collect();
        assert_eq!(values(tensor), expected);
    }
    let empty = Produce(vec![output(Extent::Deferred, 0, 0)]);
    let empty = apply(&empty, &mut engine, NO_INPUTS).unwrap();
    assert_eq!(empty.layout().dims(), [ROWS, 0]);
}

#[test]
fn a_deferred_output_is_allocated_exactly_once() {
    let pool = HostPool::new(0);
    let mut engine = Engine::new(Host).with_host_pool(pool.clone());
    let op = Produce(vec![output(Extent::Deferred, 0, 5)]);
    let _y = apply(&op, &mut engine, NO_INPUTS).unwrap();
    assert_eq!(pool.stats().allocations, 1);
}

#[test]
fn capacity_overflow_and_missing_or_contradicting_extents_are_errors() {
    #[derive(Debug)]
    struct Misuse(Extent, fn(Call<'_>, &Misuse) -> Result<(), Error>);
    impl Op for Misuse {
        fn infer(&self, cx: &mut Shapes, _: &[Meta], y: &mut Metas) -> Result<(), Error> {
            let mut dims = Dims::new(&[ROWS, 3]);
            if self.0 == Extent::Deferred {
                dims[1] = cx.symbolic()?;
            }
            y.push(Meta::new(DType::F64, dims).with_extent(self.0));
            Ok(())
        }
        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            (self.1)(call, self)
        }
    }
    let mut engine = Engine::new(Host);
    let mut run = |extent, kernel| apply(&Misuse(extent, kernel), &mut engine, NO_INPUTS);

    let over_capacity = run(Extent::Bounded, |call, op| {
        let (_, _, y) = call.open(op)?;
        y[0].acquire_fresh::<f64>()?.publish(&[ROWS, 4])
    });
    assert!(matches!(over_capacity, Err(Error::Shape)));
    let unpublished = run(Extent::Bounded, |call, op| {
        let (_, _, y) = call.open(op)?;
        y[0].acquire_fresh::<f64>()?.fill(1.0)
    });
    assert!(matches!(unpublished, Err(Error::Extent)));
    // The unsafe declaration does not replace the missing extents either.
    let declared = run(Extent::Bounded, |call, op| {
        let (_, _, y) = call.open(op)?;
        let mut guard = y[0].acquire_fresh::<f64>()?;
        guard.as_mut_slice().iter_mut().for_each(|slot| {
            slot.write(1.0);
        });
        // SAFETY: the loop wrote the whole capacity.
        unsafe { guard.finish() };
        Ok(())
    });
    assert!(matches!(declared, Err(Error::Unwritten)));
    let exact = run(Extent::Exact, |call, op| {
        let (mut e, _, y) = call.open(op)?;
        assert!(matches!(
            e.allocate(&mut y[0], &[ROWS, 3]),
            Err(Error::Extent)
        ));
        y[0].acquire_fresh::<f64>()?.publish(&[ROWS, 3])
    });
    assert!(matches!(exact, Err(Error::Extent)));
    // The first extent of a deferred output was known before the call.
    let contradiction = run(Extent::Deferred, |call, op| {
        let (mut e, _, y) = call.open(op)?;
        e.allocate(&mut y[0], &[ROWS + 1, 3])
    });
    assert!(matches!(contradiction, Err(Error::Shape)));
    let never_allocated = run(Extent::Deferred, |call, op| call.open(op).map(|_| ()));
    assert!(matches!(never_allocated, Err(Error::Unwritten)));
}

const PADDING: f64 = 99.0;

/// A `[2, 3]` destination with a hole after every column.
fn padded() -> Tensor {
    let buffer = hostbuf::Buffer::from(vec![PADDING; 8]);
    Tensor::from_host_buffer(Layout::new(&[ROWS, 3], &[1, 3], 0).unwrap(), buffer)
        .ok()
        .unwrap()
        .into_dyn()
}

#[test]
fn a_wrong_second_shape_leaves_both_destinations_and_their_padding_unchanged() {
    let mut engine = Engine::new(Host);
    for extent in [Extent::Bounded, Extent::Deferred] {
        let mut y = [padded(), padded()];
        // The second output has two columns, which only the kernel finds out.
        let op = Produce(vec![output(Extent::Exact, 3, 3), output(extent, 4, 2)]);
        let result = run_into(&op, &mut engine, NO_INPUTS, &mut y);
        assert!(matches!(result, Err(Error::Shape)));
        for y in &y {
            assert_eq!(values(y), [PADDING; 8]);
        }
        let op = Produce(vec![output(Extent::Exact, 3, 3), output(extent, 4, 3)]);
        run_into(&op, &mut engine, NO_INPUTS, &mut y).unwrap();
        for y in &y {
            assert_eq!(values(y), [0.0, 1.0, PADDING, 2.0, 3.0, PADDING, 4.0, 5.0]);
        }
    }
    // Twice two outputs of six elements each.
    assert_eq!(engine.usage().staged, 24);
}

#[test]
fn a_destination_that_cannot_match_is_refused_before_the_kernel_runs() {
    static RAN: Mutex<bool> = Mutex::new(false);
    #[derive(Debug)]
    struct Never(Produce);
    impl Op for Never {
        fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
            self.0.infer(cx, x, y)
        }
        fn run(&self, _: Call<'_>) -> Result<(), Error> {
            *RAN.lock().unwrap() = true;
            Err(Error::Unsupported)
        }
    }
    let mut engine = Engine::new(Host);
    // Three columns exceed the capacity; two rows are not three.
    let rows = Tensor::new([3, 3], &[PADDING; 9]).unwrap().into_dyn();
    for (extent, destination) in [(Extent::Bounded, padded()), (Extent::Deferred, rows)] {
        let mut y = [destination];
        let op = Never(Produce(vec![output(extent, 2, 2)]));
        let result = run_into(&op, &mut engine, NO_INPUTS, &mut y);
        assert!(matches!(result, Err(Error::Shape)));
        assert!(values(&y[0]).iter().all(|&v| v == PADDING));
    }
    assert!(!*RAN.lock().unwrap());
}

#[test]
fn a_bounded_result_is_combined_once_its_shape_is_accepted() {
    let mut engine = Engine::new(Host);
    let op = Produce(vec![output(Extent::Bounded, 5, 3)]);
    let mode = TargetMode::Combine {
        alpha: Coeff::real(2.0),
        beta: Coeff::real(1.0),
    };
    let mut y = [padded()];
    run_into_with_modes(&op, &mut engine, NO_INPUTS, &mut y, &[mode]).unwrap();
    let combined = [0.0, 2.0, 0.0, 4.0, 6.0, 0.0, 8.0, 10.0].map(|v| v + PADDING);
    assert_eq!(values(&y[0]), combined);
}

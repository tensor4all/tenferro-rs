//! Metadata transforms, mutable mapping and external payloads (S1, T5, T6).

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use tenferro_core::{
    engine::{Device, Engine, EngineTarget},
    layout::{Layout, LayoutError},
    op::{
        apply, run_into, Alias, AliasKind, Call, Dims, Error, Meta, Metas, Op, Operand, Shapes,
        Support,
    },
    storage::{ExternalPayload, ReadOnlyHost},
    target::TargetMeta,
    tensor::{DType, Dyn, Element, ExternalType, Tensor, TensorError},
};

struct Host;
impl Device for Host {}

/// Elements in column-major order of the indices.
fn logical<T: Element>(tensor: &Tensor) -> Vec<T> {
    let guard = tensor.map().unwrap();
    let view = guard.host::<T>().unwrap();
    let count: usize = view.dims().iter().product();
    let at = |mut linear: usize| {
        let axes = view.dims().iter().zip(view.strides());
        let offset = axes.fold(view.offset(), |offset, (&dim, &stride)| {
            let index = linear % dim;
            linear /= dim;
            offset + index as isize * stride
        });
        view.data()[offset as usize]
    };
    (0..count).map(at).collect()
}

#[test]
fn transforms_share_storage_and_select_the_right_elements() {
    let a = Tensor::new([2, 3], &[0, 1, 2, 3, 4, 5]).unwrap();
    assert_eq!(logical::<i32>(&a.t()), [0, 2, 4, 1, 3, 5]);
    assert_eq!(a.t().map().unwrap()[[2, 1]], 5);
    let swapped = a.permute(&[1, 0]).unwrap();
    assert_eq!(swapped.layout(), a.t().layout());
    let odd = a.slice(1, 0..3, 2).unwrap();
    assert_eq!(logical::<i32>(&odd), [0, 1, 4, 5]);
    let back = a.slice(1, 1..3, -1).unwrap();
    assert_eq!(logical::<i32>(&back), [4, 5, 2, 3]);
    let none = a.slice(1, 2..2, 1).unwrap();
    assert_eq!(none.layout().dims(), [2, 0]);
    assert!(logical::<i32>(&none).is_empty());
    let column = back.slice(0, 1..2, 1).unwrap().reshape([2]);
    // Two of six elements that do not follow each other.
    assert!(matches!(
        column,
        Err(TensorError::Layout(LayoutError::Reshape))
    ));
    let flat = a.reshape([6]).unwrap();
    let base = a.map().unwrap().host().unwrap().ptr();
    assert_eq!(flat.map().unwrap().host().unwrap().ptr(), base);
    let row = Tensor::new([1, 2], &[7, 8]).unwrap();
    let repeated = row.broadcast_in_dim([2, 3, 2], &[1, 2]).unwrap();
    assert_eq!(logical::<i32>(&repeated), [[7; 6], [8; 6]].concat());

    for result in [
        a.slice(2, 0..1, 1).map(|_| ()),
        a.slice(1, 0..4, 1).map(|_| ()),
        a.slice(1, 0..3, 0).map(|_| ()),
        a.permute(&[0, 0]).map(|_| ()),
        a.reshape([5]).map(|_| ()),
        a.broadcast_in_dim([2, 4], &[0, 1]).map(|_| ()),
        a.broadcast_in_dim([2, 3], &[0, 0]).map(|_| ()),
    ] {
        assert!(matches!(result, Err(TensorError::Layout(_))));
    }
}

#[test]
fn a_mutable_map_needs_exclusive_writable_and_distinct_elements() {
    let a = Tensor::new([2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let mut t = a.t();
    assert!(matches!(t.map_mut(), Err(TensorError::SharedStorage)));
    drop(a);
    let mut guard = t.map_mut().unwrap();
    let mut view = guard.host().unwrap();
    assert_eq!(view.strides(), [2, 1]);
    view.data_mut()[2] = 30.0;
    guard.commit();
    assert_eq!(t.map().unwrap()[[1, 0]], 30.0);

    // Without `commit` the writes stay, unspecified but initialised.
    t.map_mut().unwrap().host().unwrap().data_mut()[0] = 5.0;
    assert_eq!(logical::<f64>(&t), [5.0, 30.0, 2.0, 4.0]);

    let mut repeated = Tensor::new([1], &[1.0])
        .unwrap()
        .broadcast_in_dim([3], &[0])
        .unwrap();
    assert!(matches!(repeated.map_mut(), Err(TensorError::Aliased)));

    static VALUES: [i32; 2] = [1, 2];
    // SAFETY: a static is initialised, immutable and never released.
    let owner = unsafe { ReadOnlyHost::new((&VALUES[0]).into(), 1, true, || {}) };
    let mut imported = Tensor::from_read_only_host(Layout::compact(&[1]).unwrap(), owner)
        .ok()
        .unwrap();
    assert!(matches!(imported.map_mut(), Err(TensorError::ReadOnly)));
}

/// Adds one; the output may keep the operand's elements in place.
#[derive(Debug)]
struct Relabel;

impl Op for Relabel {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(x[0].clone());
        Ok(())
    }

    fn aliases(&self) -> &[Alias] {
        &[Alias {
            input: 0,
            output: 0,
            kind: AliasKind::CompactRelabel,
        }]
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, x, y) = call.open(self)?;
        y[0].load(x[0], |values: &mut [f64]| {
            values.iter_mut().for_each(|value| *value += 1.0);
            Ok(())
        })
    }
}

#[test]
fn a_permuted_operand_with_equal_extents_is_not_taken_over() {
    let mut engine = Engine::new(Host);
    let a = Tensor::new([2, 2], &[0.0, 1.0, 2.0, 3.0]).unwrap();
    let base = a.map().unwrap().host().unwrap().ptr();
    let permuted = a.t();
    drop(a);
    let y = apply(&Relabel, &mut engine, [permuted]).unwrap();
    assert_ne!(y.map().unwrap().host::<f64>().unwrap().ptr(), base);
    assert_eq!(logical::<f64>(&y), [1.0, 3.0, 2.0, 4.0]);
}

/// Counts live elements of an external type.
#[derive(Debug)]
struct Tropical(Vec<i64>, Arc<AtomicUsize>);

impl Drop for Tropical {
    fn drop(&mut self) {
        self.1.fetch_add(1, Ordering::Relaxed);
    }
}

/// Doubles tropical numbers; `sum` also accepts them but returns `i64`.
#[derive(Debug)]
struct Double {
    sum: bool,
}

impl Op for Double {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        if x[0].dtype != DType::External(ExternalType::of::<Tropical>()) {
            return Err(Error::Unsupported);
        }
        y.push(if self.sum {
            Meta::new(DType::I64, Dims::new(&[]))
        } else {
            x[0].clone()
        });
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, x, y) = call.open(self)?;
        let Operand::Read { view, .. } = x[0] else {
            return Err(Error::Shape);
        };
        let x = view.external::<Tropical>().ok_or(Error::Unsupported)?;
        if self.sum {
            return y[0].acquire_fresh::<i64>()?.fill(x.0.iter().sum());
        }
        let wrong = y[0].finish_external(ExternalPayload::new(0_u8));
        assert!(matches!(wrong, Err(Error::Tensor(TensorError::DType))));
        let doubled = x.0.iter().map(|v| 2 * v).collect();
        y[0].finish_external(ExternalPayload::new(Tropical(doubled, x.1.clone())))
    }
}

#[test]
fn external_payloads_pass_the_entry_and_are_released_once() {
    let mut engine = Engine::new(Host);
    let released = Arc::new(AtomicUsize::new(0));
    let payload = ExternalPayload::new(Tropical(vec![1, 2], released.clone()));
    let x = Tensor::from_external([2], payload).unwrap().into_dyn();
    let y = apply(&Double { sum: false }, &mut engine, [&x]).unwrap();
    assert_eq!(y.external::<Tropical>().unwrap().0, [2, 4]);
    assert!(y.external::<u8>().is_none());
    assert!(matches!(y.map(), Err(TensorError::NotHost)));
    let sum = apply(&Double { sum: true }, &mut engine, [&y]).unwrap();
    assert_eq!(logical::<i64>(&sum), [6]);

    // An op that does not name the type refuses it, and so does every
    // caller destination.
    let plain = Tensor::new([1], &[1.0]).unwrap();
    let refused = apply(&Double { sum: true }, &mut engine, [&plain]);
    assert!(matches!(refused, Err(Error::Unsupported)));
    let mut destination = [x.cast::<Dyn, Dyn>().unwrap()];
    let refused = run_into(&Double { sum: false }, &mut engine, [&y], &mut destination);
    assert!(matches!(refused, Err(Error::Unsupported)));

    drop((x, destination));
    assert_eq!(released.load(Ordering::Relaxed), 1);
    drop(y);
    assert_eq!(released.load(Ordering::Relaxed), 2);
}

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use tenferro_core::{
    engine::{Device, Engine},
    layout::Layout,
    op::{run_into, Call, Dims, Error, Meta, Metas, Op, Shapes},
    storage::HostPool,
    tensor::{DType, Dyn, Tensor, TensorError},
};

#[test]
fn native_alignment_and_final_drop_reuse() {
    let pool = HostPool::new(4096);
    let a = Tensor::new_in([1], &[0xdead_beef_u32 as i32], &pool).unwrap();
    let addr = a.map().unwrap().host().unwrap().data().as_ptr().addr();
    assert_eq!(addr % 64, 0);
    let alias = a.cast::<i32, Dyn>().unwrap();
    drop(a);
    let other = Tensor::new_in([1], &[4_i32], &pool).unwrap();
    assert_ne!(
        other.map().unwrap().host().unwrap().data().as_ptr().addr(),
        addr
    );
    std::thread::spawn(move || {
        assert_eq!(
            alias.map().unwrap().host().unwrap().data(),
            &[0xdead_beef_u32 as i32]
        );
        drop(alias);
    })
    .join()
    .unwrap();
    // Exact same allocation layout, but a different element type with invalid
    // representations: reuse must overwrite all four bytes before borrowing.
    let reused = Tensor::new_in([4], &[true, false, false, true], &pool).unwrap();
    drop(pool);
    let guard = reused.map().unwrap();
    let raw = guard.host().unwrap();
    assert_eq!(raw.data().as_ptr().addr(), addr);
    assert_eq!(raw.data(), &[true, false, false, true]);
}

#[test]
fn empty_native_storage_maps() {
    let empty = Tensor::new([0], &[] as &[f64]).unwrap();
    assert!(empty.map().unwrap().host().unwrap().data().is_empty());
}

#[test]
fn adopted_span_returns_owner_on_error_and_releases_after_last_alias() {
    let released = Arc::new(AtomicUsize::new(0));
    let witness = released.clone();
    let mut data = vec![42_i32];
    let ptr = data.as_mut_ptr();
    // SAFETY: the callback owns the backing Vec and is its only remaining
    // owner. No one else accesses the writable span until release.
    let buffer = unsafe {
        hostbuf::Buffer::from_foreign(ptr, 1, move || {
            drop(data);
            witness.fetch_add(1, Ordering::Relaxed);
        })
        .ok()
        .unwrap()
    };
    let Err((_, buffer)) = Tensor::from_host_buffer(Layout::compact(&[2]).unwrap(), buffer) else {
        panic!("out-of-bounds adoption must return the owner");
    };
    assert_eq!(released.load(Ordering::Relaxed), 0);
    let a = Tensor::from_host_buffer(Layout::compact(&[1]).unwrap(), buffer)
        .ok()
        .unwrap();
    assert_eq!(a.map().unwrap().host().unwrap().data().as_ptr(), ptr);
    let alias = a.cast::<Dyn, Dyn>().unwrap();
    drop(a);
    assert_eq!(released.load(Ordering::Relaxed), 0);
    drop(alias);
    assert_eq!(released.load(Ordering::Relaxed), 1);
}

#[derive(Debug)]
struct Host;
impl Device for Host {}

#[derive(Debug)]
struct Fill;

impl Op for Fill {
    fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
        outputs.push(Meta {
            dtype: DType::F64,
            dims: Dims::new(&[2]),
        });
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, _, mut targets) = call.open(self)?;
        targets[0].acquire_mut::<f64>()?.copy_from(&[9.0, 8.0])
    }
}

#[test]
fn s2_unique_owner_writes() {
    let pool = HostPool::new(4096);
    let mut engine = Engine::new(Host);
    let mut dest: Tensor = Tensor::new_in([2], &[1.0_f64, 2.0], &pool)
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    run_into(&Fill, &mut engine, &[], std::slice::from_mut(&mut dest)).unwrap();
    assert_eq!(
        dest.map().unwrap().host::<f64>().unwrap().data(),
        &[9.0, 8.0]
    );
}

#[test]
fn s2_shared_owner_is_rejected() {
    let pool = HostPool::new(4096);
    let mut engine = Engine::new(Host);
    let shared: Tensor = Tensor::new_in([2], &[1.0_f64, 2.0], &pool)
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let alias = shared.cast::<Dyn, Dyn>().unwrap();
    let mut shared = shared;
    assert!(matches!(
        run_into(&Fill, &mut engine, &[], std::slice::from_mut(&mut shared)),
        Err(Error::Tensor(TensorError::SharedStorage))
    ));
    assert_eq!(
        shared.map().unwrap().host::<f64>().unwrap().data(),
        &[1.0, 2.0]
    );
    drop(alias);
    run_into(&Fill, &mut engine, &[], std::slice::from_mut(&mut shared)).unwrap();
    assert_eq!(
        shared.map().unwrap().host::<f64>().unwrap().data(),
        &[9.0, 8.0]
    );
}

#[test]
fn s2_last_reference_dropped_on_another_thread() {
    let pool = HostPool::new(4096);
    let tensor: Tensor = Tensor::new_in([1], &[7.0_f64], &pool)
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let addr = tensor
        .map()
        .unwrap()
        .host::<f64>()
        .unwrap()
        .data()
        .as_ptr()
        .addr();
    let alias = tensor.cast::<Dyn, Dyn>().unwrap();
    drop(tensor);
    std::thread::spawn(move || drop(alias)).join().unwrap();
    let reused: Tensor = Tensor::new_in([1], &[9.0_f64], &pool)
        .unwrap()
        .cast::<Dyn, Dyn>()
        .unwrap();
    let guard = reused.map().unwrap();
    let data = guard.host::<f64>().unwrap().data();
    assert_eq!(data, &[9.0]);
    assert_eq!(data.as_ptr().addr(), addr);
}

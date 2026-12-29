use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use tenferro_core::{
    layout::Layout,
    storage::HostPool,
    tensor::{Dyn, Tensor},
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

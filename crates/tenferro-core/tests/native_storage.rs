use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    thread::JoinHandle,
};

use tenferro_core::{
    engine::{Device, Engine},
    layout::Layout,
    op::{run_into, Call, Dims, Error, Meta, Metas, Op, Shapes, NO_INPUTS},
    storage::{ExternalPayload, HostPool, PoolStats, ReadOnlyHost},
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
        outputs.push(Meta::new(DType::F64, Dims::new(&[2])));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (_, _, targets) = call.open(self)?;
        targets[0].acquire_mut::<f64>()?.copy_from(&[9.0, 8.0])
    }
}

#[test]
fn s2_unique_owner_writes() {
    let pool = HostPool::new(4096);
    let mut engine = Engine::new(Host);
    let mut dest: Tensor = Tensor::new_in([2], &[1.0_f64, 2.0], &pool)
        .unwrap()
        .into_dyn();
    run_into(
        &Fill,
        &mut engine,
        NO_INPUTS,
        std::slice::from_mut(&mut dest),
    )
    .unwrap();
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
        .into_dyn();
    let alias = shared.cast::<Dyn, Dyn>().unwrap();
    let mut shared = shared;
    assert!(matches!(
        run_into(
            &Fill,
            &mut engine,
            NO_INPUTS,
            std::slice::from_mut(&mut shared)
        ),
        Err(Error::Tensor(TensorError::SharedStorage))
    ));
    assert_eq!(
        shared.map().unwrap().host::<f64>().unwrap().data(),
        &[1.0, 2.0]
    );
    drop(alias);
    run_into(
        &Fill,
        &mut engine,
        NO_INPUTS,
        std::slice::from_mut(&mut shared),
    )
    .unwrap();
    assert_eq!(
        shared.map().unwrap().host::<f64>().unwrap().data(),
        &[9.0, 8.0]
    );
}

/// Reads `alias` on another thread and drops it there, then raises a flag. The
/// flag is relaxed and the caller joins only after its own write, so nothing
/// but the reference count orders the read before that write. Miri reports a
/// data race if the check of the count does not.
fn read_and_drop_elsewhere(alias: Tensor) -> (Arc<AtomicBool>, JoinHandle<f64>) {
    let dropped = Arc::new(AtomicBool::new(false));
    let signal = dropped.clone();
    let reader = std::thread::spawn(move || {
        let read = alias.map().unwrap().host::<f64>().unwrap().data()[0];
        drop(alias);
        signal.store(true, Ordering::Relaxed);
        read
    });
    (dropped, reader)
}

const RACES: usize = if cfg!(miri) { 20 } else { 1000 };

#[test]
fn s2_last_reference_dropped_on_another_thread() {
    let pool = HostPool::new(1 << 20);
    let mut engine = Engine::new(Host);
    for round in 0..RACES {
        let mut dest: Tensor = Tensor::new_in([2], &[7.0_f64; 2], &pool)
            .unwrap()
            .into_dyn();
        let (dropped, reader) = read_and_drop_elsewhere(dest.cast::<Dyn, Dyn>().unwrap());
        // Every other round asks while the alias is being used and dropped.
        while round % 2 == 0 && !dropped.load(Ordering::Relaxed) {
            std::thread::yield_now();
        }
        loop {
            let dest = std::slice::from_mut(&mut dest);
            match run_into(&Fill, &mut engine, NO_INPUTS, dest) {
                Ok(()) => break,
                Err(Error::Tensor(TensorError::SharedStorage)) => std::thread::yield_now(),
                Err(error) => panic!("{error}"),
            }
        }
        assert_eq!(reader.join().unwrap(), 7.0);
        let guard = dest.map().unwrap();
        assert_eq!(guard.host::<f64>().unwrap().data(), &[9.0, 8.0]);
    }
}

#[test]
fn s2_a_recycled_block_follows_the_last_use_on_another_thread() {
    for (round, limit) in (0..RACES).zip([4096, 1 << 20].into_iter().cycle()) {
        // The small pool keeps the block in its list, the large one in its slot.
        let pool = HostPool::new(limit);
        let mine: Tensor = Tensor::new_in([1], &[7.0_f64], &pool).unwrap().into_dyn();
        let (dropped, reader) = read_and_drop_elsewhere(mine.cast::<Dyn, Dyn>().unwrap());
        while round % 4 < 2 && !dropped.load(Ordering::Relaxed) {
            std::thread::yield_now();
        }
        // Whichever handle is last returns the block, or both see the other one
        // and it is freed.
        drop(mine);
        let next: Tensor = Tensor::new_in([1], &[9.0_f64], &pool).unwrap().into_dyn();
        assert_eq!(reader.join().unwrap(), 7.0);
        assert_eq!(next.map().unwrap().host::<f64>().unwrap().data(), &[9.0]);
        assert!(pool.stats().allocations <= 2);
    }
}

#[test]
fn a_block_dropped_on_another_thread_is_reused() {
    let pool = HostPool::new(4096);
    let address = |tensor: &Tensor| {
        let guard = tensor.map().unwrap();
        guard.host::<f64>().unwrap().data().as_ptr().addr()
    };
    let tensor: Tensor = Tensor::new_in([1], &[7.0_f64], &pool).unwrap().into_dyn();
    let first = address(&tensor);
    let alias = tensor.cast::<Dyn, Dyn>().unwrap();
    drop(tensor);
    std::thread::spawn(move || drop(alias)).join().unwrap();
    let reused: Tensor = Tensor::new_in([1], &[9.0_f64], &pool).unwrap().into_dyn();
    assert_eq!(reused.map().unwrap().host::<f64>().unwrap().data(), &[9.0]);
    assert_eq!(address(&reused), first);
}

#[test]
fn the_pool_keeps_recent_blocks_within_its_limit() {
    let pool = HostPool::new(1000);
    let make = |len: usize| Tensor::new_in([len], &vec![1.0_f64; len], &pool).unwrap();
    // 400, 480 and 320 bytes do not fit together: the oldest one goes.
    let blocks = [50, 60, 40].map(make);
    drop(blocks);
    let stats = pool.stats();
    assert_eq!((stats.idle_blocks, stats.idle_bytes), (2, 800));
    // A block serves a request of at least half its size.
    drop((make(30), make(35)));
    assert_eq!(pool.stats().allocations, 3);
    drop(make(5));
    assert_eq!(pool.stats().allocations, 4);
    // A block above the limit is never kept.
    drop(make(200));
    assert_eq!(pool.stats().idle_bytes, 840);
    pool.clear();
    assert_eq!(pool.stats().idle_blocks, 0);
}

#[test]
fn small_blocks_of_a_large_pool_are_reused_across_threads_and_engines() {
    let pool = HostPool::new(1 << 20);
    let make = |value: i32| Tensor::new_in([4], &[value; 4], &pool).unwrap();
    std::thread::scope(|scope| {
        for value in 0..2 {
            scope.spawn(move || {
                for _ in 0..50 {
                    let (a, b) = (make(value), make(value + 10));
                    assert_eq!(a.map().unwrap()[[3]], value);
                    assert_eq!(b.map().unwrap()[[0]], value + 10);
                }
            });
        }
    });
    let stats = pool.stats();
    // At most four tensors were alive at the same time.
    assert!(stats.allocations <= 4 && stats.idle_blocks as u64 == stats.allocations);
    // A tensor outlives the pool, whose idle blocks are freed at once.
    let kept = make(7);
    drop(pool);
    std::thread::spawn(move || assert_eq!(kept.map().unwrap()[[1]], 7))
        .join()
        .unwrap();
}

#[test]
fn counting_the_pool_leaves_its_blocks_available() {
    let pool = HostPool::new(1 << 20);
    let make = || Tensor::new_in([4], &[1.0_f64; 4], &pool).unwrap();
    drop(make());
    let counting = AtomicBool::new(true);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while counting.load(Ordering::Relaxed) {
                let stats = pool.stats();
                assert!(stats.idle_blocks <= 1 && stats.idle_bytes == 32 * stats.idle_blocks);
                assert!(format!("{pool:?}").contains("allocations: 1"));
            }
        });
        // One tensor at a time always finds the one block.
        for _ in 0..if cfg!(miri) { 50 } else { 20_000 } {
            drop(make());
        }
        counting.store(false, Ordering::Relaxed);
    });
    let expected = PoolStats {
        idle_blocks: 1,
        idle_bytes: 32,
        allocations: 1,
    };
    assert_eq!((pool.stats(), pool.stats()), (expected, expected));
}

/// Elements of a payload of `bytes`, fewer under Miri in the same proportion.
fn doubles(bytes: usize) -> Vec<f64> {
    let len = bytes / size_of::<f64>() / if cfg!(miri) { 64 } else { 1 };
    (0..len).map(|i| i as f64).collect()
}

/// The pattern of #3516: large products alternate with small results that the
/// caller keeps.
#[test]
fn a_large_block_stays_in_the_pool_when_small_results_are_kept() {
    let (large, small) = (doubles(1 << 20), doubles(32 << 10));
    let (large_bytes, small_bytes) = (size_of_val(&large[..]), size_of_val(&small[..]));
    let pool = HostPool::new(64 << 20);
    let make = |values: &[f64]| Tensor::new_in([values.len()], values, &pool).unwrap();
    let address = |x: &Tensor| x.map().unwrap().host::<f64>().unwrap().data().as_ptr();

    let first = make(&large);
    let block = address(&first);
    drop(first);
    let mut kept = Vec::new();
    for round in 1..=3 {
        // The only idle block is the large one, and it is not handed out.
        kept.push(make(&small));
        let expected = PoolStats {
            idle_blocks: 1,
            idle_bytes: large_bytes,
            allocations: 1 + round,
        };
        assert_eq!(pool.stats(), expected);
        // It serves the next large request.
        let next = make(&large);
        assert_eq!(address(&next), block);
        assert_eq!(pool.stats().allocations, 1 + round);
    }
    for result in kept {
        assert_eq!(result.map().unwrap().host().unwrap().data(), small);
    }
    // The small blocks have come back too.
    let stats = pool.stats();
    assert_eq!(stats.idle_blocks, 4);
    assert_eq!(stats.idle_bytes, large_bytes + 3 * small_bytes);
}

/// The same pattern when the consumer needs each result as a `Vec`.
#[test]
fn an_owned_vec_has_its_exact_size_and_leaves_the_block_in_the_pool() {
    let (large, small) = (doubles(1 << 20), doubles(32 << 10));
    let pool = HostPool::new(64 << 20);
    let make = |values: &[f64]| Tensor::new_in([values.len()], values, &pool).unwrap();
    drop(make(&large));
    let mut kept = Vec::new();
    for _ in 0..3 {
        let values = make(&small).into_vec().unwrap();
        assert_eq!(
            (values.len(), values.capacity()),
            (small.len(), small.len())
        );
        kept.push(values);
        // Both blocks are idle, so neither left with the result.
        let expected = PoolStats {
            idle_blocks: 2,
            idle_bytes: size_of_val(&large[..]) + size_of_val(&small[..]),
            allocations: 2,
        };
        assert_eq!(pool.stats(), expected);
    }
    // A block that is larger than the request gives no spare capacity away.
    let most = &small[..small.len() * 3 / 4];
    let values = make(most).into_dyn().into_vec::<f64>().unwrap();
    assert_eq!((values.len(), values.capacity()), (most.len(), most.len()));
    assert_eq!(values, most);
    assert_eq!(pool.stats().allocations, 2);
    assert!(kept.iter().all(|values| *values == small));
}

#[test]
fn an_owned_vec_has_the_logical_elements_in_column_major_order() {
    let pool = HostPool::new(4096);
    let a = Tensor::new_in([2, 3], &[0, 1, 2, 3, 4, 5], &pool).unwrap();
    assert_eq!(a.t().into_vec().unwrap(), [0, 2, 4, 1, 3, 5]);
    let column = a.slice(1, 1..2, 1).unwrap().into_vec().unwrap();
    assert_eq!((column.as_slice(), column.capacity()), (&[2, 3][..], 2));
    let back = a.slice(1, 1..3, -1).unwrap().into_dyn();
    assert_eq!(back.into_vec::<i32>().unwrap(), [4, 5, 2, 3]);
    let column = a.slice(1, 0..1, 1).unwrap().reshape([2]).unwrap();
    let repeated = column.broadcast_in_dim([2, 2], &[0]).unwrap();
    drop(column);
    assert_eq!(repeated.into_vec().unwrap(), [0, 1, 0, 1]);
    let none = a.slice(1, 2..2, 1).unwrap().into_vec().unwrap();
    assert_eq!((none.len(), none.capacity()), (0, 0));
    // The last handle returns the block.
    assert_eq!(pool.stats().idle_blocks, 0);
    assert_eq!(a.into_vec().unwrap(), [0, 1, 2, 3, 4, 5]);
    assert_eq!(pool.stats().idle_blocks, 1);
}

#[test]
fn a_refused_owned_vec_still_returns_the_block() {
    let pool = HostPool::new(4096);
    let a = Tensor::new_in([1], &[1.0_f64], &pool).unwrap().into_dyn();
    assert!(matches!(a.into_vec::<f32>(), Err(TensorError::DType)));
    assert_eq!(pool.stats().idle_blocks, 1);
    let external = Tensor::from_external([1], ExternalPayload::new(1_u8)).unwrap();
    assert!(matches!(
        external.into_vec::<f64>(),
        Err(TensorError::NotHost)
    ));
    let mut value = Box::new(1_i32);
    let pointer = std::ptr::NonNull::from(&mut *value);
    // SAFETY: the box owns the element until release; the constructor is told
    // that its value is not known to be valid, so nothing reads it.
    let unknown = unsafe { ReadOnlyHost::new(pointer, 1, false, move || drop(value)) };
    let unknown = Tensor::from_read_only_host(Layout::compact(&[1]).unwrap(), unknown).unwrap();
    assert!(matches!(
        unknown.into_vec(),
        Err(TensorError::Uninitialised)
    ));
}

/// Two sizes that exceed the limit together evict each other; a larger limit
/// keeps both. The guide on parallelism and caching describes this.
#[test]
fn two_sizes_are_reused_only_if_the_limit_holds_both() {
    for (limit, allocations) in [(1600, 6), (2000, 2)] {
        let pool = HostPool::new(limit);
        for _ in 0..3 {
            for len in [75, 175] {
                drop(Tensor::new_in([len], &vec![1.0_f64; len], &pool).unwrap());
            }
        }
        assert_eq!(pool.stats().allocations, allocations, "{limit}");
    }
}

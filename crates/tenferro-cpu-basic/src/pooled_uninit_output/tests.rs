use super::{checked_compact_strides, first_touch_count, PooledUninitOutput};
use crate::buffer_pool::{BufferPool, PoolScalar, FIRST_TOUCH_MIN_DEPTH};

fn recycled(pool: &mut BufferPool) -> tenferro_tensor::TypedTensor<f64> {
    let mut output = PooledUninitOutput::<f64>::new(pool, vec![4]).unwrap();
    for (i, value) in output.as_uninit_slice_mut().iter_mut().enumerate() {
        value.write(i as f64);
    }
    // SAFETY: every logical element was written above.
    unsafe { output.assume_init_recycled() }.unwrap()
}

#[test]
fn recycled_output_returns_only_after_final_group_owner_drops() {
    let mut pool = BufferPool::new();
    let tensor = recycled(&mut pool);
    let pointer = tensor.as_slice().unwrap().as_ptr();
    let (group, slots) =
        tenferro_tensor::Tensor::pack_into_group(vec![tenferro_tensor::Tensor::from_typed::<f64>(
            tensor,
        )])
        .unwrap();
    assert!(pool.is_empty());
    {
        let reads = tenferro_tensor::TensorRead::from_group_slots(&group, &slots).unwrap();
        assert_eq!(reads[0].shape(), &[4]);
        assert!(pool.is_empty());
    }
    drop(group);
    assert_eq!(pool.len(), 1);
    let tensor = recycled(&mut pool);
    assert_eq!(tensor.as_slice().unwrap().as_ptr(), pointer);
    drop(tensor);
    assert_eq!(pool.len(), 1);
}

#[test]
fn recycled_drop_during_another_checkout_does_not_reenter_the_execution_lock() {
    let mut pool = BufferPool::new();
    let tensor = recycled(&mut pool);
    let output = PooledUninitOutput::<f64>::new(&pool, vec![4]).unwrap();
    drop(tensor);
    drop(output);
    // The recycled tensor and the abandoned checkout both return their storage, and neither
    // return needs the pool's execution lock while the other is held.
    assert_eq!(pool.len(), 2);
}

#[test]
fn output_and_scratch_checkouts_coexist_without_borrowing_the_pool() {
    let mut pool = BufferPool::new();
    let mut output = PooledUninitOutput::<f64>::new(&pool, vec![2]).unwrap();
    let mut scratch = PooledUninitOutput::<f64>::new(&pool, vec![2]).unwrap();
    output.as_uninit_slice_mut()[0].write(2.0);
    output.as_uninit_slice_mut()[1].write(3.0);
    scratch.as_uninit_slice_mut()[0].write(5.0);
    scratch.as_uninit_slice_mut()[1].write(7.0);
    // An active lease must not prevent using the pool for other resources.
    let zeroed = pool.acquire_zeroed::<f64>(1);
    assert_eq!(zeroed, vec![0.0]);
    // SAFETY: both elements of each lease were initialized above.
    let result = unsafe { output.assume_init_recycled() }.unwrap();
    let temporary = unsafe { scratch.assume_init_recycled() }.unwrap();
    assert_eq!(result.as_slice().unwrap(), &[2.0, 3.0]);
    assert_eq!(temporary.as_slice().unwrap(), &[5.0, 7.0]);
    drop(result);
    drop(temporary);
    assert_eq!(pool.len(), 2);
}

#[test]
fn ranked_recycled_handoff_returns_once_and_rank_error_cancels_checkout() {
    use tenferro_tensor::Rank;

    let pool = BufferPool::new();
    let mut wrong = PooledUninitOutput::<f64>::new(&pool, vec![2]).unwrap();
    wrong.as_uninit_slice_mut()[0].write(1.0);
    wrong.as_uninit_slice_mut()[1].write(2.0);
    // SAFETY: both elements have been initialized, although the selected rank is wrong.
    assert!(unsafe { wrong.assume_init_as_recycled::<Rank<2>>() }.is_err());
    // A handoff that fails on its rank leaves the storage the pool's, so it comes straight back.
    assert_eq!(pool.len(), 1);

    let mut output = PooledUninitOutput::<f64>::new(&pool, vec![2]).unwrap();
    output.as_uninit_slice_mut()[0].write(3.0);
    output.as_uninit_slice_mut()[1].write(4.0);
    // SAFETY: both elements have been initialized.
    let owner = unsafe { output.assume_init_as_recycled::<Rank<1>>() }.unwrap();
    assert_eq!(owner.as_slice().unwrap(), &[3.0, 4.0]);
    assert!(pool.is_empty());
    drop(owner);
    assert_eq!(pool.len(), 1);
}

#[test]
fn recycled_output_extraction_disarms_return_and_pool_may_drop_first() {
    let mut pool = BufferPool::new();
    let tensor = recycled(&mut pool);
    let pointer = tensor.as_slice().unwrap().as_ptr();
    let data = tensor.into_host_vec().unwrap();
    assert_eq!(data.as_ptr(), pointer);
    assert!(pool.is_empty());
    drop(data);
    assert!(pool.is_empty());
    let tensor = recycled(&mut pool);
    drop(pool);
    assert_eq!(tensor.as_slice().unwrap(), &[0., 1., 2., 3.]);
    drop(tensor);
}

#[test]
fn partial_output_returns_to_the_pool_on_error_and_unwind() {
    let mut pool = BufferPool::new();
    for unwind in [false, true] {
        drop(recycled(&mut pool));
        assert_eq!(pool.len(), 1);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut output = PooledUninitOutput::<f64>::new(&pool, vec![4]).unwrap();
            output.as_uninit_slice_mut()[0].write(f64::NAN);
            if unwind {
                panic!("kernel stopped after a partial write");
            }
            Err::<(), _>("kernel returned an error after a partial write")
        }));
        if unwind {
            assert!(outcome.is_err());
        } else {
            assert!(outcome.unwrap().is_err());
        }
        // An aborted destination never became a tensor, so its storage is still the pool's and
        // goes back for the next call rather than to the allocator.
        assert_eq!(
            pool.len(),
            1,
            "an aborted checkout returns its buffer to the pool"
        );
        assert_eq!(
            pool.retained_capacity_bytes(),
            4 * std::mem::size_of::<f64>()
        );
        let tensor = recycled(&mut pool);
        assert_eq!(tensor.as_slice().unwrap(), &[0., 1., 2., 3.]);
        drop(tensor);
        pool.clear();
    }
}

#[test]
fn recycled_output_respects_current_limit_and_clear() {
    let mut pool = BufferPool::new();
    let tensor = recycled(&mut pool);
    pool.set_max_retained_capacity_bytes(0);
    drop(tensor);
    assert!(pool.is_empty());
    pool.set_max_retained_capacity_bytes(1024);
    drop(recycled(&mut pool));
    assert_eq!(pool.len(), 1);
    pool.clear();
    assert!(pool.is_empty());
    assert_eq!(pool.retained_capacity_bytes(), 0);
}

#[test]
fn compact_stride_validation_reports_dimension_and_product_overflow() {
    let dimension_error = checked_compact_strides(&[isize::MAX as usize + 1]).unwrap_err();
    assert!(dimension_error
        .to_string()
        .contains("dimension exceeds isize"));

    let stride_error = checked_compact_strides(&[isize::MAX as usize, 2]).unwrap_err();
    assert!(stride_error.to_string().contains("compact stride overflow"));
}

#[test]
fn pooled_uninit_output_public_contract_covers_zero_length_handoff() {
    let pool = BufferPool::new();
    let mut output = PooledUninitOutput::<i32>::new(&pool, vec![0]).unwrap();
    assert!(output.as_uninit_slice_mut().is_empty());
    let bytes = output.as_uninit_bytes_mut();
    assert!(bytes.is_empty());
    assert_eq!(bytes.as_ptr().align_offset(std::mem::align_of::<i32>()), 0);
    assert_eq!(output.as_uninit_view_mut().unwrap().dims(), &[0]);

    let tensor = unsafe { output.assume_init_recycled() }.unwrap();
    assert_eq!(tensor.shape(), &[0]);
    assert!(pool.is_empty());
}

#[test]
fn output_above_the_retention_limit_is_fresh_and_never_retained() {
    let pool = BufferPool::with_max_retained_capacity_bytes(8);
    let mut output = PooledUninitOutput::<f64>::new(&pool, vec![4]).unwrap();
    assert!(output.is_fresh());
    for (index, slot) in output.as_uninit_slice_mut().iter_mut().enumerate() {
        slot.write(index as f64);
    }

    // SAFETY: the loop above wrote all four elements.
    let tensor = unsafe { output.assume_init_recycled() }.unwrap();

    assert_eq!(tensor.host_data().unwrap(), &[0.0, 1.0, 2.0, 3.0]);
    drop(tensor);
    assert!(pool.is_empty());
}

#[test]
fn touch_fresh_pages_gates_fresh_size_depth_and_parallel_budget() {
    let elements = (1024 * 1024) / std::mem::size_of::<f64>();
    let worker_pool = threadteam::Pool::builder()
        .threads(2)
        .build()
        .expect("test pool");
    let mut parallel = threadteam::Exec::new(&worker_pool, 2).unwrap();
    let mut serial = threadteam::Exec::serial();

    // A fresh large output with depth > 64 and a parallel exec touches once.
    let mut pool = BufferPool::new();
    let mut output = PooledUninitOutput::<f64>::new(&pool, vec![elements]).unwrap();
    assert!(output.is_fresh());
    let before = first_touch_count();
    output.touch_fresh_pages(&mut parallel, FIRST_TOUCH_MIN_DEPTH + 1);
    assert_eq!(first_touch_count(), before + 1);

    // The same fresh output is skipped when the reduction depth is at the limit.
    let before = first_touch_count();
    output.touch_fresh_pages(&mut parallel, FIRST_TOUCH_MIN_DEPTH);
    assert_eq!(first_touch_count(), before);

    // A serial exec (budget 1) skips the parallel pass.
    let mut serial_output = PooledUninitOutput::<f64>::new(&pool, vec![elements]).unwrap();
    assert!(serial_output.is_fresh());
    let before = first_touch_count();
    serial_output.touch_fresh_pages(&mut serial, FIRST_TOUCH_MIN_DEPTH + 1);
    assert_eq!(first_touch_count(), before);
    drop(serial_output);
    drop(output);

    // A block checked out from the pool is not fresh and is not touched.
    <f64 as PoolScalar>::pool_release(&mut pool, vec![0.0; elements]);
    let mut reused = PooledUninitOutput::<f64>::new(&pool, vec![elements]).unwrap();
    assert!(!reused.is_fresh());
    let before = first_touch_count();
    reused.touch_fresh_pages(&mut parallel, FIRST_TOUCH_MIN_DEPTH + 1);
    assert_eq!(first_touch_count(), before);
    drop(reused);

    // A fresh output below the byte threshold is not touched.
    let small_pool = BufferPool::new();
    let mut small = PooledUninitOutput::<f64>::new(&small_pool, vec![16]).unwrap();
    assert!(small.is_fresh());
    let before = first_touch_count();
    small.touch_fresh_pages(&mut parallel, FIRST_TOUCH_MIN_DEPTH + 1);
    assert_eq!(first_touch_count(), before);

    // A zero-length fresh output is not touched.
    let empty_pool = BufferPool::new();
    let mut empty = PooledUninitOutput::<f64>::new(&empty_pool, vec![0]).unwrap();
    let before = first_touch_count();
    empty.touch_fresh_pages(&mut parallel, FIRST_TOUCH_MIN_DEPTH + 1);
    assert_eq!(first_touch_count(), before);

    // The over-cap Fresh variant is fresh and takes the touch pass.
    let capped = BufferPool::with_max_retained_capacity_bytes(8);
    let mut over = PooledUninitOutput::<f64>::new(&capped, vec![elements]).unwrap();
    assert!(over.is_fresh());
    let before = first_touch_count();
    over.touch_fresh_pages(&mut parallel, FIRST_TOUCH_MIN_DEPTH + 1);
    assert_eq!(first_touch_count(), before + 1);
}

#[test]
fn concurrent_checkouts_never_report_a_fresh_buffer_as_reused() {
    const REUSED: usize = 8;
    const THREADS: usize = 16;

    let mut pool = BufferPool::new();
    for _ in 0..REUSED {
        <f64 as PoolScalar>::pool_release(&mut pool, vec![0.0; 4]);
    }
    let start = std::sync::Barrier::new(THREADS);
    let acquired = std::sync::Barrier::new(THREADS);
    let fresh = std::thread::scope(|scope| {
        let pool = &pool;
        let start = &start;
        let acquired = &acquired;
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                scope.spawn(move || {
                    start.wait();
                    let output = PooledUninitOutput::<f64>::new(pool, vec![4]).unwrap();
                    let is_fresh = output.is_fresh();
                    acquired.wait();
                    drop(output);
                    is_fresh
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .filter(|is_fresh| *is_fresh)
            .count()
    });
    // A concurrent miss can conservatively mark a reused checkout fresh, but a
    // fresh checkout must never be reported as reused.
    assert!(fresh >= THREADS - REUSED, "fresh checkouts: {fresh}");
    assert!(fresh <= THREADS, "fresh checkouts: {fresh}");
}

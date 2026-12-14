use std::mem::size_of;

use super::{
    bucket_index, parse_default_max_retained_capacity_bytes, BufferPool, PoolScalar,
    DEFAULT_MAX_RETAINED_CAPACITY_BYTES, NUM_BUCKETS,
};
use crate::PooledUninitOutput;

#[test]
fn default_retention_limit_parser_covers_missing_invalid_zero_and_valid_values() {
    assert_eq!(
        parse_default_max_retained_capacity_bytes(None),
        DEFAULT_MAX_RETAINED_CAPACITY_BYTES
    );
    assert_eq!(
        parse_default_max_retained_capacity_bytes(Some("invalid".into())),
        DEFAULT_MAX_RETAINED_CAPACITY_BYTES
    );
    assert_eq!(
        parse_default_max_retained_capacity_bytes(Some("0".into())),
        0
    );
    assert_eq!(
        parse_default_max_retained_capacity_bytes(Some("4096".into())),
        4096
    );
}

#[cfg(unix)]
#[test]
fn default_retention_limit_parser_rejects_non_unicode_values() {
    use std::os::unix::ffi::OsStringExt;

    assert_eq!(
        parse_default_max_retained_capacity_bytes(Some(std::ffi::OsString::from_vec(vec![0xff]))),
        DEFAULT_MAX_RETAINED_CAPACITY_BYTES
    );
}

#[test]
fn acquire_release_reuse() {
    let mut pool = BufferPool::new();

    let buf = pool.acquire_with_capacity::<f64>(64);
    let ptr = buf.as_ptr();
    let cap = buf.capacity();
    <f64 as PoolScalar>::pool_release(&mut pool, buf);

    let reused = pool.acquire_with_capacity::<f64>(64);
    assert_eq!(reused.as_ptr(), ptr);
    assert_eq!(reused.capacity(), cap);
    assert!(pool.is_empty());
}

#[test]
fn best_fit() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(100));
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(200));
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(300));

    let reused = pool.acquire_with_capacity::<f64>(150);
    assert_eq!(reused.capacity(), 200);
    assert_eq!(pool.len(), 2);
}

#[test]
fn type_separation() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(16));
    assert_eq!(pool.len(), 1);

    let f32_buf = pool.acquire_with_capacity::<f32>(16);
    assert_eq!(f32_buf.capacity(), 16);
    assert_eq!(pool.len(), 1);

    let f64_buf = pool.acquire_with_capacity::<f64>(16);
    assert_eq!(f64_buf.capacity(), 16);
    assert!(pool.is_empty());
}

#[test]
fn fresh_alloc_fallback() {
    let mut pool = BufferPool::new();
    let buf = pool.acquire_zeroed::<f64>(32);
    assert_eq!(buf.len(), 32);
    assert!(buf.capacity() >= 32);
    assert!(pool.is_empty());
}

#[test]
fn zeroed_acquire_initializes_fresh_and_reused_buffers() {
    let mut pool = BufferPool::new();

    let fresh = <f64 as PoolScalar>::pool_acquire_zeroed(&mut pool, 4);
    assert_eq!(fresh, vec![0.0; 4]);

    <f64 as PoolScalar>::pool_release(&mut pool, vec![7.0, 8.0, 9.0, 10.0]);
    let reused = <f64 as PoolScalar>::pool_acquire_zeroed(&mut pool, 4);
    assert_eq!(reused, vec![0.0; 4]);
}

#[test]
fn empty_checkout_does_not_expose_initialized_reused_values() {
    let mut pool = BufferPool::new();

    <f64 as PoolScalar>::pool_release(&mut pool, vec![7.0, 8.0, 9.0, 10.0]);
    let reused = pool.acquire_with_capacity::<f64>(4);

    assert_eq!(reused.len(), 0);
    assert!(reused.capacity() >= 4);
}

#[test]
fn zero_len_not_pooled() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::new());
    assert!(pool.is_empty());
}

#[test]
fn acquire_with_capacity_reuses_buffer_as_empty_vec() {
    let mut pool = BufferPool::new();

    let buf = vec![1.0_f64; 8];
    let ptr = buf.as_ptr();
    let cap = buf.capacity();
    <f64 as PoolScalar>::pool_release(&mut pool, buf);

    let reused = pool.acquire_with_capacity::<f64>(8);
    assert_eq!(reused.as_ptr(), ptr);
    assert_eq!(reused.len(), 0);
    assert_eq!(reused.capacity(), cap);
    assert!(pool.is_empty());
}

#[test]
fn acquire_updates_retained_capacity_stats() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(8));
    assert_eq!(pool.retained_capacity_bytes(), 8 * size_of::<f64>());

    let _reused = pool.acquire_with_capacity::<f64>(4);

    assert_eq!(pool.retained_capacity_bytes(), 0);
    assert!(pool.is_empty());
}

#[test]
fn one_element_buffers_are_not_retained() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, vec![1.0]);
    <num_complex::Complex64 as PoolScalar>::pool_release(
        &mut pool,
        vec![num_complex::Complex64::new(0.0, 0.0)],
    );

    assert!(pool.is_empty());
    assert_eq!(pool.retained_capacity_bytes(), 0);

    // The next larger capacity still reuses, so the rule is the scalar
    // scratch size rather than "drop everything".
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(2));
    assert_eq!(pool.stats().buffers, 1);
    assert_eq!(pool.retained_capacity_bytes(), 2 * size_of::<f64>());
}

#[test]
fn repeated_scalar_releases_do_not_grow_the_pool() {
    // Regression shape of tensor4all/tenferro-rs#2759: a prepared program
    // uploads one inline scalar constant per run, and that upload used to
    // stay in a capacity-1 bin no checkout ever asked for.
    let mut pool = BufferPool::new();
    for _ in 0..1000 {
        <f64 as PoolScalar>::pool_release(&mut pool, vec![0.5]);
    }

    assert_eq!(pool.stats().buffers, 0);
    assert_eq!(pool.retained_capacity_bytes(), 0);
}

#[test]
fn stats_counts_typed_capacity_bytes() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(3));
    <f32 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(5));
    <num_complex::Complex64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(7));

    let stats = pool.stats();
    assert_eq!(stats.buffers, 3);
    assert_eq!(
        stats.capacity_bytes,
        3 * size_of::<f64>() + 5 * size_of::<f32>() + 7 * size_of::<num_complex::Complex64>()
    );
    assert_eq!(pool.retained_capacity_bytes(), stats.capacity_bytes);
}

#[test]
fn clear_drops_retained_buffers() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(11));
    <f32 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(13));

    assert!(!pool.is_empty());
    assert!(pool.retained_capacity_bytes() > 0);

    pool.clear();

    assert!(pool.is_empty());
    assert_eq!(pool.stats(), Default::default());
}

#[test]
fn retention_limit_evicts_smallest_obsolete_buffers() {
    let mut pool = BufferPool::with_max_retained_capacity_bytes(200);
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(10));
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(20));

    assert_eq!(pool.stats().buffers, 1);
    assert_eq!(pool.retained_capacity_bytes(), 20 * size_of::<f64>());

    let reused = pool.acquire_with_capacity::<f64>(10);
    assert_eq!(reused.capacity(), 20);
    assert!(pool.is_empty());
}

#[test]
fn zero_retention_limit_drops_released_buffers() {
    let mut pool = BufferPool::with_max_retained_capacity_bytes(0);
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(10));

    assert!(pool.is_empty());
    assert_eq!(pool.retained_capacity_bytes(), 0);
    assert_eq!(pool.empty_bin_count(), 0);
}

#[test]
fn retention_limit_documents_zero_byte_eviction_progress() {
    let source = include_str!("../buffer_pool.rs");
    assert!(
        source.contains("evicted_bytes == 0"),
        "retention-limit eviction must explicitly handle zero-byte retained entries"
    );
}

#[test]
fn pooled_uninit_guard_returns_partial_reused_storage() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(8));
    let before = pool.stats();

    let mut output = PooledUninitOutput::<f64>::new(&pool, vec![3]).unwrap();
    assert!(output.token_is_reused_with_capacity(8));
    output.as_uninit_slice_mut()[0].write(1.0);
    drop(output);

    // An abandoned destination never became a tensor, so the pool gets its storage back whole
    // instead of watching it go to the allocator.
    assert_eq!(pool.stats(), before);
}

#[test]
fn pooled_uninit_guard_fresh_handoff_and_panic_return_are_exact() {
    let pool = BufferPool::new();
    {
        let mut output = PooledUninitOutput::<f64>::new(&pool, vec![2]).unwrap();
        assert!(output.token_is_fresh());
        output.as_uninit_slice_mut().iter_mut().for_each(|v| {
            v.write(3.0);
        });
        let tensor = unsafe { output.assume_init_recycled() }.unwrap();
        assert_eq!(tensor.as_slice().unwrap(), &[3.0, 3.0]);
        // A finished output's storage is still the pool's while the tensor that owns it lives.
        assert_eq!(pool.stats(), Default::default());
    }
    assert_eq!(pool.stats().buffers, 1);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut output = PooledUninitOutput::<f64>::new(&pool, vec![4]).unwrap();
        output.as_uninit_slice_mut()[0].write(1.0);
        panic!("partial kernel panic");
    }));
    assert!(result.is_err());
    // The aborted checkout hands its own storage back as well.
    assert_eq!(pool.stats().buffers, 2);
    assert_eq!(pool.stats().capacity_bytes, (2 + 4) * size_of::<f64>());
}

#[test]
fn pooled_uninit_guard_bool_invalid_byte_error_returns_without_typed_read() {
    let mut pool = BufferPool::new();
    <bool as PoolScalar>::pool_release(&mut pool, vec![false; 8]);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut output = PooledUninitOutput::<bool>::new(&pool, vec![3]).unwrap();
        output.as_uninit_bytes_mut()[0].write(2);
        panic!("invalid bool partial panic");
    }));
    assert!(result.is_err());
    // The storage is only ever handed back out as uninitialized bytes or zero-filled, so an
    // invalid `bool` that was never read does not poison it.
    assert_eq!(pool.retained_capacity_bytes(), 8 * size_of::<bool>());
    assert_eq!(
        super::lock_pool(&pool.state)
            .bool_pool
            .get(&8)
            .map(Vec::len),
        Some(1)
    );
}

#[test]
fn pooled_uninit_guard_reused_success_handoff_returns_on_drop() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, vec![0.0; 8]);
    let mut output = PooledUninitOutput::<f64>::new(&pool, vec![3]).unwrap();
    assert!(output.token_is_reused_with_capacity(8));
    output
        .as_uninit_slice_mut()
        .iter_mut()
        .enumerate()
        .for_each(|(i, value)| {
            value.write(i as f64 + 1.0);
        });
    let tensor = unsafe { output.assume_init_recycled() }.unwrap();
    assert_eq!(tensor.as_slice().unwrap(), &[1.0, 2.0, 3.0]);
    // While the tensor owns the buffer the pool holds neither its bytes nor a checkout claim.
    assert_eq!(pool.retained_capacity_bytes(), 0);
    drop(tensor);
    assert_eq!(pool.retained_capacity_bytes(), 8 * size_of::<f64>());
    assert_eq!(
        super::lock_pool(&pool.state).f64_pool.get(&8).map(Vec::len),
        Some(1)
    );
}

#[test]
fn pooled_uninit_guard_reused_error_returns_exact_capacity() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, vec![0.0; 8]);
    let output = PooledUninitOutput::<f64>::new(&pool, vec![3]).unwrap();
    let error =
        unsafe { output.assume_init_as_recycled::<tenferro_tensor::Rank<2>>() }.unwrap_err();
    assert!(error.to_string().contains("pooled_uninit_output"));
    // The handoff failed before a tensor could own the buffer, so it is the pool's again.
    assert_eq!(pool.retained_capacity_bytes(), 8 * size_of::<f64>());
}

#[test]
fn pooled_uninit_guard_reused_partial_panic_returns_exact_capacity() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, vec![0.0; 8]);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut output = PooledUninitOutput::<f64>::new(&pool, vec![3]).unwrap();
        assert!(output.token_is_reused_with_capacity(8));
        output.as_uninit_slice_mut()[0].write(1.0);
        panic!("partial reused C>len panic");
    }));
    assert!(result.is_err());
    assert_eq!(pool.retained_capacity_bytes(), 8 * size_of::<f64>());
    assert_eq!(
        super::lock_pool(&pool.state).f64_pool.get(&8).map(Vec::len),
        Some(1)
    );
}

#[test]
fn internal_full_overwrite_sources_use_the_guard_boundary() {
    let production_sources = [
        ("lib.rs", include_str!("../lib.rs")),
        (
            "pooled_uninit_output.rs",
            include_str!("../pooled_uninit_output.rs"),
        ),
        (
            "elementwise.rs",
            include_str!("../../../tenferro-internal-cpu-kernels/src/elementwise.rs"),
        ),
    ];
    for (name, source) in production_sources {
        assert!(
            !source.contains("typed_array_uninit_from_pool"),
            "{name} uses legacy uninit helper"
        );
        assert!(
            !source
                .replace(char::is_whitespace, "")
                .contains("pool_acquire(buffers"),
            "{name} directly acquires pooled output"
        );
        assert!(
            !source.contains("ExecContext::ambient"),
            "{name} selects an ambient context"
        );
        let lines: Vec<_> = source.lines().collect();
        for (index, line) in lines.iter().enumerate() {
            // The call may be split after `unsafe {`; inspect every completion
            // occurrence rather than requiring a single-line expression.
            let part_of_unsafe_call = line.contains("unsafe {")
                || index >= 1 && lines[index - 1].contains("unsafe {")
                || index >= 2 && lines[index - 2].contains("unsafe {");
            if line.contains("assume_init") && part_of_unsafe_call {
                let has_safety = index >= 1 && lines[index - 1].contains("// SAFETY:")
                    || index >= 2 && lines[index - 2].contains("// SAFETY:");
                assert!(
                    has_safety,
                    "{name}:{index} lacks an adjacent assume_init safety proof"
                );
            }
        }
    }
    let pooled_output = include_str!("../pooled_uninit_output.rs");
    assert!(pooled_output.matches("pub unsafe fn assume_init").count() >= 1);

    let cpu_root = include_str!("../../../tenferro-cpu/src/lib.rs");
    assert!(cpu_root.contains("pub(crate) use tenferro_cpu_basic::PooledUninitOutput;"));
    let cpu_indexing = include_str!("../../../tenferro-cpu/src/indexing.rs");
    assert!(cpu_indexing.contains("use super::PooledUninitOutput;"));

    let pool = include_str!("../buffer_pool.rs");
    assert!(pool.contains("try_reserve_exact(len)"));
    assert!(pool.contains("Error::backend_source(\"pooled_uninit_output\", err)"));
    assert!(!pool.contains("format!(\"unable to reserve"));
    assert!(!pool.contains("std::io::Error::new"));
    let pool_scalar = pool
        .split_once("pub trait PoolScalar")
        .and_then(|(_, suffix)| suffix.split_once("mod private"))
        .expect("PoolScalar and sealed module must remain distinct")
        .0;
    assert!(!pool_scalar.contains("pool_acquire_uninit_tracked"));
    assert!(!pool_scalar.contains("pool_discard_uninit"));
    assert!(!pool.contains("pub enum UninitCheckoutToken"));
    assert!(pool.contains("impl private::Sealed for"));
    let elementwise = include_str!("../../../tenferro-internal-cpu-kernels/src/elementwise.rs");
    // Dense elementwise outputs are finalized in exactly one helper, which
    // hands a pooled uninit destination to a validated strided erased entry.
    let run_into = elementwise
        .split_once("fn run_into<O>(")
        .and_then(|(_, suffix)| suffix.split_once("\n}\n"))
        .map(|(body, _)| body)
        .expect("run_into must remain the dense output boundary");
    assert!(run_into.contains("PooledUninitOutput::<O>::new"));
    assert!(run_into.contains(
        "// SAFETY: a successful erased strided entry initializes every element of its dense column-major destination"
    ));
    assert_eq!(
        elementwise.matches("assume_init_recycled()").count(),
        2,
        "only run_into and the lazy outer product may finalize pooled output"
    );
    for entry in [
        "erased_zip_into_uninit(",
        "erased_map_into_uninit(",
        "erased_compare_into_uninit(",
        "erased_select_into_uninit(",
        "erased_clamp_into_uninit(",
        "erased_broadcast_mul_into_uninit(",
    ] {
        assert!(
            elementwise.contains(entry),
            "{entry} must remain the strided overwrite kernel"
        );
    }
    let zip = elementwise
        .split_once("fn zip_with_pool<")
        .and_then(|(_, suffix)| suffix.split_once("\n}\n"))
        .map(|(body, _)| body)
        .expect("zip helper must remain present");
    // Binary arithmetic delegates to run_into; it must not acquire or
    // finalize an output separately.
    assert!(zip.contains("run_into::<"));
    assert!(!zip.contains("assume_init"));
    assert!(!zip.contains("PooledUninitOutput"));
}

#[test]
fn pooled_uninit_guard_layout_validation_reports_real_shape_errors() {
    let pool = BufferPool::new();
    let error = PooledUninitOutput::<i32>::new(&pool, vec![usize::MAX]).unwrap_err();
    assert!(error.to_string().contains("pooled_uninit_output"));
    assert!(pool.is_empty());
}

#[test]
fn pooled_uninit_guard_zero_length_view_bytes_and_drop_are_consistent() {
    let pool = BufferPool::new();
    {
        let mut output = PooledUninitOutput::<i32>::new(&pool, vec![0]).unwrap();
        assert!(output.token_is_fresh());
        assert!(output.as_uninit_slice_mut().is_empty());
        assert!(output.as_uninit_bytes_mut().is_empty());
        let view = output.as_uninit_view_mut().unwrap();
        assert_eq!(view.dims(), &[0]);
    }
    assert!(pool.is_empty());

    let output = PooledUninitOutput::<i32>::new(&pool, vec![0]).unwrap();
    let tensor = unsafe { output.assume_init_recycled() }.unwrap();
    assert_eq!(tensor.shape(), &[0]);
    assert!(pool.is_empty());
}

#[test]
fn pooled_uninit_guard_static_rank_handoff_preserves_shape_and_values() {
    let pool = BufferPool::new();
    let mut output = PooledUninitOutput::<i32>::new(&pool, vec![2, 2]).unwrap();
    output
        .as_uninit_slice_mut()
        .iter_mut()
        .enumerate()
        .for_each(|(index, item)| {
            item.write(index as i32 + 1);
        });

    let tensor = unsafe { output.assume_init_as_recycled::<tenferro_tensor::Rank<2>>() }.unwrap();
    assert_eq!(tensor.shape(), &[2, 2]);
    assert_eq!(tensor.as_slice().unwrap(), &[1, 2, 3, 4]);
    assert!(pool.is_empty());
}

#[test]
fn pooled_uninit_guard_shape_product_failure_does_not_touch_pool() {
    let pool = BufferPool::new();
    let error = PooledUninitOutput::<i32>::new(&pool, vec![usize::MAX, 2]).unwrap_err();
    assert!(error.to_string().contains("pooled_uninit_output"));
    assert!(pool.is_empty());
}

/// #2170 / #3111: bitmask-indexed size-class buckets clear their bit on
/// becoming empty, so a varying-shape run never accumulates emptied bins to
/// walk during later acquisitions.
#[test]
fn a_capacity_history_leaves_zero_empty_bins() {
    let mut pool = BufferPool::with_max_retained_capacity_bytes(usize::MAX);
    // One retained buffer per distinct capacity, as a varying-shape run leaves them
    // behind. Capacity 1 is scalar scratch and is never retained, so the history
    // starts at 2.
    let capacities: Vec<usize> = (2..=201).collect();
    for &cap in &capacities {
        let buf = pool.acquire_with_capacity::<f64>(cap);
        <f64 as PoolScalar>::pool_release(&mut pool, buf);
    }
    assert_eq!(pool.len(), capacities.len());
    assert_eq!(pool.empty_bin_count(), 0);

    // Checking them all out largest-first empties every bucket immediately.
    let held: Vec<Vec<f64>> = capacities
        .iter()
        .rev()
        .map(|&cap| pool.acquire_with_capacity::<f64>(cap))
        .collect();
    assert_eq!(pool.len(), 0);
    assert_eq!(pool.bin_count(), 0);
    assert_eq!(pool.empty_bin_count(), 0);

    // A request nothing can serve still leaves zero empty bins.
    assert!(pool.acquire_with_capacity::<f64>(1).capacity() >= 1);
    assert_eq!(pool.bin_count(), 0);
    assert_eq!(pool.empty_bin_count(), 0);

    // Returning the held buffers restores all retained buffers with zero empty bins.
    for buf in held {
        <f64 as PoolScalar>::pool_release(&mut pool, buf);
    }
    assert_eq!(pool.len(), capacities.len());
    assert_eq!(pool.empty_bin_count(), 0);
}

/// #1831's trade-off, kept for #2170: a hot loop with a handful of sizes keeps
/// its bins, so it neither grows nor loses the reuse the retention exists for.
#[test]
fn steady_cycle_keeps_one_bin_and_reuses_it() {
    let mut pool = BufferPool::with_max_retained_capacity_bytes(usize::MAX);
    for _ in 0..64 {
        let buf = pool.acquire_with_capacity::<f64>(8);
        <f64 as PoolScalar>::pool_release(&mut pool, buf);
    }
    assert_eq!(pool.bin_count(), 1);
    assert_eq!(pool.empty_bin_count(), 0);

    let buf = pool.acquire_with_capacity::<f64>(8);
    let ptr = buf.as_ptr();
    <f64 as PoolScalar>::pool_release(&mut pool, buf);
    let reused = pool.acquire_with_capacity::<f64>(8);
    assert_eq!(
        reused.as_ptr(),
        ptr,
        "the retained buffer is reused rather than re-allocated"
    );

    // Two sizes alternating also keep both bins.
    for _ in 0..8 {
        for cap in [8usize, 64] {
            let buf = pool.acquire_with_capacity::<f64>(cap);
            <f64 as PoolScalar>::pool_release(&mut pool, buf);
        }
    }
    assert_eq!(pool.bin_count(), 2);
    assert_eq!(pool.empty_bin_count(), 0);
}

#[test]
fn lock_free_bound_follows_the_setter() {
    let mut pool = BufferPool::with_max_retained_capacity_bytes(1024);
    assert_eq!(pool.max_retained_capacity_bytes(), 1024);
    pool.set_max_retained_capacity_bytes(7);
    assert_eq!(pool.max_retained_capacity_bytes(), 7);
}

#[test]
fn bucket_index_is_monotonic_and_in_bounds() {
    let mut prev = 0;
    for cap in 0..=2048 {
        let idx = bucket_index(cap);
        assert!(idx >= prev, "bucket_index must be monotonic at cap={cap}");
        assert!(idx < NUM_BUCKETS, "bucket_index out of range at cap={cap}");
        if cap < 16 {
            assert_eq!(idx, cap, "exact bucket expected for cap={cap}");
        }
        prev = idx;
    }

    // Power-of-two ± 1 boundaries and usize::MAX
    let mut prev_pow = 0;
    for shift in 4..usize::BITS {
        let p = 1usize << shift;
        for cap in [p - 1, p, p.saturating_add(1)] {
            let idx = bucket_index(cap);
            assert!(idx >= prev_pow);
            assert!(idx < NUM_BUCKETS);
            prev_pow = idx;
        }
    }
    assert!(bucket_index(usize::MAX) < NUM_BUCKETS);
    // Exact sub-bin boundary checks (4 linear sub-bins per power of two for cap >= 16).
    assert_eq!(bucket_index(15), 15);
    assert_eq!(bucket_index(16), 16);
    assert_eq!(bucket_index(19), 16);
    assert_eq!(bucket_index(20), 17);
    assert_eq!(bucket_index(23), 17);
    assert_eq!(bucket_index(24), 18);
    assert_eq!(bucket_index(28), 19);
    assert_eq!(bucket_index(31), 19);
    assert_eq!(bucket_index(32), 20);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(bucket_index(usize::MAX), 255);
    #[cfg(target_pointer_width = "32")]
    assert_eq!(bucket_index(usize::MAX), 127);
}

#[test]
fn lifo_hot_reuse_within_multi_buffer_bucket() {
    let mut pool = BufferPool::new();
    let a = Vec::<f64>::with_capacity(64);
    let b = Vec::<f64>::with_capacity(64);
    let ptr_b = b.as_ptr();
    <f64 as PoolScalar>::pool_release(&mut pool, a);
    <f64 as PoolScalar>::pool_release(&mut pool, b);

    // Most recently released buffer (`b`) must be reused first (LIFO).
    let first = pool.acquire_with_capacity::<f64>(64);
    assert_eq!(first.as_ptr(), ptr_b);
    <f64 as PoolScalar>::pool_release(&mut pool, first);

    let second = pool.acquire_with_capacity::<f64>(64);
    assert_eq!(second.as_ptr(), ptr_b);
}

#[test]
fn cross_bucket_mixed_capacity_best_fit_selects_smallest_adequate() {
    let mut pool = BufferPool::new();
    // 20 and 23 both map to bucket 17.
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(20));
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(23));

    // Requesting 19 (bucket 16, empty) must pick 20 (smallest in bucket 17), not 23.
    let b1 = pool.acquire_with_capacity::<f64>(19);
    assert_eq!(b1.capacity(), 20);

    // Requesting 22 then reuses the remaining 23-element buffer.
    let b2 = pool.acquire_with_capacity::<f64>(22);
    assert_eq!(b2.capacity(), 23);
    assert!(pool.is_empty());
    assert_eq!(pool.empty_bin_count(), 0);
}

#[test]
fn within_sub_bin_eviction_drops_smallest_and_retains_larger() {
    // 16 * 8 = 128 B, 19 * 8 = 152 B; both map to bucket 16.
    // Under a 200 B cap, releasing 16 then 19 must evict 16 and retain 19.
    let mut pool = BufferPool::with_max_retained_capacity_bytes(200);
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(16));
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(19));

    assert_eq!(pool.len(), 1);
    assert_eq!(pool.retained_capacity_bytes(), 19 * size_of::<f64>());
    let reused = pool.acquire_with_capacity::<f64>(19);
    assert_eq!(reused.capacity(), 19);
    assert!(pool.is_empty());
    assert_eq!(pool.empty_bin_count(), 0);
}

#[test]
fn concurrent_checkout_and_recycle_preserves_accounting() {
    let pool = BufferPool::new();
    std::thread::scope(|scope| {
        for t in 0..4usize {
            let mut handle = pool.checkout_handle();
            scope.spawn(move || {
                for iter in 0..64usize {
                    let cap = 16 + ((t * 17 + iter * 7) % 128);
                    let mut buf = handle.acquire_with_capacity::<f64>(cap);
                    buf.push(cap as f64);
                    <f64 as PoolScalar>::pool_release(&mut handle, buf);
                }
            });
        }
    });
    assert_eq!(pool.empty_bin_count(), 0);
    assert!(pool.retained_capacity_bytes() <= pool.max_retained_capacity_bytes());
}

#[test]
fn same_bucket_best_fit_selects_smallest_sufficient_capacity() {
    let mut pool = BufferPool::new();
    // 16, 17, 18, 19 all map to bucket 16.
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(16));
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(19));
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(18));

    // Requesting 17 must skip 16 and pick 18 (best fit within the bucket).
    let b1 = pool.acquire_with_capacity::<f64>(17);
    assert_eq!(b1.capacity(), 18);

    // Requesting 19 must pick 19.
    let b2 = pool.acquire_with_capacity::<f64>(19);
    assert_eq!(b2.capacity(), 19);

    // Requesting 17 again cannot use 16, so it allocates fresh.
    let b3 = pool.acquire_with_capacity::<f64>(17);
    assert_eq!(b3.capacity(), 17);
    assert_eq!(pool.len(), 1);
    assert_eq!(pool.retained_capacity_bytes(), 16 * size_of::<f64>());
}

#[test]
fn bitmask_lookup_crosses_word_boundaries() {
    let mut pool = BufferPool::new();
    // 65536 maps to bucket 16 + (16 - 4) * 4 = 64 (word 1, bit 0).
    assert_eq!(bucket_index(65_536), 64);
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(65_536));

    // Requesting 2 (word 0, bit 2) must cross from word 0 into word 1.
    let buf = pool.acquire_with_capacity::<f64>(2);
    assert_eq!(buf.capacity(), 65_536);
    assert!(pool.is_empty());
    assert_eq!(pool.retained_capacity_bytes(), 0);
}

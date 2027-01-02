use std::mem::{size_of, MaybeUninit};

use super::{
    first_touch_min_bytes, first_touch_mode, hugepage_range, madvise_hugepage, page_size,
    parse_default_max_retained_capacity_bytes, parse_first_touch_min_bytes, parse_first_touch_mode,
    BufferPool, FirstTouchMode, PoolScalar, DEFAULT_FIRST_TOUCH_MIN_BYTES,
    DEFAULT_MAX_RETAINED_CAPACITY_BYTES, HUGE_PAGE_BYTES,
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
fn first_touch_min_bytes_parser_covers_missing_invalid_zero_and_valid_values() {
    assert_eq!(
        parse_first_touch_min_bytes(None),
        DEFAULT_FIRST_TOUCH_MIN_BYTES
    );
    assert_eq!(
        parse_first_touch_min_bytes(Some("invalid".into())),
        DEFAULT_FIRST_TOUCH_MIN_BYTES
    );
    assert_eq!(parse_first_touch_min_bytes(Some("0".into())), 0);
    assert_eq!(parse_first_touch_min_bytes(Some("4096".into())), 4096);
}

#[cfg(unix)]
#[test]
fn first_touch_min_bytes_parser_rejects_non_unicode_values() {
    use std::os::unix::ffi::OsStringExt;

    assert_eq!(
        parse_first_touch_min_bytes(Some(std::ffi::OsString::from_vec(vec![0xff]))),
        DEFAULT_FIRST_TOUCH_MIN_BYTES
    );
}

#[test]
fn first_touch_mode_parser_covers_every_mode() {
    let touch = FirstTouchMode {
        touch: true,
        madvise: false,
    };
    let touch_madvise = FirstTouchMode {
        touch: true,
        madvise: true,
    };
    let madvise = FirstTouchMode {
        touch: false,
        madvise: true,
    };
    let off = FirstTouchMode {
        touch: false,
        madvise: false,
    };
    assert_eq!(parse_first_touch_mode(None), touch);
    assert_eq!(parse_first_touch_mode(Some("off")), off);
    assert_eq!(parse_first_touch_mode(Some("none")), off);
    assert_eq!(parse_first_touch_mode(Some("madvise")), madvise);
    assert_eq!(parse_first_touch_mode(Some("touch+madvise")), touch_madvise);
    assert_eq!(parse_first_touch_mode(Some("both")), touch_madvise);
    assert_eq!(parse_first_touch_mode(Some("unknown")), touch);
}

#[test]
fn first_touch_defaults_page_size_and_hugepage_advice_are_usable() {
    assert!(first_touch_min_bytes() > 0);
    let _mode = first_touch_mode();
    let page = page_size();
    assert!(page >= 4096);

    let mut empty: [MaybeUninit<u8>; 0] = [];
    madvise_hugepage(&mut empty);
    let mut one = vec![MaybeUninit::<u8>::uninit(); 1];
    madvise_hugepage(&mut one);
    let mut two_pages = vec![MaybeUninit::<u8>::uninit(); 2 * page];
    madvise_hugepage(&mut two_pages);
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
}

#[test]
fn pooled_uninit_guard_returns_partial_reused_storage() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(8));
    let before = pool.stats();

    let mut output = PooledUninitOutput::<f64>::new(&pool, vec![3]).unwrap();
    assert_eq!(output.as_uninit_slice_mut().len(), 3);
    assert_eq!(pool.stats().buffers, 0);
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
        assert_eq!(pool.stats().buffers, 0);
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
    assert_eq!(pool.stats().buffers, 1);
}

#[test]
fn pooled_uninit_guard_reused_success_handoff_returns_on_drop() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, vec![0.0; 8]);
    let mut output = PooledUninitOutput::<f64>::new(&pool, vec![3]).unwrap();
    assert_eq!(pool.retained_capacity_bytes(), 0);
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
    assert_eq!(pool.stats().buffers, 1);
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
        assert_eq!(pool.retained_capacity_bytes(), 0);
        output.as_uninit_slice_mut()[0].write(1.0);
        panic!("partial reused C>len panic");
    }));
    assert!(result.is_err());
    assert_eq!(pool.retained_capacity_bytes(), 8 * size_of::<f64>());
    assert_eq!(pool.stats().buffers, 1);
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

/// A varying-shape run keeps one retained allocation per distinct capacity and
/// checks them back out by best fit without losing the live entries.
#[test]
fn capacity_history_retains_and_reuses_distinct_sizes() {
    let mut pool = BufferPool::with_max_retained_capacity_bytes(usize::MAX);
    // Capacity 1 is scalar scratch and is never retained, so the history
    // starts at 2.
    let capacities: Vec<usize> = (2..=201).collect();
    for &cap in &capacities {
        let buf = pool.acquire_with_capacity::<f64>(cap);
        <f64 as PoolScalar>::pool_release(&mut pool, buf);
    }
    assert_eq!(pool.stats().buffers, capacities.len());

    // Checking them all out largest-first empties the pool without dropping it.
    let held: Vec<Vec<f64>> = capacities
        .iter()
        .rev()
        .map(|&cap| pool.acquire_with_capacity::<f64>(cap))
        .collect();
    assert_eq!(pool.stats().buffers, 0);

    // Returning the held buffers retains exactly the live capacities again.
    for buf in held {
        <f64 as PoolScalar>::pool_release(&mut pool, buf);
    }
    assert_eq!(pool.stats().buffers, capacities.len());
}

/// #1831's trade-off, kept for #2170: a hot loop with a handful of sizes keeps
/// its bins, so it neither grows nor loses the reuse the retention exists for.
#[test]
fn steady_cycle_keeps_one_entry_and_reuses_it() {
    let mut pool = BufferPool::with_max_retained_capacity_bytes(usize::MAX);
    for _ in 0..64 {
        let buf = pool.acquire_with_capacity::<f64>(8);
        <f64 as PoolScalar>::pool_release(&mut pool, buf);
    }
    assert_eq!(pool.stats().buffers, 1);

    let buf = pool.acquire_with_capacity::<f64>(8);
    let ptr = buf.as_ptr();
    <f64 as PoolScalar>::pool_release(&mut pool, buf);
    let reused = pool.acquire_with_capacity::<f64>(8);
    assert_eq!(
        reused.as_ptr(),
        ptr,
        "the retained buffer is reused rather than re-allocated"
    );

    // Two sizes alternating keep both entries.
    for _ in 0..8 {
        for cap in [8usize, 64] {
            let buf = pool.acquire_with_capacity::<f64>(cap);
            <f64 as PoolScalar>::pool_release(&mut pool, buf);
        }
    }
    assert_eq!(pool.stats().buffers, 2);
}

#[test]
fn lock_free_bound_follows_the_setter() {
    let mut pool = BufferPool::with_max_retained_capacity_bytes(1024);
    assert_eq!(pool.max_retained_capacity_bytes(), 1024);
    pool.set_max_retained_capacity_bytes(7);
    assert_eq!(pool.max_retained_capacity_bytes(), 7);
}

#[test]
fn compatible_cross_dtype_reuse_reports_the_full_layout_charge() {
    use num_complex::Complex64;

    let mut pool = BufferPool::new();
    let mut values = Vec::with_capacity(3);
    values.extend_from_slice(&[1.0_f64, 2.0, 3.0]);
    let pointer = values.as_ptr() as usize;
    <f64 as PoolScalar>::pool_release(&mut pool, values);
    assert_eq!(pool.stats().buffers, 1);
    assert_eq!(pool.retained_capacity_bytes(), 3 * size_of::<f64>());

    let mut output = PooledUninitOutput::<Complex64>::new(&pool, vec![1]).unwrap();
    assert_eq!(output.as_uninit_slice_mut().as_ptr() as usize, pointer);
    output
        .as_uninit_slice_mut()
        .first_mut()
        .unwrap()
        .write(Complex64::new(1.0, 2.0));
    // SAFETY: the single element was written above.
    let tensor = unsafe { output.assume_init_recycled() }.unwrap();
    assert_eq!(tensor.as_slice().unwrap(), &[Complex64::new(1.0, 2.0)]);
    let stats = pool.cache_stats();
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.misses, 0);
    drop(tensor);
    // The 24-byte f64 block remains charged in full even when it serves one
    // 16-byte Complex64 element.
    assert_eq!(pool.retained_capacity_bytes(), 24);
    assert_eq!(pool.stats().buffers, 1);
}

#[test]
fn exact_layout_vec_scratch_does_not_reuse_a_tail_block() {
    use num_complex::Complex64;

    let mut pool = BufferPool::new();
    let mut values = Vec::with_capacity(3);
    values.extend_from_slice(&[1.0_f64, 2.0, 3.0]);
    let pointer = values.as_ptr();
    <f64 as PoolScalar>::pool_release(&mut pool, values);

    // A 24-byte block cannot become an exact Vec<Complex64> of capacity one.
    let scratch = pool.acquire_with_capacity::<Complex64>(1);
    assert_ne!(scratch.as_ptr(), pointer.cast());
    let stats = pool.cache_stats();
    assert_eq!((stats.hits, stats.misses), (0, 1));
    assert_eq!(pool.retained_capacity_bytes(), 24);
    <Complex64 as PoolScalar>::pool_release(&mut pool, scratch);
    assert_eq!(pool.stats().buffers, 1);

    // The same element type takes the block back by exact Vec layout.
    let reused = pool.acquire_with_capacity::<f64>(3);
    assert_eq!(reused.as_ptr(), pointer);
    assert_eq!(reused.capacity(), 3);
}

#[test]
fn insufficient_alignment_misses_and_retains_both_blocks() {
    use num_complex::Complex64;

    let mut pool = BufferPool::new();
    <i32 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(8));
    assert_eq!(pool.retained_capacity_bytes(), 32);

    let mut output = PooledUninitOutput::<Complex64>::new(&pool, vec![2]).unwrap();
    output.as_uninit_slice_mut().iter_mut().for_each(|slot| {
        slot.write(Complex64::new(3.0, 4.0));
    });
    // SAFETY: both elements were initialized above.
    let tensor = unsafe { output.assume_init_recycled() }.unwrap();
    assert_eq!(pool.cache_stats().hits, 0);
    assert_eq!(pool.cache_stats().misses, 1);
    drop(tensor);
    assert_eq!(pool.stats().buffers, 2);
    assert_eq!(pool.retained_capacity_bytes(), 64);
}

#[test]
fn clear_preserves_cumulative_counters_and_cap_changes_count_evictions() {
    let mut pool = BufferPool::new();
    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(8));
    let _reused = pool.acquire_with_capacity::<f64>(8);
    pool.clear();
    let stats = pool.cache_stats();
    assert_eq!(stats.entries, 0);
    assert_eq!((stats.hits, stats.misses), (1, 0));
    assert_eq!(stats.clears, 1);

    <f64 as PoolScalar>::pool_release(&mut pool, Vec::with_capacity(8));
    pool.set_max_retained_capacity_bytes(0);
    let stats = pool.cache_stats();
    assert_eq!(stats.entries, 0);
    assert_eq!(stats.evictions, 1);
    assert_eq!(stats.clears, 1);
}

#[test]
fn invalid_bool_partial_write_returns_storage_for_safe_zeroed_reuse() {
    let mut pool = BufferPool::new();
    let pointer = {
        let values = vec![false; 8];
        let pointer = values.as_ptr();
        <bool as PoolScalar>::pool_release(&mut pool, values);
        pointer
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut output = PooledUninitOutput::<bool>::new(&pool, vec![3]).unwrap();
        assert_eq!(
            output.as_uninit_slice_mut().as_ptr().cast::<bool>(),
            pointer
        );
        output.as_uninit_bytes_mut()[0].write(2);
        panic!("invalid bool partial panic");
    }));
    assert!(result.is_err());
    assert_eq!(pool.stats().buffers, 1);

    let reused = pool.acquire_zeroed::<bool>(8);
    assert_eq!(reused.as_ptr(), pointer);
    assert_eq!(reused, vec![false; 8]);
}

#[test]
fn outstanding_output_survives_pool_shutdown_and_releases_on_other_thread() {
    let pool = BufferPool::new();
    let mut output = PooledUninitOutput::<f64>::new(&pool, vec![2]).unwrap();
    output.as_uninit_slice_mut()[0].write(3.0);
    output.as_uninit_slice_mut()[1].write(4.0);
    drop(pool);
    // The lease keeps only the pool return state, so the owner stays usable on
    // another thread after the pool itself is gone.
    let tensor = std::thread::spawn(move || {
        // SAFETY: both elements were initialized before the move.
        unsafe { output.assume_init_recycled() }.unwrap()
    })
    .join()
    .unwrap();
    assert_eq!(tensor.as_slice().unwrap(), &[3.0, 4.0]);
    drop(tensor);
}

#[test]
fn reclaim_buffer_uses_global_capacity_not_logical_length() {
    let mut pool = BufferPool::new();

    // Global buffer with length 0 and capacity 8 must be retained by capacity.
    let empty_with_spare = Vec::<f64>::with_capacity(8);
    assert_eq!(empty_with_spare.len(), 0);
    assert_eq!(empty_with_spare.capacity(), 8);
    let empty_ptr = empty_with_spare.as_ptr();
    pool.reclaim_buffer(hostbuf::Buffer::from(empty_with_spare));
    assert_eq!(pool.stats().buffers, 1);
    assert_eq!(pool.retained_capacity_bytes(), 8 * size_of::<f64>());
    let reused_empty = pool.acquire_with_capacity::<f64>(8);
    assert_eq!(reused_empty.as_ptr(), empty_ptr);
    assert_eq!(reused_empty.capacity(), 8);
    assert!(pool.is_empty());

    // Global buffer with length 1 and capacity 8 must also be retained.
    let mut one_with_spare = Vec::<f64>::with_capacity(8);
    one_with_spare.push(42.0);
    assert_eq!(one_with_spare.len(), 1);
    assert_eq!(one_with_spare.capacity(), 8);
    let one_ptr = one_with_spare.as_ptr();
    pool.reclaim_buffer(hostbuf::Buffer::from(one_with_spare));
    assert_eq!(pool.stats().buffers, 1);
    assert_eq!(pool.retained_capacity_bytes(), 8 * size_of::<f64>());
    let reused_one = pool.acquire_with_capacity::<f64>(8);
    assert_eq!(reused_one.as_ptr(), one_ptr);
    assert_eq!(reused_one.capacity(), 8);
    assert!(pool.is_empty());

    // Capacity-0 and capacity-1 Global allocations are still excluded (#2759).
    let cap0 = Vec::<f64>::new();
    let cap1_empty = Vec::<f64>::with_capacity(1);
    let cap1_one = vec![1.0_f64];
    assert_eq!(cap0.capacity(), 0);
    assert_eq!(cap1_empty.capacity(), 1);
    assert_eq!(cap1_one.capacity(), 1);

    pool.reclaim_buffer(hostbuf::Buffer::from(cap0));
    pool.reclaim_buffer(hostbuf::Buffer::from(cap1_empty));
    pool.reclaim_buffer(hostbuf::Buffer::from(cap1_one));
    assert!(pool.is_empty());
    assert_eq!(pool.retained_capacity_bytes(), 0);
}

#[test]
fn reclaim_buffer_preserves_pool_and_foreign_owners_for_short_logical_lengths() {
    use num_complex::Complex64;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    let mut target_pool = BufferPool::new();

    // A Pool lease from another pool with logical length 1 (reusing a 24-byte
    // f64 block as one Complex64) returns to its original pool without copying
    // or donating into target_pool.
    let source_pool = hostbuf::Pool::new(1024);
    let seed = vec![0.0_f64; 3];
    let seed_ptr = seed.as_ptr();
    source_pool.donate(seed);
    let pooled = source_pool
        .acquire_filled(1, Complex64::new(1.0, 2.0))
        .unwrap();
    assert_eq!(pooled.len(), 1);
    assert_eq!(source_pool.stats().idle_count(), 0);

    target_pool.reclaim_buffer(pooled);
    assert!(target_pool.is_empty());
    assert_eq!(target_pool.retained_capacity_bytes(), 0);
    assert_eq!(source_pool.stats().idle_count(), 1);
    assert_eq!(source_pool.stats().idle_bytes(), 3 * size_of::<f64>());
    let returned = source_pool.acquire_vec::<f64>(3).unwrap();
    assert_eq!(returned.as_ptr(), seed_ptr);
    assert_eq!(returned.capacity(), 3);

    // Foreign buffers of length 0 and 1 run their release callback once and
    // are never converted to Vec or donated to target_pool.
    let releases = Arc::new(AtomicUsize::new(0));
    let mut backing = Box::new([7.0_f64; 8]);
    let raw_ptr = backing.as_mut_ptr();
    let releases_one = Arc::clone(&releases);
    // SAFETY: `backing` stays alive until moved into and dropped by the release closure.
    let foreign_one = unsafe {
        hostbuf::Buffer::from_foreign(raw_ptr, 1, move || {
            let _keep_alive = backing;
            releases_one.fetch_add(1, Ordering::SeqCst);
        })
    }
    .map_err(|(err, _)| err)
    .unwrap();
    target_pool.reclaim_buffer(foreign_one);
    assert!(target_pool.is_empty());
    assert_eq!(target_pool.retained_capacity_bytes(), 0);
    assert_eq!(releases.load(Ordering::SeqCst), 1);

    let releases_empty = Arc::clone(&releases);
    // SAFETY: length zero never accesses memory; release still runs once on drop.
    let foreign_empty = unsafe {
        hostbuf::Buffer::<f64>::from_foreign(std::ptr::NonNull::dangling().as_ptr(), 0, move || {
            releases_empty.fetch_add(1, Ordering::SeqCst);
        })
    }
    .map_err(|(err, _)| err)
    .unwrap();
    target_pool.reclaim_buffer(foreign_empty);
    assert!(target_pool.is_empty());
    assert_eq!(target_pool.retained_capacity_bytes(), 0);
    assert_eq!(releases.load(Ordering::SeqCst), 2);
}

#[test]
fn hugepage_range_only_covers_pages_fully_inside_the_allocation() {
    assert_eq!(HUGE_PAGE_BYTES, 2 * 1024 * 1024);
    assert_eq!(
        hugepage_range(0, HUGE_PAGE_BYTES, HUGE_PAGE_BYTES),
        Some((0, HUGE_PAGE_BYTES))
    );
    let page = 4096;
    assert_eq!(hugepage_range(0, page, page), Some((0, page)));
    assert_eq!(hugepage_range(16, 2 * page, page), Some((page, 2 * page)));
    assert_eq!(hugepage_range(16, page, page), None);
    assert_eq!(hugepage_range(0, page + 1, page), Some((0, page)));
    assert_eq!(hugepage_range(0, 0, page), None);
}

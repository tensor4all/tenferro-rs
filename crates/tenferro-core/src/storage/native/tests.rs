use super::*;

/// Takes blocks of `sizes` bytes together and returns them in this order.
fn use_together(pool: &mut HostPool, sizes: &[usize]) {
    let take = |&bytes: &usize| Native::uninit_mut(DType::Bool, bytes, pool).unwrap();
    let blocks: Vec<_> = sizes.iter().map(take).collect();
    drop(blocks);
}

/// Sizes of the blocks in the list, which only the lock gives access to.
fn listed(pool: &HostPool) -> Vec<usize> {
    let idle = pool.shared().lock();
    idle.blocks.iter().map(|b| b.layout.size()).collect()
}

#[test]
fn blocks_of_one_call_wait_in_the_slots_and_further_ones_in_the_list() {
    let mut pool = HostPool::new(1 << 20);
    for _ in 0..3 {
        use_together(&mut pool, &[32, 16, 320, 64, 100]);
        assert_eq!(listed(&pool), [100]);
        let expected = PoolStats {
            idle_blocks: 5,
            idle_bytes: 532,
            allocations: 5,
        };
        assert_eq!(pool.stats(), expected);
    }
    pool.clear();
    assert_eq!((pool.stats().idle_blocks, pool.stats().idle_bytes), (0, 0));
}

#[test]
fn blocks_in_use_displace_those_of_other_sizes_from_the_slots() {
    let mut pool = HostPool::new(1 << 20);
    use_together(&mut pool, &[32; 4]);
    for _ in 0..2 {
        use_together(&mut pool, &[1000, 4000, 16_000]);
    }
    assert_eq!(listed(&pool), [32; 3]);
    assert_eq!(pool.stats().allocations, 7);
}

#[test]
fn a_block_too_large_for_a_slot_displaces_none() {
    let mut pool = HostPool::new(1 << 20);
    for _ in 0..2 {
        use_together(&mut pool, &[32, SLOT_BYTES + 1]);
        assert_eq!(listed(&pool), [SLOT_BYTES + 1]);
    }
    assert_eq!(pool.stats().allocations, 2);
    // A pool that the slots could fill keeps everything in the list.
    let mut small = HostPool::new(2 * ALL_SLOTS_BYTES - 1);
    use_together(&mut small, &[32, 32]);
    assert_eq!(listed(&small), [32, 32]);
}

#[test]
fn fresh_bytes_cover_only_the_logical_payload() {
    let mut pool = HostPool::new(0);
    let mut block = Native::uninit_mut(DType::F64, 3, &mut pool).unwrap();
    assert_eq!(block.fresh_bytes_mut().unwrap().len(), 24);
    assert!(block.fresh_bytes_mut().is_none());

    // An empty payload still owns a one-byte allocation, but touches nothing.
    let mut empty = Native::uninit_mut(DType::Bool, 0, &mut pool).unwrap();
    assert_eq!(empty.fresh_bytes_mut().unwrap().len(), 0);
}

#[test]
fn a_block_serves_from_its_size_down_to_half_of_it() {
    // Blocks of up to `SLOT_BYTES` wait in a slot, larger ones in the list.
    for size in [1, 2, 7, 8, SLOT_BYTES, SLOT_BYTES + 1] {
        let reused = |request: usize| {
            let mut pool = HostPool::new(1 << 20);
            use_together(&mut pool, &[size]);
            use_together(&mut pool, &[request]);
            pool.stats().allocations == 1
        };
        let least = size.div_ceil(2);
        assert!(reused(size) && reused(least), "{size}");
        assert!(!reused(size + 1), "{size}");
        // An empty payload takes one byte.
        if least > 1 {
            assert!(!reused(least - 1), "{size}");
        }
    }
}

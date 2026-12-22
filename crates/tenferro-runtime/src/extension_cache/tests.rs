use super::*;

const FAMILY_A: &str = "example.a.v1";
const FAMILY_B: &str = "example.b.v1";
const PLANS: &str = "plans";
const BUFFERS: &str = "buffers";

fn key(family_id: &'static str, cache_name: &'static str, discriminator: u64) -> ExtensionCacheKey {
    ExtensionCacheKey::new(family_id, cache_name, discriminator)
}

fn limits(max_entries: usize) -> ExtensionCacheLimits {
    ExtensionCacheLimits::new(NonZeroUsize::new(max_entries).unwrap())
}

fn limits_with_bytes(max_entries: usize, max_retained_bytes: usize) -> ExtensionCacheLimits {
    limits(max_entries).with_max_retained_bytes(NonZeroUsize::new(max_retained_bytes).unwrap())
}

#[test]
fn selector_matches_all_family_and_cache_scopes() {
    let plans = key(FAMILY_A, PLANS, 1);
    let buffers = key(FAMILY_A, BUFFERS, 1);
    let other_family = key(FAMILY_B, PLANS, 1);

    assert!(ExtensionCacheSelector::All.matches(&plans));
    assert!(ExtensionCacheSelector::Family {
        family_id: FAMILY_A,
    }
    .matches(&buffers));
    assert!(!ExtensionCacheSelector::Family {
        family_id: FAMILY_A,
    }
    .matches(&other_family));
    assert!(ExtensionCacheSelector::Cache {
        family_id: FAMILY_A,
        cache_name: PLANS,
    }
    .matches(&plans));
    assert!(!ExtensionCacheSelector::Cache {
        family_id: FAMILY_A,
        cache_name: PLANS,
    }
    .matches(&buffers));
}

#[test]
fn store_put_get_get_mut_and_stats_are_typed() {
    let mut store = ExtensionCacheStore::new();
    let plan = key(FAMILY_A, PLANS, 7);
    let buffer = key(FAMILY_A, BUFFERS, 3);

    assert!(store.is_empty());
    assert_eq!(store.limits(), ExtensionCacheLimits::default());
    store.put(plan, String::from("plan-a"), 32);
    store.put(buffer, vec![1_usize, 2, 3], 24);

    assert_eq!(store.len(), 2);
    assert_eq!(
        store.get::<String>(&plan).map(String::as_str),
        Some("plan-a")
    );
    assert!(store.get::<Vec<usize>>(&plan).is_none());
    store.get_mut::<Vec<usize>>(&buffer).unwrap().push(4);
    assert_eq!(store.get::<Vec<usize>>(&buffer).unwrap(), &[1, 2, 3, 4]);

    let family_stats = store.stats(ExtensionCacheSelector::Family {
        family_id: FAMILY_A,
    });
    assert_eq!(family_stats.entries, 2);
    assert_eq!(family_stats.retained_bytes, 56);

    let cache_stats = store.stats(ExtensionCacheSelector::Cache {
        family_id: FAMILY_A,
        cache_name: PLANS,
    });
    assert_eq!(cache_stats.entries, 1);
    assert_eq!(cache_stats.retained_bytes, 32);
}

#[test]
fn dynamic_retained_bytes_follow_mutated_cache_entries() {
    let mut store = ExtensionCacheStore::new();
    let buffers = key(FAMILY_A, BUFFERS, 9);

    store.put_with_retained_bytes(buffers, Vec::<usize>::with_capacity(2), |values| {
        values.capacity() * std::mem::size_of::<usize>()
    });
    assert_eq!(
        store.stats(ExtensionCacheSelector::All).retained_bytes,
        2 * std::mem::size_of::<usize>()
    );

    let values = store.get_mut::<Vec<usize>>(&buffers).unwrap();
    values.reserve_exact(8);
    let retained_capacity = values.capacity();

    assert_eq!(
        store.stats(ExtensionCacheSelector::All).retained_bytes,
        retained_capacity * std::mem::size_of::<usize>()
    );
}

#[test]
fn store_stats_saturate_retained_bytes() {
    let mut store = ExtensionCacheStore::with_limits(limits_with_bytes(4, usize::MAX));
    store.put(key(FAMILY_A, PLANS, 1), 1_u64, usize::MAX);
    store.put(key(FAMILY_A, PLANS, 2), 2_u64, usize::MAX);

    assert_eq!(
        store.stats(ExtensionCacheSelector::All).retained_bytes,
        usize::MAX
    );
}

#[test]
fn store_evicts_lru_entries_by_retained_byte_limit() {
    let mut store = ExtensionCacheStore::with_limits(limits_with_bytes(8, 64));
    let first = key(FAMILY_A, PLANS, 1);
    let second = key(FAMILY_A, PLANS, 2);

    assert_eq!(store.limits().max_retained_bytes().unwrap().get(), 64);

    store.put(first, 1_u64, 40);
    store.put(second, 2_u64, 40);

    assert!(store.get::<u64>(&first).is_none());
    assert_eq!(store.get::<u64>(&second), Some(&2));

    let stats = store.stats(ExtensionCacheSelector::All);
    assert_eq!(stats.entries, 1);
    assert_eq!(stats.retained_bytes, 40);
    assert_eq!(stats.evictions, 1);
}

#[test]
fn store_stats_track_hits_misses_evictions_and_clears() {
    let mut store = ExtensionCacheStore::with_limits(limits(2));
    let first = key(FAMILY_A, PLANS, 1);
    let second = key(FAMILY_A, PLANS, 2);
    let third = key(FAMILY_A, PLANS, 3);

    assert!(store.get::<u64>(&first).is_none());
    store.put(first, 1_u64, 8);
    store.put(second, 2_u64, 8);
    assert_eq!(store.get::<u64>(&first), Some(&1));
    assert!(store.get::<String>(&first).is_none());
    store.put(third, 3_u64, 8);

    let stats = store.stats(ExtensionCacheSelector::All);
    assert_eq!(stats.entries, 2);
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.misses, 2);
    assert_eq!(stats.evictions, 1);
    assert_eq!(stats.clears, 0);

    store.clear();
    let stats = store.stats(ExtensionCacheSelector::All);
    assert_eq!(stats.entries, 0);
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.misses, 2);
    assert_eq!(stats.evictions, 1);
    assert_eq!(stats.clears, 1);
}

#[test]
fn store_stats_scope_events_to_selected_family_and_cache() {
    let mut store = ExtensionCacheStore::with_limits(limits(2));
    let a_plan = key(FAMILY_A, PLANS, 1);
    let a_buffer = key(FAMILY_A, BUFFERS, 1);
    let b_plan = key(FAMILY_B, PLANS, 1);

    store.put(a_plan, 1_u64, 8);
    store.put(a_buffer, 2_u64, 16);
    assert_eq!(store.get::<u64>(&a_plan), Some(&1));
    assert!(store.get::<u64>(&b_plan).is_none());
    assert!(store.get::<String>(&a_buffer).is_none());
    store.put(b_plan, 3_u64, 32);

    let all_stats = store.stats(ExtensionCacheSelector::All);
    assert_eq!(all_stats.entries, 2);
    assert_eq!(all_stats.hits, 1);
    assert_eq!(all_stats.misses, 2);
    assert_eq!(all_stats.evictions, 1);

    let family_a_stats = store.stats(ExtensionCacheSelector::Family {
        family_id: FAMILY_A,
    });
    assert_eq!(family_a_stats.entries, 1);
    assert_eq!(family_a_stats.retained_bytes, 16);
    assert_eq!(family_a_stats.hits, 1);
    assert_eq!(family_a_stats.misses, 1);
    assert_eq!(family_a_stats.evictions, 1);

    let family_b_stats = store.stats(ExtensionCacheSelector::Family {
        family_id: FAMILY_B,
    });
    assert_eq!(family_b_stats.entries, 1);
    assert_eq!(family_b_stats.retained_bytes, 32);
    assert_eq!(family_b_stats.hits, 0);
    assert_eq!(family_b_stats.misses, 1);
    assert_eq!(family_b_stats.evictions, 0);

    let a_plan_stats = store.stats(ExtensionCacheSelector::Cache {
        family_id: FAMILY_A,
        cache_name: PLANS,
    });
    assert_eq!(a_plan_stats.entries, 0);
    assert_eq!(a_plan_stats.hits, 1);
    assert_eq!(a_plan_stats.misses, 0);
    assert_eq!(a_plan_stats.evictions, 1);

    let a_buffer_stats = store.stats(ExtensionCacheSelector::Cache {
        family_id: FAMILY_A,
        cache_name: BUFFERS,
    });
    assert_eq!(a_buffer_stats.entries, 1);
    assert_eq!(a_buffer_stats.hits, 0);
    assert_eq!(a_buffer_stats.misses, 1);
    assert_eq!(a_buffer_stats.evictions, 0);

    store.clear_selected(ExtensionCacheSelector::Family {
        family_id: FAMILY_A,
    });
    assert_eq!(
        store
            .stats(ExtensionCacheSelector::Family {
                family_id: FAMILY_A,
            })
            .clears,
        1
    );
    assert_eq!(
        store
            .stats(ExtensionCacheSelector::Family {
                family_id: FAMILY_B,
            })
            .clears,
        0
    );

    let fresh_cache = key(FAMILY_A, BUFFERS, 99);
    store.put(fresh_cache, 99_u64, 8);
    store.clear_selected(ExtensionCacheSelector::Family {
        family_id: FAMILY_A,
    });
    assert_eq!(
        store
            .stats(ExtensionCacheSelector::Cache {
                family_id: FAMILY_A,
                cache_name: BUFFERS,
            })
            .clears,
        2
    );
}

#[test]
fn clear_selected_removes_only_matching_entries() {
    let mut store = ExtensionCacheStore::new();
    let a_plan = key(FAMILY_A, PLANS, 1);
    let a_buffer = key(FAMILY_A, BUFFERS, 1);
    let b_plan = key(FAMILY_B, PLANS, 1);
    store.put(a_plan, 1_u64, 8);
    store.put(a_buffer, 2_u64, 8);
    store.put(b_plan, 3_u64, 8);

    store.clear_selected(ExtensionCacheSelector::Cache {
        family_id: FAMILY_A,
        cache_name: PLANS,
    });
    assert!(store.get::<u64>(&a_plan).is_none());
    assert_eq!(store.get::<u64>(&a_buffer), Some(&2));
    assert_eq!(store.get::<u64>(&b_plan), Some(&3));

    store.clear_selected(ExtensionCacheSelector::Family {
        family_id: FAMILY_A,
    });
    assert!(store.get::<u64>(&a_buffer).is_none());
    assert_eq!(store.get::<u64>(&b_plan), Some(&3));

    store.clear_selected(ExtensionCacheSelector::All);
    assert!(store.is_empty());
}

#[test]
fn store_limits_evict_least_recently_used_entries() {
    let mut store = ExtensionCacheStore::with_limits(limits(2));
    let first = key(FAMILY_A, PLANS, 1);
    let second = key(FAMILY_A, PLANS, 2);
    let third = key(FAMILY_A, PLANS, 3);

    store.put(first, 1_u64, 8);
    store.put(second, 2_u64, 8);
    assert_eq!(store.get::<u64>(&first), Some(&1));
    store.put(third, 3_u64, 8);

    assert_eq!(store.len(), 2);
    assert_eq!(store.get::<u64>(&first), Some(&1));
    assert!(store.get::<u64>(&second).is_none());
    assert_eq!(store.get::<u64>(&third), Some(&3));

    store.set_limits(limits(1));
    assert_eq!(store.limits().max_entries().get(), 1);
    assert_eq!(store.len(), 1);
    store.clear();
    assert!(store.is_empty());
}

#[test]
fn over_limit_insertion_is_reported_and_counted() {
    let mut store = ExtensionCacheStore::with_limits(limits_with_bytes(4, 64));
    let kept = key(FAMILY_A, PLANS, 1);
    let too_large = key(FAMILY_A, PLANS, 2);
    let dynamic_too_large = key(FAMILY_A, PLANS, 3);

    assert!(store.put(kept, 1_u64, 32));
    assert!(!store.put(too_large, 2_u64, 65));
    assert_eq!(store.over_limit_insertions(), 1);
    assert!(store.get::<u64>(&too_large).is_none());
    assert_eq!(
        store.get::<u64>(&kept),
        Some(&1),
        "an over-limit insertion does not evict retained entries"
    );

    assert!(!store.put(kept, 99_u64, 65));
    assert_eq!(
        store.get::<u64>(&kept),
        Some(&1),
        "an over-limit replacement leaves the existing entry unchanged"
    );
    assert_eq!(store.over_limit_insertions(), 2);
    let stats = store.stats(ExtensionCacheSelector::All);
    assert_eq!(stats.entries, 1);
    assert_eq!(stats.retained_bytes, 32);
    assert_eq!(stats.evictions, 2);

    assert!(!store.put_with_retained_bytes(dynamic_too_large, vec![0_u8; 65], Vec::len));
    assert_eq!(store.over_limit_insertions(), 3);
    assert_eq!(
        store.stats(ExtensionCacheSelector::All).evictions,
        3,
        "each dropped insertion is counted as an eviction"
    );
    assert!(store.get::<Vec<u8>>(&dynamic_too_large).is_none());

    let at_limit = key(FAMILY_A, PLANS, 4);
    assert!(
        store.put(at_limit, 4_u64, 64),
        "an entry exactly at the byte limit is retained"
    );
    assert_eq!(store.over_limit_insertions(), 3);
    assert_eq!(store.len(), 1);
    assert_eq!(store.get::<u64>(&at_limit), Some(&4));
}

#[test]
fn shrinking_the_byte_limit_evicts_immediately() {
    let mut store = ExtensionCacheStore::with_limits(limits_with_bytes(4, 128));
    let first = key(FAMILY_A, PLANS, 1);
    let second = key(FAMILY_A, PLANS, 2);
    assert!(store.put(first, 1_u64, 64));
    assert!(store.put(second, 2_u64, 64));

    store.set_limits(limits_with_bytes(4, 64));

    assert_eq!(store.limits().max_retained_bytes().unwrap().get(), 64);
    assert_eq!(store.len(), 1);
    assert_eq!(store.stats(ExtensionCacheSelector::All).retained_bytes, 64);
    assert!(store.get::<u64>(&first).is_none());
    assert_eq!(store.get::<u64>(&second), Some(&2));
}

#[test]
fn dynamic_insertion_samples_retained_bytes_once_at_admission() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    // Case 1: callback reports 64 at admission and 65 on later calls under a
    // 64-byte limit; a 0-byte unrelated entry and the inserted entry both stay.
    let mut store = ExtensionCacheStore::with_limits(limits_with_bytes(4, 64));
    let unrelated = key(FAMILY_A, PLANS, 1);
    let growing = key(FAMILY_A, PLANS, 2);

    assert!(store.put(unrelated, 1_u64, 0));

    let calls = Arc::new(AtomicUsize::new(0));
    let calls_in_cb = Arc::clone(&calls);
    assert!(
        store.put_with_retained_bytes(growing, 2_u64, move |_| {
            if calls_in_cb.fetch_add(1, Ordering::Relaxed) == 0 {
                64
            } else {
                65
            }
        }),
        "an entry reporting 64 bytes at admission fits a 64-byte limit"
    );
    assert_eq!(
        calls.load(Ordering::Relaxed),
        1,
        "insertion must sample the dynamic size callback exactly once"
    );
    assert_eq!(
        store.get::<u64>(&unrelated),
        Some(&1),
        "changing callback output after admission must not evict unrelated entries"
    );
    assert_eq!(
        store.get::<u64>(&growing),
        Some(&2),
        "changing callback output after admission must not self-evict the inserted entry"
    );
    assert_eq!(store.over_limit_insertions(), 0);
    assert_eq!(store.stats(ExtensionCacheSelector::All).evictions, 0);

    // Case 2: even when eviction runs to make room for the 64-byte admission
    // sample, the callback is not re-sampled and the new entry is not evicted.
    let mut evict_store = ExtensionCacheStore::with_limits(limits_with_bytes(4, 64));
    let displaced = key(FAMILY_A, PLANS, 3);
    let fitted = key(FAMILY_A, PLANS, 4);
    assert!(evict_store.put(displaced, 3_u64, 32));

    let evict_calls = Arc::new(AtomicUsize::new(0));
    let evict_calls_in_cb = Arc::clone(&evict_calls);
    assert!(
        evict_store.put_with_retained_bytes(fitted, 4_u64, move |_| {
            if evict_calls_in_cb.fetch_add(1, Ordering::Relaxed) == 0 {
                64
            } else {
                65
            }
        }),
        "evicting older entries to fit the 64-byte sample retains the new entry"
    );
    assert_eq!(evict_calls.load(Ordering::Relaxed), 1);
    assert!(evict_store.get::<u64>(&displaced).is_none());
    assert_eq!(evict_store.get::<u64>(&fitted), Some(&4));
    assert_eq!(evict_store.len(), 1);
    assert_eq!(evict_store.stats(ExtensionCacheSelector::All).evictions, 1);

    // Case 3: an entry reporting 65 bytes at admission under a 64-byte limit is
    // rejected; unrelated entries and an existing same-key entry both survive.
    let mut reject_store = ExtensionCacheStore::with_limits(limits_with_bytes(4, 64));
    let kept_unrelated = key(FAMILY_A, PLANS, 10);
    let same_key = key(FAMILY_A, PLANS, 11);
    assert!(reject_store.put(kept_unrelated, 10_u64, 16));
    assert!(reject_store.put(same_key, 11_u64, 16));

    let reject_calls = Arc::new(AtomicUsize::new(0));
    let reject_calls_in_cb = Arc::clone(&reject_calls);
    assert!(
        !reject_store.put_with_retained_bytes(same_key, 99_u64, move |_| {
            if reject_calls_in_cb.fetch_add(1, Ordering::Relaxed) == 0 {
                65
            } else {
                64
            }
        }),
        "an entry reporting 65 bytes at admission must be rejected under a 64-byte limit"
    );
    assert_eq!(reject_calls.load(Ordering::Relaxed), 1);
    assert_eq!(reject_store.over_limit_insertions(), 1);
    assert_eq!(
        reject_store.get::<u64>(&kept_unrelated),
        Some(&10),
        "a rejected dynamic insertion must preserve unrelated entries"
    );
    assert_eq!(
        reject_store.get::<u64>(&same_key),
        Some(&11),
        "a rejected dynamic insertion must preserve the existing same-key entry"
    );
    let stats = reject_store.stats(ExtensionCacheSelector::All);
    assert_eq!(stats.entries, 2);
    assert_eq!(stats.retained_bytes, 32);
    assert_eq!(stats.evictions, 1);
}

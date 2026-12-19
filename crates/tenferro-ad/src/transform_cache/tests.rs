use super::*;

#[test]
fn with_max_retained_bytes_returns_new_limits_and_keeps_the_copied_original() {
    let original = AdTransformCacheLimits::default();
    let before = original.max_retained_bytes().unwrap().get();
    let updated = original.with_max_retained_bytes(NonZeroUsize::new(1234).unwrap());
    assert_eq!(updated.max_retained_bytes().unwrap().get(), 1234);
    assert_eq!(updated.max_entries(), original.max_entries());
    assert_eq!(original.max_retained_bytes().unwrap().get(), before);
}

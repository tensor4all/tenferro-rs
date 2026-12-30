use std::{any::Any, sync::Arc};

use super::{Erased, Shared};
use crate::engine::Device;

#[test]
fn a_shared_value_is_found_only_under_its_own_type() {
    let value = Arc::new((4_usize, true));
    let erased = Shared::shared(value.clone());
    assert_eq!(erased.downcast_ref::<(usize, bool)>(), Some(&(4, true)));
    // Same size and layout, but another type.
    assert!(erased.downcast_ref::<(usize, u8)>().is_none());
    assert!(erased.downcast::<(usize, u8)>().is_none());
    let again = erased.downcast::<(usize, bool)>();
    assert!(again.is_some_and(|again| Arc::ptr_eq(&again, &value)));
}

#[test]
fn clones_share_the_value_and_keep_its_type() {
    let first = Shared::shared(Arc::new(String::from("plan")));
    let second = first.clone();
    assert!(first.ptr_eq(&second));
    assert!(!first.ptr_eq(&Shared::shared(Arc::new(String::from("plan")))));
    drop(first);
    assert_eq!(second.downcast_ref::<String>().unwrap(), "plan");
}

#[test]
fn a_vector_can_change_in_place() {
    let mut erased = Erased::<Box<dyn Any + Send>>::empty_vec::<u32>();
    assert!(erased.downcast_mut::<Vec<i32>>().is_none());
    erased.downcast_mut::<Vec<u32>>().unwrap().extend([1, 2]);
    assert_eq!(erased.downcast_ref::<Vec<u32>>().unwrap(), &[1, 2]);
}

#[test]
fn values_without_a_size_are_told_apart() {
    struct Host;
    impl Device for Host {}
    struct Other;
    impl Device for Other {}
    let mut erased = Erased::device(Host);
    assert!(erased.is::<Host>() && !erased.is::<Other>());
    assert!(erased.downcast_ref::<Host>().is_some());
    assert!(erased.downcast_ref::<Other>().is_none());
    assert!(erased.get_mut().recover().is_ok());
    assert!(format!("{erased:?}").starts_with("Erased"));
}

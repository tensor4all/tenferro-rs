use super::*;
use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    rc::Rc,
};

#[test]
fn values_survive_the_spill_and_drop_once() {
    let witness = Rc::new(());
    // Inline, exactly full, just spilled and grown on the heap.
    for count in 0..=7 {
        for moved_out in [false, true] {
            let mut values = InlineVec::<(usize, Rc<()>), 2>::new();
            for i in 0..count {
                assert_eq!(values.push((i, witness.clone())).0, i);
                assert_eq!(values.len(), i + 1);
            }
            if let Some(last) = values.last_mut() {
                last.0 += 9;
            }
            let expected: Vec<_> = (0..count)
                .map(|i| if i + 1 == count { i + 9 } else { i })
                .collect();
            assert_eq!(values.iter().map(|v| v.0).collect::<Vec<_>>(), expected);
            assert_eq!(Rc::strong_count(&witness), count + 1);
            if moved_out {
                let values = values.into_vec();
                assert_eq!(values.iter().map(|v| v.0).collect::<Vec<_>>(), expected);
                assert_eq!(Rc::strong_count(&witness), count + 1);
            } else {
                drop(values);
            }
            assert_eq!(Rc::strong_count(&witness), 1);
        }
    }
}

#[test]
fn a_panic_while_a_value_is_made_leaves_the_others_counted_once() {
    let witness = Rc::new(());
    for count in 0..=4 {
        let mut values = InlineVec::<Rc<()>, 2>::new();
        for _ in 0..count {
            values.push(witness.clone());
        }
        let made = catch_unwind(AssertUnwindSafe(|| {
            values.push_with(|| panic!("no value"));
        }));
        assert!(made.is_err());
        assert_eq!(
            (values.len(), Rc::strong_count(&witness)),
            (count, count + 1)
        );
        drop(values);
        assert_eq!(Rc::strong_count(&witness), 1);
    }
}

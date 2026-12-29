use super::*;
use std::rc::Rc;

#[test]
fn values_survive_the_spill_and_drop_once() {
    let witness = Rc::new(());
    let mut values = InlineVec::<(usize, Rc<()>), 2>::new();
    for i in 0..5 {
        values.push((i, witness.clone()));
        assert_eq!(values.len(), i + 1);
    }
    values[4].0 = 9;
    assert_eq!(
        values.iter().map(|v| v.0).collect::<Vec<_>>(),
        [0, 1, 2, 3, 9]
    );
    assert_eq!(values.pop().unwrap().0, 9);
    assert_eq!(Rc::strong_count(&witness), 5);
    while values.pop().is_some() {}
    values.push((7, witness.clone()));
    assert_eq!(values[0].0, 7);
    drop(values);
    assert_eq!(Rc::strong_count(&witness), 1);
}

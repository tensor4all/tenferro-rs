use tenferro_core::op::{Dim, GuardKind, Shapes};

#[test]
fn dim_arithmetic_checks_overflow_underflow_and_division_by_zero() {
    let mut shapes = Shapes::new();
    let two = Dim::new(2);
    let three = Dim::new(3);
    assert_eq!(shapes.add(two, three).unwrap(), Dim::new(5));
    assert_eq!(shapes.sub(three, two).unwrap(), Dim::new(1));
    assert_eq!(shapes.mul(two, three).unwrap(), Dim::new(6));
    assert_eq!(shapes.floor_div(Dim::new(7), three).unwrap(), two);
    assert_eq!(shapes.min(two, three).unwrap(), two);
    assert_eq!(shapes.max(two, three).unwrap(), three);

    assert!(shapes.add(Dim::new(usize::MAX), Dim::new(1)).is_err());
    assert!(shapes.sub(Dim::new(1), Dim::new(2)).is_err());
    assert!(shapes.mul(Dim::new(usize::MAX), Dim::new(2)).is_err());
    assert!(shapes.floor_div(Dim::new(1), Dim::new(0)).is_err());
    let symbol = shapes.symbolic().unwrap();
    assert!(shapes.floor_div(symbol, Dim::new(0)).is_err());
}

#[test]
fn symbolic_guards_are_recorded_and_foreign_handles_are_rejected() {
    let mut shapes = Shapes::new();
    let a = shapes.symbolic().unwrap();
    let b = shapes.symbolic().unwrap();
    let sum = shapes.add(a, b).unwrap();
    assert!(sum.concrete().is_none());
    shapes.same(a, a).unwrap();
    shapes.at_least(a, b).unwrap();
    assert_eq!(shapes.guards().len(), 2);
    assert_eq!(shapes.guards()[0].kind, GuardKind::Same);
    assert_eq!(shapes.guards()[1].kind, GuardKind::AtLeast);

    assert!(shapes.same(Dim::new(2), Dim::new(3)).is_err());
    assert!(shapes.at_least(Dim::new(2), Dim::new(3)).is_err());

    let mut other = Shapes::new();
    let foreign = other.symbolic().unwrap();
    assert!(shapes.add(a, foreign).is_err());
    assert!(shapes.same(a, foreign).is_err());
    assert!(shapes.at_least(foreign, a).is_err());
    assert_eq!(Dim::new(4).concrete(), Some(4));
}

#[test]
fn expressions_and_guards_are_evaluated_for_bound_inputs() {
    let mut shapes = Shapes::new();
    let (a, b) = (shapes.symbolic().unwrap(), shapes.symbolic().unwrap());
    let sum = shapes.add(a, b).unwrap();
    let area = shapes.product(&[sum, b, Dim::new(2)]).unwrap();
    let rest = shapes.sub(a, b).unwrap();
    let ratio = shapes.floor_div(a, b).unwrap();
    let (low, high) = (shapes.min(a, b).unwrap(), shapes.max(a, b).unwrap());
    shapes.at_least(a, Dim::new(1)).unwrap();
    shapes.same(sum, Dim::new(9)).unwrap();

    let bound = shapes.bind(&[7, 2]).unwrap();
    let values = [sum, area, rest, ratio, low, high, Dim::new(4)];
    let expected = [9, 36, 5, 3, 2, 7, 4];
    assert_eq!(values.map(|dim| bound.extent(dim).unwrap()), expected);

    // A failed guard, a wrong number of inputs.
    assert!(shapes.bind(&[7, 3]).is_err());
    assert!(shapes.bind(&[7]).is_err());
    // An expression that fails for these inputs fails only where it is used.
    let bound = shapes.bind(&[2, 7]).unwrap();
    assert!(bound.extent(rest).is_err());
    assert_eq!(bound.extent(ratio).unwrap(), 0);
    let mut other = Shapes::new();
    assert!(bound.extent(other.symbolic().unwrap()).is_err());
}

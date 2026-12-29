use tenferro_core::op::{Dim, GuardKind, Shapes};

#[test]
fn dim_arithmetic_checks_overflow_underflow_and_division_by_zero() {
    let mut shapes = Shapes::new();
    let two = shapes.dim(2);
    let three = shapes.dim(3);
    assert_eq!(shapes.add(two, three).unwrap(), shapes.dim(5));
    assert_eq!(shapes.sub(three, two).unwrap(), shapes.dim(1));
    assert_eq!(shapes.mul(two, three).unwrap(), shapes.dim(6));
    assert_eq!(shapes.floor_div(shapes.dim(7), three).unwrap(), two);
    assert_eq!(shapes.min(two, three).unwrap(), two);
    assert_eq!(shapes.max(two, three).unwrap(), three);

    assert!(shapes.add(shapes.dim(usize::MAX), shapes.dim(1)).is_err());
    assert!(shapes.sub(shapes.dim(1), shapes.dim(2)).is_err());
    assert!(shapes.mul(shapes.dim(usize::MAX), shapes.dim(2)).is_err());
    assert!(shapes.floor_div(shapes.dim(1), shapes.dim(0)).is_err());
    let symbol = shapes.symbolic();
    assert!(shapes.floor_div(symbol, shapes.dim(0)).is_err());
}

#[test]
fn symbolic_guards_are_recorded_and_foreign_handles_are_rejected() {
    let mut shapes = Shapes::new();
    let a = shapes.symbolic();
    let b = shapes.symbolic();
    let sum = shapes.add(a, b).unwrap();
    assert!(sum.concrete().is_none());
    shapes.same(a, a).unwrap();
    shapes.at_least(a, b).unwrap();
    assert_eq!(shapes.guards().len(), 2);
    assert_eq!(shapes.guards()[0].kind, GuardKind::Same);
    assert_eq!(shapes.guards()[1].kind, GuardKind::AtLeast);

    assert!(shapes.same(shapes.dim(2), shapes.dim(3)).is_err());
    assert!(shapes.at_least(shapes.dim(2), shapes.dim(3)).is_err());

    let mut other = Shapes::new();
    let foreign = other.symbolic();
    assert!(shapes.add(a, foreign).is_err());
    assert!(shapes.same(a, foreign).is_err());
    assert!(shapes.at_least(foreign, a).is_err());
    assert_eq!(Dim::Concrete(4).concrete(), Some(4));
}

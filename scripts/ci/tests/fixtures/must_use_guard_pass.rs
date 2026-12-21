#![deny(unused_must_use, let_underscore_drop)]

pub struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {}
}

#[must_use = "keep the guard alive or drop it explicitly"]
pub fn guard() -> Guard {
    Guard
}

#[must_use = "use the returned value"]
pub fn scalar() -> u32 {
    7
}

pub fn good() {
    let held = guard();
    drop(held);
    drop(guard());
    let _ = scalar();
    let value = scalar();
    assert_eq!(value, 7);
}

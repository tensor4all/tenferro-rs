#![deny(unused_must_use, let_underscore_drop)]

pub struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {}
}

#[must_use = "keep the guard alive or drop it explicitly"]
pub fn guard() -> Guard {
    Guard
}

pub fn bad() {
    guard();
    let _ = guard();
}

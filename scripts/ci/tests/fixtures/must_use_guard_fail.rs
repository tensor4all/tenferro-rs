#![deny(unused_must_use, let_underscore_drop)]

struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {}
}

#[must_use = "keep the guard alive or drop it explicitly"]
fn guard() -> Guard {
    Guard
}

fn bad() {
    guard();
    let _ = guard();
}

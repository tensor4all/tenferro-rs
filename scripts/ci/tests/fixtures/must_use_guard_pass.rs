#![deny(unused_must_use, let_underscore_drop)]

struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {}
}

#[must_use = "keep the guard alive or drop it explicitly"]
fn guard() -> Guard {
    Guard
}

#[must_use = "use the returned value"]
fn scalar() -> u32 {
    7
}

fn good() {
    let guard = guard();
    drop(guard);
    drop(guard());
    let _ = scalar();
    let value = scalar();
    assert_eq!(value, 7);
}

#![deny(unused_must_use)]

use tenferro_ad::EagerRuntime;

fn discarded(ctx: &EagerRuntime) {
    ctx.no_grad();
    ctx.capture_trace();
}

fn main() {
    let _ = discarded;
}

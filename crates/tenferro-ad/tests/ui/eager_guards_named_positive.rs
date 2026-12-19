#![deny(unused_must_use)]

use tenferro_ad::EagerRuntime;

fn kept(ctx: &EagerRuntime) {
    let guard = ctx.no_grad();
    let capture = ctx.capture_trace();
    drop(guard);
    drop(capture);
}

fn main() {
    let _ = kept;
}

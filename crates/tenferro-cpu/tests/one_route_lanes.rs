//! tenferro creates no threads (E4). The counter covers the whole process, so
//! this is the only test of its binary.

use tenferro_cpu::one_route::{engine, CpuEngineExt};

#[test]
fn splitting_an_engine_creates_no_threads() {
    let pool = threadteam::Pool::builder().threads(4).build().unwrap();
    let mut engine = engine(pool);
    assert_eq!(engine.threads(), 4);
    let workers = threadteam::spawned_workers();
    assert!(workers > 0);
    for shares in [&[1, 1, 1, 1][..], &[2, 2], &[4], &[1]] {
        let widths = engine.with_lanes(shares, |_, lane| {
            let inner = vec![1; lane.threads()];
            lane.with_lanes(&inner, |_, inner| inner.threads())
                .unwrap()
                .len()
        });
        assert_eq!(widths.unwrap(), shares);
    }
    assert_eq!(threadteam::spawned_workers(), workers);
}

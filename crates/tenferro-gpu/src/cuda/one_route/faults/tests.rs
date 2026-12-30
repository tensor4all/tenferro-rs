use super::*;

#[test]
fn an_armed_failure_replaces_so_many_proofs_and_no_more() {
    let mut faults = Faults {
        proofs: 2,
        cause: "event is lost".into(),
        ..Faults::default()
    };
    for _ in 0..2 {
        let error = faults.proof().unwrap().to_string();
        assert!(error.ends_with("event is lost"), "{error}");
    }
    assert!(faults.proof().is_none());
    assert!(faults.proof().is_none());
}

#[test]
fn a_watch_sees_the_quarantine_without_the_engine() {
    let retirement = Retirement::new();
    let watch = QuarantineWatch(Arc::clone(&retirement));
    drop(retirement);
    assert_eq!(watch.read(), (0, 0));
    assert_eq!(format!("{watch:?}"), "QuarantineWatch((0, 0))");
}

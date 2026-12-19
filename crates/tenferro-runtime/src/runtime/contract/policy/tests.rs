use super::*;

#[test]
fn chained_prepare_settings_survive_subsequent_setters() {
    let placement = ProgramPlacementConstraint::any();
    let options = PrepareOptions::new()
        .with_placement(placement.clone())
        .with_hard_workspace_limit_bytes(Some(64))
        .with_planning_seed(7)
        .with_cache_in_flight(CacheInFlightBehavior::Refuse);
    assert_eq!(options.placement(), Some(&placement));
    assert_eq!(options.hard_workspace_limit_bytes(), Some(64));
    assert_eq!(options.planning_seed(), Some(7));
    assert_eq!(options.cache_in_flight(), CacheInFlightBehavior::Refuse);
}

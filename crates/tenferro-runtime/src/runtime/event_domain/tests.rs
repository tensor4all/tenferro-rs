use std::num::NonZeroU64;

use super::*;
use crate::{RegistrationIdentity, RuntimeEpoch, RuntimeId};

fn test_domain() -> EventDomainId {
    EventDomainId::runtime_created_for_test(
        RuntimeId::from_nonzero(NonZeroU64::MIN),
        RuntimeEpoch::from_nonzero(NonZeroU64::MIN),
        RegistrationIdentity::new(NonZeroU64::MIN, NonZeroU64::MIN),
    )
}

#[test]
fn immediate_completion_as_any_exposes_the_completion_object() -> crate::Result<()> {
    let domain = test_domain();
    let mut run = ImmediateEventDomainDriver::new().begin_run(domain)?;
    let mut launch = || Ok(());
    let completion = run.enqueue(&[], &mut launch)?;

    assert_eq!(completion.origin(), domain);
    assert!(completion.as_any().is::<ReadyEventToken>());
    assert_eq!(
        Arc::as_ptr(&completion).cast::<()>(),
        std::ptr::from_ref(completion.as_any()).cast::<()>(),
        "as_any must expose the completion token itself"
    );
    Ok(())
}

#[test]
fn coalesced_runs_of_one_driver_share_its_ready_token() -> crate::Result<()> {
    let domain = test_domain();
    let driver = ImmediateEventDomainDriver::new();
    let mut tokens = Vec::new();
    for _ in 0..2 {
        let mut run = driver.begin_run(domain)?;
        assert!(run.enable_single_domain_coalescing());
        let mut launch = || Ok(());
        tokens.push(run.enqueue(&[], &mut launch)?);
        tokens.push(run.enqueue(&[], &mut launch)?);
    }
    assert!(
        tokens
            .windows(2)
            .all(|pair| Arc::ptr_eq(&pair[0], &pair[1])),
        "every coalesced completion of one driver is the driver's token"
    );
    Ok(())
}

#[test]
fn uncoalesced_run_still_gets_a_fresh_token_per_launch() -> crate::Result<()> {
    let domain = test_domain();
    let mut run = ImmediateEventDomainDriver::new().begin_run(domain)?;
    let mut launch = || Ok(());
    let first = run.enqueue(&[], &mut launch)?;
    let second = run.enqueue(&[], &mut launch)?;
    assert!(!Arc::ptr_eq(&first, &second));
    Ok(())
}

#[test]
fn second_domain_on_one_driver_keeps_its_own_origin() -> crate::Result<()> {
    let first = test_domain();
    let second = EventDomainId::runtime_created_for_test(
        RuntimeId::from_nonzero(NonZeroU64::MIN),
        RuntimeEpoch::from_nonzero(NonZeroU64::MIN),
        RegistrationIdentity::new(NonZeroU64::MIN, NonZeroU64::new(2).expect("nonzero")),
    );
    assert_ne!(first, second);
    let driver = ImmediateEventDomainDriver::new();
    drop(driver.begin_run(first)?);
    let mut run = driver.begin_run(second)?;
    assert!(run.enable_single_domain_coalescing());
    let mut launch = || Ok(());
    let token = run.enqueue(&[], &mut launch)?;
    assert_eq!(
        token.origin(),
        second,
        "the cached token belongs to `first`"
    );
    Ok(())
}

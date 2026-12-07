use std::fmt::Debug;
use std::hash::Hash;

use super::super::{IdentityKind, ProviderDeviceIdentity, ProviderId};

#[test]
fn provider_device_identity_validates_and_is_ordered_and_hashable() {
    fn assert_runtime_control_plane_traits<T: Clone + Debug + Eq + Hash + Ord>() {}

    assert_runtime_control_plane_traits::<ProviderId>();
    assert_runtime_control_plane_traits::<ProviderDeviceIdentity>();

    let provider = ProviderId::new("tenferro.test.provider").unwrap();
    let first = ProviderDeviceIdentity::new(provider.clone(), "device-a").unwrap();
    let second = ProviderDeviceIdentity::new(provider.clone(), "device-b").unwrap();

    assert_eq!(first.provider_id(), &provider);
    assert_eq!(first.target_identity(), "device-a");
    assert!(first < second);
    assert_ne!(
        first,
        ProviderDeviceIdentity::new(provider, "device-a/other").unwrap()
    );
    assert_eq!(
        ProviderId::new("not-namespaced").unwrap_err().kind(),
        IdentityKind::Provider
    );
    assert_eq!(
        ProviderDeviceIdentity::new(ProviderId::new("tenferro.test.provider").unwrap(), "",)
            .unwrap_err()
            .kind(),
        IdentityKind::ProviderTarget
    );
    for target in [
        "device 0",
        "device\n0",
        "device\t0",
        "device\u{200b}0",
        "デバイス-0",
    ] {
        assert_eq!(
            ProviderDeviceIdentity::new(
                ProviderId::new("tenferro.test.provider").unwrap(),
                target,
            )
            .unwrap_err()
            .kind(),
            IdentityKind::ProviderTarget,
            "target {target:?} must remain diagnostic-safe"
        );
    }
}

//! The vendor selection asked of the real machine (no fake probe): what this host's CUDA and ROCm
//! stacks report, and that the decision is consistent with the findings.
//!
//! Needs neither a CUDA nor a ROCm installation to pass: on a machine with neither, both vendors are
//! `Unavailable` and the selection has no provider. What it checks is the shape of the decision, and
//! it prints the decision so a CI log or a terminal shows what was chosen and why.
#![cfg(any(feature = "cuda", feature = "rocm"))]

use tenferro_linalg::gpu_provider::{select, Availability, Probe, Request, SystemProbe, Vendor};

#[test]
fn system_selection_is_consistent_with_what_each_vendor_reports() {
    for vendor in Vendor::ALL {
        let built = match vendor {
            Vendor::Cuda => cfg!(feature = "cuda"),
            Vendor::Rocm => cfg!(feature = "rocm"),
        };
        let found = SystemProbe.probe(vendor);
        // Not built is a build fact, answered without consulting the machine; built is a run-time
        // fact and is never `NotBuilt`.
        assert_eq!(
            found == Availability::NotBuilt,
            !built,
            "{vendor}: {found:?}"
        );

        let named = select(&SystemProbe, Request::Vendor(vendor));
        assert_eq!(named.chosen.is_some(), found.is_available(), "{named}");
        assert!(named.chosen.is_none() || named.chosen == Some(vendor));
        println!("[{vendor}] {named}");
    }

    let any = select(&SystemProbe, Request::Any);
    println!("[any]  {any}");
    let first_available = Vendor::ALL
        .into_iter()
        .find(|v| SystemProbe.probe(*v).is_available());
    assert_eq!(any.chosen, first_available, "{any}");
    assert!(!any.reason.is_empty());
}

/// On a machine that has a ROCm stack and a device, a `rocm` build must see it. `#[ignore]`d so a
/// machine without one reports "ignored", not a pass; run with `--ignored`.
#[cfg(feature = "rocm")]
#[test]
#[ignore = "needs ROCm and an AMD device; run with --ignored"]
fn rocm_build_sees_the_amd_device() {
    let named = select(&SystemProbe, Request::Vendor(Vendor::Rocm));
    println!("{named}");
    assert_eq!(named.chosen, Some(Vendor::Rocm), "{named}");
}

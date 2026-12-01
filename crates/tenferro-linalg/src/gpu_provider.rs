//! Run-time choice of the GPU linear-algebra provider.
//!
//! Which vendor serves a call is a question about the machine, not about the build. Cargo features
//! (`cuda`, `rocm`) decide only which providers are compiled in and may be asked; they are additive
//! and neither disables the other. [`select`] resolves a [`Request`] against a [`Probe`] and returns
//! a [`Selection`] that records what each asked vendor reported and why the final choice was made.
//!
//! The rules follow the coexistence policy of tenferro-rs#2489 (M0, approved 2026-11-08):
//!
//! * [`Request::Vendor`] names the vendor the operands live on. It is never rerouted: when that
//!   vendor is unavailable the selection has no provider, whatever the other vendor offers (no
//!   HIP-on-NVIDIA, no implicit cross-vendor transfer).
//! * [`Request::Any`] is for a caller that holds no device data yet. It takes the first available
//!   vendor in the fixed order [`Vendor::ALL`] and says so.
//! * Asking one vendor never loads, initialises or changes the other's libraries.
//!
//! This is the capability layer only. Whether a ROCm *engine* can run a linalg routine is decided
//! by the engine (`tenferro-gpu`'s ROCm engine does not exist yet, tenferro-rs#2489 M1/M2); a
//! selection of [`Vendor::Rocm`] says that the runtime-loaded rocBLAS/rocSOLVER of `tlinalg-gpu`
//! are present and a device is visible, not that a tensor op will be dispatched to it.
//!
//! # Examples
//!
//! ```rust
//! use tenferro_linalg::gpu_provider::{select, Availability, Probe, Request, Vendor};
//!
//! /// A machine with an AMD stack and no NVIDIA stack.
//! struct AmdOnly;
//! impl Probe for AmdOnly {
//!     fn probe(&self, vendor: Vendor) -> Availability {
//!         match vendor {
//!             Vendor::Cuda => Availability::Unavailable {
//!                 reason: "libcusolver.so.12: cannot open shared object file".into(),
//!             },
//!             Vendor::Rocm => Availability::Available { detail: "1 device".into() },
//!         }
//!     }
//! }
//!
//! // Data on the NVIDIA side is never rerouted to the AMD stack ...
//! let cuda = select(&AmdOnly, Request::Vendor(Vendor::Cuda));
//! assert_eq!(cuda.chosen, None);
//! assert!(cuda.reason.contains("not rerouted"));
//! // ... while a caller with no data yet falls through to what exists, and says why.
//! let any = select(&AmdOnly, Request::Any);
//! assert_eq!(any.chosen, Some(Vendor::Rocm));
//! assert!(any.reason.contains("libcusolver.so.12"));
//! ```

use std::fmt;

/// A GPU vendor stack that `tlinalg-gpu` can load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Vendor {
    /// NVIDIA CUDA (cuSOLVER, cuBLAS).
    Cuda,
    /// AMD ROCm (rocSOLVER, rocBLAS).
    Rocm,
}

impl Vendor {
    /// Every vendor, in the order [`Request::Any`] prefers.
    pub const ALL: [Vendor; 2] = [Vendor::Cuda, Vendor::Rocm];

    /// The lowercase name of the vendor, which is also its Cargo feature.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Vendor::Cuda => "cuda",
            Vendor::Rocm => "rocm",
        }
    }
}

impl fmt::Display for Vendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// What a probe found for one vendor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Availability {
    /// The vendor's libraries load (and, where the provider can tell, a device is present).
    Available {
        /// What was found.
        detail: String,
    },
    /// The vendor feature is built but the machine cannot run it.
    Unavailable {
        /// Why, naming the library or the device count.
        reason: String,
    },
    /// This build has no feature for the vendor, so nothing was loaded or asked. Distinct from
    /// [`Availability::Unavailable`]: the machine was not consulted.
    NotBuilt,
}

impl Availability {
    /// Whether the vendor can be used.
    #[must_use]
    pub fn is_available(&self) -> bool {
        matches!(self, Availability::Available { .. })
    }

    /// Why the vendor was not usable; only called on a finding that is not available.
    fn describe(&self) -> String {
        match self {
            Availability::Available { .. } => "available".to_owned(),
            Availability::Unavailable { reason } => format!("unavailable ({reason})"),
            Availability::NotBuilt => "feature not built".to_owned(),
        }
    }
}

/// The capability query. [`SystemProbe`] asks the machine; a test supplies a fake.
pub trait Probe {
    /// What is found for `vendor`. Must not touch any other vendor.
    fn probe(&self, vendor: Vendor) -> Availability;
}

/// What the caller wants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    /// Exactly this vendor, because the operands live there.
    Vendor(Vendor),
    /// Any available vendor.
    Any,
}

/// One vendor's line in a [`Selection`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    /// The vendor probed.
    pub vendor: Vendor,
    /// What the probe found.
    pub availability: Availability,
}

/// The outcome of [`select`]: the chosen vendor, and the reasoning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    /// The request that was resolved.
    pub request: Request,
    /// The vendor to use, or `None` when the request cannot be served.
    pub chosen: Option<Vendor>,
    /// One finding per vendor the decision asked.
    pub findings: Vec<Finding>,
    /// A sentence saying what was decided and why.
    pub reason: String,
}

impl fmt::Display for Selection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason)
    }
}

/// Resolve `request` against `probe`.
///
/// A [`Request::Vendor`] asks only that vendor. A [`Request::Any`] asks in [`Vendor::ALL`] order and
/// stops at the first available vendor, so a machine with one stack never touches the other's
/// libraries.
pub fn select(probe: &dyn Probe, request: Request) -> Selection {
    let mut findings = Vec::new();
    let (chosen, reason) = match request {
        Request::Vendor(vendor) => {
            let availability = probe.probe(vendor);
            let result = match &availability {
                Availability::Available { detail } => (
                    Some(vendor),
                    format!("{vendor} requested and available ({detail})"),
                ),
                Availability::Unavailable { reason } => (
                    None,
                    format!(
                        "{vendor} requested but unavailable ({reason}); not rerouted to another vendor"
                    ),
                ),
                Availability::NotBuilt => (
                    None,
                    format!(
                        "{vendor} requested but this build has no `{vendor}` feature; not rerouted to another vendor"
                    ),
                ),
            };
            findings.push(Finding {
                vendor,
                availability,
            });
            result
        }
        Request::Any => {
            let mut chosen = None;
            for vendor in Vendor::ALL {
                let availability = probe.probe(vendor);
                let available = availability.is_available();
                findings.push(Finding {
                    vendor,
                    availability,
                });
                if available {
                    chosen = Some(vendor);
                    break;
                }
            }
            let skipped = findings
                .iter()
                .filter(|f| !f.availability.is_available())
                .map(|f| format!("{}: {}", f.vendor, f.availability.describe()))
                .collect::<Vec<_>>();
            let reason = match chosen {
                Some(vendor) => {
                    let not_asked = Vendor::ALL
                        .iter()
                        .filter(|v| !findings.iter().any(|f| f.vendor == **v))
                        .map(|v| v.name())
                        .collect::<Vec<_>>();
                    let mut text = format!(
                        "no vendor requested; {vendor} is the first available in the fixed order"
                    );
                    if !skipped.is_empty() {
                        text.push_str(&format!(" ({})", skipped.join("; ")));
                    }
                    if !not_asked.is_empty() {
                        text.push_str(&format!(
                            "; {} was not asked once {vendor} was available",
                            not_asked.join(", ")
                        ));
                    }
                    text
                }
                None => format!(
                    "no vendor requested and none available ({})",
                    skipped.join("; ")
                ),
            };
            (chosen, reason)
        }
    };
    Selection {
        request,
        chosen,
        findings,
        reason,
    }
}

/// The probe that asks this machine. It loads only the libraries of the vendors whose feature is
/// built, and reports the rest as [`Availability::NotBuilt`].
///
/// "Available" means the same for both vendors: the vendor's solver and BLAS libraries load **and**
/// a device is usable. For ROCm `tlinalg-gpu` reports both (the HIP runtime sees a device); for CUDA
/// `tlinalg-gpu` reports only that cuSOLVER and cuBLAS load, so this probe adds
/// `tenferro_gpu::cuda::cuda_devices()`, the public device discovery. A GPU-less machine that has
/// the CUDA toolkit libraries installed is therefore `Unavailable`, not `Available`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemProbe;

impl Probe for SystemProbe {
    fn probe(&self, vendor: Vendor) -> Availability {
        match vendor {
            Vendor::Cuda => probe_cuda(),
            Vendor::Rocm => probe_rocm(),
        }
    }
}

fn convert(found: tlinalg_gpu::vendor::Availability) -> Availability {
    match found {
        tlinalg_gpu::vendor::Availability::Available { detail } => {
            Availability::Available { detail }
        }
        tlinalg_gpu::vendor::Availability::Unavailable { reason } => {
            Availability::Unavailable { reason }
        }
    }
}

#[cfg(feature = "cuda")]
fn probe_cuda() -> Availability {
    match convert(tlinalg_gpu::vendor::cuda::probe()) {
        Availability::Available { detail } => {
            // The public discovery entry point: a missing driver or no device is a returned
            // condition, never a panic.
            match tenferro_gpu::cuda::cuda_devices() {
                Ok(devices) if !devices.is_empty() => Availability::Available {
                    detail: format!("{detail}; {} CUDA device(s)", devices.len()),
                },
                Ok(_) => Availability::Unavailable {
                    reason: format!("{detail}, but the CUDA runtime lists no device"),
                },
                Err(error) => Availability::Unavailable {
                    reason: format!("{detail}, but CUDA device discovery failed: {error}"),
                },
            }
        }
        other => other,
    }
}
#[cfg(not(feature = "cuda"))]
fn probe_cuda() -> Availability {
    Availability::NotBuilt
}

#[cfg(feature = "rocm")]
fn probe_rocm() -> Availability {
    convert(tlinalg_gpu::vendor::rocm::probe())
}
#[cfg(not(feature = "rocm"))]
fn probe_rocm() -> Availability {
    Availability::NotBuilt
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    /// A fake machine: a fixed answer per vendor, and a log of which vendors were asked.
    struct Fake {
        cuda: Availability,
        rocm: Availability,
        asked: RefCell<Vec<Vendor>>,
    }
    impl Fake {
        fn new(cuda: Availability, rocm: Availability) -> Self {
            Self {
                cuda,
                rocm,
                asked: RefCell::new(Vec::new()),
            }
        }
    }
    impl Probe for Fake {
        fn probe(&self, vendor: Vendor) -> Availability {
            self.asked.borrow_mut().push(vendor);
            match vendor {
                Vendor::Cuda => self.cuda.clone(),
                Vendor::Rocm => self.rocm.clone(),
            }
        }
    }
    fn ok(detail: &str) -> Availability {
        Availability::Available {
            detail: detail.to_owned(),
        }
    }
    fn missing(reason: &str) -> Availability {
        Availability::Unavailable {
            reason: reason.to_owned(),
        }
    }

    #[test]
    fn named_vendor_is_never_rerouted() {
        // An NVIDIA-only machine asked for ROCm: no provider, the reason says why, CUDA untouched.
        let fake = Fake::new(ok("cuSOLVER loads"), missing("libamdhip64.so.7: not found"));
        let s = select(&fake, Request::Vendor(Vendor::Rocm));
        assert_eq!(s.chosen, None);
        assert!(s.reason.contains("libamdhip64.so.7: not found"), "{s}");
        assert!(s.reason.contains("not rerouted"), "{s}");
        assert_eq!(*fake.asked.borrow(), vec![Vendor::Rocm]);
    }

    #[test]
    fn named_vendor_available_is_chosen_without_asking_the_other() {
        let fake = Fake::new(missing("no libcusolver"), ok("1 device"));
        let s = select(&fake, Request::Vendor(Vendor::Rocm));
        assert_eq!(s.chosen, Some(Vendor::Rocm));
        assert_eq!(*fake.asked.borrow(), vec![Vendor::Rocm]);
    }

    #[test]
    fn not_built_is_distinct_from_unavailable() {
        let fake = Fake::new(ok("x"), Availability::NotBuilt);
        let s = select(&fake, Request::Vendor(Vendor::Rocm));
        assert_eq!(s.chosen, None);
        assert!(s.reason.contains("no `rocm` feature"), "{s}");
        assert!(!s.reason.contains("unavailable"), "{s}");
    }

    #[test]
    fn any_with_both_available_states_the_fixed_order() {
        let fake = Fake::new(ok("c"), ok("r"));
        let s = select(&fake, Request::Any);
        assert_eq!(s.chosen, Some(Vendor::Cuda));
        assert!(
            s.reason.contains("first available in the fixed order"),
            "{s}"
        );
        assert!(s.reason.contains("rocm was not asked"), "{s}");
        assert_eq!(*fake.asked.borrow(), vec![Vendor::Cuda]);
    }

    #[test]
    fn any_falls_through_to_rocm_and_says_why_cuda_was_skipped() {
        let fake = Fake::new(
            missing("libcusolver.so.12: not found"),
            ok("1 device gfx1151"),
        );
        let s = select(&fake, Request::Any);
        assert_eq!(s.chosen, Some(Vendor::Rocm));
        assert!(s.reason.contains("libcusolver.so.12: not found"), "{s}");
        assert_eq!(s.findings.len(), 2);
    }

    #[test]
    fn any_with_nothing_available_names_every_reason() {
        let fake = Fake::new(Availability::NotBuilt, missing("0 devices"));
        let s = select(&fake, Request::Any);
        assert_eq!(s.chosen, None);
        assert!(s.reason.contains("cuda: feature not built"), "{s}");
        assert!(s.reason.contains("rocm: unavailable (0 devices)"), "{s}");
    }

    #[cfg(not(feature = "rocm"))]
    #[test]
    fn system_probe_reports_rocm_not_built_when_the_feature_is_off() {
        assert_eq!(SystemProbe.probe(Vendor::Rocm), Availability::NotBuilt);
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn system_probe_reports_cuda_not_built_when_the_feature_is_off() {
        assert_eq!(SystemProbe.probe(Vendor::Cuda), Availability::NotBuilt);
    }
}

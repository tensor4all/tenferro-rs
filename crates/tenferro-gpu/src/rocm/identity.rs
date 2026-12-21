//! The ROCm device identity the dispatch layer plans against: the gfx target.

use std::fmt;

/// The gfx ISA target of a ROCm device, without its target-feature suffix.
///
/// HIP reports the ISA with the features the process requested, for example
/// `gfx1150:sramecc+:xnack-`. The catalogue and the vendor route are chosen from the ISA
/// alone, so the suffix is dropped when the target is parsed.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::rocm::RocmGfxTarget;
///
/// let target = RocmGfxTarget::parse("gfx1150:sramecc+:xnack-");
/// assert_eq!(target.as_str(), "gfx1150");
/// ```
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct RocmGfxTarget(String);

impl RocmGfxTarget {
    /// Parse what HIP reports as `gcnArchName`, keeping the ISA and dropping the
    /// `:feature` suffix.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::RocmGfxTarget;
    ///
    /// assert_eq!(RocmGfxTarget::parse("gfx90a").as_str(), "gfx90a");
    /// assert_eq!(RocmGfxTarget::parse("gfx1151:xnack+").as_str(), "gfx1151");
    /// ```
    pub fn parse(arch_name: &str) -> Self {
        Self(arch_name.split(':').next().unwrap_or(arch_name).to_owned())
    }

    /// The ISA target, for example `gfx1150`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::RocmGfxTarget;
    ///
    /// assert!(RocmGfxTarget::parse("gfx1151").as_str().starts_with("gfx"));
    /// ```
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Whether the target is a CDNA part, whose wavefront width is 64.
    ///
    /// gfx9 targets CDNA (gfx90a, gfx942, ...); gfx10 and gfx11 are RDNA and execute 32-lane
    /// wavefronts. Wave width is a plan input, so the route reads it from the target rather
    /// than from a build-time constant.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::RocmGfxTarget;
    ///
    /// assert!(RocmGfxTarget::parse("gfx90a").is_cdna());
    /// assert!(!RocmGfxTarget::parse("gfx1150").is_cdna());
    /// ```
    pub fn is_cdna(&self) -> bool {
        self.0.starts_with("gfx9")
    }
}

impl fmt::Display for RocmGfxTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

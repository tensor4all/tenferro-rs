//! The `TENFERRO_CUDA_ARTIFACT_CACHE` contract.

use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

use super::{artifact_cache_dir, cache_root, usable_artifact_cache_dir};

fn no_variables(_: &str) -> Option<OsString> {
    None
}

/// The environment a test supplies, so no test reads or writes the real one.
fn environment(
    pairs: &'static [(&'static str, &'static str)],
) -> impl Fn(&str) -> Option<OsString> + Copy {
    move |asked| {
        pairs
            .iter()
            .find(|(name, _)| *name == asked)
            .map(|(_, value)| OsString::from(*value))
    }
}

#[test]
fn the_environment_names_the_persistent_artifact_directory() {
    let home = environment(&[("HOME", "/home/tester")]);
    // An explicit memory-only request, and an empty one, select the in-memory cache.
    for disabled in ["", "  ", "none", "off", "memory"] {
        assert_eq!(
            artifact_cache_dir(Some(OsStr::new(disabled)), home),
            None,
            "{disabled}"
        );
    }
    // Any other value is the directory, and it wins over the per-user default.
    assert_eq!(
        artifact_cache_dir(Some(OsStr::new("/var/tmp/t4a-artifacts")), home),
        Some(PathBuf::from("/var/tmp/t4a-artifacts"))
    );
    // Surrounding whitespace is not a directory name.
    assert_eq!(
        artifact_cache_dir(Some(OsStr::new(" /var/tmp/t4a-artifacts\n")), home),
        Some(PathBuf::from("/var/tmp/t4a-artifacts"))
    );
}

#[test]
#[cfg(unix)]
fn a_non_utf8_override_names_a_directory_rather_than_the_default() {
    use std::os::unix::ffi::OsStrExt;
    // Paths need not be UTF-8 on Unix, so such a value is not one of the tokens: the caller asked
    // for that directory, not for the per-user default.
    let value = OsStr::from_bytes(b"/var/tmp/\xff-artifacts");
    assert_eq!(
        artifact_cache_dir(Some(value), environment(&[("HOME", "/home/tester")])),
        Some(PathBuf::from(value))
    );
}

#[test]
#[cfg(not(windows))]
fn unset_selects_the_per_user_cache_directory() {
    let both = environment(&[("XDG_CACHE_HOME", "/xdg/cache"), ("HOME", "/home/tester")]);
    assert_eq!(
        artifact_cache_dir(None, both),
        Some(PathBuf::from("/xdg/cache/tenferro/t4a-cuda-artifacts"))
    );
    assert_eq!(
        artifact_cache_dir(None, environment(&[("HOME", "/home/tester")])),
        Some(PathBuf::from(
            "/home/tester/.cache/tenferro/t4a-cuda-artifacts"
        ))
    );
    // A relative XDG_CACHE_HOME is not a cache root: it would make the location depend on the
    // working directory.
    let relative = environment(&[("XDG_CACHE_HOME", "cache"), ("HOME", "/home/tester")]);
    assert_eq!(
        cache_root(relative),
        Some(PathBuf::from("/home/tester/.cache"))
    );
    // Neither is a relative fallback root.
    let relative_home = environment(&[("XDG_CACHE_HOME", ""), ("HOME", "home/tester")]);
    assert_eq!(artifact_cache_dir(None, relative_home), None);
    // No per-user root, as on a host that reads only $HOME or in a container without one.
    assert_eq!(artifact_cache_dir(None, no_variables), None);
    let empty = environment(&[("XDG_CACHE_HOME", ""), ("HOME", "")]);
    assert_eq!(artifact_cache_dir(None, empty), None);
}

#[test]
fn a_directory_that_cannot_be_created_falls_back_to_memory() {
    let base = std::env::temp_dir().join(format!("t4a-artifact-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("scratch directory");
    // A regular file where a parent directory has to be fails on every platform, root included.
    let blocker = base.join("blocker");
    std::fs::write(&blocker, b"").expect("blocking file");
    assert_eq!(usable_artifact_cache_dir(blocker.join("deeper")), None);

    let created = base.join("made");
    assert_eq!(
        usable_artifact_cache_dir(created.clone()),
        Some(created.clone())
    );
    assert!(created.is_dir(), "the directory exists after the call");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&created)
            .expect("metadata")
            .permissions()
            .mode();
        assert_eq!(
            mode & 0o777,
            0o700,
            "owner-only, never shared between users"
        );
    }
    let _ = std::fs::remove_dir_all(&base);
}

// The allocation pool's retention budget (#2381).
use super::{pool_release_threshold_from, MIN_POOL_RELEASE_BYTES, OVERRIDE_MIN_CEILING_BYTES};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

// The cuTENSOR workspace cache's byte cap (#2998).
use super::workspace_cache_cap_from;

#[test]
fn the_workspace_cache_holds_an_eighth_of_the_device_unless_overridden() {
    // A device of 85_097_971_712 bytes, about an 80 GB A100: the cap keeps the 8 GiB + 64 MiB
    // workspace and stays below the 11.5 GB the uncapped cache held after the run at
    // `03780193e`.
    assert_eq!(
        workspace_cache_cap_from(None, 85_097_971_712),
        10_637_246_464
    );
    assert!(workspace_cache_cap_from(None, 85_097_971_712) > 8 * GIB + 64 * MIB);
    assert_eq!(workspace_cache_cap_from(None, 40 * GIB), 5 * GIB);
    assert_eq!(workspace_cache_cap_from(None, 0), 0);
    assert_eq!(workspace_cache_cap_from(Some(2048), 80 * GIB), 2 * GIB);
    assert_eq!(
        workspace_cache_cap_from(Some(0), 80 * GIB),
        0,
        "0 disables the cache"
    );
    assert_eq!(workspace_cache_cap_from(Some(u64::MAX), 80 * GIB), u64::MAX);
}

#[test]
fn the_default_budget_is_ninety_percent_of_the_device_without_a_clamp() {
    // #2777: 90 % of the device, no 4 GiB clamp.
    for gib in [8_u64, 16, 24, 40, 80, 141] {
        assert_eq!(
            pool_release_threshold_from(None, gib * GIB),
            (gib * GIB * 9 / 10) as usize,
            "{gib} GiB"
        );
    }
    // A device smaller than the old 4 GiB clamp gets its 90 % share too.
    assert_eq!(
        pool_release_threshold_from(None, 2 * GIB),
        (2 * GIB * 9 / 10) as usize
    );
    // The floor keeps tiny devices from releasing on every call.
    assert_eq!(
        pool_release_threshold_from(None, GIB / 4),
        MIN_POOL_RELEASE_BYTES
    );
    // An unknown device size still yields the floor rather than zero.
    assert_eq!(pool_release_threshold_from(None, 0), MIN_POOL_RELEASE_BYTES);
    // The share does not overflow on an absurd device size, and saturates where `usize` is narrow.
    assert_eq!(
        pool_release_threshold_from(None, u64::MAX),
        usize::try_from(u128::from(u64::MAX) * 9 / 10).unwrap_or(usize::MAX)
    );
}

#[test]
fn the_environment_overrides_the_budget_in_mib() {
    assert_eq!(
        pool_release_threshold_from(Some(1024), 80 * GIB),
        (1024 * MIB) as usize
    );
    // An override below the floor is clamped up, not honoured literally.
    assert_eq!(
        pool_release_threshold_from(Some(1), 80 * GIB),
        MIN_POOL_RELEASE_BYTES
    );
    // Above the default ceiling an override takes effect, so a working set of multi-GiB buffers
    // stays mapped across synchronisations (#2706).
    assert_eq!(
        pool_release_threshold_from(Some(16 * 1024), 80 * GIB),
        (16 * GIB) as usize
    );
    // The device's memory bounds it.
    assert_eq!(
        pool_release_threshold_from(Some(1_000_000), 80 * GIB),
        (80 * GIB) as usize
    );
    // A device smaller than the default ceiling, or of unknown size, keeps that ceiling.
    assert_eq!(
        pool_release_threshold_from(Some(1_000_000), GIB),
        OVERRIDE_MIN_CEILING_BYTES
    );
    assert_eq!(
        pool_release_threshold_from(Some(1_000_000), 0),
        OVERRIDE_MIN_CEILING_BYTES
    );
}

// The persistent artifact directory's bound (#2475).
use super::{
    apply_artifact_cache_bound, artifact_cache_max_bytes, write_best_effort_warning,
    ArtifactDirBound,
};

#[test]
fn the_persistent_artifact_directory_is_bounded_by_default() {
    // Unset keeps the runtime's finite default; persistence is never unbounded.
    assert_eq!(
        artifact_cache_max_bytes(None),
        t4a_cuda_runtime::DEFAULT_ARTIFACT_DIR_BYTES
    );
    assert_eq!(artifact_cache_max_bytes(None), 256 * MIB);
    // A value that is not a size is not "no limit": it falls back to the default too.
    for unusable in ["", " ", "unlimited", "-1", "1.5", "none"] {
        assert_eq!(
            artifact_cache_max_bytes(Some(OsStr::new(unusable))),
            t4a_cuda_runtime::DEFAULT_ARTIFACT_DIR_BYTES,
            "{unusable:?}"
        );
    }
}

#[test]
fn the_environment_sets_the_artifact_directory_bound_in_mib() {
    assert_eq!(artifact_cache_max_bytes(Some(OsStr::new("1024"))), GIB);
    assert_eq!(
        artifact_cache_max_bytes(Some(OsStr::new(" 64\n"))),
        64 * MIB
    );
    // Zero is not a read-only mode: it stops publishing and trims the directory towards zero.
    assert_eq!(artifact_cache_max_bytes(Some(OsStr::new("0"))), 0);
    // An absurd value saturates rather than wrapping to a small bound.
    assert_eq!(
        artifact_cache_max_bytes(Some(OsStr::new("18446744073709551615"))),
        u64::MAX
    );
}

#[test]
fn an_open_applies_the_environment_bound_to_the_runtime_cache() {
    // Stands in for the artifact cache behind a device, which a test without one cannot open:
    // the test records what an open applies, not only what the decision returns.
    struct Fake {
        max_bytes: u64,
    }
    impl ArtifactDirBound for Fake {
        fn set_artifact_dir_max_bytes(&mut self, max_bytes: u64) {
            self.max_bytes = max_bytes;
        }
    }
    let mut cache = Fake {
        max_bytes: t4a_cuda_runtime::DEFAULT_ARTIFACT_DIR_BYTES,
    };
    apply_artifact_cache_bound(
        &mut cache,
        environment(&[("TENFERRO_CUDA_ARTIFACT_CACHE_MIB", "64")]),
    );
    assert_eq!(cache.max_bytes, 64 * MIB);
    // Unset leaves the finite default in force rather than lifting the bound.
    apply_artifact_cache_bound(&mut cache, no_variables);
    assert_eq!(
        cache.max_bytes,
        t4a_cuda_runtime::DEFAULT_ARTIFACT_DIR_BYTES
    );
}

#[test]
fn a_warning_to_a_closed_stderr_is_dropped_not_a_panic() {
    /// Stands in for a closed stderr: every write fails.
    struct Closed;
    impl std::io::Write for Closed {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe))
        }
    }
    write_best_effort_warning(&mut Closed, format_args!("tenferro-gpu: {}", "dropped"));

    let mut captured = Vec::new();
    write_best_effort_warning(&mut captured, format_args!("tenferro-gpu: {}", "kept"));
    assert_eq!(captured, b"tenferro-gpu: kept\n");
}

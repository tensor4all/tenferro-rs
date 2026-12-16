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

// The `vmm` caching allocator has no retention budget, so it ignores an explicit one (#3030).
use super::{warn_once_if_pool_release_ignored, write_pool_release_ignored_warning};

#[test]
fn an_explicit_budget_under_vmm_warns_once_and_nowhere_else() {
    // `vmm` with a budget: one warning across 1000 opens, carrying the budget.
    let once = std::sync::Once::new();
    let mut emitted = Vec::new();
    for _ in 0..1000 {
        warn_once_if_pool_release_ignored(true, Some(4096), &once, |mib| emitted.push(mib));
    }
    assert_eq!(
        emitted,
        [4096],
        "vmm must warn once about an ignored budget"
    );

    // `vmm` without a budget (unset, or not a whole number): nothing to warn about.
    let once_unset = std::sync::Once::new();
    let mut emitted_unset = Vec::new();
    warn_once_if_pool_release_ignored(true, None, &once_unset, |mib| emitted_unset.push(mib));
    assert!(
        emitted_unset.is_empty(),
        "vmm without a budget must stay quiet"
    );

    // `CUmemoryPool` (explicit `pool`, or a device without VMM support that fell back to it) uses
    // the budget, so it never warns.
    let once_pool = std::sync::Once::new();
    let mut emitted_pool = Vec::new();
    for budget in [Some(4096), None] {
        warn_once_if_pool_release_ignored(false, budget, &once_pool, |mib| emitted_pool.push(mib));
    }
    assert!(
        emitted_pool.is_empty(),
        "the pool honours its budget, so no warning"
    );
}

#[test]
fn the_ignored_budget_warning_names_the_value_and_the_allocator_that_honours_it() {
    let mut captured = Vec::new();
    write_pool_release_ignored_warning(&mut captured, 4096);
    let text = String::from_utf8(captured).expect("the ignored-budget warning is UTF-8");
    assert_eq!(text.lines().count(), 1, "one warning line: {text:?}");
    assert!(
        text.starts_with("tenferro-gpu: TENFERRO_CUDA_POOL_RELEASE_MIB=4096 is ignored")
            && text.contains("TENFERRO_CUDA_ALLOCATOR=pool")
            && text.contains("CUmemoryPool"),
        "the warning names the ignored value and the allocator that honours it: {text:?}"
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

#[test]
fn raw_scope_reentrancy_guard_fails_fast_and_clears_on_drop_and_panic() {
    use super::{check_not_in_raw_scope, ActiveRawScope};
    use tenferro_tensor::ErrorKind;

    let key_a: usize = 0x1000;
    let key_b: usize = 0x2000;

    assert!(check_not_in_raw_scope(key_a, "cuda stats").is_ok());
    assert!(!ActiveRawScope::is_active(key_a));

    {
        let _guard_a =
            ActiveRawScope::enter(key_a, "cuda raw scope").expect("enter initial raw scope");
        assert!(ActiveRawScope::is_active(key_a));
        assert!(!ActiveRawScope::is_active(key_b));

        // Same runtime on the same thread must fail fast with RuntimeState instead of blocking.
        let stats_err = check_not_in_raw_scope(key_a, "cuda stats")
            .expect_err("stats inside raw scope on same runtime/thread must fail fast");
        assert_eq!(stats_err.kind(), ErrorKind::RuntimeState);
        let msg = stats_err.to_string();
        assert!(
            msg.contains("raw scope") && msg.contains("deadlock"),
            "unexpected re-entrancy error message: {msg}"
        );

        let nested_err = ActiveRawScope::enter(key_a, "cuda raw scope")
            .err()
            .expect("nested raw scope on same runtime/thread must fail fast");
        assert_eq!(nested_err.kind(), ErrorKind::RuntimeState);

        // A distinct runtime on the same thread is not blocked.
        assert!(check_not_in_raw_scope(key_b, "cuda stats").is_ok());
        {
            let _guard_b = ActiveRawScope::enter(key_b, "cuda raw scope")
                .expect("distinct runtime raw scope on same thread");
            assert!(ActiveRawScope::is_active(key_b));
            assert!(check_not_in_raw_scope(key_b, "cuda stats").is_err());
        }
        assert!(
            !ActiveRawScope::is_active(key_b),
            "dropping inner distinct runtime guard clears only its own key"
        );
        assert!(
            ActiveRawScope::is_active(key_a),
            "outer runtime key remains active after inner distinct runtime drops"
        );

        // Another thread sees its own thread-local state and is not blocked by this thread.
        let other_thread_ok = std::thread::spawn(move || {
            !ActiveRawScope::is_active(key_a) && check_not_in_raw_scope(key_a, "cuda stats").is_ok()
        })
        .join()
        .expect("join peer thread");
        assert!(other_thread_ok);
    }

    // Normal drop clears the marker.
    assert!(!ActiveRawScope::is_active(key_a));
    assert!(check_not_in_raw_scope(key_a, "cuda stats").is_ok());

    // Unwinding from a panic also clears the marker so later calls on this thread succeed.
    let panicked = std::panic::catch_unwind(|| {
        let _guard =
            ActiveRawScope::enter(key_a, "cuda raw scope").expect("enter raw scope before panic");
        assert!(ActiveRawScope::is_active(key_a));
        panic!("simulated closure panic inside raw scope");
    });
    assert!(panicked.is_err());
    assert!(!ActiveRawScope::is_active(key_a));
    assert!(check_not_in_raw_scope(key_a, "cuda stats").is_ok());
}

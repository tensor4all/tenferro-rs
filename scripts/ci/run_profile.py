#!/usr/bin/env python3
"""Run exact command profiles shared by contributors and hosted CI."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

try:  # imported as `scripts.ci.run_profile`
    from .check_build_env import isa_flag_errors
except ImportError:  # run as `python3 scripts/ci/run_profile.py`
    from check_build_env import isa_flag_errors

# Hosted CI uses Cargo `[profile.ci]`: opt-level=0, debug=0, incremental=false,
# strip="symbols". nextest takes `--cargo-profile`; cargo/llvm-cov take `--profile`.
_CARGO_PROFILE = "ci"
_NEXTEST_PROFILE = f"--cargo-profile {_CARGO_PROFILE}"
_CARGO_TEST_PROFILE = f"--profile {_CARGO_PROFILE}"
_CLIPPY_FLAGS = (
    "-D warnings -D clippy::missing_errors_doc -D clippy::missing_panics_doc"
)
_WORKSPACE_CLIPPY_FLAGS = (
    "-D warnings -D unused_must_use -D clippy::missing_errors_doc "
    "-D clippy::missing_panics_doc"
)
_STORAGE_OWNERSHIP_CHECKER = (
    "python3 scripts/check-storage-ownership-contracts.py"
)


def _workspace_faer_commands(cargo_profile: str) -> tuple[str, ...]:
    """Return the workspace CPU test selection for one Cargo profile."""

    nextest_profile = f"--cargo-profile {cargo_profile}"
    cargo_test_profile = f"--profile {cargo_profile}"
    return (
        f"cargo nextest run --workspace {nextest_profile} --no-fail-fast",
        f"cargo test --doc --workspace {cargo_test_profile}",
        # #3013 slice 1: the GPU-less `tenferro-gpu` rocm skeleton and its `rocm_engine`
        # contract tests; the device tests in that target are #[ignore]d here and run by the
        # `rocm-device` profile.
        f"cargo test -p tenferro-gpu --features rocm {cargo_test_profile} --lib",
        f"cargo test -p tenferro-gpu --features rocm {cargo_test_profile} --test rocm_engine",
        f"cargo test -p tenferro-gpu --features rocm {cargo_test_profile} --doc",
        f"cargo test -p tenferro-gpu --features cuda,rocm {cargo_test_profile} --lib",
        f"cargo test -p tenferro-gpu --features cuda,rocm {cargo_test_profile} --doc",
        # #2489 M3: vendor selection on a GPU-less host, for each feature composition. `rocm` and
        # `cuda,rocm` are built by no other test lane; the real-device tests are #[ignore]d.
        f"cargo test -p tenferro-linalg --features rocm {cargo_test_profile} --lib gpu_provider",
        f"cargo test -p tenferro-linalg --features rocm {cargo_test_profile} --test gpu_provider_system",
        f"cargo test -p tenferro-linalg --features rocm {cargo_test_profile} --doc gpu_provider",
        f"cargo test -p tenferro-linalg --features cuda,rocm {cargo_test_profile} --lib gpu_provider",
        f"cargo test -p tenferro-linalg --features cuda,rocm {cargo_test_profile} --test gpu_provider_system",
        f"cargo test -p tenferro-linalg --features cuda,rocm {cargo_test_profile} --doc gpu_provider",
        # #2489 M4: the ROCm GEMM contraction route. Spec validation and the permutation need no
        # device; the device tests are #[ignore]d here and run by the `rocm-device` profile.
        f"cargo test -p tenferro-linalg --features rocm {cargo_test_profile} --lib rocm_contract",
        f"cargo test -p tenferro-linalg --features rocm {cargo_test_profile} --test rocm_contract",
        f"cargo test -p tenferro-linalg --features cuda,rocm {cargo_test_profile} --lib rocm_contract",
        # #2489 M5: the rocFFT route. Shape validation needs no device; device tests are #[ignore]d
        # here and run by the `rocm-device` profile.
        f"cargo test -p tenferro-linalg --features rocm {cargo_test_profile} --test rocm_fft",
        f"cargo test -p tenferro-linalg --features rocm {cargo_test_profile} --doc rocm_fft",
        # Issue #1790 asks for proportionate CI for the external scalar work. The object-level
        # evidence behind #1785's compilation boundary is otherwise only ever produced by hand,
        # and the claim it makes is checked nowhere else: no ScalarSet type may appear in the
        # parameters of a contribution kernel instantiation. Reuse the lane's dependencies.
        "python3 scripts/check-scalar-composition-kernel-sharing.py "
        f"--report target/scalar-composition-kernel-sharing.md --profile {cargo_profile} "
        "--against-package tenferro-scalar-consumer-application "
        "--against-target contribution_reuse --against-sets 2 "
        "--set-type-names ExtendedSet,ExtendedTag,ApplicationSet,ApplicationTag",
    )


PROFILE_COMMANDS: dict[str, tuple[str, ...]] = {
    "fmt": (
        "cargo fmt --all --check",
        "cargo fmt --manifest-path ext/sparse/Cargo.toml --all --check",
        # tenferro-mpi and tenferro-hdf5 are workspace members now, so
        # `cargo fmt --all` above covers them.
    ),
    "clippy": (
        f"cargo clippy --workspace --all-targets -- {_WORKSPACE_CLIPPY_FLAGS}",
        "cargo clippy --no-deps -p tenferro-ad -p tenferro-gpu --lib -- -D warnings -D let_underscore_drop",
        "cargo clippy --no-deps -p tenferro-gpu --features cuda --lib -- -D warnings -D let_underscore_drop",
        # #2489 M3 / #3013 slice 1: the `rocm` features of tenferro-gpu and tenferro-linalg
        # and the linalg `cuda,rocm` composition are built by no other lane (runtime-loaded,
        # so neither ROCm nor the CUDA toolkit is needed).
        f"cargo clippy -p tenferro-gpu --features rocm --all-targets -- {_CLIPPY_FLAGS}",
        f"cargo clippy -p tenferro-gpu --features cuda,rocm --all-targets -- {_CLIPPY_FLAGS}",
        f"cargo clippy -p tenferro-linalg --features rocm --all-targets -- {_CLIPPY_FLAGS}",
        f"cargo clippy -p tenferro-linalg --features cuda,rocm --all-targets -- {_CLIPPY_FLAGS}",
        "cargo clippy --manifest-path ext/sparse/Cargo.toml --all-targets -- "
        f"{_CLIPPY_FLAGS}",
    ),
    "workspace-faer": _workspace_faer_commands(_CARGO_PROFILE),
    # The same CPU test selection with release optimization for the nightly
    # release-optimized run (`.github/workflows/nightly-release.yml`).
    "workspace-faer-release": _workspace_faer_commands("release-nightly"),
    # #3014: the ROCm device tests on a real AMD device (evo, gfx1150), with every `#[ignore]`d
    # test selected, so the run cannot be green by reporting them "ignored". Not part of `full`:
    # no hosted runner has an AMD GPU. `.github/workflows/CI_rocm.yml` runs it on dispatch. The
    # build is a separate step so the recorder's loader trace covers the test run, not rustc;
    # the recorder writes the opened ROCm libraries and the nextest summary to the record.
    "rocm-device": (
        f"cargo nextest run -p tenferro-gpu -p tenferro-linalg --features rocm {_NEXTEST_PROFILE} "
        "--test rocm_engine --test rocm_fft --test rocm_contract --no-run",
        "TENFERRO_REQUIRE_ROCM=1 python3 scripts/ci/rocm_device_record.py "
        "--output target/rocm-device/record.json -- "
        f"cargo nextest run -p tenferro-gpu -p tenferro-linalg --features rocm {_NEXTEST_PROFILE} "
        "--test rocm_engine --test rocm_fft --test rocm_contract --run-ignored all "
        "--no-fail-fast -j 1",
    ),
    "macos": (
        # The WebGPU/Metal lane retired with the CUDA cutover (#2208); macOS still runs these
        # crates' tests on a second architecture and libc.
        "cargo nextest run -p tenferro-gpu -p tenferro-linalg "
        f"{_NEXTEST_PROFILE} --features tenferro-linalg/autodiff --no-fail-fast",
        # The Metal engine (#2402) runs on the hosted macOS runner's Apple GPU.
        # `TENFERRO_REQUIRE_METAL=1` turns a missing device into a failure, so this step
        # cannot pass on a host without one; the second step proves nothing links Metal,
        # MetalPerformanceShaders or Accelerate at build time (both are opened with dlopen).
        # The device-free Metal capability/refusal tests run in the same metal-feature build.
        f"cargo test -p tenferro-gpu --features metal {_CARGO_TEST_PROFILE} --lib",
        "TENFERRO_REQUIRE_METAL=1 cargo nextest run -p tenferro-gpu --features metal "
        f"{_NEXTEST_PROFILE} --test metal_engine --no-fail-fast",
        "scripts/check-macos-no-framework-link.sh",
        # The Metal MSL is compiled at run time, so the source set is only ever exercised by
        # a launch: the doctests above already opened a context when the device is present.
        "RUSTDOCFLAGS='-D warnings' cargo doc -p tenferro-gpu --features metal --no-deps",
    ),
    # #2612: the MPI transport adapter. Both backends are features of the workspace
    # member `tenferro-mpi`; its default features select neither, so the root
    # workspace lanes never pay for MPI. `system` needs system MPI headers and
    # libclang, while `runtime` links rsmpi-rt's native-handle backend and finds the
    # host MPI at run time (#2735: no wrapper library). The scenarios are `harness = false` and need a real
    # launcher, so scripts/run-mpi.sh supplies `mpiexec -n 2`; a bare `cargo test`
    # covers only the single-process checks. #2735: scripts/ci/run-mpi-ranks.sh
    # wraps it and fails unless both ranks report success, because a scenario that
    # sees a world of one skips with exit 0.
    "mpi-upstream": (
        f"cargo clippy -p tenferro-mpi --features system --all-targets -- {_CLIPPY_FLAGS}",
        # `cargo test` runs the unit tests, the scenario target (which skips on one
        # rank) and the doctests.
        "cargo test -p tenferro-mpi --features system -j 4",
        "RUSTDOCFLAGS='-D warnings' cargo doc -p tenferro-mpi --features system -j 4 --no-deps",
        "scripts/check-mpi-features.sh tenferro-mpi",
        "scripts/ci/run-mpi-ranks.sh upstream",
    ),
    "mpi-runtime": (
        # The crate-level and entry-point doctests call `mpi::initialize`, which loads the
        # runner's MPI by soname; the scenarios find it the same way.
        f"cargo clippy -p tenferro-mpi --features runtime --all-targets -- {_CLIPPY_FLAGS}",
        f"cargo clippy -p tenferro-mpi-capi --features test-hooks --all-targets -- {_CLIPPY_FLAGS}",
        # The whole target set: the doctests exercise the runtime feature's own `mpi`
        # identity, and `mpi_p2p_runtime` runs the two-rank scenarios.
        "cargo test -p tenferro-mpi --features runtime -j 4",
        "cargo test -p tenferro-mpi-capi --features test-hooks -j 4",
        "RUSTDOCFLAGS='-D warnings' cargo doc -p tenferro-mpi --features runtime -j 4 --no-deps",
        "RUSTDOCFLAGS='-D warnings' cargo doc -p tenferro-mpi-capi --features runtime -j 4 --no-deps",
        "scripts/check-mpi-features.sh tenferro-mpi --runtime-only",
        "scripts/ci/run-mpi-ranks.sh rt",
        "scripts/ci/run-mpi-ranks.sh capi",
    ),
    "extensions": (
        f"cargo test --manifest-path ext/sparse/Cargo.toml {_CARGO_TEST_PROFILE} "
        "--features autodiff",
    ),
    "docs": (
        "python3 scripts/test-check-docs-site.py",
        "python3 scripts/test-gen-dep-graph.py",
        "python3 scripts/test-gen-correctness-matrix.py",
        "python3 scripts/gen-correctness-matrix.py --check",
        "python3 scripts/test-doc-consistency.py",
        "python3 scripts/test-repository-rules-review.py",
        "python3 scripts/test-check-guide-dependency-snippets.py",
        "python3 scripts/check-guide-dependency-snippets.py",
        "python3 scripts/check-operation-categories.py --fail-on-findings",
        "python3 scripts/check-public-boundary-inventory.py",
        # Downstream external-linalg interop example (issue #1602): compiled and
        # run as a consumer that uses only public tenferro APIs.
        f"cargo run -p tenferro-tutorial-code {_CARGO_TEST_PROFILE} --no-default-features "
        "--bin faer_interop",
        # Issue #1724: compile the source-backed raw CUDA examples on GPU-less
        # docs CI; hardware execution remains in the CUDA test lane. The custom
        # NVRTC-launch tutorial retired with the CubeCL session (#2208), so the
        # surviving vendor-interop binary is the one checked here.
        f"cargo check -p tenferro-tutorial-code {_CARGO_TEST_PROFILE} --no-default-features "
        "--features cuda --bin cuda_vendor_interop",
        "bash scripts/build_docs_site.sh",
    ),
    "coverage": (
        # Scope the clean to the workspace members, not just profraw: the
        # `Swatinem/rust-cache` restore can bring back a `target/llvm-cov-target`
        # built from another revision (a prefix-key match when the cache key
        # changes), and `--no-clean` would then merge that revision's zero-count
        # instrumented regions into `coverage.json`, inflating per-file
        # denominators without adding covered lines. `--workspace` runs
        # `cargo clean --package` for every workspace member, so the measured
        # objects are rebuilt while the restored dependency artifacts stay.
        # This covers the *current* workspace members only: a former member, a
        # standalone workspace, or an obsolete dependency's artifacts are not
        # cleaned, so a restored cache can still contribute those. What is pinned
        # below is the command, not restored-cache behaviour.
        "cargo llvm-cov clean --workspace",
        f"cargo llvm-cov nextest --workspace --exclude tenferro-tutorial-code "
        f"{_NEXTEST_PROFILE} --no-clean --json --output-path coverage.json",
        "python3 scripts/check-coverage.py coverage.json",
    ),
    "ci-config": (
        "python3 scripts/test-release-publish.py",
        "python3 scripts/test-check-publish-layout.py",
        "python3 scripts/test-check-stack-versions.py",
        "python3 scripts/test-check-git-pin-content.py",
        "python3 scripts/test-release-validation-policy.py",
        "python3 scripts/check-publish-layout.py",
        "python3 scripts/check-git-pin-content.py",
        "python3 scripts/test-storage-ownership-contracts-v2.py",
        _STORAGE_OWNERSHIP_CHECKER,
        "python3 scripts/test-public-boundary-inventory.py",
        "python3 scripts/test-check-boundary-scope.py",
        "python3 scripts/test-check-crate-boundaries.py",
        "python3 scripts/check-crate-boundaries.py",
        "python3 scripts/audit-engine-entry.py --check",
        "python3 scripts/check-contraction-kernels.py",
        "python3 scripts/check-isa-rules.py --self-test",
        "python3 scripts/check-isa-rules.py",
        "python3 scripts/test-check-api-registry-conformance.py",
        "python3 scripts/check-api-registry-conformance.py --destination-report",
        "python3 scripts/ci/check-duplicate-test-messages.py",
        "python3 scripts/ci/check-twin-paths.py --check",
        "python3 scripts/ci/check_hidden_pub.py --check",
        "python3 -m unittest discover -s scripts/ci/tests -v",
        "actionlint",
    ),
}

FULL_PROFILE = (
    "fmt",
    "clippy",
    "workspace-faer",
    "extensions",
    "docs",
    "coverage",
    "ci-config",
)


def commands_for(profile: str) -> tuple[str, ...]:
    """Return immutable commands for one concrete profile."""

    try:
        return PROFILE_COMMANDS[profile]
    except KeyError as error:
        raise ValueError(f"unknown CI profile: {profile}") from error


def _command_for_execution(command: str) -> str:
    """Use this process's interpreter for repository-owned Python commands."""

    if command == "python3" or command.startswith("python3 "):
        return shlex.quote(sys.executable) + command[len("python3") :]
    return command


def expand_profiles(profiles: Sequence[str]) -> tuple[str, ...]:
    """Expand composites and preserve the first occurrence of each profile."""

    expanded: list[str] = []
    for profile in profiles:
        names = FULL_PROFILE if profile == "full" else (profile,)
        for name in names:
            commands_for(name)
            if name not in expanded:
                expanded.append(name)
    return tuple(expanded)


def run_profiles(
    profiles: Sequence[str],
    *,
    dry_run: bool,
    output: TextIO = sys.stdout,
    storage_ownership_base: str | None = None,
) -> None:
    """Run selected profiles in order, or print their commands in dry-run mode."""

    expanded_profiles = expand_profiles(profiles)
    if storage_ownership_base is not None and "ci-config" not in expanded_profiles:
        raise ValueError(
            "storage ownership base requires the ci-config profile"
        )

    environment_base = os.environ.copy()
    if environment_base.get("GITHUB_ACTIONS") == "true":
        cpus = os.cpu_count() or 1
        for variable, default in (
            ("CARGO_BUILD_JOBS", min(cpus, 16)),
            ("NEXTEST_TEST_THREADS", cpus),
            ("RUST_TEST_THREADS", cpus),
        ):
            environment_base.setdefault(variable, str(default))
        print(
            f"Runner CPUs={cpus}; "
            + "; ".join(
                f"{key}={environment_base[key]}"
                for key in ("CARGO_BUILD_JOBS", "NEXTEST_TEST_THREADS", "RUST_TEST_THREADS")
            ),
            file=output,
            flush=True,
        )

    for profile in expanded_profiles:
        # The shared build-env guard (scripts/ci/check_build_env.py) runs before every
        # profile, including a profile whose lane sets no such variable: the check is
        # then a no-op PASS, not a silently skipped step.
        lane = f"run_profile.py/{profile}"
        errors = isa_flag_errors(environment_base, lane, root=Path.cwd())
        if errors:
            raise RuntimeError("; ".join(errors))
        print(f"build-env guard: PASS ({lane})", file=output, flush=True)
        for command in commands_for(profile):
            if (
                storage_ownership_base is not None
                and profile == "ci-config"
                and command == _STORAGE_OWNERSHIP_CHECKER
            ):
                command += (
                    " --base-commit " + shlex.quote(storage_ownership_base)
                )
            print(f"+ {command}", file=output, flush=True)
            if dry_run:
                continue
            environment = environment_base.copy()
            environment["PYTHON"] = sys.executable
            execution_command = _command_for_execution(command)
            try:
                # Commands are repository constants, not caller-provided shell text.
                subprocess.run(
                    execution_command, shell=True, check=True, env=environment
                )
            except subprocess.CalledProcessError as error:
                raise RuntimeError(
                    f"CI profile {profile!r} failed: {command}"
                ) from error


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="*")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--storage-ownership-base")
    args = parser.parse_args()
    if not args.list and not args.profiles:
        parser.error("provide at least one profile or --list")
    return args


def main() -> int:
    args = _parse_args()
    if args.list:
        print("full: " + ", ".join(FULL_PROFILE))
        for name in PROFILE_COMMANDS:
            print(name)
        if not args.profiles:
            return 0
    try:
        run_profiles(
            args.profiles,
            dry_run=args.dry_run,
            storage_ownership_base=args.storage_ownership_base,
        )
    except (RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

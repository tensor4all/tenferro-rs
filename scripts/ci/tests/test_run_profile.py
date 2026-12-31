import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.ci.run_profile import commands_for, expand_profiles, run_profiles


ROOT = Path(__file__).resolve().parents[3]


class RunProfileTests(unittest.TestCase):
    def test_default_local_profiles_are_incremental_and_unoptimized(self) -> None:
        manifest = tomllib.loads((ROOT / "Cargo.toml").read_text())
        expected = {
            "opt-level": 0,
            "debug": 0,
            "debug-assertions": True,
            "overflow-checks": True,
            "incremental": True,
        }
        self.assertEqual(manifest["profile"]["dev"], expected)
        self.assertEqual(manifest["profile"]["test"], expected)

    def test_hosted_ci_profile_is_non_incremental_and_stripped(self) -> None:
        root = tomllib.loads((ROOT / "Cargo.toml").read_text())["profile"]["ci"]
        self.assertEqual(root["inherits"], "test")
        self.assertFalse(root["incremental"])
        self.assertEqual(root["strip"], "symbols")

        nested_expected = {
            "inherits": "test",
            "debug": 0,
            "incremental": False,
            "strip": "symbols",
        }
        for relative in (
            "ext/sparse/Cargo.toml",
        ):
            manifest = tomllib.loads((ROOT / relative).read_text())
            with self.subTest(manifest=relative):
                self.assertEqual(manifest["profile"]["ci"], nested_expected)

    def test_nightly_release_profile_keeps_release_semantics(self) -> None:
        root = tomllib.loads((ROOT / "Cargo.toml").read_text())["profile"]
        profile = root["release-nightly"]
        self.assertEqual(profile["inherits"], "release")
        self.assertFalse(profile["debug-assertions"])
        self.assertFalse(profile["overflow-checks"])
        self.assertFalse(profile["incremental"])
        self.assertEqual(profile["strip"], "symbols")
        # The hosted pull request profile is unchanged.
        self.assertEqual(root["ci"]["inherits"], "test")

    def test_nightly_release_profile_matches_workspace_faer_selection(self) -> None:
        release = commands_for("workspace-faer-release")
        ci = commands_for("workspace-faer")
        self.assertEqual(
            tuple(command.replace("release-nightly", "ci") for command in release),
            ci,
        )
        self.assertEqual(
            release[0],
            "cargo nextest run --workspace --cargo-profile release-nightly --no-fail-fast",
        )
        self.assertEqual(
            release[1],
            "cargo test --doc --workspace --profile release-nightly",
        )

    def test_non_incremental_local_gate_profile_is_removed(self) -> None:
        manifest = tomllib.loads((ROOT / "Cargo.toml").read_text())
        self.assertNotIn("local-gate", manifest["profile"])
        with self.assertRaisesRegex(ValueError, "unknown CI profile"):
            commands_for("local-gate")

    def test_hosted_full_profile_does_not_include_local_gate(self) -> None:
        self.assertNotIn("local-gate", expand_profiles(["full"]))

    def test_fmt_profile_covers_workspace_and_standalone_extensions(self) -> None:
        self.assertEqual(
            commands_for("fmt"),
            (
                "cargo fmt --all --check",
                "cargo fmt --manifest-path ext/sparse/Cargo.toml --all --check",
            ),
        )

    def test_clippy_profile_matches_hosted_ci_contract(self) -> None:
        self.assertEqual(
            commands_for("clippy"),
            (
                "cargo clippy --workspace --all-targets -- -D warnings "
                "-D unused_must_use -D clippy::missing_errors_doc "
                "-D clippy::missing_panics_doc",
                "cargo clippy --no-deps -p tenferro-ad -p tenferro-gpu --lib -- "
                "-D warnings -D let_underscore_drop",
                "cargo clippy --no-deps -p tenferro-gpu --features cuda --lib -- "
                "-D warnings -D let_underscore_drop",
                "cargo clippy -p tenferro-gpu --features rocm --all-targets -- "
                "-D warnings -D clippy::missing_errors_doc -D clippy::missing_panics_doc",
                "cargo clippy -p tenferro-gpu --features cuda,rocm --all-targets -- "
                "-D warnings -D clippy::missing_errors_doc -D clippy::missing_panics_doc",
                "cargo clippy -p tenferro-linalg --features rocm --all-targets -- "
                "-D warnings -D clippy::missing_errors_doc -D clippy::missing_panics_doc",
                "cargo clippy -p tenferro-linalg --features cuda,rocm --all-targets -- "
                "-D warnings -D clippy::missing_errors_doc -D clippy::missing_panics_doc",
                "cargo clippy --manifest-path ext/sparse/Cargo.toml --all-targets "
                "-- -D warnings -D clippy::missing_errors_doc "
                "-D clippy::missing_panics_doc",
            ),
        )

    def test_coverage_excludes_tutorial_package(self) -> None:
        self.assertEqual(commands_for("coverage")[0], "cargo llvm-cov clean --workspace")
        self.assertEqual(
            commands_for("coverage")[1],
            "cargo llvm-cov nextest --workspace --exclude tenferro-tutorial-code "
            "--cargo-profile ci --no-clean --json --output-path coverage.json",
        )

    def test_hosted_parallelism_uses_cpu_count_with_build_cap(self) -> None:
        for cpus, builds in ((3, "3"), (4, "4"), (32, "16")):
            with self.subTest(cpus=cpus), patch.dict(
                "os.environ", {"GITHUB_ACTIONS": "true"}, clear=True
            ), patch("scripts.ci.run_profile.os.cpu_count", return_value=cpus), patch(
                "scripts.ci.run_profile.subprocess.run"
            ) as run:
                output = io.StringIO()
                run_profiles(["coverage"], dry_run=False, output=output)
                for call in run.call_args_list:
                    env = call.kwargs["env"]
                    self.assertEqual(env["CARGO_BUILD_JOBS"], builds)
                    self.assertEqual(env["NEXTEST_TEST_THREADS"], str(cpus))
                    self.assertEqual(env["RUST_TEST_THREADS"], str(cpus))
                self.assertIn(f"Runner CPUs={cpus}; CARGO_BUILD_JOBS={builds}", output.getvalue())

    def test_parallelism_preserves_overrides_and_local_defaults(self) -> None:
        for env in ({}, {"GITHUB_ACTIONS": "true", "CARGO_BUILD_JOBS": "2", "NEXTEST_TEST_THREADS": "1", "RUST_TEST_THREADS": "1"}):
            with self.subTest(env=env), patch.dict("os.environ", env, clear=True), patch(
                "scripts.ci.run_profile.subprocess.run"
            ) as run:
                run_profiles(["coverage"], dry_run=False, output=io.StringIO())
                actual = run.call_args.kwargs["env"]
                for key in ("CARGO_BUILD_JOBS", "NEXTEST_TEST_THREADS", "RUST_TEST_THREADS"):
                    self.assertEqual(actual.get(key), env.get(key))

    def test_hosted_profiles_use_cargo_ci_profile_not_release(self) -> None:
        for name in (
            "workspace-faer",
            "macos",
            "extensions",
            "coverage",
        ):
            joined = "\n".join(commands_for(name))
            with self.subTest(profile=name):
                self.assertNotIn("--release", joined)
                self.assertTrue(
                    "--cargo-profile ci" in joined or "--profile ci" in joined
                )

    def test_macos_profile_runs_device_free_metal_lib_tests(self) -> None:
        commands = commands_for("macos")
        self.assertIn(
            "cargo test -p tenferro-gpu --features metal --profile ci --lib",
            commands,
        )
        self.assertIn(
            "TENFERRO_REQUIRE_METAL=1 cargo nextest run -p tenferro-gpu --features metal "
            "--cargo-profile ci --test metal_engine --no-fail-fast",
            commands,
        )

    def test_docs_profile_checks_dependency_footprint_generator(self) -> None:
        commands = commands_for("docs")

        self.assertIn("python3 scripts/test-gen-dep-graph.py", commands)
        self.assertLess(
            commands.index("python3 scripts/test-gen-dep-graph.py"),
            commands.index("bash scripts/build_docs_site.sh"),
        )

    def test_docs_profile_runs_external_linalg_interop_examples(self) -> None:
        commands = commands_for("docs")
        self.assertIn(
            "cargo run -p tenferro-tutorial-code --profile ci "
            "--no-default-features --bin faer_interop",
            commands,
        )
        self.assertLess(
            commands.index("cargo run -p tenferro-tutorial-code --profile ci "
                           "--no-default-features --bin faer_interop"),
            commands.index("bash scripts/build_docs_site.sh"),
        )

    def test_docs_profile_compile_checks_custom_cuda_kernel_examples(self) -> None:
        commands = commands_for("docs")
        # The custom NVRTC-launch tutorial retired with the CubeCL session (#2208); the
        # surviving vendor-interop binary is the one the docs profile compiles.
        command = (
            "cargo check -p tenferro-tutorial-code --profile ci "
            "--no-default-features --features cuda "
            "--bin cuda_vendor_interop"
        )

        self.assertIn(command, commands)
        self.assertLess(
            commands.index(command),
            commands.index("bash scripts/build_docs_site.sh"),
        )

    def test_inventory_checker_is_in_docs_and_ci_config_profiles(self) -> None:
        self.assertIn("python3 scripts/check-public-boundary-inventory.py", commands_for("docs"))
        self.assertIn("python3 scripts/test-public-boundary-inventory.py", commands_for("ci-config"))

    def test_api_registry_self_test_is_in_the_ci_config_profile(self) -> None:
        """#2685: a CI-only change to the checker still runs its only guard."""
        commands = commands_for("ci-config")
        self.assertIn(
            "python3 scripts/test-check-api-registry-conformance.py",
            commands,
        )
        self.assertIn(
            "python3 scripts/check-api-registry-conformance.py --destination-report",
            commands,
        )
        self.assertLess(
            commands.index("python3 scripts/test-check-api-registry-conformance.py"),
            commands.index(
                "python3 scripts/check-api-registry-conformance.py --destination-report"
            ),
        )

    def test_ci_config_runs_release_publication_checks(self) -> None:
        commands = commands_for("ci-config")
        for command in (
            "python3 scripts/test-release-publish.py",
            "python3 scripts/test-check-publish-layout.py",
            "python3 scripts/test-check-git-pin-content.py",
            "python3 scripts/check-publish-layout.py",
            "python3 scripts/check-git-pin-content.py",
        ):
            self.assertIn(command, commands)

    def test_ci_config_checks_storage_ownership_contract_ledger(self) -> None:
        commands = commands_for("ci-config")
        self.assertIn(
            "python3 scripts/test-storage-ownership-contracts-v2.py", commands
        )
        self.assertIn("python3 scripts/check-storage-ownership-contracts.py", commands)
        self.assertLess(
            commands.index("python3 scripts/test-storage-ownership-contracts-v2.py"),
            commands.index("python3 scripts/check-storage-ownership-contracts.py"),
        )

    def test_ci_config_dry_run_prints_storage_ownership_checker(self) -> None:
        output = io.StringIO()
        with patch("scripts.ci.run_profile.subprocess.run") as run:
            run_profiles(["ci-config"], dry_run=True, output=output)
        run.assert_not_called()
        lines = output.getvalue().splitlines()
        self.assertIn(
            "+ python3 scripts/test-storage-ownership-contracts-v2.py", lines
        )
        self.assertIn(
            "+ python3 scripts/check-storage-ownership-contracts.py",
            lines,
        )
        self.assertLess(
            lines.index("+ python3 scripts/test-storage-ownership-contracts-v2.py"),
            lines.index("+ python3 scripts/check-storage-ownership-contracts.py"),
        )

    def test_ci_config_base_is_appended_once_and_shell_quoted(self) -> None:
        output = io.StringIO()
        base = "refs/heads/base branch;not-a-command"
        try:
            run_profiles(
                ["ci-config"],
                dry_run=True,
                output=output,
                storage_ownership_base=base,
            )
        except TypeError as error:
            self.fail(f"run_profiles does not accept a storage ownership base: {error}")

        checker_lines = [
            line
            for line in output.getvalue().splitlines()
            if "scripts/check-storage-ownership-contracts.py" in line
        ]
        self.assertEqual(
            checker_lines,
            [
                "+ python3 scripts/check-storage-ownership-contracts.py "
                f"--base-commit {shlex.quote(base)}"
            ],
        )

    def test_storage_ownership_base_requires_ci_config(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "storage ownership base requires the ci-config profile"
        ):
            run_profiles(
                ["fmt"],
                dry_run=True,
                output=io.StringIO(),
                storage_ownership_base="base-commit",
            )

    def test_hosted_ci_config_supplies_event_base_with_full_history(self) -> None:
        workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
        ci_config_job = workflow.split("\n  ci-config:\n", maxsplit=1)[1]

        self.assertIn("fetch-depth: 0", ci_config_job)
        self.assertIn("EVENT_NAME: ${{ github.event_name }}", ci_config_job)
        self.assertIn(
            "PR_BASE_SHA: ${{ github.event.pull_request.base.sha }}", ci_config_job
        )
        self.assertIn("PUSH_BASE_SHA: ${{ github.event.before }}", ci_config_job)
        self.assertIn('if [ "${EVENT_NAME}" = pull_request ]; then', ci_config_job)
        self.assertIn('elif [ "${EVENT_NAME}" = push ]; then', ci_config_job)
        self.assertIn('BASE_SHA="${PR_BASE_SHA}"', ci_config_job)
        self.assertIn('BASE_SHA="${PUSH_BASE_SHA}"', ci_config_job)
        self.assertIn(
            "STORAGE_OWNERSHIP_PROMOTION_BASE: 402c962c61543f1477e3e3e0ade2c293b9d05ad",
            ci_config_job,
        )
        self.assertIn(
            'PROMOTION_BASE_SHA="${STORAGE_OWNERSHIP_PROMOTION_BASE:-${BASE_SHA}}"',
            ci_config_job,
        )
        self.assertIn(
            'git merge-base --is-ancestor "${PROMOTION_BASE_SHA}" HEAD',
            ci_config_job,
        )
        invocation = (
            "python3 scripts/ci/run_profile.py ci-config "
            '--storage-ownership-base "${PROMOTION_BASE_SHA}"'
        )
        self.assertEqual(ci_config_job.count(invocation), 1)

    def test_full_profile_expands_named_profiles_once(self) -> None:
        expanded = expand_profiles(["full"])
        self.assertEqual(
            expanded,
            (
                "fmt",
                "clippy",
                "workspace-faer",
                "extensions",
                "docs",
                "coverage",
                "ci-config",
            ),
        )
        self.assertEqual(len(expanded), len(set(expanded)))

    def test_rocm_device_profile_runs_every_ignored_device_test(self) -> None:
        # #3014: the GPU-less lanes report the ROCm device tests "ignored"; this profile is the
        # one that runs them, so it must select them and must stay out of the hosted `full`.
        build, run = commands_for("rocm-device")
        for command in (build, run):
            self.assertIn(
                "-p tenferro-gpu -p tenferro-linalg --features rocm --cargo-profile ci",
                command,
            )
            self.assertIn(
                "--test rocm_engine --test rocm_fft --test rocm_contract",
                command,
            )
        self.assertTrue(build.endswith("--no-run"))
        self.assertTrue(
            run.startswith(
                "TENFERRO_REQUIRE_ROCM=1 python3 scripts/ci/rocm_device_record.py "
                "--output target/rocm-device/record.json -- cargo nextest run "
            )
        )
        self.assertIn("--run-ignored all --no-fail-fast", run)
        self.assertNotIn("rocm-device", expand_profiles(["full"]))
        workflow = (ROOT / ".github/workflows/CI_rocm.yml").read_text()
        self.assertIn("python3 scripts/ci/run_profile.py rocm-device", workflow)
        self.assertIn("runs-on: [self-hosted, rocm-gfx1150]", workflow)
        self.assertIn("name: rocm-device-record", workflow)
        triggers = workflow.split("\non:\n", 1)[1].split("\npermissions:", 1)[0]
        self.assertEqual(triggers.strip(), "workflow_dispatch:")

    def test_duplicate_profile_composition_is_deduplicated(self) -> None:
        expanded = expand_profiles(["workspace-faer", "full"])
        self.assertEqual(expanded[0], "workspace-faer")
        self.assertEqual(expanded.count("workspace-faer"), 1)

    def test_unknown_profile_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown CI profile"):
            expand_profiles(["expensive-typo"])

    def test_dry_run_prints_commands_without_executing(self) -> None:
        output = io.StringIO()
        with patch("scripts.ci.run_profile.subprocess.run") as run:
            run_profiles(["extensions"], dry_run=True, output=output)
        run.assert_not_called()
        self.assertIn("+ cargo test --manifest-path ext/sparse/Cargo.toml", output.getvalue())

    def test_python_children_use_selected_interpreter_not_path_python3(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            marker = temp / "selected-marker"
            selected = temp / "selected interpreter"
            selected.write_text(
                "#!/bin/sh\n"
                "printf 'selected\\n' > \"$PYTHON_MARKER\"\n"
            )
            selected.chmod(0o755)
            path_python = temp / "python3"
            path_python.write_text(
                "#!/bin/sh\n"
                "printf 'path-python3\\n' > \"$PYTHON_MARKER\"\n"
                "exit 1\n"
            )
            path_python.chmod(0o755)
            output = io.StringIO()

            with patch.dict(
                "scripts.ci.run_profile.PROFILE_COMMANDS",
                {"probe": ("python3 -c 'print(1)'",)},
            ), patch(
                "scripts.ci.run_profile.sys.executable", str(selected)
            ), patch.dict(
                "os.environ",
                {"PATH": str(temp), "PYTHON_MARKER": str(marker)},
                clear=True,
            ):
                run_profiles(["probe"], dry_run=False, output=output)

            self.assertEqual(marker.read_text(), "selected\n")
            self.assertEqual(
                output.getvalue(),
                "build-env guard: PASS (run_profile.py/probe)\n"
                "+ python3 -c 'print(1)'\n",
            )

    def test_shell_profile_children_receive_selected_interpreter(self) -> None:
        calls: list[tuple[str, dict[str, str]]] = []

        def record_run(command: str, **kwargs: object) -> None:
            calls.append((command, kwargs["env"]))  # type: ignore[arg-type]

        with patch.dict(
            "scripts.ci.run_profile.PROFILE_COMMANDS",
            {"docs": ("bash scripts/build_docs_site.sh",)},
        ), patch.dict("os.environ", {}, clear=True), patch(
            "scripts.ci.run_profile.subprocess.run", side_effect=record_run
        ):
            run_profiles(["docs"], dry_run=False, output=io.StringIO())

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "bash scripts/build_docs_site.sh")
        self.assertEqual(calls[0][1]["PYTHON"], sys.executable)

    def test_fast_preflight_delegates_profiles_without_redefining_them(self) -> None:
        source = (ROOT / "scripts" / "check-pr-fast.sh").read_text()
        self.assertIn("--ci-profile", source)
        self.assertIn("run_python scripts/ci/run_profile.py fmt", source)
        self.assertIn('run_python scripts/ci/run_profile.py "${profile_args[@]}"', source)
        self.assertNotIn("cargo nextest run --workspace", source)

    def test_fast_preflight_runs_ci_parity_clippy_for_code_changes(self) -> None:
        source = (ROOT / "scripts" / "check-pr-fast.sh").read_text()
        self.assertIn('if [[ "${change_class}" == "code" ]]; then', source)
        self.assertIn("run_python scripts/ci/run_profile.py clippy", source)
        self.assertIn("has_ci_profile clippy || has_ci_profile full", source)

    def test_fast_preflight_avoids_bash4_only_mapfile(self) -> None:
        source = (ROOT / "scripts" / "check-pr-fast.sh").read_text()
        self.assertNotIn("mapfile", source)
        self.assertIn("while IFS= read -r field", source)

    def test_create_pr_forwards_focused_tests(self) -> None:
        source = (ROOT / "scripts" / "create-pr.sh").read_text()
        self.assertIn("bash scripts/check-pr-fast.sh", source)
        self.assertIn("FOCUSED_TESTS=()", source)
        self.assertIn("--test)", source)
        self.assertIn('fast_gate_args+=(--test "$command")', source)
        self.assertIn("Focused local verification", source)
        self.assertIn("python3 scripts/repository-rules-review.py", source)
        self.assertNotIn("--ci-profile local-gate", source)
        self.assertNotIn("cargo nextest run --workspace --release", source)
        self.assertNotIn("cargo llvm-cov", source)

    def test_create_pr_pushes_the_named_branch_not_its_base_upstream(self) -> None:
        source = (ROOT / "scripts" / "create-pr.sh").read_text()
        self.assertIn('git push -u origin "$current_branch"', source)
        self.assertNotIn(
            "git rev-parse --abbrev-ref --symbolic-full-name '@{upstream}'",
            source,
        )

    def test_remediation_workflow_uses_focused_tests_before_pr(self) -> None:
        source = (
            ROOT / "ai" / "contribution-workflows" / "repository-remediation.md"
        ).read_text()
        self.assertIn("bash scripts/check-pr-fast.sh", source)
        self.assertIn("--test 'cargo test -p tenferro-tensor", source)
        self.assertNotIn("--ci-profile local-gate", source)
        self.assertNotIn("cargo test --workspace --release", source)
        self.assertNotIn("cargo llvm-cov --workspace --release", source)

    def test_sccache_policy_preserves_incremental_ai_development(self) -> None:
        agents = (ROOT / "AGENTS.md").read_text()
        contributing = (ROOT / "CONTRIBUTING.md").read_text()
        design = (
            ROOT
            / "docs"
            / "superpowers"
            / "specs"
            / "2026-07-17-local-pr-gate-design.md"
        ).read_text()

        for source in (agents, contributing, design):
            self.assertIn("AI-assisted edit-test loops", source)
            self.assertRegex(source, r"Cargo\s+incremental compilation")

        self.assertNotIn(
            "Before the first workspace-wide local Rust build", agents
        )

    def test_policy_assigns_comprehensive_validation_to_hosted_ci(self) -> None:
        agents = (ROOT / "AGENTS.md").read_text()
        contributing = (ROOT / "CONTRIBUTING.md").read_text()
        old_design = (
            ROOT
            / "docs"
            / "superpowers"
            / "specs"
            / "2026-07-17-local-pr-gate-design.md"
        ).read_text()

        for source in (agents, contributing):
            self.assertIn("incremental=true", source)
            self.assertIn("documentation-only", source)
            self.assertIn("focused", source)
            self.assertIn("Hosted CI", source)
            self.assertNotIn("--ci-profile local-gate", source)

        self.assertIn("Superseded", old_design)
        self.assertIn("2026-07-17-lightweight-local-pr-gate-design.md", old_design)


if __name__ == "__main__":
    unittest.main()

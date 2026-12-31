import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.ci.change_policy import ChangeClass, classify_paths
from scripts.ci.run_profile import commands_for

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/check-isa-rules.py"
GUARD = ROOT / "scripts/ci/check_build_env.py"
EFFECTIVE_ERROR = "effective Cargo rustflags contain target-cpu/target-feature"
TEST_TARGET = "x86_64-unknown-linux-gnu"


def cargo_env(home):
    return {**{k: v for k, v in os.environ.items() if not k.endswith("RUSTFLAGS")},
            "CARGO_HOME": str(home), "CARGO_BUILD_TARGET": TEST_TARGET}

# Every entry point that builds, measures or publishes runs the shared guard
# (scripts/ci/check_build_env.py); a lane whose environment is clean is a no-op PASS.
GUARDED_ENTRY_POINTS = (
    "scripts/check-pr-fast.sh",
    "scripts/release-publish.py",
    "scripts/ci/check_dtype_symbols.py",
    "scripts/ci/run_profile.py",
    "scripts/ci/local_gpu_gate.py",
    "scripts/ci/rocm_device.sbatch",
    "scripts/ci/rocm_device_timing.sbatch",
    "scripts/bench-cpu.sh",
    "scripts/bench-pairwise-contraction.sh",
    "scripts/run-session-route-performance-gate.sh",
    "scripts/run-unification-performance-gate.sh",
    "scripts/incremental-householder-qr-performance.py",
    "scripts/verify-storage-traversal-performance.py",
    "scripts/capture-storage-element-access-baseline.py",
    "scripts/verify-storage-element-access-baseline.py",
)
GUARDED_WORKFLOW_JOBS = {
    ".github/workflows/ci.yml": ("placement", "clippy", "hdf5-adapter", "coverage"),
    ".github/workflows/ci-pr-workspace-tests.yml": ("api-surface",),
    ".github/workflows/CI_rocm.yml": ("rocm-device",),
    ".github/workflows/CI_gpu.yml": ("cuda-archive", "cuda-run"),
    ".github/workflows/runpod-gpu-test.yml": ("cuda-archive",),
    ".github/workflows/ci-cache-publish.yml": ("publish-cuda-archive",),
    ".github/workflows/oracle-replay-nightly.yml": ("oracle-replay",),
    ".github/workflows/nightly-release.yml": ("release-tests",),
    ".github/workflows/docs.yml": ("build",),
    ".github/workflows/creusot-proof.yml": ("prove",),
    ".github/workflows/weekly-forge.yml": ("workspace",),
}


def run_cli(script, *args, **env):
    clean = {k: v for k, v in os.environ.items() if "RUSTFLAGS" not in k}
    with tempfile.TemporaryDirectory() as tmp:
        clean.update(CARGO_HOME=str(Path(tmp) / "empty-home"), CARGO_BUILD_TARGET=TEST_TARGET)
        clean.update(env)
        return subprocess.run(
            [sys.executable, str(script), *args], cwd=tmp, env=clean,
            text=True, capture_output=True,
        )


def run(*args, **env):
    return run_cli(SCRIPT, *args, **env)


class IsaRulesTests(unittest.TestCase):
    def test_self_test_passes(self):
        result = run("--self-test")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_current_tree_passes(self):
        result = run()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_rustflags_target_cpu_fails(self):
        result = run(RUSTFLAGS="-C target-cpu=znver5")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RUSTFLAGS", result.stdout)

    def test_ci_runs_gate(self):
        self.assertIn("python3 scripts/check-isa-rules.py", commands_for("ci-config"))
        policy = classify_paths(["scripts/check-isa-rules.py"])
        self.assertIs(policy.change_class, ChangeClass.CI_ONLY)
        self.assertFalse(policy.run_gpu)


def run_guard(*args, **env):
    return run_cli(GUARD, *args, **env)


class BuildEnvGuardTests(unittest.TestCase):
    """The shared guard: one implementation, every build and measurement entry point."""

    def test_clean_environment_passes_and_names_the_lane(self):
        result = run_guard("--workflow", "ci.yml", "--job", "clippy")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ci.yml/clippy", result.stdout)

    def test_every_rustflags_family_variable_is_rejected(self):
        for variable in (
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
            "CARGO_BUILD_RUSTFLAGS",
            "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS",
        ):
            with self.subTest(variable=variable):
                separator = "\x1f" if variable == "CARGO_ENCODED_RUSTFLAGS" else " "
                result = run_guard(**{variable: f"-C{separator}target-cpu=native"})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(variable if variable in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")
                              else EFFECTIVE_ERROR, result.stdout)

    def test_symlinked_root_uses_the_physical_ancestors(self):
        """Cargo reads its config from the physical directory, so the guard must too."""

        # The platform temp directory may itself sit behind a symlink; only the
        # explicit link below should be resolved by the guard.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            physical = base / "workspace"
            project = physical / "project"
            project.mkdir(parents=True)
            config = physical / ".cargo" / "config.toml"
            config.parent.mkdir()
            config.write_text('[build]\nrustflags = ["-C", "target-cpu=native"]\n')
            link = base / "link"
            try:
                link.symlink_to(project, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("this platform cannot create directory symlinks")
            self.assertEqual(link.resolve(), project)
            result = run_guard("--root", str(link))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertIn(EFFECTIVE_ERROR, result.stdout)

    def test_environment_override_does_not_blame_inactive_target_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config = root / ".cargo" / "config.toml"
            config.parent.mkdir()
            config.write_text(
                '[target.aarch64-unknown-linux-gnu]\n'
                'rustflags = "-C target-cpu=native"\n'
            )
            result = run_guard(
                "--root", str(root), CARGO_BUILD_RUSTFLAGS="-C target-cpu=native"
            )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(EFFECTIVE_ERROR, result.stdout)
        self.assertNotIn(str(config), result.stdout + result.stderr)

    def test_guard_checks_explicit_repo_root_from_outside_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "checkout"
            config = root / ".cargo" / "config.toml"
            config.parent.mkdir(parents=True)
            config.write_text('[build]\nrustflags = "-C target-cpu=native"\n')
            result = run_guard("--root", str(root))
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stderr, "")
            self.assertIn(EFFECTIVE_ERROR, result.stdout)

    def test_dtype_symbol_scan_checks_config_after_stripping_environment(self):
        from scripts.ci.check_build_env import isa_flag_errors

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / ".cargo" / "config.toml"
            config.parent.mkdir()
            config.write_text('[build]\nrustflags = ["-C", "target-cpu=native"]\n')
            home_config = root / "cargo-home" / "config.toml"
            home_config.parent.mkdir()
            home_config.write_text('[build]\nrustflags = ["-C", "target-feature=+avx2"]\n')
            cwd = root / "caller"
            cwd.mkdir()
            env = {**cargo_env(home_config.parent), "RUSTFLAGS": "-D warnings"}
            self.assertEqual(isa_flag_errors(env, root=cwd), [])
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/ci/check_dtype_symbols.py")],
                cwd=cwd, env=env, text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, "")
            self.assertIn(f"error: check_dtype_symbols.py: {EFFECTIVE_ERROR}", result.stderr)

    def test_rule_is_implemented_only_in_the_shared_guard(self):
        sources = [
            path
            for path in (ROOT / "scripts").rglob("*.py")
            if "tests" not in path.parts
        ]
        holders = [path for path in sources if "ISA_FLAG = re.compile" in path.read_text()]
        self.assertEqual(holders, [GUARD])

    def test_isa_rules_gate_uses_the_shared_guard(self):
        self.assertIn("check_build_env", SCRIPT.read_text())

    def test_every_build_entry_point_calls_the_guard(self):
        for relative in GUARDED_ENTRY_POINTS:
            with self.subTest(entry_point=relative):
                self.assertIn("check_build_env", (ROOT / relative).read_text())

    def test_run_profile_rejects_a_forbidden_environment_before_building(self):
        from scripts.ci.run_profile import run_profiles

        with patch.dict("os.environ", {"RUSTFLAGS": "-C target-cpu=native"}), patch(
            "scripts.ci.run_profile.subprocess.run"
        ) as run, self.assertRaisesRegex(RuntimeError, "RUSTFLAGS"):
            run_profiles(["fmt"], dry_run=False, output=io.StringIO())
        run.assert_not_called()

    def test_dtype_symbol_scan_accepts_clean_config_and_env_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "cargo-home"
            home.mkdir()
            (home / "config.toml").write_text('[build]\nrustflags = ["-D", "warnings"]\n')
            (root / ".cargo").mkdir()
            (root / ".cargo/config.toml").write_text(
                '[target.x86_64-unknown-linux-gnu]\nrustflags = "-D warnings"\n'
            )
            cwd = root / "caller"
            cwd.mkdir()
            target = root / "target"
            release = target / "reduced" / "release"
            release.mkdir(parents=True)
            (release / "libtenferro_size_probe.so").touch()
            bin_dir = root / "bin"
            bin_dir.mkdir()
            for name in ("cargo", "nm"):
                command = bin_dir / name
                command.write_text(
                    '#!/bin/sh\ntest "${CARGO_BUILD_RUSTFLAGS+x}" != x\n' if name == "cargo"
                    else '#!/bin/sh\nexit 0\n'
                )
                command.chmod(0o755)
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/ci/check_dtype_symbols.py"),
                 "--target-dir", str(target)],
                cwd=cwd, env={"PATH": str(bin_dir), "CARGO_HOME": str(home),
                              "CARGO_BUILD_RUSTFLAGS": "-D warnings"},
                text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "PASS: no f32 / Complex<f32> tenferro symbols in the f64/c64-only probe\n")
            self.assertEqual(result.stderr, "")

    def test_dtype_symbol_scan_refuses_the_variables_it_used_to_pass_through(self):
        for variable in (
            "CARGO_BUILD_RUSTFLAGS",
            "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS",
        ):
            with self.subTest(variable=variable):
                result = run_cli(ROOT / "scripts/ci/check_dtype_symbols.py", **{variable: "-C target-cpu=native"})
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, "")
                self.assertIn(f"error: check_dtype_symbols.py: {EFFECTIVE_ERROR}", result.stderr)

    def test_every_build_workflow_lane_calls_the_guard(self):
        for relative, jobs in GUARDED_WORKFLOW_JOBS.items():
            text = (ROOT / relative).read_text()
            for job in jobs:
                with self.subTest(workflow=relative, job=job):
                    self.assertIn(f"check_build_env.py --workflow {Path(relative).name} --job {job}", text)


class EffectiveRustflagsTests(unittest.TestCase):
    """check_build_env evaluates Cargo's effective rustflags, not only the env."""

    def check(self, env, config_text=None, config_name="config.toml"):
        from scripts.ci.check_build_env import isa_flag_errors

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if config_text is not None:
                config = root / ".cargo" / config_name
                config.parent.mkdir(parents=True)
                config.write_text(config_text)
            env = {**cargo_env(root / "empty-home"), **env}
            return isa_flag_errors(env, "test", root=root)

    def test_clean_environment_and_config_pass(self):
        self.assertEqual(self.check({}), [])
        self.assertEqual(
            self.check({}, '[build]\nrustflags = ["-D", "warnings"]\n'), []
        )

    def test_unrelated_cfg_passes(self):
        self.assertEqual(self.check({"RUSTFLAGS": "--cfg=use_target_cpu_dispatch"}), [])

    def test_unrelated_path_in_cargo_probe_passes(self):
        with patch("scripts.ci.check_build_env._cargo_probe", return_value=[
            ["--out-dir", "/tmp/target-cpu=unrelated", "--cfg", "use_target_cpu_dispatch"]
        ]) as probe:
            self.assertEqual(self.check(
                {}, '[target.aarch64-unknown-linux-gnu]\nrustflags = "-C target-cpu=native"\n'
            ), [])
        probe.assert_called_once()

    def test_environment_rustflags_are_checked(self):
        for variable, value in (
            ("RUSTFLAGS", "-C target-cpu=native"),
            ("RUSTFLAGS", "-Ctarget_cpu=native"),
            ("RUSTFLAGS", "--codegen target-cpu=native"),
            ("RUSTFLAGS", "--codegen=target-feature=+avx2"),
            ("CARGO_ENCODED_RUSTFLAGS", "-C\x1ftarget-feature=+avx2"),
            ("CARGO_BUILD_RUSTFLAGS", "-C target-cpu=znver5"),
            ("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS", "-C target-feature=+avx2"),
        ):
            with self.subTest(variable=variable):
                errors = self.check({variable: value})
                self.assertEqual(len(errors), 1)
                self.assertIn(variable if variable in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")
                              else EFFECTIVE_ERROR, errors[0])

    def test_response_file_rustflags_are_checked(self):
        from scripts.ci.check_build_env import isa_flag_errors

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "flags.rsp").write_text("-Ctarget-cpu=native\n")
            for variable, value in (
                ("RUSTFLAGS", "@flags.rsp"),
                ("CARGO_ENCODED_RUSTFLAGS", "@flags.rsp"),
            ):
                with self.subTest(variable=variable):
                    env = {**cargo_env(root / "empty-home"), variable: value}
                    errors = isa_flag_errors(env, "test", root=root)
                    self.assertEqual(len(errors), 1)
                    self.assertIn("target-cpu/target-feature", errors[0])

    def test_response_file_in_configuration_rustflags_is_checked(self):
        from scripts.ci.check_build_env import isa_flag_errors

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "flags.rsp").write_text("-Ctarget-cpu=native\n")
            config = root / ".cargo" / "config.toml"
            config.parent.mkdir(parents=True)
            for config_text in (
                '[build]\nrustflags = ["@flags.rsp"]\n',
                '[build]\nrustflags = "@flags.rsp"\n',
                f'[target.{TEST_TARGET}]\nrustflags = ["@flags.rsp"]\n',
            ):
                with self.subTest(config=config_text):
                    config.write_text(config_text)
                    env = cargo_env(root / "empty-home")
                    errors = isa_flag_errors(env, "test", root=root)
                    self.assertEqual(len(errors), 1)
                    self.assertIn(EFFECTIVE_ERROR, errors[0])

    def test_effective_response_file_rustflags(self):
        from scripts.ci.check_build_env import isa_flag_errors

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            root = parent / "project"
            (parent / ".cargo").mkdir()
            (root / ".cargo").mkdir(parents=True)
            (parent / ".cargo/config.toml").write_text('[build]\nrustflags = ["@flags.rsp"]\n')
            (root / ".cargo/config.toml").write_text(
                '[build]\nrustflags = ["target-cpu=native"]\n'
                '[target.excluded]\nrustflags = ["@missing.rsp"]\n'
            )
            (root / "flags.rsp").write_bytes(b"--remap-path-prefix=quoted' -- path=other\r\n-C\n")
            env = cargo_env(parent / "empty-home")
            with patch("scripts.ci.check_build_env._cargo_probe",
                       return_value=[["@flags.rsp", "target-cpu=native"]]) as probe:
                errors = isa_flag_errors(env, "test", root=root)
                probe.assert_called_once_with(root.resolve(), env)
            self.assertEqual(len(errors), 1)
            self.assertIn(EFFECTIVE_ERROR, errors[0])

    def test_build_config_rustflags_are_checked(self):
        errors = self.check(
            {}, '[build]\nrustflags = ["-C", "target-cpu=native"]\n'
        )
        self.assertEqual(len(errors), 1)
        self.assertIn(EFFECTIVE_ERROR, errors[0])

    def test_per_target_config_rustflags_are_checked(self):
        errors = self.check(
            {},
            '[target.x86_64-unknown-linux-gnu]\n'
            'rustflags = ["-C", "target-feature=+avx2"]\n',
        )
        self.assertEqual(len(errors), 1)
        self.assertIn(EFFECTIVE_ERROR, errors[0])

    def test_legacy_cargo_config_filename_is_checked(self):
        errors = self.check(
            {},
            '[target.x86_64-unknown-linux-gnu]\n'
            'rustflags = "-C target-cpu=native"\n',
            config_name="config",
        )
        self.assertEqual(len(errors), 1)
        self.assertIn(EFFECTIVE_ERROR, errors[0])

    def test_cli_reads_config_from_working_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / ".cargo" / "config.toml"
            config.parent.mkdir(parents=True)
            config.write_text(
                '[target.x86_64-unknown-linux-gnu]\n'
                'rustflags = ["-C", "target-cpu=native"]\n'
            )
            env = {k: v for k, v in os.environ.items() if "RUSTFLAGS" not in k}
            env.update(CARGO_HOME=str(Path(tmp) / "empty-home"), CARGO_BUILD_TARGET=TEST_TARGET)
            result = subprocess.run(
                [sys.executable, str(GUARD)],
                cwd=tmp,
                env=env,
                text=True,
                capture_output=True,
            )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(EFFECTIVE_ERROR, result.stdout)

    def test_environment_rustflags_override_config_flags(self):
        config = '[target.x86_64-unknown-linux-gnu]\nrustflags = ["-C", "target-cpu=native"]\n'
        self.assertEqual(self.check({"RUSTFLAGS": ""}, config), [])
        self.assertEqual(
            self.check({"CARGO_ENCODED_RUSTFLAGS": "-D warnings"}, config), []
        )

    def test_empty_encoded_rustflags_shadow_plain_rustflags(self):
        self.assertEqual(self.check({"CARGO_ENCODED_RUSTFLAGS": "", "RUSTFLAGS": "-Ctarget-cpu=native"}), [])

    def test_matching_target_flags_override_build_and_inactive_targets(self):
        config = ('[build]\nrustflags = "-Ctarget-cpu=native"\n'
                  '[target.aarch64-unknown-linux-gnu]\nrustflags = "-Ctarget-feature=+neon"\n')
        for table in (f'target.{TEST_TARGET}', """target.'cfg(target_arch = "x86_64")'"""):
            with self.subTest(table=table):
                self.assertEqual(self.check({}, config + f'[{table}]\nrustflags = "-D warnings"\n'), [])
        self.assertIn(EFFECTIVE_ERROR, self.check({}, config)[0])
        self.assertIn(EFFECTIVE_ERROR, self.check({"CARGO_BUILD_TARGET": "aarch64-unknown-linux-gnu"}, config)[0])

    def test_invalid_config_rustflags_fail_closed(self):
        for value in ('42', '["-D", 42]'):
            with self.subTest(value=value):
                errors = self.check({}, f'[build]\nrustflags = {value}\n')
                self.assertIn("build.rustflags must be a string or an array of strings", errors[0])

    def test_cargo_environment_extends_arrays_and_strings(self):
        for table, variable in (
            ("build", "CARGO_BUILD_RUSTFLAGS"),
            ("target.x86_64-unknown-linux-gnu", "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS"),
        ):
            for flags in ('["-C", "target-cpu=native"]', '"-C target-cpu=native"'):
                with self.subTest(table=table, flags=flags):
                    errors = self.check({variable: "-D warnings"}, f'[{table}]\nrustflags = {flags}\n')
                    self.assertEqual(len(errors), 1)
                    self.assertIn(EFFECTIVE_ERROR, errors[0])

    def test_split_option_completed_by_cargo_environment(self):
        errors = self.check(
            {"CARGO_BUILD_RUSTFLAGS": "target-cpu=native"},
            '[build]\nrustflags = ["-C"]\n',
        )
        self.assertEqual(len(errors), 1)
        self.assertIn(EFFECTIVE_ERROR, errors[0])

    def test_config_includes_and_failures(self):
        from scripts.ci.check_build_env import isa_flag_errors

        with tempfile.TemporaryDirectory() as tmp:
            # Config validation errors use physical paths.
            root = Path(tmp).resolve()
            config = root / ".cargo" / "config.toml"
            nested = config.parent / "nested"
            nested.mkdir(parents=True)
            included = nested / "included.toml"
            config.write_text('include = ["nested/included.toml", {path = "missing.toml", optional = true}]\n')
            included.write_text('include = ["flags.toml"]\n')
            flags = nested / "flags.toml"
            flags.write_text('[build]\nrustflags = ["-C", "target-cpu=native"]\n')
            env = cargo_env(root / "empty-home")

            def check():
                return isa_flag_errors(env, root=root)

            self.assertIn(EFFECTIVE_ERROR, check()[0])
            included.write_text('include = ["flags.toml"]\n[build]\nrustflags = "-D warnings"\n')
            flags.write_text('[build]\nrustflags = "-C target-cpu=native"\n')
            self.assertEqual(check(), [])
            flags.write_text('include = ["../config.toml"]\n')
            self.assertEqual(check(), [f"{nested / '../config.toml'}: Cargo config include cycle"])
            flags.write_text('invalid = [')
            self.assertEqual(check(), [f"{flags}: malformed Cargo config TOML"])
            with patch.object(Path, "read_text", side_effect=PermissionError):
                self.assertEqual(check(), [f"{config}: cannot read Cargo config"])
            flags.unlink()
            self.assertEqual(check(), [f"{flags}: Cargo config file not found"])

    def test_extensionless_config_wins_over_config_toml(self):
        from scripts.ci.check_build_env import isa_flag_errors

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cargo = root / ".cargo"
            cargo.mkdir()
            (cargo / "config").write_text("[build]\nrustflags = [\"-D\", \"warnings\"]\n")
            (cargo / "config.toml").write_text(
                '[target.x86_64-unknown-linux-gnu]\n'
                'rustflags = ["-C", "target-cpu=native"]\n'
            )
            errors = isa_flag_errors(
                {"CARGO_HOME": str(root / "empty-home")}, "test", root=root
            )
        self.assertEqual(errors, [])

    def test_ancestor_and_cargo_home_configs_are_checked(self):
        from scripts.ci.check_build_env import isa_flag_errors

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subdir = root / "crates" / "x"
            subdir.mkdir(parents=True)
            config = root / ".cargo" / "config.toml"
            config.parent.mkdir()
            config.write_text(
                '[target.x86_64-unknown-linux-gnu]\n'
                'rustflags = ["-C", "target-cpu=native"]\n'
            )
            errors = isa_flag_errors(
                cargo_env(root / "empty-home"), "test", root=subdir
            )
            self.assertEqual(len(errors), 1)
            self.assertIn(EFFECTIVE_ERROR, errors[0])

            global_home = root / "cargo-home"
            global_home.mkdir()
            (global_home / "config.toml").write_text(
                '[build]\nrustflags = ["-C", "target-feature=+avx2"]\n'
            )
            config.write_text(f'[target.{TEST_TARGET}]\nrustflags = "-D warnings"\n')
            self.assertEqual(isa_flag_errors(cargo_env(global_home), root=subdir), [])
            config.unlink()
            self.assertIn(EFFECTIVE_ERROR, isa_flag_errors(cargo_env(global_home), root=subdir)[0])


if __name__ == "__main__":
    unittest.main()

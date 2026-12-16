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

# Every entry point that builds, measures or publishes runs the shared guard
# (scripts/ci/check_build_env.py); a lane whose environment is clean is a no-op PASS.
GUARDED_ENTRY_POINTS = (
    "scripts/check-pr-fast.sh",
    "scripts/release-publish.py",
    "scripts/ci/check_dtype_symbols.py",
    "scripts/ci/run_profile.py",
    "scripts/ci/local_gpu_gate.py",
    "scripts/bench-cpu.sh",
    "scripts/bench-mps-inner-product.sh",
    "scripts/bench-pairwise-contraction.sh",
    "scripts/run-session-route-performance-gate.sh",
    "scripts/run-unification-performance-gate.sh",
    "scripts/incremental-householder-qr-performance.py",
    "scripts/verify-storage-traversal-performance.py",
    "scripts/capture-storage-element-access-baseline.py",
    "scripts/verify-storage-element-access-baseline.py",
)
GUARDED_WORKFLOW_JOBS = {
    ".github/workflows/ci.yml": ("placement", "clippy", "fftw", "hdf5-adapter", "coverage"),
    ".github/workflows/ci-pr-workspace-tests.yml": ("api-surface",),
    ".github/workflows/CI_rocm.yml": ("rocm-device",),
    ".github/workflows/CI_gpu.yml": ("cuda-archive", "cuda-run"),
    ".github/workflows/runpod-gpu-test.yml": ("cuda-archive",),
    ".github/workflows/ci-cache-publish.yml": ("publish-cuda-archive",),
    ".github/workflows/oracle-replay-nightly.yml": ("oracle-replay",),
    ".github/workflows/docs.yml": ("build",),
    ".github/workflows/creusot-proof.yml": ("prove",),
}


def run_cli(script, *args, **env):
    clean = {k: v for k, v in os.environ.items() if "RUSTFLAGS" not in k}
    with tempfile.TemporaryDirectory() as tmp:
        clean.update(CARGO_HOME=str(Path(tmp) / "empty-home"))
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
                result = run_guard(**{variable: "-C target-cpu=native"})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(variable, result.stdout)

    def test_guard_checks_explicit_repo_root_from_outside_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "checkout"
            config = root / ".cargo" / "config.toml"
            config.parent.mkdir(parents=True)
            config.write_text('[build]\nrustflags = "-C target-cpu=native"\n')
            result = run_guard("--root", str(root))
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stderr, "")
            self.assertEqual(
                result.stdout,
                f"error: local: {config}: build.rustflags contains target-cpu/target-feature; "
                "remove the ISA override from the Cargo configuration\n"
                "check-build-env: FAIL (1 errors, lane local)\n",
            )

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
            env = {"RUSTFLAGS": "-D warnings", "CARGO_HOME": str(home_config.parent)}
            self.assertEqual(isa_flag_errors(env, root=cwd), [])
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/ci/check_dtype_symbols.py")],
                cwd=cwd, env=env, text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, "")
            self.assertEqual(
                result.stderr,
                f"error: check_dtype_symbols.py: {config}: build.rustflags contains "
                "target-cpu/target-feature; remove the ISA override from the Cargo configuration\n"
                f"error: check_dtype_symbols.py: {home_config}: build.rustflags contains "
                "target-cpu/target-feature; remove the ISA override from the Cargo configuration\n",
            )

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
                self.assertEqual(
                    result.stderr,
                    f"error: check_dtype_symbols.py: {variable} contains target-cpu/target-feature "
                    "('-C target-cpu=native'); unset it, e.g. "
                    "`env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS ...`\n",
                )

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
            env = {"CARGO_HOME": str(root / "empty-home"), **env}
            return isa_flag_errors(env, "test", root=root)

    def test_clean_environment_and_config_pass(self):
        self.assertEqual(self.check({}), [])
        self.assertEqual(
            self.check({}, '[build]\nrustflags = ["-D", "warnings"]\n'), []
        )

    def test_environment_rustflags_are_checked(self):
        for variable, value in (
            ("RUSTFLAGS", "-C target-cpu=native"),
            ("CARGO_ENCODED_RUSTFLAGS", "-C\x1ftarget-feature=+avx2"),
            ("CARGO_BUILD_RUSTFLAGS", "-C target-cpu=znver5"),
            ("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS", "-C target-feature=+avx2"),
        ):
            with self.subTest(variable=variable):
                errors = self.check({variable: value})
                self.assertEqual(len(errors), 1)
                self.assertIn(variable, errors[0])

    def test_build_config_rustflags_are_checked(self):
        errors = self.check(
            {}, '[build]\nrustflags = ["-C", "target-cpu=native"]\n'
        )
        self.assertEqual(len(errors), 1)
        self.assertIn("build.rustflags", errors[0])

    def test_per_target_config_rustflags_are_checked(self):
        errors = self.check(
            {},
            '[target.x86_64-unknown-linux-gnu]\n'
            'rustflags = ["-C", "target-feature=+avx2"]\n',
        )
        self.assertEqual(len(errors), 1)
        self.assertIn("target.x86_64-unknown-linux-gnu.rustflags", errors[0])

    def test_legacy_cargo_config_filename_is_checked(self):
        errors = self.check(
            {},
            '[target.x86_64-unknown-linux-gnu]\n'
            'rustflags = "-C target-cpu=native"\n',
            config_name="config",
        )
        self.assertEqual(len(errors), 1)
        self.assertIn("target.x86_64-unknown-linux-gnu.rustflags", errors[0])

    def test_cli_reads_config_from_working_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / ".cargo" / "config.toml"
            config.parent.mkdir(parents=True)
            config.write_text(
                '[target.x86_64-unknown-linux-gnu]\n'
                'rustflags = ["-C", "target-cpu=native"]\n'
            )
            env = {k: v for k, v in os.environ.items() if "RUSTFLAGS" not in k}
            env["CARGO_HOME"] = str(Path(tmp) / "empty-home")
            result = subprocess.run(
                [sys.executable, str(GUARD)],
                cwd=tmp,
                env=env,
                text=True,
                capture_output=True,
            )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("target.x86_64-unknown-linux-gnu.rustflags", result.stdout)

    def test_environment_rustflags_override_config_flags(self):
        config = '[target.x86_64-unknown-linux-gnu]\nrustflags = ["-C", "target-cpu=native"]\n'
        self.assertEqual(self.check({"RUSTFLAGS": ""}, config), [])
        self.assertEqual(
            self.check({"CARGO_ENCODED_RUSTFLAGS": "-D warnings"}, config), []
        )

    def test_cargo_environment_extends_arrays_and_strings(self):
        for table, variable in (
            ("build", "CARGO_BUILD_RUSTFLAGS"),
            ("target.x86_64-unknown-linux-gnu", "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS"),
        ):
            for flags in ('["-C", "target-cpu=native"]', '"-C target-cpu=native"'):
                with self.subTest(table=table, flags=flags):
                    errors = self.check({variable: "-D warnings"}, f'[{table}]\nrustflags = {flags}\n')
                    self.assertEqual(len(errors), 1)
                    self.assertTrue(errors[0].endswith(
                        f": {table}.rustflags contains target-cpu/target-feature; "
                        "remove the ISA override from the Cargo configuration"
                    ), errors)

    def test_config_includes_and_failures(self):
        from scripts.ci.check_build_env import isa_flag_errors

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / ".cargo" / "config.toml"
            nested = config.parent / "nested"
            nested.mkdir(parents=True)
            included = nested / "included.toml"
            config.write_text('include = ["nested/included.toml", {path = "missing.toml", optional = true}]\n')
            included.write_text('include = ["flags.toml"]\n')
            flags = nested / "flags.toml"
            flags.write_text('[build]\nrustflags = ["-C", "target-cpu=native"]\n')
            env = {"CARGO_HOME": str(root / "empty-home")}

            def check():
                return isa_flag_errors(env, root=root)

            self.assertEqual(check(), [
                f"{flags}: build.rustflags contains target-cpu/target-feature; "
                "remove the ISA override from the Cargo configuration"
            ])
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
                {"CARGO_HOME": str(root / "empty-home")}, "test", root=subdir
            )
            self.assertEqual(len(errors), 1)
            self.assertIn("target.x86_64-unknown-linux-gnu.rustflags", errors[0])

            global_home = root / "cargo-home"
            global_home.mkdir()
            (global_home / "config.toml").write_text(
                '[build]\nrustflags = ["-C", "target-feature=+avx2"]\n'
            )
            errors = isa_flag_errors(
                {"CARGO_HOME": str(global_home)}, "test", root=root / "sub"
            )
            self.assertEqual(len(errors), 2)
            self.assertTrue(any("build.rustflags" in error for error in errors))


if __name__ == "__main__":
    unittest.main()

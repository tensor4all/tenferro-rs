import io
import os
import subprocess
import sys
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


def run(*args, **env):
    clean = {k: v for k, v in os.environ.items() if "RUSTFLAGS" not in k}
    clean.update(env)
    return subprocess.run([sys.executable, str(SCRIPT), *args], env=clean, text=True, capture_output=True)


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
    clean = {k: v for k, v in os.environ.items() if "RUSTFLAGS" not in k}
    clean.update(env)
    return subprocess.run(
        [sys.executable, str(GUARD), *args], env=clean, text=True, capture_output=True
    )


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

    def test_dtype_symbol_scan_refuses_the_variables_it_used_to_pass_through(self):
        for variable in (
            "CARGO_BUILD_RUSTFLAGS",
            "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS",
        ):
            with self.subTest(variable=variable):
                result = subprocess.run(
                    [sys.executable, str(ROOT / "scripts/ci/check_dtype_symbols.py")],
                    env={
                        k: v
                        for k, v in os.environ.items()
                        if "RUSTFLAGS" not in k
                    }
                    | {variable: "-C target-cpu=native"},
                    text=True,
                    capture_output=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(variable, result.stdout + result.stderr)

    def test_every_build_workflow_lane_calls_the_guard(self):
        for relative, jobs in GUARDED_WORKFLOW_JOBS.items():
            text = (ROOT / relative).read_text()
            for job in jobs:
                with self.subTest(workflow=relative, job=job):
                    self.assertIn(f"check_build_env.py --workflow {Path(relative).name} --job {job}", text)


if __name__ == "__main__":
    unittest.main()

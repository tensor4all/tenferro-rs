import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEVICE_SCRIPT = ROOT / "scripts/ci/rocm_device.sbatch"
TIMING_SCRIPT = ROOT / "scripts/ci/rocm_device_timing.sbatch"

REQUIRED_LIBRARIES = (
    "libamdhip64.so",
    "librocblas.so",
    "librocfft.so",
    "librocsolver.so",
    "libhiptensor.so",
)


class RocmDeviceJobTests(unittest.TestCase):
    def make_repo(self, directory: Path) -> tuple[str, str]:
        repo = directory / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
        (repo / "README.md").write_text("one\n")
        subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "one"], cwd=repo, check=True)
        subprocess.run(["git", "branch", "-M", "main"], cwd=repo, check=True)
        first = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, check=True, text=True, capture_output=True
        ).stdout.strip()
        subprocess.run(["git", "tag", "v0.1.0", first], cwd=repo, check=True)
        (repo / "README.md").write_text("two\n")
        subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "two"], cwd=repo, check=True)
        second = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, check=True, text=True, capture_output=True
        ).stdout.strip()
        return repo, first, second

    def make_tools(
        self,
        directory: Path,
        *,
        gfx: str = "gfx1150",
        missing: tuple[str, ...] = (),
    ) -> tuple[dict[str, str], Path]:
        bin_dir = directory / "bin"
        libs = directory / "libs"
        bin_dir.mkdir()
        libs.mkdir()
        (bin_dir / "rocminfo").write_text(f"#!/bin/sh\nprintf '  Name:   {gfx}\\n'\n")
        (bin_dir / "cargo").write_text(
            "#!/bin/sh\nif [ \"$1\" = nextest ]; then echo 'cargo-nextest 0.9.0'; exit 0; fi\nexit 0\n"
        )
        (bin_dir / "find").write_text("#!/bin/sh\nexit 1\n")
        lines = []
        for name in REQUIRED_LIBRARIES:
            if name in missing:
                continue
            path = libs / name
            path.write_text("")
            lines.append(f"{name} (libc6,x86-64) => {path}")
        (bin_dir / "ldconfig").write_text(
            "#!/bin/sh\ncat <<'EOF'\n" + "\n".join(lines) + "\nEOF\n"
        )
        for tool in ("rocminfo", "cargo", "find", "ldconfig"):
            (bin_dir / tool).chmod(0o755)
        env = os.environ.copy()
        env["PATH"] = f"{bin_dir}:{env['PATH']}"
        env["HOME"] = str(directory)
        env["ROCM_DEVICE_WORK_ROOT"] = str(directory / "work")
        return env, bin_dir

    def run_script(self, script: Path, args: list[str], env: dict[str, str]):
        return subprocess.run(
            ["bash", str(script), *args],
            env=env,
            text=True,
            capture_output=True,
        )

    def test_device_script_dry_run_accepts_gfx1150_and_gfx1151(self):
        for gfx in ("gfx1150", "gfx1151"):
            with self.subTest(gfx=gfx), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                repo, first, second = self.make_repo(directory)
                env, _ = self.make_tools(directory, gfx=gfx)
                result = self.run_script(
                    DEVICE_SCRIPT,
                    ["--dry-run", "--repo-dir", str(repo), second],
                    env,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(f"gfx_target={gfx}", result.stdout)
                self.assertIn(f"commit={second}", result.stdout)
                self.assertIn("dry-run ok", result.stdout)

    def test_device_script_accepts_release_tag_and_refuses_fork_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            repo, first, _ = self.make_repo(directory)
            env, _ = self.make_tools(directory)
            subprocess.run(["git", "checkout", "-q", "-b", "release-only"], cwd=repo, check=True)
            (repo / "README.md").write_text("release\n")
            subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "release"], cwd=repo, check=True)
            release_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repo, check=True, text=True, capture_output=True
            ).stdout.strip()
            subprocess.run(["git", "tag", "v0.2.0", release_sha], cwd=repo, check=True)
            subprocess.run(["git", "checkout", "-q", "main"], cwd=repo, check=True)
            tagged = self.run_script(
                DEVICE_SCRIPT, ["--dry-run", "--repo-dir", str(repo), release_sha], env
            )
            self.assertEqual(tagged.returncode, 0, tagged.stdout + tagged.stderr)
            self.assertIn("allowed by release-tag", tagged.stdout)

            subprocess.run(["git", "checkout", "-q", "-b", "fork-pr-head"], cwd=repo, check=True)
            (repo / "README.md").write_text("fork\n")
            subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "fork"], cwd=repo, check=True)
            fork_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repo, check=True, text=True, capture_output=True
            ).stdout.strip()
            refused = self.run_script(
                DEVICE_SCRIPT, ["--dry-run", "--repo-dir", str(repo), fork_sha], env
            )
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("refusing", refused.stderr)

    def test_device_script_accepts_redesign_one_route_branch(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            repo, _, _ = self.make_repo(directory)
            env, _ = self.make_tools(directory)
            subprocess.run(
                ["git", "checkout", "-q", "-b", "redesign/one-route"],
                cwd=repo,
                check=True,
            )
            (repo / "README.md").write_text("redesign\n")
            subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "redesign"], cwd=repo, check=True)
            redesign_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repo, check=True, text=True, capture_output=True
            ).stdout.strip()
            subprocess.run(["git", "checkout", "-q", "main"], cwd=repo, check=True)
            result = self.run_script(
                DEVICE_SCRIPT, ["--dry-run", "--repo-dir", str(repo), redesign_sha], env
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("allowed by redesign/one-route", result.stdout)

    def test_device_script_stops_when_a_library_or_gfx_target_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            repo, _, second = self.make_repo(directory)
            env, _ = self.make_tools(directory, missing=("librocfft.so",))
            result = self.run_script(
                DEVICE_SCRIPT, ["--dry-run", "--repo-dir", str(repo), second], env
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing required ROCm library: librocfft.so", result.stderr)
            self.assertIn("tests are not skipped", result.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            repo, _, second = self.make_repo(directory)
            env, _ = self.make_tools(directory, gfx="gfx9999")
            result = self.run_script(
                DEVICE_SCRIPT, ["--dry-run", "--repo-dir", str(repo), second], env
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("unsupported gfx target", result.stderr)

    def test_timing_script_dry_run_plans_both_sides_alternating(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            repo, first, second = self.make_repo(directory)
            env, _ = self.make_tools(directory)
            result = self.run_script(
                TIMING_SCRIPT,
                ["--dry-run", "--repo-dir", str(repo), "--before", first, "--after", second],
                env,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(f"before={first}", result.stdout)
            self.assertIn(f"after={second}", result.stdout)
            self.assertIn("rounds=4", result.stdout)
            self.assertIn("dry-run ok", result.stdout)

    def test_slurm_scripts_keep_the_exclusive_and_guard_contract(self):
        device = DEVICE_SCRIPT.read_text()
        timing = TIMING_SCRIPT.read_text()
        for text in (device, timing):
            self.assertIn("#SBATCH --exclusive", text)
            self.assertIn("#SBATCH --nice=30000", text)
            self.assertIn("check_build_env.py", text)
        self.assertIn("python3 scripts/ci/run_profile.py rocm-device", device)
        self.assertIn("record.json", device)
        self.assertIn("origin/main", device)
        self.assertIn("redesign/one-route", device)


if __name__ == "__main__":
    unittest.main()

"""#3241: the must-use and let_underscore_drop lint policy and its arguments."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.ci.run_profile import commands_for


ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "scripts/ci/tests/fixtures"
FOCUSED = (
    "cargo clippy --no-deps -p tenferro-ad -p tenferro-gpu --lib -- "
    "-D warnings -D let_underscore_drop"
)


def cargo_binary() -> str | None:
    found = shutil.which("cargo")
    if found:
        return found
    fallback = Path.home() / ".cargo" / "bin" / "cargo"
    return str(fallback) if fallback.is_file() else None


class MustUseLintPolicyTests(unittest.TestCase):
    def test_workspace_clippy_spells_unused_must_use_explicitly(self) -> None:
        workspace = commands_for("clippy")[0]
        self.assertIn("-D warnings", workspace)
        self.assertIn("-D unused_must_use", workspace)
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        self.assertIn(
            "cargo clippy --workspace --all-targets -- -D warnings -D unused_must_use "
            "-D clippy::missing_errors_doc -D clippy::missing_panics_doc",
            ci,
        )

    def test_focused_library_check_denies_let_underscore_drop(self) -> None:
        cuda = (
            "cargo clippy --no-deps -p tenferro-gpu --features cuda --lib -- "
            "-D warnings -D let_underscore_drop"
        )
        clippy = commands_for("clippy")
        self.assertIn(FOCUSED, clippy)
        self.assertIn(cuda, clippy)
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        self.assertIn(FOCUSED, ci)
        contributing = (ROOT / "CONTRIBUTING.md").read_text()
        self.assertIn(FOCUSED, contributing)
        self.assertIn(cuda, contributing)

    def test_fixture_diagnostics_by_code(self) -> None:
        cargo = cargo_binary()
        if cargo is None:
            self.skipTest("cargo is not installed in this job")
        for name, expect_fail in (("must_use_guard_fail", True), ("must_use_guard_pass", False)):
            with self.subTest(fixture=name), tempfile.TemporaryDirectory() as tmp:
                crate = Path(tmp)
                (crate / "src").mkdir()
                (crate / "Cargo.toml").write_text(
                    '[package]\nname = "must_use_fixture"\nversion = "0.0.0"\n'
                    "edition = \"2021\"\n[workspace]\n"
                )
                (crate / "src/lib.rs").write_text(
                    (FIXTURES / f"{name}.rs").read_text()
                )
                result = subprocess.run(
                    [
                        cargo,
                        "clippy",
                        "--offline",
                        "--message-format=json",
                        "--lib",
                        "--",
                        "-D",
                        "unused_must_use",
                        "-D",
                        "let_underscore_drop",
                    ],
                    cwd=crate,
                    env={**__import__("os").environ, "CARGO_TARGET_DIR": str(crate / "target")},
                    capture_output=True,
                    text=True,
                )
                codes = set()
                for line in result.stdout.splitlines():
                    try:
                        message = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if message.get("reason") != "compiler-message":
                        continue
                    code = message.get("message", {}).get("code")
                    if code and code.get("code"):
                        codes.add(code["code"])
                if expect_fail:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(codes, {"unused_must_use", "let_underscore_drop"})
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(codes, set())


if __name__ == "__main__":
    unittest.main()

"""Focused tests for the nightly release failure reporter."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "ci" / "report_nightly_release.sh"
LABEL = "nightly-release-failure"
TITLE = "Nightly release tests are failing"

STUB_GH = """#!{python}
import json, os, sys

args = sys.argv[1:]
calls_file = os.environ["GH_CALLS"]
issues_file = os.environ["ISSUES_STATE"]
labels_file = os.environ["LABELS_STATE"]


def labels():
    if not os.path.exists(labels_file):
        return set()
    return set(open(labels_file, encoding="utf-8").read().split())


def issues():
    if not os.path.exists(issues_file):
        return []
    return json.loads(open(issues_file, encoding="utf-8").read())


def record():
    with open(calls_file, "a", encoding="utf-8") as calls:
        calls.write(json.dumps(args) + "\\n")


record()

if args[:2] == ["label", "create"]:
    with open(labels_file, "a", encoding="utf-8") as state:
        state.write(args[2] + "\\n")
    sys.exit(0)
if args[:2] == ["run", "view"]:
    sys.stdout.write("- Release-optimized CPU tests\\n")
    sys.exit(0)
if args[:2] == ["issue", "list"]:
    found = issues()
    if "--label" in args:
        if os.environ.get("GH_FAIL_LOOKUP") == "1":
            sys.stderr.write("HTTP 502: Bad Gateway\\n")
            sys.exit(1)
        wanted = args[args.index("--label") + 1]
        if wanted not in labels():
            sys.stderr.write("the label %s was not found\\n" % wanted)
            sys.exit(1)
        found = [i for i in found if wanted in i.get("labels", [])]
    if "--search" in args:
        phrase = args[args.index("--search") + 1].replace(" in:title", "")
        found = [i for i in found if phrase in i["title"]]
    json.dump(found, sys.stdout)
    sys.exit(0)
if args[:2] == ["issue", "create"]:
    if "--label" in args and args[args.index("--label") + 1] not in labels():
        sys.stderr.write("could not add label: not found\\n")
        sys.exit(1)
    sys.stdout.write("https://example.invalid/tensor4all/tenferro-rs/issues/99\\n")
    sys.exit(0)
if args[:2] in (["issue", "comment"], ["issue", "close"]):
    sys.exit(0)
if args[:2] == ["issue", "edit"]:
    if "--add-label" in args and not set(args[args.index("--add-label") + 1:]).issubset(labels()):
        sys.stderr.write("could not add label: not found\\n")
        sys.exit(1)
    sys.exit(0)
sys.stderr.write("stub gh: unsupported command: " + " ".join(args) + "\\n")
sys.exit(1)
""".format(python=sys.executable)

RUN_URL = "https://example.invalid/tensor4all/tenferro-rs/actions/runs/1234"


class NightlyReleaseReporterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="nightly-release-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        stub = self.tmp / "gh"
        stub.write_text(STUB_GH, encoding="utf-8")
        stub.chmod(0o755)
        self.calls_path = self.tmp / "gh-calls.txt"
        self.issues_path = self.tmp / "issues.json"
        self.labels_path = self.tmp / "labels.txt"
        self.labels_path.write_text(LABEL + "\n", encoding="utf-8")

    def calls(self) -> list[list[str]]:
        if not self.calls_path.exists():
            return []
        return [json.loads(line) for line in self.calls_path.read_text().splitlines()]

    def calls_starting_with(self, *prefix: str) -> list[list[str]]:
        return [call for call in self.calls() if call[: len(prefix)] == list(prefix)]

    def run_script(
        self,
        result: str,
        issues: list[dict[str, object]] | None = None,
        *,
        labels: str = LABEL,
        fail_lookup: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        self.issues_path.write_text(json.dumps(issues or []), encoding="utf-8")
        self.labels_path.write_text(
            "".join(f"{name}\n" for name in labels.split(",") if name), encoding="utf-8"
        )
        env = {
            "PATH": f"{self.tmp}{os.pathsep}{os.environ['PATH']}",
            "HOME": os.environ.get("HOME", str(self.tmp)),
            "GH_REPO": "tensor4all/tenferro-rs",
            "GH_CALLS": str(self.calls_path),
            "ISSUES_STATE": str(self.issues_path),
            "LABELS_STATE": str(self.labels_path),
            "GH_FAIL_LOOKUP": "1" if fail_lookup else "0",
            "GITHUB_RUN_ID": "1234",
            "RUN_URL": RUN_URL,
            "HEAD_SHA": "f" * 40,
            "TEST_RESULT": result,
        }
        return subprocess.run(
            ["bash", str(SCRIPT)], cwd=ROOT, env=env, text=True, capture_output=True
        )

    def test_failure_creates_one_labelled_issue(self) -> None:
        completed = self.run_script("failure")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        creates = self.calls_starting_with("issue", "create")
        self.assertEqual(len(creates), 1)
        create = creates[0]
        self.assertIn(TITLE, create)
        self.assertIn(LABEL, create)
        self.assertEqual(len(self.calls_starting_with("label", "create")), 1)

    def test_failure_updates_the_labelled_tracker(self) -> None:
        issues = [{"number": 42, "title": TITLE, "labels": [LABEL]}]
        completed = self.run_script("failure", issues)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(self.calls_starting_with("issue", "create"), [])
        comments = self.calls_starting_with("issue", "comment")
        self.assertEqual(len(comments), 1)
        self.assertIn("42", comments[0])
        self.assertIn("f" * 40, comments[0][-1])

    def test_failure_adopts_a_title_only_tracker(self) -> None:
        issues = [{"number": 7, "title": TITLE, "labels": []}]
        completed = self.run_script("failure", issues, labels="")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(len(self.calls_starting_with("issue", "comment")), 1)
        self.assertEqual(len(self.calls_starting_with("issue", "edit")), 1)
        self.assertEqual(self.calls_starting_with("issue", "create"), [])

    def test_failure_refuses_ambiguous_trackers(self) -> None:
        issues = [
            {"number": 7, "title": "tracker one (renamed)", "labels": [LABEL]},
            {"number": 8, "title": "tracker two (renamed)", "labels": [LABEL]},
        ]
        completed = self.run_script("failure", issues)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("ambiguous", completed.stderr)
        self.assertEqual(self.calls_starting_with("issue", "create"), [])
        self.assertEqual(self.calls_starting_with("issue", "comment"), [])

    def test_failure_does_not_create_when_lookup_fails(self) -> None:
        completed = self.run_script("failure", fail_lookup=True)
        self.assertNotEqual(completed.returncode, 0)
        self.assertEqual(self.calls_starting_with("issue", "create"), [])

    def test_success_closes_the_tracker(self) -> None:
        issues = [{"number": 42, "title": TITLE, "labels": [LABEL]}]
        completed = self.run_script("success", issues)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(len(self.calls_starting_with("issue", "comment")), 1)
        closes = self.calls_starting_with("issue", "close")
        self.assertEqual(len(closes), 1)
        self.assertIn("42", closes[0])

    def test_success_without_tracker_does_nothing(self) -> None:
        completed = self.run_script("success")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            [call for call in self.calls() if call[:2] != ["issue", "list"]], []
        )

    def test_cancelled_or_skipped_run_does_nothing(self) -> None:
        issues = [{"number": 42, "title": TITLE, "labels": [LABEL]}]
        for result in ("cancelled", "skipped"):
            with self.subTest(result=result):
                self.calls_path.unlink(missing_ok=True)
                completed = self.run_script(result, issues)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertEqual(self.calls(), [])


if __name__ == "__main__":
    unittest.main()

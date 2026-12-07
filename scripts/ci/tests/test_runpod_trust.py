"""Trust decision of the RunPod `authorize` job for workflow_run PRs (#2981)."""

import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import runpod_trust  # noqa: E402

REPO = "tensor4all/tenferro-rs"


def fake_gh(role=("0", "write"), member=("0", "")):
    """A gh stub: role/member are (exit code, stdout-or-stderr)."""

    def gh(args):
        if "collaborators" in args[0]:
            code, out = role
            return subprocess.CompletedProcess(args, int(code), out + "\n", "")
        code, err = member
        return subprocess.CompletedProcess(args, int(code), "", err)

    return gh


class ClassifyTests(unittest.TestCase):
    def decide(self, **kwargs):
        return runpod_trust.main([REPO, "someone"], fake_gh(**kwargs))

    def test_write_role_author_is_authorized(self) -> None:
        self.assertEqual(self.decide(role=("0", "write"), member=("1", "HTTP 404")), 0)

    def test_admin_and_maintain_are_authorized(self) -> None:
        for role in ("admin", "maintain"):
            self.assertEqual(self.decide(role=("0", role), member=("1", "HTTP 404")), 0)

    def test_org_member_without_write_role_is_authorized(self) -> None:
        self.assertEqual(self.decide(role=("0", "read"), member=("0", "")), 0)

    def test_org_member_through_a_fork_is_authorized_by_classification(self) -> None:
        # A fork's author has no role on the base repository ("none"); the
        # head repository plays no part in the decision, only the author does.
        decision, _ = runpod_trust.classify("none", True)
        self.assertEqual(decision, runpod_trust.AUTHORIZE)
        self.assertEqual(self.decide(role=("0", "none"), member=("0", "")), 0)

    def test_outside_contributor_needs_manual_approval(self) -> None:
        for role in ("read", "triage", "none"):
            self.assertEqual(self.decide(role=("0", role), member=("1", "HTTP 404")), 1)

    def test_api_failures_never_authorize(self) -> None:
        # Role lookup fails, not a member.
        self.assertEqual(self.decide(role=("1", ""), member=("1", "HTTP 404")), 1)
        # Role lookup fails, membership lookup also fails (rate limit / 5xx).
        self.assertEqual(self.decide(role=("1", ""), member=("1", "HTTP 502")), 1)
        # Outsider role, membership lookup fails: unknown, not "member".
        self.assertEqual(self.decide(role=("0", "read"), member=("1", "HTTP 403")), 1)
        # Role lookup returns nothing.
        self.assertEqual(self.decide(role=("0", ""), member=("1", "HTTP 404")), 1)

    def test_classify_failure_is_manual(self) -> None:
        for role, member in ((None, None), (None, False), ("read", None)):
            self.assertEqual(runpod_trust.classify(role, member)[0], runpod_trust.MANUAL)

    def test_usage_error(self) -> None:
        self.assertEqual(runpod_trust.main([REPO], fake_gh()), 2)


if __name__ == "__main__":
    unittest.main()

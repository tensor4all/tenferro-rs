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
        if args[0].startswith("repos/"):
            code, out = role
            return subprocess.CompletedProcess(args, int(code), out + "\n", "")
        assert args[0].startswith("orgs/"), args
        code, err = member
        return subprocess.CompletedProcess(args, int(code), "", err)

    return gh


class OrgMemberOnlyTests(unittest.TestCase):
    """A fork PR author is authorized by org membership alone (#3007)."""

    def decide(self, **kwargs):
        return runpod_trust.main(["--org-member-only", REPO, "someone"], fake_gh(**kwargs))

    def test_member_is_authorized_whatever_the_repository_role(self) -> None:
        self.assertEqual(self.decide(role=("0", "none"), member=("0", "")), 0)

    def test_a_repository_role_never_authorizes_a_fork_author(self) -> None:
        for role in ("write", "maintain", "admin"):
            self.assertEqual(self.decide(role=("0", role), member=("1", "HTTP 404")), 1)

    def test_unreadable_membership_is_not_authorization(self) -> None:
        for err in ("HTTP 403", "HTTP 502", ""):
            self.assertEqual(self.decide(role=("0", "admin"), member=("1", err)), 1)

    def test_only_the_membership_endpoint_is_asked(self) -> None:
        calls = []
        inner = fake_gh(member=("0", ""))

        def gh(args):
            calls.append(args[0])
            return inner(args)

        self.assertEqual(runpod_trust.main(["--org-member-only", REPO, "someone"], gh), 0)
        self.assertEqual(calls[-1], "orgs/tensor4all/members/someone")

    def test_invalid_login_is_never_looked_up(self) -> None:
        def gh(args):
            raise AssertionError(args)

        self.assertEqual(runpod_trust.main(["--org-member-only", REPO, "../x"], gh), 1)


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

    def test_org_member_with_no_repository_role_is_authorized(self) -> None:
        # Classifier-level only; the fork boundary is covered by the workflow
        # contract test (fork rejection precedes the trust check).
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

    def test_membership_outcomes_are_distinct(self) -> None:
        def run(member):
            return runpod_trust.lookup(REPO, "someone", fake_gh(role=("0", "read"), member=member))[1]

        self.assertIs(run(("0", "")), True)
        self.assertIs(run(("1", "gh: Not Found (HTTP 404)")), False)
        self.assertIsNone(run(("1", "gh: Forbidden (HTTP 403)")))
        self.assertIsNone(run(("1", "HTTP 502 mentions 404 in passing")))
        self.assertIsNone(run(("1", "")))

    def test_reasons_name_the_failed_lookup(self) -> None:
        self.assertIn("role lookup failed", runpod_trust.classify(None, False)[1])
        self.assertIn("org-membership", runpod_trust.classify("read", None)[1])
        self.assertIn("both", runpod_trust.classify(None, None)[1])

    def test_403_is_visible_in_the_log(self) -> None:
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = runpod_trust.main([REPO, "someone"], fake_gh(role=("0", "read"), member=("1", "HTTP 403")))
        self.assertEqual(code, 1)
        self.assertIn("HTTP 403", buf.getvalue())
        self.assertIn("orgs/tensor4all/members", buf.getvalue())

    def test_invalid_login_is_manual_and_never_looked_up(self) -> None:
        calls = []

        def gh(args):
            # Fail loudly if any lookup is reached for an invalid login.
            calls.append(args)
            raise AssertionError(f"gh must not be called for an invalid login: {args}")

        for login in ("", "null", "../../orgs/x", "a/b", "a b", "-lead", "x" * 40, "a?b=1"):
            self.assertEqual(runpod_trust.main([REPO, login], gh), 1, login)
        self.assertEqual(calls, [])

    def test_valid_login_is_looked_up_on_both_endpoints(self) -> None:
        calls = []
        inner = fake_gh(role=("0", "write"), member=("1", "HTTP 404"))

        def gh(args):
            calls.append(args[0])
            return inner(args)

        self.assertEqual(runpod_trust.main([REPO, "x" * 39], gh), 0)
        self.assertEqual(
            calls,
            [f"repos/{REPO}/collaborators/{'x' * 39}/permission", f"orgs/tensor4all/members/{'x' * 39}"],
        )

    def test_classify_returns_exact_decision_and_reason(self) -> None:
        self.assertEqual(
            runpod_trust.classify("write", None),
            (runpod_trust.AUTHORIZE, "has 'write' repository role"),
        )
        self.assertEqual(
            runpod_trust.classify("read", True),
            (runpod_trust.AUTHORIZE, "is a member of the tensor4all organization"),
        )
        self.assertEqual(
            runpod_trust.classify("read", False),
            (runpod_trust.MANUAL, "has 'read' repository role and is not a tensor4all member"),
        )

    def test_classify_failure_is_manual(self) -> None:
        for role, member in ((None, None), (None, False), ("read", None)):
            self.assertEqual(runpod_trust.classify(role, member)[0], runpod_trust.MANUAL)

    def test_usage_error(self) -> None:
        self.assertEqual(runpod_trust.main([REPO], fake_gh()), 2)


if __name__ == "__main__":
    unittest.main()

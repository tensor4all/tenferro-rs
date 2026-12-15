"""Trust decision of the RunPod `authorize` job for workflow_run PRs (#2981)."""

import json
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
        self.assertEqual(calls, ["orgs/tensor4all/members/someone"])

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


BOT = "agent-swarm-shinaoka[bot]"
BOT_USER = {"login": BOT, "id": 366241980, "type": "Bot"}
APP = {"id": 6107529, "slug": "agent-swarm-shinaoka"}


def fake_app_gh(user=BOT_USER, app=APP, calls=None):
    """A gh stub for the swarm App lookups; `None` answers HTTP 404."""

    def gh(args):
        if calls is not None:
            calls.append(args[0])
        if args[0] == "users/agent-swarm-shinaoka%5Bbot%5D":
            payload = user
        elif args[0] == "apps/agent-swarm-shinaoka":
            payload = app
        else:
            raise AssertionError(f"unexpected lookup for the swarm App bot: {args}")
        if payload is None:
            return subprocess.CompletedProcess(args, 1, "", "gh: Not Found (HTTP 404)\n")
        return subprocess.CompletedProcess(args, 0, json.dumps(payload) + "\n", "")

    return gh


class SwarmAppExceptionTests(unittest.TestCase):
    """The swarm GitHub App bot is trusted on a same-repository PR only (#3173)."""

    def decide(self, login=BOT, head_repo=REPO, repository=REPO, org_only=False, **kwargs):
        argv = ["--org-member-only"] if org_only else []
        if head_repo is not None:
            argv += ["--head-repo", head_repo]
        return runpod_trust.main([*argv, repository, login], fake_app_gh(**kwargs))

    def test_all_three_conditions_authorize(self) -> None:
        calls = []
        self.assertEqual(self.decide(calls=calls), 0)
        self.assertEqual(calls, ["users/agent-swarm-shinaoka%5Bbot%5D", "apps/agent-swarm-shinaoka"])

    def test_wrong_app_id_is_refused(self) -> None:
        self.assertEqual(self.decide(app={**APP, "id": 6107530}), 1)
        self.assertEqual(self.decide(app={**APP, "id": "6107529"}), 1)
        self.assertEqual(self.decide(app={"slug": "agent-swarm-shinaoka"}), 1)

    def test_bot_login_with_type_user_is_refused(self) -> None:
        self.assertEqual(self.decide(user={**BOT_USER, "type": "User"}), 1)

    def test_bot_user_with_another_id_is_refused(self) -> None:
        self.assertEqual(self.decide(user={**BOT_USER, "id": 1}), 1)

    def test_fork_head_repository_is_refused(self) -> None:
        self.assertEqual(self.decide(head_repo="someone/tenferro-rs"), 1)
        self.assertEqual(self.decide(head_repo="null"), 1)
        self.assertEqual(self.decide(head_repo=None), 1)

    def test_other_repository_is_refused(self) -> None:
        other = "tensor4all/other"
        self.assertEqual(self.decide(repository=other, head_repo=other), 1)

    def test_fork_path_never_takes_the_exception(self) -> None:
        self.assertEqual(self.decide(org_only=True), 1)

    def test_failed_lookups_are_refused(self) -> None:
        self.assertEqual(self.decide(user=None), 1)
        self.assertEqual(self.decide(app=None), 1)

    def test_other_bot_or_app_is_refused_without_any_lookup(self) -> None:
        calls = []
        for login in ("dependabot[bot]", "agent-swarm-other[bot]", "AGENT-SWARM-SHINAOKA[bot]"):
            self.assertEqual(self.decide(login=login, calls=calls), 1, login)
        self.assertEqual(calls, [])
        # The same name as a plain user login takes the ordinary rules.
        outsider = fake_gh(role=("0", "read"), member=("1", "HTTP 404"))
        self.assertEqual(runpod_trust.main(["--head-repo", REPO, REPO, "agent-swarm-shinaoka"], outsider), 1)

    def test_other_app_answer_for_the_same_login_is_refused(self) -> None:
        self.assertEqual(self.decide(app={"id": 1, "slug": "agent-swarm-shinaoka"}), 1)

    def test_workflow_passes_the_head_repo_on_the_same_repo_path_only(self) -> None:
        text = (Path(__file__).resolve().parents[3] / ".github/workflows/runpod-gpu-test.yml").read_text()
        self.assertIn(
            'python3 scripts/ci/runpod_trust.py --head-repo "${pr_head_repo}" "${GITHUB_REPOSITORY}" "${login}"',
            text,
        )
        self.assertNotIn("--org-member-only --head-repo", text)

    def test_head_repo_does_not_change_ordinary_logins(self) -> None:
        member = fake_gh(role=("0", "read"), member=("0", ""))
        outsider = fake_gh(role=("0", "read"), member=("1", "HTTP 404"))
        self.assertEqual(runpod_trust.main(["--head-repo", REPO, REPO, "someone"], member), 0)
        self.assertEqual(runpod_trust.main(["--head-repo", REPO, REPO, "someone"], outsider), 1)
        self.assertEqual(runpod_trust.main(["--head-repo"], outsider), 2)


if __name__ == "__main__":
    unittest.main()

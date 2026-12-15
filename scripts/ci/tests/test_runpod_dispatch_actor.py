"""Unit tests for the manual-dispatch actor decision (owner policy 2026-12-16)."""

import io
import json
import unittest
from contextlib import redirect_stdout

from scripts.ci import runpod_dispatch_actor as dispatch_actor

REPO = "tensor4all/tenferro-rs"
BOT = "agent-swarm-shinaoka[bot]"


def bot_facts(**overrides) -> dict:
    facts = {
        "actor_login": BOT,
        "sender_login": BOT,
        "actor_type": "Bot",
        "actor_app_id": 6107529,
        "pr_head_repo": REPO,
        "pr_author": BOT,
        "pr_author_merged_prs": None,
    }
    return facts | overrides


def user_facts(**overrides) -> dict:
    facts = {
        "actor_login": "contributor",
        "sender_login": "contributor",
        "actor_type": "User",
        "actor_app_id": None,
        "pr_head_repo": REPO,
        "pr_author": "contributor",
        "pr_author_merged_prs": 3,
    }
    return facts | overrides


def run_main(facts) -> tuple[int, str]:
    stdout = io.StringIO()
    raw = facts if isinstance(facts, str) else json.dumps(facts)
    with redirect_stdout(stdout):
        code = dispatch_actor.main(io.StringIO(raw))
    return code, stdout.getvalue()


class DispatchActorTests(unittest.TestCase):
    def test_swarm_bot_app_is_allowed(self) -> None:
        allowed, reason = dispatch_actor.decide(bot_facts())
        self.assertTrue(allowed, reason)
        self.assertIn("App ID 6107529", reason)
        code, out = run_main(bot_facts())
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("allow: "), out)

    def test_author_with_merged_pr_is_allowed(self) -> None:
        allowed, reason = dispatch_actor.decide(user_facts(pr_author_merged_prs=1))
        self.assertTrue(allowed, reason)
        self.assertEqual(reason, f"PR author contributor has 1 merged PR(s) in {REPO}")
        # The actor need not be the author; the author's history decides.
        allowed, _ = dispatch_actor.decide(user_facts(actor_login="helper", sender_login="helper"))
        self.assertTrue(allowed)

    def test_author_without_merged_pr_is_refused(self) -> None:
        allowed, reason = dispatch_actor.decide(user_facts(pr_author_merged_prs=0))
        self.assertFalse(allowed)
        self.assertEqual(reason, f"PR author contributor has no merged PR in {REPO}")
        code, out = run_main(user_facts(pr_author_merged_prs=0))
        self.assertEqual(code, 1)
        self.assertTrue(out.startswith("refuse: "), out)

    def test_non_tenferro_head_repo_is_refused(self) -> None:
        for head_repo in ("outsider/tenferro-rs", "tensor4all/other", "", None):
            for facts in (bot_facts(pr_head_repo=head_repo), user_facts(pr_head_repo=head_repo)):
                with self.subTest(head_repo=head_repo, actor=facts["actor_login"]):
                    allowed, reason = dispatch_actor.decide(facts)
                    self.assertFalse(allowed)
                    self.assertIn("PR head repository", reason)

    def test_missing_or_odd_actor_fields_are_refused(self) -> None:
        cases = {
            "bot type User": bot_facts(actor_type="User"),
            "bot type missing": bot_facts(actor_type=None),
            "bot wrong app id": bot_facts(actor_app_id=1),
            "bot app id as string": bot_facts(actor_app_id="6107529"),
            "bot app id lookup failed": bot_facts(actor_app_id=None),
            "bot app id true": bot_facts(actor_app_id=True),
            "other bot with merged history": bot_facts(
                actor_login="other-app[bot]",
                sender_login="other-app[bot]",
                actor_app_id=6107529,
                pr_author="other-app[bot]",
                pr_author_merged_prs=None,
            ),
            "sender differs": user_facts(sender_login="someone-else"),
            "sender missing": user_facts(sender_login=None),
            "actor missing": user_facts(actor_login=None),
            "actor null string": user_facts(actor_login="", sender_login=""),
            "actor odd": user_facts(actor_login="a b", sender_login="a b"),
            "actor type unknown": user_facts(actor_type="Organization"),
            "user type with bot login": user_facts(
                actor_login="x[bot]", sender_login="x[bot]"
            ),
            "author missing": user_facts(pr_author=None),
            "merged lookup failed": user_facts(pr_author_merged_prs=None),
            "merged as string": user_facts(pr_author_merged_prs="5"),
            "merged as bool": user_facts(pr_author_merged_prs=True),
            "merged negative": user_facts(pr_author_merged_prs=-1),
            "not an object": ["contributor"],
        }
        for name, facts in cases.items():
            with self.subTest(name):
                allowed, _ = dispatch_actor.decide(facts)
                self.assertFalse(allowed)
        code, out = run_main("{not json")
        self.assertEqual(code, 2)
        self.assertTrue(out.startswith("refuse: "), out)


if __name__ == "__main__":
    unittest.main()

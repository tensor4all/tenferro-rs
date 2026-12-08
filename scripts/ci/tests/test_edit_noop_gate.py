import unittest

from scripts.ci.edit_noop_gate import ENTRY_JOB, decide

CONTEXT = "CI gate (PR workspace tests)"


def run(run_id: int, started: str, status: str = "completed") -> dict:
    return {"id": run_id, "run_started_at": started, "status": status, "html_url": f"u/{run_id}"}


def job(name: str, conclusion: str | None, status: str = "completed") -> dict:
    return {"name": name, "status": status, "conclusion": conclusion}


def real(conclusion: str | None, status: str = "completed") -> list[dict]:
    return [job(ENTRY_JOB, "success"), job(CONTEXT, conclusion, status)]


EDIT = [job(ENTRY_JOB, "skipped"), job(CONTEXT, "success")]


class EditNoopGateTests(unittest.TestCase):
    def check(self, runs: list[dict], jobs: dict[int, list[dict]], current: int = 99):
        return decide(runs, lambda run_id: jobs[run_id], context=CONTEXT, current_run_id=current)

    def test_mirrors_a_successful_real_run(self) -> None:
        ok, reason = self.check([run(1, "t1")], {1: real("success")})
        self.assertTrue(ok, reason)

    def test_fails_closed_on_a_failed_real_run(self) -> None:
        ok, reason = self.check([run(1, "t1")], {1: real("failure")})
        self.assertFalse(ok)
        self.assertIn("concluded failure", reason)

    def test_fails_closed_while_the_real_run_is_in_progress(self) -> None:
        ok, reason = self.check(
            [run(1, "t1", "in_progress")], {1: real(None, status="queued")}
        )
        self.assertFalse(ok)
        self.assertIn("still queued", reason)

    def test_fails_closed_before_a_real_run_created_its_jobs(self) -> None:
        ok, reason = self.check([run(1, "t1", "queued")], {1: []})
        self.assertFalse(ok)
        self.assertIn("not created its jobs", reason)

    def test_fails_closed_without_any_real_run(self) -> None:
        ok, reason = self.check([run(1, "t1")], {1: EDIT})
        self.assertFalse(ok)
        self.assertIn("no real (non-edit) run", reason)

    def test_an_earlier_edit_success_is_not_a_validation(self) -> None:
        # A chain of edits must not vouch for itself: the earlier edit run's
        # success is skipped, and the real failure behind it decides.
        ok, _ = self.check([run(1, "t1"), run(2, "t2")], {1: real("failure"), 2: EDIT})
        self.assertFalse(ok)

    def test_the_latest_real_run_decides(self) -> None:
        ok, _ = self.check([run(1, "t1"), run(2, "t2")], {1: real("success"), 2: real("cancelled")})
        self.assertFalse(ok)
        ok, _ = self.check([run(1, "t1"), run(2, "t2")], {1: real("failure"), 2: real("success")})
        self.assertTrue(ok)

    def test_the_current_run_is_ignored(self) -> None:
        ok, _ = self.check([run(1, "t1"), run(99, "t9")], {1: real("success")}, current=99)
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()

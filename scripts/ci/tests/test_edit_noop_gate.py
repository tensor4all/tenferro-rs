import unittest
from unittest import mock

from scripts.ci.edit_noop_gate import (
    EDIT_NOOP_RUN_PREFIX,
    ENTRY_JOB,
    FAILURE,
    PENDING,
    SUCCESS,
    _gh_lines,
    decide,
    is_noop_edit_run,
    wait_for_verdict,
)

CONTEXT = "CI gate (PR workspace tests)"


def run(
    run_id: int,
    started: str,
    status: str = "completed",
    *,
    display_title: str | None = "CI PR workspace tests | test PR",
) -> dict:
    payload: dict = {
        "id": run_id,
        "run_started_at": started,
        "status": status,
        "html_url": f"u/{run_id}",
    }
    if display_title is not None:
        payload["display_title"] = display_title
    return payload


def noop_edit_run(run_id: int, started: str, status: str = "queued") -> dict:
    return run(
        run_id,
        started,
        status=status,
        display_title=f"{EDIT_NOOP_RUN_PREFIX}test PR",
    )


def job(name: str, conclusion: str | None, status: str = "completed") -> dict:
    return {"name": name, "status": status, "conclusion": conclusion}


def real(conclusion: str | None, status: str = "completed") -> list[dict]:
    return [job(ENTRY_JOB, "success"), job(CONTEXT, conclusion, status)]


EDIT = [job(ENTRY_JOB, "skipped"), job(CONTEXT, "success")]


class EditNoopGateTests(unittest.TestCase):
    def check(self, runs: list[dict], jobs: dict[int, list[dict]], current: int = 99):
        return decide(runs, lambda run_id: jobs[run_id], context=CONTEXT, current_run_id=current)

    def test_mirrors_a_successful_real_run(self) -> None:
        state, reason = self.check([run(1, "t1")], {1: real("success")})
        self.assertEqual(state, SUCCESS, reason)

    def test_a_failed_real_run_is_reported(self) -> None:
        state, reason = self.check([run(1, "t1")], {1: real("failure")})
        self.assertEqual(state, FAILURE)
        self.assertIn("concluded failure", reason)

    def test_a_cancelled_real_run_is_reported(self) -> None:
        state, _ = self.check([run(1, "t1")], {1: real("cancelled")})
        self.assertEqual(state, FAILURE)

    def test_waits_without_concluding_on_a_run_still_running_the_context(self) -> None:
        # The reported defect: a body edit a minute after the push found the
        # real run's gate job queued and concluded red (#3016, #3021).
        state, reason = self.check([run(1, "t1", "in_progress")], {1: real(None, status="queued")})
        self.assertEqual(state, PENDING, reason)
        self.assertIn("still queued", reason)

    def test_waits_before_a_real_run_created_its_jobs(self) -> None:
        # `needs` jobs only appear once their dependencies finish.
        state, reason = self.check([run(1, "t1", "queued")], {1: []})
        self.assertEqual(state, PENDING, reason)
        self.assertIn("not created its jobs", reason)

    def test_waits_before_the_needs_job_of_the_context_exists(self) -> None:
        state, reason = self.check(
            [run(1, "t1", "in_progress")], {1: [job(ENTRY_JOB, None, status="in_progress")]}
        )
        self.assertEqual(state, PENDING, reason)
        self.assertIn("has no `CI gate (PR workspace tests)` job yet", reason)

    def test_waits_while_no_real_run_is_recorded_yet(self) -> None:
        state, reason = self.check([run(1, "t1")], {1: EDIT})
        self.assertEqual(state, PENDING, reason)
        self.assertIn("no real (non-edit) run", reason)

    def test_an_earlier_edit_success_is_not_a_validation(self) -> None:
        # A chain of edits must not vouch for itself: the earlier edit run's
        # success is skipped, and the real failure behind it decides.
        state, _ = self.check([run(1, "t1"), run(2, "t2")], {1: real("failure"), 2: EDIT})
        self.assertEqual(state, FAILURE)

    def test_the_latest_real_run_decides(self) -> None:
        state, _ = self.check([run(1, "t1"), run(2, "t2")], {1: real("success"), 2: real("cancelled")})
        self.assertEqual(state, FAILURE)
        state, _ = self.check([run(1, "t1"), run(2, "t2")], {1: real("failure"), 2: real("success")})
        self.assertEqual(state, SUCCESS)

    def test_the_current_run_is_ignored(self) -> None:
        state, _ = self.check([run(1, "t1"), run(99, "t9")], {1: real("success")}, current=99)
        self.assertEqual(state, SUCCESS)

    def test_skips_queued_noop_edit_with_zero_jobs_when_older_completed_success_exists(self) -> None:
        # PR #3288 / #3292: a second title/body edit queued behind this run's
        # `-edit` concurrency group is tagged by the workflow's `run-name` and
        # has zero jobs created until this run exits; look past it to the
        # completed real run on the same head.
        state, reason = self.check(
            [run(1, "t1"), noop_edit_run(2, "t2", "queued")],
            {1: real("success"), 2: []},
        )
        self.assertEqual(state, SUCCESS, reason)
        self.assertIn("concluded success in run 1", reason)

    def test_skips_queued_noop_edit_with_zero_jobs_and_mirrors_older_failure(self) -> None:
        state, reason = self.check(
            [run(1, "t1"), noop_edit_run(2, "t2", "queued")],
            {1: real("failure"), 2: []},
        )
        self.assertEqual(state, FAILURE, reason)
        self.assertIn("concluded failure in run 1", reason)

    def test_queued_noop_edit_with_zero_jobs_and_no_real_run_is_pending(self) -> None:
        state, reason = self.check(
            [run(1, "t1"), noop_edit_run(2, "t2", "queued")],
            {1: EDIT, 2: []},
        )
        self.assertEqual(state, PENDING, reason)
        self.assertIn("no real (non-edit) run", reason)

    def test_base_retarget_on_same_head_with_zero_jobs_stays_pending_over_older_success(
        self,
    ) -> None:
        # Regression test: a newer real validation run (such as a base-changing
        # edit on the same head) whose jobs have not appeared yet must NOT be
        # skipped to publish an older completed run's success.
        for label, newer_run in (
            (
                "base retarget with real run-name",
                run(2, "t2", "queued", display_title="CI PR workspace tests | retarget base"),
            ),
            (
                "ambiguous untagged run without display_title",
                run(2, "t2", "queued", display_title=None),
            ),
            (
                "ambiguous legacy run with bare PR title",
                run(2, "t2", "queued", display_title="feat: retarget base"),
            ),
            (
                "real run whose PR title mimics the no-op prefix",
                run(
                    2,
                    "t2",
                    "queued",
                    display_title=f"CI PR workspace tests | {EDIT_NOOP_RUN_PREFIX}spoof",
                ),
            ),
        ):
            with self.subTest(case=label):
                self.assertFalse(is_noop_edit_run(newer_run))
                state, reason = self.check(
                    [run(1, "t1"), newer_run],
                    {1: real("success"), 2: []},
                )
                self.assertEqual(state, PENDING, reason)
                self.assertIn("run 2 on this head has not created its jobs yet", reason)

    def test_queued_noop_edit_does_not_skip_past_unresolved_base_retarget(self) -> None:
        # A queued no-op edit (run 3) is skipped, but an unresolved base-retarget
        # run (run 2) with zero jobs behind it must still keep the gate pending
        # rather than publishing run 1's older success.
        state, reason = self.check(
            [
                run(1, "t1"),
                run(2, "t2", "queued", display_title="CI PR workspace tests | retarget base"),
                noop_edit_run(3, "t3", "queued"),
            ],
            {1: real("success"), 2: [], 3: []},
        )
        self.assertEqual(state, PENDING, reason)
        self.assertIn("run 2 on this head has not created its jobs yet", reason)

    def test_newest_in_progress_run_with_jobs_stays_pending_over_older_success(self) -> None:
        # Regression guard: do not skip a newer run that already has jobs in
        # progress to accept an older completed run.
        state, reason = self.check(
            [run(1, "t1"), run(2, "t2", "in_progress")],
            {1: real("success"), 2: real(None, status="in_progress")},
        )
        self.assertEqual(state, PENDING, reason)
        self.assertIn("still in_progress in run 2", reason)

        state, reason = self.check(
            [run(1, "t1"), run(2, "t2", "in_progress")],
            {1: real("success"), 2: [job(ENTRY_JOB, None, status="in_progress")]},
        )
        self.assertEqual(state, PENDING, reason)
        self.assertIn("has no `CI gate (PR workspace tests)` job yet", reason)

        state, reason = self.check(
            [run(1, "t1"), run(2, "t2", "in_progress")],
            {1: real("success"), 2: [job("other-job", None, status="in_progress")]},
        )
        self.assertEqual(state, PENDING, reason)
        self.assertIn("run 2 on this head has not created its jobs yet", reason)


class WaitForVerdictTests(unittest.TestCase):
    def loop(self, verdicts, *, wait_seconds: float = 600, poll_seconds: float = 20):
        """Drive the wait loop over a scripted sequence of evaluations."""

        pending = [verdict for verdict in verdicts if verdict[0] != PENDING]
        self.assertLessEqual(len(pending), 1, "a scripted verdict must be the last step")
        calls = iter(verdicts)
        clock = {"now": 0.0}
        slept: list[float] = []
        logged: list[str] = []

        def evaluate():
            verdict = next(calls)
            if verdict[0] == PENDING:
                clock["now"] += poll_seconds
            return verdict

        state, reason = wait_for_verdict(
            evaluate,
            wait_seconds=wait_seconds,
            poll_seconds=poll_seconds,
            sleep=slept.append,
            now=lambda: clock["now"],
            log=logged.append,
        )
        return state, reason, slept, logged

    def test_a_real_run_that_finishes_success_reports_success(self) -> None:
        state, reason, slept, logged = self.loop(
            [(PENDING, "`CI gate (PR workspace tests)` is still queued in run 48213432103"),
             (PENDING, "run 48213432103 has no `CI gate (PR workspace tests)` job yet"),
             (SUCCESS, "`CI gate (PR workspace tests)` concluded success in run 48213432103")]
        )
        self.assertEqual(state, SUCCESS, reason)
        self.assertEqual(len(slept), 2)
        self.assertEqual(len(logged), 2)
        self.assertIn("still queued", logged[0])

    def test_a_real_run_that_fails_is_reported_without_waiting_after_it(self) -> None:
        state, reason, slept, _ = self.loop(
            [(PENDING, "still running"),
             (FAILURE, "`CI gate (PR workspace tests)` concluded failure in run 1")]
        )
        self.assertEqual(state, FAILURE)
        self.assertIn("concluded failure", reason)
        self.assertEqual(len(slept), 1)

    def test_a_verdict_already_present_is_reported_immediately(self) -> None:
        state, reason, slept, _ = self.loop(
            [(SUCCESS, "`CI gate (PR workspace tests)` concluded success in run 1")]
        )
        self.assertEqual(state, SUCCESS, reason)
        self.assertEqual(slept, [])

    def test_a_spent_wait_budget_is_the_only_failure_of_a_pending_run(self) -> None:
        state, reason, _, logged = self.loop(
            [(PENDING, "`CI gate (PR workspace tests)` is still queued in run 1")] * 100,
            wait_seconds=60,
            poll_seconds=20,
        )
        self.assertEqual(state, FAILURE)
        self.assertIn("still queued", reason)
        self.assertIn("within 1 minutes", reason)
        self.assertEqual(len(logged), 2)

    def test_a_transient_lookup_failure_does_not_conclude_the_gate(self) -> None:
        verdicts = iter(
            [RuntimeError("502"), RuntimeError("empty body"),
             (SUCCESS, "`CI gate (PR workspace tests)` concluded success in run 1")]
        )
        slept: list[float] = []

        def evaluate():
            verdict = next(verdicts)
            if isinstance(verdict, RuntimeError):
                raise verdict
            return verdict

        state, reason = wait_for_verdict(
            evaluate, wait_seconds=600, sleep=slept.append, now=lambda: 0.0, log=lambda _: None
        )
        self.assertEqual(state, SUCCESS, reason)

    def test_a_persistent_lookup_failure_ends_the_wait(self) -> None:
        slept: list[float] = []

        def evaluate():
            raise RuntimeError("gh api failed")

        state, reason = wait_for_verdict(
            evaluate, wait_seconds=600, sleep=slept.append, now=lambda: 0.0, log=lambda _: None
        )
        self.assertEqual(state, FAILURE)
        self.assertIn("lookup failed 5 times", reason)


class GhApiRetryTests(unittest.TestCase):
    def test_a_transient_failure_inside_a_tick_is_retried(self) -> None:
        failed = mock.Mock(returncode=1, stdout="", stderr="502 Bad Gateway")
        passed = mock.Mock(returncode=0, stdout='{"id": 7}\n', stderr="")
        with mock.patch(
            "scripts.ci.edit_noop_gate.subprocess.run", side_effect=[failed, passed]
        ) as run_mock:
            self.assertEqual(
                _gh_lines("repos/o/r/actions/runs", ".workflow_runs[]", sleep=lambda _: None),
                [{"id": 7}],
            )
        self.assertEqual(run_mock.call_count, 2)

    def test_a_persistent_failure_raises_rather_than_reporting_a_list(self) -> None:
        failed = mock.Mock(returncode=1, stdout="", stderr="502 Bad Gateway")
        with mock.patch("scripts.ci.edit_noop_gate.subprocess.run", return_value=failed):
            with self.assertRaises(RuntimeError):
                _gh_lines("repos/o/r/actions/runs", ".workflow_runs[]", sleep=lambda _: None)


if __name__ == "__main__":
    unittest.main()

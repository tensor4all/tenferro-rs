import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.ci import rocm_device_record as recorder

PASSING = "     Summary [   2.898s] 11 tests run: 11 passed, 0 skipped\n"


class RocmDeviceRecordTests(unittest.TestCase):
    def test_summary_counts_are_parsed(self):
        summary = recorder.parse_summary("PASS x\n" + PASSING)
        self.assertEqual(summary["run"], 11)
        self.assertEqual(summary["passed"], 11)
        self.assertEqual(summary["skipped"], 0)
        self.assertEqual(recorder.summary_problems(summary), [])

    def test_a_vacuous_or_red_summary_is_a_problem(self):
        cases = {
            "": "no nextest summary line",
            "     Summary [   0.010s] 0 tests run: 0 passed, 11 skipped\n": "no test ran",
            "     Summary [   0.900s] 1 test run: 1 passed, 4 skipped\n": "4 skipped",
            "     Summary [   3.000s] 11 tests run: 10 passed, 1 failed, 0 skipped\n": "10 of 11 passed",
        }
        for output, expected in cases.items():
            with self.subTest(output=output):
                problems = recorder.summary_problems(recorder.parse_summary(output))
                self.assertTrue(any(expected in p for p in problems), problems)

    def test_only_rocm_objects_from_the_loader_trace_are_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "ld.101").write_text(
                "     101:\tcalling init: /nonexistent/lib/libc.so.6\n"
                "     101:\tcalling init: /nonexistent/rocm-7.2.1/lib/librocblas.so.5\n"
            )
            Path(directory, "ld.102").write_text(
                "     102:\tcalling init: /nonexistent/hiptensor-0ce76be/lib/libhiptensor.so.1\n"
                "     102:\tcalling init: /nonexistent/rocm-7.2.1/lib/librocblas.so.5\n"
            )
            paths = [lib["realpath"] for lib in recorder.opened_libraries(Path(directory))]
        self.assertEqual(
            paths,
            ["/nonexistent/hiptensor-0ce76be/lib/libhiptensor.so.1", "/nonexistent/rocm-7.2.1/lib/librocblas.so.5"],
        )

    def _record(self, script):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            recorder, "device_description", return_value={"gfx_targets": ["gfx1150"]}
        ), patch("sys.stdout"):
            output = Path(directory, "record.json")
            code = recorder.main(["--output", str(output), "--", sys.executable, "-c", script])
            return code, json.loads(output.read_text())

    def test_record_is_written_for_a_passing_run(self):
        code, record = self._record(f"print({PASSING!r})")
        self.assertEqual(code, 0)
        self.assertTrue(record["passed"])
        self.assertEqual(record["nextest_summary"]["run"], 11)
        self.assertEqual(record["device"], {"gfx_targets": ["gfx1150"]})
        self.assertIn("head_sha", record)

    def test_record_is_written_and_the_run_fails_when_the_command_fails(self):
        code, record = self._record(f"import sys; print({PASSING!r}); sys.exit(100)")
        self.assertEqual(code, 1)
        self.assertFalse(record["passed"])
        self.assertEqual(record["problems"], ["command exited with 100"])


if __name__ == "__main__":
    unittest.main()

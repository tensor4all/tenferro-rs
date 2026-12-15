import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.ci import gpu_partition_regen as regen

ROOT = Path(__file__).resolve().parents[3]
HEAD = "a" * 40


class GpuPartitionRegenTests(unittest.TestCase):
    def test_merged_pr_is_the_one_whose_merge_commit_is_the_push(self):
        pulls = [
            {"number": 1, "merged_at": None, "merge_commit_sha": "s", "head": {"sha": "x"}},
            {"number": 2, "merged_at": "t", "merge_commit_sha": "other", "head": {"sha": "y"}},
            {"number": 3, "merged_at": "t", "merge_commit_sha": "s", "head": {"sha": HEAD}},
        ]
        self.assertEqual(regen.merged_pr(pulls, "s"), (3, HEAD))
        self.assertIsNone(regen.merged_pr(pulls[:2], "s"))

    def test_candidate_runs_match_the_run_names_of_this_head_newest_first(self):
        runs = [
            {"id": 1, "conclusion": "success", "created_at": "1", "display_title": f"RunPod PR run @ {HEAD} | t"},
            {"id": 2, "conclusion": "failure", "created_at": "2", "display_title": f"RunPod PR run @ {HEAD} | t"},
            {"id": 3, "conclusion": "success", "created_at": "3", "display_title": f"Fork PR GPU approval #7 @ {HEAD}"},
            {"id": 4, "conclusion": "success", "created_at": "4", "display_title": f"RunPod PR run @ {'b' * 40} | t"},
            {"id": 5, "conclusion": "success", "created_at": "5", "display_title": f"Fork PR GPU approval #8 @ {HEAD}"},
        ]
        self.assertEqual([run["id"] for run in regen.candidate_runs(runs, 7, HEAD)], [3, 1])

    def test_run_titles_follow_the_gpu_workflow_run_name(self):
        text = (ROOT / ".github/workflows/runpod-gpu-test.yml").read_text()
        self.assertIn("format('Fork PR GPU approval #{0} @ {1}'", text)
        self.assertIn("format('RunPod PR run @ {0} | {1}'", text)

    def test_record_artifacts_only_accept_both_lanes_of_the_successful_attempt(self):
        artifacts = [
            {"name": "gpu-device-record-host-9-1"},
            {"name": "gpu-device-record-host-9-2"},
            {"name": "gpu-device-record-gpu-9-1"},
            {"name": "gpu-device-record-gpu-9-3", "expired": True},
            {"name": "gpu-device-record-gpu-19-4"},
        ]
        self.assertIsNone(regen.record_artifacts(artifacts, 9, 2))
        self.assertEqual(regen.record_artifacts(artifacts + [{"name": "gpu-device-record-gpu-9-2"}], 9, 2), {
            "host": "gpu-device-record-host-9-2", "gpu": "gpu-device-record-gpu-9-2",
        })

    def test_upload_names_match_what_the_regeneration_looks_for(self):
        parent = (ROOT / ".github/workflows/runpod-gpu-test.yml").read_text()
        child = (ROOT / ".github/workflows/runpod-gpu-execute.yml").read_text()
        for text, lane in ((parent, "host"), (child, "gpu")):
            self.assertIn(f"name: gpu-device-record-{lane}-${{{{ github.run_id }}}}-${{{{ github.run_attempt }}}}", text)

    def test_merge_record_keeps_each_lanes_opens_and_one_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dirs = {lane: root / lane for lane in ("host", "gpu")}
            for lane, directory in dirs.items():
                directory.mkdir()
                (directory / "cuda-inventory.json").write_text(json.dumps({"lane": lane}))
                (directory / f"cuda-{lane}-opens.tsv").write_text(f"{lane}\n")
                (directory / "source-tree.txt").write_text("t" * 40 + "\n")
            target = root / "record"
            self.assertEqual(regen.merge_record(dirs, target), "t" * 40)
            self.assertEqual(json.loads((target / "cuda-inventory.json").read_text()), {"lane": "gpu"})
            self.assertEqual((target / "cuda-host-opens.tsv").read_text(), "host\n")
            self.assertEqual((target / "cuda-gpu-opens.tsv").read_text(), "gpu\n")
            self.assertFalse((target / "source-tree.txt").exists())
            (dirs["host"] / "source-tree.txt").write_text("u" * 40 + "\n")
            self.assertEqual(regen.merge_record(dirs, root / "again"), "unknown")
            (dirs["host"] / "source-tree.txt").write_text("unknown\n")
            self.assertEqual(regen.merge_record(dirs, root / "third"), "t" * 40)

    def test_report_puts_the_surprises_first(self):
        outputs = {
            "cuda": "cuda: 3 tests\n  SURPRISE: host test opened a device -> gpu: c a\n  new test -> host: c n\n",
            "pjrt": "pjrt: 1 tests\n",
        }
        text = regen.report(5, {"html_url": "https://run"}, False, outputs)
        self.assertIn("#5's GPU run (https://run)", text)
        self.assertIn("--keep-absent", text)
        surprises = text.split("## Surprises for a human", 1)[1]
        self.assertTrue(surprises.lstrip().startswith("- host test opened a device -> gpu: c a"))
        self.assertIn("None.", regen.report(5, {"html_url": "u"}, True, {"pjrt": "x\n"}))

    def test_a_push_without_a_merged_pr_or_a_recorded_run_changes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out.txt"
            with patch.dict("os.environ", {"GITHUB_OUTPUT": str(output)}), \
                 patch.object(regen, "gh_json", return_value=[]):
                self.assertEqual(regen.regenerate("o/r", "s", Path(tmp)), 0)
            self.assertEqual(output.read_text(), "changed=false\n")
            answers = {
                "repos/o/r/commits/s/pulls": [{"number": 4, "merged_at": "t", "merge_commit_sha": "s", "head": {"sha": HEAD}}],
                f"repos/o/r/actions/workflows/{regen.WORKFLOW}/runs?status=success&per_page=100": {"workflow_runs": [
                    {"id": 9, "run_attempt": 2, "conclusion": "success", "display_title": f"RunPod PR run @ {HEAD} | t", "html_url": "u"},
                ]},
                "repos/o/r/actions/runs/9/artifacts?per_page=100": {"artifacts": [
                    {"name": "gpu-device-record-host-9-1"}, {"name": "gpu-device-record-gpu-9-1"},
                    {"name": "gpu-device-record-host-9-2"},
                ]},
            }
            with patch.object(regen, "gh_json", side_effect=answers.__getitem__), \
                 patch("subprocess.run") as run:
                self.assertEqual(regen.regenerate("o/r", "s", Path(tmp)), 0)
            run.assert_not_called()

    def test_the_workflow_runs_on_main_and_keeps_one_table_pr(self):
        text = (ROOT / ".github/workflows/gpu-partition-regen.yml").read_text()
        self.assertIn("branches: [main]", text)
        self.assertIn("python3 scripts/ci/gpu_partition_regen.py", text)
        self.assertIn("ci/gpu-partition-regen", text)
        self.assertIn("git push --force", text)


if __name__ == "__main__":
    unittest.main()

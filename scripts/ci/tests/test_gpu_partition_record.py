from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.ci.gpu_partition_record import (
    EXCEPTIONS,
    HEADER,
    classify,
    compare,
    main,
    read_exceptions,
    read_record,
)
from scripts.ci.gpu_test_partition import read_partition

ROOT = Path(__file__).resolve().parents[3]


def inventory(*keys):
    suites = {}
    for binary, name in keys:
        suites.setdefault(binary, {"testcases": {}})["testcases"][name] = {}
    return {"test-count": len(keys), "rust-suites": suites}


class GpuPartitionRecordTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.record = self.root / "record"
        self.record.mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def write_run(self, keys, host_opens="", gpu_opens=""):
        (self.record / "cuda-inventory.json").write_text(json.dumps(inventory(*keys)))
        (self.record / "cuda-host-opens.tsv").write_text(host_opens)
        (self.record / "cuda-gpu-opens.tsv").write_text(gpu_opens)

    def run_main(self, *argv):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(list(argv))
        return code, output.getvalue()

    def test_opened_devices_decide_the_lane_and_exceptions_are_kept(self):
        tests = inventory(("c", "host_case"), ("c", "one"), ("c", "two"), ("c", "skip"))
        opened = read_record(["cuda\t0\tc\tone", "cuda\t0\tc\ttwo", "cuda\t1\tc\ttwo", "cuda\t0\tc\tone"], "cuda", "r")
        partition, notes = classify(tests, opened, {("c", "skip"): "compile-only", ("c", "gone"): "benchmark"}, {})
        self.assertEqual(partition, {
            ("c", "host_case"): "host", ("c", "one"): "gpu", ("c", "two"): "two-gpu", ("c", "skip"): "compile-only",
        })
        self.assertEqual(notes, ["exception not in the inventory, ignored: c gone"])

    def test_record_lines_without_a_test_identity_or_of_another_kind_fail(self):
        for line in ("cuda\t0\t-\t-", "pjrt\t0\tc\tt", "cuda\tx\tc\tt", "cuda\t0\tc"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                read_record([line], "cuda", "r")

    def test_only_surprises_are_flagged_for_a_human(self):
        old = {("c", "a"): "host", ("c", "b"): "gpu", ("c", "gone"): "host", ("c", "x"): "gpu"}
        new = {("c", "a"): "gpu", ("c", "b"): "host", ("c", "new"): "host", ("c", "x"): "two-gpu"}
        surprises, changes = compare(old, new)
        self.assertEqual(surprises, [
            "host test opened a device -> gpu: c a",
            "gpu test never opened a device -> host: c b",
        ])
        self.assertEqual(changes, [
            "removed test (was host): c gone", "new test -> host: c new", "gpu -> two-gpu: c x",
        ])

    def test_generate_writes_then_accepts_the_table_and_rejects_a_stale_one(self):
        table = self.root / "cuda_test_partition.tsv"
        table.write_text("host\tc\told\ngpu\tc\tdevice\n")
        self.write_run([("c", "device"), ("c", "renamed"), ("c", "new_device")],
                       gpu_opens="cuda\t0\tc\tdevice\ncuda\t0\tc\tnew_device\n")
        base = ["generate", "--kind", "cuda", "--record-dir", str(self.record), "--table", str(table)]
        code, output = self.run_main(*base)
        self.assertEqual(code, 1)
        self.assertIn("new test -> gpu: c new_device", output)
        self.assertIn("rerun with --write", output)
        self.assertEqual(self.run_main(*base, "--write")[0], 0)
        self.assertTrue(table.read_text().startswith(HEADER))
        self.assertEqual(read_partition(table), {
            ("c", "device"): "gpu", ("c", "new_device"): "gpu", ("c", "renamed"): "host",
        })
        self.assertEqual(self.run_main(*base)[0], 0)

    def test_generate_preserves_two_gpu_when_neither_lane_runs_it(self):
        table = self.root / "cuda_test_partition.tsv"
        table.write_text("host\tc\tmulti\n")
        base = ["generate", "--kind", "cuda", "--record-dir", str(self.record), "--table", str(table)]
        self.write_run([("c", "multi")], host_opens="cuda\t0\tc\tmulti\ncuda\t1\tc\tmulti\n")
        self.assertEqual(self.run_main(*base, "--write")[0], 0)
        self.assertEqual(read_partition(table), {("c", "multi"): "two-gpu"})

        self.write_run([("c", "multi")])
        code, output = self.run_main(*base)
        self.assertEqual(code, 0, output)
        self.assertIn("0 surprises, 0 other changes", output)

    def test_keep_absent_keeps_rows_another_tree_may_own(self):
        table = self.root / "cuda_test_partition.tsv"
        table.write_text("host\tc\tother_pr\ngpu\tc\tdevice\n")
        self.write_run([("c", "device"), ("c", "new")], gpu_opens="cuda\t0\tc\tnew\n")
        base = ["generate", "--kind", "cuda", "--record-dir", str(self.record), "--table", str(table), "--write"]
        code, output = self.run_main(*base, "--keep-absent")
        self.assertEqual(code, 0, output)
        self.assertIn("kept 1 rows the run's inventory lacks", output)
        self.assertIn("SURPRISE: gpu test never opened a device -> host: c device", output)
        self.assertEqual(read_partition(table), {
            ("c", "device"): "host", ("c", "new"): "gpu", ("c", "other_pr"): "host",
        })
        self.assertEqual(self.run_main(*base)[0], 0)
        self.assertNotIn(("c", "other_pr"), read_partition(table))

    def test_a_lane_without_a_record_cannot_generate(self):
        self.write_run([("c", "t")])
        (self.record / "cuda-host-opens.tsv").unlink()
        code = main(["generate", "--kind", "cuda", "--record-dir", str(self.record),
                     "--table", str(self.root / "t.tsv")])
        self.assertEqual(code, 2)

    def test_the_committed_tables_are_what_their_own_record_generates(self):
        # The committed tables are generated: their rows are sorted, carry the header, and
        # regenerate unchanged from the record they imply plus the exception list.
        for kind in ("cuda", "pjrt"):
            with self.subTest(kind=kind):
                table = ROOT / f"scripts/ci/{kind}_test_partition.tsv"
                partition = read_partition(table)
                (self.record / f"{kind}-inventory.json").write_text(json.dumps(inventory(*partition)))
                (self.record / f"{kind}-host-opens.tsv").write_text("")
                seed = self.record / f"{kind}-gpu-opens.tsv"
                self.assertEqual(self.run_main("record-from-table", "--kind", kind, "--output", str(seed))[0], 0)
                code, output = self.run_main("generate", "--kind", kind, "--record-dir", str(self.record))
                self.assertEqual(code, 0, output)
                self.assertIn("0 surprises, 0 other changes", output)

    def test_exceptions_hold_only_lanes_the_record_cannot_decide(self):
        cuda = read_exceptions(EXCEPTIONS, "cuda")
        pjrt = read_exceptions(EXCEPTIONS, "pjrt")
        self.assertEqual(sorted(set(cuda.values())), ["compile-only", "gpu"])
        # Loads cuFFT, which the hosted toolkit lacks, without opening a device.
        self.assertEqual(cuda[("tenferro-fft", "cuda::tests::ffi::cufft_library_is_loaded_once_per_process")], "gpu")
        self.assertEqual(sorted(set(pjrt.values())), ["external-tool"])
        bad = self.root / "exceptions.tsv"
        bad.write_text("cuda\thost\tc\tt\n")
        with self.assertRaises(ValueError):
            read_exceptions(bad, "cuda")


if __name__ == "__main__":
    unittest.main()

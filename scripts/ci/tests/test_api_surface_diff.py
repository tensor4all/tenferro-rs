#!/usr/bin/env python3
"""Tests for `scripts/ci/api_surface_diff.py` (#2943)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "api_surface_diff.py"
spec = importlib.util.spec_from_file_location("api_surface_diff", PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ApiSurfaceDiffTests(unittest.TestCase):
    def dirs(self, base: dict[str, str], head: dict[str, str]) -> tuple[Path, Path]:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = []
        for label, files in (("base", base), ("head", head)):
            directory = Path(tmp.name) / label
            directory.mkdir()
            for name, text in files.items():
                (directory / name).write_text(text)
            out.append(directory)
        return out[0], out[1]

    def test_added_and_removed_items_are_listed(self):
        base, head = self.dirs(
            {"a.txt": "pub fn a::old()\npub fn a::same()\n"},
            {"a.txt": "pub fn a::new()\npub fn a::same()\n", "b.txt": "pub fn b::fresh()\n"},
        )
        text = module.render(base, head)
        self.assertIn("+pub fn a::new()", text)
        self.assertIn("-pub fn a::old()", text)
        self.assertIn("+pub fn b::fresh()", text)
        self.assertNotIn("a::same", text)

    def test_counts_are_per_item_not_per_diff_record(self):
        base, head = self.dirs(
            {"a.txt": "pub fn a::old()\npub fn a::same()\n"},
            {"a.txt": "pub fn a::new()\npub fn a::same()\n"},
        )
        text = module.render(base, head)
        self.assertIn("1 public item line(s) added, 1 removed", text)
        self.assertIn("<code>a.txt</code>: +1 / -1", text)
        base, head = self.dirs({"a.txt": "pub fn a::x()\n"}, {"a.txt": "pub fn a::x()\npub fn a::y()\npub fn a::z()\n"})
        self.assertIn("2 public item line(s) added, 0 removed", module.render(base, head))

    def test_identical_surfaces_say_so(self):
        base, head = self.dirs({"a.txt": "pub fn a::f()\n"}, {"a.txt": "pub fn a::f()\n"})
        self.assertIn("No public item was added or removed", module.render(base, head))


if __name__ == "__main__":
    unittest.main()

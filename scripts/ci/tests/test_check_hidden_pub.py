#!/usr/bin/env python3
"""Self-test for `scripts/ci/check_hidden_pub.py` on synthetic crates (#2943)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path

CHECKER = Path(__file__).resolve().parents[1] / "check_hidden_pub.py"

LIB = """
pub mod open;
mod private;
pub use private::Bridged;

#[doc(hidden)]
pub fn hidden_free() {}

#[doc(hidden)]
pub(crate) fn hidden_crate_only() {}

pub fn visible() {}

pub struct Holder;

impl Holder {
    #[doc(hidden)]
    pub fn hidden_method(&self) {}
    pub fn visible_method(&self) {}
}

#[cfg(test)]
mod tests {
    #[doc(hidden)]
    pub fn only_in_tests() {}
}
"""
OPEN = "#[doc(hidden)]\npub fn nested_hidden() {}\n"
PRIVATE = """
#[doc(hidden)]
pub struct Bridged;

#[doc(hidden)]
pub fn unreachable_hidden() {}
"""


def load():
    spec = importlib.util.spec_from_file_location("check_hidden_pub", CHECKER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_hidden_pub"] = module
    spec.loader.exec_module(module)
    return module


class HiddenPubTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = load()

    def tree(self, lib: str = LIB, **extra: str) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        crate = root / "crates" / "demo-crate"
        (crate / "src").mkdir(parents=True)
        (crate / "Cargo.toml").write_text('[package]\nname = "demo-crate"\nversion = "0.0.0"\n')
        (crate / "src" / "lib.rs").write_text(lib)
        (crate / "src" / "open.rs").write_text(OPEN)
        (crate / "src" / "private.rs").write_text(PRIVATE)
        (root / "api").mkdir()
        for name, text in extra.items():
            (root / "api" / name).write_text(text)
        return root

    def run_check(self, root: Path, *arguments: str, floors: bool = True) -> int:
        # The synthetic crate is tiny; its floors are set to its own size unless a
        # test exercises the floor itself (floors=False, or explicit flags).
        if floors and "--min-items" not in arguments:
            arguments = (*arguments, "--min-items", "1", "--min-crates", "1")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return self.checker.main(["--root-dir", str(root), *arguments])

    def test_lists_reachable_hidden_pub_items_only(self):
        items = self.checker.hidden_pub_items(self.tree())
        self.assertEqual(
            items,
            {
                "demo_crate::hidden_free",
                "demo_crate::Holder::hidden_method",
                "demo_crate::open::nested_hidden",
                "demo_crate::private::Bridged",
            },
        )

    def test_new_hidden_pub_fn_fails_and_baseline_or_bridge_passes(self):
        root = self.tree()
        self.assertEqual(self.run_check(root), 1)
        self.assertEqual(self.run_check(root, "--write-baseline"), 0)
        self.assertEqual(self.run_check(root), 0)
        lib = root / "crates" / "demo-crate" / "src" / "lib.rs"
        lib.write_text(lib.read_text() + "\n#[doc(hidden)]\npub fn added_later() {}\n")
        self.assertEqual(self.run_check(root), 1)
        (root / "api" / "allowlist.txt").write_text("demo_crate::added_later\n")
        self.assertEqual(self.run_check(root), 0)

    def test_allowlist_names_the_public_path_of_a_reexport(self):
        root = self.tree(**{"allowlist.txt": "demo_crate::Bridged\n"})
        self.assertEqual(self.run_check(root, "--write-baseline"), 0)
        baseline = (root / "api" / "hidden-pub-baseline.txt").read_text()
        self.assertNotIn("Bridged", baseline)

    def test_removing_the_attribute_is_not_a_finding(self):
        root = self.tree(lib=LIB.replace("#[doc(hidden)]\npub fn hidden_free() {}", "pub fn hidden_free() {}"))
        self.assertNotIn("demo_crate::hidden_free", self.checker.hidden_pub_items(root))

    def test_floor_fires_when_the_scan_finds_nothing(self):
        root = self.tree(lib="pub fn visible() {}\n")
        self.assertEqual(self.checker.hidden_pub_items(root), set())
        # Default floors: an empty scan must not pass vacuously.
        self.assertEqual(self.run_check(root, floors=False), 1)
        # An explicit floor of zero is the only way to accept an empty tree.
        self.assertEqual(self.run_check(root, "--min-items", "0", "--min-crates", "0"), 0)

    def test_floor_counts_items_and_crates(self):
        root = self.tree()
        self.assertEqual(self.run_check(root, "--write-baseline"), 0)
        self.assertEqual(self.run_check(root, "--min-items", "4", "--min-crates", "1"), 0)
        self.assertEqual(self.run_check(root, "--min-items", "5", "--min-crates", "1"), 1)
        self.assertEqual(self.run_check(root, "--min-items", "4", "--min-crates", "2"), 1)

    def test_inline_hidden_module_is_keyed_by_its_inner_segment(self):
        lib = "pub mod outer {\n    #[doc(hidden)]\n    pub mod inner { pub fn f() {} }\n}\n"
        items = self.checker.hidden_pub_items(self.tree(lib=lib))
        self.assertEqual(items, {"demo_crate::outer::inner"})


if __name__ == "__main__":
    unittest.main()

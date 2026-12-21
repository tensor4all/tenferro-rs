#!/usr/bin/env python3
"""Tests for the public-API-only gate of check-crate-boundaries.py (#2694 step 4).

A gate whose failure has not been demonstrated is not a gate: `Violation*` fixtures must be
reported, `Legitimate*` fixtures must not, so an edit that stops the script detecting (or
makes it over-fire) fails here.
"""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location("check_crate_boundaries", SCRIPTS / "check-crate-boundaries.py")
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


def manifest(name, deps="", lib=""):
    return f'[package]\nname = "{name}"\nversion = "0.1.0"\n{lib}\n[dependencies]\n{deps}\n'


def dep(name):
    return f'{name} = {{ path = "../{name}" }}\n'


# A tiny workspace: a public gpu crate with one hidden and one public item, an internal
# crate, an implementation crate.
BASE = {
    "crates/tenferro-gpu/Cargo.toml": manifest("tenferro-gpu"),
    "crates/tenferro-gpu/src/lib.rs": (
        "#[doc(hidden)]\npub struct CudaEngine;\n"
        "#[doc(hidden)]\npub mod raw {\n    pub fn with_cuda_engine() {}\n}\n"
        "pub struct PublicWindow;\n"
        "pub struct Holder;\nimpl Holder {\n    #[doc(hidden)]\n    pub fn internal_method(&self) {}\n}\n"
    ),
    "crates/tenferro-internal-ops/Cargo.toml": manifest("tenferro-internal-ops", lib='[lib]\nname = "tenferro_ops"\n'),
    "crates/tenferro-internal-ops/src/lib.rs": "pub struct Op;\n",
    "crates/tenferro-cpu-basic/Cargo.toml": manifest("tenferro-cpu-basic"),
    "crates/tenferro-cpu-basic/src/lib.rs": "pub struct PooledUninitOutput;\n",
}
EXT = ("crates/tenferro-einsum",)


def build(tmp, extra):
    for rel, text in {**BASE, **extra}.items():
        path = Path(tmp) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def run(extra, allowances=None):
    with tempfile.TemporaryDirectory() as tmp:
        build(tmp, extra)
        return gate.check_extensions_use_public_api_only(Path(tmp), EXT, allowances or {})


def einsum(deps, src):
    return {
        "crates/tenferro-einsum/Cargo.toml": manifest("tenferro-einsum", deps),
        "crates/tenferro-einsum/src/lib.rs": src,
    }


class ViolationFixtures(unittest.TestCase):
    def test_internal_crate_dependency_is_reported(self):
        found = run(einsum(dep("tenferro-internal-ops"), "pub fn f() {}\n"))
        self.assertTrue(any("tenferro-internal-ops" in v and "Cargo.toml" in v for v in found), found)

    def test_renamed_internal_dependency_is_reported(self):
        deps = 'ops = { package = "tenferro-internal-ops", path = "../tenferro-internal-ops" }\n'
        found = run(einsum(deps, "pub fn f() {}\n"))
        self.assertTrue(any("tenferro-internal-ops" in v for v in found), found)

    def test_internal_crate_use_in_source_is_reported_by_lib_name(self):
        found = run(einsum("", "use tenferro_ops::Op;\n"))
        self.assertTrue(any("lib.rs:1" in v and "tenferro_ops" in v for v in found), found)

    def test_implementation_crate_dependency_and_use_are_reported(self):
        found = run(einsum(dep("tenferro-cpu-basic"), "fn f() { let _ = tenferro_cpu_basic::PooledUninitOutput; }\n"))
        self.assertTrue(any("Cargo.toml" in v and "tenferro-cpu-basic" in v for v in found), found)
        self.assertTrue(any("lib.rs:1" in v for v in found), found)

    def test_hidden_item_in_use_group_is_reported(self):
        found = run(einsum(dep("tenferro-gpu"), "use tenferro_gpu::{CudaEngine, PublicWindow};\n"))
        self.assertEqual(sum("CudaEngine" in v for v in found), 1, found)
        self.assertFalse(any("PublicWindow" in v for v in found), found)

    def test_hidden_item_inline_and_hidden_module_are_reported(self):
        found = run(
            einsum(
                dep("tenferro-gpu"),
                "fn f() {\n    tenferro_gpu::raw::with_cuda_engine();\n    let _ = tenferro_gpu::CudaEngine;\n}\n",
            )
        )
        self.assertTrue(any("raw" in v and "lib.rs:2" in v for v in found), found)
        self.assertTrue(any("CudaEngine" in v and "lib.rs:3" in v for v in found), found)

    def test_dev_dependency_is_reported(self):
        text = manifest("tenferro-einsum") + "[dev-dependencies]\n" + dep("tenferro-internal-ops")
        found = run({**einsum("", "pub fn f() {}\n"), "crates/tenferro-einsum/Cargo.toml": text})
        self.assertTrue(any("tenferro-internal-ops" in v for v in found), found)


class LegitimateFixtures(unittest.TestCase):
    def test_public_item_of_a_gpu_crate_with_hidden_items_is_accepted(self):
        self.assertEqual(run(einsum(dep("tenferro-gpu"), "use tenferro_gpu::PublicWindow;\n")), [])

    def test_hidden_names_in_comments_and_strings_are_accepted(self):
        src = '// tenferro_gpu::CudaEngine\nconst S: &str = "tenferro_gpu::CudaEngine tenferro_ops";\n'
        self.assertEqual(run(einsum(dep("tenferro-gpu"), src)), [])

    def test_hidden_method_is_not_a_path_item(self):
        # Documented limit: methods are not nameable by path; only path items are checked.
        self.assertEqual(run(einsum(dep("tenferro-gpu"), "fn f(h: tenferro_gpu::Holder) { h.internal_method(); }\n")), [])

    def test_crates_the_issue_does_not_name_may_use_internal_crates(self):
        core = {
            "crates/tenferro-runtime/Cargo.toml": manifest("tenferro-runtime", dep("tenferro-internal-ops")),
            "crates/tenferro-runtime/src/lib.rs": "use tenferro_ops::Op;\n",
        }
        self.assertEqual(run({**core, **einsum("", "pub fn f() {}\n")}), [])


class Allowances(unittest.TestCase):
    SRC = einsum(dep("tenferro-internal-ops"), "pub fn f() {}\n")

    def test_listed_exception_is_accepted(self):
        allow = {("crates/tenferro-einsum/Cargo.toml", "tenferro-internal-ops"): "#2694 step 1: test"}
        self.assertEqual(run(self.SRC, allow), [])

    def test_stale_exception_fails(self):
        allow = {("crates/tenferro-einsum/src/lib.rs", "tenferro-internal-ops"): "#2694 step 1: test"}
        found = run(einsum("", "pub fn f() {}\n"), allow)
        self.assertTrue(any("stale allowance" in v for v in found), found)

    def test_exception_for_one_item_does_not_cover_another(self):
        allow = {("crates/tenferro-einsum/Cargo.toml", "tenferro-internal-ops"): "#2694 step 1: test"}
        found = run(einsum(dep("tenferro-internal-ops") + dep("tenferro-cpu-basic"), "pub fn f() {}\n"), allow)
        self.assertTrue(any("tenferro-cpu-basic" in v for v in found), found)

    def test_repository_allowance_file_is_well_formed(self):
        # Empty is the goal state (#3199): every extension crate uses public paths only.
        allowances = gate.load_allowances()
        self.assertIsInstance(allowances, dict)
        for (file, item), reason in allowances.items():
            self.assertTrue((gate.ROOT / file).is_file(), file)
            self.assertRegex(reason, r"^(#2694 step [1-3]|unassigned): ")


if __name__ == "__main__":
    unittest.main()

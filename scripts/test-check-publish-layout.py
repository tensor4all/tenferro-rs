#!/usr/bin/env python3
"""Focused tests for the crates.io publish-layout checker."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("check-publish-layout.py")
SPEC = importlib.util.spec_from_file_location("check_publish_layout", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot import {SCRIPT}")
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)


VALID_ALL_FEATURES = """\
[package]
name = "tenferro-fixture"
rust-version.workspace = true
keywords = ["tensor"]
categories = ["science"]
documentation = "https://docs.rs/tenferro-fixture"
[package.metadata.docs.rs]
rustdoc-args = ["--cfg", "docsrs"]
all-features = true

[features]
native = []
autodiff = []
"""
VALID_EXPLICIT_FEATURES = VALID_ALL_FEATURES.replace(
    "all-features = true", 'features = ["native", "autodiff"]'
)


class ReleaseOrderTests(unittest.TestCase):
    def metadata(self, *, dependencies: dict[str, list[dict]] | None = None) -> dict:
        """Acyclic baseline fixture; callers override dependencies per test."""

        root = CHECKER.ROOT
        dependencies = dependencies or {
            "tenferro-core-ops": [],
            "tenferro-runtime": [
                {"name": "tenferro-core-ops", "kind": None, "req": "^0.3.0"},
                {"name": "tenferro-hidden", "kind": None, "req": "^0.3.0"},
            ],
            "tenferro-hidden": [],
        }
        packages = []
        for name, crate_dependencies in dependencies.items():
            packages.append(
                {
                    "id": f"{name}-id",
                    "name": name,
                    "manifest_path": str(root / "crates" / name / "Cargo.toml"),
                    "publish": [] if name == "tenferro-hidden" else None,
                    "dependencies": crate_dependencies,
                }
            )
        return {
            "packages": packages,
            "workspace_members": [package["id"] for package in packages],
        }

    def release_text(self, order: list[str]) -> str:
        crates = "\n".join(order)
        return f"## Phase 3 — Publish From The Tag\n\n```text\n{crates}\n```\n"

    def dep(
        self, name: str, *, kind: str = "dev", versioned: bool = True
    ) -> dict:
        entry: dict = {"name": name, "kind": kind}
        if versioned:
            entry["req"] = "^0.3.0"
        return entry

    def test_accepts_topological_order_ignoring_nonpublishable_and_backward_edges(
        self,
    ) -> None:
        errors: list[str] = []
        CHECKER.check_release_order(
            self.metadata(),
            self.release_text(["tenferro-core-ops", "tenferro-runtime"]),
            errors,
        )
        self.assertEqual(errors, [])

    def test_rejects_forward_dev_dependency_on_later_publishable_crate(
        self,
    ) -> None:
        metadata = self.metadata(
            dependencies={
                "tenferro-xla": [self.dep("tenferro-einsum")],
                "tenferro-einsum": [],
            }
        )
        errors: list[str] = []
        CHECKER.check_release_order(
            metadata,
            self.release_text(["tenferro-xla", "tenferro-einsum"]),
            errors,
        )
        self.assertEqual(
            errors,
            [
                "release publish order must place dependency "
                "'tenferro-einsum' before 'tenferro-xla'"
            ],
        )

    def test_accepts_unversioned_forward_dev_dependency(self) -> None:
        # A path-only (unversioned) forward dev-dependency is safe: dev
        # dependencies are stripped from the published manifest and never
        # resolve against crates.io during `cargo package`.
        metadata = self.metadata(
            dependencies={
                "tenferro-xla": [self.dep("tenferro-einsum", versioned=False)],
                "tenferro-einsum": [],
            }
        )
        errors: list[str] = []
        CHECKER.check_release_order(
            metadata,
            self.release_text(["tenferro-xla", "tenferro-einsum"]),
            errors,
        )
        self.assertEqual(errors, [])

    def test_accepts_backward_dev_dependency_on_earlier_publishable_crate(
        self,
    ) -> None:
        metadata = self.metadata(
            dependencies={
                "tenferro-xla": [self.dep("tenferro-einsum")],
                "tenferro-einsum": [],
            }
        )
        errors: list[str] = []
        CHECKER.check_release_order(
            metadata,
            self.release_text(["tenferro-einsum", "tenferro-xla"]),
            errors,
        )
        self.assertEqual(errors, [])

    def test_rejects_normal_dev_publication_cycle(self) -> None:
        # tenferro-cpu -> tenferro-runtime (normal) joined with
        # tenferro-runtime -> tenferro-cpu (dev) forms a publish cycle.
        metadata = self.metadata(
            dependencies={
                "tenferro-cpu": [
                    {"name": "tenferro-runtime", "kind": None, "req": "^0.3.0"}
                ],
                "tenferro-runtime": [self.dep("tenferro-cpu")],
            }
        )
        errors: list[str] = []
        CHECKER.check_release_order(
            metadata,
            self.release_text(["tenferro-runtime", "tenferro-cpu"]),
            errors,
        )
        cycle_errors = [
            error for error in errors if error.startswith("publication cycle")
        ]
        self.assertEqual(len(cycle_errors), 1)
        self.assertIn("tenferro-cpu", cycle_errors[0])
        self.assertIn("tenferro-runtime", cycle_errors[0])

    def test_accepts_unversioned_dev_edge_that_would_otherwise_cycle(
        self,
    ) -> None:
        # tenferro-runtime -> (dev, path-only) tenferro-cpu joined with
        # tenferro-cpu -> (normal, versioned) tenferro-runtime is safe: the
        # unversioned dev edge needs no registry resolution at package time.
        metadata = self.metadata(
            dependencies={
                "tenferro-cpu": [
                    {"name": "tenferro-runtime", "kind": None, "req": "^0.3.0"}
                ],
                "tenferro-runtime": [self.dep("tenferro-cpu", versioned=False)],
            }
        )
        errors: list[str] = []
        CHECKER.check_release_order(
            metadata,
            self.release_text(["tenferro-runtime", "tenferro-cpu"]),
            errors,
        )
        self.assertEqual(errors, [])

    def test_accepts_dev_dependency_on_nonpublishable_crate(self) -> None:
        metadata = self.metadata(
            dependencies={
                "tenferro-runtime": [{"name": "tenferro-hidden", "kind": "dev"}],
                "tenferro-core-ops": [],
                "tenferro-hidden": [],
            }
        )
        errors: list[str] = []
        CHECKER.check_release_order(
            metadata,
            self.release_text(["tenferro-core-ops", "tenferro-runtime"]),
            errors,
        )
        self.assertEqual(errors, [])

    def test_rejects_dependency_after_dependent(self) -> None:
        errors: list[str] = []
        CHECKER.check_release_order(
            self.metadata(),
            self.release_text(["tenferro-runtime", "tenferro-core-ops"]),
            errors,
        )
        self.assertEqual(
            errors,
            [
                "release publish order must place dependency "
                "'tenferro-core-ops' before 'tenferro-runtime'"
            ],
        )

    def test_checks_optional_and_build_dependencies(self) -> None:
        cases = (
            {
                "name": "tenferro-core-ops",
                "kind": None,
                "optional": True,
                "req": "^0.3.0",
            },
            {
                "name": "tenferro-core-ops",
                "kind": "build",
                "optional": False,
                "req": "^0.3.0",
            },
        )
        for dependency in cases:
            with self.subTest(dependency=dependency):
                metadata = self.metadata()
                metadata["packages"][1]["dependencies"] = [dependency]
                errors: list[str] = []
                CHECKER.check_release_order(
                    metadata,
                    self.release_text(["tenferro-runtime", "tenferro-core-ops"]),
                    errors,
                )
                self.assertEqual(
                    errors,
                    [
                        "release publish order must place dependency "
                        "'tenferro-core-ops' before 'tenferro-runtime'"
                    ],
                )

    def test_rejects_missing_unexpected_and_duplicate_membership(self) -> None:
        cases = {
            "missing": (
                ["tenferro-core-ops"],
                "release publish order is missing crates: ['tenferro-runtime']",
            ),
            "unexpected": (
                ["tenferro-core-ops", "tenferro-runtime", "other"],
                "release publish order has unexpected crates: ['other']",
            ),
            "duplicate": (
                ["tenferro-core-ops", "tenferro-runtime", "tenferro-runtime"],
                "release publish order must not contain duplicate crates",
            ),
        }
        for name, (order, expected) in cases.items():
            with self.subTest(name=name):
                errors: list[str] = []
                CHECKER.check_release_order(
                    self.metadata(), self.release_text(order), errors
                )
                self.assertIn(expected, errors)

    def test_requires_exact_unique_phase_heading(self) -> None:
        valid = self.release_text(["tenferro-core-ops", "tenferro-runtime"])
        cases = (
            valid.replace(
                "## Phase 3 — Publish From The Tag",
                "## Phase 3 — Publish From The Tag Extra",
            ),
            valid + "\n## Phase 3 — Publish From The Tag\n",
        )
        for release_text in cases:
            with self.subTest(release_text=release_text):
                errors: list[str] = []
                CHECKER.check_release_order(self.metadata(), release_text, errors)
                self.assertEqual(
                    errors,
                    ["release workflow must contain exactly one exact Phase 3 heading"],
                )

    def test_accepts_phase_heading_indented_by_up_to_three_spaces(self) -> None:
        for indent in range(4):
            with self.subTest(indent=indent):
                errors: list[str] = []
                release_text = self.release_text(
                    ["tenferro-core-ops", "tenferro-runtime"]
                ).replace(
                    "## Phase 3 — Publish From The Tag",
                    f"{' ' * indent}## Phase 3 — Publish From The Tag",
                )
                CHECKER.check_release_order(self.metadata(), release_text, errors)
                self.assertEqual(errors, [])

    def test_stops_phase_at_the_next_heading(self) -> None:
        for indent in range(4):
            with self.subTest(indent=indent):
                errors: list[str] = []
                release_text = self.release_text(
                    ["tenferro-core-ops", "tenferro-runtime"]
                ) + f"\n{' ' * indent}### Other Section\n\n```text\nunrelated\n```\n"
                CHECKER.check_release_order(self.metadata(), release_text, errors)
                self.assertEqual(errors, [])

    def test_ignores_indented_heading_like_content_inside_fence(self) -> None:
        errors: list[str] = []
        release_text = self.release_text(
            ["tenferro-core-ops", "tenferro-runtime"]
        ).replace(
            "```text",
            "```bash\n   ### Not a heading\n```\n\n```text",
        )
        CHECKER.check_release_order(self.metadata(), release_text, errors)
        self.assertEqual(errors, [])

    def test_ignores_heading_like_content_inside_non_order_fence(self) -> None:
        errors: list[str] = []
        release_text = """\
## Phase 3 — Publish From The Tag

```bash
# Build command
cargo build
```

```text
tenferro-core-ops
tenferro-runtime
```
"""
        CHECKER.check_release_order(self.metadata(), release_text, errors)
        self.assertEqual(errors, [])

    def test_rejects_missing_ambiguous_and_malformed_text_fences(self) -> None:
        valid = self.release_text(["tenferro-core-ops", "tenferro-runtime"])
        cases = (
            valid.replace("```text", "```bash"),
            valid + "\n```text\nunrelated\n```\n",
            valid.removesuffix("```\n"),
            valid + "\n```\n",
        )
        for release_text in cases:
            with self.subTest(release_text=release_text):
                errors: list[str] = []
                CHECKER.check_release_order(self.metadata(), release_text, errors)
                self.assertEqual(
                    errors,
                    [
                        "release workflow Phase 3 must contain exactly one "
                        "complete text fence"
                    ],
                )


class WorkspaceDependencyTests(unittest.TestCase):
    def test_structurally_accepts_commented_multiline_git_dependency(self) -> None:
        manifest = """\
[workspace.dependencies]
local = { path = "local" }

# Registry fallback used by cargo publish.
[workspace.dependencies.strided]
git = "https://example.invalid/strided.git"
rev = "0123456789abcdef0123456789abcdef01234567"
version = "0.4.0" # exact registry version
"""
        errors: list[str] = []
        CHECKER.check_workspace_dependencies(manifest, errors)
        self.assertEqual(errors, [])

    def test_structurally_rejects_missing_version_or_rev(self) -> None:
        for missing in ("version", "rev"):
            with self.subTest(missing=missing):
                fields = {
                    "version": 'version = "0.4.0"',
                    "rev": 'rev = "0123456789abcdef0123456789abcdef01234567"',
                }
                fields.pop(missing)
                manifest = """\
[workspace.dependencies.strided]
git = "https://example.invalid/strided.git"
%s
""" % "\n".join(fields.values())
                errors: list[str] = []
                CHECKER.check_workspace_dependencies(manifest, errors)
                self.assertTrue(any(missing in error for error in errors))


class InternalDependencyVersionTests(unittest.TestCase):
    def test_uniform_and_split_layouts(self):
        for gpu_version in ("0.15.0", "0.15.1"):
            with self.subTest(gpu_version=gpu_version):
                manifest = f'''[dependencies]
core = {{ path = "../tenferro-tensor", version = "0.15.0" }}
gpu = {{ package = "tenferro-gpu", path = "../tenferro-gpu", version = "{gpu_version}" }}
[dev-dependencies]
tenferro-ad = {{ path = "../tenferro-ad" }}
'''
                versions = {"tenferro-tensor": "0.15.0", "tenferro-gpu": gpu_version,
                            "tenferro-ad": gpu_version}
                errors = []
                CHECKER._check_internal_dependency_versions(manifest, versions, errors, "Cargo.toml")
                self.assertEqual(errors, [])

    def test_rejects_wrong_target_version(self):
        manifest = '''[dev-dependencies]
tenferro-gpu = { path = "../tenferro-gpu", version = "0.15.0" }
'''
        errors = []
        CHECKER._check_internal_dependency_versions(
            manifest, {"tenferro-gpu": "0.15.1"}, errors, "Cargo.toml"
        )
        self.assertEqual(len(errors), 1)
        self.assertIn('version = "0.15.1"', errors[0])


class PublishMetadataTests(unittest.TestCase):
    def check(self, manifest: str) -> list[str]:
        errors: list[str] = []
        CHECKER.check_crate_metadata(
            "tenferro-fixture", manifest, errors, "fixture/Cargo.toml"
        )
        return errors

    def test_accepts_all_features_mode(self) -> None:
        self.assertEqual(self.check(VALID_ALL_FEATURES), [])

    def test_accepts_explicit_features_mode(self) -> None:
        self.assertEqual(self.check(VALID_EXPLICIT_FEATURES), [])

    def test_accepts_crates_io_keyword_syntax(self) -> None:
        manifest = VALID_ALL_FEATURES.replace(
            'keywords = ["tensor"]', 'keywords = ["123", "a_b", "a-b", "a+b"]'
        )
        self.assertEqual(self.check(manifest), [])

    def test_rejects_missing_rust_version_keywords_categories_and_docs_metadata(self) -> None:
        manifest = VALID_ALL_FEATURES.replace("rust-version.workspace = true\n", "")
        manifest = manifest.replace('keywords = ["tensor"]', "keywords = []")
        manifest = manifest.replace('categories = ["science"]', "categories = []")
        manifest = manifest.replace("[package.metadata.docs.rs]", "[package.metadata.missing]")
        errors = self.check(manifest)
        self.assertTrue(any("rust-version" in error for error in errors))
        self.assertTrue(any("keywords" in error for error in errors))
        self.assertTrue(any("categories" in error for error in errors))
        self.assertTrue(any("docs.rs" in error for error in errors))

    def test_rejects_invalid_keyword_and_category_counts(self) -> None:
        manifest = VALID_ALL_FEATURES.replace(
            'keywords = ["tensor"]',
            'keywords = ["a", "b", "c", "d", "e", "f"]',
        ).replace(
            'categories = ["science"]',
            'categories = ["science", "mathematics", "algorithms", "simulation", "data-structures", "no-std"]',
        )
        errors = self.check(manifest)
        self.assertTrue(any("keywords must contain 1-5" in error for error in errors))
        self.assertTrue(any("categories must contain 1-5" in error for error in errors))

    def test_rejects_invalid_keyword_syntax(self) -> None:
        cases = (
            '["tensor words"]',
            '["tensor!"]',
            '["_tensor"]',
            '["ténsor"]',
            '["abcdefghijklmnopqrstu"]',
        )
        for keywords in cases:
            with self.subTest(keywords=keywords):
                errors = self.check(VALID_ALL_FEATURES.replace('keywords = ["tensor"]', f"keywords = {keywords}"))
                self.assertTrue(any("keywords" in error and "syntax" in error for error in errors))

        errors = self.check(
            VALID_ALL_FEATURES.replace(
                'keywords = ["tensor"]', 'keywords = ["tensor", "tensor"]'
            )
        )
        self.assertTrue(any("keywords must be unique" in error for error in errors))

    def test_rejects_invalid_documentation_url(self) -> None:
        errors = self.check(
            VALID_ALL_FEATURES.replace(
                'documentation = "https://docs.rs/tenferro-fixture"',
                'documentation = "https://example.invalid/tenferro-fixture"',
            )
        )
        self.assertTrue(any("documentation" in error for error in errors))

    def test_rejects_invalid_docs_rs_modes(self) -> None:
        cases = (
            VALID_ALL_FEATURES.replace("all-features = true", ""),
            VALID_ALL_FEATURES.replace("all-features = true", "all-features = false"),
            VALID_ALL_FEATURES.replace("all-features = true", 'features = []'),
            VALID_ALL_FEATURES.replace("all-features = true", 'features = "native"'),
            VALID_EXPLICIT_FEATURES.replace(
                'features = ["native", "autodiff"]',
                'all-features = true\nfeatures = ["native"]',
            ),
            VALID_EXPLICIT_FEATURES.replace(
                'features = ["native", "autodiff"]',
                'all-features = false\nfeatures = ["native"]',
            ),
            VALID_EXPLICIT_FEATURES.replace(
                'features = ["native", "autodiff"]',
                'features = ["missing-feature"]',
            ),
        )
        for manifest in cases:
            with self.subTest(manifest=manifest):
                self.assertTrue(
                    any("docs.rs" in error for error in self.check(manifest))
                )

    def test_discovers_publishable_workspace_members_without_heuristics(
        self,
    ) -> None:
        metadata = {
            "workspace_members": ["publishable-id", "hidden-id"],
            "packages": [
                {
                    "id": "publishable-id",
                    "name": "future-crate",
                    "manifest_path": "/anywhere/future/Cargo.toml",
                    "publish": None,
                },
                {
                    "id": "hidden-id",
                    "name": "tenferro-hidden",
                    "manifest_path": "/crates/tenferro-hidden/Cargo.toml",
                    "publish": [],
                },
                {
                    "id": "nonmember-id",
                    "name": "tenferro-nonmember",
                    "manifest_path": str(
                        CHECKER.ROOT / "crates/tenferro-nonmember/Cargo.toml"
                    ),
                    "publish": None,
                },
            ],
        }
        self.assertEqual(CHECKER.publishable_crates(metadata), {"future-crate"})


class ReadmeDependencyVersionTests(unittest.TestCase):
    def _metadata(
        self,
        root: Path,
        *,
        crate_version: str = "0.17.0",
        rsmpi_req: str = "^0.9.0",
    ) -> dict:
        packages = [
            {
                "id": "tenferro-runtime-id",
                "name": "tenferro-runtime",
                "version": crate_version,
                "manifest_path": str(root / "crates" / "tenferro-runtime" / "Cargo.toml"),
                "readme": "../../README.md",
                "publish": None,
                "dependencies": [],
            },
            {
                "id": "tenferro-mpi-id",
                "name": "tenferro-mpi",
                "version": crate_version,
                "manifest_path": str(root / "crates" / "tenferro-mpi" / "Cargo.toml"),
                "readme": "README.md",
                "publish": None,
                "dependencies": [
                    {"name": "rsmpi-rt", "kind": None, "req": rsmpi_req},
                ],
            },
        ]
        return {
            "packages": packages,
            "workspace_members": [pkg["id"] for pkg in packages],
        }

    def test_accepts_matching_readme_crate_and_prose_dep_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "crates" / "tenferro-runtime").mkdir(parents=True)
            (root / "crates" / "tenferro-mpi").mkdir(parents=True)
            (root / "README.md").write_text(
                "```toml\n[dependencies]\ntenferro-runtime = \"0.17\"\nserde = \"1\"\n```\n",
                encoding="utf-8",
            )
            (root / "crates" / "tenferro-mpi" / "README.md").write_text(
                "Uses [`rsmpi-rt`](https://crates.io/crates/rsmpi-rt) 0.9.0-rc.1+build.7.\n\n"
                "``` ,ignore\nnot TOML\n```\n\n"
                "```toml\n[dependencies]\ntenferro-mpi = { version = \"0.17\", features = [\"system\"] }\n```\n\n"
                "```toml\ntenferro-mpi = { version = \"0.17.0\", features = [\"runtime\"] }\n```\n",
                encoding="utf-8",
            )
            errors: list[str] = []
            CHECKER.check_readme_dependency_versions(
                self._metadata(root, rsmpi_req="^0.9.0-rc.1"), errors, root=root
            )
            self.assertEqual(errors, [])

    def test_rejects_stale_readme_crate_versions_in_root_and_crate_readmes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "crates" / "tenferro-runtime").mkdir(parents=True)
            (root / "crates" / "tenferro-mpi").mkdir(parents=True)
            (root / "README.md").write_text(
                "```toml\n[dependencies]\ntenferro-runtime = \"0.16\"\n```\n",
                encoding="utf-8",
            )
            (root / "crates" / "tenferro-mpi" / "README.md").write_text(
                "Uses [`rsmpi-rt`](https://crates.io/crates/rsmpi-rt) 0.9.0-rc.1+build.7.\n\n"
                "```toml\n[dependencies]\ntenferro-mpi = { version = \"0.1\", features = [\"system\"] }\n```\n\n"
                "```toml\ntenferro-mpi = { version = \"0.1\", features = [\"runtime\"] }\n```\n",
                encoding="utf-8",
            )
            errors: list[str] = []
            CHECKER.check_readme_dependency_versions(
                self._metadata(root), errors, root=root
            )
            self.assertEqual(len(errors), 4)
            self.assertTrue(any("tenferro-runtime" in err and "0.16" in err for err in errors))
            self.assertEqual(
                sum("tenferro-mpi" in err and "0.1" in err for err in errors), 2
            )
            self.assertTrue(
                any("'0.9.0-rc.1+build.7'" in err and "expected '0.9.0'" in err for err in errors)
            )

    def test_readme_version_matching_rules(self) -> None:
        self.assertTrue(CHECKER._readme_version_matches("0.17", "0.17.0"))
        self.assertTrue(CHECKER._readme_version_matches("0.17.0", "0.17.0"))
        self.assertTrue(CHECKER._readme_version_matches("=0.17.0", "0.17.0"))
        self.assertFalse(CHECKER._readme_version_matches("0.1", "0.17.0"))
        self.assertFalse(CHECKER._readme_version_matches("0.17.1", "0.17.0"))
        self.assertTrue(CHECKER._readme_version_matches("0.0.3", "0.0.3"))
        self.assertFalse(CHECKER._readme_version_matches("0.0", "0.0.3"))
        self.assertTrue(CHECKER._readme_version_matches("1", "1.2.3"))
        self.assertTrue(CHECKER._readme_version_matches("1.2", "1.2.3"))
        self.assertTrue(CHECKER._readme_version_matches("1.2.3", "1.2.3"))
        self.assertFalse(CHECKER._readme_version_matches("^^1.2.3", "1.2.3"))
        self.assertFalse(CHECKER._readme_version_matches("1.2.3", "^=1.2.3"))
        self.assertFalse(CHECKER._readme_version_matches("1.3", "1.2.3"))
        self.assertTrue(CHECKER._readme_version_matches("0.17.0-rc.1", "0.17.0-rc.1"))
        self.assertTrue(CHECKER._readme_version_matches("0.17.0-rc.1+a", "0.17.0-rc.1+b"))
        self.assertFalse(CHECKER._readme_version_matches("0.17.0-rc.2", "0.17.0-rc.1"))
        self.assertFalse(CHECKER._readme_version_matches("0.17", "0.17.0-rc.1"))


if __name__ == "__main__":
    unittest.main()

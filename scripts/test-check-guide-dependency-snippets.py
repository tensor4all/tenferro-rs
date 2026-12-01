#!/usr/bin/env python3
"""Regression tests for guide dependency and setup-policy checks."""
from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
import tempfile
import types


ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check_guide_dependency_snippets",
    ROOT / "scripts" / "check-guide-dependency-snippets.py",
)
if SPEC is None or SPEC.loader is None:  # pragma: no cover
    raise RuntimeError("unable to load guide checker")
CHECKER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CHECKER
SPEC.loader.exec_module(CHECKER)


def test_all_guides_reject_commit_checkout_hashes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        guide = root / "docs" / "guides" / "pinned.md"
        guide.parent.mkdir(parents=True)
        guide.write_text(
            "```bash\ngit clone https://example.invalid/repo.git\n"
            "git checkout 0123456789abcdef\n"
            "git -C repo checkout deadbeef\n"
            "git checkout -b work cafe1234\n```\n",
            encoding="utf-8",
        )

        findings = CHECKER.guide_commit_checkout_hashes(root)
        assert findings == [
            (guide, 3, "0123456789abcdef"),
            (guide, 4, "deadbeef"),
            (guide, 5, "cafe1234"),
        ]
        try:
            CHECKER.validate_no_guide_commit_checkout_hashes(root)
        except RuntimeError as error:
            assert "pinned.md:3" in str(error)
        else:  # pragma: no cover
            raise AssertionError("commit checkout hash should be rejected")


def test_non_commit_checkout_targets_remain_allowed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        guide = root / "docs" / "guides" / "branch.md"
        guide.parent.mkdir(parents=True)
        guide.write_text(
            "git checkout main\ngit checkout feature/deadbeef-fix\n",
            encoding="utf-8",
        )
        CHECKER.validate_no_guide_commit_checkout_hashes(root)
        assert CHECKER.guide_commit_checkout_hashes(root) == []


def _git(cwd: pathlib.Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=cwd, capture_output=True, text=True, check=True,
    )
    return done.stdout.strip()


def test_rev_reachability_rejects_orphaned_sha() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        repo = pathlib.Path(tmp) / "remote"
        repo.mkdir()
        _git(repo, "init", "-q", "-b", "main")
        for name in ("a", "b", "c"):
            (repo / name).write_text(name)
            _git(repo, "add", name)
            _git(repo, "commit", "-q", "-m", name)
        tip = _git(repo, "rev-parse", "HEAD")
        ancestor = _git(repo, "rev-parse", "HEAD~1")
        # Orphan: only reachable from a pull ref, like the real cpueinsum-rs#92 head.
        _git(repo, "checkout", "-q", "-b", "scratch", "HEAD~2")
        (repo / "x").write_text("x")
        _git(repo, "add", "x")
        _git(repo, "commit", "-q", "-m", "x")
        orphan = _git(repo, "rev-parse", "HEAD")
        _git(repo, "update-ref", "refs/pull/1/head", orphan)
        _git(repo, "checkout", "-q", "main")
        _git(repo, "branch", "-D", "scratch")
        url = repo.as_uri()

        CHECKER.check_rev_reachable(url, tip)  # branch tip: ls-remote only
        CHECKER.check_rev_reachable(url, ancestor)  # ancestor: graph fetch
        for bad in (orphan, orphan[:7]):
            try:
                CHECKER.check_rev_reachable(url, bad)
            except RuntimeError as error:
                assert f"rev {bad} is not reachable from any ref in {url}" in str(error)
            else:  # pragma: no cover
                raise AssertionError(f"{bad} should be rejected")


def test_scratch_fetch_repo_disables_background_git_writers() -> None:
    with CHECKER.scratch_fetch_repo("tenferro-reach-") as tmp:
        scratch = pathlib.Path(tmp)
        assert _git(scratch, "rev-parse", "--is-bare-repository") == "true"
        # A post-fetch maintenance/gc child writes objects/info/commit-graphs/ late
        # enough to race the teardown (run 46735601601); none of it may run here.
        for key, value in (
            ("gc.auto", "0"),
            ("maintenance.auto", "false"),
            ("fetch.writeCommitGraph", "false"),
            ("gc.writeCommitGraph", "false"),
        ):
            assert _git(scratch, "config", "--get", key) == value
    assert not scratch.exists()


def test_scratch_fetch_repo_teardown_cannot_fail_the_check() -> None:
    leaked: list[pathlib.Path] = []

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise OSError(39, "Directory not empty", "commit-graphs")

    real_shutil = CHECKER.shutil
    CHECKER.shutil = types.SimpleNamespace(rmtree=refuse)
    try:
        with CHECKER.scratch_fetch_repo("tenferro-reach-") as tmp:
            leaked.append(pathlib.Path(tmp))
            assert (pathlib.Path(tmp) / "HEAD").is_file()
    finally:
        CHECKER.shutil = real_shutil
    for scratch in leaked:
        real_shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    test_all_guides_reject_commit_checkout_hashes()
    test_non_commit_checkout_targets_remain_allowed()
    test_rev_reachability_rejects_orphaned_sha()
    test_scratch_fetch_repo_disables_background_git_writers()
    test_scratch_fetch_repo_teardown_cannot_fail_the_check()

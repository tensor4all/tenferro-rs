#!/usr/bin/env python3
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLEAN = """[[package]]
name = "colmat"
version = "0.34.1"
[[package]]
name = "threadteam"
version = "0.6.0"
[[package]]
name = "strided-basic"
version = "0.18.0"
[[package]]
name = "strided-fused"
version = "0.18.0"
[[package]]
name = "strided-kernel"
version = "0.18.0"
[[package]]
name = "strided-nn"
version = "0.18.0"
[[package]]
name = "strided-perm"
version = "0.18.0"
[[package]]
name = "strided-traits"
version = "0.18.0"
[[package]]
name = "strided-view"
version = "0.18.0"
"""
MIXED = CLEAN + """[[package]]
name = "strided-view"
version = "0.17.0"
"""

LATEST = {"colmat": "0.34.1", "threadteam": "0.6.0", **{f"strided-{n}": "0.18.0" for n in
          ("basic", "fused", "kernel", "nn", "perm", "traits", "view")}}


def run(lock_text, latest=None, exceptions=""):
    """Run the checker offline: latest stable versions come from a fixture."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "Cargo.lock"
        p.write_text(lock_text)
        reg = Path(d) / "latest.json"
        reg.write_text(json.dumps(LATEST if latest is None else latest))
        exc = Path(d) / "exceptions.toml"
        exc.write_text(exceptions)
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "check-stack-versions.py"), "--lock", str(p),
                            "--registry-json", str(reg), "--exceptions", str(exc)], capture_output=True, text=True)
        return r.returncode, r.stdout

def test_repository_exceptions_are_justified():
    """Every committed exception names a package, a reason, and a tracked issue."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_stack_versions", ROOT / "scripts" / "check-stack-versions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for package, entry in module.load_exceptions(ROOT / module.EXCEPTIONS_PATH).items():
        assert package and entry.reason.strip()
        assert entry.issue.startswith("https://github.com/"), package


def main():
    test_repository_exceptions_are_justified()
    assert run(CLEAN)[0] == 0
    assert run(MIXED)[0] == 1
    forbidden = CLEAN + '[[package]]\nname = "t4a-faer-traits"\nversion = "0.24.3"\n'
    rc, out = run(forbidden)
    assert rc == 1 and "forbidden dependency t4a-faer-traits" in out
    upstream = CLEAN + '[[package]]\nname = "faer"\nversion = "0.22.0"\n'
    rc, out = run(upstream)
    assert rc == 1 and "forbidden dependency faer" in out
    unlisted = CLEAN + '[[package]]\nname = "strided-einsum"\nversion = "0.12.0"\n'
    rc, out = run(unlisted)
    assert rc == 1 and "unlisted strided-einsum" in out
    missing = '[[package]]\nname = "threadteam"\nversion = "0.6.0"\n'
    rc, out = run(missing)
    assert rc == 1 and "missing colmat" in out
    # The expected version is crates.io latest, not a hard-coded minor.
    wrong = CLEAN.replace('version = "0.34.1"', 'version = "0.33.0"')
    rc, out = run(wrong)
    assert rc == 1 and "colmat lock=0.33.0 latest=0.34.1" in out
    dup = CLEAN + '[[package]]\nname = "tcontract-exec"\nversion = "0.12.0"\n[[package]]\nname = "tcontract-exec"\nversion = "0.13.0"\n'
    rc, out = run(dup)
    assert rc == 1 and "multiple stack versions" in out
    # Optional strided crates may be absent.
    short = CLEAN.replace('[[package]]\nname = "strided-view"\nversion = "0.18.0"\n', '')
    assert run(short)[0] == 0
    # Lag against crates.io latest: unexcepted fails, excepted warns, stale warns.
    behind = CLEAN.replace('version = "0.6.0"', 'version = "0.5.0"')
    rc, out = run(behind)
    assert rc == 1 and "threadteam lock=0.5.0 latest=0.6.0 NOT excepted" in out
    exc = '[[exception]]\npackage = "threadteam"\nreason = "r"\nissue = "https://github.com/o/r/issues/1"\n'
    rc, out = run(behind, exceptions=exc)
    assert rc == 0 and "WARN stack-lag threadteam" in out and "issues/1" in out
    rc, out = run(CLEAN, exceptions=exc)
    assert rc == 0 and "WARN stale" in out
    ahead = CLEAN + '[[package]]\nname = "tidu"\nversion = "0.5.0"\n'
    rc, out = run(ahead, latest={**LATEST, "tidu": "0.4.0"})
    assert rc == 1 and "tidu lock=0.5.0 latest=0.4.0" in out
    # Git-sourced crates are left to check-git-pin-content.py.
    git = CLEAN + '[[package]]\nname = "t4a-cuda-kernels"\nversion = "0.5.0"\nsource = "git+https://github.com/tensor4all/t4a-cuda-kernels?rev=abc#abc"\n'
    assert run(git, latest={**LATEST, "t4a-cuda-kernels": "0.4.0"})[0] == 0
    rc, out = run(ahead, latest=LATEST)
    assert rc == 1 and "<not published" in out
    # Non-stack crates are ignored.
    assert run(CLEAN + '[[package]]\nname = "serde"\nversion = "1.0.0"\n')[0] == 0
    # An exception without reason or issue is rejected.
    rc, _ = run(CLEAN, exceptions='[[exception]]\npackage = "threadteam"\nreason = "r"\n')
    assert rc != 0
    print("test-check-stack-versions: ok")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

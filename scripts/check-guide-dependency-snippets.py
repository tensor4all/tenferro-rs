#!/usr/bin/env python3
"""Compile smoke tests from guide dependency snippets."""
from __future__ import annotations

import argparse
import contextlib
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
from collections.abc import Iterator
from dataclasses import dataclass

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None


# Refs cargo does not fetch for a `rev`: a sha only reachable from these is orphaned.
NON_CARGO_REF_PREFIXES = ("refs/pull/", "refs/merge-requests/", "refs/changes/")
GIT_REV_PIN = re.compile(r'git\s*=\s*"([^"]+)"\s*,\s*rev\s*=\s*"([^"]+)"')
SKIP_DIRS = {"target", ".git", "node_modules"}


@dataclass(frozen=True)
class GuideCase:
    name: str
    guide_path: str
    required_deps: tuple[str, ...]
    required_features: dict[str, tuple[str, ...]]
    source: str


EINSUM_SOURCE = r"""
use tenferro_ad::{EagerRuntime, Tensor};
use tenferro_cpu::{runtime_engine_id, runtime_engine_registration, CpuEngine};
use tenferro_einsum::{EagerEinsumOps, TracedEinsumOps};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = Tensor::from_vec_col_major(
        vec![2, 3],
        vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
    )?;
    let b = Tensor::from_vec_col_major(
        vec![3, 2],
        vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],
    )?;

    let trace = TraceContext::new();
    let a_in = trace.input_concrete_shape(a.dtype(), &[2, 3])?;
    let b_in = trace.input_concrete_shape(b.dtype(), &[3, 2])?;
    let c = trace.einsum(&[&a_in, &b_in], "ij,jk->ik")?;
    let program = GraphCompiler::new().compile(&c)?;
    let mut engine = CpuEngine::serial();
    let mut runtime_builder = Runtime::builder();
    runtime_builder.register_engine(runtime_engine_registration(&engine)?)?;
    runtime_builder.install_extension_module(tenferro_einsum::extension_module::<CpuEngine>(
        runtime_engine_id()?,
    )?)?;
    let runtime = runtime_builder.build()?;
    let reads = [
        tenferro_runtime::TensorRead::from_tensor(&a),
        tenferro_runtime::TensorRead::from_tensor(&b),
    ];
    let prepared = runtime.prepare(&program, &reads, &[engine.target()])?;
    let mut outputs = runtime.run(&mut [&mut engine], &prepared, &reads)?;
    assert_eq!(outputs.remove(0).into_tensor(&mut engine)?.shape(), &[2, 2]);

    let ctx = EagerRuntime::new()?;
    let u = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    let v = ctx.variable_from(Tensor::from_vec_col_major(vec![3], vec![3.0_f64, 4.0, 5.0])?)?;
    let outer = ctx.with_eager_session(&mut engine, |s| s.einsum(&[&u, &v], "i,j->ij"))?;
    assert_eq!(outer.shape(), &[2, 3]);

    Ok(())
}
"""


LINALG_SOURCE = r"""
use tenferro_ad::AdContext;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{FullPivLu, LinalgOps};
use tenferro_runtime::{Tensor, CoreOps};

fn max_abs_diff(lhs: &Tensor, rhs: &Tensor) -> f64 {
    lhs.as_slice::<f64>()
        .unwrap()
        .iter()
        .zip(rhs.as_slice::<f64>().unwrap())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f64::max)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules()?)?
        .build()?;

    let mut engine = CpuEngine::serial();
    let a = Tensor::from_vec_col_major(
        vec![2, 2],
        vec![0.0_f64, 2.0, 1.0, 3.0],
    )?;
    let FullPivLu { p, l, u, q, parity } = a.full_piv_lu(&mut engine)?;

    let pt = p.transpose(&[1, 0], &mut engine)?;
    let pt_l = pt.matmul(&l, &mut engine)?;
    let pt_lu = pt_l.matmul(&u, &mut engine)?;
    let reconstructed = pt_lu.matmul(&q, &mut engine)?;
    assert!(max_abs_diff(&reconstructed, &a) < 1.0e-12);

    assert_eq!(parity.shape(), &[] as &[usize]);
    let parity_value = parity.as_slice::<f64>().unwrap()[0];
    assert!(parity_value == 1.0 || parity_value == -1.0);

    let b = Tensor::from_vec_col_major(vec![2, 1], vec![-1.0_f64, 5.0])?;
    let x = a.full_piv_lu_solve(&b, &mut engine)?;
    assert_eq!(x.shape(), &[2, 1]);

    Ok(())
}
"""


TENSOR_SOURCE = r"""
use tenferro_ad::{EagerRuntime, Tensor};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{CompareDir, CoreOps};
use tenferro_tensor::{Rank, TypedTensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut x = TypedTensor::<f64>::from_vec_col_major(
        vec![2, 2],
        vec![1.0, 2.0, 3.0, 4.0],
    )?;
    *x.get_mut(&[0, 1])? = 5.0;
    assert_eq!(*x.get(&[1, 1])?, 4.0);

    let static_rank = TypedTensor::<f64, Rank<2>>::from_vec_col_major(
        [2, 2],
        vec![1.0, 2.0, 3.0, 4.0],
    )?;
    assert_eq!(static_rank.rank(), 2);

    let mut engine = CpuEngine::serial();
    let lhs = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![1.0, 2.0, 3.0])?;
    let rhs = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![4.0, 5.0, 6.0])?;
    let sum = lhs.add(&rhs, &mut engine)?;
    let product = lhs.mul(&rhs, &mut engine)?;
    let mask = sum.compare(&product, CompareDir::Lt, &mut engine)?;
    assert_eq!(mask.as_slice()?, &[false, true, true]);

    let ctx = EagerRuntime::new()?;
    let tracked = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    assert_eq!(tracked.shape(), &[1]);

    Ok(())
}
"""


FFT_SOURCE = r"""
use num_complex::Complex64;
use tenferro_ad::AdContext;
use tenferro_cpu::{runtime_engine_id, runtime_engine_registration, CpuEngine};
use tenferro_fft::TracedFftOps;
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _ad = AdContext::builder().build()?;
    let trace = TraceContext::new();
    let x = trace.from_vec_col_major(
        vec![4],
        vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(2.0, 0.0),
            Complex64::new(3.0, 0.0),
            Complex64::new(4.0, 0.0),
        ],
    )?;
    let y = x.fft()?;

    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&y)?;
    let mut engine = CpuEngine::serial();
    let engine_id = runtime_engine_id()?;
    let mut runtime_builder = Runtime::builder();
    runtime_builder.register_engine(runtime_engine_registration(&engine)?)?;
    runtime_builder
        .install_extension_module(tenferro_fft::extension_module::<CpuEngine>(engine_id)?)?;
    let runtime = runtime_builder.build()?;
    let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
    let mut outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
    assert_eq!(outputs.remove(0).into_tensor(&mut engine)?.shape(), &[4]);

    Ok(())
}
"""


CASES = (
    GuideCase(
        name="einsum",
        guide_path="docs/guides/einsum.md",
        required_deps=(
            "tenferro-runtime",
            "tenferro-cpu",
            "tenferro-ad",
            "tenferro-einsum",
        ),
        required_features={"tenferro-einsum": ("autodiff",)},
        source=EINSUM_SOURCE,
    ),
    GuideCase(
        name="linear-algebra",
        guide_path="docs/guides/linear-algebra.md",
        required_deps=("tenferro-runtime", "tenferro-cpu", "tenferro-ad", "tenferro-linalg"),
        required_features={"tenferro-linalg": ("autodiff",)},
        source=LINALG_SOURCE,
    ),
    GuideCase(
        name="tensor-operations",
        guide_path="docs/guides/tensor-operations.md",
        required_deps=("tenferro-runtime", "tenferro-cpu", "tenferro-tensor", "tenferro-ad"),
        required_features={},
        source=TENSOR_SOURCE,
    ),
    GuideCase(
        name="tenferro-fft",
        guide_path="docs/guides/tenferro-fft.md",
        required_deps=("num-complex", "tenferro-runtime", "tenferro-cpu", "tenferro-ad", "tenferro-fft"),
        required_features={"tenferro-fft": ("autodiff",)},
        source=FFT_SOURCE,
    ),
)


_COMMIT_HASH = re.compile(r"[0-9a-f]{7,40}", flags=re.IGNORECASE)


def checkout_commit_hash(line: str) -> str | None:
    """Return a standalone commit hash from one shell-style Git checkout."""

    try:
        tokens = shlex.split(line, comments=True)
    except ValueError:
        return None
    try:
        git_index = tokens.index("git")
        checkout_index = tokens.index("checkout", git_index + 1)
    except ValueError:
        return None
    for token in tokens[checkout_index + 1 :]:
        if token in {"&&", ";", "||"}:
            break
        if _COMMIT_HASH.fullmatch(token):
            return token
    return None


def guide_commit_checkout_hashes(root: pathlib.Path) -> list[tuple[pathlib.Path, int, str]]:
    """Return commit-hash checkout commands found in every user guide."""

    guides = sorted((root / "docs" / "guides").rglob("*.md"))
    findings: list[tuple[pathlib.Path, int, str]] = []
    for path in guides:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if commit := checkout_commit_hash(line):
                findings.append((path, line_number, commit))
    return findings


def validate_no_guide_commit_checkout_hashes(root: pathlib.Path) -> None:
    """Reject rebase-sensitive commit pins in all user-facing guides."""

    findings = guide_commit_checkout_hashes(root)
    if findings:
        details = "; ".join(
            f"{path.relative_to(root)}:{line}: git checkout {commit}"
            for path, line, commit in findings
        )
        raise RuntimeError(f"guide commit checkout hash pin found: {details}")


def _git(*args: str, cwd: str | None = None) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=False
    )


def parse_ls_remote(output: str) -> dict[str, str]:
    """Map ref name to sha, using the peeled commit for annotated tags."""

    refs: dict[str, str] = {}
    for line in output.splitlines():
        sha, _, ref = line.partition("\t")
        if not ref or ref.startswith(NON_CARGO_REF_PREFIXES):
            continue
        if ref.endswith("^{}"):
            refs[ref[:-3]] = sha
        else:
            refs.setdefault(ref, sha)
    return refs


@contextlib.contextmanager
def scratch_fetch_repo(prefix: str) -> Iterator[str]:
    """Yield a bare scratch repo for a graph-only fetch, and never fail on teardown.

    `git fetch` leaves a detached maintenance process behind: on git 2.56.1 the
    scratch repo's `objects/info/commit-graphs/` appears tens of milliseconds
    *after* the command returns (run 46735601601 failed with `OSError: [Errno 39]
    Directory not empty: 'commit-graphs'` raised from
    `TemporaryDirectory.__exit__`). A writer still running while the scratch tree
    is removed is a teardown concern, not a finding about the pin: disable that
    writer in the scratch repo, and leak a tree that cannot be removed instead of
    turning it into a docs-build failure.
    """

    directory = tempfile.mkdtemp(prefix=prefix)
    try:
        _git("init", "--bare", "-q", directory)
        for key, value in (
            ("gc.auto", "0"),
            ("maintenance.auto", "false"),
            ("fetch.writeCommitGraph", "false"),
            ("gc.writeCommitGraph", "false"),
        ):
            _git("config", key, value, cwd=directory)
        yield directory
    finally:
        try:
            shutil.rmtree(directory, ignore_errors=True)
        except OSError:
            # The verdict is already decided; a leftover scratch tree is not a finding.
            pass


def check_rev_reachable(url: str, rev: str) -> None:
    """Fail unless `rev` is reachable from a branch or tag of `url`.

    Cost: one `git ls-remote` (refs only, no objects). A rev equal to a branch or
    tag tip is accepted from that alone. Otherwise a blob-less fetch of
    heads/tags (commit graph only) decides with `for-each-ref --contains`.
    """

    msg = f"rev {rev} is not reachable from any ref in {url}"
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        raise RuntimeError(f"{msg} (pin the full 40-hex sha, not an abbreviation)")
    listed = _git("ls-remote", url)
    if listed.returncode != 0:
        raise RuntimeError(f"git ls-remote {url} failed: {listed.stderr.strip()}")
    refs = parse_ls_remote(listed.stdout)
    if rev in refs.values():
        return
    with scratch_fetch_repo("tenferro-reach-") as tmp:
        fetched = _git(
            "fetch", "-q", "--no-tags", "--filter=blob:none", url,
            "+refs/heads/*:refs/remotes/o/heads/*", "+refs/tags/*:refs/remotes/o/tags/*",
            cwd=tmp,
        )
        if fetched.returncode != 0:
            raise RuntimeError(f"git fetch {url} failed: {fetched.stderr.strip()}")
        if _git("cat-file", "-e", f"{rev}^{{commit}}", cwd=tmp).returncode != 0:
            raise RuntimeError(msg)
        contains = _git(
            "for-each-ref", "--contains", rev, "--count=1", "--format=%(refname)",
            "refs/remotes/o", cwd=tmp,
        )
        if contains.returncode != 0 or not contains.stdout.strip():
            raise RuntimeError(msg)


def manifest_git_rev_pins(root: pathlib.Path) -> list[tuple[str, str]]:
    """Return the unique (url, rev) pairs pinned by `git = ..., rev = ...` in any Cargo.toml."""

    pins: set[tuple[str, str]] = set()
    for manifest in sorted(root.rglob("Cargo.toml")):
        if SKIP_DIRS & set(manifest.relative_to(root).parts):
            continue
        for url, rev in GIT_REV_PIN.findall(manifest.read_text(encoding="utf-8")):
            pins.add((url, rev))
    return sorted(pins)


def validate_git_rev_pins(root: pathlib.Path) -> None:
    for url, rev in manifest_git_rev_pins(root):
        check_rev_reachable(url, rev)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", default=".", help="Repository root")
    return parser.parse_args()


def extract_dependency_block(root: pathlib.Path, case: GuideCase) -> str:
    path = root / case.guide_path
    text = path.read_text(encoding="utf-8")
    for match in re.finditer(r"```toml\n(.*?)\n```", text, flags=re.DOTALL):
        block = match.group(1).strip()
        if "[dependencies]" in block:
            return block
    raise RuntimeError(f"{case.guide_path}: no TOML [dependencies] block found")


def load_dependency_table(block: str, case: GuideCase) -> dict:
    if tomllib is None:
        raise RuntimeError("Python 3.11+ is required to parse guide dependency snippets")
    parsed = tomllib.loads(block)
    dependencies = parsed.get("dependencies")
    if not isinstance(dependencies, dict):
        raise RuntimeError(f"{case.guide_path}: dependency block does not parse as TOML")
    return dependencies


def dependency_features(spec: object) -> set[str]:
    if isinstance(spec, dict):
        features = spec.get("features", [])
        if isinstance(features, list):
            return {str(feature) for feature in features}
    return set()


def validate_dependency_contract(dependencies: dict, case: GuideCase) -> None:
    missing = [dep for dep in case.required_deps if dep not in dependencies]
    if missing:
        raise RuntimeError(f"{case.guide_path}: missing dependencies: {', '.join(missing)}")

    for dep, features in case.required_features.items():
        enabled = dependency_features(dependencies[dep])
        missing_features = [feature for feature in features if feature not in enabled]
        if missing_features:
            joined = ", ".join(missing_features)
            raise RuntimeError(f"{case.guide_path}: {dep} missing features: {joined}")


def absolutize_repo_paths(block: str, root: pathlib.Path) -> str:
    def replace(match: re.Match[str]) -> str:
        raw = match.group(1)
        path = pathlib.PurePosixPath(raw)
        parts = path.parts
        if "crates" in parts:
            crate_index = parts.index("crates")
            absolute = root.joinpath(*parts[crate_index:]).resolve()
            return f'path = "{absolute}"'
        return match.group(0)

    return re.sub(r'path\s*=\s*"([^"]+)"', replace, block)


def cargo_environment(target_dir: pathlib.Path) -> dict[str, str]:
    """Return the environment for an independent guide Cargo workspace."""

    env = os.environ.copy()
    env.setdefault("CARGO_PROFILE_DEV_DEBUG", "0")
    env["CARGO_TARGET_DIR"] = str(target_dir)
    return env


def run_case(root: pathlib.Path, target_dir: pathlib.Path, case: GuideCase) -> None:
    block = extract_dependency_block(root, case)
    dependencies = load_dependency_table(block, case)
    validate_dependency_contract(dependencies, case)

    with tempfile.TemporaryDirectory(prefix=f"tenferro-guide-{case.name}-") as tmp:
        tmp_path = pathlib.Path(tmp)
        (tmp_path / "src").mkdir()
        (tmp_path / "Cargo.toml").write_text(
            textwrap.dedent(
                f"""
                [package]
                name = "guide-dependency-{case.name}"
                version = "0.0.0"
                edition = "2021"
                publish = false

                [workspace]

                {absolutize_repo_paths(block, root)}
                """
            ).lstrip(),
            encoding="utf-8",
        )
        (tmp_path / "src/main.rs").write_text(
            textwrap.dedent(case.source).lstrip(),
            encoding="utf-8",
        )
        result = subprocess.run(
            ["cargo", "run", "--quiet", "--manifest-path", str(tmp_path / "Cargo.toml")],
            cwd=root,
            env=cargo_environment(target_dir),
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(f"{case.guide_path}: dependency smoke test failed")


def main() -> int:
    args = parse_args()
    root = pathlib.Path(args.root_dir).resolve()
    target_dir = root / "target" / "guide-snippet-check"

    try:
        validate_no_guide_commit_checkout_hashes(root)
        validate_git_rev_pins(root)
        for case in CASES:
            run_case(root, target_dir, case)
    except RuntimeError as err:
        print(err, file=sys.stderr)
        return 1

    print(f"guide-dependency-snippets-ok: {len(CASES)} guides verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

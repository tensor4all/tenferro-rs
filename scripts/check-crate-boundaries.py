#!/usr/bin/env python3
"""Check crate-boundary rules that are easy to regress mechanically."""

from __future__ import annotations

import pathlib
import re
import sys
import tomllib

from boundary_sources import boundary_lines, code_lines


ROOT = pathlib.Path(__file__).resolve().parents[1]

# Operation families outside the core (#2694). They take the `autodiff` and `cuda`
# capabilities from the public crates, never from an internal one.
EXTENSION_CRATES = (
    "crates/tenferro-einsum",
    "crates/tenferro-fft",
    "crates/tenferro-linalg",
    "ext/sparse",
    "ext/tropical",
)
# Implementation crates: an extension must go through the public engine/runtime API,
# never through the crate that happens to implement it today.
IMPLEMENTATION_PACKAGES = frozenset({"tenferro-cpu-basic"})
INTERNAL_PACKAGE = re.compile(
    r"^tenferro-internal-|^(?:" + "|".join(map(re.escape, IMPLEMENTATION_PACKAGES)) + ")$"
)

# Exceptions to the public-API-only gate (#2694 step 4) live in
# scripts/crate-boundary-allowances.toml, one entry per banned item with the files that still
# use it, the reason, and the step of #2694 that removes it. An allowance that no longer
# matches a violation FAILS the check (stale), so the list can only shrink: delete the entry
# in the PR that removes the use.
ALLOWANCES_FILE = ROOT / "scripts" / "crate-boundary-allowances.toml"


def load_allowances(path: pathlib.Path = ALLOWANCES_FILE) -> dict[tuple[str, str], str]:
    """Map (file, banned item) to `removed_by: reason`."""
    allowances: dict[tuple[str, str], str] = {}
    for entry in tomllib.loads(path.read_text(encoding="utf-8")).get("allow", []):
        for file in entry["files"]:
            allowances[(file, entry["item"])] = f"{entry['removed_by']}: {entry['reason']}"
    return allowances


def iter_files(path: pathlib.Path):
    if path.is_file():
        yield path
        return
    for candidate in sorted(path.rglob("*")):
        if candidate.is_file():
            yield candidate


def dependency_packages(manifest: dict) -> dict[str, str]:
    """Map every dependency alias to its package name, including target tables."""
    packages: dict[str, str] = {}
    for key, value in manifest.items():
        if key in ("dependencies", "dev-dependencies", "build-dependencies"):
            for alias, spec in value.items():
                packages[alias] = spec.get("package", alias) if isinstance(spec, dict) else alias
        elif key == "target" and isinstance(value, dict):
            for target in value.values():
                packages.update(dependency_packages(target))
    return packages


def check_extension_features_use_public_crates() -> list[str]:
    """Extension crates forward a feature of a public crate, never of an internal one."""
    violations: list[str] = []
    for crate in EXTENSION_CRATES:
        manifest = tomllib.loads((ROOT / crate / "Cargo.toml").read_text(encoding="utf-8"))
        packages = dependency_packages(manifest)
        for feature, items in manifest.get("features", {}).items():
            for item in items:
                if item.startswith("dep:") or "/" not in item:
                    continue
                alias, _, _ = item.partition("/")
                # Dependency aliases are local names: resolve before the ban.
                package = packages.get(alias.removesuffix("?"), alias.removesuffix("?"))
                if INTERNAL_PACKAGE.match(package):
                    violations.append(
                        f"{crate}/Cargo.toml: feature `{feature}` takes `{item}` from the "
                        f"internal package `{package}`; take it from a public crate (#2694)"
                    )
    return violations


# --------------------------------------------------------------------------------------
# Public-API-only gate (#2694 step 4)
# --------------------------------------------------------------------------------------

ITEM_RE = re.compile(
    r"^\s*pub\s+(?:unsafe\s+|async\s+|const\s+|extern\s+(?:\S+\s+)?)*"
    r"(?:fn|struct|enum|trait|type|const|static|mod|union)\s+(\w+)"
)
PUB_USE_RE = re.compile(r"^\s*pub\s+use\b")
CONTAINER_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:impl|trait)\b")
IDENT_RE = re.compile(r"[A-Za-z_]\w*")


def package_idents(manifest: dict) -> set[str]:
    """Rust identifiers a crate is reachable by: its lib name or package name."""
    package = manifest.get("package", {}).get("name", "")
    return {manifest.get("lib", {}).get("name", package.replace("-", "_"))}


def workspace_packages(root: pathlib.Path) -> dict[str, pathlib.Path]:
    """Map package name to crate directory for every crate under crates/ and ext/."""
    found: dict[str, pathlib.Path] = {}
    for manifest_path in sorted([*root.glob("crates/*/Cargo.toml"), *root.glob("ext/*/Cargo.toml")]):
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        name = manifest.get("package", {}).get("name")
        if name:
            found[name] = manifest_path.parent
    return found


def hidden_items(crate_dir: pathlib.Path) -> set[str]:
    """Names of `#[doc(hidden)] pub` items addressable by path (not methods).

    Lexical, not type-checked: it sees `#[doc(hidden)]` followed by a `pub` item that is
    not inside an `impl`/`trait` block. A hidden `pub use` contributes the names it
    re-exports. Methods are not nameable by path, so they are out of scope here.
    """
    names: set[str] = set()
    for file_path in iter_files(crate_dir / "src"):
        if file_path.suffix != ".rs":
            continue
        lines = code_lines(file_path.read_text(encoding="utf-8"))
        stack: list[bool] = []  # True = impl/trait body
        pending = False
        index = 0
        while index < len(lines):
            line = lines[index]
            stripped = line.strip()
            in_container = any(stack)
            if re.match(r"#!?\[\s*doc\s*\(\s*hidden\s*\)\s*\]", stripped):
                pending = True
            elif pending and stripped and not stripped.startswith("#["):
                if not in_container:
                    if PUB_USE_RE.match(line):
                        statement = line
                        while ";" not in statement and index + 1 < len(lines):
                            index += 1
                            statement += " " + lines[index]
                        tail = statement.split("use", 1)[1]
                        names.update(
                            n for n in IDENT_RE.findall(tail) if n not in {"as", "self", "super", "crate", "pub"}
                        )
                    else:
                        match = ITEM_RE.match(line)
                        if match:
                            names.add(match.group(1))
                pending = False
            line = lines[index]
            is_container = bool(CONTAINER_RE.match(line))
            for char in line:
                if char == "{":
                    stack.append(is_container)
                    is_container = False
                elif char == "}" and stack:
                    stack.pop()
            index += 1
    return names


def banned_use_sites(root: pathlib.Path, crate: str) -> list[tuple[str, str, int, str]]:
    """Return (file, item, line, why) for every reach-in from one extension crate."""
    packages = workspace_packages(root)
    crate_dir = root / crate
    manifest = tomllib.loads((crate_dir / "Cargo.toml").read_text(encoding="utf-8"))
    sites: list[tuple[str, str, int, str]] = []

    # 1. Manifest: any dependency table, resolving renames to the package name.
    aliases = dependency_packages(manifest)
    banned_idents: dict[str, str] = {}
    for alias, package in aliases.items():
        if INTERNAL_PACKAGE.match(package):
            sites.append((f"{crate}/Cargo.toml", package, 1, "internal/implementation dependency"))
            banned_idents[alias.replace("-", "_")] = package
            if package in packages:
                other = tomllib.loads((packages[package] / "Cargo.toml").read_text(encoding="utf-8"))
                for ident in package_idents(other):
                    banned_idents[ident] = package
    # Also ban the idents of internal crates even when the manifest edge is absent
    # (a transitive re-export would still be a reach-in).
    for package, directory in packages.items():
        if INTERNAL_PACKAGE.match(package):
            other = tomllib.loads((directory / "Cargo.toml").read_text(encoding="utf-8"))
            for ident in package_idents(other):
                banned_idents.setdefault(ident, package)

    # 2. Hidden items of the public workspace crates this crate depends on.
    hidden: dict[str, set[str]] = {}
    for alias, package in aliases.items():
        if package in packages and not INTERNAL_PACKAGE.match(package):
            names = hidden_items(packages[package])
            if names:
                other = tomllib.loads((packages[package] / "Cargo.toml").read_text(encoding="utf-8"))
                for ident in package_idents(other) | {alias.replace("-", "_")}:
                    hidden[ident] = names

    for file_path in iter_files(crate_dir):
        if file_path.suffix != ".rs":
            continue
        rel = file_path.relative_to(root).as_posix()
        lines = code_lines(file_path.read_text(encoding="utf-8"))
        for number, line in enumerate(lines, start=1):
            for ident, package in banned_idents.items():
                if re.search(r"\b" + re.escape(ident) + r"\b", line):
                    sites.append((rel, package, number, f"uses `{ident}`"))
        text = "\n".join(lines)
        for ident, names in hidden.items():
            for match in re.finditer(r"\b" + re.escape(ident) + r"\s*::", text):
                start = match.start()
                prefix = text[max(0, start - 200) : start]
                last_stmt = re.split(r"[;{}]", prefix)[-1]
                is_use = re.search(r"\buse\b[^;]*$", last_stmt) is not None
                if is_use:
                    end = text.find(";", start)
                    segment_text = text[start : end if end != -1 else len(text)]
                else:
                    segment_text = re.match(r"\w+(?:\s*::\s*\w+)*", text[start:]).group(0)
                for found in IDENT_RE.finditer(segment_text):
                    if found.group(0) in names and found.group(0) != ident:
                        line_no = text.count("\n", 0, start + found.start()) + 1
                        sites.append(
                            (rel, f"{ident}::{found.group(0)}", line_no, "uses a #[doc(hidden)] item")
                        )
    return sites


def check_extensions_use_public_api_only(
    root: pathlib.Path = ROOT,
    crates: tuple[str, ...] = EXTENSION_CRATES,
    allowances: dict[tuple[str, str], str] | None = None,
) -> list[str]:
    """Extension crates may not depend on internal/implementation crates or hidden items.

    Name-based, not type-checked: `use tenferro_gpu::cuda;` followed by `cuda::Hidden`
    and glob imports are not resolved; a hidden item is recognised by its path segments.
    """
    allowances = load_allowances() if allowances is None else allowances
    violations: list[str] = []
    used: set[tuple[str, str]] = set()
    for crate in crates:
        for rel, item, line_no, why in banned_use_sites(root, crate):
            key = (rel, item)
            if key in allowances:
                used.add(key)
                continue
            violations.append(
                f"{rel}:{line_no}: `{item}` ({why}); extensions use the public API only (#2694)"
            )
    for key, reason in allowances.items():
        if key not in used and any(key[0].startswith(crate + "/") for crate in crates):
            violations.append(
                f"stale allowance {key[0]} / `{key[1]}` ({reason}): the use is gone, delete the entry"
            )
    return violations


def check_tensor_has_no_gpu_runtime_deps() -> list[str]:
    forbidden = (
        "cubecl",
        "cudarc",
        "tenferro-gpu",
        "tenferro-internal-gpubackend",
    )
    tensor = ROOT / "crates" / "tenferro-tensor"
    paths = [tensor / "Cargo.toml", tensor / "src"]
    violations: list[str] = []
    for path in paths:
        for file_path in iter_files(path):
            for line_no, line in boundary_lines(file_path):
                for token in forbidden:
                    if re.search(r"\b" + re.escape(token).replace(r"\-", "[-_]") + r"\b", line):
                        rel = file_path.relative_to(ROOT)
                        violations.append(f"{rel}:{line_no}: forbidden tensor-core GPU dependency/reference `{token}`")
    return violations


def check_runtime_has_no_gpu_backend_deps() -> list[str]:
    forbidden = ("tenferro-gpu", "tenferro_gpu")
    runtime = ROOT / "crates" / "tenferro-runtime"
    paths = [runtime / "Cargo.toml", runtime / "src"]
    violations: list[str] = []
    for path in paths:
        for file_path in iter_files(path):
            for line_no, line in boundary_lines(file_path):
                for token in forbidden:
                    if re.search(r"\b" + re.escape(token) + r"\b", line):
                        rel = file_path.relative_to(ROOT)
                        violations.append(
                            f"{rel}:{line_no}: forbidden runtime GPU backend dependency/reference `{token}`"
                        )
    return violations


def check_internal_device_decomposed() -> list[str]:
    """Ensure the old catch-all device crate does not re-enter live crates."""

    violations: list[str] = []
    manifest = ROOT / "crates" / "tenferro-internal-device" / "Cargo.toml"
    if manifest.exists():
        violations.append(
            "crates/tenferro-internal-device/Cargo.toml: old device facade crate must be decomposed"
        )
    root_manifest = ROOT / "tenferro-internal-device" / "Cargo.toml"
    if root_manifest.exists():
        violations.append(
            "tenferro-internal-device/Cargo.toml: old root-level device facade crate must be decomposed"
        )

    forbidden = ("tenferro-internal-device", "tenferro_device")
    paths = [
        ROOT / ".github" / "workflows",
        ROOT / "crates" / "tenferro-einsum" / "Cargo.toml",
        ROOT / "crates" / "tenferro-einsum" / "src",
    ]
    for path in paths:
        for file_path in iter_files(path):
            text = file_path.read_text(encoding="utf-8")
            for line_no, line in enumerate(text.splitlines(), start=1):
                for token in forbidden:
                    if token in line:
                        rel = file_path.relative_to(ROOT)
                        violations.append(
                            f"{rel}:{line_no}: forbidden old device crate token `{token}`"
                        )
    return violations


def main() -> int:
    violations = [
        *check_tensor_has_no_gpu_runtime_deps(),
        *check_runtime_has_no_gpu_backend_deps(),
        *check_internal_device_decomposed(),
        *check_extension_features_use_public_crates(),
        *check_extensions_use_public_api_only(
            allowances={} if "--no-allowances" in sys.argv[1:] else None
        ),
    ]
    if violations:
        print("crate-boundary check failed:", file=sys.stderr)
        for violation in violations:
            print(f"  {violation}", file=sys.stderr)
        return 1
    print("crate-boundary-ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

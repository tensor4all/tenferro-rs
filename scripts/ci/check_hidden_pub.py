#!/usr/bin/env python3
"""Ratchet on `#[doc(hidden)] pub` items (#2943).

`docs/design/api-and-convention-freeze.md` says a `#[doc(hidden)]` item that is
`pub` is release surface unless a design document names it as a bridge, and
`api/allowlist.txt` (E06) lists the approved bridges. This script lists every
`#[doc(hidden)]` item that is `pub` and reachable outside its crate, as
`crate::path::name`, and fails on any that is in neither

  * `api/allowlist.txt`            approved bridges (owner + design reference), and
  * `api/hidden-pub-baseline.txt`  the findings on main when the ratchet landed.

The baseline may only shrink. A new bridge goes into `api/allowlist.txt` with an
owner and a design-document reference, never into the baseline.

Reachability is decided from source tokens, without compiling: modules are
followed from `src/lib.rs` through `mod` declarations; an item is reachable when
every enclosing module is `pub`, or when its name is mentioned in a `pub use`
of the crate. Members of a `#[doc(hidden)]` module are covered by the module.
Feature gates are ignored, so the list does not depend on enabled features.
Struct fields and enum variants are not listed. The approximation can only
mis-list an item; the baseline absorbs today's mis-listings.

Usage:
    python3 scripts/ci/check_hidden_pub.py [--check|--list|--write-baseline]
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST = Path("api") / "allowlist.txt"
BASELINE = Path("api") / "hidden-pub-baseline.txt"

# A scan that matches (almost) nothing is a broken scanner, not a clean tree: the
# check fails below these floors. Real tree at landing: 11 crates, 405 items.
MIN_CRATES = 8
MIN_ITEMS = 300

BASELINE_HEADER = """\
# `#[doc(hidden)] pub` items reachable outside their crate, as of the day
# scripts/ci/check_hidden_pub.py entered CI (#2943). This file may only shrink:
# delete a line when the item is removed or made non-`pub`.
#
# A NEW bridge does not go here. Per docs/design/api-and-convention-freeze.md it
# goes into api/allowlist.txt with an owner and a design-document reference.
#
# Regenerate (only to remove lines): python3 scripts/ci/check_hidden_pub.py --write-baseline
"""

ITEM_KEYWORDS = (
    "fn",
    "struct",
    "enum",
    "union",
    "trait",
    "type",
    "mod",
    "use",
    "impl",
    "const",
    "static",
    "macro_rules",
)


def load_lexer():
    path = Path(__file__).with_name("check-twin-paths.py")
    spec = importlib.util.spec_from_file_location("_twin_paths_lexer", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.lex


lex = load_lexer()
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*$")


def match_close(tokens: list[str], opening: int) -> int:
    pairs = {"{": "}", "(": ")", "[": "]"}
    open_token = tokens[opening]
    close_token = pairs[open_token]
    depth = 0
    for index in range(opening, len(tokens)):
        if tokens[index] == open_token:
            depth += 1
        elif tokens[index] == close_token:
            depth -= 1
            if depth == 0:
                return index
    return len(tokens) - 1


def header_end(tokens: list[str], start: int, whole_item: bool) -> int:
    """Index of the `{` or `;` ending an item header at bracket depth zero.

    `whole_item` (const, static, type, use) treats braces as ordinary brackets so
    that an initializer or a `use a::{b, c};` group does not end the header.
    """
    depth = 0
    for index in range(start, len(tokens)):
        token = tokens[index]
        if token in {"(", "["} or (whole_item and token == "{"):
            depth += 1
        elif token in {")", "]"} or (whole_item and token == "}"):
            depth -= 1
        elif depth == 0 and (token == ";" or (token == "{" and not whole_item)):
            return index
    return len(tokens) - 1


def item_kind(header: list[str]) -> str | None:
    if "fn" in header:
        before_paren = header[: header.index("(")] if "(" in header else header
        if "fn" in before_paren:
            return "fn"
    for token in header:
        if token in ITEM_KEYWORDS:
            return token
    return None


def is_pub(header: list[str]) -> bool:
    if not header or header[0] != "pub":
        return False
    if header[1:2] == ["("] and {"crate", "super", "in", "self"} & set(header[2:5]):
        return False
    return True


def impl_target(header: list[str]) -> tuple[str | None, bool]:
    """(type name, is_trait_impl) of an `impl` header."""
    index = header.index("impl") + 1
    if header[index : index + 1] == ["<"]:
        depth = 0
        while index < len(header):
            if header[index] == "<":
                depth += 1
            elif header[index] == ">":
                depth -= 1
            elif header[index] == ">>":
                depth -= 2
            index += 1
            if depth <= 0:
                break
    rest = header[index:]
    if "where" in rest:
        rest = rest[: rest.index("where")]
    trait_impl = "for" in rest
    if trait_impl:
        rest = rest[rest.index("for") + 1 :]
    name = None
    for token in rest:
        if token in {"<", "where"}:
            break
        if IDENT.match(token) and token not in {"dyn", "mut", "const"}:
            name = token
    return name, trait_impl


class Crate:
    def __init__(self, name: str, src: Path):
        self.name = name
        self.src = src
        self.found: set[str] = set()
        self.unreachable: dict[str, str] = {}  # key -> simple name, hidden but in a private module
        self.reexported: set[str] = set()

    def walk(self) -> None:
        for root_file in ("lib.rs",):
            path = self.src / root_file
            if path.exists():
                self.file(path, [], self.src, True)
        for key, simple in self.unreachable.items():
            if simple in self.reexported:
                self.found.add(key)

    def file(self, path: Path, module: list[str], directory: Path, reachable: bool) -> None:
        tokens, _lines = lex(path.read_text(encoding="utf-8"))
        self.scope(tokens, 0, len(tokens), module, directory, reachable, None)

    def child_directory(self, path_dir: Path, name: str) -> tuple[Path, Path] | None:
        flat = path_dir / f"{name}.rs"
        nested = path_dir / name / "mod.rs"
        if flat.exists():
            return flat, path_dir / name
        if nested.exists():
            return nested, path_dir / name
        return None

    def record(self, key: str, simple: str, reachable: bool) -> None:
        if reachable:
            self.found.add(key)
        else:
            self.unreachable[key] = simple

    def scope(
        self,
        tokens: list[str],
        start: int,
        end: int,
        module: list[str],
        directory: Path,
        reachable: bool,
        container: tuple[str, bool] | None,
    ) -> None:
        """Walk the items of one body. `container` is (kind, is_pub) for a
        trait or inherent impl, whose members are named `Type::member`."""
        index = start
        while index < end:
            hidden = False
            test = False
            while index < end and tokens[index] == "#":
                open_at = index + 1
                if tokens[open_at : open_at + 1] == ["!"]:
                    open_at += 1
                if tokens[open_at : open_at + 1] != ["["]:
                    break
                close = match_close(tokens, open_at)
                attribute = tokens[open_at + 1 : close]
                if attribute[:3] == ["doc", "(", "hidden"]:
                    hidden = True
                if attribute[:4] == ["cfg", "(", "test", ")"]:
                    test = True
                index = close + 1
            if index >= end:
                break
            head = index
            probe = header_end(tokens, head, False)
            probe_header = tokens[head : min(probe, end)]
            kind = item_kind(probe_header)
            whole = kind in {"const", "static", "type", "use"}
            stop = header_end(tokens, head, whole)
            header = tokens[head:stop]
            kind = item_kind(header)
            opens_body = stop < len(tokens) and tokens[stop] == "{" and not whole
            body_end = match_close(tokens, stop) if opens_body else stop
            index = body_end + 1
            if kind is None or test:
                continue
            published = is_pub(header)
            if kind == "use":
                if published:
                    self.reexported.update(t for t in header if IDENT.match(t))
                    if hidden:
                        key = "::".join([self.name, *module, "use:" + "".join(header[header.index("use") + 1 :])])
                        self.record(key, "", reachable)
                continue
            if kind == "impl":
                target, trait_impl = impl_target(header)
                if opens_body and target and not trait_impl and not hidden:
                    self.scope(tokens, stop + 1, body_end, module, directory, reachable, (target, False))
                continue
            keyword = header.index(kind)
            name = header[keyword + 1] if keyword + 1 < len(header) else ""
            if kind == "macro_rules":
                continue
            in_trait = container is not None and container[1]
            if kind == "mod":
                child_reachable = reachable and published
                if hidden and published:
                    self.record("::".join([self.name, *module, name]), name, reachable)
                    continue
                if tokens[stop] == "{":
                    self.scope(
                        tokens, stop + 1, body_end, [*module, name], directory / name, child_reachable, None
                    )
                else:
                    found = self.child_directory(directory, name)
                    if found:
                        child_file, child_dir = found
                        self.file(child_file, [*module, name], child_dir, child_reachable)
                continue
            if hidden and (published or in_trait):
                if container is not None:
                    key = "::".join([self.name, *module, container[0], name])
                else:
                    key = "::".join([self.name, *module, name])
                self.record(key, container[0] if container else name, reachable)
            if kind == "trait" and opens_body:
                self.scope(tokens, stop + 1, body_end, module, directory, reachable and published, (name, True))


def crate_name(manifest: Path) -> str | None:
    in_package = False
    for line in manifest.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_package = stripped == "[package]"
        elif in_package:
            match = re.match(r'name\s*=\s*"([^"]+)"', stripped)
            if match:
                return match.group(1).replace("-", "_")
    return None


def hidden_pub_items(root: Path, scanned: list[str] | None = None) -> set[str]:
    """All hidden pub items; crate names that were scanned are appended to `scanned`."""
    found: set[str] = set()
    for manifest in sorted((root / "crates").glob("*/Cargo.toml")):
        name = crate_name(manifest)
        src = manifest.parent / "src"
        if name is None or not (src / "lib.rs").exists():
            continue
        crate = Crate(name, src)
        crate.walk()
        if scanned is not None and crate.found:
            scanned.append(name)
        found |= crate.found
    return found


def read_entries(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def is_bridge(item: str, bridges: set[str]) -> bool:
    """An allowlist entry names the public path (`tenferro_cpu::with_x`), which
    may be a re-export of a deeper definition (`tenferro_cpu::borrowed::with_x`):
    it covers an item of the same crate whose path ends with the entry's tail."""
    for entry in bridges:
        if item == entry:
            return True
        crate, _, tail = entry.partition("::")
        if tail and item.startswith(crate + "::") and item.endswith("::" + tail):
            return True
    return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root-dir", default=ROOT, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Fail on a new item (default).")
    modes.add_argument("--list", action="store_true", help="Print every hidden pub item.")
    modes.add_argument(
        "--write-baseline", action="store_true", help="Rewrite the baseline from the current items."
    )
    parser.add_argument("--min-crates", type=int, default=MIN_CRATES, help="Floor: crates that must yield an item.")
    parser.add_argument("--min-items", type=int, default=MIN_ITEMS, help="Floor: items the scan must find.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root_dir.resolve()
    if not (root / "crates").is_dir():
        print(f"error: {root} has no crates/ directory", file=sys.stderr)
        return 2
    scanned: list[str] = []
    items = hidden_pub_items(root, scanned)
    if args.list:
        print("\n".join(sorted(items)))
        return 0
    if args.write_baseline:
        bridges = read_entries(root / ALLOWLIST)
        body = "".join(f"{item}\n" for item in sorted(items) if not is_bridge(item, bridges))
        (root / BASELINE).write_text(BASELINE_HEADER + body, encoding="utf-8")
        return 0
    if len(items) < args.min_items or len(scanned) < args.min_crates:
        print(
            f"hidden-pub check failed: the scan found {len(items)} item(s) in {len(scanned)} crate(s), "
            f"below the floor of {args.min_items} item(s) in {args.min_crates} crate(s). "
            "The scanner is probably broken (or the floor needs a deliberate update).",
            file=sys.stderr,
        )
        return 1
    bridges = read_entries(root / ALLOWLIST)
    approved = read_entries(root / BASELINE)
    new = sorted(item for item in items - approved if not is_bridge(item, bridges))
    stale = sorted(read_entries(root / BASELINE) - items)
    for item in stale:
        print(f"stale baseline entry (delete it): {item}", file=sys.stderr)
    if new:
        for item in new:
            print(f"new #[doc(hidden)] pub item: {item}", file=sys.stderr)
        print(
            f"hidden-pub check failed: {len(new)} item(s) are in neither {ALLOWLIST.as_posix()} "
            f"nor {BASELINE.as_posix()}. A `#[doc(hidden)] pub` item is release surface "
            "(docs/design/api-and-convention-freeze.md): make it non-pub, or add it to "
            f"{ALLOWLIST.as_posix()} with an owner and a design-document reference.",
            file=sys.stderr,
        )
        return 1
    print(f"hidden-pub check ok: {len(items)} item(s), {len(stale)} stale baseline entr(ies)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Markdown summary of the public-API difference between two generated surfaces (#2943).

`scripts/api-snapshot.sh` writes one `cargo public-api -ss` file per crate/profile.
This prints, per profile, the items added and removed between a base and a head
directory, so a reviewer sees every new `pub` item that a PR introduces. It is
informational: it exits 0 whatever the difference is.

Usage: python3 scripts/ci/api_surface_diff.py <base-dir> <head-dir>
"""

from __future__ import annotations

import difflib
import sys
from pathlib import Path

# A summary larger than this is cut per profile; the full lists are in the job log.
MAX_LINES_PER_PROFILE = 200


def read_items(path: Path) -> list[str]:
    if not path.exists():
        return []
    return sorted({line.rstrip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()})


def render(base: Path, head: Path) -> str:
    profiles = sorted({p.name for p in base.glob("*.txt")} | {p.name for p in head.glob("*.txt")})
    sections: list[str] = []
    added_total = removed_total = 0
    for name in profiles:
        before, after = read_items(base / name), read_items(head / name)
        lines = list(difflib.unified_diff(before, after, f"base/{name}", f"head/{name}", n=0, lineterm=""))
        # With lineterm="" difflib still emits a bare "+"/"-" record next to each
        # changed item; those carry no item, so they are neither counted nor shown.
        lines = [l for l in lines if l not in {"+", "-"}]
        added = sum(1 for l in lines if l.startswith("+") and not l.startswith("+++"))
        removed = sum(1 for l in lines if l.startswith("-") and not l.startswith("---"))
        if not added and not removed:
            continue
        added_total += added
        removed_total += removed
        shown = [l for l in lines if not l.startswith("@@")]
        if len(shown) > MAX_LINES_PER_PROFILE:
            shown = shown[:MAX_LINES_PER_PROFILE] + [f"... {len(shown) - MAX_LINES_PER_PROFILE} more line(s) not shown"]
        sections.append(f"<details><summary><code>{name}</code>: +{added} / -{removed}</summary>\n\n```diff\n" + "\n".join(shown) + "\n```\n\n</details>\n")
    header = "## Public API diff (merge base -> head)\n\n"
    if not sections:
        return header + "No public item was added or removed.\n"
    return header + f"{added_total} public item line(s) added, {removed_total} removed. Informational; review every new `pub` item.\n\n" + "\n".join(sections)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    sys.stdout.write(render(Path(argv[1]), Path(argv[2])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

#!/usr/bin/env python3
"""Recompute docs/benchmarks/2798-rebased-before-after-ryzen-ai-max-395.txt.

Usage: python3 -I docs/benchmarks/raw2805/summarize.py   (from the repo root)
Reads before-{1,2,3}.csv / after-{1,2,3}.csv next to this file, prints the table
(median over the 3 runs of each run's per-cell median) and the number of cells
whose (checksum, dot_identity) differs between any two runs (expected 0).
"""
import csv
import pathlib
import statistics as st

HERE = pathlib.Path(__file__).resolve().parent


def load(tag):
    runs = []
    for i in (1, 2, 3):
        lines = [l for l in (HERE / f"{tag}-{i}.csv").read_text().splitlines()
                 if not l.startswith(("Cpus", "#"))]
        runs.append(list(csv.DictReader(lines)))
    return runs


B, A = load("before"), load("after")
cells = {}
for runs in (B, A):
    for run in runs:
        for x in run:
            cells.setdefault((x["graph"], int(x["nodes"])), set()).add((x["checksum"], x["dot_identity"]))
print("cells with >1 (checksum, dot_identity) variant:", sum(len(v) > 1 for v in cells.values()), "of", len(cells))
print("graph | nodes | JVP before us | JVP after us | ratio | VJP before us | VJP after us | ratio")
for g, n in sorted(cells):
    def med(R, c):
        return st.median(float(x[c]) for run in R for x in run if (x["graph"], int(x["nodes"])) == (g, n))
    jb, ja, vb, va = med(B, "jvp_us"), med(A, "jvp_us"), med(B, "vjp_us"), med(A, "vjp_us")
    print(f"{g} | {n} | {jb:.1f} | {ja:.1f} | {ja/jb:.3f}x | {vb:.1f} | {va:.1f} | {va/vb:.3f}x")

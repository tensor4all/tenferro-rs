#!/usr/bin/env bash
# Public API surface of every published tenferro crate (#2552, S0; #2663).
#
#   scripts/api-snapshot.sh    compile the surface into a temporary directory
#                               and check it against the api_ops! registries
#
# Nothing is committed (#2663): the surface is generated, and the verdict is
# scripts/check-api-registry-conformance.py's (#2602) — an undeclared eager
# entry point, a duplicate alias or an engine argument outside the session
# boundary fails whatever the surface contains. The generated files stay in
# the temporary directory for inspection when the check fails.
#
# Needs `cargo-public-api` and the pinned nightly below (rustdoc JSON); the
# rendering of rustdoc JSON changes between nightlies, so CI installs the same
# dated toolchain (`.github/workflows/ci-pr-workspace-tests.yml`, `api-surface`).
# Override with API_SNAPSHOT_TOOLCHAIN only to try a newer nightly, then re-pin
# both. The feature combinations are fixed below and documented in
# api/README.md; change both together. The surface is review evidence, not a
# proof of behaviour.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "$#" -ne 0 ]; then
    echo "usage: $0" >&2
    exit 2
fi

toolchain="${API_SNAPSHOT_TOOLCHAIN:-nightly-2026-07-18}"

# Every root-workspace package that is published (`publish = false` packages,
# including the standalone ext/sparse and ext/tropical manifests, are excluded).
# tenferro-internal-extension-macros is a proc-macro crate, for which rustdoc
# emits no JSON; its exported macros are reviewed through the crates using them.
# Format: <crate> <file-suffix> <features ("-" for the default set)>.
# The second row of a crate is its docs.rs feature set, which is the combination
# that widens the documented public surface; a crate with one row has no default
# feature set, so its default build and its docs.rs build document the same
# surface (tenferro-cpu's `ledger`/`route-report` only gate `#[doc(hidden)]` items).
# tenferro-mpi is built twice: its `system` backend needs system MPI headers and
# libclang, so the docs.rs feature set (`runtime`) is the documented row and the
# `default` row proves the crate also builds without MPI at all.
COMBOS=(
    "tenferro-tensor-core default -"
    "tenferro-tensor default -"
    "tenferro-core-ops default -"
    "cbrng default -"
    "tenferro-internal-cpu-kernels default -"
    "tenferro-cpu-basic default -"
    "tenferro-cpu-fused default -"
    "tenferro-cpu default -"
    "tenferro-runtime default -"
    "tenferro-internal-ops default -"
    "tenferro-internal-ops all autodiff,cuda"
    "tenferro-gpu default -"
    "tenferro-gpu cuda cuda"
    "tenferro-gpu metal metal"
    "tenferro-xla default -"
    "tenferro-xla pjrt pjrt"
    "tenferro-einsum default -"
    "tenferro-einsum autodiff-cuda autodiff,cuda"
    "tenferro-ad default -"
    "tenferro-ad cuda cuda"
    "tenferro-linalg default -"
    "tenferro-linalg autodiff-cuda autodiff,cuda"
    "tenferro-fft default -"
    "tenferro-fft autodiff-cuda-fftw autodiff,cuda,fftw"
    "tenferro-mpi default -"
    "tenferro-mpi runtime runtime"
    "tenferro-hdf5 default -"
    "tenferro-hdf5 hdf5 hdf5"
)

# API_SNAPSHOT_TOLERATE_MISSING=1 skips a row whose package or feature this
# revision does not have. The `api-surface` job sets it for the merge-base
# worktree, which runs this script with the pull request's COMBOS against the
# merge base's manifests: a pull request that adds a published crate or a
# feature must not fail the job on the half that cannot build what it added. A
# row this revision does have is still compiled, so a real build error fails.
if [ "${API_SNAPSHOT_TOLERATE_MISSING:-0}" = 1 ]; then
    mapfile -t COMBOS < <(
        printf '%s\n' "${COMBOS[@]}" | python3 -c '
import json, subprocess, sys
meta = json.loads(
    subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        capture_output=True, text=True, check=True,
    ).stdout
)
have = {p["name"]: set(p["features"]) for p in meta["packages"]}
for line in sys.stdin:
    line = line.rstrip("\n")
    crate, suffix, features = line.split()
    if crate not in have:
        print(f"api-snapshot: skip {crate} ({suffix}): not in this revision", file=sys.stderr)
        continue
    if features != "-" and not set(features.split(",")) <= have[crate]:
        print(
            f"api-snapshot: skip {crate} ({suffix}): no feature {features} in this revision",
            file=sys.stderr,
        )
        continue
    sys.stdout.write(line + "\n")
'
    )
fi

# API_SNAPSHOT_OUT_DIR keeps the generated surface in that directory (the
# `api-surface` job diffs it against the merge base, #2943);
# API_SNAPSHOT_SKIP_CHECK=1 only generates it, for a revision whose registries
# this revision's checker does not apply to.
if [ -n "${API_SNAPSHOT_OUT_DIR:-}" ]; then
    out_dir="$API_SNAPSHOT_OUT_DIR"
    mkdir -p "$out_dir"
else
    out_dir=$(mktemp -d)
    trap 'rm -rf "$out_dir"' EXIT
fi

for combo in "${COMBOS[@]}"; do
    read -r crate suffix features <<<"$combo"
    args=(-p "$crate" -ss)
    if [ "$features" != - ]; then
        args+=(--features "$features")
    fi
    if [ "$suffix" = default ]; then
        file="$out_dir/$crate.txt"
    else
        file="$out_dir/$crate+$suffix.txt"
    fi
    echo "api-snapshot: $crate ($suffix)" >&2
    RUSTUP_TOOLCHAIN="$toolchain" cargo public-api "${args[@]}" >"$file"
done

if [ "${API_SNAPSHOT_SKIP_CHECK:-0}" = 1 ]; then
    echo "api-snapshot: surface written to $out_dir (conformance check skipped)" >&2
    exit 0
fi

if python3 scripts/check-api-registry-conformance.py --surface-dir "$out_dir"; then
    echo "api-snapshot: ok" >&2
else
    trap - EXIT
    echo "api-snapshot: the compiled surface does not conform to the api_ops! registries; surface kept at $out_dir" >&2
    exit 1
fi

#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
manifest="$root/tests/fixtures/extension-authoring/Cargo.toml"

if grep -q 'tenferro-internal-' "$manifest"; then
  echo "extension authoring fixture must not depend on tenferro-internal-* crates" >&2
  exit 1
fi

cargo run --quiet --manifest-path "$manifest"
# The capabilities a downstream extension forwards from the public crates (#2694): `autodiff`
# from tenferro-ad and `cuda` from tenferro-gpu. Without a CUDA device the GPU window check is
# compile-only; with one it runs a vendor-style copy on the engine's stream.
cargo run --quiet --manifest-path "$manifest" --features autodiff,cuda

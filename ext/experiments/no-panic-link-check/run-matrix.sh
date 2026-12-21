#!/usr/bin/env bash
# Reproduce the #3243 no-panic link matrix on the host's baseline CPU target.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT"

if [ -x "$HOME/.cargo/bin/cargo" ]; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi

# Link results must come from a fresh link, not a build-cache wrapper.
export RUSTC_WRAPPER=

# name profile opt-level lto
PROFILES=(
  "dev-o0-off dev 0 off"
  "dev-o0-thin dev 0 thin"
  "dev-o1-off dev 1 off"
  "dev-o1-thin dev 1 thin"
  "release-o0-off release 0 off"
  "release-o1-off release 1 off"
  "release-o3-off release 3 off"
  "release-o3-thin release 3 thin"
  "release-o3-fat release 3 fat"
)

FEATURES=(safe-product safe-count control-product)
CONTROL_ERROR='ERROR\[no-panic\]: detected panic in function `control_checked_product`'

for spec in "${PROFILES[@]}"; do
  read -r name profile opt lto <<<"$spec"
  if [ "$profile" = dev ]; then
    profile_flags=(CARGO_PROFILE_DEV_OPT_LEVEL="$opt" CARGO_PROFILE_DEV_LTO="$lto")
    profile_arg=()
  else
    profile_flags=(CARGO_PROFILE_RELEASE_OPT_LEVEL="$opt" CARGO_PROFILE_RELEASE_LTO="$lto")
    profile_arg=(--release)
  fi

  for feature in "${FEATURES[@]}"; do
    target_dir="$ROOT/target/matrix/$name/$feature"
    rm -rf "$target_dir"
    log="$target_dir/build.log"
    mkdir -p "$target_dir"
    start_ns=$(date +%s%N)
    set +e
    env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS \
      "${profile_flags[@]}" CARGO_TARGET_DIR="$target_dir" \
      cargo build --locked --no-default-features --features "$feature" \
      "${profile_arg[@]}" >"$log" 2>&1
    rc=$?
    set -e
    elapsed_ms=$(( ($(date +%s%N) - start_ns) / 1000000 ))

    if [ "$feature" = control-product ]; then
      if [ "$rc" -ne 0 ] && grep -qE "$CONTROL_ERROR" "$log"; then
        echo "$name feature=$feature profile=$profile opt=$opt lto=$lto link=fail expected_control_panic=yes elapsed_ms=$elapsed_ms"
      else
        echo "$name feature=$feature profile=$profile opt=$opt lto=$lto link=$([ "$rc" -eq 0 ] && echo ok || echo fail) expected_control_panic=NO elapsed_ms=$elapsed_ms"
        echo "CONTROL NOT DETECTED; see $log" >&2
        exit 1
      fi
      continue
    fi

    if [ "$rc" -ne 0 ]; then
      if grep -qE 'ERROR\[no-panic\]' "$log"; then
        echo "$name feature=$feature profile=$profile opt=$opt lto=$lto link=fail no_panic_detected=yes elapsed_ms=$elapsed_ms"
      else
        echo "$name feature=$feature profile=$profile opt=$opt lto=$lto link=fail other_error=yes elapsed_ms=$elapsed_ms"
        tail -n 20 "$log" >&2
        exit 1
      fi
      continue
    fi

    binary="$target_dir/$( [ "$profile" = dev ] && echo debug || echo release )/tenferro-no-panic-link-check"
    oracle=$(python3 "$ROOT/verify_arithmetic.py" "$binary" "$feature")
    echo "$name feature=$feature profile=$profile opt=$opt lto=$lto link=ok elapsed_ms=$elapsed_ms $oracle"
  done
done

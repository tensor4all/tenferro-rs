#!/usr/bin/env bash
#SBATCH --job-name=rocm-device-timing
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28000M
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --nice=30000
#
# Before/after timings of the ROCm path in one job, alternating (issue #3014).
#
# Both commits are cloned cleanly and built in this job; the timed command then runs
# before/after in ABBA order so drift between the two sides is visible. Nothing is
# submitted by this repository. The default timed command is the release-mode ROCm
# device test binaries (the current host-slice ROCm path); override it with
# ROCM_TIMING_COMMAND or --command when a dedicated ROCm benchmark exists.
#
# Usage (one job at a time):
#   sbatch --test-only scripts/ci/rocm_device_timing.sbatch --before <sha> --after <sha>
#   scripts/ci/rocm_device_timing.sbatch --dry-run --repo-dir . --before <sha> --after <sha>
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: rocm_device_timing.sbatch [options] --before <sha> --after <sha>

Options:
  --before SHA          Full 40-char commit for the before side.
  --after SHA           Full 40-char commit for the after side.
  --rounds N            Alternating rounds (default: 4; odd rounds before/after,
                        even rounds after/before).
  --command CMD         Timed shell command (default: release ROCm device tests).
  --dry-run             Validate arguments, commits (with --repo-dir), device and
                        libraries; print the plan without cloning, building or timing.
  --local-rehearsal     Run outside Slurm for a local rehearsal.
  --repo-dir PATH       Local repository to clone from (default: --repo-url).
  --repo-url URL        Repository URL to clone from.
  --work-root PATH      Root for clones, target directories and results.
  --output-dir PATH     Result directory (default: <work-root>/timings/<before>-<after>).
  -h, --help            Show this help.

Environment: ROCM_DEVICE_REPO_URL, ROCM_DEVICE_REPO_DIR, ROCM_DEVICE_WORK_ROOT,
ROCM_DEVICE_OUTPUT_DIR, ROCM_DEVICE_BUILD_JOBS, ROCM_TIMING_COMMAND.
EOF
}

DRY_RUN=0
LOCAL_REHEARSAL=0
BEFORE=""
AFTER=""
ROUNDS=4
TIMING_CMD="${ROCM_TIMING_COMMAND:-cargo test --release -p tenferro-linalg --features rocm --test rocm_contract --test rocm_fft -- --ignored --test-threads=1}"
REPO_URL="${ROCM_DEVICE_REPO_URL:-https://github.com/tensor4all/tenferro-rs.git}"
REPO_DIR="${ROCM_DEVICE_REPO_DIR:-}"
WORK_ROOT="${ROCM_DEVICE_WORK_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}/rocm-device}"
OUTPUT_DIR="${ROCM_DEVICE_OUTPUT_DIR:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --before) BEFORE="${2:?--before needs a commit}"; shift 2 ;;
        --after) AFTER="${2:?--after needs a commit}"; shift 2 ;;
        --rounds) ROUNDS="${2:?--rounds needs a number}"; shift 2 ;;
        --command) TIMING_CMD="${2:?--command needs a command}"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --local-rehearsal) LOCAL_REHEARSAL=1; shift ;;
        --repo-dir) REPO_DIR="${2:?--repo-dir needs a path}"; shift 2 ;;
        --repo-url) REPO_URL="${2:?--repo-url needs a URL}"; shift 2 ;;
        --work-root) WORK_ROOT="${2:?--work-root needs a path}"; shift 2 ;;
        --output-dir) OUTPUT_DIR="${2:?--output-dir needs a path}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument $1" >&2; usage >&2; exit 2 ;;
    esac
done

for sha in "$BEFORE" "$AFTER"; do
    if [[ ! "$sha" =~ ^[0-9a-f]{40}$ ]]; then
        echo "ERROR: give full lowercase 40-character commit SHAs (got '$sha')" >&2
        exit 2
    fi
done
if [[ "$BEFORE" == "$AFTER" ]]; then
    echo "ERROR: --before and --after are the same commit" >&2
    exit 2
fi
if [[ ! "$ROUNDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --rounds must be a positive integer" >&2
    exit 2
fi
if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="$WORK_ROOT/timings/$BEFORE-$AFTER"
fi
WORK_ROOT="$(realpath -m -- "$WORK_ROOT")"
OUTPUT_DIR="$(realpath -m -- "$OUTPUT_DIR")"
if [[ "$DRY_RUN" != 1 && "$LOCAL_REHEARSAL" != 1 && -z "${SLURM_JOB_ID:-}" ]]; then
    echo "ERROR: must run inside a Slurm job (submit with sbatch); use --dry-run or --local-rehearsal for a rehearsal" >&2
    exit 2
fi

export PATH="$HOME/.cargo/bin:$PATH"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
export CARGO_BUILD_JOBS="${ROCM_DEVICE_BUILD_JOBS:-8}"

detect_gfx_target() {
    if ! command -v rocminfo >/dev/null 2>&1; then
        echo "rocm-device-timing: rocminfo not found; cannot identify the AMD device" >&2
        return 1
    fi
    local targets target machine
    targets="$(rocminfo 2>/dev/null | sed -n 's/^[[:space:]]*Name:[[:space:]]*\(gfx[[:alnum:]]*\).*/\1/p' | sort -u)"
    if [[ -z "$targets" || "$(printf '%s\n' "$targets" | wc -l)" -ne 1 ]]; then
        echo "rocm-device-timing: rocminfo must list exactly one gfx target (got: ${targets:-none})" >&2
        return 1
    fi
    target="$targets"
    case "$target" in
        gfx1150) machine="evo" ;;
        gfx1151) machine="EVO-X2" ;;
        *)
            echo "rocm-device-timing: unsupported gfx target '$target' (accepted: gfx1150 evo, gfx1151 EVO-X2)" >&2
            return 1
            ;;
    esac
    GFX_TARGET="$target"
    GFX_MACHINE="$machine"
    echo "rocm-device-timing: gfx_target=$GFX_TARGET machine=$GFX_MACHINE"
}

find_library() {
    local name="$1" path=""
    if command -v ldconfig >/dev/null 2>&1; then
        path="$(ldconfig -p 2>/dev/null | awk -v n="$name" '$1 == n || index($1, n ".") == 1 {print $NF; exit}' || true)"
    fi
    if [[ -z "$path" ]]; then
        path="$(find "${ROCM_PATH:-/opt/rocm}" /opt/rocm-* /opt/hiptensor-* -maxdepth 4 -name "$name" 2>/dev/null | head -n 1 || true)"
    fi
    if [[ -n "$path" && -e "$path" ]]; then
        printf '%s\n' "$path"
        return 0
    fi
    return 1
}

preflight() {
    detect_gfx_target
    local lib path missing=0
    local required=(libamdhip64.so librocblas.so librocfft.so librocsolver.so libhiptensor.so)
    for lib in "${required[@]}"; do
        if path="$(find_library "$lib")"; then
            echo "rocm-device-timing: library $lib: $path"
        else
            echo "rocm-device-timing: missing required ROCm library: $lib" >&2
            missing=1
        fi
    done
    if [[ "$missing" -ne 0 ]]; then
        echo "rocm-device-timing: stopping before building because required ROCm libraries are missing" >&2
        return 1
    fi
    local tool
    for tool in git cargo python3; do
        if ! command -v "$tool" >/dev/null 2>&1; then
            echo "rocm-device-timing: required tool not found: $tool" >&2
            return 1
        fi
    done
}

commit_allowed_reason() {
    local repo="$1" commit="$2" ref
    if ! git -C "$repo" cat-file -e "${commit}^{commit}" 2>/dev/null; then
        echo "rocm-device-timing: commit $commit is not present in the fetched repository refs" >&2
        return 1
    fi
    for ref in refs/remotes/origin/main refs/heads/main; do
        if git -C "$repo" rev-parse --verify -q "$ref^{commit}" >/dev/null 2>&1 &&
            git -C "$repo" merge-base --is-ancestor "$commit" "$ref" 2>/dev/null; then
            printf 'main\n'
            return 0
        fi
    done
    for ref in refs/remotes/origin/redesign/one-route refs/heads/redesign/one-route; do
        if git -C "$repo" rev-parse --verify -q "$ref^{commit}" >/dev/null 2>&1 &&
            git -C "$repo" merge-base --is-ancestor "$commit" "$ref" 2>/dev/null; then
            printf 'redesign/one-route\n'
            return 0
        fi
    done
    if git -C "$repo" for-each-ref --points-at "$commit" --format='%(refname)' refs/tags |
        grep -Eq '^refs/tags/v[0-9]'; then
        printf 'release-tag\n'
        return 0
    fi
    echo "rocm-device-timing: refusing $commit: not reachable from origin/main, origin/redesign/one-route, or a release tag" >&2
    return 1
}

clone_and_checkout() {
    local source="$1" commit="$2" clone_dir="$3" reason
    if [[ -e "$clone_dir" ]]; then
        case "$clone_dir" in
            "$WORK_ROOT"/clones/*) rm -rf "$clone_dir" ;;
            *) echo "ERROR: refusing to remove clone path outside $WORK_ROOT/clones: $clone_dir" >&2; return 1 ;;
        esac
    fi
    mkdir -p "$WORK_ROOT/clones"
    git clone --no-checkout --quiet "$source" "$clone_dir"
    git -C "$clone_dir" fetch --quiet origin '+refs/heads/*:refs/remotes/origin/*' '+refs/tags/*:refs/tags/*'
    reason="$(commit_allowed_reason "$clone_dir" "$commit")" || return 1
    echo "rocm-device-timing: commit $commit allowed by $reason"
    git -C "$clone_dir" checkout --quiet --detach "$commit"
    if [[ "$(git -C "$clone_dir" rev-parse HEAD)" != "$commit" || -n "$(git -C "$clone_dir" status --porcelain)" ]]; then
        echo "ERROR: fresh clone $clone_dir is not clean at $commit" >&2
        return 1
    fi
}

build_side() {
    local side="$1" sha="$2" source="$3" clone_dir target_dir
    clone_dir="$WORK_ROOT/clones/$sha"
    target_dir="$WORK_ROOT/target/$sha"
    clone_and_checkout "$source" "$sha" "$clone_dir"
    echo "rocm-device-timing: build $side $sha start=$(date -u -Is)"
    (
        cd "$clone_dir"
        export CARGO_TARGET_DIR="$target_dir"
        python3 scripts/ci/check_build_env.py --workflow rocm_device_timing.sbatch --job rocm-device-timing
        cargo test --release -p tenferro-linalg --features rocm --test rocm_contract --test rocm_fft --no-run
    )
    echo "rocm-device-timing: build $side $sha done=$(date -u -Is)"
}

run_timings() {
    local source="${REPO_DIR:-$REPO_URL}" round side sha clone_dir target_dir out start end elapsed rc
    local order=()
    mkdir -p "$OUTPUT_DIR"
    preflight
    build_side before "$BEFORE" "$source"
    build_side after "$AFTER" "$source"
    printf 'round\tside\tcommit\telapsed_s\trc\n' >"$OUTPUT_DIR/timings.tsv"
    {
        echo "before=$BEFORE"
        echo "after=$AFTER"
        echo "rounds=$ROUNDS"
        echo "gfx_target=$GFX_TARGET"
        echo "machine=$GFX_MACHINE"
        echo "host=$(hostname)"
        echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
        echo "boost=$(cat /sys/devices/system/cpu/cpu0/cpufreq/boost 2>/dev/null || echo unknown)"
        echo "command=$TIMING_CMD"
        echo "start=$(date -u -Is)"
    } >"$OUTPUT_DIR/meta.txt"
    for ((round = 1; round <= ROUNDS; round++)); do
        if (( round % 2 == 1 )); then
            order=(before after)
        else
            order=(after before)
        fi
        for side in "${order[@]}"; do
            if [[ "$side" == before ]]; then sha="$BEFORE"; else sha="$AFTER"; fi
            clone_dir="$WORK_ROOT/clones/$sha"
            target_dir="$WORK_ROOT/target/$sha"
            out="$OUTPUT_DIR/round-${round}-${side}.log"
            start="$(date +%s.%N)"
            set +e
            (
                cd "$clone_dir"
                export CARGO_TARGET_DIR="$target_dir"
                export ROCM_DEVICE_CLEAN_CLONE=1
                export TENFERRO_REQUIRE_ROCM=1
                bash -c "$TIMING_CMD"
            ) >"$out" 2>&1
            rc=$?
            set -e
            end="$(date +%s.%N)"
            elapsed="$(awk -v s="$start" -v e="$end" 'BEGIN {printf "%.3f", e - s}')"
            printf '%s\t%s\t%s\t%s\t%s\n' "$round" "$side" "$sha" "$elapsed" "$rc" | tee -a "$OUTPUT_DIR/timings.tsv"
            if [[ "$rc" -ne 0 ]]; then
                echo "rocm-device-timing: round $round $side failed with $rc (log: $out)" >&2
                return "$rc"
            fi
        done
    done
    echo "end=$(date -u -Is)" >>"$OUTPUT_DIR/meta.txt"
    echo "rocm-device-timing: results in $OUTPUT_DIR/timings.tsv"
}

run_dry() {
    preflight
    local reason
    if [[ -n "$REPO_DIR" ]]; then
        reason="$(commit_allowed_reason "$REPO_DIR" "$BEFORE")" || return 1
        echo "rocm-device-timing: dry-run before $BEFORE allowed by $reason"
        reason="$(commit_allowed_reason "$REPO_DIR" "$AFTER")" || return 1
        echo "rocm-device-timing: dry-run after $AFTER allowed by $reason"
    else
        echo "rocm-device-timing: dry-run eligibility will be checked in the clean clones at run time"
    fi
    echo "dry-run ok: before=$BEFORE after=$AFTER rounds=$ROUNDS gfx_target=$GFX_TARGET machine=$GFX_MACHINE command=$TIMING_CMD work_root=$WORK_ROOT output_dir=$OUTPUT_DIR"
}

if [[ "$DRY_RUN" == 1 ]]; then
    run_dry
else
    run_timings
fi

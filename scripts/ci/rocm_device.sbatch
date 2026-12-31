#!/usr/bin/env bash
#SBATCH --job-name=rocm-device
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28000M
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --nice=30000
#
# Run the ROCm device tests on one AMD machine at one commit (issue #3014).
#
# The job makes a clean clone at the given full commit hash, checks that the commit is
# on main, a release tag, or redesign/one-route (never a fork PR head), checks the
# ROCm device and libraries, runs `scripts/ci/run_profile.py rocm-device`, and keeps
# the log and `record.json` in `<work-root>/results/<sha>/`.
#
# Usage (from a tenferro-rs checkout; one job at a time):
#   sbatch --test-only scripts/ci/rocm_device.sbatch <full-commit-sha>
#   sbatch scripts/ci/rocm_device.sbatch <full-commit-sha>
#   scripts/ci/rocm_device.sbatch --dry-run --repo-dir . <full-commit-sha>
#
# gfx1150 (evo) and gfx1151 (EVO-X2) are accepted. A missing required ROCm library
# stops the job before the tests; nothing is skipped silently.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: rocm_device.sbatch [options] <full-40-char-commit-sha>

Options:
  --dry-run             Validate arguments, commit eligibility (with --repo-dir), device
                        and libraries; print the plan without cloning or running tests.
  --local-rehearsal     Run outside Slurm for a local rehearsal (recorded as rehearsal).
  --repo-dir PATH       Local repository to clone from (default: --repo-url).
  --repo-url URL        Repository URL to clone from.
  --work-root PATH      Root for clones, target directories and results.
  --output-dir PATH     Result directory (default: <work-root>/results/<sha>).
  -h, --help            Show this help.

Environment:
  ROCM_DEVICE_REPO_URL, ROCM_DEVICE_REPO_DIR, ROCM_DEVICE_WORK_ROOT,
  ROCM_DEVICE_OUTPUT_DIR, ROCM_DEVICE_TARGET_DIR, ROCM_DEVICE_BUILD_JOBS.
EOF
}

DRY_RUN=0
LOCAL_REHEARSAL=0
COMMIT=""
REPO_URL="${ROCM_DEVICE_REPO_URL:-https://github.com/tensor4all/tenferro-rs.git}"
REPO_DIR="${ROCM_DEVICE_REPO_DIR:-}"
WORK_ROOT="${ROCM_DEVICE_WORK_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}/rocm-device}"
OUTPUT_DIR="${ROCM_DEVICE_OUTPUT_DIR:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --local-rehearsal) LOCAL_REHEARSAL=1; shift ;;
        --repo-dir) REPO_DIR="${2:?--repo-dir needs a path}"; shift 2 ;;
        --repo-url) REPO_URL="${2:?--repo-url needs a URL}"; shift 2 ;;
        --work-root) WORK_ROOT="${2:?--work-root needs a path}"; shift 2 ;;
        --output-dir) OUTPUT_DIR="${2:?--output-dir needs a path}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "ERROR: unknown option $1" >&2; usage >&2; exit 2 ;;
        *)
            if [[ -n "$COMMIT" ]]; then
                echo "ERROR: unexpected argument $1" >&2
                usage >&2
                exit 2
            fi
            COMMIT="$1"
            shift
            ;;
    esac
done

if [[ ! "$COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
    echo "ERROR: give one full lowercase 40-character commit SHA (got '$COMMIT')" >&2
    exit 2
fi

if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="$WORK_ROOT/results/$COMMIT"
fi
WORK_ROOT="$(realpath -m -- "$WORK_ROOT")"
OUTPUT_DIR="$(realpath -m -- "$OUTPUT_DIR")"

if [[ "$DRY_RUN" != 1 && "$LOCAL_REHEARSAL" != 1 ]]; then
    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
        echo "ERROR: must run inside a Slurm job (submit with sbatch); use --dry-run or --local-rehearsal for a rehearsal" >&2
        exit 2
    fi
fi

export PATH="$HOME/.cargo/bin:$PATH"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
export CARGO_BUILD_JOBS="${ROCM_DEVICE_BUILD_JOBS:-8}"
export CARGO_TARGET_DIR="${ROCM_DEVICE_TARGET_DIR:-$WORK_ROOT/target/$COMMIT}"

detect_gfx_target() {
    if ! command -v rocminfo >/dev/null 2>&1; then
        echo "rocm-device: rocminfo not found; cannot identify the AMD device" >&2
        return 1
    fi
    local targets target machine
    targets="$(rocminfo 2>/dev/null | sed -n 's/^[[:space:]]*Name:[[:space:]]*\(gfx[[:alnum:]]*\).*/\1/p' | sort -u)"
    if [[ -z "$targets" ]]; then
        echo "rocm-device: rocminfo lists no gfx target" >&2
        return 1
    fi
    if [[ "$(printf '%s\n' "$targets" | wc -l)" -ne 1 ]]; then
        echo "rocm-device: rocminfo lists multiple gfx targets: $(printf '%s ' $targets)" >&2
        return 1
    fi
    target="$targets"
    case "$target" in
        gfx1150) machine="evo" ;;
        gfx1151) machine="EVO-X2" ;;
        *)
            echo "rocm-device: unsupported gfx target '$target' (accepted: gfx1150 evo, gfx1151 EVO-X2)" >&2
            return 1
            ;;
    esac
    GFX_TARGET="$target"
    GFX_MACHINE="$machine"
    echo "rocm-device: gfx_target=$GFX_TARGET machine=$GFX_MACHINE"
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
    # HIP, rocBLAS, rocFFT and rocSOLVER serve the current device tests. hipTensor is
    # checked too: #3014 requires the job to stop when it is missing rather than skip
    # tests silently, even though the current rocBLAS route does not load it.
    local required=(libamdhip64.so librocblas.so librocfft.so librocsolver.so libhiptensor.so)
    for lib in "${required[@]}"; do
        if path="$(find_library "$lib")"; then
            echo "rocm-device: library $lib: $path"
        else
            echo "rocm-device: missing required ROCm library: $lib" >&2
            missing=1
        fi
    done
    if [[ "$missing" -ne 0 ]]; then
        echo "rocm-device: stopping before tests because required ROCm libraries are missing (tests are not skipped)" >&2
        return 1
    fi
    local tool
    for tool in git cargo python3; do
        if ! command -v "$tool" >/dev/null 2>&1; then
            echo "rocm-device: required tool not found: $tool" >&2
            return 1
        fi
    done
    if ! cargo nextest --version >/dev/null 2>&1; then
        echo "rocm-device: cargo-nextest is not installed" >&2
        return 1
    fi
}

commit_allowed_reason() {
    local repo="$1" commit="$2" ref
    if ! git -C "$repo" cat-file -e "${commit}^{commit}" 2>/dev/null; then
        echo "rocm-device: commit $commit is not present in the fetched repository refs" >&2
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
    echo "rocm-device: refusing $commit: not reachable from origin/main, origin/redesign/one-route, or a release tag (fork PR heads are not eligible)" >&2
    return 1
}

clone_and_checkout() {
    local source="$1" clone_dir="$2" reason
    if [[ -e "$clone_dir" ]]; then
        case "$clone_dir" in
            "$WORK_ROOT"/clones/*) rm -rf "$clone_dir" ;;
            *) echo "ERROR: refusing to remove clone path outside $WORK_ROOT/clones: $clone_dir" >&2; return 1 ;;
        esac
    fi
    mkdir -p "$WORK_ROOT/clones"
    git clone --no-checkout --quiet "$source" "$clone_dir"
    git -C "$clone_dir" fetch --quiet origin '+refs/heads/*:refs/remotes/origin/*' '+refs/tags/*:refs/tags/*'
    reason="$(commit_allowed_reason "$clone_dir" "$COMMIT")" || return 1
    echo "rocm-device: commit $COMMIT allowed by $reason"
    git -C "$clone_dir" checkout --quiet --detach "$COMMIT"
    if [[ "$(git -C "$clone_dir" rev-parse HEAD)" != "$COMMIT" ]]; then
        echo "ERROR: checkout of $clone_dir is not at $COMMIT" >&2
        return 1
    fi
    if [[ -n "$(git -C "$clone_dir" status --porcelain)" ]]; then
        echo "ERROR: fresh clone $clone_dir is not clean" >&2
        return 1
    fi
    echo "rocm-device: clean clone at $COMMIT in $clone_dir"
}

run_body() {
    preflight
    local source="${REPO_DIR:-$REPO_URL}"
    CLONE_DIR="$WORK_ROOT/clones/$COMMIT"
    clone_and_checkout "$source" "$CLONE_DIR"
    export ROCM_DEVICE_CLEAN_CLONE=1
    export ROCM_DEVICE_REHEARSAL="$LOCAL_REHEARSAL"
    cd "$CLONE_DIR"
    python3 scripts/ci/check_build_env.py --workflow rocm_device.sbatch --job rocm-device
    python3 scripts/ci/run_profile.py rocm-device
    if [[ ! -f "$CLONE_DIR/target/rocm-device/record.json" ]]; then
        echo "ERROR: run_profile.py did not write target/rocm-device/record.json" >&2
        return 1
    fi
}

run_actual() {
    mkdir -p "$OUTPUT_DIR"
    rm -f "$OUTPUT_DIR/record.json"
    (
        set -e
        on_exit() {
            local rc=$?
            set +e
            if [[ -n "${CLONE_DIR:-}" && -f "$CLONE_DIR/target/rocm-device/record.json" ]]; then
                cp "$CLONE_DIR/target/rocm-device/record.json" "$OUTPUT_DIR/record.json"
            fi
            echo "rocm-device: result_dir=$OUTPUT_DIR exit=$rc"
            exit "$rc"
        }
        trap on_exit EXIT
        run_body
    ) 2>&1 | tee "$OUTPUT_DIR/run.log"
    return "${PIPESTATUS[0]}"
}

run_dry() {
    preflight
    local source="${REPO_DIR:-$REPO_URL}" reason=""
    if [[ -n "$REPO_DIR" ]]; then
        reason="$(commit_allowed_reason "$REPO_DIR" "$COMMIT")" || return 1
        echo "rocm-device: dry-run commit $COMMIT allowed by $reason"
    else
        echo "rocm-device: dry-run eligibility will be checked in the clean clone at run time"
    fi
    echo "dry-run ok: commit=$COMMIT gfx_target=$GFX_TARGET machine=$GFX_MACHINE source=$source work_root=$WORK_ROOT output_dir=$OUTPUT_DIR"
}

if [[ "$DRY_RUN" == 1 ]]; then
    run_dry
else
    run_actual
fi

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$SCRIPT_DIR/lib/python.sh"

BASE_REF="origin/main"
FETCH=1
DOC_SNIPPETS="auto"
COVERAGE_REVIEWED=0
FOCUSED_TESTS=()
CI_PROFILES=()
focused_test_count=0
ci_profile_count=0
CI_PROFILE_DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: bash scripts/check-pr-fast.sh [options]

Runs the lightweight local checks that are useful before opening or updating a
PR. Full workspace tests, rustdoc, and coverage gates are left to CI.

Options:
  --base REF                 Base ref for branch freshness and diff checks (default: origin/main)
  --no-fetch                 Do not fetch origin before checking BASE_REF
  --coverage-reviewed        Confirm changed code was manually/agent reviewed for test coverage
  --test COMMAND             Run one focused verification command; repeatable
  --ci-profile NAME          Run one shared CI profile; repeatable
  --ci-profile-dry-run       Print selected CI profile commands without running them
  --doc-snippets             Always run docs snippet sync checks
  --skip-doc-snippets        Never run docs snippet sync checks
  --help                     Show this help text

Example:
  bash scripts/check-pr-fast.sh \
    --coverage-reviewed \
    --test 'cargo test -p tenferro eager_matmul_gradients_match_finite_difference'
EOF
}

log() {
  printf '%s\n' "$*"
}

run() {
  log "+ $*"
  "$@"
}

die() {
  log "$*" >&2
  exit 1
}

has_ci_profile() {
  local wanted="$1"
  local profile
  for profile in ${CI_PROFILES[@]+"${CI_PROFILES[@]}"}; do
    if [[ "$profile" == "$wanted" ]]; then
      return 0
    fi
  done
  return 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base)
      [[ $# -ge 2 ]] || die "--base requires a ref"
      BASE_REF="$2"
      shift 2
      ;;
    --no-fetch)
      FETCH=0
      shift
      ;;
    --coverage-reviewed)
      COVERAGE_REVIEWED=1
      shift
      ;;
    --test)
      [[ $# -ge 2 ]] || die "--test requires a command"
      FOCUSED_TESTS+=("$2")
      focused_test_count=$((focused_test_count + 1))
      shift 2
      ;;
    --ci-profile)
      [[ $# -ge 2 ]] || die "--ci-profile requires a name"
      CI_PROFILES+=("$2")
      ci_profile_count=$((ci_profile_count + 1))
      shift 2
      ;;
    --ci-profile-dry-run)
      CI_PROFILE_DRY_RUN=1
      shift
      ;;
    --doc-snippets)
      DOC_SNIPPETS="always"
      shift
      ;;
    --skip-doc-snippets)
      DOC_SNIPPETS="never"
      shift
      ;;
    --help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

# Build-time ISA rule (AGENTS.md): the one shared guard, run here for every local
# verification and by every CI lane; no RUSTFLAGS-family override is a no-op PASS.
run run_python scripts/ci/check_build_env.py --workflow check-pr-fast.sh --job local-gate

if [[ "$FETCH" -eq 1 && "$BASE_REF" == origin/* ]]; then
  run git fetch origin
fi

git rev-parse --verify "${BASE_REF}^{commit}" >/dev/null ||
  die "base ref does not resolve to a commit: ${BASE_REF}"

branch="$(git branch --show-current)"
if [[ -z "$branch" ]]; then
  die "not on a named branch"
fi

if ! git merge-base --is-ancestor "$BASE_REF" HEAD; then
  die "HEAD is not based on ${BASE_REF}; rebase/merge latest ${BASE_REF} before PR checks"
fi

base_short="$(git rev-parse --short "$BASE_REF")"
head_short="$(git rev-parse --short HEAD)"
log "branch: ${branch}"
log "base:   ${BASE_REF} (${base_short})"
log "head:   ${head_short}"

changed_files=()
changed_file_count=0
while IFS= read -r path; do
  changed_files+=("$path")
  changed_file_count=$((changed_file_count + 1))
done < <(
  {
    git diff --name-only "${BASE_REF}...HEAD"
    git diff --cached --name-only
    git diff --name-only
    git ls-files --others --exclude-standard
  } | awk 'NF' | sort -u
)

untracked_files=()
untracked_file_count=0
while IFS= read -r path; do
  untracked_files+=("$path")
  untracked_file_count=$((untracked_file_count + 1))
done < <(git ls-files --others --exclude-standard | awk 'NF' | sort -u)

if [[ "$changed_file_count" -eq 0 ]]; then
  log "changed files: none"
else
  log "changed files:"
  printf '  %s\n' "${changed_files[@]}"
fi

policy_args=(scripts/ci/change_policy.py)
if [[ "$changed_file_count" -gt 0 ]]; then
  for path in "${changed_files[@]}"; do
    policy_args+=(--path "$path")
  done
fi
policy_json="$(run_python "${policy_args[@]}")"
policy_fields=()
while IFS= read -r field; do
  policy_fields+=("$field")
done < <(
  run_python -c \
    'import json, sys; data = json.load(sys.stdin); print(data["classification"]); print(data["reason"])' \
    <<<"${policy_json}"
)
change_class="${policy_fields[0]}"
change_reason="${policy_fields[1]}"
log "classification: ${change_class}"
log "classification reason: ${change_reason}"

run git diff --check "${BASE_REF}...HEAD"
run git diff --cached --check
run git diff --check
if [[ "$untracked_file_count" -gt 0 ]]; then
  untracked_whitespace_errors=0
  for path in "${untracked_files[@]}"; do
    whitespace_output="$(git diff --no-index --check -- /dev/null "$path" 2>&1 || true)"
    if [[ -n "$whitespace_output" ]]; then
      printf '%s\n' "$whitespace_output" >&2
      untracked_whitespace_errors=1
    fi
  done
  if [[ "$untracked_whitespace_errors" -ne 0 ]]; then
    die "untracked files contain whitespace errors"
  fi
fi
if [[ "${change_class}" == "code" ]]; then
  run run_python scripts/ci/run_profile.py fmt
else
  log "cargo fmt: skipped for ${change_class} changes"
fi

run_doc_snippets=0
case "$DOC_SNIPPETS" in
  always)
    run_doc_snippets=1
    ;;
  never)
    run_doc_snippets=0
    ;;
  auto)
    if [[ "$changed_file_count" -gt 0 ]]; then
      for path in "${changed_files[@]}"; do
        if [[ "$path" == docs/* || "$path" == README.md || "$path" == *.md || "$path" == *.qmd ]]; then
          run_doc_snippets=1
          break
        fi
      done
    fi
    ;;
esac

if [[ "$run_doc_snippets" -eq 1 ]]; then
  run run_python scripts/check-doc-snippets.py --root-dir . --check
else
  log "docs snippets: skipped"
fi

# The public API surface is generated, never committed (#2663): CI's
# `api-surface` job compiles it with `scripts/api-snapshot.sh` and runs
# `scripts/check-api-registry-conformance.py` on it (#2602); locally the same
# script does both when the pinned nightly and `cargo-public-api` are
# installed. This gate keeps the checker's logic tested (its self-test) on
# every code change, and the self-test is also part of the ci-config profile so
# a CI-only change to the checker runs its only guard (#2685).
if [[ "${change_class}" == "code" ]]; then
  run run_python scripts/test-check-api-registry-conformance.py
else
  log "api registry conformance: skipped (${change_class} change)"
fi

# Execution engine entry mechanisms are audited on every code change: the
# inherited baseline is frozen in scripts/engine-entry-allowlist.json and any new
# engine surface or raw scope (including a renamed trait import) fails the check.
if [[ "${change_class}" == "code" ]]; then
  run run_python scripts/audit-engine-entry.py --check
else
  log "engine entry audit: skipped for ${change_class} changes"
fi

# Ratchets against twin APIs (#2943): a new duplicated implementation path, a
# DType scalar table outside tenferro-tensor, or a new `#[doc(hidden)] pub` item
# fails unless it is reviewed into the allowlist/baseline.
if [[ "${change_class}" == "code" ]]; then
  run run_python scripts/ci/check-twin-paths.py --check --limit 10
  run run_python scripts/ci/check_hidden_pub.py --check
else
  log "twin-API ratchets: skipped for ${change_class} changes"
fi

# The manifests use compatible ranges rather than exact pins (R-git-workflow-58),
# so one assert that no identity-critical crate resolves twice is what keeps a
# range from splitting a type identity.
if [[ "${change_class}" != "docs-only" ]]; then
  run scripts/check-single-versions.sh
else
  log "single-version check: skipped for docs-only changes"
fi

if [[ "${change_class}" != "docs-only" && "$focused_test_count" -eq 0 && "$ci_profile_count" -eq 0 ]]; then
  die "focused verification command required for ${change_class} changes; pass --test COMMAND or --ci-profile NAME"
fi

if [[ "${change_class}" == "code" ]]; then
  if has_ci_profile clippy || has_ci_profile full; then
    log "ci clippy: covered by selected profile"
  elif [[ "$CI_PROFILE_DRY_RUN" -eq 1 ]]; then
    run_python scripts/ci/run_profile.py --dry-run clippy
  else
    run_python scripts/ci/run_profile.py clippy
  fi
fi

if [[ "$focused_test_count" -gt 0 ]]; then
  for command in "${FOCUSED_TESTS[@]}"; do
    log "+ ${command}"
    bash -lc "$command"
  done
fi

if [[ "$ci_profile_count" -gt 0 ]]; then
  profile_args=("${CI_PROFILES[@]}")
  if [[ "$CI_PROFILE_DRY_RUN" -eq 1 ]]; then
    profile_args=(--dry-run "${profile_args[@]}")
  fi
  run_python scripts/ci/run_profile.py "${profile_args[@]}"
elif [[ "$CI_PROFILE_DRY_RUN" -eq 1 ]]; then
  die "--ci-profile-dry-run requires at least one --ci-profile"
fi

if [[ "${change_class}" == "code" && "$COVERAGE_REVIEWED" -ne 1 ]]; then
  cat >&2 <<'EOF'
coverage review not confirmed

Before using this as a PR-ready local check, review changed code for:
- new branches and error paths
- dtype, rank, shape, zero-size, and device cases
- AD/JVP/VJP paths when touched
- focused tests or an explicit reason to leave the remaining coverage to CI

Rerun with --coverage-reviewed after that review.
EOF
  exit 1
fi

log "fast PR checks passed"

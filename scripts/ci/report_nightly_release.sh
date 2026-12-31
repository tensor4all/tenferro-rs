#!/usr/bin/env bash
# Report and clear the nightly release-optimized test failure issue.
#
# Inputs (environment):
#   RUN_URL      URL of the workflow run
#   HEAD_SHA     commit the run used
#   TEST_RESULT  result of the test job: success, failure, cancelled or skipped
set -euo pipefail

ISSUE_TITLE="Nightly release tests are failing"
ISSUE_LABEL="nightly-release-failure"
ISSUE_SEARCH="Nightly release tests are failing in:title"
TITLE_FILTER='[.[] | select(.title == $title)][0].number // empty'
# One page of `gh issue list` results. Hitting it means the search cannot be
# trusted to contain a tracker, so the script refuses to act instead of
# creating a duplicate.
PAGE_LIMIT=1000

TRACKER_NUMBER=""
TRACKER_LABELLED=0
AMBIGUOUS=""

log() { printf '%s\n' "$*"; }

die_ambiguous() {
  printf 'ambiguous nightly failure trackers: %s; refusing to %s\n' "${AMBIGUOUS}" "$1" >&2
  exit 1
}

failed_jobs() {
  if [ -z "${GITHUB_RUN_ID:-}" ]; then
    printf '%s\n' '- (run id unavailable)'
    return 0
  fi
  gh run view "${GITHUB_RUN_ID}" --json jobs \
    --jq '.jobs[] | select(.conclusion == "failure") | "- \(.name)"' \
    || printf '%s\n' '- (failed job list unavailable)'
}

failure_body() {
  printf 'The scheduled `nightly-release` run failed.\n\n'
  printf -- '- Run: %s\n' "${RUN_URL}"
  printf -- '- Commit: `%s`\n' "${HEAD_SHA}"
  printf -- '- Test job: %s\n' "${TEST_RESULT:-unknown}"
  printf -- '- Failed jobs:\n'
  failed_jobs | sed 's/^/  /'
}

recovery_body() {
  printf 'Nightly release tests recovered.\n\n'
  printf -- '- Run: %s\n' "${RUN_URL}"
  printf -- '- Commit: `%s`\n\n' "${HEAD_SHA}"
  printf 'The nightly release-optimized run passed, so this issue is closed.\n'
}

# `gh issue list --label` fails when the label does not exist yet (the first
# failure ever). That one error means "absent", and the title search covers it.
# Anything else (auth, HTTP, rate limit) must not look like "no tracker".
list_labelled() {
  local err
  err="$(mktemp)"
  if ! gh issue list --state open --label "${ISSUE_LABEL}" --limit "${PAGE_LIMIT}" \
    --json number,title 2>"${err}"; then
    if grep -qiE 'not found|unknown label' "${err}"; then
      rm -f "${err}"
      printf '[]\n'
      return 0
    fi
    printf 'labelled issue lookup failed: %s\n' "$(cat "${err}")" >&2
    rm -f "${err}"
    return 1
  fi
  rm -f "${err}"
}

count_of() { printf '%s' "${1:-[]}" | jq -r 'length' 2>/dev/null || echo 0; }

# Sets TRACKER_NUMBER (empty when there is none), TRACKER_LABELLED and AMBIGUOUS.
# "Trackers exist but none is identifiable" is ambiguous, never "no tracker":
# the caller must not create a third issue in that state.
resolve_tracker() {
  local labelled exact count
  TRACKER_NUMBER=""
  TRACKER_LABELLED=0
  AMBIGUOUS=""
  labelled="$(list_labelled)"
  exact="$(printf '%s' "${labelled}" | jq -r --arg title "${ISSUE_TITLE}" "${TITLE_FILTER}" 2>/dev/null || true)"
  if [ -n "${exact}" ]; then
    TRACKER_NUMBER="${exact}"
    TRACKER_LABELLED=1
    return 0
  fi
  count="$(count_of "${labelled}")"
  if [ "${count}" -eq 1 ]; then
    # One labelled issue is the tracker even when its title was edited.
    TRACKER_NUMBER="$(printf '%s' "${labelled}" | jq -r '.[0].number')"
    TRACKER_LABELLED=1
    return 0
  fi
  if [ "${count}" -gt 1 ]; then
    AMBIGUOUS="$(printf '%s' "${labelled}" | jq -r '.[].number' | sed 's/^/#/' | paste -sd' ' -)"
    return 0
  fi
  labelled="$(gh issue list --state open --search "${ISSUE_SEARCH}" --limit "${PAGE_LIMIT}" \
    --json number,title)"
  exact="$(printf '%s' "${labelled}" | jq -r --arg title "${ISSUE_TITLE}" "${TITLE_FILTER}" 2>/dev/null || true)"
  if [ -n "${exact}" ]; then
    TRACKER_NUMBER="${exact}"
    return 0
  fi
  if [ "$(count_of "${labelled}")" -ge "${PAGE_LIMIT}" ]; then
    AMBIGUOUS="the title search returned a full page of ${PAGE_LIMIT} issues without an exact match"
  fi
}

ensure_label() {
  gh label create "${ISSUE_LABEL}" --force \
    --description "Nightly release-optimized CPU tests are failing" --color B60205 >/dev/null
}

report() {
  resolve_tracker
  [ -n "${AMBIGUOUS}" ] && die_ambiguous "file a failure"
  if [ -z "${TRACKER_NUMBER}" ]; then
    ensure_label
    gh issue create --title "${ISSUE_TITLE}" --label "${ISSUE_LABEL}" \
      --body "$(failure_body)"
    return 0
  fi
  local body
  body="$(failure_body)"
  gh issue comment "${TRACKER_NUMBER}" --body "${body}"
  if [ "${TRACKER_LABELLED}" -eq 0 ]; then
    # A tracker filed before the label existed adopts it, once.
    ensure_label
    gh issue edit "${TRACKER_NUMBER}" --add-label "${ISSUE_LABEL}" >/dev/null
  fi
}

recover() {
  resolve_tracker
  [ -n "${AMBIGUOUS}" ] && die_ambiguous "close a failure"
  if [ -z "${TRACKER_NUMBER}" ]; then
    log "no open failure issue to close"
    return 0
  fi
  gh issue comment "${TRACKER_NUMBER}" --body "$(recovery_body)"
  gh issue close "${TRACKER_NUMBER}"
  log "closed #${TRACKER_NUMBER} after a successful run"
}

case "${TEST_RESULT:-}" in
  success) recover ;;
  failure) report ;;
  *) log "nothing to report: test job result=${TEST_RESULT:-none}" ;;
esac

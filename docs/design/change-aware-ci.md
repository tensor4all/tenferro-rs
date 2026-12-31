# Change-aware CI and trusted RunPod recovery

This document defines how tenferro selects validation work without weakening
required checks, and how paid RunPod validation stays behind a trusted control
plane. The executable sources of truth are `scripts/ci/` and the workflows
under `.github/workflows/`.

## Change policy

Pull requests have one primary class and independent lane flags:

- **code** includes Rust, manifests, build configuration, unknown paths, and
  empty diffs. It uses the full CPU, extension, docs, CI-configuration, and GPU
  policy.
- **docs-only** contains only rendered documentation or repository prose. It
  runs documentation validation and skips compiled-code lanes.
- **CI-only** contains only known workflow and CI-helper paths. It runs helper
  tests and actionlint. A CI-only diff requires the GPU gate only when it can
  change what the pod executes or whether it can execute: the archive and its
  payload, the test partitions, the pod request/provision/staging path, and the
  cache the pod consumes (`_GPU_DEVICE_CONTROL_FILES`). The paid lane's
  host-side half - the required-gate contract in `.github/workflows/CI_gpu.yml`,
  the gate-reuse lookup, the price table and cost report, and the orphaned-pod
  reaper - is in `_GPU_HOSTED_ONLY_FILES` and does not, because running the
  device suite can never observe any of it; its own helper tests are what can.
  A CI-only diff touching only those skips every paid step, and the gate
  publishes a successful "not required" check rather than provisioning a pod
  (#2163). That split does not relax the fail-safe direction: `change_policy.py`
  itself stays in the device set, because a diff there can turn the paid lane
  off. Hosted preparation still determines the payload consumed on the paid GPU,
  even when the helper itself runs without a GPU.

Mixed docs and CI changes are CI-only with both lightweight flags enabled.
Unknown paths always fall back to code. `docs/tutorial-code/` is executable
workspace code, not a docs-only exception. Shared tensor, runtime, AD, CPU,
and extension dependencies can affect GPU behavior, so source changes retain
the conservative full policy rather than a GPU-directory allowlist.
`CI` and `CI PR workspace tests` do not run on a push to `main`: the pull-request
head already passed them. A nightly `schedule` run (and `workflow_dispatch`) on
`main` takes the full policy, macOS included, without a paid RunPod GPU run, and
is the run that saves the `rust-cache` entries pull requests restore.

The changed paths come from the fork point, never from the two trees. `--base`
carries the base branch tip (`github.event.pull_request.base.sha`), so
`git diff base head` also reports every path that landed on the base branch
after the pull request forked, as if the pull request had removed it; a late
landing on a `_GPU_DEVICE_CONTROL_FILES` path then reserved a pod for a pull
request that never touched it (#2514). Classification therefore reads
`base...head` (the merge-base diff), which is also what the hunk reader in
`_docs_only_rust_paths` already used. The path list from the GitHub API has the
same meaning and is unchanged. When the fork point cannot be resolved - a
shallow clone without the common ancestor, an unknown or unrelated revision -
the policy keeps the full policy. It does not fall back to the two-tree diff:
that comparison can hide a real change as well as invent one.

Required job names do not disappear when work is unnecessary. Each required
job either runs its selected profile or publishes an explicit successful
no-op. A classification failure is a validation failure, never a cheap
fallback.

A pull request `edited` event re-runs `CI PR workspace tests` so that a base
retarget (`changes.base`) re-validates against the new base (#2996). A title or
body edit carries no base change and starts no lane, but the required contexts
still report on it, and branch protection reads the latest run of each context.
They therefore do not publish an unconditional success there:
`scripts/ci/edit_noop_gate.py` mirrors the conclusion of the same context in the
latest real (non-edit) run on the head and fails closed when that run concluded
it red. A run that has not concluded the context yet - the gate job it feeds
exists only once its `needs` finish - is waited for, up to 90 minutes, and a
lookup failure never becomes a verdict; the wait ends with the same verdict the
real run publishes, so a body edit a minute after a push reports what that push
run reports instead of a red context of its own (#3016, #3021). The next real
run republishes the context either way. Such an
edit runs in its own concurrency group without `cancel-in-progress`, so it never
cancels the real run validating the head. `ci-pr-workspace-tests.yml` also tags
no-op edit runs in `run-name` (`CI PR workspace tests (edit no-op) | ...`, while
all other runs start with `CI PR workspace tests | `) so `edit_noop_gate.py` can
skip a queued no-op edit run with zero jobs yet (#3292) without skipping an
unresolved real or base-retarget run on the same head.

## Shared command profiles

`scripts/ci/run_profile.py` owns immutable profiles for workspace-faer,
workspace-faer-release, macos, extensions, documentation, coverage, and CI
configuration. Local and hosted execution call the same profile names.
`full` is composition rather than another command list, so repeated profiles
execute once. Hosted pull-request Rust compile/test commands use workspace
`[profile.ci]` (`opt-level=0`, `debug=0`, `incremental=false`,
`strip="symbols"`) rather than `--release`; local `dev`/`test` profiles stay
incremental. Non-incremental CI avoids generating per-crate edit-loop state on
ephemeral runners; it does not disable Cargo's reuse of unchanged dependency
artifacts. The nightly release-optimized workflow
(`.github/workflows/nightly-release.yml`) runs the same CPU test selection as
`workspace-faer` through `workspace-faer-release` under
`[profile.release-nightly]`, which inherits `release` (no debug assertions or
overflow checks) with `incremental=false` and `strip="symbols"`.

On GitHub Actions, the profile runner logs the detected CPU count and explicitly
sets Cargo build jobs (CPU count, capped at 16), nextest test concurrency, and
libtest threads (CPU count). Explicit environment overrides are preserved;
local execution is unchanged. Test scheduling is separate from kernel-internal
Rayon threading. GPU archive execution keeps its independent serial policy.
Coverage uses `cargo llvm-cov nextest`, allowing tests from different binaries
to overlap while retaining the existing per-file coverage thresholds. It does
not replace Linux doctest validation or the external extension fixture.

## macOS support gate

`macOS workspace tests` is a required check, but a pull request runs it on a macOS
runner only when it carries the `run-macos` label and the classifier selects it;
otherwise it is an `ubuntu-24.04` no-op. The Apple Silicon execution gate proper is
the nightly run on `main`. When it runs, it is an Apple Silicon execution gate. It runs the `macos` profile on `macos-15` against the
same faer CPU stack Linux uses, so the lane is a second-architecture and
second-libc check rather than a second BLAS. It runs the `tenferro-gpu`,
`tenferro-fft`, and `tenferro-linalg` test suites; the linalg suite covers the
shared Cholesky implementation independently of Metal. Common workspace tests,
doctests, and scalar codegen checks remain in Linux lanes. After change
classification, the job starts in parallel with
the selected Linux workspace and extension lanes. Linux and macOS remain
independent required checks, reducing pull-request wall-clock time while still
failing closed on either platform. The trusted RunPod workflow starts from the
workspace workflow's `in_progress` event; its hosted archive build overlaps
CPU/macOS/coverage/docs validation, while `pre-runpod-gate` waits only for
successful `rustfmt` and `clippy` before provisioning a paid pod. The other
checks remain independent merge blockers.

Which diffs select the macOS runner is decided by `run_macos` in `scripts/ci/change_policy.py`, and it is
deliberately narrow. macOS runners are the organization's most expensive Actions SKU (November 2026: about $1,480
list price across tensor4all, 57% of Actions cost; five concurrent macOS jobs for the whole organization), and this
job was 62% of the per-PR macOS minutes because every code change selected it (15 of the last 20 pull requests). It
now runs for a change to what the `macos` profile exercises: `tenferro-gpu` outside `src/cuda/` (the `cuda` feature is
never built on macOS), `tenferro-fft`, `tenferro-linalg`, `.cargo/`, `rust-toolchain.toml` and the framework-link
check, plus the control plane below (8 of the same 20 pull requests). Everything else is covered by the Linux lanes
and takes the no-op. Root `Cargo.toml` and `Cargo.lock` churn does not select it; a dependency change that breaks
macOS is caught by the nightly run on `main`, as is any macOS-only regression from a PR that was not labelled
`run-macos` (a pull request no longer schedules a macOS runner without the label; tensor4all-rs#1432 did the same). The job and its `macOS workspace tests` name are unchanged, so the required check always
reports.

The change policy also runs this gate when its workflow, shared profile, or
classifier changes, so CI-only edits can validate the native lane. Other
CI-only and docs-only changes run an explicit successful no-op on
`ubuntu-24.04` instead of allocating a macOS runner. A Linux gate failure also
does not cancel an already-running macOS lane; both results remain visible and
merge-blocking. The older Linux-hosted Apple cross-target type-check is removed
because the real macOS workspace run compiles and executes the same
target-gated code.

## Overlapping preparation without adding paid GPUs

The parent `runpod-gpu-test.yml` authorizes and prepares each request independently.
Its hosted preparation remains read-only and may overlap other PRs' paid runs.
After authorization, lint and archive success, it calls the trusted local reusable
`runpod-gpu-execute.yml`. That workflow holds one repository-wide concurrency
group from head revalidation through provisioning, execution and cleanup; it
uses `queue: max` so a third request cannot evict the second pending request.
No cancellation of an active paid lifecycle is introduced. The parent publishes
the required check only after the reusable workflow finishes, including cleanup.
A stale or closed PR, or a fork PR whose head is not the approved one, fails
before provisioning, and manual refs are resolved
to immutable commits before preparation. Existing debug keep-pod behavior remains
an explicit maintainer-only exception.

Heavy doctest crates use edition 2024 to combine compatible examples, without
removing examples or either Linux backend lane. Edition-sensitive tests retain
individual compilation where needed. Scalar assembly inspection uses the same
`ci` profile as the tests, including the correct assembly output directory.

The hosted CUDA toolkit is restored by exact versioned key. Only the existing
main-only cache publisher saves it; PR builds never publish toolkit contents.
A miss still installs the same toolkit and all builds remain valid without cache.

## Device-independent and hardware test partitions

PR relevance and physical-device requirements are separate decisions. Hosted
preparation executes device-independent tests from the **same CUDA/PJRT-feature
archives** used on RunPod, on both fresh builds and cache hits. It runs in its
own hosted job beside the paid lifecycle, which starts as soon as the archives
are uploaded: the job is required for a green `CI GPU gate`, and if it concludes
anything but success the setup watchdog deletes the pod without cancelling the
run, so the gate still publishes red. It does not substitute default-feature
tests for CUDA-feature coverage. The paid node executes only the audited single-GPU
partition, the CUDA tutorial, and the CUDA-plugin PJRT E2E cases.

`scripts/ci/{cuda,pjrt}_test_partition.tsv` records exact binary/test identities.
The tables are generated, not hand-edited (#3166). Every attempt to open a
device (`tenferro-gpu`'s `CudaRuntime` constructors, `tenferro-xla`'s PJRT client)
appends `kind ordinal binary-id test-name` to the file named by
`TENFERRO_DEVICE_OPEN_RECORD`; nextest names the test in `NEXTEST_BINARY_ID` and
`NEXTEST_TEST_NAME`, one test per process. With `TENFERRO_DEVICE_RECORD_DIR` set,
`gpu_test_partition.py` writes the inventory and points the hook at
`<kind>-<lane>-opens.tsv`; both lanes do this in CI (the hosted host lane records
a CUDA test that reaches the open hook even if it then skips) and upload the directory as
`gpu-device-record-{host,gpu}-<run>-<attempt>`; `local_gpu_gate.py run` leaves
the same record under `target/local-gpu-gate/device-record/<sha>/`, so a head
validated on a local A100 is recorded too. `gpu_partition_record.py generate
--record-dir <both artifacts> --kind <kind> [--write]` rebuilds the table: opened
one device -> `gpu`, two or more -> `two-gpu`, none -> `host`, with the hand-kept
exceptions of `gpu_partition_exceptions.tsv` (lanes that are not run, and `gpu`
pins for tests that need a CUDA library the hosted runner lacks). Neither recording
lane runs `two-gpu` tests, so regeneration preserves an inventoried `two-gpu` row
with no recorded opens. The generator prints both surprises (a `host` test that
opened a device or a `gpu` test that never did) and routine changes by name. The
regeneration PR puts routine changes in a collapsed section. CUDA names, feature
gates and `#[ignore]` are never classifications.

`gpu_test_partition.py` overlays the current exceptions on the generated table,
so new pins take effect before regeneration. It reconciles that partition with
the real inventory before selecting a lane: an unlisted, unpinned test runs in
the `gpu` lane so that run records it; a listed test the archive lacks is dropped,
and both are GitHub warnings naming the test, not failures, so a stale table no
longer stops every PR's gate. An empty or inconsistent inventory, an unknown lane
or a duplicate row still fail. Host execution also catches an existing host test
acquiring a CUDA device dependency if it reaches the CUDA open hook. The host
lane does not set `TENFERRO_PJRT_PLUGIN`; a PJRT test that skips before loading
the plugin never reaches the PJRT hook, so the record cannot flag it as a host
test that needs a device.

The regeneration runs on `main` (`.github/workflows/gpu-partition-regen.yml`,
`gpu_partition_regen.py`): after each push it finds the merged PR, the newest
successful GPU run of its head that uploaded both lanes' records in its successful
attempt, runs `generate --write` for both kinds and keeps one PR
(`ci/gpu-partition-regen`, force-pushed from the triggering `main` commit) with
the table change and the surprises in its body. The
record's inventory is the tested tree's (`source-tree.txt`, written next to it):
when that tree is `main`'s the table is rebuilt exactly, otherwise `--keep-absent`
keeps the rows the run did not see, so a PR merged in between keeps its rows until
an exact run drops stale ones. A PR validated only by the local A100 gate leaves
its record on that host and regenerates nothing. The hand-kept table is kept, not
replaced by the record: the hosted host lane must know its tests before any GPU run.
Both the inventory failure and the job log name the archive content key and the
checkout revision the binaries came from, so a red job is attributable instead
of being read as a foreign-archive reuse (#2390). The archive key already
identifies the inventory: it hashes `scripts/ci/**` (the partition TSVs) and
every source and test input, and deliberately excludes commit identity so an
equivalent retry can still reuse it.
The archive is extracted once and its build metadata reused without compilation.
Nextest remains serial; hosted backend thread variables are explicitly one.

Single-GPU CUDA tests are ignored in ordinary runs and fail without a device
when explicitly selected. Required PJRT execution fails without its configured
plugin. The single-GPU workflow explicitly reports **NOT RUN**, never PASS, for
the two-device registration test; a separately provisioned two-GPU run is outside
this lane. Existing trybuild checks remain in ordinary hosted CI, the dedicated
A100 benchmark remains outside correctness CI, and the optional `run_hlo_module`
checks are reported not run because this workflow does not install that external
tool. These exclusions have separate inventory categories, not host/device
success results. No test bodies or numerical assertions are removed.

The legacy `CI_gpu.yml` manual fallback retains its existing full archive
selection; this partition changes the trusted RunPod preparation/execution path.
Before trust adoption, a PR run using the old default-branch workflow validates
the test changes, not the new workflow wiring. Validate that wiring locally and
through a trusted post-merge dispatch, without executing a PR-controlled
secret-bearing workflow.

## External pull requests

Pull requests are accepted from any account, forks included, and a prior issue is
recommended rather than required (`CONTRIBUTING.md`). What keeps an external
contribution from consuming CI or a secret is the repository setting *Fork pull
request workflows from outside collaborators* = `all_external_contributors`,
recorded as `fork_pr_contributor_approval` in `ai/repo-settings.json`: an
unapproved `pull_request` run does not execute. The deterministic `repository
rules review gate` runs on `pull_request_target`, so it is safe by construction
instead of by approval: it checks out the base revision and treats PR content as
data, reads no secret, and writes only the review comment.

A fork PR reaches RunPod in one of two ways (#3007).

*Member fork:* the automatic `workflow_run` path admits a fork PR when its
author and the actor of the triggering run are members of the `tensor4all` org.
Membership is read in the trusted `authorize` job (`main`'s workflow, a hosted
runner, no checkout of the PR head) with
`python3 scripts/ci/runpod_trust.py --org-member-only`, i.e.
`GET /orgs/tensor4all/members/{login}` with `GITHUB_TOKEN`: 204 is a member;
404 (not a member, or a private member), 403, a 5xx or a network error is not,
and the run then fails and leaves the manual route. `workflow_run.pull_requests`
is empty for a fork, so the PR is found by the run's head SHA and accepted only
if the API reports exactly that SHA as its head; the tested ref is that head,
not a merge ref. `runpod-gpu-execute.yml` repeats the lookup from the API
(author and triggering-actor membership for `workflow_run`, the dispatcher's
`admin`/`maintain` role for a dispatch) before the first paid step. The verdict job is named
`Fork PR GPU verdict #<pr> @ <head sha>` as for an approved fork, and
`fork_gpu_gate.py` finds it in a `workflow_run` run named
`RunPod PR run @ <head sha> | <title>` (the head SHA is a trusted event field;
the title is never a decision). Nothing from the PR (files, labels, comments,
title, branch) takes part in the decision.

*Outsider fork:* membership fails, so only a maintainer's approval of its head
admits it. An `admin`/`maintain` actor
who has reviewed the fork's code dispatches the trusted workflow with
`pr_number` and `approved_head_sha` (`recover_runpod_pr.py --approve-head`);
`authorize` admits the fork only when that SHA is its current head, and the paid
lane re-checks the head before provisioning. The approval covers running that
code on the pod and on the hosted main-scoped jobs that build it, which is why it
is bound to one commit. The `gpu-validated-locally` label does not apply to a
fork PR.

The approved run publishes no Checks API result on the fork commit. Its last job
is named `Fork PR GPU verdict #<pr> @ <head sha>` and runs only when that run's
gate passed. That happens in two cases: the paid path ran and passed, or
`main`'s change policy found no GPU validation needed (`GPU_REQUIRED=false`),
in which case the verdict is emitted with no paid run. `CI_gpu.yml`'s
PR-attached `CI GPU gate` job reads the base revision's
`scripts/ci/fork_gpu_gate.py`, which accepts only that job, succeeded, in a
`workflow_dispatch` run of the main `runpod-gpu-test.yml` in this repository.
The approval run's `run-name` carries the PR number and approved head, so each
poll is one run listing. Completed runs are read once, and HTTP 403/429 backs
the poll off, so a waiting gate does not use up the repository's shared
`GITHUB_TOKEN` rate limit. The gate waits up to 330 minutes; the verdict job
re-runs a gate that already gave up.

The base-revision checkout is defence in depth, not a trust boundary. The YAML
that decides to call the helper is the `pull_request` merge-ref copy of
`CI_gpu.yml`, which the fork controls. This was true before fork approvals
existed: a fork PR can edit `CI_gpu.yml`, or add any workflow with a job named
`CI GPU gate`, and report its own success. A Checks API publication from the
trusted run would not prevent this, because both come from the GitHub Actions
app. Only GitHub's per-push approval of fork workflow runs and CODEOWNERS
review of `.github/workflows/` stand in the way, so a maintainer must not
approve a fork run, or merge, a PR that touches workflows without reviewing
those files. The `ubuntu-gpu` jobs of
`CI_gpu.yml` run only on manual dispatch.

## RunPod trust boundary

The RunPod workflow is triggered from trusted `main`, never from
`pull_request_target`. Before any archive build or pod allocation it:

1. authorizes the actor and rejects fork PRs, except a manual dispatch that
   approves the fork's current head (above);
2. resolves an immutable PR revision and rechecks head stability;
3. obtains the complete changed-file list through the GitHub API and classifies
   it with the helper from trusted `main`;
4. validates configured GPU IDs against RunPod's live `POST /pods` OpenAPI
   request schema.

Only trusted GitHub-hosted jobs receive the RunPod API key or GitHub App
credentials. The self-hosted pod never receives those credentials. The final
GitHub-hosted job publishes `CI GPU gate` to the authorized PR head SHA. A
docs-only or unrelated CI-only skip is successful only when the trusted
classifier says GPU validation is unnecessary. A dispatch that carries no PR
head - the `main` push case, where the triggering CI run is a `pull_request` run
that belongs to no pull request - publishes nothing and succeeds, logging the
reason; failing there turned `main` red for something no developer could act on
and blurred the signal of a real gate failure (#2391). A PR run still fails when
authorize publishes no policy.

Pod creation treats HTTP 408, 429, 5xx responses, and transport failures as
retryable. Other 4xx responses are permanent. An explicit RunPod machine
capacity error does not retry the same candidate set: the client moves without
sleeping from the cost-preferred tier to the premium tier and finally the A100
tier. Automatic selection excludes H100-class GPUs; the reviewed ceiling is
A100 SXM (listed at USD 1.49/hour when the tiers were reviewed on 2026-07-15).

Unrelated transient failures receive one short retry in the current tier. All
requests and sleeps share a 60-second deadline, honor numeric `Retry-After`,
and use bounded jittered backoff. Request diagnostics redact the JIT
configuration and startup command. The `Start RunPod org runner` job summary
records the selected price tier and provider GPU ID, and the GPU job prints the
same values next to `nvidia-smi` so the assigned machine remains auditable. A
successful response without an assigned GPU ID, or with an ID outside the
requested tier, is rejected before the external runner starts. The created pod
ID is still forwarded to the trusted startup-failure cleanup path so rejection
cannot leave a paid pod running.

After confirmed pod deletion, the hosted cleanup job emits a best-effort JSON
artifact with the tested ref, archive/cuTENSOR/CUDA cache-hit observations and
estimated paid cost by stage. The paid window uses the pod's start timestamp
through confirmed deletion and its adjusted hourly price, with list-price
fallback. Startup/queue, test-job setup and execution, and cleanup/queue remain
visible; unassigned overhead reconciles the stage totals to the paid window.
Missing cache outputs remain unknown. Failed workloads retain their failure
conclusion. Reporting and artifact upload are bounded, nonblocking, and run
after deletion so they cannot extend this pod's paid lifetime. Rejected
provisioning attempts and storage charges are separate from this estimate.

The hosted lifecycle watcher retains the setup deadline through CUDA test start
and monitors PR obsolescence through GPU job completion. It deletes the pod
before cancelling a moved-head/closed PR run; immutable manual validations keep
running. An independent trusted-main reaper recovers explicitly tagged CI pods
after completed/superseded workflows or the two-hour lifetime backstop, while
respecting debug retention. See [RunPod lifecycle and orphan recovery](runpod-gpu-provisioning.md#orphan-recovery)
for ownership, API-failure behavior and read-only cost-history collection.

The CUDA/PJRT test archive key is content-addressed across source, manifests,
tests, lockfile, workflow, and RunPod configuration. It excludes branch, ref,
and commit identity, allowing equivalent automatic and recovery runs to reuse
the hosted cache while still uploading a per-run artifact for the external
runner. Hosted archive builds produce separate `cuda-tests.tar.zst` and
`pjrt-tests.tar.zst` nextest archives; the GPU node runs both from archive and
does not compile Rust. The hosted runtime prerequisite downloads the pinned
PJRT, cuDNN and NVCC wheels and stages their complete extracted contents in
`wheels-unpacked/<wheel-stem>`. The Pod consumes that directory directly,
avoiding wheel copies and ZIP extraction on the GPU clock. The trusted runtime
workflow opts into this format with `--unpack-pjrt-wheels`; helpers invoked by
older controllers still emit wheel ZIPs. Execution also accepts those ZIPs for
recovery of older tested refs. Payload checksums cover either format. The
CUDA tutorial uses the workspace `ci` profile and is archived from `target/ci`,
so it does not create a separate release-profile rebuild.

On a pod archive-cache miss, the three compressed archives travel as five
balanced, uncompressed Actions artifacts, enabling download-artifact's five
concurrent artifact downloads. The trusted workflow embeds the transport shell
steps so recovery of older tested refs does not depend on new helper files.
The pod reconstructs the archive files and verifies their hosted SHA-256 sums
before testing. Download retains a four-minute bound and one bounded retry;
reconstruction has a one-minute bound. Transfer through verification is recorded
in the job summary. A separate single artifact remains available for hosted
cross-run reuse; the cache content key and restore-only ownership are unchanged.

The archive is compiled with cudarc's CUDA 12.8 binding set, while CubeCL JITs
PTX on the external runner. RunPod therefore accepts CUDA 12.6-or-newer hosts
and chooses NVRTC after reading the assigned host's driver API: NVRTC 12.6 for
the baseline tier and NVRTC 12.8 for hosts supporting CUDA 12.8 or newer. This
keeps PTX compatible with older drivers while retaining all hardware-supported
CubeCL features on the newer tier. Before tests, the runner logs both versions
and rejects runtimes below 12.6 or NVRTC newer than the driver.

Runtime tree caches contain CUDA JIT headers (including CRT and CCCL) and
shared runtime libraries. Soname links and the `include`/`lib64` aliases remain
links to one physical copy. Compiler binaries, static libraries and driver
stubs are excluded. The main-only publisher prepares both supported runtime
tiers; consumers restore the same versioned format and retain installation
on a miss. A tree is marked complete only after its library links resolve.

## Recovery

Maintainers recover a PR by number with:

```bash
python3 scripts/ci/recover_runpod_pr.py PR_NUMBER --approve-head HEAD_SHA --wait
```

The command has no workflow-ref option and always dispatches
`runpod-gpu-test.yml` at `main`. The trusted workflow verifies that the
dispatcher is admin or maintain, that the PR is open and head-stable, and that
`HEAD_SHA` is its current head: that approval, not the PR author's role,
authorizes the run, for a fork and a same-repository PR alike; it derives both the tested
revision and required-check target rather than accepting them from the caller.
Raw revision dispatch remains available for trusted post-merge validation, but
cannot be combined with PR-number recovery.

## Ubuntu CI baseline

Repository-owned Linux jobs explicitly use `ubuntu-24.04`, including CUDA
archive builds, cache publication, CPU/extension validation, oracle replay,
documentation and lifecycle control jobs. Avoid the moving `ubuntu-latest`
alias so the build and execution baseline changes deliberately. RunPod uses
the official Actions runner `latest` image, currently based on Ubuntu 24.04,
resolved to an OCI digest before GPU allocation (see
[Runner image selection](runpod-gpu-provisioning.md#runner-image-selection)).
CUDA 12.6 and 12.8 installers use NVIDIA's `ubuntu2404` repository; both tiers
are supported on that distribution. CUDA archive, toolkit/runtime and Linux
Rust cache namespaces distinguish this migration from Ubuntu 22.04 artifacts.
The cuTENSOR redistributable is distribution-independent and keeps its existing
runtime-only namespace.

The legacy `ubuntu-gpu` larger-runner label is managed in organization settings.
Its job verifies Ubuntu 24.04 before downloading the newly built archives;
changing a YAML label cannot upgrade that external image. If the check fails,
an organization runner administrator must update its image. The regular
RunPod route does not depend on that label or its configuration.

## Hosted GPU execution dependencies

The read-only runtime preparation workflow runs on a hosted Ubuntu 24.04
runner before the paid lifecycle, alongside test archive preparation. It
restores trusted cuTENSOR and minimal CUDA 12.6/12.8 caches, installs misses
on the hosted runner, verifies the JIT headers with real NVRTC, and prepares
immutable five-part artifacts for common tools/PJRT wheels and each SDK.
The trusted controller passes the authorized tested ref to the read-only
preparer, which checks out that revision and executes its payload/header
helpers. Thus the GPU gate consumes dependencies prepared by the proposed
helper code as well as test archives compiled from the same revision. No
provider secrets or cache-write credentials enter this job. Workflow
orchestration remains on trusted main; proposed workflow definitions are
checked by CI configuration tests/actionlint and verified after merge when
the controller changes. Shared cache publication remains owned by
ci-cache-publish on main.

The official Actions runner image keeps the existing CUDA 12.6 driver floor
through explicit runtime selection and staged NVIDIA libraries.
Pre-registration NVRTC compile/load/launch validation remains mandatory.
After registration the GPU selects the driver-compatible SDK (12.8 for the
full capability tier), transfers only that SDK and the common payload,
verifies checksums and required libraries, and runs the complete archives.
The common payload retains the single-GPU `libcutensor.so*` ABI and its
symlinks, omitting static archives and the independent multi-GPU/MPI libraries.
The hosted cuTENSOR cache is preserved. Cargo/nextest and PJRT wheels are staged; no Rust toolchain installation or
PJRT package download occurs on the accepted GPU. Preparation failures block
allocation and fail the required GPU gate. SDK and cuTENSOR paid-side cache
hits are reported as unknown because those dependencies are now host-staged;
the test archive's restore-only cache remains unchanged.

## GPU cleanup and cost reporting

After GPU execution, the hosted cleanup job reads the soon-to-be-deleted Pod
record with a two-second connection timeout and a five-second total timeout.
A missing record or failed read does not prevent deletion. Mandatory DELETE
runs before any checkout or cost calculation; only confirmed deletion permits
the reporting checkout and stage-cost artifact. The stage report uses the
recorded deletion timestamp, so time spent reporting is not counted as paid
GPU time. Reporting remains best effort and does not change the GPU result.

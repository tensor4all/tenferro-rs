# Merged-PR audit of `tensor4all/tenferro-rs` (2026-10-08 → 2026-12-08)

Read-only audit of every pull request merged into `main` with a merge date on or
after 2026-10-08 00:00 +09:00 (`2026-10-07T15:00Z`), up to the tip of
`origin/main` at audit time (`7e0df6f288b1064548540aff0f12e5f8cb467486`,
2026-12-08 13:24 +09:00). Nothing in the repository was changed except this file,
and no audited PR or issue was commented on, labelled, edited or closed.

**Count: 518 PRs.** The enumeration query returned `total_count` 518 and all 518
hits fall inside the window; the earliest merge is #2026 at
`2026-10-08T07:25:53Z`, the latest is #2997 at `2026-12-08T04:24:08Z`.

## Premises and limits

Four statements bound every number below. Each is used, not re-derived, by the
sections that follow.

- **(a) The branch protection quoted here is today's.** It was read on
  2026-12-08 and describes the protection on `main` at that moment. GitHub's
  branch-protection endpoint exposes only the current state and has no edit
  history, and the organisation audit log is not readable from this session, so
  the required set **in force at each merge is not established**. What is
  established, per head, is which contexts actually reported and what they
  concluded.
- **(b) `verdict at head` postdates almost all of the window.** The context is
  produced by `.github/workflows/xreview-labels.yml`, which enters the
  repository on 2026-12-06 (`a514c1da8`, #2960, on top of #2959) and first
  reports as a check run on #2964 (merged 2026-12-06T10:22:46Z). On the 498
  heads that merged earlier it does not exist as a check at all (no run under
  `filter=all`), so its absence there is not a gate that failed to report;
  whether it was nevertheless *listed* as required before it existed cannot be
  read ((a)). All 20 heads from #2964 to #2997 have a `verdict at head` run
  that started and concluded `success` before the merge.
- **(c) "A required context had not reported at the merge" is not the same as
  an override.** A head merged before a context reports and a head merged with
  an administrator bypass are indistinguishable in every readable endpoint; the
  window has 3 such merges and 0 red required contexts at merge (detail below),
  and this audit does not call any of them a bypass.
- **(d) Check runs are re-run on the same SHA, and the default listing hides
  the older runs.** A re-run writes a new run on the same head SHA.
  `GET /commits/<sha>/check-runs` defaults to `filter=latest`, which returns
  only the most recent run per check name, so a run written after the merge
  hides every run that existed at the merge. With `filter=all` the endpoint
  returns every run on the SHA with its own `started_at`, `completed_at` and
  `conclusion` (e.g. #2997 has 5 `verdict at head` runs: two `failure` and one
  `success` before the merge, two `success` after it). Every check-run number in
  this file is taken from `filter=all`; "red at merge" means the latest run per
  check name among runs with `started_at <= mergedAt` (definition below).

## Method

- Enumeration: `search(query: "repo:tensor4all/tenferro-rs is:pr is:merged merged:>=2026-10-07", type: ISSUE)`
  over GraphQL, 100 per page, then filtered on `mergedAt >= 2026-10-07T15:00Z`.
  (`gh pr list --limit 400` silently truncates here: the real number is 518.)
- Per PR: `mergeCommit.oid`, `headRefOid`, `mergedAt`, `author`, `mergedBy`,
  `body`, labels, the review list (state, author, `commit.oid`) and the PR
  comments (author + body).
- Merge method from the merge commit itself (`git show -s --format='%P %cn'`
  on `mergeCommit.oid`, cross-checked with `gh api commits/<sha>` on every
  single-parent commit whose subject does not end in `(#<PR number>)`): two
  parents → merge commit; one parent and `mergeCommit.oid == headRefOid` →
  rebase (the head itself landed on `main`, #2274); one parent, a commit
  different from the head and committer `GitHub` → squash (GitHub wrote a new
  commit); one parent, a commit different from the head and the merging user as
  committer → rebase (#2952, #2970: committer is the merging user, committer date
  at the merge, author date earlier). The subject is not used: #2346 (subject
  ends in `(#2337)`, the issue) and #2748 (no number) are squash commits with
  committer `GitHub`.
- **Red at merge** is reconstructed from
  `repos/tensor4all/tenferro-rs/commits/<head>/check-runs?filter=all` (all
  pages; 16 310 runs on the 517 distinct heads — #2749 and #2750 share a head)
  plus `commits/<head>/status`. A re-run after the merge writes a new run on the
  same SHA, and the default `filter=latest` would then return only that later
  run ((d)). "At merge" therefore means *a run that already existed on the head
  SHA when the merge happened* (`started_at <= mergedAt`), taking the latest
  such run per check name (by `started_at`).
  Red = `failure`, `timed_out`, `cancelled`, `action_required`,
  `startup_failure`, `stale`.
- **Verdict at head**: a review whose `commit_id` equals `head.sha` (state
  quoted), else a non-bot comment whose body contains the merged head SHA
  (`comment@head (<author>)` — presence and author only, the text is not
  classified), else `none`. The `github-actions` repository-rules-review comment
  is excluded because it quotes base and head SHAs in every PR; review comments
  posted inline were checked on the 13 disputed rows only (all empty).
- **`Model:`** must be line-initial (`^Model:`); **closing lines** must be
  line-initial `Closes|Fixes|Resolves` followed by a reference that is the whole
  comma-separated piece (so `Fixes: recovery only closes ...` prose does not
  count).
- **Contributor**: `orgs/tensor4all/members/<login>` (204 = member) plus
  `repos/tensor4all/tenferro-rs/collaborators/<login>/permission`.

### Required contexts in force today

`gh api repos/tensor4all/tenferro-rs/branches/main/protection` (read at
2026-12-08) lists, quoted once:

```
rustfmt | coverage | docs-site | CI gate (PR workspace tests) | macOS workspace tests | verdict at head
```

`strict: false`, `required_approving_review_count: 0`,
`required_conversation_resolution: true`, `enforce_admins: false` (so an admin
can merge past a missing or red context). The protection read today is not
necessarily the protection in force at each merge: the `verdict at head` context
first reports on #2964 (merged 2026-12-06T10:22:46Z) and has no run at all on
the 498 heads merged before it, so for those merges only the other five
contexts can be judged. On the 20 heads from #2964 on, it has a `success` run
before the merge; on 5 of them (#2965, #2978, #2979, #2966, #2997) a later
post-merge run is the only one `filter=latest` returns.

### What could not be read

- Nothing was blocked by token scope; every endpoint above answered.
- The combined commit status is `pending` with an empty context list on all 518
  heads: no legacy commit-status gates are used, so the "combined status" adds
  nothing beyond the check runs.
- Superseded check runs are not lost: `filter=all` lists them with their own
  timestamps and conclusions, and the audit reports the latest run that existed
  at the merge. A `filter=latest` read of the same heads finds fewer red runs at
  merge, because a later run hides the earlier ones.
- PRs merged with a required context that had not reported yet cannot be
  distinguished from PRs merged on an admin override: GitHub exposes no bypass
  record for those merges.

## Table

One row per PR, ordered by merge time. `†` marks a required context that had no
run at all before the merge and reported red afterwards.

| PR | Title | Merge commit | Merged (UTC) | Author | Method | Verdict at head | Red required at merge | `Model:` | Closes | Contributor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #2026 | refactor(cpu): tenferro owns semantics, cpueinsum and tlinalg own execution (#2004) | `b3f47296244f` | 2026-10-08 07:25:53 | shinaoka | merge | none | — | no | #2004 (closed) | member |
| #2041 | ci: transfer RunPod test archives in five parallel artifacts | `3f10f960af05` | 2026-10-08 13:39:40 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2043 | ci: shorten paid GPU execution with staged runtime and SVD checks | `ac1d2b341be8` | 2026-10-08 19:44:00 | terasakisatoshi | merge | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2045 | ci: fix reusable GPU cleanup permission ceiling | `485179bc995c` | 2026-10-08 22:46:31 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2046 | ci: restore runner dependencies on minimal CUDA images | `3ede60cc30e4` | 2026-10-08 23:33:47 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2047 | CI: reduce runtime transfer and cap paid GPU setup | `7c8cf7d93c9f` | 2026-10-09 01:13:33 | terasakisatoshi | merge | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2048 | ci: require GPU validation for runtime preparation changes | `bf587ce2edc4` | 2026-10-09 03:20:08 | terasakisatoshi | merge | COMMENTED@head (chatgpt-codex-connector) | — | no | — | member |
| #2050 | ci: delete paid GPU before cost reporting checkout | `fdb6d313156d` | 2026-10-09 06:26:04 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2044 | feat(cpu): let a session hand scoped workers a child-execution handle | `1dccad7e7155` | 2026-10-09 10:04:44 | shinaoka | merge | none | — | no | — | member |
| #2051 | ci: account for GPU costs and reclaim obsolete RunPod work | `763ba4c5034f` | 2026-10-09 12:05:28 | terasakisatoshi | merge | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2053 | feat(cpu): held concrete CPU session, ownership and entry proof (#1945 U1) | `74a1d1d83759` | 2026-10-09 21:26:46 | shinaoka | merge | none | — | no | — | member |
| #2054 | feat(cpu): expose the held CPU session as the public CPU fast path (#1945 U2-concrete) | `d5c359fe4139` | 2026-10-09 22:10:23 | shinaoka | merge | none | — | no | — | member |
| #2055 | feat(cpu): lend the held session's CPU pool to a phase scheduler (#1945 U2-concrete) | `ff94aeded9cc` | 2026-10-09 22:53:56 | shinaoka | merge | none | — | no | — | member |
| #2056 | test(tenferro-cpu): close three phase evidence gaps (#1945 U2-concrete) | `1a1e5acb15d2` | 2026-10-10 06:30:44 | shinaoka | squash | none | — | no | — | member |
| #2057 | docs(cpu): document and demonstrate the held session and phase lease (#1945 U5) | `83e7716fab27` | 2026-10-10 07:23:04 | shinaoka | squash | none | — | no | — | member |
| #2058 | ci: reduce RunPod bootstrap work with a pinned runner image | `356a2011ef0f` | 2026-10-10 07:40:53 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2059 | feat(cuda): held concrete CUDA session with captured binding and admission (#1945 U3) | `b6c294349a71` | 2026-10-10 11:05:10 | shinaoka | squash | none | — | no | — | member |
| #2060 | ci: unpack PJRT runtime wheels before GPU allocation | `8fbd73d5d08e` | 2026-10-10 11:15:46 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2062 | ci: keep only the cuTENSOR shared runtime in hosted caches | `1d34684bed4f` | 2026-10-10 12:11:17 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2063 | ci: align Linux jobs and CUDA packages on Ubuntu 24.04 | `8dafe4202c33` | 2026-10-10 12:25:11 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2064 | perf: batch terasaki CPU perf fixes — structural copies, pooled reshape, fused complex norm (#2029, #2035, #2037) | `e3d8cfe030e2` | 2026-10-10 13:14:29 | shinaoka | merge | none | — | no | — | member |
| #2061 | feat(cuda): owned-buffer pending device-to-host handoff (#1945 U4, slice 1) | `4a5c680a0cb6` | 2026-10-10 13:20:03 | shinaoka | squash | none | — | no | — | member |
| #2065 | feat(cuda): pending pinned host->device handoff with an exclusive destination (#1945 U4, slice 2) | `a3d0b8c24154` | 2026-10-10 13:37:16 | shinaoka | squash | none | — | no | — | member |
| #2066 | perf(cuda): measure the pending transfer routes against the blocking paths (#1945 U4 / #2009) | `e20f1fb9e359` | 2026-10-10 13:57:28 | shinaoka | squash | none | — | no | — | member |
| #2067 | fix(ci): retain RunPod cost telemetry when the final metadata read fails | `5acd70861184` | 2026-10-10 16:53:57 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2069 | perf(cpu): fuse the CPU activation family in one pass (#2030, #2032) | `89b90c17246d` | 2026-10-10 21:41:44 | shinaoka | squash | none | — | no | — | member |
| #2070 | perf(cuda): publish the pending transfers without waiting for the device | `50b16bf33cf6` | 2026-10-10 22:13:01 | shinaoka | squash | none | — | no | — | member |
| #2071 | docs(cuda): document the held session and pinned transfers (#1945 U5) | `42ad5c324560` | 2026-10-10 22:34:20 | shinaoka | squash | none | — | no | — | member |
| #2072 | docs(design): record why source publication is blocked (#1945 U4) | `af6218d43569` | 2026-10-10 22:51:49 | shinaoka | squash | none | — | no | — | member |
| #2073 | feat(cuda): own the admitted package in the pending device-to-host transfer (#1945 U4 item 3) | `3f802fa1e0d6` | 2026-10-10 23:31:39 | shinaoka | squash | none | — | no | — | member |
| #2074 | chore: pin the coordinated strided 6d106e9 release and use it (#2034, #2036, #2037, #2038) | `aacf0dd154ac` | 2026-10-10 23:46:53 | shinaoka | merge | none | — | no | — | member |
| #2076 | feat(cuda): own the admitted package in the pending host-to-device transfer (#1945 U4 item 3) | `c0b3dd00937c` | 2026-10-11 00:18:06 | shinaoka | squash | none | — | no | — | member |
| #2075 | chore: pin the released strided-rs 0.4.7 and use it (#2034, #2036, #2037, #2038) | `25f5e3358ed5` | 2026-10-11 00:30:33 | shinaoka | merge | none | — | no | — | member |
| #2077 | chore(deps): adopt the CubeCL revision that requires write authority (#1945 U4) | `ea88187d10e1` | 2026-10-11 00:55:13 | shinaoka | squash | none | — | no | — | member |
| #2089 | chore(deps): adopt strided-rs v0.4.7 across the CPU stack | `736883f14741` | 2026-10-11 02:02:04 | shinaoka | squash | none | — | no | #2052 (closed) | member |
| #2088 | docs(design): record the second source-publication review and correct the immutability claim (#1945 U4) | `22202f9d6687` | 2026-10-11 02:09:40 | shinaoka | squash | none | — | no | — | member |
| #2090 | cpu: vectorize the elementwise analytic ops for f32 and f64 | `5a68623398d5` | 2026-10-11 04:15:32 | shinaoka | squash | none | — | no | — | member |
| #2094 | cpu: stop the vectorized fast path from disabling the fanout | `e8cc388df876` | 2026-10-11 05:31:35 | shinaoka | squash | none | — | no | — | member |
| #2093 | feat(gpu): require write authority for extension bindings (#1945 U4 item 3) | `7f3094ae8d53` | 2026-10-11 06:15:28 | shinaoka | squash | none | — | no | — | member |
| #2097 | cpu: move the vector kernel into strided-rs's parallel leaf | `0ddc94ffc638` | 2026-10-11 06:31:48 | shinaoka | squash | none | — | no | #2096 (closed) | member |
| #2098 | cpu: return the analytic outputs to the buffer pool instead of freeing them | `34cc889747f1` | 2026-10-11 09:13:33 | shinaoka | squash | none | — | no | — | member |
| #2100 | cpu: return contraction outputs to the buffer pool as well | `00edf1092392` | 2026-10-11 09:36:16 | shinaoka | squash | none | — | no | — | member |
| #2103 | pool: delete the discarding output path | `1f73d29ea349` | 2026-10-11 10:25:54 | shinaoka | squash | none | — | no | #2099 (closed) | member |
| #2101 | gpu: publish a produced value with its producer frontier (#1945 U4 item 1) | `dc5c71fca928` | 2026-10-11 11:32:00 | shinaoka | squash | none | — | no | — | member |
| #2102 | docs+bench: #1945 fork exit, release capability matrix, and staged-upload cost attribution | `93a7757e8136` | 2026-10-11 11:43:28 | shinaoka | squash | none | — | no | — | member |
| #2104 | perf(cuda): stage large blocking uploads through a bounded pinned lease (#1945 U4 item 4) | `15cfc157781d` | 2026-10-11 11:57:38 | shinaoka | squash | none | — | no | — | member |
| #2105 | refactor: follow cpueinsum's tprims → tcontract rename | `ae2d12e515bb` | 2026-10-11 13:16:31 | shinaoka | merge | none | — | no | — | member |
| #2106 | bench(gpu): measure producer/consumer overlap with a controlled schedule (#1945 U4) | `a3b40ff0b5af` | 2026-10-11 17:21:26 | shinaoka | squash | none | — | no | — | member |
| #2120 | docs(design): specify the U4-2 consumer read handoff (#1945 U4) | `c90e7f7434c6` | 2026-10-12 21:39:07 | shinaoka | squash | none | — | no | — | member |
| #2122 | docs(design): scope U4-2b to the cross-domain route; record the cubecl pin state (#1945 U4) | `497ec82852da` | 2026-10-12 23:31:38 | shinaoka | squash | none | — | no | — | member |
| #2113 | perf(gpu): umbrella #2112 slice 1 - explicit pool trim (#2081) | `0be3666c1b30` | 2026-10-13 00:19:57 | shinaoka | squash | none | — | no | — | member |
| #2109 | fix(gpu): make raw-session entry non-blocking and expose the runtime cuBLAS handle | `38c568487b87` | 2026-10-13 00:43:29 | shinaoka | squash | none | — | no | — | member |
| #2123 | docs(design): U4-2b out of scope under the current domain model; multi-device stated (#1945 U4) | `e2d1ca54a175` | 2026-10-13 02:04:14 | shinaoka | squash | none | — | no | — | member |
| #2126 | chore(deps): accept the t4a-cubecl 0.10.2 pin deviation visibly; record the route/P2P decision | `aa7909fc2bd5` | 2026-10-13 02:43:17 | shinaoka | squash | none | — | no | — | member |
| #2127 | perf(gpu): #2112 — plan identity, degenerate dot_general rewrite, read-based gather, output-allocation reuse | `e1e0bd78d68e` | 2026-10-13 03:39:23 | shinaoka | squash | none | — | no | — | member |
| #2128 | docs(design): record the invariants #2112 strengthened | `e2abfe229248` | 2026-10-13 03:59:51 | shinaoka | squash | none | — | no | — | member |
| #2124 | feat(gpu): a device-side consumer copy of a published value, with evidence (#1945 U4-2a) | `eb879af878e4` | 2026-10-13 04:39:57 | shinaoka | squash | none | — | no | — | member |
| #2129 | perf(eager,gpu): apply the degenerate dot_general rule on every path (#2111) | `8b13220c1e03` | 2026-10-13 06:03:39 | shinaoka | squash | none | — | no | — | member |
| #2132 | build(gpu)!: move the workspace to the released CubeCL 0.11 / CubeK 0.3 fork pins and port the CUDA linalg path | `dfbdf6b66d40` | 2026-10-13 11:18:03 | shinaoka | merge | none | — | no | — | member |
| #2138 | build(deps): depend on the published providers, and fix scale_real/scale_complex on CUDA (#2020) | `fbd735abbfd5` | 2026-10-13 20:16:19 | shinaoka | merge | none | — | no | — | member |
| #2146 | test(gpu): pin the CUDA failure contract and the complex full reduction (#2133, #2081) | `e04d33dd2ab9` | 2026-10-13 20:54:19 | shinaoka | merge | none | — | no | #2133 (closed) | member |
| #2144 | chore: pin strided 0.5.0 and the matching CPU providers | `39d71d4037d9` | 2026-10-13 22:26:30 | shinaoka | merge | comment@head (shinaoka) | — | no | — | member |
| #2149 | tensor: cache the compact layout so views borrow it | `9655b4e0dace` | 2026-10-13 22:59:34 | shinaoka | merge | none | — | no | #2145 (closed) | member |
| #2152 | perf(gpu): split the plane reduction over the axis, and the measured dispositions of #2081 / #2009 / #2079 | `43b41fa6e076` | 2026-10-14 00:28:34 | shinaoka | merge | none | — | no | — | member |
| #2153 | perf(cpu): close the #2143 structural, view-metadata and cached-plan items | `e28d1e56e5ba` | 2026-10-14 01:56:25 | shinaoka | merge | none | — | no | — | member |
| #2157 | batch: GPU correctness and CPU-defect pass on the 0.11 pins | `6ed2a521a88c` | 2026-10-14 07:01:24 | shinaoka | squash | none | — | no | — | member |
| #2159 | deps: take strided-basic 0.5.1 through tcontract and cpueinsum 0.2.1 | `51714b1da46b` | 2026-10-14 19:24:25 | shinaoka | merge | none | — | no | — | member |
| #2162 | perf(cpu,gpu): eager dot_general plan reuse, CPU fusion declined, output pool ownership | `544a19596438` | 2026-10-14 21:19:37 | shinaoka | merge | none | — | no | — | member |
| #2164 | ci: a CI-only diff does not spend the paid GPU lane on its host-side half | `de153423078f` | 2026-10-14 23:13:20 | shinaoka | merge | none | — | no | — | member |
| #2163 | ci(gpu): make the CUDA gate wait loop correct and keep it off pod-free diffs | `05043f0123d2` | 2026-10-14 23:38:04 | shinaoka | squash | none | — | no | — | member |
| #2167 | fix(tensor,runtime): degenerate dot_general classification, dynamic_slice build-time validation, and traced index-op docs | `5482e690034c` | 2026-10-15 01:50:03 | shinaoka | merge | comment@head (shinaoka) | — | no | #2165 (closed) | member |
| #2168 | docs: record the local-GPU route at the entry point and in the release checklist | `a5e6ca66608e` | 2026-10-15 02:11:40 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2169 | test(runtime): pin the slice build-time bounds that landed without a test | `278ff65743fd` | 2026-10-15 02:35:30 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2172 | fix(cpu): take the ordered product reduction, and cover its routes (#2150) | `59731cdc366a` | 2026-10-15 11:37:41 | shinaoka | squash | none | — | no | — | member |
| #2173 | batch: the #2023 root-preserving slice boundary and the #2092 CubeCL ordering fence | `97fb98d16a33` | 2026-10-15 12:15:45 | shinaoka | merge | comment@head (shinaoka) | — | no | — | member |
| #2175 | fix(tensor), test(ci): a reinterpreted host root reads through its descriptor, and a poller teardown race | `45d70bab45a2` | 2026-10-15 20:24:06 | shinaoka | squash | none | — | no | — | member |
| #2176 | batch: pool state growth (#2170), one faer identity (#1939), and the composite broadcast counter (#2143) | `2754c8c85dcc` | 2026-10-15 22:27:23 | shinaoka | merge | none | — | no | — | member |
| #2179 | deps(cpu): strided-basic 0.5.3 (fast reduce_prod) + strided-fused 0.5.1; re-measure CPU fusion (#2161) | `e484816a4e21` | 2026-10-17 00:25:26 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2181 | perf(cpu): borrow the validated shape in scalar_binary_into; pool large reshape_tensor copies (#2178, #2143) | `5e53f9bff263` | 2026-10-17 02:47:22 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2183 | Run a prepared graph in a caller-borrowed session; read back into a caller buffer (#2182) | `78c120321017` | 2026-10-17 05:54:14 | shinaoka | merge | comment@head (shinaoka) | — | no | — | member |
| #2184 | Merge develop: prepared execution in a held session, coalesced CUDA runs, Xgesvdp guard (#2182) | `88daa885a5bb` | 2026-10-17 09:15:32 | shinaoka | merge | comment@head (shinaoka) | — | no | — | member |
| #2185 | perf(cpu): enable CPU elementwise fusion on strided-fused 0.5.2 (#2161) | `4de2e1226337` | 2026-10-17 11:17:21 | shinaoka | squash | comment@head (shinaoka) | — | no | #2161 (closed) | member |
| #2187 | CPU: strided 0.6 / providers 0.3 chain — batch policy, ordered-op fusion, allocation-free paths, tinyvec (#2142, #2161, #2178, #2180) | `47f1bb3cb0e9` | 2026-10-18 03:06:04 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2188 | perf(linalg): tlinalg 0.3.1 borrowed workspace on the faer lane; small QR/SVD/LU 12–14 → 3 allocations (#2178 item 6) | `c71d8fdbcf69` | 2026-10-18 05:59:49 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2189 | fix(ci): migrate RunPod lifecycle to REST v2 and respect rate limits | `facc98d78ee3` | 2026-10-18 09:15:44 | terasakisatoshi | merge | COMMENTED@head (terasakisatoshi) | — | no | — | member |
| #2190 | GPU downstream seam Wave 3: #[cube] guide, raw kernel capabilities, external memory | `249f43a0d95f` | 2026-10-18 12:50:04 | shinaoka | merge | none | — | no | #2119 (closed), #2117 (closed), #2085 (closed), #2084 (closed), #2086 (closed), #2118 (closed) | member |
| #2191 | perf(runtime): one backend session for eligible prepared graphs | `dc1a99103dcd` | 2026-10-18 13:59:50 | shinaoka | merge | none | — | no | — | member |
| #2193 | perf(gpu): strided-batched cuBLAS path for standard batched matmul | `c2ddccb14b89` | 2026-10-18 15:58:33 | shinaoka | merge | none | — | no | — | member |
| #2195 | perf(linalg): drop the blocking QR solver-status readbacks | `2ecd791153ba` | 2026-10-18 23:08:52 | shinaoka | merge | comment@head (shinaoka) | — | no | — | member |
| #2197 | perf(runtime): remove redundant per-call work from the prepared session path | `9aff3efc28c3` | 2026-10-19 03:26:53 | shinaoka | merge | comment@head (shinaoka) | — | no | — | member |
| #2200 | feat(runtime): defer prepared-run retirement in held sessions | `e921b059a5e3` | 2026-10-19 07:40:47 | shinaoka | merge | none | — | no | — | member |
| #2202 | cpu: phase with a caller-thread coordinator (#2201) | `74aa7fac3149` | 2026-10-19 10:48:41 | shinaoka | squash | none | — | no | #2201 (closed) | member |
| #2204 | perf(linalg): remove the solve host round trips on CUDA | `14bc1ab933e3` | 2026-10-19 10:52:55 | shinaoka | merge | comment@head (shinaoka) | — | no | #2192 (closed) | member |
| #2210 | ci: build the CUDA test archive with tenferro-fft and resync its partition | `de66c5cb1fad` | 2026-10-20 07:44:19 | shinaoka | squash | none | — | no | — | member |
| #2209 | feat!: caller-owned execution engines and one prepare/run path (#2206, #2207) | `029575472267` | 2026-10-20 08:18:02 | shinaoka | merge | none | — | no | #2206 (closed), #2207 (closed) | member |
| #2212 | develop -> main: tcontract 0.4.0 stack, GPU warm-up (#135, #1885 §1.2) | `6aee62965195` | 2026-10-20 09:53:10 | shinaoka | merge | none | — | no | #135 (closed) | member |
| #2213 | develop -> main: t4a-faer 0.24.7 / tlinalg 0.4.1 (QR no longer aborts on 3+ threads) | `6b4d77b04aa1` | 2026-10-20 11:55:24 | shinaoka | merge | none | — | no | #2211 (closed) | member |
| #2216 | perf(cpu): consume view operands in the cached dot read hooks (#2214) | `1076617a9733` | 2026-10-20 22:12:25 | shinaoka | squash | none | — | no | — | member |
| #2218 | fix(ci): treat the RunPod v2 exhausted-catalog 400 as a capacity failure (#2217) | `06d721e70357` | 2026-10-20 22:31:00 | shinaoka | squash | none | — | no | #2217 (closed) | member |
| #2220 | perf(cpu): no staging for a strided axpby source, and pin every read entry (#2214) | `1628647acd50` | 2026-10-20 22:56:11 | shinaoka | squash | none | — | no | — | member |
| #2221 | Concrete tensor surface: read hooks without staging, typed parity, dynamic_update_slice (#2214) | `a9230030f46e` | 2026-10-21 04:21:49 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2225 | test(ci): archive-transfer corruption check is locale independent (#2219) | `fd3413cd68ac` | 2026-10-21 04:44:22 | shinaoka | squash | none | — | no | #2219 (closed) | member |
| #2222 | perf(cpu): prepared-program command dispatch on one location (#2186) | `5f0ae0a3e58b` | 2026-10-21 04:55:22 | shinaoka | squash | none | — | no | #2186 (closed) | member |
| #2227 | perf(cpu): close the #2139 code residuals (faer entry, plan replay, 2x2 allocations) | `f99b68eb9786` | 2026-10-21 07:06:02 | shinaoka | squash | none | — | no | — | member |
| #2231 | perf(cpu): fused softmax with vectorized max/sum (#2228) | `fb7b5b95df7c` | 2026-10-21 09:47:01 | shinaoka | squash | none | `coverage`†, `macOS workspace tests`† | no | — | member |
| #2232 | perf(fft): realfft rfft/irfft and softmax coverage (#2230, #2228) | `f1d4d8d961ff` | 2026-10-21 10:13:29 | shinaoka | squash | none | `CI gate (PR workspace tests)`†, `macOS workspace tests`† | no | — | member |
| #2236 | fix: adopt patched SVD providers and repair CPU CI blockers | `06229851913c` | 2026-10-21 22:51:40 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2235 | perf(cpu): fused activations, pooled softmax output and the #2233 upstream releases | `d5ef90538a4c` | 2026-10-22 01:53:25 | shinaoka | squash | none | — | no | #2233 (closed) | member |
| #2238 | perf(runtime): fold metadata views into their consumer and trim the per-run fixed cost (#2226) | `79e1bddada90` | 2026-10-22 04:02:16 | shinaoka | squash | none | — | no | — | member |
| #2240 | Fix RunPod GPU placement with a CUDA 12.6 minimum | `9fcab989978a` | 2026-10-22 05:42:14 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2241 | Fix RunPod readiness beyond 100 organization runners | `b59cf27cbfea` | 2026-10-22 06:26:39 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2243 | fix(ci): use the latest official runner image on RunPod | `521c349a2395` | 2026-10-22 09:45:23 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2242 | fix(ci): include cuFFT in GPU test runtimes | `ce9d87658562` | 2026-10-22 09:51:05 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2248 | fix(gpu): repair real FFTs and refused-allocation readbacks | `2007d101d23b` | 2026-10-22 11:05:57 | terasakisatoshi | merge | comment@head (chatgpt-codex-connector) | — | no | #2244 (closed), #2245 (closed), #2246 (closed), #2247 (closed) | member |
| #2250 | feat(gpu): the backend-neutral seam and the CUDA adapter over t4a-cuda-runtime (U1, #2208) | `52353a890978` | 2026-10-23 10:44:27 | shinaoka | merge | none | — | no | — | member |
| #2251 | feat(gpu): prepare and launch the kernel catalogue on the new path (U2, part 1) | `b5e8dc995d3d` | 2026-10-23 11:52:20 | shinaoka | merge | none | — | no | — | member |
| #2252 | feat(gpu): per-family dispatch on the new path (U2, part 2) | `f59d10e3c6e3` | 2026-10-23 12:50:00 | shinaoka | merge | none | — | no | — | member |
| #2253 | feat(gpu): fused regions, artifact preparation and cold/warm counters (U3) | `e5142aa43439` | 2026-10-23 13:23:07 | shinaoka | merge | none | — | no | — | member |
| #2254 | feat(gpu): the reduction family on the new path (U4, part 1) | `2515ca33a4c2` | 2026-10-23 13:56:45 | shinaoka | merge | none | — | no | — | member |
| #2255 | feat(gpu): cuBLAS GEMM on the runtime's stream (U4, part 2) | `9f84aa8d0bb4` | 2026-10-23 14:28:18 | shinaoka | merge | none | — | no | — | member |
| #2256 | feat(gpu): cuTENSOR contraction with shape-keyed plans (U4, part 3) | `f379b3951d07` | 2026-10-23 15:20:13 | shinaoka | merge | none | — | no | — | member |
| #2257 | feat(gpu): the tensor surface on the new engine (U5, first slice) | `1ed0cad10e55` | 2026-10-23 15:55:09 | shinaoka | merge | none | — | no | — | member |
| #2258 | feat(gpu): transposed, reshaped and broadcast reads on the new engine (U5, second slice) | `f70fe65373f1` | 2026-10-23 16:29:38 | shinaoka | merge | none | — | no | — | member |
| #2259 | feat(gpu): the diagonal and triangular families on the new engine (U5, third slice) | `74d138135bc2` | 2026-10-23 17:01:20 | shinaoka | merge | none | — | no | — | member |
| #2260 | feat(gpu): the reduction family on the new engine (U5, fourth slice) | `a24fccea2dc7` | 2026-10-23 17:34:29 | shinaoka | merge | none | — | no | — | member |
| #2261 | feat(gpu): the elementwise family on the new engine (U5, fifth slice) | `ffac68bcb4d7` | 2026-10-23 18:09:04 | shinaoka | merge | none | — | no | — | member |
| #2262 | feat(gpu): comparisons, selection and boolean storage (U5, sixth slice) | `136f137dc227` | 2026-10-23 19:02:05 | shinaoka | merge | none | — | no | — | member |
| #2263 | feat(gpu): the last elementwise pieces (U5, seventh slice) | `281300f09728` | 2026-10-23 19:26:36 | shinaoka | merge | none | — | no | — | member |
| #2264 | deps: t4a-faer 0.24.9 in the lock | `35415e02f198` | 2026-10-24 00:17:23 | shinaoka | merge | none | — | no | — | member |
| #2265 | docs: link the tensor4all stack overview from the README | `15e51ccf177f` | 2026-10-24 00:31:03 | shinaoka | merge | none | — | no | — | member |
| #2269 | rules: require the `ai-ready` label for autonomous AI issue work | `06ac2475a286` | 2026-10-24 07:30:47 | shinaoka | squash | none | — | no | — | member |
| #2271 | feat(tensor): `[usize; N]` indexing and host column-major views for a downstream scalar | `fa39e8d78d9c` | 2026-10-24 08:19:49 | shinaoka | squash | none | — | no | #2270 (closed) | member |
| #2276 | feat(cpu)!: one placement token (strided_exec::Exec) across the CPU stack; supersedes #2274 (#2273, #2272) | `e7edd899def8` | 2026-10-25 05:03:36 | shinaoka | merge | none | — | no | — | member |
| #2274 | fix(cpu): softmax and fused activations on the engine's pool; extract softmax to strided-nn (#2273, #2272) | `5945fc6c1b88` | 2026-10-25 05:03:37 | shinaoka | rebase | none | — | no | — | member |
| #2280 | ci: assert one version per dependency identity | `9f54e10dad9b` | 2026-10-26 06:22:41 | shinaoka | squash | none | — | no | — | member |
| #2288 | feat(gpu): the new CUDA backend path and its cuFFT port (part 1 of #2208) | `234a51369c25` | 2026-10-27 00:03:20 | shinaoka | merge | none | — | no | — | member |
| #2289 | Migrate the CPU stack to strided 0.8 / tcontract 0.6 / threadteam 0.1 / t4a-faer 0.25 | `804bd4db2a0f` | 2026-10-27 14:10:24 | shinaoka | squash | none | — | no | — | member |
| #2290 | Run the CPU engine's parallel work on a threadteam Team | `8fec1ca70852` | 2026-10-27 20:15:04 | shinaoka | squash | none | — | no | — | member |
| #2292 | docs: a pooled output above the retention limit is paid on every call | `e80de9ac6367` | 2026-10-27 23:46:19 | shinaoka | squash | none | — | no | — | member |
| #2291 | feat(gpu): one CUDA path — borrowed views, green device lanes, and a persistent artifact cache (#2208) | `7e6b3b7d388a` | 2026-10-28 03:25:08 | shinaoka | merge | none | — | no | — | member |
| #2294 | docs: say what a buffer-pool limit above the working set costs | `09098ea112e2` | 2026-10-28 04:40:58 | shinaoka | squash | none | — | no | — | member |
| #2301 | chore: retire the local handoff notes | `2fb76aef3262` | 2026-10-28 04:43:08 | shinaoka | squash | none | — | no | — | member |
| #2303 | fix(gpu): a same-dtype cast is the explicit duplicate the caller asked for | `dbfd1547ee04` | 2026-10-28 05:03:45 | shinaoka | squash | comment@head (shinaoka) | — | no | #2300 (closed) | member |
| #2304 | ci: a maintainer's local GPU run on the head satisfies CI GPU gate with no pod | `30d4b19df609` | 2026-10-28 06:12:40 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2305 | feat(gpu): CUDA entries read and write views in place; #2208 follow-ups | `64c689c7f78b` | 2026-10-28 10:13:39 | shinaoka | squash | comment@head (shinaoka) | — | no | #2286 (closed), #2295 (closed), #2296 (closed), #2299 (closed) | member |
| #2307 | test: allocation budgets count only the measuring thread (#2306) | `95cd1b849520` | 2026-10-28 10:59:56 | shinaoka | squash | comment@head (shinaoka) | — | no | #2306 (closed) | member |
| #2311 | feat(gpu): tril/triu views and dynamic_update_slice on CUDA via kernel ABI revision 11 | `d346af902ace` | 2026-10-28 13:08:20 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2312 | chore(gpu): retire CubeCL-era artifacts and narrow the cuda:: surface (#2297, #2298) | `094f25f105e8` | 2026-10-28 14:15:09 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2313 | chore(gpu): drop the notices for code tenferro-gpu no longer carries | `db5ad46fa171` | 2026-10-28 14:32:11 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2316 | deps: t4a-faer 0.25.2 in the lock | `cec491d5e8e0` | 2026-10-28 17:26:43 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2317 | fix(cpu): a contraction slot miss reuses the slot's plan storage (#2314) | `fd0f1eca8d4f` | 2026-10-29 00:36:18 | shinaoka | squash | comment@head (shinaoka) | — | no | #2314 (closed) | member |
| #2318 | refactor(linalg): faer's Par from tcontract_exec::with_faer_par (tcontract-rs#148) | `aa58b01dea4f` | 2026-10-29 01:16:18 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2322 | fix(ci): build and run the provider-inject tests again | `4cb684265329` | 2026-10-29 09:26:19 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2323 | feat(cpu): inject ?geqp3, ?ormqr/?unmqr and ?syevd; run the linalg inject tests | `fd7e41e4d563` | 2026-10-29 10:06:21 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2325 | perf(einsum): two-operand dot einsums skip the contraction tree | `f93684afba06` | 2026-10-29 15:06:35 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2328 | deps: t4a-faer 0.27, threadteam 0.2, strided 0.9, tcontract 0.9, cpueinsum 0.9, tlinalg 0.8 | `2952d9c7d9d1` | 2026-10-30 03:46:07 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2320 | fix(linalg): one rank-revealing complete-pivoting LU for both CPU builds (#2319) | `5563c2d6001a` | 2026-10-30 04:28:10 | shinaoka | squash | comment@head (shinaoka) | — | no | #2319 (closed) | member |
| #2329 | fix(linalg): det/slogdet reject non-square input; restore the refused CUDA allocation regression | `feaf32b3f564` | 2026-10-30 04:45:50 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2330 | deps: pin the CUDA runtime and kernels to their 0.1.0 crates.io releases | `30ddd3989939` | 2026-10-30 05:35:09 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2331 | release: prepare v0.8.0 | `a9f494cc4679` | 2026-10-30 05:55:56 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2332 | perf(sparse): build the matmul plan from right entries grouped by contracted index | `8fbd65b63baf` | 2026-10-30 06:16:39 | shinaoka | squash | comment@head (shinaoka) | — | no | #2278 (closed) | member |
| #2336 | test(gpu): cover post-download host reservation refusal | `5fed24133b98` | 2026-10-30 22:58:33 | shinaoka | squash | comment@head (shinaoka) | — | no | #2335 (closed) | member |
| #2347 | ci: guard against handwritten contraction kernels | `da5f4ddea484` | 2026-10-31 01:32:55 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2344 | Remove unused XLA layout conversion helpers | `efa4d63ccd03` | 2026-10-31 01:33:05 | shinaoka | squash | comment@head (shinaoka) | — | no | #2341 (closed) | member |
| #2345 | docs: align API, CPU threading, provider and sync statements | `1d82cc6fd3ea` | 2026-10-31 03:55:47 | shinaoka | squash | none | — | no | #2338 (closed) | member |
| #2346 | docs: correct stale GPU backend and workspace guidance | `b4552399e122` | 2026-10-31 04:26:51 | shinaoka | squash | none | — | no | #2337 (closed) | member |
| #2352 | refactor(internal-ops): retire the graph AD emitter, keep the primitive rule vocabulary | `e04e77d63589` | 2026-10-31 06:36:33 | shinaoka | squash | none | — | no | #2339 (closed) | member |
| #2353 | fix(cuda): accept real dot conjugation and clarify destination rank limit | `7b4297f1b76b` | 2026-10-31 09:04:03 | shinaoka | squash | comment@head (shinaoka) | — | no | #2348 (closed) | member |
| #2354 | fix(ad): remove retired semantic switch and reject missing backward gradients | `4249dda9eec3` | 2026-10-31 09:05:41 | shinaoka | squash | comment@head (shinaoka) | — | no | #2340 (closed) | member |
| #2355 | fix(cuda): restore copies into high-rank destination views | `f6c3fd6384c0` | 2026-10-31 10:18:06 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2356 | docs: make the current CUDA implementation authoritative | `2f7aedafda5f` | 2026-10-31 12:00:48 | shinaoka | squash | none | — | no | — | member |
| #2358 | feat(cpu): public CpuEngine::with_exec entry (#2357) | `14a7477881f9` | 2026-10-31 14:22:48 | Ryo-wtnb11 | merge | none | — | no | #2357 (closed) | member |
| #2360 | fix(linalg): count NaN entries in the zero-order norm (#2359) | `c15dfcf0ea52` | 2026-10-31 17:47:42 | shinaoka | squash | none | — | no | #2359 (closed) | member |
| #2362 | docs(linalg): specify ord = 0 for NaN, signed zero and infinities (#2361) | `bdd2ace78a3f` | 2026-10-31 21:36:42 | shinaoka | squash | none | — | no | — | member |
| #2363 | Fix CUDA-resident einsum ownership copies | `fffa373ce43b` | 2026-10-31 23:59:10 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2366 | deps: move the CPU stack to threadteam 0.3 / strided 0.10 (tlinalg 0.8.1 unblocks) | `dcbd763e8588` | 2026-11-01 13:41:57 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2365 | fft: n-dimensional transforms (fftn/ifftn/rfftn/irfftn) over multiple axes | `698c665ff922` | 2026-11-01 14:11:06 | shinaoka | squash | none | — | no | #2364 (closed) | member |
| #2370 | docs(tenferro-tensor): StridedSliceSpec endpoints are ascending-then-reverse, not ndarray's | `7f50695100f9` | 2026-11-01 17:39:54 | shinaoka | squash | none | — | no | #2369 (closed) | member |
| #2371 | ci(policy): skip the paid GPU lane for rustdoc-only .rs diffs | `d97d604176ba` | 2026-11-01 18:30:20 | shinaoka | squash | none | — | no | — | member |
| #2326 | perf(cpu): c64 contraction uses faer at a thread budget of one (#2324 C, t4a#1040) | `ac9153aa419c` | 2026-11-01 20:59:41 | shinaoka | merge | comment@head (shinaoka) | — | no | — | member |
| #2373 | test(cpu): bound the c64 route comparison by real ULP distance, not a relative tolerance | `a0305b4dae7c` | 2026-11-01 21:39:51 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2375 | docs: drop the remaining WebGPU, Metal and Apple shared claims from user-facing pages | `b9a1514a43f8` | 2026-11-01 21:47:42 | shinaoka | squash | none | — | no | #2374 (closed) | member |
| #2378 | perf(gpu): contract a compact dot operand where it lies (batched matmul 43.4 -> 15.5 ms) | `58fff234db9a` | 2026-11-02 01:07:06 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2385 | release: complete the v0.9.0 notes for the threadteam 0.3 train | `4dca4abc381e` | 2026-11-02 03:27:23 | shinaoka | squash | none | — | no | — | member |
| #2386 | fix(ci): markdown under docs/ is prose, not code (#2376) | `422ab654119d` | 2026-11-02 11:08:30 | shinaoka | squash | none | — | no | #2376 (closed) | member |
| #2388 | feat(tenferro-linalg): publish the eig eigenvector normalization (#2387) | `65d199f0b726` | 2026-11-02 12:07:47 | shinaoka | squash | none | — | no | — | member |
| #2392 | ci(gpu): name the validated archive in the test-inventory audit (#2390) | `279b5ce4a7f1` | 2026-11-02 12:48:02 | shinaoka | squash | none | — | no | #2390 (closed) | member |
| #2393 | ci(gpu): skip gate publication when the run has no PR head (#2391) | `5742f9cefef3` | 2026-11-02 13:09:29 | shinaoka | squash | none | — | no | #2391 (closed) | member |
| #2395 | perf(gpu): stop paying per-call host churn in the linalg AD path (#2382) | `a9a080c09aa1` | 2026-11-02 14:01:11 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2397 | perf(gpu): coalesce a single-domain scheduled run's submission (#2396) | `1f391a6fa495` | 2026-11-02 16:17:32 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2398 | perf(gpu): a device-scaled allocation-pool budget (#2381) | `938a3a413c87` | 2026-11-02 17:07:37 | shinaoka | squash | none | — | no | — | member |
| #2400 | docs(runtime): state the integer-division contract that inference implements (#2399) | `c92d2e8c186c` | 2026-11-02 18:16:41 | shinaoka | squash | none | — | no | — | member |
| #2405 | docs(tutorial): drop the removed Apple shared-allocation instructions (#2403) | `c8a55a5acff9` | 2026-11-02 21:27:44 | shinaoka | squash | none | — | no | #2403 (closed) | member |
| #2404 | scripts/ci: add a deterministic twin-path check | `f1026eb314fd` | 2026-11-02 21:46:22 | shinaoka | squash | none | — | no | — | member |
| #2407 | fix(gpu): probe CUDA before engine construction (#2401) | `842564991a9a` | 2026-11-02 21:58:04 | shinaoka | squash | none | — | no | — | member |
| #2410 | fix(gpu): finish the #2401 probe sweep in the second CUDA example | `d07130fc4418` | 2026-11-02 22:42:13 | shinaoka | squash | none | — | no | — | member |
| #2414 | fix(gpu): load cusolverDnXsyevBatched optionally, not with `?` (#2413) | `a000e5c4929d` | 2026-11-02 23:59:44 | shinaoka | squash | none | — | no | #2413 (closed) | member |
| #2415 | perf(cpu): c64 faer bound follows the host class and the thread budget (#2324 C, tcontract-rs#156) | `5f34102f9b5b` | 2026-11-03 04:09:00 | shinaoka | squash | none | — | no | — | member |
| #2416 | perf(cpu): thin Complex64 products take tcontract's plan on an Accelerate link (#1099) | `bdde3f2b6e82` | 2026-11-03 05:37:07 | shinaoka | squash | none | — | no | — | member |
| #2418 | docs(design): TracedTensor as a typed layer over TraceContext (#2417) | `096c0ed7a843` | 2026-11-03 08:36:50 | shinaoka | squash | none | — | no | — | member |
| #2420 | ci(gpu): run tenferro-einsum's CUDA tests in the GPU lane (#2379) | `69d7696dbd7a` | 2026-11-03 09:17:23 | shinaoka | squash | comment@head (shinaoka) | — | no | #2379 (closed) | member |
| #2421 | perf(ad): record eager semantic applications instead of traced graph fragments (#2417 P1) | `aa243320a8e2` | 2026-11-03 10:17:42 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2425 | docs: replace the copied unit-test rule section with the shared pointer | `b5fe1a3714a2` | 2026-11-03 12:27:58 | shinaoka | squash | none | — | no | — | member |
| #2426 | fix(gpu): refuse sizes the 32-bit cuBLAS entry points cannot take (#2424 fix 1, 3) | `4c5b33d06479` | 2026-11-03 13:09:03 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2428 | fix(fft): reject zero extents in traced shape inference like the concrete path (#2427) | `67cf68f5dae3` | 2026-11-03 18:17:32 | shinaoka | squash | none | — | no | #2427 (closed) | member |
| #2433 | deps(gpu): pin t4a-cuda-kernels 0.1.1 (widened split-reduction combine, #2406) | `75eed022d7d9` | 2026-11-03 21:23:02 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2435 | docs: audit duplicated and redundant code on main (read-only) | `c5fa159674fd` | 2026-11-03 23:11:57 | shinaoka | squash | none | — | no | — | member |
| #2432 | feat(runtime): TracedTensor as a typed op layer over TraceContext (#2417 P2) | `a91bfcbaa602` | 2026-11-03 23:19:09 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2436 | perf(gpu): reuse one pinned staging buffer for downloads (f64 cholesky 2.56 -> 0.34 ms) | `0e20e3285d24` | 2026-11-04 00:47:22 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2437 | revert: TracedTensor typed op layer (#2432) — independent review found 2 BLOCKERs and 43 deleted tests | `8165d5d0587c` | 2026-11-04 00:53:52 | shinaoka | squash | none | — | no | — | member |
| #2439 | reland: P2 with every independent-review finding fixed (#2432, #2439) | `721575f5dd40` | 2026-11-04 04:20:19 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2438 | test(runtime): restore the 27 test contracts #2432 deleted or orphaned | `e97466f06380` | 2026-11-04 04:56:27 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2445 | perf(gpu): bound, clear and account the pinned download staging (#2440) | `dc8debc7796f` | 2026-11-04 04:57:26 | shinaoka | squash | comment@head (shinaoka) | — | no | #2440 (closed) | member |
| #2444 | fix(runtime): keep unproved extents out of the traced shape cache | `c1207af078bd` | 2026-11-04 05:19:24 | shinaoka | squash | none | — | no | — | member |
| #2446 | docs(design): describe what finish actually returns | `432321f53120` | 2026-11-04 05:36:55 | shinaoka | squash | none | — | no | — | member |
| #2447 | test(linalg): record aarch64 CPU linalg allocation ceilings | `6bcd27e1b46a` | 2026-11-04 05:50:07 | shinaoka | squash | none | — | no | — | member |
| #2449 | fix(runtime): refuse an extension extent that resolves to zero at preparation (#2434) | `9c031113e6d6` | 2026-11-04 08:48:49 | shinaoka | squash | none | — | no | #2434 (closed) | member |
| #2450 | deps: t4a-faer 0.28.2 (fork gemm with the did_pack_lhs sizing fix) | `7bf1895d4208` | 2026-11-04 09:41:27 | shinaoka | squash | none | — | no | — | member |
| #2452 | fix(runtime): refuse a resolved zero extent only on an axis the op derives | `e154d5e1d16e` | 2026-11-04 09:55:44 | shinaoka | squash | none | — | no | — | member |
| #2456 | test(cpu): bound the analytic replay comparison in ulp, not in exact bits (#2451) | `0a4ebcf1d169` | 2026-11-04 13:45:48 | shinaoka | squash | none | — | no | #2451 (closed) | member |
| #2459 | docs(gpu): state the post-#2413 cuSOLVER optional-symbol contract | `6aef88152ec2` | 2026-11-04 21:34:29 | shinaoka | squash | none | — | no | — | member |
| #2460 | docs(linalg): note the per-matrix fallback in EighDriver::Auto | `e39b7f89e4ec` | 2026-11-04 21:48:26 | shinaoka | squash | none | — | no | — | member |
| #2461 | fix(runtime): drop the runtime-only zero-extent rule for extension outputs (#2449) | `0c498b00821d` | 2026-11-05 00:47:13 | shinaoka | squash | none | — | no | — | member |
| #2464 | deps: threadteam 0.4.0, which places the team by default | `fd5fc73de6e9` | 2026-11-05 18:30:17 | shinaoka | squash | none | — | no | — | member |
| #2465 | chore: low severity leftovers from #2342 (interop guide faer version) | `b33339c35cf6` | 2026-11-06 02:56:17 | shinaoka | squash | none | — | no | — | member |
| #2468 | test(runtime): make two allocation gates host-independent (#2422) | `96a0ac28e952` | 2026-11-06 03:25:15 | shinaoka | squash | none | — | no | #2422 (closed) | member |
| #2469 | docs: remove the dead cpu-faer feature alias (#2308) | `0f3114923e47` | 2026-11-06 03:40:07 | shinaoka | squash | none | — | no | — | member |
| #2467 | perf(gpu): default the kernel artifact cache to a per-user directory (#2455) | `a805462ce3d5` | 2026-11-06 03:40:46 | shinaoka | squash | none | — | no | #2455 (closed) | member |
| #2470 | chore(gpu): remove the unused rocm feature plumbing (#2310) | `a47f53167850` | 2026-11-06 03:59:49 | shinaoka | squash | none | — | no | — | member |
| #2466 | test(runtime): key the contraction allocation budgets on the arch (#2442) | `2dfc7ca21021` | 2026-11-06 04:16:02 | shinaoka | squash | none | — | no | — | member |
| #2472 | test(linalg): attribute the aarch64 faer allocation surplus to t4a-gemm-common (#2448) | `baa1cf4b088f` | 2026-11-06 23:10:16 | shinaoka | squash | none | — | no | — | member |
| #2473 | fix(runtime): never turn a program input position into a SymDim tensor id (#2443) | `f46ee47991f2` | 2026-11-06 23:56:47 | shinaoka | squash | none | — | no | #2443 (closed) | member |
| #2478 | docs(capability): state the backend descriptor as a declaration, not a gate | `fa9939c21612` | 2026-11-07 00:35:08 | shinaoka | squash | none | — | no | — | member |
| #2479 | docs(runtime): scope the SymDim identity claim to the paths that hold it | `b89f347a5a81` | 2026-11-07 00:37:54 | shinaoka | squash | none | — | no | — | member |
| #2474 | perf(gpu): one wait, no squeeze copy, no zero fill per CUDA reduction (#2406) | `d14ee2132d2b` | 2026-11-07 01:09:25 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2480 | feat(linalg): publish the tlinalg error mapping; document the BLAS lane boundary | `d510b61b5efa` | 2026-11-07 02:42:54 | shinaoka | squash | none | — | no | — | member |
| #2482 | ci(gpu-gate): only count check runs published for this commit | `c13fc4eacac2` | 2026-11-07 04:22:08 | shinaoka | squash | none | — | no | — | member |
| #2481 | feat(linalg): borrowed-Exec factorization entries with typed outputs (#2462) | `d4cba68bac30` | 2026-11-07 05:11:51 | shinaoka | squash | none | — | no | — | member |
| #2487 | docs(design): API consolidation policy (rules, withdrawals, order) | `456fb3c93898` | 2026-11-07 06:41:10 | shinaoka | squash | none | — | no | — | member |
| #2490 | fix(tensor): answer an external payload's view request with None (#2486) | `44ee957b6c63` | 2026-11-07 07:42:36 | shinaoka | squash | none | — | no | #2486 (closed) | member |
| #2493 | refactor: retire smallvec from the workspace (tinyvec everywhere it fit) | `2bed6a8137c9` | 2026-11-07 07:52:37 | shinaoka | squash | none | — | no | — | member |
| #2494 | chore: pin the threadteam 0.5 line (128 E0308 -> 0) and give the spectrum its real type | `50b76e8f936f` | 2026-11-07 08:32:17 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2495 | docs(changelog): record the threadteam 0.5 pin as the breaking change it is | `0d6aec7286c0` | 2026-11-07 08:56:15 | shinaoka | squash | none | — | no | — | member |
| #2497 | refactor(tensor): only the Dynamic union can relabel its placement | `bd4f8c87b646` | 2026-11-07 09:47:46 | shinaoka | squash | none | — | no | — | member |
| #2498 | refactor(cpu): narrow CPU operands to Host once and delete ensure_host_tensor | `3dcacb7e3656` | 2026-11-07 10:15:01 | shinaoka | squash | none | — | no | — | member |
| #2500 | refactor(tensor): narrow write targets to Host once with try_mut_host | `9a850b061554` | 2026-11-07 10:51:51 | shinaoka | squash | none | — | no | #2499 (closed) | member |
| #2501 | ci(review): review fork PRs instead of refusing them | `59fe15e78393` | 2026-11-07 13:09:15 | shinaoka | squash | none | — | no | — | member |
| #2502 | ci(review): only trusted authors get the automatic review on a fork | `b217a86e5da5` | 2026-11-07 13:44:23 | shinaoka | squash | none | — | no | — | member |
| #2504 | fix: empty-axis reduction identities, differentiable rem, a calibrated allocation gate, one assertion sentence (#2453 #2454 #2476 #2492) | `8b39806011b7` | 2026-11-07 14:31:36 | shinaoka | merge | none | — | no | #2453 (closed), #2454 (closed), #2476 (closed), #2492 (closed) | member |
| #2506 | fix(linalg): validate borrowed-view strides before the empty shortcut, and scope the pool guarantee (#2505) | `90aa68c6bec7` | 2026-11-07 16:03:58 | shinaoka | squash | none | — | no | #2505 (closed) | member |
| #2507 | refactor(tensor)!: one host/device predicate and one mutable-layout rule | `d73cde8844c5` | 2026-11-07 17:05:29 | shinaoka | squash | none | — | no | #2484 (closed) | member |
| #2508 | refactor(linalg): one capability lookup and a pinned linalg error contract (#2483) | `e2a2e52b1ea1` | 2026-11-07 17:41:20 | shinaoka | squash | none | — | no | — | member |
| #2509 | fix(review): hunk-aware diff parser and a head-bound review waiver | `c648e419b569` | 2026-11-07 19:16:33 | shinaoka | squash | none | — | no | — | member |
| #2512 | fix(review): read git's octal path quoting as bytes, not JSON | `af8bead0f818` | 2026-11-07 19:57:50 | shinaoka | squash | none | — | no | — | member |
| #2511 | fix(review-gate): let a fork PR reach the deterministic verdict | `ffd352bdb9f9` | 2026-11-07 20:06:58 | shinaoka | squash | none | — | no | #2510 (closed) | member |
| #2513 | ci(policy): classify the review gate's Python scripts as the CI lane | `d2dc0fc11bfc` | 2026-11-07 20:19:15 | shinaoka | squash | none | — | no | — | member |
| #2514 | ci: run the review-gate python tests in the ci-config job | `adcbfacc670f` | 2026-11-07 20:19:18 | shinaoka | squash | none | — | no | — | member |
| #2515 | fix(ci): read changed paths from the merge base (#2514) | `59a869a825d0` | 2026-11-07 20:35:48 | shinaoka | squash | none | — | no | — | member |
| #2517 | refactor(linalg): name algorithm families, keep faer predicates provider-side | `f44d0e6764d6` | 2026-11-07 21:18:53 | shinaoka | squash | none | — | no | — | member |
| #2518 | docs(readme): follow the published 0.10 crates in the dependency snippets | `9926136dc8e6` | 2026-11-07 21:23:18 | shinaoka | squash | none | — | no | — | member |
| #2520 | test(linalg): re-measure the aarch64 allocation ceilings after t4a-gemm-common 0.20.4 (#2519) | `ac2993b42a50` | 2026-11-07 22:51:00 | shinaoka | squash | none | — | no | #2519 (closed) | member |
| #2521 | deps: move to t4a-faer 0.33 / tcontract-exec 0.12 / tlinalg 0.11 / cpueinsum 0.12 | `32a4e98c12f9` | 2026-11-08 07:02:47 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2523 | docs(spec): own the bitwise-reproducibility contract (#2522) | `a09c8d724dfd` | 2026-11-08 08:58:05 | shinaoka | squash | none | — | no | #2522 (closed) | member |
| #2527 | ci: require a verification section in the description | `aee982cbfee6` | 2026-11-08 11:09:45 | shinaoka | squash | none | — | no | — | member |
| #2526 | fix(cpu): a serial native c64 contraction takes faer on every host class (#2524) | `2e067c5988ca` | 2026-11-08 11:56:10 | shinaoka | squash | comment@head (shinaoka) | — | no | #2524 (closed) | member |
| #2531 | feat(linalg,fft): trace both families on TraceContext (#2525) | `a3ad7a48062d` | 2026-11-08 14:51:07 | shinaoka | squash | none | — | no | — | member |
| #2534 | deps: pin t4a-cuda-kernels to its 0.1.2 crates.io release | `739b21cca4ae` | 2026-11-08 22:05:31 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2537 | docs(design): refresh the traced-over-trace-context inventory for the P3 traits (#2532) | `6b4377d76dca` | 2026-11-08 22:34:40 | shinaoka | squash | none | — | no | #2532 (closed) | member |
| #2536 | release: 0.11.0 (main's 47-commit tree under the 0.10.0 version string) | `cef3746f1b58` | 2026-11-08 22:36:31 | shinaoka | squash | none | — | no | — | member |
| #2538 | fix(ext): regenerate ext/sparse and ext/tropical locks for the 0.11.0 train | `186d88e8682a` | 2026-11-08 22:59:48 | shinaoka | squash | none | — | no | — | member |
| #2539 | fix(docs): follow the published 0.11 crates, and correct three 0.11.0 changelog claims | `bf3559ce12e3` | 2026-11-08 23:50:22 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2541 | docs(release): add release notes for v0.10.0 and v0.11.0 | `686ba5cfa1bd` | 2026-11-09 01:53:03 | shinaoka | squash | none | — | no | #2540 (closed) | member |
| #2543 | docs(linalg): name the linked tlinalg build, not the stale 0.9 | `38660fbbebc0` | 2026-11-09 05:37:56 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2542 | docs(agents): point the compute skill and llms index at the dense library t4a-faer | `55e6a8c06952` | 2026-11-09 05:59:01 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2545 | docs(interop): explain the faer/threadteam boundary by resolved version | `ad281831f94a` | 2026-11-09 06:30:39 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2550 | docs(release): note the CUDA pool release threshold change in v0.11.0 | `a47874491b18` | 2026-11-09 14:26:25 | shinaoka | squash | comment@head (shinaoka) | — | no | #2547 (closed) | member |
| #2549 | perf(gpu): fuse CUDA softplus into one launch (#2530) | `c7c510ec1d94` | 2026-11-09 15:35:50 | shinaoka | squash | comment@head (shinaoka) | — | no | #2530 (closed) | member |
| #2551 | perf(gpu): select the catalogue's tiled transpose for materialized views | `4e4f57477676` | 2026-11-09 18:33:02 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2556 | refactor(internal-ops,gpu)!: retire the seven unused U02 internal pub items (#2546) | `e4dfa2f4ef30` | 2026-11-09 19:28:34 | shinaoka | squash | comment@head (shinaoka) | — | no | #2546 (closed) | member |
| #2558 | fix(einsum): broadcast a singleton contracting extent on the traced surface (#2554) | `b373b3f5d419` | 2026-11-09 22:13:46 | shinaoka | squash | comment@head (shinaoka) | — | no | #2554 (closed) | member |
| #2559 | test(einsum): pin the numerical VJP of a singleton-broadcast einsum (#2557) | `62b9f7b85029` | 2026-11-10 04:26:02 | shinaoka | squash | comment@head (shinaoka) | — | no | #2557 (closed) | member |
| #2561 | docs(design): amend R3 and add R8 — the materialization policy is a per-invocation value | `d49c7b5f7b4a` | 2026-11-10 06:01:45 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2560 | fix(gpu): bound the persistent kernel artifact cache by default (#2475) | `f3ff2f8f185e` | 2026-11-10 06:22:25 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2562 | fix(linalg): run vendor BLAS/LAPACK calls on the team leader's full CPU set (#2553) | `cb27284d6197` | 2026-11-10 07:09:08 | shinaoka | merge | comment@head (shinaoka) | — | no | #2553 (closed) | member |
| #2564 | Reuse fixed core ops in the linalg semantic linear transpose (#2429) | `5a2e0153b202` | 2026-11-10 08:39:03 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2567 | docs: point CONTRIBUTING.md at the unified contribution policy | `c020bfb3eafc` | 2026-11-10 10:40:39 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2569 | docs(design): withdraw R8 and the materialization permission in R3 | `eb6b8ce9d168` | 2026-11-10 10:55:23 | shinaoka | squash | none | — | no | — | member |
| #2572 | docs(design): publish the illustrated #2552 API grammar proposal | `fc2f0426b5d4` | 2026-11-10 11:09:53 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2570 | fix(ci): see every CI GPU gate check run, not just the latest | `055ccc69be88` | 2026-11-10 11:13:43 | shinaoka | squash | comment@head (shinaoka) | — | no | #2571 (closed) | member |
| #2573 | docs(design): require the rule files to be rewritten with the #2552 grammar change | `90348dc00a67` | 2026-11-10 11:16:06 | shinaoka | squash | none | — | no | — | member |
| #2568 | Apply accumulation operand conjugation on the non-dot einsum paths (#2565) | `ddab7033a737` | 2026-11-10 11:20:39 | shinaoka | squash | comment@head (shinaoka) | — | no | #2565 (closed) | member |
| #2566 | cpu/linalg: drop the duplicated paths left by the threadteam migration (#2308 items 1-2) | `af62db6a87a0` | 2026-11-10 11:32:42 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2574 | ci(oracle): report failing case IDs and close the nightly issue on recovery | `b353c52f66d7` | 2026-11-10 12:10:54 | shinaoka | squash | comment@head (shinaoka) | — | no | #2282 (closed) | member |
| #2575 | docs(linalg): correct the #2429 QR VJP census comment | `72aa67bb34c4` | 2026-11-10 12:11:20 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2576 | docs(design): implementation instructions for the #2552 API grammar | `2202b05b9c27` | 2026-11-10 12:11:50 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2577 | ci(oracle): refuse ambiguous trackers, relate recovery to the tracked failure (#2282 follow-up) | `64f6d6521d04` | 2026-11-10 12:54:30 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2578 | linalg(ad): refuse rectangular input for full-pivot LU differentiation (#2488 part B) | `59ffcd8c1565` | 2026-11-10 14:01:52 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2579 | refactor(gpu): decide the documented tenferro_gpu::cuda surface (#2298) | `020d6911cb39` | 2026-11-10 14:22:17 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2581 | perf(gpu): merge axes and reorder destinations so CUDA permutations reach the tiled transpose (#2528) | `217c542d35ef` | 2026-11-10 20:22:07 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2582 | docs(gpu): say where the IQR column comes from (#2581 follow-up) | `2156086cbb4a` | 2026-11-10 20:43:56 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2586 | docs(linalg): say that HVP through eigh drops degenerate-pair terms (#2563) | `2f128f188254` | 2026-11-11 01:23:55 | shinaoka | squash | none | — | no | — | member |
| #2584 | fix(linalg): refuse rank-deficient A in eager lstsq (#2583) | `313bc937f4aa` | 2026-11-11 01:23:59 | shinaoka | squash | none | — | no | — | member |
| #2585 | fix(ad): ResidualSpec covers every arity it declares; dispatch the checked-access error tests | `3d03ba23a32f` | 2026-11-11 01:42:30 | shinaoka | squash | none | — | no | — | member |
| #2588 | fix(cpu): move the extension store on take and cover it in engine-wide cache controls (#2587) | `507a8fab264d` | 2026-11-11 13:20:51 | Ryo-wtnb11 | merge | none | — | no | #2587 (closed) | member |
| #2589 | docs: promote Ryo Watanabe to maintainer | `ed31691ac6b1` | 2026-11-11 13:21:38 | shinaoka | squash | none | — | no | — | member |
| #2592 | feat(cpu): expose CpuEngine::dispatch_costs for pre-token width decisions (#2590) | `4ccfe05dc986` | 2026-11-11 18:42:11 | Ryo-wtnb11 | merge | none | — | no | #2590 (closed) | member |
| #2580 | API grammar 0.12: one call grammar for linalg, einsum, FFT and core (#2552) | `8b883fa98756` | 2026-11-11 21:57:29 | shinaoka | merge | none | — | no | — | member |
| #2596 | Add a token-free guarded scope CpuEngine::with_guard | `a4dc6790a193` | 2026-11-12 03:21:51 | Ryo-wtnb11 | merge | APPROVED@head (shinaoka) | — | no | #2591 (closed) | member |
| #2595 | fix(einsum): fold `EinsumOptimize::False` left to right instead of contracting pairs of untouched operands | `b9ec5b6460da` | 2026-11-12 04:20:44 | shinaoka | squash | none | — | no | — | member |
| #2598 | test(tensor): fix storage UI test with rust-src installed | `aadba50705b6` | 2026-11-12 05:32:29 | terasakisatoshi | squash | comment@head (chatgpt-codex-connector) | — | no | — | member |
| #2600 | fix(runtime): fold Concatenate dtype over every input (#2599) | `d9bb01723164` | 2026-11-12 08:47:57 | shinaoka | squash | none | — | no | #2599 (closed) | member |
| #2594 | perf(cuda): stop zero-filling the elementwise destination (#2529) | `e6299d541b1d` | 2026-11-13 00:20:43 | shinaoka | squash | none | — | no | #2529 (closed) | member |
| #2604 | fix: Rust 1.100 baseline for main (clippy needless_bool, trybuild expectation) | `e4e24af8f59e` | 2026-11-13 02:29:20 | shinaoka | squash | none | — | no | — | member |
| #2603 | feat(ad)!: eager AD, value and leaf entry points take EagerSession as receiver (#2602) | `3acc4f00fa49` | 2026-11-13 05:05:47 | shinaoka | merge | comment@head (shinaoka) | — | no | #2602 (closed) | member |
| #2593 | docs: accept external pull requests; document the fork CI approval policy | `a7685debb840` | 2026-11-13 17:19:47 | shinaoka | squash | none | — | no | — | member |
| #2606 | fix(einsum): normalize tensordot axes with the shared helper (#2605) | `be356ad1ef7e` | 2026-11-13 17:51:06 | shinaoka | squash | none | — | no | #2605 (closed) | member |
| #2610 | ci(gpu): build the CUDA tutorial without the native feature | `b77d4f002fac` | 2026-11-14 01:34:37 | shinaoka | squash | none | — | yes: deepseek-v4.1-flash | — | member |
| #2614 | docs: drop stale CubeCL provenance and mark the CubeCL pin record superseded | `cb1b4d0c3722` | 2026-11-14 12:22:41 | shinaoka | squash | none | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2609 | feat(cpu)!: drop the vendor BLAS/LAPACK providers (#2608) | `e1f329b1540f` | 2026-11-14 13:05:06 | shinaoka | squash | comment@head (shinaoka) | — | yes: opencode-go/deepseek-v4.1-flash | — | member |
| #2617 | feat(mpi): add a blocking point-to-point transport adapter for host tensors | `03941c1d7458` | 2026-11-14 13:50:45 | shinaoka | squash | comment@head (shinaoka) | — | yes: opencode-go/deepseek-v4.1-flash | #2612 (closed) | member |
| #2618 | feat(gpu): admit shared allocation domains at the CPU read boundary (#2402 U1) | `83fe982dfd77` | 2026-11-14 14:05:03 | shinaoka | squash | comment@head (shinaoka) | — | yes: commandcode/deepseek/deepseek-v4.1-flash | — | member |
| #2619 | capability: hold the descriptor to the engines and generate the guide table (#2477) | `fff6080d819e` | 2026-11-14 18:04:53 | shinaoka | squash | comment@head (shinaoka) | — | yes: opencode-go/deepseek-v4.1-flash | #2477 (closed) | member |
| #2615 | feat(hdf5): optional tenferro-hdf5 payload adapter for TypedTensor and Tensor (#2611) | `9df204e7b772` | 2026-11-14 19:08:35 | shinaoka | squash | comment@head (shinaoka) | — | yes: opencode-go/deepseek-v4.1-flash | #2611 (closed) | member |
| #2621 | refactor(ext): move optional adapters into the workspace | `a6ca543e79cf` | 2026-11-14 23:42:12 | shinaoka | squash | comment@head (shinaoka) | — | yes: opencode-go/deepseek-v4.1-flash | — | member |
| #2622 | feat(linalg): make the CUDA eigh batch policy explicit | `8a05e29c3d16` | 2026-11-15 04:34:01 | shinaoka | squash | comment@head (shinaoka) | — | yes: claude-opus-4-6-thinking | — | member |
| #2627 | docs(linalg): state the ord = 0 NaN contract on the public norm surface (#2626) | `28417dfc64bc` | 2026-11-15 22:47:03 | shinaoka | squash | none | — | yes: deepseek/deepseek-v4.1-flash | — | member |
| #2629 | release: 0.12.0 — make main an unpublished 0.12.0 tree (#2620) | `35bc49d560d5` | 2026-11-16 04:04:02 | shinaoka | squash | comment@head (shinaoka) | — | yes: opencode-go/deepseek-v4.1-flash | #2620 (closed) | member |
| #2630 | fix(validation): one duplicate-axis payload on the concrete, eager and traced surfaces (#2601) | `2a0831371244` | 2026-11-16 05:19:57 | shinaoka | squash | comment@head (shinaoka) | — | yes: opencode-go/deepseek-v4.1-flash | #2601 (closed) | member |
| #2631 | Move samples/kdv-pinn to tenferro-examples; add a running traced-AD test | `0f739a27f7d1` | 2026-11-16 14:35:28 | MartinMikkelsen | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | #2628 (closed) | member |
| #2613 | feat(tensor): cast_read hook and one Convert read path (#2223) | `a76f2f2ee6f3` | 2026-11-16 19:45:43 | shinaoka | squash | comment@head (shinaoka) | — | yes: opencode-go/deepseek-v4.1-flash | — | member |
| #2623 | feat(metal): U4 slice 1 — engine, shared domain and elementwise family (#2402) | `aebe8cb32aaa` | 2026-11-17 02:19:02 | shinaoka | squash | comment@head (shinaoka) | — | yes: deepseek/deepseek-v4.1-flash (tenferro-worker) | — | member |
| #2640 | perf(cuda): one pass per contiguous run in reduce_axes (#2625) | `ce9125d0cff4` | 2026-11-17 06:10:34 | shinaoka | squash | comment@head (shinaoka) | — | yes: commandcode/deepseek/deepseek-v4.1-flash | #2625 (closed) | member |
| #2639 | perf(gpu): materialize wide CUDA permutations through cuTENSOR (#2528) | `cd268ffc2d21` | 2026-11-17 07:02:56 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2641 | chore: keep ad-hoc markdown out of the repository root | `3228ff620c89` | 2026-11-17 20:13:09 | shinaoka | squash | none | — | no | — | member |
| #2645 | fix(runtime): keep analysis Max extents flat on deep reverse-mode graphs (#2643) | `619f3f905c64` | 2026-11-17 23:57:41 | SamuelBadr | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | #2643 (closed) | member |
| #2646 | feat(fft): AD rules for rfft, irfft and real-input fft (#2644) | `856db9f31057` | 2026-11-17 23:58:16 | SamuelBadr | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | #2644 (closed) | member |
| #2649 | fix: differentiate through an FFT in the middle of a chain (#2647, #2648) | `e5cc83097cbb` | 2026-11-18 06:20:58 | shinaoka | squash | comment@head (shinaoka) | — | yes: opencode-go/deepseek-v4.1-flash | #2647 (closed), #2648 (closed) | member |
| #2650 | ci(gpu): classify the deep_reverse_mode_prepare test as host | `8127d0d75ef9` | 2026-11-18 06:40:55 | shinaoka | squash | none | — | yes: opencode-go/deepseek-v4.1-flash | — | member |
| #2658 | fix(tensor): empty slice views ignore the accumulated offset (#2657) | `bd7fb8aa1a71` | 2026-11-18 19:20:18 | shinaoka | squash | none | — | yes: deepseek/deepseek-v4.1-flash | #2657 (closed) | member |
| #2661 | docs: show the tenferro logo at the top of the README | `483681ccf805` | 2026-11-18 23:37:36 | shinaoka | squash | none | — | yes: claude-opus-5-5 | #2660 (closed) | member |
| #2662 | test(ad): pin empty-fold sum/prod tangents on eager and traced surfaces (#2659) | `d48982d37933` | 2026-11-18 23:58:46 | shinaoka | squash | none | — | yes: deepseek/deepseek-v4.1-flash | #2659 (closed) | member |
| #2664 | chore(api): drop the checked-in api/*.txt snapshots (#2663) | `59b1e65fe3c0` | 2026-11-19 03:18:41 | shinaoka | squash | comment@head (shinaoka) | — | yes: opencode-go/glm-5.3 | #2663 (closed) | member |
| #2669 | fix(gpu): check Metal element counts before allocation and launch (#2668) | `5ce432a3f63a` | 2026-11-19 17:57:20 | shinaoka | squash | none | — | yes: deepseek/deepseek-v4-pro | #2668 (closed) | member |
| #2665 | feat(fft): add reusable overwrite destinations for FFTs | `d650d41304f5` | 2026-11-19 20:54:07 | MartinMikkelsen | squash | comment@head (shinaoka) | — | yes: openai/GPT-6 (Codex; exact runtime model variant is not exposed in … | #2653 (closed) | member |
| #2656 | feat: `zeros`, `ones` and `full` on `Tensor`, `TraceContext` and `EagerSession` (#2642) | `51a3c2eee228` | 2026-11-19 20:54:43 | frankebel | squash | comment@head (frankebel) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2672 | fix(gpu): check Metal element_bytes byte lengths and widen the #2668 guard (#2671) | `2fe89ba6665f` | 2026-11-19 22:12:14 | shinaoka | squash | none | — | yes: deepseek/deepseek-v4.1-flash | #2671 (closed) | member |
| #2638 | perf(gpu): fused CUDA vdot_read — one cuBLAS conjugate dot (#2624) | `80ee07269e1d` | 2026-11-19 22:45:11 | shinaoka | squash | comment@head (shinaoka) | — | yes: ollama-cloud/deepseek-v4.1-flash | — | member |
| #2680 | docs(examples): bind and reuse one CPU engine in shipped examples (#2679) | `7864f6719445` | 2026-11-20 17:47:36 | shinaoka | squash | none | — | yes: deepseek/deepseek-v4.1-flash | #2679 (closed) | member |
| #2681 | docs(readme): lead with why, link tenferro-examples, refresh the architecture figure | `27c238dd60c9` | 2026-11-20 22:58:12 | shinaoka | squash | none | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2689 | refactor(runtime): retire the unused SemanticTransform API | `dda23f4b5d1f` | 2026-11-20 23:17:29 | shinaoka | squash | none | — | yes: openai/unknown | — | member |
| #2690 | proof(tensor): contracts for the contiguous mutable split (#2682) | `e1a9b2ab3deb` | 2026-11-21 02:22:02 | shinaoka | squash | comment@head (shinaoka) | — | yes: ollama-cloud/deepseek-v4.1-flash | — | member |
| #2695 | feat(fft): allocating FftExecutor transforms take any AsView input (#2687) | `00e4c9dacdaf` | 2026-11-21 11:48:25 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude | #2687 (closed) | member |
| #2699 | fix(runtime): finish concrete `cast`/`convert` routing, layout docs and tests (#2686) | `22d3c2ebb1f3` | 2026-11-21 12:02:46 | shinaoka | squash | comment@head (shinaoka) | — | yes: ollama-cloud/deepseek-v4.1-flash | — | member |
| #2698 | fix(full): one exact integer conversion and pre-allocation shape checks (#2683) | `eb5b08c66622` | 2026-11-21 14:39:58 | shinaoka | squash | none | — | yes: ollama-cloud/deepseek-v4.1-flash | #2683 (closed) | member |
| #2707 | feat(runtime): recorded sub-programs and the v2 program identity (#2691 step 1) | `c4db040073e0` | 2026-11-22 06:00:52 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2709 | proof(tensor): prove the None arm of the contiguous split (#2682) | `c13f3f107401` | 2026-11-22 09:00:40 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | #2682 (closed) | member |
| #2711 | release(tenferro): 0.13.0 | `5cfe8f635262` | 2026-11-22 10:03:20 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2710 (closed) | member |
| #2704 | feat: zero-copy elementwise output reuse (concrete + eager) and upload-free GPU scalar setup (#2701) | `16e5518d5116` | 2026-11-22 11:43:15 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2696 | audit: require one CPU stack version set before publish | `b98feef78c5e` | 2026-11-22 11:43:24 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2713 | ci(runpod): drop Tesla V100 from the cost-preferred tier | `3b3bb6dff7d0` | 2026-11-22 12:39:35 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2716 | perf(einsum): transpose an owned binary result directly (#2715) | `b80dfd52c847` | 2026-11-22 14:44:38 | shinaoka | squash | none | — | yes: ollama-cloud/deepseek-v4.1-flash | — | member |
| #2700 | deps: move the CPU stack to threadteam 0.6 (#2597) | `5df83672071f` | 2026-11-22 14:45:06 | Ryo-wtnb11 | squash | none | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2718 | fix: run the single-version check over the whole workspace and update post-#2700 docs | `c0bc0285deb5` | 2026-11-22 15:25:45 | Ryo-wtnb11 | merge | APPROVED@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2720 | feat(ext): take the autodiff and cuda capabilities from the public crates (#2694) | `a3d6bc5ef78b` | 2026-11-23 03:19:59 | shinaoka | squash | none | — | yes: `deepseek-v4.1-flash` (pi, ollama-cloud). Independent reviews of th… | — | member |
| #2722 | feat: hoist composite constants out of the per-call path (#2701) | `559dfcc06cb4` | 2026-11-23 07:20:57 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2721 | feat(gpu): read strided and broadcast operands in place on CUDA (#2701) | `1ba9f3352169` | 2026-11-23 11:49:07 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2719 | ci(gpu): run fork PRs on RunPod after a maintainer approves their head | `7724691e79e1` | 2026-11-23 13:00:15 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2725 | feat(linalg): accept rectangular input in full_piv_lu (#2488 step 1) | `0bf2aaad3080` | 2026-11-23 20:45:20 | shinaoka | squash | comment@head (shinaoka) | — | yes: Claude Opus 5.5 (`claude-opus-5-5`) | — | member |
| #2726 | ci(runpod): approve same-repo PR GPU runs by reviewed head, not author role | `574d37473d34` | 2026-11-23 22:00:27 | shinaoka | squash | comment@head (shinaoka) | — | yes: Claude Opus 5.5 (`claude-opus-5-5`) | — | member |
| #2728 | docs(readme): link the tenferro software paper and invite co-authors | `bf9bee5f75a3` | 2026-11-23 22:42:55 | shinaoka | squash | none | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2727 | fix(gpu): merge gather and concatenate operand axes before dispatch (#2708) | `97d76ee2b128` | 2026-11-24 00:00:12 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2729 | feat(random): add tenferro-random-core (#2714, step 1) | `cc2287b4f513` | 2026-11-24 02:25:41 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2717 | fix(gpu): let an explicit TENFERRO_CUDA_POOL_RELEASE_MIB exceed 4 GiB (#2706) | `68f4d1a8838b` | 2026-11-24 11:13:31 | Fanerst | squash | APPROVED@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | outside; merged by shinaoka |
| #2724 | docs(tensor): describe the relaxed source rule of reshape_view (#2688) | `5e389eee5aa8` | 2026-11-24 11:31:44 | fredriksknese | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 (body completed by the maintainer; the di… | #2688 (closed) | outside; merged by shinaoka |
| #2678 | perf(runtime): bound layout alias and conjugation metadata costs | `2bd44458b819` | 2026-11-24 12:15:30 | MartinMikkelsen | squash | APPROVED@head (shinaoka) | — | yes: openai/codex (exact runtime model identifier unavailable) | — | member |
| #2674 | feat(runtime): `GraphCompiler::compile_with_inputs`, many outputs with a fixed input order (#2642) | `c6680edfc022` | 2026-11-24 12:19:05 | frankebel | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2670 | refactor(linalg): build the traced filled constants with `zeros`, `ones` and `full` (#2642) | `f98c3145e4cb` | 2026-11-24 12:38:48 | frankebel | merge | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2730 | docs(ai): crate rules seeded from incidents (agent-rules#37) | `0d557e64724d` | 2026-11-24 13:17:03 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2677 | Add an optional runtime-loaded FFTW provider | `eb2e202b5daa` | 2026-11-25 06:15:39 | MartinMikkelsen | squash | comment@head (shinaoka) | — | yes: openai/codex (exact runtime model identifier unavailable) | #2652 (closed) | member |
| #2732 | docs(readme): tenferro as part of a whole stack | `cfb152c49c63` | 2026-11-25 13:23:54 | shinaoka | merge | none | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2734 | refactor(random): rename tenferro-random-core to cbrng (#2733) | `3a17273a214f` | 2026-11-25 22:21:51 | shinaoka | squash | none | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2736 | docs(design): native MPI handles, MPItrampoline path removed (#2735) | `798c551cc100` | 2026-11-25 23:30:12 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2737 | fix(gpu): retire an evicted cuTENSOR plan on its own event, not a stream drain (#2706) | `3f3d8195cd5a` | 2026-11-26 01:17:25 | shinaoka | squash | none | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2738 | feat(einsum): sliced einsum plan with a memory target (#2676) | `b0f5fdf26668` | 2026-11-26 01:48:39 | shinaoka | squash | none | — | yes: claude-opus-5-5 (Claude Code) | — | member |
| #2739 | feat(einsum): sampled einsum v0, ported from Feng Pan's prototype (#2675) | `1b67fb8f8606` | 2026-11-26 03:18:10 | shinaoka | squash | none | — | yes: claude-opus-5-5 (Claude Code) | — | member |
| #2741 | ci(mpi): two-rank MPI scenarios in the required PR gate — Open MPI, MPICH, runtime (#2735) | `c7f0988ecc01` | 2026-11-26 08:01:21 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2743 | ci(mpi): select and verify each arm's MPI family before building (#2735) | `b96f2263f3eb` | 2026-11-26 08:30:36 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2744 | fix(cpu): count and bound the contraction plan cache's retained bytes (#2742) | `57403e40bef6` | 2026-11-26 09:36:11 | shinaoka | squash | none | — | no | — | member |
| #2748 | ci: run macOS workspace tests only when the diff touches what the macOS profile exercises | `e608e7ec25ba` | 2026-11-26 14:21:25 | shinaoka | squash | none | — | no | — | member |
| #2749 | docs: checked-semantic-ad-residual-access design matches the code (Refs tensor4all-rs#1260) | `f02a076ba0f2` | 2026-11-26 19:21:51 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2750 | docs: correct the checked-semantic AD record against the code (Refs #1260) | `5358cbb2a244` | 2026-11-26 20:22:50 | shinaoka | squash | none | — | no | — | member |
| #2753 | test(einsum): distinct_rows, so the \|P_v\| check cannot agree with the planner (Refs #2675) | `7822f5dfd368` | 2026-11-27 00:53:19 | shinaoka | squash | none | — | no | — | member |
| #2755 | build: drop the cpueinsum/tcontract git patches; use released cpueinsum 0.13.1 | `2699f9ac4d7c` | 2026-11-27 01:21:10 | shinaoka | squash | none | — | no | — | member |
| #2747 | feat(mpi): native MPI handles, MPItrampoline deleted, C entry (#2735) | `57a6f31f308a` | 2026-11-27 01:32:00 | shinaoka | squash | none | — | yes: Claude Sonnet 5.5 (`claude-sonnet-5-5`). | — | member |
| #2758 | ci: cut Actions usage - no main-push reruns, label-gated PR macOS, main-only cache saves (Refs #2751) | `78b5f81e1ce5` | 2026-11-27 09:24:38 | shinaoka | squash | none | — | no | — | member |
| #2760 | docs(cpu): record the dtype and permuted-view fusion region boundaries (#2757) | `28b6e525406d` | 2026-11-27 09:39:11 | bschindler37 | merge | none | — | no | — | member |
| #2761 | fix(cpu-basic): do not retain one-element buffers (#2759) | `61e0a108338d` | 2026-11-27 19:03:33 | shinaoka | squash | none | — | no | — | member |
| #2765 | ci: build-time ISA rule, source gate and RUSTFLAGS guard (#2762 items 1-3) | `becc06924693` | 2026-11-28 11:15:20 | shinaoka | squash | none | — | no | — | member |
| #2768 | docs(worklog): CPU plan-cache bound and release threshold (Refs #2742) | `cca34f7c683b` | 2026-11-28 14:15:33 | shinaoka | squash | none | — | no | — | member |
| #2776 | docs(cpu): how to release the plan cache and what it holds (Refs #2742) | `c6d7b449cada` | 2026-11-28 22:31:41 | shinaoka | squash | none | — | no | — | member |
| #2794 | docs(design): eager AD overhead - two-tier eager derivatives, copy and cache-key rules (Refs #2793) | `6e8f333e72aa` | 2026-11-28 22:54:17 | shinaoka | squash | none | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2799 | docs(design): benchmark and extract AD traversal before the eager caches | `6826f346886b` | 2026-11-28 23:31:22 | shinaoka | squash | none | — | yes: openai/gpt-6 | — | member |
| #2795 | feat(gpu): CUDA pool release threshold at 90% of device, plan cache bound 128 (Closes #2777) | `2c7b84ab6677` | 2026-11-29 01:20:49 | shinaoka | squash | comment@head (shinaoka) | — | yes: claude-sonnet-5-5 | #2777 (closed) | member |
| #2800 | docs(design): reuse prepared replay for fixed-layout CPU dot fragments | `78404074de65` | 2026-11-29 01:20:59 | shinaoka | squash | none | — | yes: openai/gpt-6 | — | member |
| #2802 | docs(design): eager AD - hand-written derivative graphs per node; prepare lowers once (Refs #2793) | `bbe33d754d8c` | 2026-11-29 02:20:32 | shinaoka | squash | none | — | yes: claude-opus-5-5 | — | member |
| #2756 | feat(einsum): sampled einsum v1, gather-free — WIP, plan committed first | `493caa999ca9` | 2026-11-29 17:15:37 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2803 | feat(cpu): PreparedDot - replay a fixed-layout binary contraction on borrowed buffers (Closes #2705) | `2950f0f4bdc4` | 2026-11-29 17:45:27 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2801 | bench(ad): uncached semantic JVP/VJP baseline at 6e8f333e (#2798 phase A) | `41565c721657` | 2026-11-29 18:00:21 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2804 | perf(ad): eager copies and recording - #2778, #2779, #2781, #2780 (bundle, WIP) | `9981776dd8e8` | 2026-11-29 20:15:21 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2806 | perf(runtime): prepare lowers once; lean run entries - #2791, #2796, #2788, #2789, #2790 (bundle, WIP) | `cc661c96921e` | 2026-11-29 21:30:18 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2810 | fix(einsum): sampled gathered-pairs step runs on a device engine (#2808) | `c8b333e1fa31` | 2026-11-29 23:30:34 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2811 | perf(runtime): lean run entry, allocation-free signature match, placeholder seeds, owned reshape move - #2791, #2796, #2789, #2790 | `70b57218d79f` | 2026-11-29 23:30:49 | shinaoka | squash | none | — | no | — | member |
| #2805 | perf(ad): semantic JVP/VJP traversal on tidu::walk (#2798 phase B) | `adcc6fa0cf31` | 2026-11-30 01:45:27 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2812 | deps: take tidu 0.3.0 from crates.io | `7c8688900d82` | 2026-11-30 02:52:23 | shinaoka | squash | none | — | no | — | member |
| #2813 | bench(ad): D3 end-to-end cases, main vs 6e8f333e (Refs #2793) | `ee12a65934cf` | 2026-11-30 03:16:29 | shinaoka | squash | none | — | no | — | member |
| #2814 | perf(ad): eager backward runs one derived fragment per node variant (Refs #2797) | `9eb6db659d1d` | 2026-11-30 05:15:39 | shinaoka | squash | none | — | no | — | member |
| #2818 | bench(ad): churn case finite by construction (sin/tanh) and asserted finite (Closes #2817) | `08398ff45eae` | 2026-11-30 06:15:17 | shinaoka | squash | none | — | no | #2817 (closed) | member |
| #2820 | test(ad): variant-table lookup/lock counts per node and a CUDA run of the backward fragments (Refs #2819) | `6994dbc0f9e1` | 2026-11-30 08:00:28 | shinaoka | squash | none | — | no | — | member |
| #2821 | perf(ad): eager forward mode runs one derived JVP fragment per node variant (Refs #2786) | `339eb2f488d7` | 2026-11-30 08:34:19 | shinaoka | squash | none | — | no | — | member |
| #2823 | deps: strided 0.17 + tcontract-exec 0.14 / cpueinsum 0.14 / tlinalg 0.13 on one train (Closes #2792) | `e8ef5fa8bbbd` | 2026-11-30 17:15:18 | shinaoka | squash | none | — | yes: Claude Sonnet 5.5 | — | member |
| #2824 | fix(ad): complete core residual masks and gate them mechanically (Refs #2782) | `71fa8d5e9d48` | 2026-11-30 20:35:15 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2825 | refactor(ad): core AD rules emit through an AdEmitter trait (Closes #2784) | `f12834502c2b` | 2026-11-30 22:00:25 | shinaoka | squash | none | — | no | — | member |
| #2827 | docs(design): eager variant table without shared writes per node (Refs #2826) | `625e70f5d82d` | 2026-11-30 22:51:46 | shinaoka | squash | none | — | no | — | member |
| #2828 | feat(linalg): wire tlinalg 0.13's rank-truncated full-pivot LU (Refs #2488) | `78b7e55c9240` | 2026-11-30 23:00:25 | shinaoka | squash | none | — | no | — | member |
| #2829 | perf(ad): eager variant table publishes immutable snapshots; backward borrows fragments with no per-node lock (Refs #2826) | `bf302fd56e79` | 2026-11-30 23:55:38 | shinaoka | squash | comment@head (shinaoka) | — | no | — | member |
| #2833 | ci: gate extension crates to the public API only (Refs #2694 step 4) | `b7107143717a` | 2026-12-01 02:18:00 | shinaoka | squash | none | — | no | — | member |
| #2831 | perf(ad): backward and JVP node loops use Runtime::run_cached (Refs #2830) | `d87a554ba641` | 2026-12-01 02:32:08 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2836 | docs(design): per-node buffers on the engine, item by item (Refs #2834) | `c9af08590450` | 2026-12-01 04:02:14 | shinaoka | squash | none | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2838 | docs(cpu): the plan-cache bound counts plan bytes, not stats()'s retained_bytes | `e43073b395d8` | 2026-12-01 04:41:38 | shinaoka | squash | none | — | yes: deepseek-v4.1-flash | — | member |
| #2840 | perf(runtime): engine-held driver, inline run, driver-held token, no input copy (Refs #2834) | `76afc2400912` | 2026-12-01 07:45:46 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2839 | refactor!: rename supports_session/execute_in_session to borrowed_engine (#2837) | `3fb26f3c3669` | 2026-12-01 07:47:40 | shinaoka | squash | none | — | yes: anthropic/claude-sonnet-5-5 | #2837 (closed) | member |
| #2841 | fix(ci): drop the stale cpueinsum/tcontract git pins in extensions and docs checks | `14497b797b8b` | 2026-12-01 09:04:41 | shinaoka | squash | none | — | yes: deepseek/deepseek-v4.1-flash | — | member |
| #2843 | fix(docs-site): fail early when a git rev pin is unreachable from any ref | `155914e2754e` | 2026-12-01 11:30:31 | shinaoka | squash | none | — | yes: claude-sonnet-5-5 | — | member |
| #2832 | refactor(linalg): consume tlinalg-gpu for the cuSOLVER/cuBLAS bindings (Refs #2489) | `9ca615be3bf4` | 2026-12-01 13:46:00 | shinaoka | squash | comment@head (shinaoka) | — | yes: `claude-sonnet-5-5` | — | member |
| #2844 | feat(linalg): rocm feature consuming tlinalg-gpu/rocm, with run-time vendor selection (#2489 M3) | `c5c3b5564b99` | 2026-12-01 16:48:31 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2847 | feat(linalg): einsum contraction on ROCm via rocBLAS GEMM (#2489 M4) | `3844dce7dfc4` | 2026-12-01 18:15:24 | shinaoka | squash | none | — | yes: claude-sonnet-5-5 | — | member |
| #2848 | fix(linalg): empty-axis ±inf norm reports the reduction refusal | `dad9b98bbf5f` | 2026-12-01 19:21:39 | shinaoka | squash | none | — | yes: deepseek/deepseek-v4.1-flash | #2846 (closed) | member |
| #2849 | feat(linalg): complex FFT on ROCm through rocFFT (#2489 M5) | `8e85f1729873` | 2026-12-01 20:15:13 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2852 | ci: Slurm A100 route for the local GPU gate; keep home paths out of the evidence | `d01e90425ad1` | 2026-12-02 02:00:42 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet | — | member |
| #2854 | perf(runtime): validate a complete run input list in place - #2791 | `336d72fd2fcf` | 2026-12-02 03:19:39 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2791 (closed) | member |
| #2860 | perf(eager-ad): move owned leaf values into their retained allocation (#2771) | `26add8c5de53` | 2026-12-02 04:20:26 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: deepseek/deepseek-v4.1-flash | #2771 (closed) | member |
| #2856 | ci: cut Actions usage and reject retired API entries (#2751, #2685) | `fe6e08fc2aef` | 2026-12-02 05:50:23 | shinaoka | squash | none | — | yes: deepseek/deepseek-v4.1-flash | #2751 (closed), #2685 (closed) | member |
| #2853 | perf(einsum): sampled einsum v0 per-sample cost on n30m14 | `a33c7074b3fc` | 2026-12-02 06:04:06 | shinaoka | squash | comment@head (shinaoka) | — | no | #2850 (closed) | member |
| #2866 | ci(runpod-reap): cancel orphaned queued CI GPU runs | `e00d2cb50357` | 2026-12-02 06:04:10 | shinaoka | squash | none | — | no | #2865 (closed) | member |
| #2857 | fix(ad): audit forward residuals and use saved outputs in JVP rules | `bc255d7f8257` | 2026-12-02 15:22:56 | shinaoka | squash | comment@head (shinaoka) | — | yes: not recorded | #2782 (closed) | member |
| #2861 | perf(cpu-fused): select Subtract in elementwise regions (Refs #2757) | `d36a669a297b` | 2026-12-02 15:23:03 | shinaoka | squash | comment@head (shinaoka) | — | yes: ollama-cloud/deepseek-v4.1-flash | — | member |
| #2869 | fix(linalg): normalize eig columns whose norm overflows the element type | `3e10b5cca260` | 2026-12-02 19:23:21 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: opencode-go/deepseek-v4.1-flash | #2868 (closed) | member |
| #2867 | perf(runtime): answer a repeated prepare from a pre-resolution plan memo, and measure the cached run entry (#2772, #2796) | `25e837160bbe` | 2026-12-02 19:37:51 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: ollama-cloud/deepseek-v4.1-flash | #2772 (closed) | member |
| #2822 | fix(ad): skip cotangent emission for inactive inputs | `e425f1638112` | 2026-12-02 20:15:39 | MartinMikkelsen | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | #2783 (closed) | member |
| #2872 | fix(ad): pass primal outputs in clamp JVP test (CI cache publish red) | `12383abb1703` | 2026-12-02 21:12:34 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2871 (closed) | member |
| #2876 | feat: add overwriting scale_read_into engine hook | `bcd901488d39` | 2026-12-03 05:05:37 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: ollama-cloud/deepseek-v4.1-flash | #2875 (closed) | member |
| #2879 | ci: resolve the review-gate workflow by content after the rename | `3ec77196604c` | 2026-12-03 05:05:44 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: ollama-cloud/deepseek-v4.1-flash | #2878 (closed) | member |
| #2873 | perf(einsum): sampled pair steps — P-last child layout + rows-grouped GEMM lowering (#2862) | `b21a6fb7d6c8` | 2026-12-03 05:30:06 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2862 (closed) | member |
| #2881 | test(eager-ad): cover into_value's retained arm and document sub-slice leaf retention | `a6d20f879a88` | 2026-12-03 07:49:06 | shinaoka | squash | none | — | yes: ollama-cloud/deepseek-v4.1-flash | #2864 (closed) | member |
| #2885 | fix(eager-ad): re-register the leaf a refused into_value rebuilds | `f83af8d158fa` | 2026-12-03 09:06:07 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2882 (closed) | member |
| #2888 | fix(scripts): make the scalar-composition report path survive an outside CARGO_TARGET_DIR | `3e7b47c0a33e` | 2026-12-03 09:16:04 | shinaoka | squash | none | — | yes: commandcode/deepseek-v4.1-flash | #2887 (closed) | member |
| #2889 | fix(ci): classify the new eager-ad leaf test in the CUDA partition | `d3c2672abd17` | 2026-12-03 09:21:41 | shinaoka | squash | none | — | no | — | member |
| #2890 | refactor(ext): depend on the public crates only (#2694 step 1) | `3d72bee755f7` | 2026-12-03 12:26:36 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: opencode-go/deepseek-v4.1-flash | — | member |
| #2893 | feat: public pooled output and GPU window for extensions (#2694 steps 2-3) | `7c7861958567` | 2026-12-03 15:05:46 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2894 | feat(linalg): honour EighOptions::uplo, upper Cholesky and complex Adjoint (#2767) | `ab2c3da5d90e` | 2026-12-03 15:12:45 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: commandcode/deepseek/deepseek-v4.1-flash | #2767 (closed) | member |
| #2896 | docs: publish gpu_available and name PoolScalar from the public API (#2895) | `f5ab92b8edec` | 2026-12-03 17:09:48 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: commandcode/deepseek/deepseek-v4.1-flash | #2895 (closed) | member |
| #2897 | test(df64-proof): cover the contribution's metadata and payload identity to clear its coverage floor | `f95771e4c6f4` | 2026-12-03 17:23:37 | shinaoka | squash | comment@head (shinaoka) | — | yes: commandcode/deepseek/deepseek-v4.1-flash | — | member |
| #2891 | perf: bundle B1 for #2793 — reshape move, placeholder seed, prepare once (#2790, #2789, #2788) | `5f5d09304363` | 2026-12-03 18:01:06 | shinaoka | squash | comment@head (shinaoka) | — | yes: commandcode/deepseek/deepseek-v4.1-flash | #2790 (closed), #2789 (closed), #2788 (closed) | member |
| #2902 | docs(benchmarks): record every #2764 measurement in the tree | `23de26ff430d` | 2026-12-04 04:52:11 | shinaoka | squash | none | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2905 | docs(benchmarks): add the vtable and dtype-gating experiments to the #2764 record | `e0e1e8942a1f` | 2026-12-04 05:10:58 | shinaoka | squash | none | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2906 | perf(linalg): factor a compact borrowed operand without a staging copy (#2684) | `cc4092d4b038` | 2026-12-04 05:52:26 | shinaoka | squash | none | — | yes: anthropic/claude-sonnet-5-5 | #2684 (closed) | member |
| #2903 | fix(ad): confirm prepared-derivative cache hits with exact semantic equality (#2899) | `f3a5c6bb7745` | 2026-12-04 06:16:30 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2899 (closed) | member |
| #2907 | chore: drop redundant "rayon" feature from workspace faer (colmat) entry | `5cb1899e8ec0` | 2026-12-04 06:16:46 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2898 | perf(ad): bundle B2 for #2793 - let the traversal, shared retention, recording cost and cached run entry | `8f4f0e0044c6` | 2026-12-04 06:50:26 | shinaoka | squash | comment@head (shinaoka) | — | yes: commandcode/deepseek/deepseek-v4.1-flash | #2780 (closed), #2779 (closed) | member |
| #2913 | perf(cpu): lock-free per-engine L1 plan slots for compact rank-2 dot_general_read_into (#2769 wave 1) | `81cbddf2bb06` | 2026-12-04 12:33:49 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2912 | feat: dtype-*, fused, nn, simd-math Cargo features for the tenferro CPU crates (#2909) | `9ca84a13a2d7` | 2026-12-04 12:46:24 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2909 (closed) | member |
| #2917 | fix(linalg): explicit compile_error! for a dtype set without f32/f64 (#2915) | `03f8b2ac288f` | 2026-12-04 13:14:03 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2915 (closed) | member |
| #2916 | perf(cpu): stored layout facts, by-reference views, validate once, borrowed add/reduce_sum entry (#2769 D1-D3) | `9757051fcf78` | 2026-12-04 13:36:16 | shinaoka | squash | comment@head (shinaoka) | — | yes: claude-sonnet-5-5 | — | member |
| #2914 | feat(linalg): _into entries for cholesky/eigh/eigvalsh/svd/svdvals/triangular_solve/qr; LinalgBackend returns structs (#2770) | `c3c6925cb181` | 2026-12-04 14:06:52 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2770 (closed) | member |
| #2918 | feat(cpu): route diagnostic + tcontract 0.17.0 + fixed-size 2x2/3x3 batched tests (#2745 items 2+3) | `d9418cb17e79` | 2026-12-04 19:52:05 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2919 | test(ad): narrow the eager layer_norm cost assertion to the measured reason (#2908) | `0b24b564c433` | 2026-12-04 20:06:45 | shinaoka | squash | comment@head (shinaoka) | — | no | #2908 (closed) | member |
| #2924 | docs: Binary size section (fat LTO guidance for downstream crates) | `0e158106b880` | 2026-12-04 21:55:10 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2911 (closed) | member |
| #2921 | ci(gpu): allow eight minutes for a slow pod payload pull | `426b676fa2b0` | 2026-12-04 22:05:46 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2901 (closed) | member |
| #2925 | test(linalg): exercise eager empty-axis extrema norm refusal (#2923) | `7c860a7f9431` | 2026-12-04 22:32:07 | shinaoka | squash | comment@head (shinaoka) | — | yes: opencode-go/deepseek-v4.1-flash | #2923 (closed) | member |
| #2922 | perf(cpu): direct faer GEMM replay for serial rank-2 L1 hits (#2764 P2) | `c45e0c343d13` | 2026-12-04 22:47:58 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2926 | perf(cpu): cache compiled reduce plans per layout (Refs #2769) | `7e5f5f60b102` | 2026-12-05 00:08:21 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: opencode-go/deepseek-v4.1-flash | — | member |
| #2928 | feat(cpu): forward dtype-* features through strided-* and cpueinsum (#2910) | `f3e0c430baee` | 2026-12-05 02:31:49 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2929 | ci: opt-in --strided dtype-symbol diagnostic (#2910 residue) | `303f8757ee0c` | 2026-12-05 03:26:11 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2930 | test(ad): fix run command in borrowed-read GPU test docs; #2920 does not reproduce on main | `d07b71000542` | 2026-12-05 04:03:37 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2920 (closed) | member |
| #2932 | perf(ad): bundle B3 for #2793 - direct run entry, symbolic-broadcast fusion, borrowed backward inputs | `f8c543595b31` | 2026-12-05 05:09:35 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2819 (closed), #2797 (closed), #2786 (closed), #2884 (closed) | member |
| #2934 | docs(test): drop --include-ignored from GPU test run commands | `1467148d2666` | 2026-12-05 05:12:55 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2931 (closed) | member |
| #2935 | docs(release): curate the v0.13.0 release notes | `c2abfbcbb325` | 2026-12-05 05:41:27 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2938 | ci(gpu): classify the B3 tenferro-ad tests as host in the CUDA partition | `f8e3bea15c6e` | 2026-12-05 09:58:58 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2937 | fix(release): align the 0.13.0 release guards with the strided-* 0.18 train | `195532ea3b58` | 2026-12-05 09:59:07 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2940 | fix(release): expect the strided 0.18 train in check-stack-versions | `d04cc92b5412` | 2026-12-05 10:40:18 | shinaoka | squash | COMMENTED@head (shinaoka) | — | no | — | member |
| #2944 | build(deps): elem-simd-math 0.1.3 and a log1p boundary regression test | `e343831d2d14` | 2026-12-05 12:21:43 | shinaoka | squash | COMMENTED@head (shinaoka) | — | no | — | member |
| #2948 | refactor(eager)!: one EagerSession::full with the #2701 fast path | `6f5161cd1ae5` | 2026-12-05 15:21:54 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: claude-sonnet-5-5 | #2941 (closed) | member |
| #2955 | fix(linalg): complex canonical-pivot gauge overflows on norm_sqr (#2953) | `3084730dfa89` | 2026-12-05 23:02:32 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2953 (closed) | member |
| #2957 | ci: ratchet guards against twin APIs (#2943) | `7b15c42f2367` | 2026-12-05 23:43:41 | shinaoka | squash | COMMENTED@head (shinaoka) | — | no | #2943 (closed) | member |
| #2954 | docs(cbrng): corrections F3-F6 and two frozen sincospi tests (#2950) | `038eff690b5e` | 2026-12-05 23:43:51 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: claude-sonnet-5-5 | #2950 (closed) | member |
| #2958 | docs(linalg): name the canonical_pivot overflow tests in their comment block | `cfb3ac849818` | 2026-12-05 23:44:10 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: claude-sonnet | — | member |
| #2959 | xreview labels: one verdict per head, kept by GitHub | `c6262ef3af32` | 2026-12-06 00:11:14 | shinaoka | squash | none | — | yes: deepseek/deepseek-v4.1-flash | — | member |
| #2960 | xreview labels: run on pull_request too, so the check exists on every head | `a514c1da87f3` | 2026-12-06 00:37:53 | shinaoka | squash | none | — | yes: deepseek/deepseek-v4.1-flash | — | member |
| #2964 | perf(cpu): drop per-call locks and key build from eager dot_general_read_into (#2764) | `88b690cc1917` | 2026-12-06 10:22:46 | shinaoka | squash | comment@head (shinaoka) | — | yes: none/human | — | member |
| #2952 | refactor: deslop #2731 module cycles, tangles, field leaks and layout (R1–R9, T1–T8, X1–X10) | `af518f822dcf` | 2026-12-06 11:48:54 | shinaoka | rebase | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2949 (closed), #2961 (closed) | member |
| #2970 | Correct the no-PR-head note in runpod-gpu-test.yml | `e4964a8e0e76` | 2026-12-06 14:27:35 | shinaoka | rebase | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2936 | feat(runtime): accumulate prepared extensions into caller-owned storage (#2746) | `a34c0317188e` | 2026-12-06 16:13:34 | lingrui96 | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2746 (closed) | member |
| #2962 | refactor(runtime): GraphCompiler::compile(outputs, inputs) as the only TracedTensor entry point | `53ac71c5c165` | 2026-12-06 16:15:05 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2942 (closed) | member |
| #2969 | docs(worklog): eager backward fixed-cost baseline at main (#2774) | `25472a212ca7` | 2026-12-06 17:32:27 | shinaoka | squash | comment@head (shinaoka) | — | yes: claude-sonnet-5-5 | — | member |
| #2965 | docs: generated correctness matrix from oracle replay (#2633) | `27afa5303fa8` | 2026-12-07 00:25:32 | shinaoka | squash | comment@head (shinaoka) | — | no | #2633 (closed) | member |
| #2978 | fix(runtime): migrate destination_stencil::prepare_seeded to GraphCompiler::compile(outputs, inputs) (#2977) | `f8b03c781a81` | 2026-12-07 00:48:06 | lingrui96 | squash | comment@head (shinaoka) | — | yes: google/gemini-4-hydrogen-high | #2977 (closed), #2980 (closed) | member |
| #2979 | perf: L1 plan table for f32/c32, matrix_norm identity axes without copy (Refs #2764) | `c557fc1b07af` | 2026-12-07 01:59:32 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2982 | perf(cpu): pass ValidatedDotGeneral into dot_into (#2769 D3) | `6fa02e395865` | 2026-12-07 06:33:11 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2983 | ci: authorize write-role and tensor4all org-member PR authors in RunPod authorize | `b437d9fb90c5` | 2026-12-07 06:33:53 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | — | member |
| #2904 | ci: drop review-gate-2.yml; record the real cause of #2877 | `389ef3de8eb2` | 2026-12-07 07:25:37 | shinaoka | squash | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2976 | feat: add scaled Euclidean Engine::norm_read hook (#2975) | `7dfcd3ceb000` | 2026-12-07 07:30:35 | lingrui96 | squash | APPROVED@head (shinaoka) | — | yes: google/gemini-4-hydrogen-high | — | member |
| #2963 | Make tenferro-hdf5 publishable on crates.io (#2951) | `62d1d45c8601` | 2026-12-07 14:23:49 | shinaoka | merge | comment@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2951 (closed) | member |
| #2989 | fix(cpu): accurate complex expm1/log1p for small arguments (#2988) | `c5db1bd23fee` | 2026-12-07 17:48:18 | shinaoka | squash | comment@head (shinaoka) | — | yes: deepseek/deepseek-v4.1-flash | #2988 (closed) | member |
| #2966 | ci: strided/tcontract dtype-symbol diagnostic with owned count (#2910) | `0578fc79b5a7` | 2026-12-07 20:59:07 | shinaoka | merge | COMMENTED@head (shinaoka) | — | yes: claude-sonnet-5-5 | — | member |
| #2984 | perf(gpu): tiled layout-taking entries for transposed CUDA elementwise reads (#2973) | `ce8cf3c1d80c` | 2026-12-08 00:57:44 | shinaoka | squash | COMMENTED@head (shinaoka) | — | yes: anthropic/claude-sonnet-5-5 | #2973 (closed) | member |
| #2992 | perf(linalg): matrix 2-norm borrows a compact host matrix instead of copying it (#2636) | `f79a9a53bec3` | 2026-12-08 04:09:11 | shinaoka | merge | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2994 | perf(gpu): allocate rank>8 reduction partials only for a split plan (#2637) | `02e2e761a1e5` | 2026-12-08 04:09:25 | shinaoka | merge | comment@head (shinaoka) | — | yes: anthropic/claude-opus-5-5 | — | member |
| #2997 | fix(ci): let a reviewed git-pin exception cover an unpublished version | `7e0df6f288b1` | 2026-12-08 04:24:08 | shinaoka | squash | comment@head (shinaoka) | — | yes: deepseek/deepseek-v4.1-flash | — | member |

## Findings

- 518 PRs merged into `main` in the window: 439 squash, 76 merge commits, 3 rebase
  (#2274, #2952, #2970).
- Verdict at the merged head: 5 `APPROVED`, 36 review `COMMENTED`, 205 a non-bot
  comment naming the head, **272 `none`**; 465 of the 518 PRs have no review
  object at all.
- `xreview:done` is set on 105 PRs; 13 of them have neither a review nor a
  non-bot comment naming the merged head (#2698, #2734, #2737, #2738, #2739,
  #2744, #2747, #2753, #2755, #2833, #2836, #2839, #2906). All 13 labels were
  applied by `shinaoka` (a `User` account, not a bot) 25 s to 2 h 49 min 40 s
  before the merge. On 9 of the 13 a `shinaoka` comment written as a review was
  posted before the merge (on 8 of them 1–3 s before the label); it names no
  commit (7) or an earlier commit of the PR (#2698, #2747). 4 have no non-bot
  comment before the merge (detail below). What the label records beyond that
  is not established here.
- `verdict at head` has no run at all on the 498 heads merged before #2964, and
  a `success` run before the merge on all 20 from #2964 on; 3 PRs were
  merged with no required context reported at all (#2183, #2231, #2232). The
  first red on those heads arrives 70 s and 74 s *after* the merge, and #2183's
  head never gets `CI gate (PR workspace tests)` or `macOS workspace tests` at all
  (detail below).
- Red required check at merge: **0**. The two required reds in the window are
  #2231 and #2232, both after the merge: `macOS workspace tests` concluded red
  70 s (#2231) and 74 s (#2232) after it, then `coverage` on #2231 at +296 s and
  `CI gate (PR workspace tests)` on #2232 at +319 s.
- Red non-required check at merge: 75 PRs (66 of them with a red conclusion
  already recorded before the merge, 9 with a run in progress at the merge that
  concluded red only after it). 4 carry `ci-override` (#2992, #2994, #2978,
  #2997), so 71 of the 75 have no override record; the label is also on 2 PRs
  with no red check at merge (#2976, #2979).
- Line-initial `Model:`: 162 of 518 (356 missing). None of the 518 is
  bot- or dependabot-authored (all ten authors are `User` accounts), so the
  denominator does not shrink: 31.3 %, and 17 of the 42 non-maintainer PRs
  (40 %) carry the line (detail below).
- Closing line: 150 PRs name an issue with a line-initial `Closes|Fixes|Resolves`;
  176 references, 175 distinct issues, all closed now. 368 PRs name none.
- Contributors: 8 of 10 authors are org members; the 2 outside collaborators
  (repo `read`) are `fredriksknese` (#2724) and `Fanerst` (#2717), both squash
  merged by `shinaoka`. Every merge was done by `shinaoka` (498) or
  `terasakisatoshi` (20).

## Detail — who set `xreview:done` on the 13

The label event from `repos/tensor4all/tenferro-rs/issues/<n>/timeline`
(`event: labeled`, `label.name: xreview:done`). "Lead time" is the merge time
minus the label time. "Pre-merge comment" is every non-bot issue comment posted
before the merge (`issues/<n>/comments`), with the PR commit it names, matched
against `pulls/<n>/commits` by 7-character prefix. All 13 have 0 review objects
(`pulls/<n>/reviews`) and 0 inline review comments (`pulls/<n>/comments`).

| PR | labelled by | labelled at (UTC) | merged at (UTC) | lead time | pre-merge non-bot comment (author, time, commit named) |
|---|---|---|---|---|---|
| #2698 | `shinaoka` | 2026-11-21T11:50:18Z | 2026-11-21T14:39:58Z | 2 h 49 min 40 s | `shinaoka` 11:50:17Z, an `openai/gpt-6.1-sol` review naming `81048c0005a4`, an earlier commit (head `d51a343e2792`) |
| #2734 | `shinaoka` | 2026-11-25T21:30:52Z | 2026-11-25T22:21:51Z | 50 min 59 s | `shinaoka` 21:30:50Z, `## Review:`, no commit named |
| #2737 | `shinaoka` | 2026-11-26T01:00:48Z | 2026-11-26T01:17:25Z | 16 min 37 s | `shinaoka` 01:00:46Z, `## Review:`, no commit named |
| #2738 | `shinaoka` | 2026-11-26T01:45:37Z | 2026-11-26T01:48:39Z | 3 min 02 s | `shinaoka` 01:45:35Z, `## Review:`, no commit named |
| #2739 | `shinaoka` | 2026-11-26T03:06:27Z | 2026-11-26T03:18:10Z | 11 min 43 s | `shinaoka` 03:15:54Z (after the label), `## Review:`, no commit named |
| #2744 | `shinaoka` | 2026-11-26T09:00:44Z | 2026-11-26T09:36:11Z | 35 min 27 s | `shinaoka` 09:00:41Z, `## Review:`, no commit named |
| #2747 | `shinaoka` | 2026-11-27T01:31:07Z | 2026-11-27T01:32:00Z | 53 s | `shinaoka` 01:31:06Z, `## Review:` naming `739fa07d6ba9`, an earlier commit (head `c267029f3579`); 2 earlier status comments |
| #2753 | `shinaoka` | 2026-11-27T00:52:46Z | 2026-11-27T00:53:19Z | 33 s | `shinaoka` 00:52:43Z, `## Review:`, no commit named |
| #2755 | `shinaoka` | 2026-11-27T01:15:28Z | 2026-11-27T01:21:10Z | 5 min 42 s | `shinaoka` 01:15:26Z, `## Review:`, no commit named |
| #2833 | `shinaoka` | 2026-12-01T02:15:35Z | 2026-12-01T02:18:00Z | 2 min 25 s | none (one `shinaoka` process note after the merge) |
| #2836 | `shinaoka` | 2026-12-01T04:00:17Z | 2026-12-01T04:02:14Z | 1 min 57 s | none |
| #2839 | `shinaoka` | 2026-12-01T07:45:34Z | 2026-12-01T07:47:40Z | 2 min 06 s | none |
| #2906 | `shinaoka` | 2026-12-04T05:52:01Z | 2026-12-04T05:52:26Z | 25 s | none |

`GET /users/shinaoka` returns `"type": "User"`; no label event on any of the 13
has a bot actor, and none of the 13 has a second `xreview:done` event. What the
audited fields establish is only this: `shinaoka` applied the label, and no
GitHub review object and no non-bot comment on these PRs embeds the final merged
head SHA. Whether a review covered the merged head (for instance one that
omitted the SHA, or one on an earlier commit with no later change that
mattered) is not decided by these fields.

## Detail — the 3 merges with no required context reported

`mergedAt`, and every required context of today's protection ((a)) that has a
run on the merged head (`commits/<head>/check-runs?filter=all`), with its first
`started_at` and `completed_at` relative to the merge. "ABSENT" = no run on that head, before or after the merge.

**#2183** — merged 2026-10-17T05:54:14Z, head `fed654a9d41a` (merge commit
`78c120321017`). The head carries 8
checks in total (`CI configuration checks`, `Classify CI change`,
`cargo test (blas inject)`, `clippy`, `coverage`, `docs-site`, `rustfmt`,
`tensor core dependency boundary`).

| required context | at merge | first start | first conclusion |
|---|---|---|---|
| `rustfmt` | not reported | +7 s | success, +35 s |
| `coverage` | not reported | +7 s | success, +305 s |
| `docs-site` | not reported | +7 s | success, +421 s |
| `CI gate (PR workspace tests)` | ABSENT | — | — |
| `macOS workspace tests` | ABSENT | — | — |
| `verdict at head` | ABSENT (did not exist, (b)) | — | — |

**#2231** — merged 2026-10-21T09:47:01Z, head `e3334fd4747a` (merge commit
`fb7b5b95df7c`).

| required context | at merge | first start | first conclusion |
|---|---|---|---|
| `rustfmt` | not reported | +9 s | success, +27 s |
| `coverage` | not reported | +10 s | **failure, +296 s** |
| `docs-site` | not reported | +9 s | success, +388 s |
| `CI gate (PR workspace tests)` | not reported | +504 s | success, +508 s |
| `macOS workspace tests` | not reported | +11 s | **failure, +70 s** |
| `verdict at head` | ABSENT (did not exist, (b)) | — | — |

**#2232** — merged 2026-10-21T10:13:29Z, head `3d20afbbf5dd` (merge commit
`f1d4d8d961ff`).

| required context | at merge | first start | first conclusion |
|---|---|---|---|
| `rustfmt` | not reported | +11 s | success, +30 s |
| `coverage` | not reported | +11 s | success, +330 s |
| `docs-site` | not reported | +11 s | success, +445 s |
| `CI gate (PR workspace tests)` | not reported | +315 s | **failure, +319 s** |
| `macOS workspace tests` | not reported | +11 s | **failure, +74 s** |
| `verdict at head` | ABSENT (did not exist, (b)) | — | — |

At the three merge instants not one required context had a conclusion on the
head: the three heads were merged between the push and the first report, and the
first red arrives 70 s (#2231, `macOS workspace tests`), 74 s (#2232) and 296 s
(#2231, `coverage`) after the merge. #2183 is the different case — its head never
produced `CI gate (PR workspace tests)` or `macOS workspace tests` at all, so
two of today's six contexts had no signal on that merge, before or after it.

Whether the protection in force on those three dates listed the contexts that
never reported, and whether the merge used the `enforce_admins: false` escape,
**is not readable**: no endpoint carries a protection edit history ((a)), and
GitHub keeps no bypass record for a merge whose context had not reported ((c)).
The audit states the timeline and stops there.

## Detail — `Model:` coverage without a bot in the denominator

`GET /users/<login>` returns `"type": "User"` for all ten authors of the 518
PRs. No author is a bot account and no PR in the window is dependabot's, so
removing bots from the denominator removes nothing: **162 of 518 (31.3 %)** have
a line-initial `Model:`, 356 do not.

| author | PRs | with `Model:` | share |
|---|---|---|---|
| `shinaoka` | 476 | 145 | 30 % |
| `terasakisatoshi` | 20 | 0 | 0 % |
| `Ryo-wtnb11` | 6 | 2 | 33 % |
| `MartinMikkelsen` | 5 | 5 | 100 % |
| `lingrui96` | 3 | 3 | 100 % |
| `frankebel` | 3 | 3 | 100 % |
| `SamuelBadr` | 2 | 2 | 100 % |
| `bschindler37` | 1 | 0 | 0 % |
| `fredriksknese` | 1 | 1 | 100 % |
| `Fanerst` | 1 | 1 | 100 % |

Excluding the maintainer's own 476, the remaining 42 PRs carry the line 17
times (40 %); the two outside collaborators (`fredriksknese` #2724,
`Fanerst` #2717) both have it. The 356 missing rows are therefore concentrated
in the maintainer's own PRs (331 of 476), but the table also shows a temporal
cutoff: no PR before #2610 (merged 2026-11-14) carries a line-initial `Model:`
(0 of 316, all authors), while from #2610 on 162 of 202 do (`shinaoka` 145 of
184, everyone else 17 of 18). Why a given PR lacks the line is not established
here.

## Appendix — the 75 PRs with a red non-required check at merge

From `filter=all` (definition in Method). No required context is red at merge on
any of them; the `†` of the main table does not occur here.

- #2045 — `CI GPU gate`
- #2046 — `CI GPU gate`
- #2070 — `CI configuration checks`
- #2071 — `CI configuration checks`
- #2073 — `CI configuration checks`
- #2074 — `CI configuration checks`
- #2075 — `CI configuration checks`
- #2076 — `CI configuration checks`
- #2077 — `CI configuration checks`
- #2088 — `CI configuration checks`
- #2089 — `CI configuration checks`
- #2090 — `CI configuration checks`
- #2093 — `CI configuration checks`
- #2094 — `CI configuration checks`
- #2097 — `CI configuration checks`
- #2098 — `CI configuration checks`
- #2100 — `CI configuration checks`
- #2101 — `CI configuration checks`
- #2102 — `CI configuration checks`
- #2103 — `CI configuration checks`
- #2104 — `CI configuration checks`
- #2105 — `CI configuration checks`
- #2106 — `CI configuration checks`
- #2109 — `CI configuration checks`
- #2113 — `CI configuration checks`
- #2159 — `CI GPU gate`
- #2162 — `CI GPU gate`
- #2164 — `CI GPU gate`
- #2197 — `CI GPU gate`
- #2210 — `CI GPU gate`
- #2216 — `CI GPU gate`
- #2218 — `CI GPU gate`
- #2220 — `CI GPU gate`
- #2222 — `CI GPU gate`
- #2227 — `CI GPU gate`
- #2235 — `CI GPU gate`
- #2238 — `CI GPU gate`
- #2240 — `CI GPU gate`
- #2242 — `CI GPU gate`, `Check pinned actions/runner release`
- #2243 — `CI GPU gate`
- #2264 — `CI GPU gate`
- #2290 — `CI GPU gate`
- #2569 — `body / body`
- #2613 — `CI GPU gate`
- #2630 — `CI GPU gate`
- #2631 — `CI GPU gate`
- #2641 — `body / body`
- #2645 — `CI GPU gate`
- #2646 — `CI GPU gate`
- #2649 — `CI GPU gate`
- #2656 — `CI GPU gate`
- #2665 — `CI GPU gate`
- #2696 — `CI GPU gate`
- #2704 — `CI GPU gate`
- #2707 — `CI GPU gate`
- #2709 — `CI GPU gate`
- #2711 — `CI GPU gate`
- #2713 — `CI GPU gate`
- #2852 — `body / body`
- #2885 — `CI GPU gate`
- #2893 — `CI GPU gate`
- #2918 — `CI GPU gate`
- #2925 — `CI GPU gate`
- #2932 — `CI GPU gate`
- #2935 — `body / body`
- #2936 — `body / body`
- #2937 — `CI GPU gate`
- #2962 — `CI GPU gate`
- #2965 — `CI GPU gate`
- #2978 — `CI GPU gate` · `ci-override`
- #2982 — `CI GPU gate`
- #2984 — `CI GPU gate`, `CI configuration checks`
- #2992 — `CI GPU gate`, `CI configuration checks` · `ci-override`
- #2994 — `CI GPU gate`, `CI configuration checks` · `ci-override`
- #2997 — `CI GPU gate` · `ci-override`

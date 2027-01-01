# Issue Intake Workflow

Use this workflow when the user wants to create or refine a tenferro-rs GitHub
issue. It covers bug reports, feature requests, design discussions, and
documentation or article topic issues.

This workflow produces the issue, not the implementation PR. A feature PR
opened directly is reviewed on its merits, and maintainers may still ask for the
issue this workflow produces when the change needs one.

## Operating Rules

- Read `CONTRIBUTING.md` first. Read `REPOSITORY_RULES.md` when the issue may
  affect architecture, crate boundaries, dependencies, backend behavior, AD, or
  maintainer policy.
- Prefer repository and GitHub inspection over asking the user for facts that
  can be discovered locally.
- Ask only for missing judgment calls or unavailable facts. Ask at most three
  questions at a time.
- Do not create the issue until the user has seen the final draft and approved
  it, unless the user explicitly asked for direct creation without another
  confirmation.
- If the user asks for a new-feature PR, redirect to a feature request issue.
  If prototype code exists, collect it as a link and provenance note.
- Treat maintainers as the authority for labels, acceptance, roadmap priority,
  and merge decisions.
- Treat `ai-ready` as maintainer-controlled authorization for autonomous AI
  issue burn, not as a label inferred or applied during ordinary intake.

## Reporting a documentation gap found by an AI agent

When an agent reaches a missing, stale, or contradictory explanation while
following a user workflow, it should report the gap to the user instead of
silently repairing or opening an issue. The report should include:

- the missing or stale claim and the workflow that exposed it;
- the exact command, API name, error, or documentation page that is evidence;
- the intended audience and the proposed canonical destination; and
- a concise suggested correction, with links to the current source or tests.

Ask the user or maintainer to approve the structured issue draft before running
`gh issue create`. After approval, classify it as a documentation issue and
follow the normal draft/creation steps below. Do not create compatibility
aliases, change public APIs, or turn the report into an implementation PR as a
way to hide the documentation gap.

## Step 1: Classify

Determine the issue type:

- Bug report
- Feature request
- Design discussion
- Documentation or article topic

If unclear, ask the user to choose one. Do not offer "new feature PR" as a
classification.

## Step 2: Check Existing Context

Before drafting, inspect the relevant local and GitHub context when available:

- Existing issue templates under `.github/ISSUE_TEMPLATE/`
- Current docs and README sections related to the topic
- Existing open and closed issues or PRs with similar keywords
- Current crate boundaries and feature flags when dependency or backend impact
  is part of the request

If GitHub access is unavailable, say so and continue with a local draft.

## Step 3: Collect The Minimal Missing Inputs

Collect a one- or two-sentence goal for every issue type:

- What should be fixed, enabled, clarified, or discussed?
- Why does it matter for users or maintainers?

For bug reports, collect:

- Expected behavior
- Actual behavior
- Minimal reproducer, failing test, command, panic, error, or log
- Affected API, crate, backend, device, dtype, and feature flags when known
- tenferro-rs commit or version, the versions of the crates below it, and relevant environment details (see below)
- Verification hint for how the fix should be checked

For feature requests and design discussions, collect:

- User workflow or scientific/computing use case
- Current limitation or friction
- Proposed behavior or API, if known
- Affected crates or layers
- Dependency, backend, CUDA, AD, and cache implications
- Non-goals and compatibility constraints
- Acceptance criteria precise enough for an implementer to act on

For every issue that describes present behavior or speed, whatever its type, collect the resolved versions of tenferro
**and of the crates below it** from the user's `Cargo.lock`, not from memory and not from the version requirements.
Much of the work happens in those crates, and a fix may already be in a newer one:

```sh
cargo tree -e normal --prefix none --no-dedupe -f "{p}" | grep -E "^(tenferro|tsci|cpueinsum|tcontract|t4a-|tlinalg|colmat|strided|threadteam|hostbuf)" | sort -u
```

`threadteam` decides how threads start, wait and are placed, so a report about several threads is not complete without it.
For performance, collect as well:

- CPU model, number of sockets and cores, NUMA nodes (`lscpu`)
- number of threads asked for, and how it was set
- thread binding and memory policy (`numactl`, `OMP_*`, `KMP_*`, the batch system)
- whether one thread or several wrote the large inputs first, and whether their memory is reused
- build profile and target features
- whether the time is of the call alone or of a phase of the application

For documentation or article topic issues, collect:

- Target audience
- Main claim or explanation to preserve
- Source issues, discussions, examples, or design decisions to link
- Where the result should live: docs site, README, rustdoc, blog/article draft,
  or undecided
- Acceptance criteria for publication or documentation completion

For any issue with prototype or external reference code, collect:

- URL to fork branch, gist, repository, paper, or external implementation
- License and copyright information when known
- Whether the prototype may be used as an implementation reference
- Whether it is only illustrative and must not be copied or derived from

## Step 4: Scope And Policy Gate

Apply these gates before drafting:

- If the request changes public API, adds an operation family, adds a backend,
  adds a dependency, changes feature flags, changes AD semantics, or changes
  crate boundaries, make it a feature request or design discussion issue.
- If it reports incorrect current behavior for an existing intended path, make
  it a bug report.
- If it mainly records material for future explanation, make it a documentation
  or article topic issue.
- If it combines several unrelated changes, split it or write an umbrella issue
  with explicit sub-issues.

## Step 5: Draft

Produce a concise draft before creating the issue.

Include:

- Type
- Title
- Problem statement
- Relevant current behavior
- Proposed direction, if any
- Affected areas or crates
- Resolved versions of tenferro and the crates below it, when present behavior or speed is described
- Dependency, backend, CUDA, AD, cache, and feature-flag impact
  when relevant
- Non-goals
- Acceptance criteria
- Tests, verification, or documentation checks
- Prototype, provenance, and licensing notes when relevant
- Links to related issues, PRs, docs, or code paths

## Step 6: Create Or Hand Off

After confirmation, create the issue with the best matching GitHub template
when GitHub access is available. If not, provide the title and body so the user
can use it with the GitHub UI or another tool.

When creating with `gh`, prefer:

```bash
gh issue create --title "<title>" --body-file <body-file>
```

Use labels only after checking that they exist in the repository.

## Step 7: Mark An Issue Ready For AI Burn

Only a maintainer may add or remove the `ai-ready` label. Add it only after a
human review confirms all of the following:

- Intended behavior, current behavior, scope, and non-goals are explicit.
- Acceptance criteria and focused regression or verification coverage are
  precise enough for an implementer to execute without a new design decision.
- Affected crates, backends, devices, dtypes, feature flags, AD behavior,
  documentation, and design records are identified or explicitly not
  applicable.
- Any public API, dependency, architecture, operation-family, backend, feature,
  or AD-semantics decision required by the implementation has already been
  accepted.
- Relevant reproduction details, source locations, references, and provenance
  constraints are present.
- No unresolved maintainer, product, roadmap, or compatibility question remains.

The label permits an AI agent to take the issue through implementation, focused
validation, and preparation of a reviewable pull request. It does not authorize
merge, publication, release, external communication, destructive operations,
or work outside the issue's accepted scope. If the agent discovers missing or
contradictory requirements or needs a new decision, it must stop the issue burn
and request maintainer clarification; remove `ai-ready` until the issue is ready
again.

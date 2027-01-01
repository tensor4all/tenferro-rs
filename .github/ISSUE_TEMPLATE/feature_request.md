---
name: Feature request
about: Suggest a capability, documentation improvement, or workflow problem.
title: "[Feature]: "
labels: ["enhancement"]
---

A feature request or design discussion issue starts here. It is the best place
to agree the intended behavior, the API, and the non-goals before
implementation, and it is recommended rather than required: you may also open a
pull request directly, and maintainers will ask for an issue or a short design
if the change needs one.

If you already have prototype code, link to a fork branch, gist, or repository
from this issue.

If you are using an AI agent, use or follow the repository-local
`tenferro-issue-intake` workflow. Prototype code is useful context, but the
accepted issue remains the source of truth.

## What are you trying to do?

<!-- Describe the user goal or workflow. -->

## What makes it hard today?

<!-- Explain the current limitation, friction, or missing documentation. -->

## Proposed behavior or API

<!-- Optional, but useful. Show the public API, command, or workflow you want. -->

## Relevant area

<!-- TypedTensor / Tensor / EagerTensor / TracedTensor / CUDA / AD / Docs / Performance / Unsure -->

## Dependency, backend, or AD impact

<!-- Optional. Note expected CPU/GPU/backend/provider/dependency/AD implications if known. -->

## Versions, if you describe present behavior or speed

<!-- Run this in your project and paste the output:

cargo tree -e normal --prefix none --no-dedupe -f "{p}" | grep -E "^(tenferro|tsci|cpueinsum|tcontract|t4a-|tlinalg|colmat|strided|threadteam|hostbuf)" | sort -u

For speed, also: CPU model, sockets and cores, number of threads, thread binding, memory policy. -->

## Notes, examples, or related APIs

<!-- Optional: prototype link, code sketch, math notation, links, or similar APIs from PyTorch/JAX/Julia/etc. -->

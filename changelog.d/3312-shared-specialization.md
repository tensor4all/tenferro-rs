### Breaking changes

- **The specialization projection has one owner per prepared program** (#3312):
  `PreparedOperation::specialization` and
  `PreparedOperationPlan::specialization` are removed. A provider's prepared
  operation must not store the projection; the runtime owns it, and preparation
  is linear in operations plus program inputs. Core providers ask
  `CorePrepareContext::widen_for` for a wider specialization with a
  `MinimumInputRequirements` value instead of building per-input requirements
  for every operation.

### Added

- `Prepared::retained_bytes` reports the logical bytes a prepared handle keeps
  alive—its prepared operations, shared root (including its semantic program),
  single specialization projection, cloned compiled-graph input keys (plus the
  handle's own semantic program when preparation hit the runtime cache via a
  distinct, structurally equal graph), input signature, targets, and any lazily
  built light program (kernel metadata, plan shells, and engine-reported plan
  heap bytes; opaque third-party inner allocations not reported by the engine
  are excluded). The eager prepared-derivative cache charges each distinct
  compiled graph and semantic program once.

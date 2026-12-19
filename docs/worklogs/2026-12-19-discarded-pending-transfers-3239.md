# Discarded pending CUDA transfers (#3239)

## Decisions

- Every place a pending CUDA transfer handle or its completion can be discarded was
  audited. The three handle `Drop` implementations and the publication's `Drop` are
  **intentional detachment**: they move the package into the runtime's detached queue
  without waiting, and the queue releases it only after completion is observed (or after
  an explicit successful stream synchronise proves completion). The `wait()` error paths
  consume `self` and let the same `Drop` retain the package with its failed completion;
  no owner is returned when completion is unproven.
- Three **bug** sites were found in submission error paths: after a copy was already
  enqueued, a failure while sealing the raw scope or recording the completion
  observation checkpoint returned `Err` while dropping the package. The pinned host
  buffer is freed immediately by `cuMemFreeHost`, so a queued DMA could still read or
  write it. All three now route a post-enqueue failure through
  `settle_failed_submission` into `CudaRuntime::detach(..., None)` instead of dropping
  the package. `Detached::release_after` keeps a completionless entry until a successful
  stream synchronise proves the stream drained; a poll that cannot prove completion
  keeps it. Error types, public visibility and the nonblocking drop contract are
  unchanged.
- Deliberate detachment is documented on the owning queue (`CudaRuntime::detach` and
  `Detached`) and on the public submission/handle APIs.

### Per-site verdicts

| Site (`file:line`) | Discard / retention path | Verdict |
| --- | --- | --- |
| `crates/tenferro-gpu/src/cuda/pending.rs:130` | `PendingUpload::drop` moves package and completion into the detached queue | intentional detachment |
| `crates/tenferro-gpu/src/cuda/pending.rs:219` | `PendingDownload::drop` moves package and completion into the detached queue | intentional detachment |
| `crates/tenferro-gpu/src/cuda/publication.rs:254` | `PublicationDownload::drop` moves the pinned buffer and completion into the detached queue | intentional detachment |
| `crates/tenferro-gpu/src/cuda/publication.rs:187` | `SourcePublication::drop` moves the retained value and frontier into the detached queue | intentional detachment |
| `crates/tenferro-gpu/src/cuda/pending.rs:108` | `PendingUpload::wait` completion error drops `self`; `Drop` retains the package with the failed completion | intentional (unproven completion, no owner returned) |
| `crates/tenferro-gpu/src/cuda/pending.rs:198` | `PendingDownload::wait` completion error follows the same failed-completion retention path | intentional (unproven completion, no owner returned) |
| `crates/tenferro-gpu/src/cuda/publication.rs:239` | `PublicationDownload::wait` completion error retains the buffer with the failed completion | intentional (unproven completion, no owner returned) |
| `crates/tenferro-gpu/src/cuda/transfer.rs:261` | `upload_pending` pre-admission rejection returns the package unchanged | intentional refusal, not a discard |
| `crates/tenferro-gpu/src/cuda/transfer.rs:378` | `download_pending` pre-admission rejection returns the package unchanged | intentional refusal, not a discard |
| `crates/tenferro-gpu/src/cuda/transfer.rs:311` | `upload_pending` `with_raw` seal failure or `checkpoint` failure after the H2D copy was enqueued previously dropped source and destination | **bug, fixed** (retained with no completion until a proven synchronise) |
| `crates/tenferro-gpu/src/cuda/transfer.rs:400` | `download_pending` failure from `submit_download` after the D2H copy was enqueued previously dropped value and pinned buffer | **bug, fixed** (retained with no completion until a proven synchronise) |
| `crates/tenferro-gpu/src/cuda/publication.rs:165` | `SourcePublication::download_into` failure from `submit_download` after the D2H copy was enqueued previously dropped the pinned buffer | **bug, fixed** (buffer retained; publication keeps the value) |
| `crates/tenferro-gpu/src/cuda/pending.rs:236` | `settle_failed_submission` drops only before enqueue and retains after enqueue | new helper implementing the fix |
| `crates/tenferro-gpu/src/cuda/runtime.rs:1311` | `CudaRuntime::detach` owns deliberate detachment entries for handle drops and post-enqueue failures | intentional |
| `crates/tenferro-gpu/src/cuda/runtime.rs:1328` | `retire_detached_locked` runs only after a successful synchronise; releases completionless entries only then | intentional |
| `crates/tenferro-gpu/src/cuda/runtime.rs:1343` | `retire_detached` keeps pending, failed and completionless entries | intentional |
| `crates/tenferro-gpu/src/cuda/runtime.rs:1354` | `synchronize_best_effort` ignores a failed synchronise and calls the non-proving retire path | intentional (retains on failure) |
| `crates/tenferro-gpu/src/cuda/runtime.rs:1371` | `CudaRuntimeState::drop` clears detached packages only after a proved synchronise; otherwise leaks them with the runtime | intentional |
| `crates/tenferro-gpu/src/cuda/engine.rs:522` | `CudaEngine::pending_runs` retires event-domain runs, not pending host transfer handles; drop path synchronises best effort | intentional, outside the pending-transfer handle family |

Pending-transfer `Option` fields are move-only slots written once by the constructor and
taken at most once by `wait` or `Drop`; there is no overwrite path. Plan and cache
replacement (`PreparedFusion`, cuTENSOR plans, prepared dispatchers) holds no
`PendingUpload`, `PendingDownload` or `PublicationDownload` handle, so replacing one
does not discard a pending host transfer.

Verdict count: **16 intentional, 3 bug (all fixed)**.

### Documentation and code inconsistencies found

- `docs/design/owning-pending-transfers-1945-u4.md` specifies
  `TransferSubmitError::Unproven` and `CompletionUnproven`, and says a post-enqueue
  submission failure keeps the package provider-private. The current code exposes
  `TransferSubmitError::Runtime` and previously dropped the package on that path. This
  change keeps the existing error type (no API change) and restores the documented
  provider-private retention for post-enqueue failures.
- `docs/design/source-publication-1945-u4.md` still specifies `unsafe fn publish(self)`
  and a `PublicationAdmissionError::Unproven` variant; the current API is
  `CudaEngine::publish(&mut self, value) -> Result<SourcePublication, ...>` (ownership moved
  in, safe call) with `Rejected` and `Runtime` variants, and `download_into` borrows
  `&self` rather than consuming the publication. Left unchanged because this issue only
  permits method-doc changes to the publication surface.

## Verification conclusions and constraints

- CPU-only unit tests cover the failed-submission pre/post-enqueue retention decision and
  the completionless detached-entry rule; the CUDA trybuild contract remains compile-only
  on this host.
- The three fixed post-enqueue failure sites are reached only when a real CUDA submission
  enqueues a copy and then fails to seal or record its completion event. Fault injection
  or a device fault test on a CUDA runner is still required to exercise those branches
  end to end; no device result is claimed here. The device suites to run on a CUDA runner
  are `pending_upload.rs`, `pending_download.rs` and `seam_publication.rs` (drop-before-
  completion retirement and asynchronous completion error coverage).

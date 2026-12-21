# Discarded pending CUDA transfers (#3239)

## Decisions

- Every place a pending CUDA transfer handle or its completion can be discarded was
  audited. The three handle `Drop` implementations and the publication's `Drop` are
  **intentional detachment**: they move the package into the runtime's detached queue
  without waiting, and the queue releases it only after completion is observed (or after
  an explicit successful stream synchronise proves completion). The `wait()` error paths
  consume `self` and let the same `Drop` retain the package with its failed completion;
  no owner is returned when completion is unproven. Deliberate `drop(handle)` follows the
  same path; `core::mem::forget` is an intentional leak that does not detach.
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
- One more **bug** was found at a pending-transfer submission: `download_into` did not
  check the pinned buffer length against the published payload, so a short buffer would
  have received an out-of-bounds D2H write. It now rejects the mismatch before enqueueing,
  matching `download_pending`'s length check.
- Deliberate detachment is documented on the owning queue (`CudaRuntime::detach` and
  `Detached`) and on the public submission/handle APIs.

### Per-site verdicts

| Site (`file:line`) | Discard / retention path | Verdict |
| --- | --- | --- |
| `crates/tenferro-gpu/src/cuda/pending.rs:130` | `PendingUpload::drop` moves package and completion into the detached queue | intentional detachment |
| `crates/tenferro-gpu/src/cuda/pending.rs:219` | `PendingDownload::drop` moves package and completion into the detached queue | intentional detachment |
| `crates/tenferro-gpu/src/cuda/publication.rs:259` | `PublicationDownload::drop` moves the pinned buffer and completion into the detached queue | intentional detachment |
| `crates/tenferro-gpu/src/cuda/publication.rs:192` | `SourcePublication::drop` moves the retained value and frontier into the detached queue | intentional detachment |
| `crates/tenferro-gpu/src/cuda/pending.rs:108` | `PendingUpload::wait` completion error drops `self`; `Drop` retains the package with the failed completion | intentional (unproven completion, no owner returned) |
| `crates/tenferro-gpu/src/cuda/pending.rs:198` | `PendingDownload::wait` completion error follows the same failed-completion retention path | intentional (unproven completion, no owner returned) |
| `crates/tenferro-gpu/src/cuda/publication.rs:244` | `PublicationDownload::wait` completion error retains the buffer with the failed completion | intentional (unproven completion, no owner returned) |
| `crates/tenferro-gpu/src/cuda/transfer.rs:261` | `upload_pending` pre-admission rejection returns the package unchanged | intentional refusal, not a discard |
| `crates/tenferro-gpu/src/cuda/transfer.rs:378` | `download_pending` pre-admission rejection returns the package unchanged | intentional refusal, not a discard |
| `crates/tenferro-gpu/src/cuda/transfer.rs:316` | `upload_pending` `with_raw` seal failure or `checkpoint` failure after the H2D copy was enqueued previously dropped source and destination | **bug, fixed** (retained with no completion until a proven synchronise) |
| `crates/tenferro-gpu/src/cuda/transfer.rs:399` | `download_pending` failure from `submit_download` after the D2H copy was enqueued previously dropped value and pinned buffer | **bug, fixed** (retained with no completion until a proven synchronise) |
| `crates/tenferro-gpu/src/cuda/publication.rs:173` | `SourcePublication::download_into` failure from `submit_download` after the D2H copy was enqueued previously dropped the pinned buffer | **bug, fixed** (buffer retained; publication keeps the value) |
| `crates/tenferro-gpu/src/cuda/publication.rs:163` | `download_into` accepted a pinned buffer shorter than the published payload and enqueued an out-of-bounds D2H copy | **bug, fixed** (validated before enqueueing) |
| `crates/tenferro-gpu/src/cuda/runtime.rs:1311` | `CudaRuntime::detach` owns deliberate detachment entries for handle drops and post-enqueue failures | intentional |
| `crates/tenferro-gpu/src/cuda/runtime.rs:1330` | `retire_detached_with` polls out of the queue lock and keeps entries whose completion is unproven | intentional |
| `crates/tenferro-gpu/src/cuda/runtime.rs:1358` | `retire_detached_locked` runs only after a successful synchronise; releases completionless entries only then | intentional |
| `crates/tenferro-gpu/src/cuda/runtime.rs:1368` | `retire_detached` keeps pending, failed and completionless entries | intentional |
| `crates/tenferro-gpu/src/cuda/runtime.rs:1374` | `synchronize_best_effort` releases completionless entries only when its synchronise succeeded | intentional |
| `crates/tenferro-gpu/src/cuda/runtime.rs:1391` | `CudaRuntimeState::drop` clears detached packages only after a proved synchronise; otherwise leaks them with the runtime | intentional |
| `crates/tenferro-gpu/src/cuda/engine.rs:522` | `CudaEngine::pending_runs` retires event-domain runs, not pending host transfer handles; drop path synchronises best effort | intentional, outside the pending-transfer handle family |
| `crates/tenferro-gpu/tests/seam_publication.rs:49` | test deliberately discards a submitted upload handle with `let _ =` to queue work | intentional test detachment |
| `crates/tenferro-gpu/tests/pending_upload.rs:137`, `crates/tenferro-gpu/tests/pending_download.rs:164`, `crates/tenferro-gpu/tests/seam_publication.rs:152` | `core::mem::forget` leaks a handle in place rather than detaching it | intentional leak (documented) |
| `crates/tenferro-gpu/src/cuda/runtime.rs:899` | `copy_to` drops its observation `Completion` while the returned tensor owns the destination; dropping the observation handle frees no in-flight buffer | intentional |

Pending-transfer `Option` fields are move-only slots written once by the constructor and
taken at most once by `wait` or `Drop`; there is no overwrite path. Plan and cache
replacement (`PreparedFusion`, cuTENSOR plans, prepared dispatchers) holds no
`PendingUpload`, `PendingDownload` or `PublicationDownload` handle, so replacing one
does not discard a pending host transfer.

Verdict count: **19 intentional, 4 bug (all fixed)**.

### Non-pending-handle paths checked and excluded

- `raw::Session::upload_bytes` is an asynchronous raw-scope copy with no pending handle,
  and `raw::Session::download_tensor` is the blocking raw readback with a reused staging
  slot; neither returns or owns a `PendingUpload`, `PendingDownload` or
  `PublicationDownload`. Two pre-existing error-path retention risks were observed there
  (retaining the owned host bytes after enqueue in `upload_bytes`, and leaving a cached
  staging buffer in the slot after a failed barrier in `download_tensor`). They are not
  pending-transfer handle discards and are left as a follow-up rather than expanded into
  this issue.

### Documentation and code inconsistencies found

- `docs/design/owning-pending-transfers-1945-u4.md` specifies
  `TransferSubmitError::Unproven` and `CompletionUnproven`, and says a post-enqueue
  submission failure keeps the package provider-private. The current code exposes
  `TransferSubmitError::Runtime` and previously dropped the package on that path. This
  change keeps the existing error type (no API change) and restores the documented
  provider-private retention for post-enqueue failures.
- `docs/design/source-publication-1945-u4.md` still specifies `unsafe fn publish(&mut self, value)`
  and a `PublicationAdmissionError::Unproven` variant; the current API is
  `CudaEngine::publish(&mut self, value) -> Result<SourcePublication, ...>` (ownership moved
  in, safe call) with `Rejected` and `Runtime` variants, and `download_into` borrows
  `&self` rather than consuming the publication. Left unchanged because this issue only
  permits method-doc changes to the publication surface.

## Verification conclusions and constraints

- CPU-only unit tests cover the failed-submission pre/post-enqueue retention decision,
  the completionless detached-entry rule, and the download-buffer length validation; the
  CUDA trybuild contract remains compile-only on this host.
- The three fixed post-enqueue failure sites are reached only when a real CUDA submission
  enqueues a copy and then fails to seal or record its completion event. Fault injection
  or a device fault test on a CUDA runner is still required to exercise those branches
  end to end; no device result is claimed here. The existing device lifecycle suites
  (`pending_upload.rs`, `pending_download.rs`, `seam_publication.rs`) cover successful
  completion and drop-before-completion retirement but do not inject asynchronous
  completion failures; that fault coverage remains unverified without a CUDA device.

//! The prepared-plan memo in front of the prepared-plan cache (tenferro-rs#2772).
//!
//! `Runtime::prepare` can build the prepared-plan cache key only from the
//! *result* of resolution: the root identity carries the resolved placement,
//! the operation bindings, the input endpoints and the extension planning
//! identities, and the key's whole-identity digest is computed from that
//! identity. So every call, including one the cache will answer, pays the
//! resolution and a hash over the identity it just produced.
//!
//! This memo answers a repeated prepare of the same program with the plan the
//! cache handed out last time, keyed on what is known *before* resolution:
//! the program object, the runtime, the snapshot epoch, the compiler options,
//! the input signature and the prepare options. Everything in that key is either
//! pointer identity or an equality check over a small value, so a memo hit costs
//! no resolution, no hashing and no cache probe.
//!
//! What makes a hit sound is what the prepared-plan cache already assumes: the
//! resolution is a deterministic function of the program, the compiler options,
//! the signature, the prepare options and the runtime snapshot (that is why a
//! re-traced program with the same signature hits the same entry, and why
//! `epoch` is part of the identity). The memo additionally requires the *same*
//! program object. That is stricter than the freedom the cache key allows (the
//! cache compares normalized semantics, the memo the very same allocation), but
//! on its own it is not sufficient: one `Arc<SemanticProgram>` can be prepared
//! under different `CompilerOptions` (`GraphCompiler::set_compiler_options`
//! between two `compile_frozen_program` calls on one `FrozenProgram`), so the
//! compiler options are part of the key exactly as they are part of the cache
//! identity. With them in the key, every input of the identity that this memo
//! can name is pinned down here too; what the memo cannot see before the
//! resolution is the resolved placement, the planning key and the extension
//! payloads, and those are deterministic functions of the key at a fixed
//! snapshot.
//!
//! # What it holds, and why it cannot become a second unbounded cache
//!
//! Both the program and the plan are held weakly. A memo entry therefore
//! retains no prepared plan at all: the plan stays alive only as long as
//! something else holds it, normally the prepared-plan cache. An entry answers
//! only while its `Weak<PreparedProgram>` still upgrades, and what keeps that
//! true is a strong reference, not the cache entry: an entry or byte bound can
//! evict the cache's copy while the caller that prepared it still holds the
//! `Arc`, and then a memo lookup still answers with that plan. The answer stays
//! sound because a plan is immutable and this key proves it applies, but it is
//! a hit the cache no longer owns — the memo is not a mirror of the cache's
//! contents, it is a proof that the plan in hand is the one the cache handed
//! out for this key. What ends an answer for certain is dropping the last strong
//! reference to the plan or to the program, an epoch that is no longer current,
//! and `clear_prepared_cache`, which clears the memo with the cache so
//! "cleared" keeps meaning "the next prepare does the work". The only memory an
//! entry owns is its own key (the signature, the compiler options and the
//! prepare options), the entry count is bounded by the prepared-plan cache's own
//! entry limit, and entries for a superseded epoch are dropped on the next
//! insert.
//!
//! A hit does not refresh any recency: the memo has no eviction order of its
//! own (it drops the oldest entry on overflow) and it does not touch the cache's
//! LRU order, so replaying a plan through the memo does not keep the cache's
//! copy of it alive against its own byte or entry bound.
//!
//! # Owner, bounds and accounting
//!
//! The memo is owned by the runtime state's cache set, next to the prepared-plan
//! cache it fronts, so it has no separate configuration: it takes the prepared
//! cache's entry limit (128 entries unless the caller configured the prepared
//! cache otherwise, see `PreparedPlanCacheLimits`), it is cleared by the same
//! `clear_prepared_cache` and `clear_caches`, and the bytes its keys retain are
//! reported in the aggregate prepared-plan `retained_bytes` (see
//! [`PreparedPlanMemo::retained_bytes`]).
//!
//! A lookup is a lock of one runtime-global `Mutex` plus a linear scan of at
//! most that many entries comparing pointers and small values; it is not a hash
//! table and it does not shard, so the cost of a hit grows with the entry limit
//! and two prepares on one runtime serialize on that lock. That is cheaper than
//! the resolution and identity hash a hit replaces, but it is not free.

use std::mem::size_of;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use super::identity::{RuntimeEpoch, RuntimeId};
use super::policy::PrepareOptions;
use super::preparation::PreparedProgram;
use super::signature::InputSignature;
use crate::compiler::CompilerOptions;
use crate::program::SemanticProgram;

/// Everything a memo hit proves about the prepared plan it returns.
///
/// A memo entry matches this key exactly when the plan was prepared for the
/// same program object, the same runtime at the same epoch, the same compiler
/// options, the same input signature and the same prepare options.
pub(crate) struct PreparedPlanMemoKey<'a> {
    pub(crate) program: &'a Arc<SemanticProgram>,
    pub(crate) runtime_id: RuntimeId,
    pub(crate) epoch: RuntimeEpoch,
    /// Part of the cache identity (`identity.compiler_options`), and not fixed
    /// per program: two `CompiledGraph`s built from one `FrozenProgram` before
    /// and after `GraphCompiler::set_compiler_options` share the semantic
    /// program and differ only here.
    pub(crate) compiler_options: CompilerOptions,
    pub(crate) signature: &'a InputSignature,
    pub(crate) options: &'a PrepareOptions,
}

struct PreparedPlanMemoEntry {
    program: Weak<SemanticProgram>,
    runtime_id: RuntimeId,
    epoch: RuntimeEpoch,
    compiler_options: CompilerOptions,
    signature: InputSignature,
    options: PrepareOptions,
    plan: Weak<PreparedProgram>,
}

impl PreparedPlanMemoEntry {
    /// Whether this entry was created for `key` (ignoring whether its plan is
    /// still alive).
    fn names(&self, key: &PreparedPlanMemoKey<'_>) -> bool {
        self.runtime_id == key.runtime_id
            && self.epoch == key.epoch
            && self.compiler_options == key.compiler_options
            && Weak::ptr_eq(&self.program, &Arc::downgrade(key.program))
            && self.signature == *key.signature
            && self.options == *key.options
    }

    /// The plan this entry names, if it still names `key` and the plan is
    /// still alive.
    fn matching(&self, key: &PreparedPlanMemoKey<'_>) -> Option<Arc<PreparedProgram>> {
        if !self.names(key) {
            return None;
        }
        self.plan.upgrade()
    }

    /// Whether the entry can never answer again: its plan or its program was
    /// dropped, or its epoch was superseded.
    fn is_stale(&self, epoch: RuntimeEpoch) -> bool {
        self.epoch != epoch || self.plan.strong_count() == 0 || self.program.strong_count() == 0
    }
}

/// Memo of prepared plans keyed by the inputs from before resolution.
///
/// See the module documentation for the invariants a hit relies on.
pub(crate) struct PreparedPlanMemo {
    entries: Mutex<Vec<PreparedPlanMemoEntry>>,
    /// Answers served without a prepared-plan cache probe, reported as
    /// prepared-plan cache hits.
    hits: AtomicU64,
}

impl Default for PreparedPlanMemo {
    fn default() -> Self {
        Self::new()
    }
}

impl PreparedPlanMemo {
    pub(crate) const fn new() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
            hits: AtomicU64::new(0),
        }
    }

    /// The plan a previous prepare with this key produced, if the prepared-plan
    /// cache still holds it.
    pub(crate) fn get(&self, key: &PreparedPlanMemoKey<'_>) -> Option<Arc<PreparedProgram>> {
        // A poisoned memo costs a miss and nothing else: the plan then comes
        // from the prepared-plan cache as it always did.
        let entries = self.entries.lock().ok()?;
        let plan = entries.iter().find_map(|entry| entry.matching(key))?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(plan)
    }

    /// Answers that skipped the prepared-plan cache probe, since the last
    /// [`Self::clear`].
    pub(crate) fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Logical bytes this memo retains: the entry records and the shapes and
    /// strides of the signatures they carry.
    ///
    /// The plans an entry names are weak references, so the prepared-plan cache
    /// owns and accounts for them, not the memo.
    pub(crate) fn retained_bytes(&self) -> usize {
        let Ok(entries) = self.entries.lock() else {
            return 0;
        };
        entries
            .iter()
            .map(|entry| {
                size_of::<PreparedPlanMemoEntry>()
                    + entry
                        .signature
                        .entries()
                        .iter()
                        .map(|input| {
                            size_of::<super::signature::InputSignatureEntry>()
                                + (input.shape().len() + input.strides().len()) * size_of::<usize>()
                        })
                        .sum::<usize>()
            })
            .sum()
    }

    /// Record `plan` as the answer for `key`, dropping entries that can never
    /// answer again and keeping at most `max_entries`.
    pub(crate) fn insert(
        &self,
        key: &PreparedPlanMemoKey<'_>,
        plan: &Arc<PreparedProgram>,
        max_entries: usize,
    ) {
        if max_entries == 0 {
            return;
        }
        let Ok(mut entries) = self.entries.lock() else {
            return;
        };
        entries.retain(|entry| !entry.is_stale(key.epoch) && !entry.names(key));
        while entries.len() >= max_entries {
            entries.remove(0);
        }
        entries.push(PreparedPlanMemoEntry {
            program: Arc::downgrade(key.program),
            runtime_id: key.runtime_id,
            epoch: key.epoch,
            compiler_options: key.compiler_options,
            signature: key.signature.clone(),
            options: key.options.clone(),
            plan: Arc::downgrade(plan),
        });
    }

    /// Forget every entry.
    pub(crate) fn clear(&self) {
        if let Ok(mut entries) = self.entries.lock() {
            entries.clear();
        }
        self.hits.store(0, Ordering::Relaxed);
    }

    /// Number of entries, for tests.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries
            .lock()
            .map(|entries| entries.len())
            .unwrap_or(0)
    }
}

// INVARIANT: The remaining tests cover the private `CufftPlanEntry` lifecycle,
// its shared fake cuFFT state, and directly coupled key/retained-byte metadata;
// independent production-source contract scans live in `source_contract.rs`.
use std::ffi::c_void;
use std::hash::Hasher;
use std::mem::size_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use tenferro_gpu::cuda::CudaRuntime;

use super::super::descriptor::{
    CufftDirection, CufftPlanDescriptor, CufftPlanKey, CufftPlanUse, CufftTransformKind,
};
use super::super::error::CudaFftError;
use super::super::ffi::{
    CufftApi, CufftHandle, CufftLibrary, CufftStatus, CUFFT_ALLOC_FAILED, CUFFT_EXEC_FAILED,
    CUFFT_INVALID_PLAN, CUFFT_SUCCESS,
};
use super::super::plan::{
    build_plan, defer_entry_resources, destroy_entry_resources, destroy_handle,
    merge_execution_errors, plan_key_discriminator_matches, report_cleanup_failures,
    retained_entry_bytes, with_cufft_plan_for_batch, CufftCleanup, CufftPlanEntry,
};

#[derive(Default)]
struct FakeState {
    calls: Vec<&'static str>,
    failure: Option<&'static str>,
    cleanup_failure: Option<&'static str>,
    workspace_bytes: usize,
    /// When positive, a query or a plan reports this many bytes per batched
    /// line instead of `workspace_bytes`.
    queried_line_bytes: usize,
    planned_line_bytes: usize,
}

static TEST_LOCK: Mutex<()> = Mutex::new(());
static TEST_STATE: OnceLock<Mutex<FakeState>> = OnceLock::new();

fn state() -> &'static Mutex<FakeState> {
    TEST_STATE.get_or_init(|| Mutex::new(FakeState::default()))
}

fn test_lock() -> MutexGuard<'static, ()> {
    TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn reset_state(workspace_bytes: usize, failure: Option<&'static str>) {
    reset_state_with_cleanup(workspace_bytes, failure, None);
}

fn reset_state_with_cleanup(
    workspace_bytes: usize,
    failure: Option<&'static str>,
    cleanup_failure: Option<&'static str>,
) {
    let mut state = state()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *state = FakeState {
        workspace_bytes,
        failure,
        cleanup_failure,
        ..FakeState::default()
    };
}

fn record(call: &'static str) {
    state()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .calls
        .push(call);
}

fn failed(stage: &'static str) -> bool {
    state()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .failure
        .is_some_and(|failure| failure == stage || failure == "both")
}

fn cleanup_failed(stage: &'static str) -> bool {
    state()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .cleanup_failure
        .is_some_and(|failure| failure == stage || failure == "both")
}

extern "C" fn fake_create(handle: *mut CufftHandle) -> CufftStatus {
    record("create");
    if failed("create") {
        return CUFFT_INVALID_PLAN;
    }
    // SAFETY: the fake test table receives the valid output slot supplied by
    // the construction helper, just like cufftCreate's C ABI contract.
    unsafe { *handle = 7 };
    CUFFT_SUCCESS
}

extern "C" fn fake_set_auto_allocation(_handle: CufftHandle, _enabled: i32) -> CufftStatus {
    record("set_auto_allocation");
    if failed("set_auto_allocation") {
        CUFFT_ALLOC_FAILED
    } else {
        CUFFT_SUCCESS
    }
}

extern "C" fn fake_get_size_many_64(
    _handle: CufftHandle,
    _rank: i32,
    _n: *mut i64,
    _inembed: *mut i64,
    _istride: i64,
    _idist: i64,
    _onembed: *mut i64,
    _ostride: i64,
    _odist: i64,
    _kind: i32,
    batch: i64,
    work_size: *mut usize,
) -> CufftStatus {
    record("get_size_many_64");
    if failed("get_size_many_64") {
        return CUFFT_INVALID_PLAN;
    }
    let line_bytes = state()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .queried_line_bytes;
    // SAFETY: the fake test table receives the valid output slot supplied by
    // the construction helper, just like cufftGetSizeMany64's C ABI contract.
    unsafe { *work_size = batch as usize * line_bytes };
    CUFFT_SUCCESS
}

extern "C" fn fake_make_plan_many_64(
    _handle: CufftHandle,
    _rank: i32,
    _n: *mut i64,
    _inembed: *mut i64,
    _istride: i64,
    _idist: i64,
    _onembed: *mut i64,
    _ostride: i64,
    _odist: i64,
    _kind: i32,
    batch: i64,
    work_size: *mut usize,
) -> CufftStatus {
    record("make_plan_many_64");
    if failed("make_plan_many_64") {
        return CUFFT_INVALID_PLAN;
    }
    let state = state()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let workspace_bytes = match state.planned_line_bytes {
        0 => state.workspace_bytes,
        line_bytes => batch as usize * line_bytes,
    };
    // SAFETY: the fake test table receives the valid output slot supplied by
    // the construction helper, just like cufftMakePlanMany64's C ABI contract.
    unsafe { *work_size = workspace_bytes };
    CUFFT_SUCCESS
}

extern "C" fn fake_set_work_area(_handle: CufftHandle, _workspace: *mut c_void) -> CufftStatus {
    record("set_work_area");
    if failed("set_work_area") {
        CUFFT_EXEC_FAILED
    } else {
        CUFFT_SUCCESS
    }
}

extern "C" fn fake_set_stream(_handle: CufftHandle, _stream: *mut c_void) -> CufftStatus {
    record("set_stream");
    CUFFT_SUCCESS
}

extern "C" fn fake_exec_c2c(
    _handle: CufftHandle,
    _input: *mut c_void,
    _output: *mut c_void,
    _direction: i32,
) -> CufftStatus {
    record("exec_c2c");
    CUFFT_SUCCESS
}

extern "C" fn fake_exec_r2c(
    _handle: CufftHandle,
    _input: *mut c_void,
    _output: *mut c_void,
) -> CufftStatus {
    CUFFT_SUCCESS
}

extern "C" fn fake_exec_c2r(
    _handle: CufftHandle,
    _input: *mut c_void,
    _output: *mut c_void,
) -> CufftStatus {
    CUFFT_SUCCESS
}

extern "C" fn fake_exec_z2z(
    _handle: CufftHandle,
    _input: *mut c_void,
    _output: *mut c_void,
    _direction: i32,
) -> CufftStatus {
    CUFFT_SUCCESS
}

extern "C" fn fake_exec_d2z(
    _handle: CufftHandle,
    _input: *mut c_void,
    _output: *mut c_void,
) -> CufftStatus {
    CUFFT_SUCCESS
}

extern "C" fn fake_exec_z2d(
    _handle: CufftHandle,
    _input: *mut c_void,
    _output: *mut c_void,
) -> CufftStatus {
    CUFFT_SUCCESS
}

extern "C" fn fake_destroy(_handle: CufftHandle) -> CufftStatus {
    record("destroy");
    if failed("destroy") {
        CUFFT_INVALID_PLAN
    } else {
        CUFFT_SUCCESS
    }
}

fn fake_api() -> CufftApi {
    CufftApi {
        create: fake_create,
        set_auto_allocation: fake_set_auto_allocation,
        get_size_many_64: fake_get_size_many_64,
        make_plan_many_64: fake_make_plan_many_64,
        set_work_area: fake_set_work_area,
        set_stream: fake_set_stream,
        exec_c2c: fake_exec_c2c,
        exec_r2c: fake_exec_r2c,
        exec_c2r: fake_exec_c2r,
        exec_z2z: fake_exec_z2z,
        exec_d2z: fake_exec_d2z,
        exec_z2d: fake_exec_z2d,
        destroy: fake_destroy,
    }
}

#[derive(Clone)]
struct FakeRuntime;

impl CufftCleanup for FakeRuntime {
    fn with_context<R2>(
        &self,
        _op: &'static str,
        f: impl FnOnce() -> Result<R2, CudaFftError>,
    ) -> Result<R2, CudaFftError> {
        record("set_current");
        if cleanup_failed("set_current") {
            Err(CudaFftError::test_interop("set_current"))
        } else {
            f()
        }
    }
}

#[derive(Clone)]
struct TrackedRuntime {
    witness: Arc<()>,
}

impl TrackedRuntime {
    fn new(witness: Arc<()>) -> Self {
        Self { witness }
    }
}

impl CufftCleanup for TrackedRuntime {
    fn with_context<R2>(
        &self,
        _op: &'static str,
        f: impl FnOnce() -> Result<R2, CudaFftError>,
    ) -> Result<R2, CudaFftError> {
        let _ = &self.witness;
        record("set_current");
        if cleanup_failed("set_current") {
            Err(CudaFftError::test_interop("set_current"))
        } else {
            f()
        }
    }
}

fn descriptor() -> CufftPlanDescriptor {
    CufftPlanDescriptor::new(CufftTransformKind::C2c32, CufftDirection::Forward, 8, 3)
        .unwrap_or_else(|_| unreachable!("test descriptor is valid"))
}

fn calls() -> Vec<&'static str> {
    state()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .calls
        .clone()
}

#[test]
fn successful_construction_uses_required_cufft_order() {
    let _lock = test_lock();
    reset_state(128, None);
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());

    let (handle, workspace_bytes, _) = build_plan(Arc::clone(&library), FakeRuntime, descriptor())
        .unwrap_or_else(|_| unreachable!("fake plan should build"));

    assert_eq!(workspace_bytes, 128);
    assert_eq!(
        calls(),
        vec!["create", "set_auto_allocation", "make_plan_many_64"]
    );
    let mut handle = Some(handle);
    let failures = destroy_handle(&FakeRuntime, &library, &mut handle);
    assert!(failures.is_empty());
    assert_eq!(
        calls(),
        vec![
            "create",
            "set_auto_allocation",
            "make_plan_many_64",
            "set_current",
            "destroy",
        ]
    );
    assert!(handle.is_none());
}

fn limited_descriptor(batch: usize, limit: usize) -> CufftPlanDescriptor {
    CufftPlanDescriptor::in_place_c2c(
        CufftTransformKind::C2c32,
        CufftDirection::Forward,
        8,
        batch,
        3,
        24,
        Some(limit),
    )
    .unwrap_or_else(|_| unreachable!("test descriptor is valid"))
}

fn report_line_bytes(queried: usize, planned: usize) {
    let mut state = state()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    state.queried_line_bytes = queried;
    state.planned_line_bytes = planned;
}

#[test]
fn a_limited_plan_shrinks_its_batch_before_it_is_made() {
    let _lock = test_lock();
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());

    // 10 lines need 1000 bytes; 3 lines fit in 399.
    reset_state(0, None);
    report_line_bytes(100, 100);
    let (_, workspace_bytes, batch) = build_plan(
        Arc::clone(&library),
        FakeRuntime,
        limited_descriptor(10, 399),
    )
    .unwrap_or_else(|error| panic!("a shrunk plan should build: {error}"));
    assert_eq!((workspace_bytes, batch), (300, 3));
    assert_eq!(
        calls(),
        vec![
            "create",
            "set_auto_allocation",
            "get_size_many_64",
            "get_size_many_64",
            "make_plan_many_64",
        ]
    );

    // A request of exactly the limit is not split.
    reset_state(0, None);
    report_line_bytes(100, 100);
    let (_, workspace_bytes, batch) =
        build_plan(library, FakeRuntime, limited_descriptor(10, 1000))
            .unwrap_or_else(|error| panic!("a fitting plan should build: {error}"));
    assert_eq!((workspace_bytes, batch), (1000, 10));
}

#[test]
fn a_line_above_the_limit_is_refused_before_a_plan_is_made() {
    let _lock = test_lock();
    reset_state(0, None);
    report_line_bytes(400, 400);
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());

    let error = build_plan(library, FakeRuntime, limited_descriptor(10, 399))
        .expect_err("one oversized line cannot be split");
    assert!(
        matches!(
            error,
            CudaFftError::WorkAreaLimit {
                n: 8,
                required: 400,
                limit: 399,
            }
        ),
        "{error}"
    );
    let calls = calls();
    assert!(!calls.contains(&"make_plan_many_64"), "{calls:?}");
    assert_eq!(calls.last(), Some(&"destroy"), "{calls:?}");
}

#[test]
fn a_plan_larger_than_its_query_is_made_again_with_fewer_lines() {
    let _lock = test_lock();
    reset_state(0, None);
    // Two lines are queried at 200 bytes but planned at 202; one line fits.
    report_line_bytes(100, 101);
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());

    let (_, workspace_bytes, batch) = build_plan(library, FakeRuntime, limited_descriptor(2, 200))
        .unwrap_or_else(|error| panic!("a smaller batch should build: {error}"));
    assert_eq!((workspace_bytes, batch), (101, 1));
    // The oversized plan is gone before the next handle exists.
    assert_eq!(
        calls(),
        vec![
            "create",
            "set_auto_allocation",
            "get_size_many_64",
            "make_plan_many_64",
            "set_current",
            "destroy",
            "create",
            "set_auto_allocation",
            "get_size_many_64",
            "make_plan_many_64",
        ]
    );
}

#[test]
fn a_one_line_plan_above_the_limit_is_refused_with_its_own_size() {
    let _lock = test_lock();
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());
    // The query always fits. With one line the plan does not, whether the
    // request had one line or was reduced to it.
    for (lines, plans) in [(1, 1), (2, 2)] {
        reset_state(0, None);
        report_line_bytes(100, 201);
        let error = build_plan(
            Arc::clone(&library),
            FakeRuntime,
            limited_descriptor(lines, 200),
        )
        .expect_err("one oversized line cannot be split");
        assert!(
            matches!(
                error,
                CudaFftError::WorkAreaLimit {
                    n: 8,
                    required: 201,
                    limit: 200,
                }
            ),
            "{error}"
        );
        let calls = calls();
        let count = |name| calls.iter().filter(|&&call| call == name).count();
        assert_eq!(count("make_plan_many_64"), plans, "{calls:?}");
        assert_eq!(count("destroy"), plans, "{calls:?}");
        assert_eq!(calls.last(), Some(&"destroy"));
    }
}

#[test]
fn a_failed_size_query_destroys_the_handle() {
    let _lock = test_lock();
    reset_state(0, Some("get_size_many_64"));
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());

    let error = build_plan(library, FakeRuntime, limited_descriptor(2, 200))
        .expect_err("the query status must surface");
    assert!(
        matches!(
            error,
            CudaFftError::CufftStatus {
                function: "cufftGetSizeMany64",
                status: CUFFT_INVALID_PLAN,
            }
        ),
        "{error}"
    );
    assert_eq!(calls().last(), Some(&"destroy"));
}

#[test]
fn merge_execution_errors_combines_primary_and_suppressed() {
    let execution_error = Some(CudaFftError::CufftStatus {
        function: "cufftExecC2C",
        status: CUFFT_EXEC_FAILED,
    });
    let synchronization_error = Some(CudaFftError::test_interop("cufft_execute_synchronize"));

    let result = merge_execution_errors(execution_error, synchronization_error);
    let CudaFftError::WithSuppressed {
        primary,
        suppressed,
    } = result.expect_err("both captured errors must be combined")
    else {
        panic!("expected primary and suppressed typed errors");
    };
    assert!(matches!(
        *primary,
        CudaFftError::CufftStatus {
            function: "cufftExecC2C",
            status: CUFFT_EXEC_FAILED,
        }
    ));
    assert!(matches!(*suppressed, CudaFftError::Interop { .. }));
}

#[test]
fn merge_execution_errors_returns_execution_error_only() {
    let result = merge_execution_errors(
        Some(CudaFftError::test_interop("cufft_execute_vendor")),
        None,
    );
    let error = result.expect_err("the execution error alone must be returned");
    assert!(matches!(error, CudaFftError::Interop { .. }));
}

#[test]
fn merge_execution_errors_returns_synchronization_error_only() {
    let result = merge_execution_errors(
        None,
        Some(CudaFftError::test_interop("cufft_execute_synchronize")),
    );
    let error = result.expect_err("the synchronization error alone must be returned");
    assert!(matches!(error, CudaFftError::Interop { .. }));
}

#[test]
fn merge_execution_errors_ok_when_both_none() {
    assert!(merge_execution_errors(None, None).is_ok());
}

#[test]
fn zero_batch_plan_gate_skips_invalid_loader_and_plan_creation() {
    let mut load_calls = 0;
    let mut plan_calls = 0;
    let plan = with_cufft_plan_for_batch(0, || {
        load_calls += 1;
        plan_calls += 1;
        Err::<(), _>(CudaFftError::NoLibraryCandidates)
    })
    .unwrap_or_else(|_| unreachable!("zero-batch gate should not fail"));

    assert!(plan.is_none());
    assert_eq!(load_calls, 0);
    assert_eq!(plan_calls, 0);
}

#[test]
fn nonzero_batch_plan_gate_loads_and_creates_once() {
    let mut load_calls = 0;
    let mut plan_calls = 0;
    let plan = with_cufft_plan_for_batch(1, || {
        load_calls += 1;
        plan_calls += 1;
        Ok::<_, CudaFftError>(7)
    })
    .unwrap_or_else(|_| unreachable!("nonzero-batch gate should invoke the closure"));

    assert_eq!(plan, Some(7));
    assert_eq!(load_calls, 1);
    assert_eq!(plan_calls, 1);
}

#[test]
fn plan_retirement_destroys_under_the_context_without_waiting_on_the_stream() {
    let _lock = test_lock();
    reset_state(128, None);
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());
    let (handle, ..) = build_plan(Arc::clone(&library), FakeRuntime, descriptor())
        .unwrap_or_else(|_| unreachable!("fake plan should build"));

    let mut handle = Some(handle);
    let failures = destroy_handle(&FakeRuntime, &library, &mut handle);

    assert!(failures.is_empty());
    // `CufftCleanup` exposes no stream-wait step, so retirement can only
    // activate the context and destroy the handle (#2206).
    assert_eq!(
        calls(),
        vec![
            "create",
            "set_auto_allocation",
            "make_plan_many_64",
            "set_current",
            "destroy"
        ]
    );
    assert!(handle.is_none());
}

#[test]
fn retirement_retains_resources_when_the_context_cannot_be_activated() {
    let _lock = test_lock();
    reset_state(128, None);
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());
    let (handle, ..) = build_plan(Arc::clone(&library), FakeRuntime, descriptor())
        .unwrap_or_else(|_| unreachable!("fake plan should build"));

    reset_state_with_cleanup(128, None, Some("set_current"));
    let mut handle = Some(handle);
    let failures = destroy_handle(&FakeRuntime, &library, &mut handle);

    assert!(failures.context.is_some());
    assert!(failures.destroy.is_none());
    assert!(failures.resources_deferred);
    assert_eq!(calls().iter().filter(|&&call| call == "destroy").count(), 0);
}

#[test]
fn construction_drop_defers_resources_when_the_context_cannot_be_activated() {
    let _lock = test_lock();
    reset_state_with_cleanup(128, Some("make_plan_many_64"), Some("set_current"));
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());
    let witness = Arc::new(());
    let runtime = TrackedRuntime::new(Arc::clone(&witness));
    let result = build_plan(Arc::clone(&library), runtime, descriptor());

    assert!(result.is_err());
    assert_eq!(Arc::strong_count(&library), 2);
    assert_eq!(Arc::strong_count(&witness), 2);
    assert_eq!(calls().iter().filter(|&&call| call == "destroy").count(), 0);
}

#[test]
fn retirement_failure_leaks_complete_lifetime_witness_bundle() {
    let _lock = test_lock();
    reset_state(128, None);
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());
    let (handle, ..) = build_plan(Arc::clone(&library), FakeRuntime, descriptor())
        .unwrap_or_else(|_| unreachable!("fake plan should build"));

    let witness = Arc::new(());
    let runtime = TrackedRuntime::new(Arc::clone(&witness));
    reset_state_with_cleanup(128, None, Some("set_current"));
    let failures = destroy_entry_resources(&runtime, &library, handle);

    assert!(failures.context.is_some());
    assert!(failures.resources_deferred);
    assert_eq!(Arc::strong_count(&library), 2);
    assert_eq!(Arc::strong_count(&witness), 3);
    assert_eq!(calls().iter().filter(|&&call| call == "destroy").count(), 0);
}

/// A plan whose execution barrier failed must not be destroyed by `Drop`: its
/// queued work is unproven, so the handle and both lifetime witnesses are
/// leaked rather than dropped under in-flight vendor work (#967, #2206).
#[test]
fn unproven_entry_drop_leaks_complete_lifetime_witness_bundle() {
    let _lock = test_lock();
    reset_state(128, None);
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());
    let (handle, ..) = build_plan(Arc::clone(&library), FakeRuntime, descriptor())
        .unwrap_or_else(|_| unreachable!("fake plan should build"));

    let witness = Arc::new(());
    let runtime = TrackedRuntime::new(Arc::clone(&witness));
    let failures = defer_entry_resources(&runtime, &library, handle);

    assert!(failures.resources_deferred);
    assert!(failures.is_deferred_only());
    assert_eq!(Arc::strong_count(&library), 2);
    assert_eq!(Arc::strong_count(&witness), 3);
    assert_eq!(calls().iter().filter(|&&call| call == "destroy").count(), 0);
    assert_eq!(
        calls()
            .iter()
            .filter(|&&call| call == "set_current")
            .count(),
        0,
        "leaking must not activate the context"
    );
}

#[test]
fn successful_retirement_releases_resources_and_lifetime_witnesses() {
    let _lock = test_lock();
    reset_state(128, None);
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());
    let (handle, ..) = build_plan(Arc::clone(&library), FakeRuntime, descriptor())
        .unwrap_or_else(|_| unreachable!("fake plan should build"));

    let witness = Arc::new(());
    let runtime = TrackedRuntime::new(Arc::clone(&witness));
    let failures = destroy_entry_resources(&runtime, &library, handle);

    assert!(failures.is_empty());
    assert_eq!(Arc::strong_count(&library), 1);
    assert_eq!(Arc::strong_count(&witness), 2);
    assert_eq!(calls().iter().filter(|&&call| call == "destroy").count(), 1);
}

#[test]
fn construction_rolls_back_every_completed_stage_without_double_destroy() {
    for failure in ["set_auto_allocation", "make_plan_many_64"] {
        let _lock = test_lock();
        reset_state(128, Some(failure));
        let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());
        let result = build_plan(Arc::clone(&library), FakeRuntime, descriptor());
        assert!(result.is_err(), "stage {failure} should fail");
        assert_eq!(calls().iter().filter(|&&call| call == "destroy").count(), 1);
        assert_eq!(
            calls()
                .iter()
                .filter(|&&call| call == "make_plan_many_64")
                .count(),
            usize::from(failure != "set_auto_allocation")
        );
    }
}

#[test]
fn failure_before_handle_creation_does_not_destroy_the_handle() {
    let _lock = test_lock();
    reset_state(128, Some("create"));
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());
    let result = build_plan(Arc::clone(&library), FakeRuntime, descriptor());

    assert!(result.is_err());
    assert_eq!(calls(), vec!["create"]);
}

#[test]
fn plan_many_failure_returns_error_and_rolls_back_handle() {
    let _lock = test_lock();
    reset_state(128, Some("make_plan_many_64"));
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());
    let result = build_plan(Arc::clone(&library), FakeRuntime, descriptor());

    assert!(result.is_err());
    assert_eq!(calls().iter().filter(|&&call| call == "destroy").count(), 1);
}

#[test]
fn retirement_errors_are_reported_without_panicking() {
    let _lock = test_lock();
    reset_state(128, Some("destroy"));
    let library = super::super::ffi::CufftLibrary::from_api_for_tests(fake_api());
    let (handle, ..) = build_plan(Arc::clone(&library), FakeRuntime, descriptor())
        .unwrap_or_else(|_| unreachable!("fake plan should build"));
    let mut handle = Some(handle);
    reset_state(128, Some("destroy"));

    let result = catch_unwind(AssertUnwindSafe(|| {
        destroy_handle(&FakeRuntime, &library, &mut handle)
    }));
    assert!(result.is_ok());
    let failures = result.unwrap_or_else(|_| unreachable!("retirement must not panic"));
    assert!(failures.context.is_none());
    assert!(failures.destroy.is_some());
    assert!(failures.resources_deferred);
    assert!(handle.is_none());

    let report_result = catch_unwind(AssertUnwindSafe(|| report_cleanup_failures(failures)));
    assert!(report_result.is_ok(), "cleanup reporting must not panic");
}

#[derive(Default)]
struct ConstantHasher;

impl std::hash::Hasher for ConstantHasher {
    fn finish(&self) -> u64 {
        0
    }

    fn write(&mut self, _bytes: &[u8]) {}
}

fn constant_hash<T: std::hash::Hash>(value: &T) -> u64 {
    let mut hasher = ConstantHasher;
    value.hash(&mut hasher);
    hasher.finish()
}

#[test]
fn out_of_place_plans_are_charged_for_host_metadata_only() {
    assert_eq!(
        retained_entry_bytes(CufftPlanUse::OutOfPlace, 10_000_019, 1, 644_972_544),
        host_metadata_bytes()
    );
    assert!(size_of::<CufftPlanEntry>() >= size_of::<usize>());
}

fn host_metadata_bytes() -> usize {
    size_of::<Arc<CufftLibrary>>()
        + size_of::<CudaRuntime>()
        + size_of::<usize>()
        + size_of::<usize>()
        + size_of::<CufftPlanKey>()
        + size_of::<CufftHandle>()
        + size_of::<std::sync::atomic::AtomicBool>()
}

/// Device memory taken by `cufftMakePlanMany64` with auto-allocation off, from
/// `cudaMemGetInfo` before and after, on an A100 with cuFFT 11300.
#[test]
fn in_place_plans_are_charged_at_least_the_device_memory_measured_for_them() {
    // (n, batch, work area, device memory)
    let measured = [
        (8, 1, 8, 2_097_152),
        (1 << 20, 1, 8_388_608, 2_097_152),
        (1 << 27, 1, 2_147_483_648, 2_097_152),
        (100_000_000, 1, 1_600_000_000, 2_097_152),
        (127, 33_026, 264_208, 2_097_152),
        (65_537, 1, 2_101_248, 6_291_456),
        (65_537, 63, 132_270_080, 6_291_456),
        (65_537, 1, 4_200_448, 10_485_760),
        (65_537, 63, 264_540_160, 10_485_760),
        (1_000_003, 1, 32_401_408, 35_651_584),
        (1_000_003, 4, 259_201_024, 69_206_016),
        (10_000_019, 1, 322_486_272, 325_058_560),
        (10_000_019, 1, 644_972_544, 648_019_968),
    ];
    let usage = CufftPlanUse::InPlace {
        work_area_limit: None,
    };
    for (n, batch, workspace_bytes, device_bytes) in measured {
        let charged = retained_entry_bytes(usage, n, batch, workspace_bytes);
        assert!(
            charged >= host_metadata_bytes() + device_bytes,
            "length {n} batch {batch}: {charged} bytes for {device_bytes}"
        );
        // Not so high that a cacheable plan is turned away.
        assert!(
            charged <= host_metadata_bytes() + 2 * device_bytes + 1024,
            "length {n} batch {batch}: {charged} bytes for {device_bytes}"
        );
    }
}

#[test]
fn exact_plan_key_match_rejects_collisions_and_runtime_identity_mismatch() {
    let first = CufftPlanKey::<usize> {
        runtime_identity: 1,
        usage: CufftPlanUse::OutOfPlace,
        device_ordinal: 0,
        kind: CufftTransformKind::C2c32,
        direction: CufftDirection::Forward,
        n: 8,
        batch: 3,
        istride: 3,
        idist: 1,
        ostride: 3,
        odist: 1,
    };
    let different_shape = CufftPlanKey {
        n: 7,
        ..first.clone()
    };
    let different_runtime = CufftPlanKey {
        runtime_identity: 2,
        ..first.clone()
    };

    assert_eq!(constant_hash(&first), constant_hash(&different_shape));
    assert_ne!(first, different_shape);
    assert!(!plan_key_discriminator_matches(&first, &different_shape));
    assert_ne!(first, different_runtime);
    assert!(!plan_key_discriminator_matches(&first, &different_runtime));
}

#[test]
fn in_place_plans_never_match_out_of_place_or_differently_limited_plans() {
    let out_of_place = CufftPlanKey::<usize> {
        runtime_identity: 1,
        usage: CufftPlanUse::OutOfPlace,
        device_ordinal: 0,
        kind: CufftTransformKind::C2c32,
        direction: CufftDirection::Forward,
        n: 8,
        batch: 1,
        istride: 1,
        idist: 8,
        ostride: 1,
        odist: 8,
    };
    let in_place = |work_area_limit| CufftPlanKey {
        usage: CufftPlanUse::InPlace { work_area_limit },
        ..out_of_place.clone()
    };
    // The whole-buffer plan is unlimited; a one-line remainder of a batched
    // axis has the same geometry and must not pick it up.
    let keys = [out_of_place.clone(), in_place(None), in_place(Some(64))];
    for (i, stored) in keys.iter().enumerate() {
        for (j, requested) in keys.iter().enumerate() {
            assert_eq!(plan_key_discriminator_matches(stored, requested), i == j);
            assert_eq!(
                stored.structural_key() == requested.structural_key(),
                i == j
            );
        }
    }
}

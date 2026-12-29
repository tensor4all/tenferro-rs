use std::cell::RefCell;

use super::*;

/// What the cuFFT of a test does and saw.
#[derive(Default)]
struct Fake {
    /// Bytes of work area per line: as estimated, and of a finished plan.
    estimate: usize,
    actual: usize,
    /// The call that fails.
    fails: &'static str,
    /// Every call, with its batch or direction.
    calls: Vec<(&'static str, i64)>,
    alive: i32,
}

thread_local! {
    static FAKE: RefCell<Fake> = RefCell::default();
}

fn called(name: &'static str, value: i64) -> i32 {
    FAKE.with_borrow_mut(|fake| {
        fake.calls.push((name, value));
        if fake.fails == name {
            return 5;
        }
        match name {
            "create" => fake.alive += 1,
            "destroy" => fake.alive -= 1,
            _ => {}
        }
        0
    })
}

unsafe extern "C" fn get_version(_: *mut i32) -> i32 {
    0
}
unsafe extern "C" fn create(handle: *mut Handle) -> i32 {
    // SAFETY: the caller passes one integer.
    unsafe { *handle = 7 };
    called("create", 0)
}
unsafe extern "C" fn set_auto_allocation(_: Handle, on: i32) -> i32 {
    called("auto", on.into())
}
/// # Safety
/// The pointers are those of cuFFT.
unsafe fn sized(name: &'static str, n: [*mut i64; 3], batch: i64, bytes: *mut usize) -> i32 {
    // SAFETY: the caller passes one integer for each.
    let n = n.map(|n| unsafe { *n });
    assert_eq!(n, [8; 3], "the layout is ignored without an embedding");
    FAKE.with_borrow(|fake| {
        let each = if name == "size" {
            fake.estimate
        } else {
            fake.actual
        };
        // SAFETY: as above.
        unsafe { *bytes = each * batch as usize };
    });
    called(name, batch)
}
#[rustfmt::skip]
unsafe extern "C" fn get_size(
    _: Handle, rank: i32, n: *mut i64, from: *mut i64, istride: i64, idist: i64, to: *mut i64,
    ostride: i64, odist: i64, kind: i32, batch: i64, bytes: *mut usize,
) -> i32 {
    assert_eq!((rank, istride, idist, ostride, odist, kind), (1, 3, 1, 3, 1, ffi::Z2Z));
    // SAFETY: forwarded to the caller.
    unsafe { sized("size", [n, from, to], batch, bytes) }
}
#[rustfmt::skip]
unsafe extern "C" fn make_plan(
    _: Handle, rank: i32, n: *mut i64, from: *mut i64, istride: i64, idist: i64, to: *mut i64,
    ostride: i64, odist: i64, kind: i32, batch: i64, bytes: *mut usize,
) -> i32 {
    assert_eq!((rank, istride, idist, ostride, odist, kind), (1, 3, 1, 3, 1, ffi::Z2Z));
    // SAFETY: forwarded to the caller.
    unsafe { sized("make", [n, from, to], batch, bytes) }
}
unsafe extern "C" fn set_work_area(_: Handle, area: *mut c_void) -> i32 {
    called("area", area as i64)
}
unsafe extern "C" fn set_stream(_: Handle, stream: *mut c_void) -> i32 {
    called("stream", stream as i64)
}
unsafe extern "C" fn exec_c2c(_: Handle, _: *mut c_void, _: *mut c_void, _: i32) -> i32 {
    unreachable!("the plan has double precision")
}
unsafe extern "C" fn exec_z2z(_: Handle, from: *mut c_void, to: *mut c_void, sign: i32) -> i32 {
    assert_eq!((from as usize, to as usize), (64, 128));
    called("exec", sign.into())
}
unsafe extern "C" fn destroy(_: Handle) -> i32 {
    called("destroy", 0)
}

static CUFFT: Cufft = Cufft {
    get_version,
    create,
    set_auto_allocation,
    get_size_many: get_size,
    make_plan_many: make_plan,
    set_work_area,
    set_stream,
    exec_c2c,
    exec_z2z,
    destroy,
    _library: None,
};

fn key(batch: usize, work_area_limit: Option<usize>) -> Key {
    Key {
        kind: ffi::Z2Z,
        direction: ffi::INVERSE,
        len: 8,
        batch,
        stride: 3,
        dist: 1,
        in_place: false,
        work_area_limit,
    }
}

/// Plans with work areas of `estimate` and `actual` bytes per line.
fn plan(estimate: usize, actual: usize, key: Key, fails: &'static str) -> Result<Vendor, Error> {
    FAKE.set(Fake {
        estimate,
        actual,
        fails,
        ..Fake::default()
    });
    Vendor::new(&CUFFT, &key)
}

fn calls(name: &str) -> Vec<i64> {
    FAKE.with_borrow(|fake| {
        let calls = fake.calls.iter().filter(|call| call.0 == name);
        calls.map(|call| call.1).collect()
    })
}

fn alive() -> i32 {
    FAKE.with_borrow(|fake| fake.alive)
}

#[test]
fn a_plan_without_a_limit_takes_the_whole_batch_unasked() {
    let plan = plan(100, 100, key(3, None), "").unwrap();
    assert_eq!((plan.lines, plan.work_area), (3, 300));
    assert_eq!(calls("auto"), [0], "cuFFT must not allocate");
    assert!(calls("size").is_empty());
    assert_eq!(calls("make"), [3]);
    drop(plan);
    assert_eq!(alive(), 0);
}

#[test]
fn a_batch_shrinks_until_its_work_area_fits() {
    let plan = plan(100, 100, key(10, Some(450)), "").unwrap();
    assert_eq!((plan.lines, plan.work_area), (4, 400));
    assert_eq!(calls("size"), [10, 4]);
    assert_eq!(calls("make"), [4]);
    assert_eq!(alive(), 1);
}

#[test]
fn the_size_of_the_finished_plan_decides() {
    let plan = plan(100, 200, key(10, Some(450)), "").unwrap();
    assert_eq!((plan.lines, plan.work_area), (2, 400));
    assert_eq!(calls("make"), [4, 2]);
    // The plan that was too large is gone before the next one is made.
    let order = FAKE.with_borrow(|fake| fake.calls.clone());
    let at = |name| order.iter().rposition(|call| call.0 == name).unwrap();
    assert!(at("destroy") < at("create"));
    assert_eq!(alive(), 1);
}

#[test]
fn a_line_that_does_not_fit_is_refused() {
    for (estimate, actual) in [(500, 500), (100, 500)] {
        let Err(Error::Device(text)) = plan(estimate, actual, key(4, Some(450)), "") else {
            panic!("one line needs 500 bytes");
        };
        assert!(text.contains("500 bytes") && text.contains("450"), "{text}");
        assert_eq!(alive(), 0);
    }
}

#[test]
fn a_failed_call_leaves_no_plan() {
    for (fails, name) in [
        ("create", "cufftCreate"),
        ("auto", "cufftSetAutoAllocation"),
        ("size", "cufftGetSizeMany64"),
        ("make", "cufftMakePlanMany64"),
    ] {
        let Err(Error::Device(text)) = plan(1, 1, key(4, Some(450)), fails) else {
            panic!("{fails} fails");
        };
        assert!(text.starts_with(name), "{text}");
        assert_eq!(alive(), 0);
    }
}

#[test]
fn a_launch_uses_the_bound_stream_work_area_and_direction() {
    let plan = plan(1, 1, key(4, None), "").unwrap();
    plan.bind(16 as CUstream, 32).unwrap();
    // SAFETY: the function of the test does not use the addresses.
    unsafe { plan.launch(64, 128) }.unwrap();
    assert_eq!((calls("stream"), calls("area")), (vec![16], vec![32]));
    assert_eq!(calls("exec"), [i64::from(ffi::INVERSE)]);

    FAKE.with_borrow_mut(|fake| fake.fails = "exec");
    // SAFETY: as above.
    let failed = unsafe { plan.launch(64, 128) };
    assert!(matches!(failed, Err(Error::Device(text)) if text.contains("cufftExecZ2Z")));
}

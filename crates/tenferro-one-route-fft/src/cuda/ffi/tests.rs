use super::*;

#[test]
fn named_libraries_come_before_the_default_ones() {
    let named = candidates(Some(OsStr::new("/a/libcufft.so::/b/libcufft.so")));
    assert_eq!(named[..2], ["/a/libcufft.so", "/b/libcufft.so"]);
    assert_eq!(named[2..], SONAMES);
    assert_eq!(candidates(None), SONAMES);
}

#[test]
fn a_missing_library_is_a_device_error_that_names_every_attempt() {
    let paths = ["/missing/libcufft-a.so", "/missing/libcufft-b.so"].map(OsString::from);
    let Err(Error::Device(text)) = Cufft::open(&paths) else {
        panic!("the libraries do not exist");
    };
    assert!(text.contains("libcufft-a.so") && text.contains("libcufft-b.so"));
}

#[test]
fn a_library_without_the_functions_is_refused() {
    // The C library is present wherever these tests run.
    let Err(Error::Device(text)) = Cufft::open(&["libc.so.6".into()]) else {
        panic!("the C library has no cuFFT functions");
    };
    assert!(text.contains("cufftGetVersion"));
}

#[test]
fn a_status_names_the_function_and_the_reason() {
    assert!(check("cufftCreate", 0).is_ok());
    let Err(Error::Device(text)) = check("cufftExecC2C", 13) else {
        panic!("status 13 is a failure");
    };
    assert_eq!(text, "cufftExecC2C failed with status 13 (NO_WORKSPACE)");
}

#[test]
#[ignore = "requires the cuFFT library"]
fn cufft_has_every_function() {
    let cufft = Cufft::load().unwrap();
    let mut version = 0;
    // SAFETY: the call writes one integer.
    check("cufftGetVersion", unsafe {
        (cufft.get_version)(&mut version)
    })
    .unwrap();
    println!("cuFFT {version}");
    assert!(version >= 10_000);
}

#[cfg(feature = "test-hooks")]
#[test]
fn an_armed_launch_fails_once_and_the_others_reach_the_vendor() {
    use std::ptr::null_mut;
    faults::arm(2);
    // Without a vendor, a launch that is passed on is an internal error.
    // SAFETY: no function of cuFFT is called.
    let status = [(); 4].map(|()| unsafe { faults::exec::<1>(0, null_mut(), null_mut(), FORWARD) });
    assert_eq!(status, [5, 6, 5, 5]);
}

#[cfg(feature = "test-hooks")]
#[test]
fn an_armed_panic_comes_once_in_place_of_its_launch() {
    faults::arm_panic(2);
    let panics = [(); 4].map(|()| std::panic::catch_unwind(faults::before_launch).is_err());
    assert_eq!(panics, [false, true, false, false]);
}

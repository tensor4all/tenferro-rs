use super::record_line;

#[test]
fn record_line_names_the_device_and_the_nextest_identity() {
    let line = record_line(1, |name| match name {
        "NEXTEST_BINARY_ID" => Some("tenferro-gpu::integration".to_string()),
        "NEXTEST_TEST_NAME" => Some("module::case".to_string()),
        _ => None,
    });
    assert_eq!(line, "cuda\t1\ttenferro-gpu::integration\tmodule::case\n");
    assert_eq!(record_line(0, |_| None), "cuda\t0\t-\t-\n");
}

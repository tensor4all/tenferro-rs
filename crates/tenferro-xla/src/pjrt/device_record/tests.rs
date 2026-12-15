use super::client_line;

#[test]
fn client_line_names_the_nextest_identity() {
    let line = client_line(|name| match name {
        "NEXTEST_BINARY_ID" => Some("tenferro-xla::integration".to_string()),
        "NEXTEST_TEST_NAME" => Some("module::case".to_string()),
        _ => None,
    });
    assert_eq!(line, "pjrt\t0\ttenferro-xla::integration\tmodule::case\n");
    assert_eq!(client_line(|_| None), "pjrt\t0\t-\t-\n");
}

//! Per-test record of PJRT device opens, from which CI builds its GPU test partition (#3166).
//!
//! When `TENFERRO_DEVICE_OPEN_RECORD` names a file, every attempt to create a PJRT client appends
//! one line `pjrt<TAB>0<TAB>binary-id<TAB>test-name` to it, once per process.
//! cargo-nextest runs one test per process and names it in `NEXTEST_BINARY_ID` and
//! `NEXTEST_TEST_NAME`; `scripts/ci/gpu_partition_record.py` turns the lines into
//! `scripts/ci/pjrt_test_partition.tsv`. The attempt is recorded, not the success, so a test that
//! tries to create a client and skips on a host without one is recorded on that host too.
//!
//! With the variable unset (every ordinary run) the hook costs one environment lookup per open.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};

/// Environment variable naming the record file.
pub(crate) const RECORD_ENV: &str = "TENFERRO_DEVICE_OPEN_RECORD";

static RECORDED: AtomicBool = AtomicBool::new(false);

/// Append this test's creation of a PJRT client to the record, if one is requested.
///
/// A client opens the plugin's devices as a whole, so the line names device 0 and is written
/// once per process.
pub(crate) fn record_client_create() {
    let Some(path) = std::env::var_os(RECORD_ENV).filter(|path| !path.is_empty()) else {
        return;
    };
    if RECORDED.swap(true, Ordering::Relaxed) {
        return;
    }
    let line = client_line(|name| std::env::var(name).ok());
    // One short `O_APPEND` write, so concurrent test processes do not interleave.
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut file| file.write_all(line.as_bytes()));
    if let Err(error) = written {
        // A lost line would silently reclassify the test as host; say so in its output.
        eprintln!(
            "tenferro: cannot append to the device-open record {}: {error}",
            std::path::Path::new(&path).display()
        );
    }
}

/// The record line of a client creation; `-` marks an identity nextest did not provide.
fn client_line(env: impl Fn(&str) -> Option<String>) -> String {
    let [binary, test] = ["NEXTEST_BINARY_ID", "NEXTEST_TEST_NAME"]
        .map(|name| env(name).unwrap_or_else(|| "-".to_string()));
    format!("pjrt\t0\t{binary}\t{test}\n")
}

#[cfg(test)]
mod tests {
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
}

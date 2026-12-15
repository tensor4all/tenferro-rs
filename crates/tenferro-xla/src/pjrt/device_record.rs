//! Per-test record of PJRT device opens, from which CI builds its GPU test partition (#3166).
//!
//! When `TENFERRO_DEVICE_OPEN_RECORD` names a file, every attempt to create a PJRT client appends
//! one line `pjrt<TAB>ordinal<TAB>binary-id<TAB>test-name` to it, once per device and process.
//! cargo-nextest runs one test per process and names it in `NEXTEST_BINARY_ID` and
//! `NEXTEST_TEST_NAME`; `scripts/ci/gpu_partition_record.py` turns the lines into
//! `scripts/ci/pjrt_test_partition.tsv`. The attempt is recorded, not the success, so a test that
//! tries to create a client and skips on a host without one is recorded on that host too.
//!
//! With the variable unset (every ordinary run) the hook costs one environment lookup per open.

use std::collections::BTreeSet;
use std::io::Write;
use std::sync::Mutex;

/// Environment variable naming the record file.
pub(crate) const RECORD_ENV: &str = "TENFERRO_DEVICE_OPEN_RECORD";

static RECORDED: Mutex<BTreeSet<u32>> = Mutex::new(BTreeSet::new());

/// Append this test's creation of a PJRT client on device `ordinal` to the record, if one is
/// requested.
pub(crate) fn record_device_open(ordinal: u32) {
    let Some(path) = std::env::var_os(RECORD_ENV).filter(|path| !path.is_empty()) else {
        return;
    };
    let mut recorded = RECORDED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !recorded.insert(ordinal) {
        return;
    }
    let line = record_line(ordinal, |name| std::env::var(name).ok());
    // One short `O_APPEND` write per line, so concurrent test processes do not interleave.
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

/// One record line; `-` marks an identity nextest did not provide.
fn record_line(ordinal: u32, env: impl Fn(&str) -> Option<String>) -> String {
    let binary = env("NEXTEST_BINARY_ID").unwrap_or_else(|| "-".to_string());
    let test = env("NEXTEST_TEST_NAME").unwrap_or_else(|| "-".to_string());
    format!("pjrt\t{ordinal}\t{binary}\t{test}\n")
}

#[cfg(test)]
mod tests {
    use super::record_line;

    #[test]
    fn record_line_names_the_device_and_the_nextest_identity() {
        let line = record_line(1, |name| match name {
            "NEXTEST_BINARY_ID" => Some("tenferro-xla::integration".to_string()),
            "NEXTEST_TEST_NAME" => Some("module::case".to_string()),
            _ => None,
        });
        assert_eq!(line, "pjrt\t1\ttenferro-xla::integration\tmodule::case\n");
        assert_eq!(record_line(0, |_| None), "pjrt\t0\t-\t-\n");
    }
}

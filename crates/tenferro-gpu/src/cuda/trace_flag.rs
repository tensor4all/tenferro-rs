//! The one environment-flag helper shared by the CUDA trace modules
//! ([`live_trace`](super::live_trace) and [`pool_trace`](super::pool_trace)).

use std::sync::OnceLock;

/// Whether a value of a trace environment variable switches the trace on: set, non-empty
/// and not `0`.
pub(crate) fn flag_is_on(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| !v.is_empty() && v != "0")
}

/// Whether the trace named `name` is on. The environment is read once per process into the
/// caller's own `cell`; every later call is one atomic load.
pub(crate) fn enabled_for(cell: &'static OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| flag_is_on(std::env::var_os(name).as_deref()))
}

#[cfg(test)]
mod tests {
    use super::flag_is_on;
    use std::ffi::OsStr;

    #[test]
    fn the_flag_is_on_for_a_set_non_empty_non_zero_value() {
        assert!(!flag_is_on(None));
        assert!(!flag_is_on(Some(OsStr::new(""))));
        assert!(!flag_is_on(Some(OsStr::new("0"))));
        assert!(flag_is_on(Some(OsStr::new("1"))));
        assert!(flag_is_on(Some(OsStr::new("true"))));
    }
}

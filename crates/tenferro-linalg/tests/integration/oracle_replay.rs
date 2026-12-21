use std::collections::{BTreeMap, BTreeSet};
use std::env;

#[path = "../oracle_replay/db.rs"]
mod db;
#[path = "../oracle_replay/replay.rs"]
mod replay;
#[path = "../oracle_replay/support.rs"]
mod support;

#[derive(Debug, Default, Eq, PartialEq)]
struct ExpectedReplayCounts {
    total_records: usize,
    supported_records: usize,
    supported_hvp_records: usize,
    unsupported_records: usize,
    expected_error_case_ids: Vec<String>,
    supported_by_key: BTreeMap<(String, String, String), usize>,
    supported_hvp_by_key: BTreeMap<(String, String, String), usize>,
    unsupported_by_key: BTreeMap<(String, String, String, String), usize>,
}

fn expected_replay_counts() -> ExpectedReplayCounts {
    let root = db::default_oracle_db_root().expect("vendored tensor-ad-oracles root not found");
    let files = db::case_files(&root).expect("case files should load");
    let mut counts = ExpectedReplayCounts::default();
    let mut exceptions = BTreeMap::new();
    for (ids, rtol, atol) in [
        (support::SVD_FIRST_ORDER_EXCEPTIONS, 3e-5, 3e-6),
        (support::LSTSQ_FIRST_ORDER_EXCEPTIONS, 5e-5, 5e-6),
    ] {
        for &id in ids {
            assert!(exceptions.insert(id, (rtol, atol)).is_none(), "{id}");
        }
    }
    for &(id, atol) in support::X86_REPLAY_FIRST_ORDER_ATOL {
        assert!((1e-6..=2.6e-6).contains(&atol), "{id}");
        assert!(exceptions.insert(id, (1e-5, atol)).is_none(), "{id}");
    }
    assert_eq!(exceptions.len(), 27);
    let mut seen = BTreeSet::new();

    for path in files {
        let records = db::load_case_records(&path).expect("case records should parse");
        for record in records {
            counts.total_records += 1;
            match support::classify_record(&record) {
                support::RecordSupport::Supported(_) => {
                    counts.supported_records += 1;
                    let id = record.case_id.as_str();
                    let default = match record.dtype.as_str() {
                        "float32" | "complex64" => (1e-5, 1e-6),
                        "float64" | "complex128" => (1e-11, 1e-13),
                        dtype => panic!("{id}: unknown dtype {dtype}"),
                    };
                    if exceptions.contains_key(id) {
                        assert!(seen.insert(record.case_id.clone()), "duplicate {id}");
                        let (op, dtype, family, observable) = if id.starts_with("lstsq_") {
                            ("lstsq_grad_oriented", "float32", "identity", "identity")
                        } else {
                            let dtype = if id.starts_with("svd_f32_") {
                                "float32"
                            } else {
                                "complex64"
                            };
                            let family = if id.contains("_vh_abs_") {
                                "vh_abs"
                            } else if id.contains("_u_abs_") {
                                "u_abs"
                            } else {
                                "uvh_product"
                            };
                            (
                                "svd",
                                dtype,
                                family,
                                match family {
                                    "vh_abs" => "svd_vh_abs",
                                    "u_abs" => "svd_u_abs",
                                    _ => "svd_uvh_product",
                                },
                            )
                        };
                        assert_eq!(
                            (
                                record.op.as_str(),
                                record.dtype.as_str(),
                                record.family.as_str(),
                                record.observable.kind.as_str()
                            ),
                            (op, dtype, family, observable),
                            "{id}"
                        );
                    }
                    assert_eq!(
                        support::replay_tolerance(&record, false).unwrap(),
                        exceptions.get(id).copied().unwrap_or(default),
                        "{id}"
                    );
                    let key = (
                        record.op.clone(),
                        record.family.clone(),
                        record.observable.kind.clone(),
                    );
                    *counts.supported_by_key.entry(key.clone()).or_default() += 1;
                    if record
                        .probes
                        .iter()
                        .any(|probe| probe.pytorch_ref.hvp.is_some())
                    {
                        assert_eq!(
                            support::replay_tolerance(&record, true).unwrap(),
                            default,
                            "{id}"
                        );
                        counts.supported_hvp_records += 1;
                        *counts.supported_hvp_by_key.entry(key).or_default() += 1;
                    }
                }
                support::RecordSupport::ExpectedError(_) => {
                    counts.expected_error_case_ids.push(record.case_id);
                }
                support::RecordSupport::Unsupported { reason } => {
                    counts.unsupported_records += 1;
                    let key = (
                        record.op.clone(),
                        record.family.clone(),
                        record.observable.kind.clone(),
                        reason.to_string(),
                    );
                    *counts.unsupported_by_key.entry(key).or_default() += 1;
                }
            }
        }
    }

    assert_eq!(
        seen.iter().map(String::as_str).collect::<BTreeSet<_>>(),
        exceptions.keys().copied().collect()
    );
    counts.expected_error_case_ids.sort();
    counts
}

#[test]
fn oracle_support_snapshot_counts() {
    let counts = expected_replay_counts();
    if env::var("DUMP_ORACLE_SUPPORT_MARKDOWN").is_ok() {
        dump_oracle_support_markdown(&counts);
    }
    assert_eq!(counts.total_records, 9645);
    assert_eq!(counts.supported_records, 2150);
    assert_eq!(counts.unsupported_records, 7493);
    if counts.supported_hvp_records != 1339 {
        eprintln!("supported_by_key = {:#?}", counts.supported_by_key);
        eprintln!("supported_hvp_by_key = {:#?}", counts.supported_hvp_by_key);
    }
    assert_eq!(counts.supported_hvp_records, 1339);
    assert_eq!(
        counts.expected_error_case_ids,
        [
            "eigh_c128_gauge_ill_defined_001".to_string(),
            "svd_c128_gauge_ill_defined_001".to_string(),
        ]
    );
}

fn dump_oracle_support_markdown(counts: &ExpectedReplayCounts) {
    eprintln!("## Supported");
    eprintln!("| op | family | observable | sample count |");
    eprintln!("| --- | --- | --- | ---: |");
    for ((op, family, observable), count) in &counts.supported_by_key {
        eprintln!("| {op} | {family} | {observable} | {count} |");
    }
    eprintln!();
    eprintln!("## Unsupported");
    eprintln!("| op | family | observable | sample count | reason |");
    eprintln!("| --- | --- | --- | ---: | --- |");
    for ((op, family, observable, reason), count) in &counts.unsupported_by_key {
        eprintln!("| {op} | {family} | {observable} | {count} | {reason} |");
    }
}

#[test]
fn oracle_db_root_resolves_existing_cases_tree() {
    let root = db::default_oracle_db_root().expect("vendored tensor-ad-oracles root not found");
    assert!(root.join("cases").is_dir());

    let files = db::case_files(&root).unwrap();
    assert!(!files.is_empty());
    assert!(files
        .iter()
        .any(|path| path.file_name().unwrap() == "identity.jsonl"));
}

#[test]
fn oracle_db_every_record_is_classified() {
    let root = db::default_oracle_db_root().expect("vendored tensor-ad-oracles root not found");
    let files = db::case_files(&root).expect("case files should load");

    for path in files {
        let records = db::load_case_records(&path).expect("case records should parse");
        for record in records {
            let _ = support::classify_record(&record);
        }
    }
}

#[test]
fn oracle_replays_solve_jvp_vjp_hvp() {
    replay::replay_case_id("solve", "identity", "solve_f64_identity_001")
        .expect("solve oracle replay should pass");
}

#[test]
fn oracle_replays_incremental_householder_qr_families() {
    for family in [
        "factor_qr",
        "append_qr",
        "from_factors_qr",
        "selected_q_columns",
        "r",
    ] {
        let case_id = format!("incremental_householder_qr_f64_{family}_001");
        replay::replay_case_id("incremental_householder_qr", family, &case_id)
            .unwrap_or_else(|error| panic!("{family} oracle replay failed: {error}"));
    }
    replay::replay_case_id(
        "incremental_householder_qr",
        "append_qr",
        "incremental_householder_qr_c128_append_qr_001",
    )
    .expect("complex append oracle replay should pass");
}

#[test]
fn oracle_replay_accepts_expected_error_records() {
    replay::replay_expected_error_case_id(
        "eigh",
        "gauge_ill_defined",
        "eigh_c128_gauge_ill_defined_001",
    )
    .expect("eigh gauge expected-error record should pass");
    replay::replay_expected_error_case_id(
        "svd",
        "gauge_ill_defined",
        "svd_c128_gauge_ill_defined_001",
    )
    .expect("svd gauge expected-error record should pass");
}

#[test]
fn oracle_replays_supported_db_cases_when_requested() {
    let Some(summary) =
        replay::replay_supported_cases_from_env().expect("oracle replay runner should not fail")
    else {
        eprintln!("set RUN_ORACLE_REPLAY=1 to replay supported tensor-ad-oracles records");
        return;
    };
    eprintln!("oracle replay summary: {summary:?}");
    assert!(
        summary.replayed_success_records + summary.replayed_expected_error_records > 0,
        "RUN_ORACLE_REPLAY=1 should replay at least one supported or expected-error record"
    );
}

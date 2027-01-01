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

#[derive(Clone, Copy, Debug)]
struct RequiredSolveAxisProfile {
    profile: &'static str,
    n: usize,
    batch: &'static [usize],
    min_cond_2_gate: f64,
    max_cond_2_gate: f64,
}

const REQUIRED_SOLVE_AXIS_OPS: [&str; 2] = ["solve", "solve_triangular"];
const REQUIRED_SOLVE_AXIS_RHS_COLS: usize = 3;
const REQUIRED_SOLVE_AXIS_PROFILES: [RequiredSolveAxisProfile; 4] = [
    RequiredSolveAxisProfile {
        profile: "n33_b2",
        n: 33,
        batch: &[2],
        min_cond_2_gate: 1.0,
        max_cond_2_gate: 10.0,
    },
    RequiredSolveAxisProfile {
        profile: "n100",
        n: 100,
        batch: &[],
        min_cond_2_gate: 1.0,
        max_cond_2_gate: 10.0,
    },
    RequiredSolveAxisProfile {
        profile: "n10_k1e3",
        n: 10,
        batch: &[],
        min_cond_2_gate: 5e2,
        max_cond_2_gate: 2e3,
    },
    RequiredSolveAxisProfile {
        profile: "n10_k1e6",
        n: 10,
        batch: &[],
        min_cond_2_gate: 1e6,
        max_cond_2_gate: 4e6,
    },
];

fn validate_solve_axis_coverage(records: &[db::CaseRecord]) -> Result<(), String> {
    let by_id: BTreeMap<&str, &db::CaseRecord> = records
        .iter()
        .map(|record| (record.case_id.as_str(), record))
        .collect();

    for op in REQUIRED_SOLVE_AXIS_OPS {
        for spec in REQUIRED_SOLVE_AXIS_PROFILES {
            let case_id = format!("{op}_f64_identity_axis_{}", spec.profile);
            let record = by_id
                .get(case_id.as_str())
                .copied()
                .ok_or_else(|| format!("missing required solve axis coverage case {case_id}"))?;

            if !matches!(
                support::classify_record(record),
                support::RecordSupport::Supported(_)
            ) {
                return Err(format!(
                    "required solve axis coverage case {case_id} is not classified as Supported"
                ));
            }
            if record.dtype != "float64" || record.family != "identity" {
                return Err(format!(
                    "required solve axis coverage case {case_id} has unexpected dtype/family {}/{}",
                    record.dtype, record.family
                ));
            }
            if record.probes.is_empty()
                || record
                    .probes
                    .iter()
                    .any(|probe| probe.pytorch_ref.hvp.is_none() || probe.fd_ref.hvp.is_none())
            {
                return Err(format!(
                    "required solve axis coverage case {case_id} must carry complete HVP payloads"
                ));
            }

            let a = record
                .inputs
                .get("a")
                .ok_or_else(|| format!("{case_id}: missing input 'a'"))?;
            if a.shape.len() < 2 {
                return Err(format!(
                    "{case_id}: matrix 'a' must have rank >= 2, got {:?}",
                    a.shape
                ));
            }
            let rank = a.shape.len();
            let core = (a.shape[rank - 2], a.shape[rank - 1]);
            let batch = &a.shape[..rank - 2];
            if core != (spec.n, spec.n) {
                return Err(format!(
                    "{case_id}: expected matrix core {}x{}, got {}x{}",
                    spec.n, spec.n, core.0, core.1
                ));
            }
            if batch != spec.batch {
                return Err(format!(
                    "{case_id}: expected batch {:?}, got {:?}",
                    spec.batch, batch
                ));
            }

            let b = record
                .inputs
                .get("b")
                .ok_or_else(|| format!("{case_id}: missing input 'b'"))?;
            let mut expected_b_shape = spec.batch.to_vec();
            expected_b_shape.push(spec.n);
            expected_b_shape.push(REQUIRED_SOLVE_AXIS_RHS_COLS);
            if b.shape != expected_b_shape {
                return Err(format!(
                    "{case_id}: expected RHS shape {:?}, got {:?}",
                    expected_b_shape, b.shape
                ));
            }

            let coverage = record
                .coverage
                .as_ref()
                .ok_or_else(|| format!("{case_id}: missing typed coverage metadata"))?;
            if coverage.profile != spec.profile {
                return Err(format!(
                    "{case_id}: expected coverage profile {}, got {}",
                    spec.profile, coverage.profile
                ));
            }
            if !coverage.min_cond_2.is_finite()
                || !coverage.max_cond_2.is_finite()
                || coverage.min_cond_2 > coverage.max_cond_2
                || coverage.min_cond_2 < spec.min_cond_2_gate
                || coverage.max_cond_2 > spec.max_cond_2_gate
            {
                return Err(format!(
                    "{case_id}: recorded cond2 [{:.6e}, {:.6e}] outside declared band [{:.6e}, {:.6e}]",
                    coverage.min_cond_2,
                    coverage.max_cond_2,
                    spec.min_cond_2_gate,
                    spec.max_cond_2_gate
                ));
            }
        }
    }

    Ok(())
}

fn load_solve_axis_records() -> Vec<db::CaseRecord> {
    let root = db::default_oracle_db_root().expect("vendored tensor-ad-oracles root not found");
    let mut records = Vec::new();
    for op in REQUIRED_SOLVE_AXIS_OPS {
        let path = root.join("cases").join(op).join("identity.jsonl");
        for record in db::load_case_records(&path).expect("solve family should parse") {
            if record.coverage.is_some() {
                records.push(record);
            }
        }
    }
    records
}

#[test]
fn oracle_support_snapshot_counts() {
    let counts = expected_replay_counts();
    if env::var("DUMP_ORACLE_SUPPORT_MARKDOWN").is_ok() {
        dump_oracle_support_markdown(&counts);
    }
    assert_eq!(counts.total_records, 9653);
    assert_eq!(counts.supported_records, 2230);
    assert_eq!(counts.unsupported_records, 7421);
    if counts.supported_hvp_records != 1371 {
        eprintln!("supported_by_key = {:#?}", counts.supported_by_key);
        eprintln!("supported_hvp_by_key = {:#?}", counts.supported_hvp_by_key);
    }
    assert_eq!(counts.supported_hvp_records, 1371);
    assert_eq!(
        counts.expected_error_case_ids,
        [
            "eigh_c128_gauge_ill_defined_001".to_string(),
            "svd_c128_gauge_ill_defined_001".to_string(),
        ]
    );
    let solve_axis_records = load_solve_axis_records();
    validate_solve_axis_coverage(&solve_axis_records)
        .expect("solve size/conditioning coverage snapshot should pass");
}

#[test]
fn oracle_solve_axis_coverage_rejects_missing_truncated_and_out_of_band_records() {
    let baseline = load_solve_axis_records();
    assert_eq!(baseline.len(), 8);
    validate_solve_axis_coverage(&baseline).expect("baseline axis records should validate");

    let mut missing = baseline.clone();
    missing.retain(|record| record.case_id != "solve_f64_identity_axis_n100");
    assert!(validate_solve_axis_coverage(&missing)
        .unwrap_err()
        .contains("missing required solve axis coverage case"));

    let mut truncated_core = baseline.clone();
    let n100 = truncated_core
        .iter_mut()
        .find(|record| record.case_id == "solve_f64_identity_axis_n100")
        .unwrap();
    n100.inputs.get_mut("a").unwrap().shape = vec![10, 10];
    assert!(validate_solve_axis_coverage(&truncated_core)
        .unwrap_err()
        .contains("expected matrix core 100x100"));

    let mut truncated_batch = baseline.clone();
    let b2 = truncated_batch
        .iter_mut()
        .find(|record| record.case_id == "solve_triangular_f64_identity_axis_n33_b2")
        .unwrap();
    b2.inputs.get_mut("a").unwrap().shape = vec![1, 33, 33];
    assert!(validate_solve_axis_coverage(&truncated_batch)
        .unwrap_err()
        .contains("expected batch [2]"));

    let mut missing_hvp = baseline.clone();
    let k1e3 = missing_hvp
        .iter_mut()
        .find(|record| record.case_id == "solve_f64_identity_axis_n10_k1e3")
        .unwrap();
    k1e3.probes[0].pytorch_ref.hvp = None;
    assert!(validate_solve_axis_coverage(&missing_hvp)
        .unwrap_err()
        .contains("complete HVP payloads"));

    let mut out_of_band = baseline.clone();
    let k1e6 = out_of_band
        .iter_mut()
        .find(|record| record.case_id == "solve_f64_identity_axis_n10_k1e6")
        .unwrap();
    k1e6.coverage.as_mut().unwrap().max_cond_2 = 5e6;
    assert!(validate_solve_axis_coverage(&out_of_band)
        .unwrap_err()
        .contains("outside declared band"));
}

#[test]
fn oracle_tagged_case_failure_diagnostics_include_profile_size_and_conditioning() {
    let records = load_solve_axis_records();
    let batched = records
        .iter()
        .find(|record| record.case_id == "solve_f64_identity_axis_n33_b2")
        .expect("n33_b2 record should exist");
    let formatted_batched = replay::format_case_error(batched, "probe p0 JVP failed");
    assert!(formatted_batched.contains("solve_f64_identity_axis_n33_b2"));
    assert!(formatted_batched.contains("profile=n33_b2"));
    assert!(formatted_batched.contains("matrix=33x33"));
    assert!(formatted_batched.contains("batch=[2]"));
    assert!(formatted_batched.contains("cond2=["));

    let high_cond = records
        .iter()
        .find(|record| record.case_id == "solve_f64_identity_axis_n10_k1e6")
        .expect("n10_k1e6 record should exist");
    let formatted_high = replay::format_case_error(high_cond, "probe p0 HVP failed");
    assert!(formatted_high.contains("profile=n10_k1e6"));
    assert!(formatted_high.contains("matrix=10x10"));
    assert!(formatted_high.contains("batch=[]"));
    assert!(formatted_high.contains("cond2=["));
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
fn oracle_replays_solve_float32_and_complex_regression_cases() {
    for case_id in [
        // Batched matrix RHS (float32, a=[2,5,5], b=[2,5,3]).
        "solve_f32_identity_009",
        // Batched vector RHS (complex64, a=[2,5,5], b=[2,5]).
        "solve_c64_identity_007",
        // Complex128 higher-order (HVP) probe with two batch axes (a=[2,2,5,5], b=[2,2,5,3]).
        "solve_c128_identity_012",
        // Empty batch (complex128, a=[0,5,5], b=[0,5], includes HVP).
        "solve_c128_identity_004",
    ] {
        replay::replay_case_id("solve", "identity", case_id)
            .unwrap_or_else(|error| panic!("{case_id} oracle replay failed: {error}"));
    }
}

#[test]
fn oracle_replays_solve_axis_coverage_cases() {
    let records = load_solve_axis_records();
    assert_eq!(records.len(), 8);
    for record in &records {
        replay::replay_case_with_tolerance(record, 1e-11, 1e-13)
            .unwrap_or_else(|error| panic!("solve axis coverage replay failed: {error}"));
    }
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

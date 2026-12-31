use std::collections::BTreeSet;

use tenferro_core::op::Support;
use tenferro_route_ops::support::{registered_names, registered_set, support_table};

fn capabilities_random_names() -> BTreeSet<String> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/design/one-route-stage2/capabilities.json"
    );
    let text = std::fs::read_to_string(path).expect("frozen capability inventory");
    let mut names = BTreeSet::new();
    let mut in_cuda_table = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("\"cuda_table\":") {
            in_cuda_table = true;
        }
        if in_cuda_table && trimmed.starts_with("\"op\": \"") {
            let name = trimmed
                .trim_start_matches("\"op\": \"")
                .split('"')
                .next()
                .expect("quoted name");
            if name.starts_with("rng_") {
                names.insert(name.to_owned());
            }
        }
        if in_cuda_table && trimmed.starts_with("\"cuda_table_count\":") {
            break;
        }
    }
    names
}

fn capabilities_text() -> String {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/design/one-route-stage2/capabilities.json"
    );
    std::fs::read_to_string(path).expect("frozen capability inventory")
}

fn capabilities_core_names() -> BTreeSet<String> {
    let text = capabilities_text();
    let mut names = BTreeSet::new();
    let mut in_core = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("\"core\":") {
            in_core = true;
        }
        if in_core && trimmed.starts_with("\"name\": \"") {
            let name = trimmed
                .trim_start_matches("\"name\": \"")
                .split('"')
                .next()
                .expect("quoted name");
            names.insert(name.to_owned());
        }
        if in_core && trimmed.starts_with("\"linalg\":") {
            break;
        }
    }
    names
}

fn capability_destination_target(name: &str) -> String {
    let text = capabilities_text();
    let key = format!("\"{name}\": {{");
    let start = text.find(&key).expect("destination policy row") + key.len();
    let mut depth = 1usize;
    let mut end = start;
    for (offset, ch) in text[start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end = start + offset;
                    break;
                }
            }
            _ => {}
        }
    }
    let block = &text[start..end];
    let line = block
        .lines()
        .find(|line| line.trim_start().starts_with("\"target\":"))
        .expect("target policy");
    line.trim_start()
        .trim_start_matches("\"target\":")
        .trim()
        .trim_start_matches('"')
        .split('"')
        .next()
        .expect("quoted target")
        .to_owned()
}

#[test]
fn support_table_matches_the_registered_ops_and_frozen_capabilities() {
    let rows = support_table();
    let row_names: BTreeSet<&str> = rows.iter().map(|row| row.name).collect();
    assert_eq!(row_names.len(), rows.len(), "duplicate support rows");
    assert_eq!(row_names, registered_set());

    let names = registered_names();
    assert_eq!(names.len(), 91, "T4, T5, T6, T7 and T8 op count");
    let capabilities = capabilities_core_names();
    let mut random_names = BTreeSet::new();
    for name in &names {
        if name.starts_with("rng_") {
            random_names.insert((*name).to_owned());
        } else {
            assert!(
                capabilities.contains(*name),
                "{name} is not in the frozen core capability inventory"
            );
        }
    }
    assert_eq!(random_names, capabilities_random_names());
    for row in &rows {
        assert_eq!(row.host_compact, Support::Native, "{}", row.name);
        let native = row.family == "contraction";
        let expected = if native {
            Support::Native
        } else {
            Support::WithTemporary
        };
        assert_eq!(row.host_staged, expected, "{}", row.name);
        assert_eq!(row.host_combine, expected, "{}", row.name);
        assert_eq!(row.device, Support::Unsupported, "{}", row.name);
    }
    for name in ["dot_general", "matmul"] {
        let row = rows
            .iter()
            .find(|row| row.name == name)
            .expect("contraction row");
        assert_eq!(row.family, "contraction");
        assert_eq!(row.host_staged, Support::Native, "{name}");
        assert_eq!(row.host_combine, Support::Native, "{name}");
        assert_eq!(
            capability_destination_target(name),
            "overwrite, accumulate, scaled"
        );
    }
}

#[test]
fn named_map_builds_every_map_operation() {
    use tenferro_route_ops::Map;
    for &name in Map::NAMES {
        assert!(Map::named(name).is_some(), "{name}");
    }
    assert!(Map::named("convert").is_none());
    assert!(Map::named("not_an_op").is_none());
}

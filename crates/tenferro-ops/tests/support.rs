use std::collections::BTreeSet;

use tenferro_core::op::Support;
use tenferro_route_ops::support::{registered_names, registered_set, support_table};

fn capabilities_core_names() -> BTreeSet<String> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/design/one-route-stage2/capabilities.json"
    );
    let text = std::fs::read_to_string(path).expect("frozen capability inventory");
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

#[test]
fn support_table_matches_the_registered_ops_and_frozen_capabilities() {
    let rows = support_table();
    let row_names: BTreeSet<&str> = rows.iter().map(|row| row.name).collect();
    assert_eq!(row_names.len(), rows.len(), "duplicate support rows");
    assert_eq!(row_names, registered_set());

    let names = registered_names();
    assert_eq!(names.len(), 67, "T4 plus T5 op count");
    let capabilities = capabilities_core_names();
    for name in &names {
        assert!(
            capabilities.contains(*name),
            "{name} is not in the frozen core capability inventory"
        );
    }
    for row in &rows {
        assert_eq!(row.host_compact, Support::Native, "{}", row.name);
        assert_eq!(row.host_staged, Support::WithTemporary, "{}", row.name);
        assert_eq!(row.host_combine, Support::WithTemporary, "{}", row.name);
        assert_eq!(row.device, Support::Unsupported, "{}", row.name);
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

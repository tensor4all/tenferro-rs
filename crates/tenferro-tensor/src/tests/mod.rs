mod allocation_group_tensor_tests;
pub(crate) mod backend_default_read_tests;
mod capability_tests;
mod config_tests;
mod dispatch_tests;
mod op_vocabulary_contract_tests;
mod public_surface_contract_tests;
mod types_tests;

/// The tensor type vocabulary sources: `src/types.rs`, `src/memory.rs` and
/// every `*.rs` file below `src/types/`, in sorted order.
///
/// Source-scanning contract tests read these instead of a single file so
/// their negative checks keep covering the code after it moves into child
/// modules.
pub(crate) fn tensor_type_source_files() -> Vec<std::path::PathBuf> {
    use std::path::{Path, PathBuf};

    fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
            .expect("types source directory must be readable")
            .map(|entry| entry.expect("directory entry").path())
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                collect(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }

    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = vec![src.join("types.rs"), src.join("memory.rs")];
    collect(&src.join("types"), &mut files);
    files
}

/// The concatenated text of [`tensor_type_source_files`].
pub(crate) fn tensor_type_sources() -> String {
    tensor_type_source_files()
        .iter()
        .map(|path| std::fs::read_to_string(path).expect("tensor type source must be readable"))
        .collect::<Vec<_>>()
        .join("\n")
}

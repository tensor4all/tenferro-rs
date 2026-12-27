### Added

- **Extension operations can call sub-programs** (#3345), in traced execution on
  CPU engines: `TraceContext::add_extension_with_subprograms` and
  `SemanticProgramBuilder::add_extension_with_subprograms` attach recorded
  programs to an operation, preparation prepares them with the outer program,
  and `define_extension_runtime!` gains `execute_with_subprograms`, whose context
  runs them with `run_subprogram_into` on the engine and extension caches the
  command already holds. A program with calls is specialized on every extent of
  its inputs. Eager execution and AD through calls are not supported and return
  typed errors.
- `ExtensionOp` has two defaulted methods, `subprogram_count` and
  `infer_subprogram_inputs`, and `PreparedOperationExecutor` one,
  `supports_subprograms`.

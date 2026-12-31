### Added

- **AD through sub-programs** (#3345), in traced programs. The rule requests of
  an extension operation gain `subprograms()` and `subprogram_ad()`;
  `SubprogramAd` differentiates a sub-program with the rules and the transform
  cache of the enclosing transform. `SemanticAdProgram::into_subprogram`,
  `Subprogram::close` and `SemanticProgramBuilder::inline` turn the result into
  a sub-program or apply it once. An operation with sub-programs is no longer
  rejected by `semantic_jvp` and `semantic_vjp`; its ordered inputs in a rule
  request are its own operands followed by the captures.

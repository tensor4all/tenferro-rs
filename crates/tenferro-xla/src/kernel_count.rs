//! Kernel counts for the XLA fusion report of #3183 (M3).
//!
//! The report compares two numbers for one graph:
//!
//! - **before**: [`count_unfused_stablehlo_ops`], the number of StableHLO
//!   compute ops tenferro emits. Without fusion each one is a separate kernel,
//!   so this is the launch count of an unfused execution.
//! - **after**: [`count_optimized_hlo_kernels`], a static estimate of the
//!   launches left, read from the entry computation of the optimized HLO text
//!   (not a measured GPU launch count). XLA writes that text after
//!   compilation (`XLA_FLAGS="--xla_dump_to=<dir> --xla_dump_hlo_as_text"`
//!   produces `*.after_optimizations.txt`).
//!
//! Fusion on XLA is observed, not required (#3181 D6): these counts are a
//! report, not an acceptance gate.

use crate::{Error, Result, StableHloModule};

/// Static launch estimate for the entry computation of an optimized HLO module,
/// not a measured GPU launch count.
///
/// # Examples
///
/// ```
/// use tenferro_xla::kernel_count::count_optimized_hlo_kernels;
///
/// let hlo = "HloModule m\n\
///            ENTRY %main (p: f32[4]) -> f32[4] {\n\
///            \x20 %p = f32[4]{0} parameter(0)\n\
///            \x20 ROOT %f = f32[4]{0} fusion(%p), kind=kLoop, calls=%fused\n\
///            }\n";
/// let count = count_optimized_hlo_kernels(hlo).unwrap();
/// assert_eq!(count.kernels, 1);
/// assert_eq!(count.fusions, 1);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HloKernelCount {
    /// Entry instructions that launch work: every instruction except
    /// parameters, constants, tuples, tuple projections, bitcasts and
    /// scheduling tokens.
    pub kernels: usize,
    /// Of [`kernels`](Self::kernels), the `fusion` instructions.
    pub fusions: usize,
    /// Of [`kernels`](Self::kernels), the `custom-call` instructions
    /// (library calls such as cuBLAS GEMMs).
    pub custom_calls: usize,
    /// Opcodes of the counted instructions, in entry order.
    pub opcodes: Vec<String>,
}

/// Entry opcodes that do not launch a kernel.
const FREE_OPCODES: &[&str] = &[
    "parameter",
    "constant",
    "tuple",
    "get-tuple-element",
    "bitcast",
    "after-all",
    "add-dependency",
    "opt-barrier",
];

/// Count the kernel launches in the `ENTRY` computation of optimized HLO text.
///
/// Nested computations (fusion bodies, reduction combiners) are not counted:
/// a `fusion` is one launch however many instructions it calls. A `while` or
/// `conditional` counts as one entry instruction; its body is not expanded.
///
/// # Errors
///
/// Returns [`Error::InvalidProgram`] when the text has no `ENTRY` computation,
/// the computation is not closed, or an instruction line has no opcode.
///
/// # Examples
///
/// ```
/// use tenferro_xla::kernel_count::count_optimized_hlo_kernels;
///
/// assert!(count_optimized_hlo_kernels("HloModule m\n").is_err());
/// ```
pub fn count_optimized_hlo_kernels(hlo_text: &str) -> Result<HloKernelCount> {
    let mut lines = hlo_text.lines();
    lines
        .by_ref()
        .find(|line| line.trim_start().starts_with("ENTRY "))
        .ok_or_else(|| invalid("optimized HLO has no ENTRY computation"))?;

    let mut count = HloKernelCount::default();
    for line in lines {
        let line = line.trim();
        if line == "}" {
            return Ok(count);
        }
        if line.is_empty() {
            continue;
        }
        let opcode = instruction_opcode(line)
            .ok_or_else(|| invalid(format!("cannot read the opcode of HLO line `{line}`")))?;
        if FREE_OPCODES.contains(&opcode) {
            continue;
        }
        count.kernels += 1;
        match opcode {
            "fusion" => count.fusions += 1,
            "custom-call" => count.custom_calls += 1,
            _ => {}
        }
        count.opcodes.push(opcode.to_string());
    }
    Err(invalid("optimized HLO ENTRY computation is not closed"))
}

/// Count the StableHLO compute ops of a lowered module: every
/// `stablehlo.*` op except `stablehlo.constant`.
///
/// This is the launch count of an execution that runs each op as its own
/// kernel, the "before fusion" side of the report.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{GraphCompiler, TraceContext};
/// use tenferro_xla::kernel_count::count_unfused_stablehlo_ops;
/// use tenferro_xla::lower_compiled_to_stablehlo;
///
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
/// let y = (&x + &x).unwrap().exp().unwrap();
/// let program = GraphCompiler::new().compile(&[&y], &[]).unwrap();
/// let module = lower_compiled_to_stablehlo(&program).unwrap();
/// assert_eq!(count_unfused_stablehlo_ops(&module), 2);
/// ```
pub fn count_unfused_stablehlo_ops(module: &StableHloModule) -> usize {
    module
        .as_str()
        .lines()
        .filter_map(|line| {
            let (_, rhs) = line.split_once(" = ")?;
            let rhs = rhs.trim_start();
            let op = rhs
                .strip_prefix("stablehlo.")
                .or_else(|| rhs.strip_prefix("\"stablehlo."))?;
            let name = op.split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'));
            name.into_iter().next()
        })
        .filter(|name| *name != "constant")
        .count()
}

/// Opcode of an HLO instruction line such as
/// `ROOT %name = f32[4]{0} fusion(%p), kind=kLoop, calls=%fused`.
fn instruction_opcode(line: &str) -> Option<&str> {
    let (_, rhs) = line.split_once(" = ")?;
    let rhs = rhs.trim_start();
    let after_shape = if rhs.starts_with('(') {
        let mut depth = 0usize;
        let mut end = None;
        for (index, ch) in rhs.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(index + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        &rhs[end?..]
    } else {
        let space = rhs.find(' ')?;
        &rhs[space..]
    };
    let after_shape = after_shape.trim_start();
    let open = after_shape.find('(')?;
    let opcode = &after_shape[..open];
    (!opcode.is_empty() && !opcode.contains(' ')).then_some(opcode)
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidProgram {
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;

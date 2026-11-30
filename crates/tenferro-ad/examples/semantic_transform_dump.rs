//! #2798: dump the complete derivative programs produced by `semantic_jvp` /
//! `semantic_vjp` so two revisions can be compared with `diff`.
//!
//! The phase-A checksum is one scalar over 16 numbers and is the same for every
//! size of a graph family. This dump is the whole structure instead: for each
//! graph and each activity mask it prints the derivative program's inputs,
//! outputs, every operation with its input and output value ids in order, and
//! the derivative input/output index maps. The graphs cover what the benchmark
//! chains do not: fan-in (`x * x`), a partially active input set, an input that
//! reaches no output, an output that is directly an input, and two outputs that
//! share nodes.
//!
//! Re-run: `cargo run -p tenferro-ad --example semantic_transform_dump > dump.txt`
//! at each revision, then `diff` the two files. Empty diff = identical programs.

use std::collections::HashMap;

use tenferro_ad::semantic_extension::SemanticExtensionRuleSet;
use tenferro_ad::semantic_transform::{semantic_jvp, semantic_vjp, SemanticAdProgram};
use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{
    CoreSemanticOp, FrozenProgram, ProgramInputSpec, ProgramValue, SemanticOpRef,
    SemanticProgramBuilder,
};
use tenferro_runtime::DType;

const LEN: usize = 4;

fn spec() -> ProgramInputSpec {
    ProgramInputSpec::new(DType::F64, [DimExpr::Const(LEN)])
}

fn chain(n: usize) -> FrozenProgram {
    let ops = [
        CoreSemanticOp::Exp,
        CoreSemanticOp::Log,
        CoreSemanticOp::Neg,
    ];
    let mut b = SemanticProgramBuilder::new();
    let mut v = b.input(spec()).unwrap();
    for i in 0..n {
        v = b.add_op(ops[i % 3].clone(), &[v]).unwrap()[0];
    }
    b.finish(&[v]).unwrap()
}

fn branch_join(stages: usize) -> FrozenProgram {
    let mut b = SemanticProgramBuilder::new();
    let mut x = b.input(spec()).unwrap();
    for _ in 0..stages {
        let s = b.add_op(CoreSemanticOp::Sin, &[x]).unwrap()[0];
        let c = b.add_op(CoreSemanticOp::Cos, &[x]).unwrap()[0];
        let u = b.add_op(CoreSemanticOp::Add, &[s, c]).unwrap()[0];
        let y = b.add_op(CoreSemanticOp::Add, &[x, u]).unwrap()[0];
        x = b.add_op(CoreSemanticOp::Sub, &[y, u]).unwrap()[0];
    }
    b.finish(&[x]).unwrap()
}

/// out = x * x + x * y, with an unused third input z.
fn fan_in_and_unused() -> FrozenProgram {
    let mut b = SemanticProgramBuilder::new();
    let x = b.input(spec()).unwrap();
    let y = b.input(spec()).unwrap();
    let _z = b.input(spec()).unwrap();
    let xx = b.add_op(CoreSemanticOp::Mul, &[x, x]).unwrap()[0];
    let xy = b.add_op(CoreSemanticOp::Mul, &[x, y]).unwrap()[0];
    let out = b.add_op(CoreSemanticOp::Add, &[xx, xy]).unwrap()[0];
    b.finish(&[out]).unwrap()
}

/// outputs: [x, sin(x) * y, sin(x) + y]; the last two share `sin(x)`, and the
/// first output is an input.
fn shared_outputs() -> FrozenProgram {
    let mut b = SemanticProgramBuilder::new();
    let x = b.input(spec()).unwrap();
    let y = b.input(spec()).unwrap();
    let s = b.add_op(CoreSemanticOp::Sin, &[x]).unwrap()[0];
    let m = b.add_op(CoreSemanticOp::Mul, &[s, y]).unwrap()[0];
    let a = b.add_op(CoreSemanticOp::Add, &[s, y]).unwrap()[0];
    b.finish(&[x, m, a]).unwrap()
}

fn masks(n: usize) -> Vec<Vec<bool>> {
    // all-active, each single input, and (n > 1) all-but-the-first.
    let mut out = vec![vec![true; n]];
    for i in 0..n {
        let mut m = vec![false; n];
        m[i] = true;
        out.push(m);
    }
    out
}

/// `ProgramValue`'s `Debug` is opaque, so values are numbered by first
/// appearance (inputs, then each operation's inputs and outputs in order,
/// then outputs). Two programs with the same dump are identical up to a
/// renaming of value ids, and the numbering depends on nothing else.
struct Canon(HashMap<ProgramValue, usize>);

impl Canon {
    fn id(&mut self, v: ProgramValue) -> usize {
        let next = self.0.len();
        *self.0.entry(v).or_insert(next)
    }
    fn ids(&mut self, vs: &[ProgramValue]) -> Vec<usize> {
        vs.iter().map(|v| self.id(*v)).collect()
    }
}

fn dump(label: &str, p: &SemanticAdProgram) {
    let f = p.frozen();
    let mut c = Canon(HashMap::new());
    println!("  {label}");
    println!("    inputs  {:?}", c.ids(f.program.inputs()));
    for (i, op) in f.program.operations().enumerate() {
        let name = match op.op() {
            SemanticOpRef::Core(core) => format!("{core:?}"),
            _ => "EXTENSION".to_string(),
        };
        let ins = c.ids(op.inputs());
        let outs = c.ids(op.outputs());
        println!("    op{i:04} {name} in={ins:?} out={outs:?}");
    }
    println!("    outputs {:?}", c.ids(f.program.outputs()));
    println!(
        "    derivative_input_indices  {:?}",
        p.derivative_input_indices()
    );
    println!(
        "    derivative_output_indices {:?}",
        p.derivative_output_indices()
    );
}

fn main() {
    let rules = SemanticExtensionRuleSet::new();
    let graphs: Vec<(String, FrozenProgram)> = vec![
        ("chain8".into(), chain(8)),
        ("chain64".into(), chain(64)),
        ("branch_join3".into(), branch_join(3)),
        ("branch_join40".into(), branch_join(40)),
        ("fan_in_and_unused".into(), fan_in_and_unused()),
        ("shared_outputs".into(), shared_outputs()),
    ];
    for (name, p) in &graphs {
        let n_in = p.program.inputs().len();
        let n_out = p.program.outputs().len();
        println!("graph {name} inputs={n_in} outputs={n_out}");
        for mask in masks(n_in) {
            match semantic_jvp(p, &mask, &rules) {
                Ok(j) => dump(&format!("jvp active_inputs={mask:?}"), &j),
                Err(e) => println!("  jvp active_inputs={mask:?} ERR {e:?}"),
            }
            for out_mask in [vec![true; n_out], {
                let mut m = vec![false; n_out];
                m[0] = true;
                m
            }] {
                match semantic_vjp(p, &mask, &out_mask, &rules) {
                    Ok(v) => dump(
                        &format!("vjp active_inputs={mask:?} active_outputs={out_mask:?}"),
                        &v,
                    ),
                    Err(e) => println!(
                        "  vjp active_inputs={mask:?} active_outputs={out_mask:?} ERR {e:?}"
                    ),
                }
            }
        }
    }
}

//! F-035 regression: a reduced MP3 three-input hyperedge contraction (#2702).
//! Structure only (no downstream code copied):
//! https://github.com/Br0kenSmi1e/gristmill-heuristics/blob/473e094fd9f1cd432edcb5ba5d37fafc7a91ff87/benches/candidates/mp3_gristmill.json
//! Value 1: logical `abcd,cefa,abcd->dfbe`, operand order [Tensor0, Tensor0,
//! Tensor1]. Domain 1 (a,b,e) is reduced to 3; domain 0 (c,d,f) to 2.
//! Physical axis k carries logical label perm[k], as in harness/interp.rs:
//! perms [2,0,3,1], [1,3,0,2], [2,0,3,1] give `cadb,eacf,cadb->dfbe`.
//! Independent fixed data replace the downstream blocks; its coefficient 8
//! is outside the einsum and deliberately omitted. CPU serial, f64.

use tenferro_cpu::CpuEngine;
use tenferro_tensor::Tensor;

use crate::{
    ConcreteEinsumPlan, ContractionTree, EinsumOps, EinsumOptimize, EinsumOptions, Subscripts,
};

type R<T> = Result<T, Box<dyn std::error::Error>>;
const SPEC: &str = "cadb,eacf,cadb->dfbe";
const SHAPES: [&[usize]; 3] = [&[2, 3, 2, 3], &[3, 3, 2, 2], &[2, 3, 2, 3]];

fn fixture() -> R<Vec<Tensor>> {
    SHAPES
        .iter()
        .enumerate()
        .map(|(operand, shape)| {
            Ok(Tensor::from_vec_col_major(
                shape.to_vec(),
                (0..36)
                    .map(|i| ((i * 7 + operand * 3) % 17 + 1) as f64 / 8.0)
                    .collect::<Vec<_>>(),
            )?)
        })
        .collect()
}

fn bits(tensor: &Tensor) -> R<Vec<u64>> {
    assert_eq!(tensor.shape(), &[2, 2, 3, 3]);
    Ok(tensor
        .as_slice::<f64>()?
        .iter()
        .map(|x| x.to_bits())
        .collect())
}

fn reference(inputs: &[Tensor]) -> R<Vec<u64>> {
    let x = inputs[0].as_slice::<f64>()?;
    let y = inputs[1].as_slice::<f64>()?;
    let z = inputs[2].as_slice::<f64>()?;
    let mut out = Vec::new();
    // contraction-kernel-ok: tiny independent scalar oracle, test-only.
    for e in 0..3 {
        for b in 0..3 {
            for f in 0..2 {
                for d in 0..2 {
                    let mut sum = 0.0_f64;
                    for a in 0..3 {
                        for c in 0..2 {
                            let index = c + 2 * (a + 3 * (d + 2 * b));
                            sum += x[index] * y[e + 3 * (a + 3 * (c + 2 * f))] * z[index];
                        }
                    }
                    out.push(sum.to_bits());
                }
            }
        }
    }
    Ok(out)
}

#[test]
fn mp3_default_and_explicit_replay() -> R<()> {
    let inputs = fixture()?;
    let refs: Vec<_> = inputs.iter().collect();
    let want = reference(&inputs)?;
    let subs = Subscripts::parse(SPEC)?;
    let mut engine = CpuEngine::serial();
    let automatic = ConcreteEinsumPlan::prepare(&refs, SPEC, &EinsumOptions::default())?;
    let default_pairs = [
        automatic.tree_step_pair(0).unwrap(),
        automatic.tree_step_pair(1).unwrap(),
    ];
    // Every intermediate is a small dyadic rational: cross-order bit equality
    // is exact for this fixture, not a floating-point associativity promise.
    for pairs in [
        default_pairs,
        [(0, 1), (2, 3)],
        [(0, 2), (1, 3)],
        [(1, 2), (0, 3)],
    ] {
        let tree = ContractionTree::from_pairs(&subs, &SHAPES, &pairs)?;
        let path = vec![pairs[0], (0, 1)];
        for optimize in [EinsumOptimize::Tree(tree), EinsumOptimize::Path(path)] {
            let opts = EinsumOptions::default().optimize(optimize);
            let plan = ConcreteEinsumPlan::prepare(&refs, SPEC, &opts)?;
            assert_eq!(plan.tree_step_pair(0), Some(pairs[0]));
            assert_eq!(plan.tree_step_pair(1), Some(pairs[1]));
            assert_eq!(plan.tree_step_pair(2), None);
            for _ in 0..3 {
                assert_eq!(bits(&plan.execute(&refs, &mut engine)?)?, want);
                assert_eq!(bits(&refs.einsum_with(SPEC, &opts, &mut engine)?)?, want);
            }
        }
    }
    let unoptimized = EinsumOptions::default().optimize(EinsumOptimize::False);
    let plan = ConcreteEinsumPlan::prepare(&refs, SPEC, &unoptimized)?;
    assert_eq!(bits(&plan.execute(&refs, &mut engine)?)?, want);
    assert_eq!(
        bits(&refs.einsum_with(SPEC, &unoptimized, &mut engine)?)?,
        want
    );
    for _ in 0..3 {
        let opts = EinsumOptions::default();
        let plan = ConcreteEinsumPlan::prepare(&refs, SPEC, &opts)?;
        assert_eq!(plan.tree_step_pair(0), Some(default_pairs[0]));
        assert_eq!(plan.tree_step_pair(1), Some(default_pairs[1]));
        assert_eq!(bits(&plan.execute(&refs, &mut engine)?)?, want);
        assert_eq!(bits(&refs.einsum_with(SPEC, &opts, &mut engine)?)?, want);
    }
    // A stable marker lets the parent compare both ordered pairs and numerical
    // bits across independent processes, without exposing a public accessor.
    println!("F035 {default_pairs:?} {want:?}");
    Ok(())
}

#[test]
fn mp3_default_is_stable_across_processes() -> R<()> {
    let mut baseline = None;
    for _ in 0..3 {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "api::tests::gristmill::mp3_default_and_explicit_replay",
                "--nocapture",
            ])
            .output()?;
        assert!(
            output.status.success(),
            "child failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout)?;
        let marker = stdout
            .lines()
            .find(|line| line.starts_with("F035 "))
            .ok_or("child did not execute the F-035 fixture")?;
        if let Some(expected) = &baseline {
            assert_eq!(marker, expected);
        } else {
            baseline = Some(marker.to_owned());
        }
    }
    Ok(())
}
